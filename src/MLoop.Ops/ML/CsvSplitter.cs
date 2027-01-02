using System.Text;
using MLoop.Core.Data;
using MLoop.Core.Prediction;
using MLoop.Ops;
using MLoop.Search.Validation;

namespace MLoop.Ops.ML;

/// <summary>
/// Stratified CSV splitter that preserves class distribution in train/test sets.
/// Used to split data BEFORE balancing to prevent data leakage.
/// </summary>
public class CsvSplitter
{
    /// <summary>
    /// Result of a stratified split operation
    /// </summary>
    public class SplitResult
    {
        public required string TrainFile { get; init; }
        public required string TestFile { get; init; }
        public int TrainRows { get; init; }
        public int TestRows { get; init; }

        /// <summary>
        /// Per-class train/test counts. The point of stratifying is that every class survives into
        /// both partitions, so the split reports what it actually achieved rather than leaving the
        /// caller to re-scan the files to find out.
        /// </summary>
        public IReadOnlyDictionary<string, (int Train, int Test)> PerClass { get; init; }
            = new Dictionary<string, (int, int)>();
    }

    /// <summary>
    /// Splits a CSV file into train and test sets using stratified sampling.
    /// Each class in the label column maintains its proportion in both sets.
    /// </summary>
    /// <param name="dataFile">Path to input CSV file</param>
    /// <param name="labelColumn">Name of the label column for stratification</param>
    /// <param name="testFraction">Fraction of data for test set (0.0-1.0)</param>
    /// <param name="seed">Random seed for reproducibility</param>
    /// <param name="outputDirectory">
    /// Where to write the two split files. Defaults to the input file's directory, which is what the
    /// <c>--balance</c> flow wants (the splits are user-visible artifacts there). The default split
    /// path passes a temp directory instead, so routine training does not litter <c>datasets/</c>.
    /// </param>
    /// <param name="groupColumn">
    /// The column whose values must not be on both sides (<see cref="GroupedParts"/>); the classes are then spread as evenly as whole groups allow.
    /// </param>
    /// <param name="timeColumn">The column by whose time the latest rows are the test rows (<see cref="TimedSplit"/>), whatever their classes.</param>
    /// <returns>Paths to train and test split files</returns>
    public SplitResult StratifiedSplit(string dataFile, string labelColumn, double testFraction, int seed = 42,
        string? outputDirectory = null, string? groupColumn = null, string? timeColumn = null)
    {
        // Flatten multiline quoted fields before line-by-line processing
        dataFile = CsvDataLoader.FlattenMultiLineQuotedFields(dataFile, Notices.Narrate);

        var allLines = File.ReadAllLines(dataFile, Encoding.UTF8);
        if (allLines.Length < 2)
        {
            throw new InvalidOperationException("CSV file has no data rows");
        }

        var header = allLines[0];
        var columns = CsvFieldParser.ParseFields(header);
        var labelIndex = Array.IndexOf(columns, labelColumn);

        if (labelIndex == -1)
        {
            throw new InvalidOperationException($"Label column '{labelColumn}' not found in CSV header");
        }

        var groupIndex = string.IsNullOrEmpty(groupColumn) ? -1 : Array.IndexOf(columns, groupColumn);
        if (groupIndex == -1 && !string.IsNullOrEmpty(groupColumn))
            throw new InvalidOperationException($"Split group column '{groupColumn}' not found in CSV header");

        var timeIndex = string.IsNullOrEmpty(timeColumn) ? -1 : Array.IndexOf(columns, timeColumn);
        if (timeIndex == -1 && !string.IsNullOrEmpty(timeColumn))
            throw new InvalidOperationException($"Split time column '{timeColumn}' not found in CSV header");
        var keyIndex = groupIndex >= 0 ? groupIndex : timeIndex;

        // Group rows by class label
        var classBuckets = new Dictionary<string, List<int>>();
        var dealt = new List<(string Row, string Label, string Key)>();
        for (int i = 1; i < allLines.Length; i++)
        {
            var row = allLines[i];
            if (string.IsNullOrWhiteSpace(row)) continue;

            var fields = CsvFieldParser.ParseFields(row);
            var label = labelIndex < fields.Length ? fields[labelIndex].Trim() : "";

            if (keyIndex >= 0)
            {
                dealt.Add((row, label, keyIndex < fields.Length ? fields[keyIndex].Trim() : ""));
                continue;
            }

            if (!classBuckets.TryGetValue(label, out var bucket))
            {
                bucket = new List<int>();
                classBuckets[label] = bucket;
            }
            bucket.Add(i);
        }

        // Stratified split: take testFraction from each class
        var random = new Random(seed);
        var trainRows = new List<string>();
        var testRows = new List<string>();
        var inTest = new HashSet<int>();
        var perClass = new Dictionary<string, (int Train, int Test)>();

        foreach (var (label, rows) in classBuckets)
        {
            // Shuffle within each class
            var shuffled = rows.OrderBy(_ => random.Next()).ToList();

            var testCount = Math.Max(1, (int)Math.Round(shuffled.Count * testFraction));
            // Ensure at least 1 train row per class
            if (testCount >= shuffled.Count)
            {
                testCount = shuffled.Count - 1;
            }

            inTest.UnionWith(shuffled.Take(testCount));
            perClass[label] = (shuffled.Count - testCount, testCount);
        }

        // Both files keep the order of the one they are cut from. Written class after class, the first thousands of rows - which the kinds of the
        // columns are read from - are all of one class: a text column that class leaves empty was then read as numbers.
        foreach (var i in classBuckets.Values.SelectMany(rows => rows).Order())
            (inTest.Contains(i) ? testRows : trainRows).Add(allLines[i]);

        if (keyIndex >= 0)
        {
            string[] rowKeys = [.. dealt.Select(d => d.Key)];
            string[] labels = [.. dealt.Select(d => d.Label)];
            if ((groupIndex >= 0 ? GroupedSplit.Refusal(groupColumn!, rowKeys, labels) : TimedSplit.Refusal(timeColumn!, rowKeys, labels, testFraction)) is { } refusal)
                throw new InvalidOperationException(refusal);
            var parts = groupIndex >= 0
                ? GroupedParts.Assign(labels, rowKeys, [1 - testFraction, testFraction], seed)
                : TimedSplit.Parts(rowKeys, testFraction);
            for (var i = 0; i < dealt.Count; i++)
            {
                var (row, label, _) = dealt[i];
                (parts[i] == 1 ? testRows : trainRows).Add(row);
                var (train, test) = perClass.GetValueOrDefault(label);
                perClass[label] = parts[i] == 1 ? (train, test + 1) : (train + 1, test);
            }
        }

        // Write output files
        var baseName = Path.GetFileNameWithoutExtension(dataFile);
        var dir = outputDirectory ?? Path.GetDirectoryName(dataFile)!;
        Directory.CreateDirectory(dir);

        var trainFile = Path.Combine(dir, $"{baseName}_train_split.csv");
        var testFile = Path.Combine(dir, $"{baseName}_test_split.csv");

        var trainLines = new List<string>(trainRows.Count + 1) { header };
        trainLines.AddRange(trainRows);
        File.WriteAllLines(trainFile, trainLines, Encoding.UTF8);

        var testLines = new List<string>(testRows.Count + 1) { header };
        testLines.AddRange(testRows);
        File.WriteAllLines(testFile, testLines, Encoding.UTF8);

        return new SplitResult
        {
            TrainFile = trainFile,
            TestFile = testFile,
            TrainRows = trainRows.Count,
            TestRows = testRows.Count,
            PerClass = perClass
        };
    }
}
