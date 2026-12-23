using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Training;
using MLoop.Ops;

namespace MLoop.Ops.ML;

/// <summary>
/// Validates data quality before training to catch common issues
/// </summary>
public class DataQualityValidator
{
    private readonly MLContext _mlContext;

    public DataQualityValidator(MLContext mlContext)
    {
        _mlContext = mlContext ?? throw new ArgumentNullException(nameof(mlContext));
    }

    /// <summary>
    /// Validates data quality before training (label column + dataset size). <paramref name="declaredColumns"/> are the columns the
    /// project names a type for - the user has said what they are, so they are not asked about.
    /// </summary>
    public DataQualityResult ValidateTrainingData(string dataFile, string labelColumn, string? taskType = null,
        IEnumerable<string>? declaredColumns = null)
    {
        // Without a label (clustering, anomaly detection) there is none to validate; what the feature columns hold is asked all the same.
        if (string.IsNullOrEmpty(labelColumn))
        {
            var unlabelled = new DataQualityResult { IsValid = true };
            if (TrainingRunner.ReadsFeatureColumns(taskType))
                CheckFeatureColumns(dataFile, labelColumn, declaredColumns, unlabelled);
            return unlabelled;
        }

        // First validate label column
        var result = ValidateLabelColumn(dataFile, labelColumn, taskType);
        if (!result.IsValid)
        {
            return result; // Critical error, don't check dataset size
        }

        // Then check dataset size — against the feature count only where the model reads the features.
        var readsFeatureColumns = TrainingRunner.ReadsFeatureColumns(taskType);
        CheckDatasetSize(dataFile, result, readsFeatureColumns, TrainingRunner.IsTimeSeriesTask(taskType));

        if (readsFeatureColumns)
            CheckFeatureColumns(dataFile, labelColumn, declaredColumns, result);

        return result;
    }

    /// <summary>The columns the model would read as words that are numbers written for people, and the number columns with cells that are none.</summary>
    private void CheckFeatureColumns(string dataFile, string labelColumn, IEnumerable<string>? declaredColumns, DataQualityResult result)
    {
        CheckFormattedNumbers(dataFile, labelColumn, result);
        CheckNonNumericCells(dataFile, labelColumn, declaredColumns, result);
    }

    /// <summary>How many data rows are read to judge whether a text column is numbers written for people.</summary>
    private const int FormattedNumberSampleRows = 1000;

    /// <summary>
    /// Warns of each feature column whose values are numbers with a thousands separator, a percent sign or a currency
    /// sign. The loader reads such a column as text, so the model has its characters and not its size — a regression
    /// that scored R² 0.9997 on the plain numbers scored −0.004 on the formatted ones, with nothing in the run saying why.
    /// </summary>
    private static void CheckFormattedNumbers(string dataFile, string labelColumn, DataQualityResult result)
    {
        try
        {
            var readable = CsvDataLoader.FlattenMultiLineQuotedFields(dataFile, Notices.Narrate);
            using var reader = new StreamReader(readable, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            if (reader.ReadLine() is not { } header)
                return;

            var names = CsvFieldParser.ParseFields(header);
            var values = names.Select(_ => new List<string>()).ToArray();
            var rows = 0;
            while (rows < FormattedNumberSampleRows && reader.ReadLine() is { } line)
            {
                if (!TableRows.IsRow(line, names.Length))
                    continue;
                rows++;
                var fields = CsvFieldParser.ParseFields(line);
                for (var i = 0; i < Math.Min(fields.Length, names.Length); i++)
                    values[i].Add(fields[i]);
            }

            for (var i = 0; i < names.Length; i++)
            {
                if (string.Equals(names[i], labelColumn, StringComparison.OrdinalIgnoreCase)
                    || !FormattedNumbers.Looks(values[i], out var example))
                    continue;

                result.Warnings.Add($"⚠ Column '{names[i]}' holds numbers written for people (e.g. {example}) and is read as text");
                result.Warnings.Add(string.IsNullOrEmpty(labelColumn)
                    ? "   A thousands separator, a percent sign, a currency sign or full-width digits make a number words, and a model without a label reads numbers and yes/no columns only: this column is not in the model"
                    : "   A thousands separator, a percent sign, a currency sign or full-width digits make a number words to the model: it sees the characters, not the size");
                result.Warnings.Add("");
                result.Suggestions.Add($"💡 Write '{names[i]}' as a plain number in the file (1234.5), or convert it in a preprocessing script (.mloop/scripts/preprocess/)");
            }
        }
        catch
        {
            // Non-critical check, ignore errors
        }
    }

    /// <summary>
    /// Warns of each feature column the loader reads as numbers that holds cells which are not, counted over every row. The loader
    /// types a column from the start of the file, so text further down is no reason to change the type: each such cell
    /// loads as a missing value and nothing says so - a column of 14,000 values with 785 <c>N/A</c> trained to R² 0.948 where the
    /// same numbers without them scored 1.0, and no line of the run (nor <c>info</c>) mentioned a cell.
    /// </summary>
    private void CheckNonNumericCells(string dataFile, string labelColumn, IEnumerable<string>? declaredColumns, DataQualityResult result)
    {
        try
        {
            var declared = new HashSet<string>(declaredColumns ?? [], StringComparer.OrdinalIgnoreCase);
            var readable = CsvDataLoader.FlattenMultiLineQuotedFields(dataFile, Notices.Narrate);
            var layout = ColumnLayoutInference.Infer(_mlContext, readable, string.IsNullOrEmpty(labelColumn) ? null : labelColumn);
            using var reader = new StreamReader(readable, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            if (reader.ReadLine() is not { } header)
                return;

            var names = CsvFieldParser.ParseFields(header);
            var asked = names.Select(n => !string.Equals(n, labelColumn, StringComparison.OrdinalIgnoreCase)
                                       && !declared.Contains(n)
                                       && layout.FileColumn(n)?.Kind == Microsoft.ML.Data.DataKind.Single).ToArray();
            if (!asked.Contains(true))
                return;

            var census = new NonNumericCells(asked);
            long line = 1;
            while (reader.ReadLine() is { } text)
            {
                line++;
                if (TableRows.IsRow(text, names.Length))
                    census.Add(CsvFieldParser.ParseFields(text), line);
            }

            for (var i = 0; i < names.Length; i++)
            {
                if (census.Describe(i, names[i]) is not { } sentence)
                    continue;

                result.Warnings.Add($"⚠ {sentence}");
                result.Warnings.Add("   The model trains on the column with those rows' values missing, not on what the cells say");
                result.Warnings.Add("");
                result.Suggestions.Add($"💡 Make '{names[i]}' hold numbers only (leave a cell empty where the value is unknown), or declare the column (`type: categorical`, `text` or `ignore` in mloop.yaml) if it is not a measurement");
            }
        }
        catch
        {
            // Non-critical check, ignore errors
        }
    }

    /// <summary>
    /// Validates label column before training
    /// </summary>
    private DataQualityResult ValidateLabelColumn(string dataFile, string labelColumn, string? taskType = null)
    {
        // Flatten multiline quoted fields before line-by-line processing
        dataFile = CsvDataLoader.FlattenMultiLineQuotedFields(dataFile, Notices.Narrate);

        var result = new DataQualityResult { IsValid = true };

        try
        {
            // Read the CSV file with UTF-8 encoding
            string? firstLine;
            using (var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                firstLine = reader.ReadLine();
            }

            if (string.IsNullOrEmpty(firstLine))
            {
                result.IsValid = false;
                result.ErrorMessage = "Data file is empty";
                return result;
            }

            var columnNames = CsvFieldParser.ParseFields(firstLine);
            var labelColumnIndex = Array.IndexOf(columnNames, labelColumn);

            if (labelColumnIndex == -1)
            {
                result.IsValid = false;
                result.ErrorMessage = $"Label column '{labelColumn}' not found in data";
                return result;
            }

            // Read all data lines with UTF-8 encoding
            var allLines = File.ReadAllLines(dataFile, System.Text.Encoding.UTF8);
            var dataLines = allLines.Skip(1).Where(line => TableRows.IsRow(line, columnNames.Length)).ToArray(); // Skip header and blank lines

            if (dataLines.Length == 0)
            {
                result.IsValid = false;
                result.ErrorMessage = "No data rows found";
                return result;
            }

            // "Does this model predict a class" — the question that decides whether a text label
            // column is legitimate here.
            var isClassificationTask = TrainingRunner.IsClassification(taskType);

            // And the inverse of "does this task need a label at all", which has its own authority
            // rather than a second list of the unsupervised tasks to keep in step with it.
            if (!TrainingRunner.RequiresLabel(taskType))
            {
                // Skip label-related warnings for unsupervised tasks
                return result;
            }

            // A tag sequence or an answer text is neither a number nor a class to count.
            if (TrainingRunner.HasTextLabel(taskType))
            {
                return result;
            }

            // Extract label column values - support both numeric and text labels
            var numericLabelValues = new List<double>();
            var textLabelValues = new List<string>();
            var parseErrors = 0;
            // What the loader cannot read as a number or as a missing one (N/A, NA, NaN, ? are the latter) — counted over every row.
            var census = new NumericLabelCheck.Census();

            foreach (var line in dataLines)
            {
                var values = CsvFieldParser.ParseFields(line);
                if (labelColumnIndex < values.Length)
                {
                    var rawValue = values[labelColumnIndex].Trim();
                    census.Add(rawValue);
                    if (double.TryParse(rawValue, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var numericValue))
                    {
                        numericLabelValues.Add(numericValue);
                        textLabelValues.Add(rawValue);
                    }
                    else if (!string.IsNullOrWhiteSpace(rawValue))
                    {
                        // Text label (valid for classification)
                        textLabelValues.Add(rawValue);
                        parseErrors++;
                    }
                }
            }

            // A list in every row is many labels packed into one cell — a file with one row per group
            // (a query and its documents' grades). It is neither text to classify nor a number, and
            // saying "use classification" sent the reader to count each list as a class.
            if (textLabelValues.Count > 0 && textLabelValues.All(StructuredValue.Is))
            {
                result.IsValid = false;
                result.ErrorMessage =
                    $"Label column '{labelColumn}' holds a list in each row, not one value. A model learns one " +
                    "label per row, so the lists have to be unpacked into rows first — one row per element, " +
                    "with the columns that belong to it.";
                return result;
            }

            // A number the label has to be, with values among the numbers that the loader will not read: it types the column
            // from the start of the file, so a value further down loads as a missing number — and a missing label is dropped, the
            // large values (the ones written with a separator) first. The check on the loaded data cannot see them. (A label
            // with no number at all is refused below, with its own sentence.)
            if (census.Numbers > 0 && taskType is not null && NumericLabelCheck.HasNumericLabel(taskType)
                && census.Refusal(labelColumn, taskType) is { } labelRefusal)
            {
                result.IsValid = false;
                result.ErrorMessage = labelRefusal;
                return result;
            }

            // For classification tasks, text labels are valid
            if (isClassificationTask && textLabelValues.Count > 0)
            {
                var uniqueClasses = textLabelValues.Distinct().ToList();
                result.UniqueClassCount = uniqueClasses.Count;

                // All text labels - valid for classification
                if (numericLabelValues.Count == 0)
                {
                    // Check 1: Only one unique class
                    if (uniqueClasses.Count == 1)
                    {
                        result.IsValid = false;
                        result.ErrorMessage =
                            $"Label column '{labelColumn}' contains only one class ('{uniqueClasses[0]}'), " +
                            "so there is nothing for a classifier to tell apart.";
                        return result;
                    }

                    // Check 2: Binary classification with more than 2 classes
                    // Folded, not compared raw: this sat inside a block already gated on the
                    // lowercased form, so `Binary-Classification` reached here and skipped the
                    // warning that names the task it should have been.
                    if (TaskTypes.Canonical(taskType) == "binary-classification" && uniqueClasses.Count > 2)
                    {
                        result.Warnings.Add($"⚠ Found {uniqueClasses.Count} classes but task is binary-classification");
                        result.Suggestions.Add("💡 Consider using --task multiclass-classification");
                    }

                    // Check 3: Class imbalance detection
                    CheckClassImbalance(textLabelValues, uniqueClasses, result);

                    // Check 4: insufficient samples in some class
                    CheckPerClassMinimumSamples(textLabelValues, uniqueClasses, taskType, result);

                    // Valid text labels for classification
                    return result;
                }
            }

            // For numeric classification labels, also check class imbalance
            if (isClassificationTask && numericLabelValues.Count > 0)
            {
                var uniqueNumericClasses = numericLabelValues.Select(v => v.ToString()).Distinct().ToList();
                var allLabelStrings = numericLabelValues.Select(v => v.ToString()).ToList();
                CheckClassImbalance(allLabelStrings, uniqueNumericClasses, result);
                CheckPerClassMinimumSamples(allLabelStrings, uniqueNumericClasses, taskType, result);
            }

            // For regression or mixed labels, require numeric values
            if (parseErrors > 0 && !isClassificationTask)
            {
                // N/A, NA, NaN and ? are not unparseable: the loader reads them as missing numbers, and a row without a label is
                // left out of training. Said as what they are, next to the line that counted the empty ones.
                // A time series keeps its rows: dropping one would close up the time around it, so a missing point is a gap and training refuses it.
                var onlyMissingTokens = census.Unreadable == 0 && census.MissingTokens == parseErrors;
                result.Warnings.Add(onlyMissingTokens && TrainingRunner.IsTimeSeriesTask(taskType)
                    ? $"⚠ {parseErrors} values in the series '{labelColumn}' are written as missing numbers (N/A, NA, NaN or ?): gaps — a time-series model reads every point in order, so training will stop at the first"
                    : onlyMissingTokens && taskType is not null && NumericLabelCheck.HasNumericLabel(taskType)
                        ? $"⚠ {parseErrors} values in label column '{labelColumn}' are written as missing numbers (N/A, NA, NaN or ?): those rows have no label and are left out of training"
                        : $"⚠ {parseErrors} values in label column '{labelColumn}' could not be parsed as numbers");
            }

            if (numericLabelValues.Count == 0 && !isClassificationTask)
            {
                result.IsValid = false;
                result.ErrorMessage = $"No valid numeric values found in label column '{labelColumn}'";
                result.Suggestions.Add("💡 For text labels, use --task binary-classification or --task multiclass-classification");
                return result;
            }

            // For numeric labels, check variance
            if (numericLabelValues.Count > 0)
            {
                // Check 1: All same value (no variance)
                var uniqueValues = numericLabelValues.Distinct().ToList();
                result.UniqueClassCount = uniqueValues.Count;

                if (uniqueValues.Count == 1)
                {
                    result.IsValid = false;
                    result.ErrorMessage =
                        $"Label column '{labelColumn}' contains all identical values ({uniqueValues[0]}), " +
                        "so a model has nothing to predict — this usually means the data was collected " +
                        "or preprocessed incorrectly.";

                    // Check specifically for all zeros
                    if (uniqueValues[0] == 0.0)
                    {
                        result.Suggestions.Add("❌ All values are 0.0 - check data collection or preprocessing logic");
                        result.Suggestions.Add("💡 This often indicates sensor malfunction or incomplete data collection");
                    }

                    // Suggest alternative columns with variation
                    var alternatives = FindColumnsWithVariation(dataFile, columnNames, dataLines);
                    if (alternatives.Any())
                    {
                        result.Suggestions.Add($"✅ Alternative columns with variation: {string.Join(", ", alternatives.Take(3))}");
                    }

                    return result;
                }

                // Check 2: Very low variance (nearly constant) - only for regression
                if (!isClassificationTask)
                {
                    var mean = numericLabelValues.Average();
                    var variance = numericLabelValues.Select(v => Math.Pow(v - mean, 2)).Average();
                    var stdDev = Math.Sqrt(variance);
                    var coefficientOfVariation = Math.Abs(mean) > 0.0001 ? stdDev / Math.Abs(mean) : 0;

                    if (coefficientOfVariation < 0.01 && uniqueValues.Count > 1) // CV < 1%
                    {
                        result.Warnings.Add($"⚠ Label column '{labelColumn}' has very low variance (CV={coefficientOfVariation:P2})");
                        result.Warnings.Add("💡 Model performance may be poor with nearly constant label values");
                    }
                }
            }

            return result;
        }
        catch (Exception ex)
        {
            result.IsValid = false;
            result.ErrorMessage = $"Error validating data quality: {ex.Message}";
            return result;
        }
    }

    /// <summary>
    /// Checks for class imbalance in classification tasks
    /// </summary>
    private static void CheckClassImbalance(List<string> labelValues, List<string> uniqueClasses, DataQualityResult result)
    {
        if (uniqueClasses.Count < 2)
        {
            return; // Already handled by single-class check
        }

        // Count each class
        var classCounts = CountClasses(labelValues, uniqueClasses)
            .OrderByDescending(x => x.Count)
            .ToList();

        var majorityClass = classCounts.First();
        var minorityClass = classCounts.Last();
        var totalSamples = labelValues.Count;

        // Calculate imbalance ratio
        var imbalanceRatio = minorityClass.Count > 0
            ? (double)majorityClass.Count / minorityClass.Count
            : double.MaxValue;

        // Store class distribution info
        result.ClassDistribution = classCounts.ToDictionary(x => x.Class, x => x.Count);
        result.ImbalanceRatio = imbalanceRatio;

        // Warning levels based on imbalance severity
        const double MODERATE_THRESHOLD = 5.0;   // 5:1
        const double HIGH_THRESHOLD = 10.0;      // 10:1
        const double EXTREME_THRESHOLD = 20.0;   // 20:1
        const double CRITICAL_THRESHOLD = 50.0;  // 50:1 - likely to fail CV

        if (imbalanceRatio >= CRITICAL_THRESHOLD)
        {
            // Critical imbalance - likely to fail cross-validation
            result.Warnings.Add($"🔴 Critical class imbalance detected: {imbalanceRatio:F1}:1 ratio");
            result.Warnings.Add($"   Majority class '{majorityClass.Class}': {majorityClass.Count} samples ({(double)majorityClass.Count / totalSamples:P1})");
            result.Warnings.Add($"   Minority class '{minorityClass.Class}': {minorityClass.Count} samples ({(double)minorityClass.Count / totalSamples:P1})");
            result.Warnings.Add("");
            result.Warnings.Add("⚠️  Some cross-validation folds will hold no minority rows; AUC is undefined there and model choice rests on the folds that do");
            result.Warnings.Add("");
            result.Suggestions.Add("🔧 RECOMMENDED WORKAROUNDS:");
            result.Suggestions.Add("   1. Oversample minority class before training:");
            result.Suggestions.Add("      - Simple replication: Duplicate minority samples 10-20x");
            result.Suggestions.Add("      - SMOTE: Generate synthetic samples (requires external tool)");
            result.Suggestions.Add("   2. Use a shorter training time with --time 30 to reduce CV folds");
            result.Suggestions.Add("   3. Consider treating this as anomaly detection instead of classification");
        }
        else if (imbalanceRatio >= EXTREME_THRESHOLD)
        {
            result.Warnings.Add($"🟠 Extreme class imbalance detected: {imbalanceRatio:F1}:1 ratio");
            result.Warnings.Add($"   Minority class '{minorityClass.Class}' has only {minorityClass.Count} samples ({(double)minorityClass.Count / totalSamples:P1})");
            result.Warnings.Add("   This may cause training instability or poor minority class recall");
            result.Warnings.Add("");
            result.Suggestions.Add("💡 Consider oversampling minority class or using class weights");
        }
        else if (imbalanceRatio >= HIGH_THRESHOLD)
        {
            result.Warnings.Add($"🟡 High class imbalance: {imbalanceRatio:F1}:1 ratio");
            result.Warnings.Add($"   Minority class has {minorityClass.Count} samples ({(double)minorityClass.Count / totalSamples:P1})");
            result.Suggestions.Add("💡 Use F1-score or recall instead of accuracy: --metric f1_score");
        }
        else if (imbalanceRatio >= MODERATE_THRESHOLD)
        {
            result.Warnings.Add($"⚠ Moderate class imbalance: {imbalanceRatio:F1}:1 ratio");
            result.Suggestions.Add("💡 Consider using F1-score for evaluation: --metric f1_score");
        }
    }

    /// <summary>Most classes a message names; a label with thousands of values lists a few and counts the rest.</summary>
    internal const int MaxClassesListed = 5;

    /// <summary>Each class with the rows it holds, in the order of <paramref name="uniqueClasses"/> — one pass over the rows, not one per class.</summary>
    internal static List<(string Class, int Count)> CountClasses(IReadOnlyList<string> labelValues, IReadOnlyList<string> uniqueClasses)
    {
        var counts = new Dictionary<string, int>(uniqueClasses.Count, StringComparer.Ordinal);
        foreach (var value in labelValues)
        {
            counts.TryGetValue(value, out var n);
            counts[value] = n + 1;
        }
        return [.. uniqueClasses.Select(c => (c, counts.GetValueOrDefault(c)))];
    }

    private static string ListSome(IEnumerable<string> items, int total)
    {
        var shown = string.Join(", ", items.Take(MaxClassesListed));
        return total > MaxClassesListed ? $"{shown}, … and {total - MaxClassesListed} more" : shown;
    }

    /// <summary>The refusal when most rows carry a label value that no other row has.</summary>
    internal static string SingleRowClassesRefusal(int singletonRows, int totalRows, int classCount) =>
        $"The label holds {classCount:N0} different values in {totalRows:N0} rows, and {singletonRows:N0} of the rows carry a value that appears nowhere else — " +
        "that is not a set of classes but a measurement, a time or an identifier. A class needs a row in the training set and another to be scored on, " +
        "so a classifier cannot be trained or tested on it.";

    /// <summary>
    /// Checks whether every class has enough samples for the train/test split and cross-validation
    /// to be meaningful. Rejects the provably untrainable case and warns about the merely risky ones.
    /// </summary>
    /// <remarks>
    /// This used to be multiclass-only, which excluded exactly the shape that fails hardest in
    /// practice: an extremely imbalanced binary set (e.g. 3 positives in 357 rows). The per-class
    /// sample count matters identically in both — the class count never made it a different problem.
    /// </remarks>
    private static void CheckPerClassMinimumSamples(
        List<string> labelValues, List<string> uniqueClasses, string? taskType, DataQualityResult result)
    {
        // "Can I count classes in a CSV column" — the composed question. A classification task
        // whose labels are directory names has no column to count; one that reads a CSV does,
        // which is why text-classification belongs here and had been left out.
        var countsClassesInAColumn =
            TrainingRunner.IsClassification(taskType) && !DataLoaderFactory.IsDirectoryBased(taskType);
        if (!countsClassesInAColumn || uniqueClasses.Count < 2)
            return;

        var classCounts = CountClasses(labelValues, uniqueClasses)
            .OrderBy(x => x.Count)
            .ToList();

        var totalSamples = labelValues.Count;
        var classCount = uniqueClasses.Count;
        var smallestClass = classCounts.First();

        // A label whose values almost never repeat is not a class column: a measurement, a timestamp or an identifier. Every
        // class a stratified split sees once leaves the test partition without it, so the model could be scored on nothing
        // it was trained for — and listing the classes one by one (as the next check does) would fill a screen with them.
        var singletonRows = classCounts.Count(c => c.Count == 1);
        if (classCount >= 2 && singletonRows * 2 > totalSamples)
        {
            result.IsValid = false;
            result.Suggestions.Clear();
            result.Warnings.Clear();
            result.ErrorMessage = SingleRowClassesRefusal(singletonRows, totalSamples, classCount);
            result.Suggestions.Add("🔧 Options:");
            result.Suggestions.Add("   1. If the label is a number to estimate, train it as regression (`mloop init --task regression`, or `task:` in mloop.yaml)");
            result.Suggestions.Add("   2. If it is a category, check that --label names the column that holds it, not a time or an identifier");
            result.Suggestions.Add("   3. Group the values into classes before training");
            return;
        }

        // Below this a class cannot exist in the train and test partitions at the same time: a
        // stratified split has to keep at least one row in train, so a single-sample class leaves the
        // test partition without it and every metric that needs the class is undefined. That follows
        // from the split arithmetic rather than being a tuned heuristic. Measured at 2 samples the run
        // completes and reports honest (degenerate) metrics for the promotion gate to block, so the
        // floor is exactly 2 — see below for when a starved class is fatal rather than merely lossy.
        const int UNTRAINABLE_PER_CLASS = 2;
        // Per-class minimum: need at least 5 samples per class for any CV fold to work
        const int MINIMUM_PER_CLASS = 5;
        // Recommended minimum: 15 samples per class for stable cross-validation
        const int RECOMMENDED_PER_CLASS = 15;

        var untrainableClasses = classCounts.Where(c => c.Count < UNTRAINABLE_PER_CLASS).ToList();
        if (untrainableClasses.Count > 0)
        {
            // Losing a class is only fatal when it leaves nothing to classify. Measured on both
            // shapes: 356 negatives + 1 positive dies inside ML.NET after burning the full time
            // budget, because the one class that mattered cannot be evaluated — while 80/80/1 across
            // three classes trains fine and produces a model that is genuinely useful for the two
            // healthy classes. Rejecting the second case would remove working capability, so the
            // rejection is scoped to "fewer than two classes survive", not "some class is starved".
            var viableClassCount = classCount - untrainableClasses.Count;
            var starved = ListSome(untrainableClasses.Select(c => $"'{c.Class}' ({c.Count} sample)"), untrainableClasses.Count);

            if (viableClassCount < 2)
            {
                result.IsValid = false;
                // Drop the imbalance advice collected just before this. It suggests oversampling and
                // shorter time limits, which are answers to "training will be unstable" — not to
                // "there is nothing left to tell apart". Two competing explanations for one rejection
                // is worse than one correct explanation.
                result.Suggestions.Clear();
                result.Warnings.Clear();
                result.ErrorMessage =
                    $"Only {viableClassCount} class has enough samples to train on: " +
                    $"{starved} {(untrainableClasses.Count > 1 ? "have" : "has")} " +
                    $"fewer than {UNTRAINABLE_PER_CLASS} samples. " +
                    "A class needs at least one row in the training set and one in the test set. With a " +
                    "single sample it can only be in one of them, so the model cannot be evaluated on it — " +
                    "and here that leaves no second class to classify against.";
                result.Suggestions.Add("Class distribution:");
                foreach (var c in classCounts.Take(MaxClassesListed))
                {
                    result.Suggestions.Add($"   '{c.Class}': {c.Count} samples ({(double)c.Count / totalSamples:P1})");
                }
                if (classCounts.Count > MaxClassesListed)
                    result.Suggestions.Add($"   … and {classCounts.Count - MaxClassesListed} more classes");
                result.Suggestions.Add("");
                result.Suggestions.Add("🔧 Options:");
                result.Suggestions.Add($"   1. Collect more samples for the rare class (target: ≥{RECOMMENDED_PER_CLASS})");
                result.Suggestions.Add("   2. If the rare class is what you want to find, use --task anomaly-detection");
                return;
            }

            result.Warnings.Add(
                $"🔴 {starved} — too few samples to appear in both the train and test sets");
            result.Warnings.Add(
                $"   Training continues on the remaining {viableClassCount} classes, but the model will not " +
                "learn or be evaluated on the class(es) above");
            result.Suggestions.Add($"💡 Collect more samples for the rare class (target: ≥{RECOMMENDED_PER_CLASS}) or drop it from the data");
        }

        var classesBelow5 = classCounts.Where(c => c.Count < MINIMUM_PER_CLASS).ToList();
        var classesBelow15 = classCounts.Where(c => c.Count < RECOMMENDED_PER_CLASS).ToList();

        if (classesBelow5.Count > 0)
        {
            result.Warnings.Add($"🔴 Training at risk: {classesBelow5.Count} of {classCount} classes have fewer than {MINIMUM_PER_CLASS} samples");
            foreach (var c in classesBelow5.Take(MaxClassesListed))
            {
                result.Warnings.Add($"   Class '{c.Class}': {c.Count} samples");
            }
            if (classesBelow5.Count > MaxClassesListed)
                result.Warnings.Add($"   … and {classesBelow5.Count - MaxClassesListed} more");
            result.Warnings.Add($"   Total dataset: {totalSamples} rows, {classCount} classes");
            result.Warnings.Add("");
            result.Warnings.Add("   Cross-validation folds will likely have empty classes; metrics that need both (AUC) go undefined there");
            result.Warnings.Add("");
            result.Suggestions.Add("🔧 For datasets with rare classes:");
            result.Suggestions.Add($"   1. Collect more data (target: ≥{RECOMMENDED_PER_CLASS} samples per class, ≥{classCount * RECOMMENDED_PER_CLASS} total)");
            result.Suggestions.Add("   2. Merge similar classes to reduce class count");
            result.Suggestions.Add("   3. Remove classes with very few samples");
            result.Suggestions.Add("   4. Use --time 30 to limit training complexity");
        }
        else if (classesBelow15.Count > 0)
        {
            result.Warnings.Add($"🟡 Training may be unstable: {classesBelow15.Count} of {classCount} classes have fewer than {RECOMMENDED_PER_CLASS} samples");
            result.Warnings.Add($"   Smallest class '{smallestClass.Class}': {smallestClass.Count} samples");
            result.Warnings.Add($"   Total dataset: {totalSamples} rows, {classCount} classes");
            result.Suggestions.Add($"💡 Target: ≥{RECOMMENDED_PER_CLASS} samples per class for stable training");
        }
    }

    /// <summary>
    /// Finds columns that have variation (not constant)
    /// </summary>
    private static List<string> FindColumnsWithVariation(string dataFile, string[] columnNames, string[] dataLines)
    {
        var columnsWithVariation = new List<(string Name, int UniqueCount, double Min, double Max)>();

        for (int colIndex = 0; colIndex < columnNames.Length; colIndex++)
        {
            var columnName = columnNames[colIndex];
            var values = new List<double>();

            foreach (var line in dataLines)
            {
                var cells = CsvFieldParser.ParseFields(line);
                if (colIndex < cells.Length && double.TryParse(cells[colIndex], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var value))
                {
                    values.Add(value);
                }
            }

            if (values.Count > 0)
            {
                var uniqueCount = values.Distinct().Count();
                if (uniqueCount > 1) // Has variation
                {
                    var min = values.Min();
                    var max = values.Max();
                    columnsWithVariation.Add((columnName, uniqueCount, min, max));
                }
            }
        }

        // Return columns sorted by variation (unique count)
        return columnsWithVariation
            .OrderByDescending(c => c.UniqueCount)
            .Select(c => $"{c.Name} (min={c.Min:F1}, max={c.Max:F1})")
            .ToList();
    }

    /// <summary>
    /// Checks if dataset has sufficient samples for the number of features
    /// </summary>
    private static void CheckDatasetSize(string dataFile, DataQualityResult result, bool readsFeatureColumns, bool isSeries = false)
    {
        try
        {
            // Read file with UTF-8 encoding
            string? firstLine;
            using (var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                firstLine = reader.ReadLine();
            }

            if (string.IsNullOrEmpty(firstLine))
            {
                return; // Already handled by label validation
            }

            var columnCount = CsvFieldParser.ParseFields(firstLine).Length;
            var featureCount = columnCount - 1; // Exclude label column
            var allLines = File.ReadAllLines(dataFile, System.Text.Encoding.UTF8);
            var sampleCount = allLines.Skip(1).Count(line => TableRows.IsRow(line, columnCount)); // Exclude header and blank lines

            if (sampleCount <= 0)
            {
                return; // Already handled by label validation
            }

            // Absolute minimum row count check
            const int CRITICAL_MINIMUM = 10;
            const int RECOMMENDED_MINIMUM = 30;

            if (sampleCount < CRITICAL_MINIMUM)
            {
                result.Warnings.Add($"🔴 Critically small dataset: only {sampleCount} rows");
                result.Warnings.Add($"   Minimum recommended: {CRITICAL_MINIMUM} rows for any ML task");
                // A series is not split into train and test rows: it holds out its last `horizon` points, and training says how many points that and the window need.
                if (!isSeries)
                    result.Warnings.Add("   Train/Test split may produce empty test sets, causing metric calculation failures");
                result.Warnings.Add("");
                result.Suggestions.Add($"💡 Collect at least {RECOMMENDED_MINIMUM}+ rows before training");
            }
            else if (sampleCount < RECOMMENDED_MINIMUM)
            {
                result.Warnings.Add($"🟡 Very small dataset: {sampleCount} rows");
                result.Warnings.Add($"   Recommended minimum: {RECOMMENDED_MINIMUM} rows for reliable results");
                result.Warnings.Add("   Model performance may be unreliable with limited data");
            }

            if (!readsFeatureColumns)
                return;

            // Statistical rule of thumb: minimum 10× features
            var recommendedMin = featureCount * 10;

            if (sampleCount < recommendedMin)
            {
                var ratio = (double)sampleCount / recommendedMin;
                result.Warnings.Add(
                    $"⚠ Small dataset detected: {sampleCount} samples for {featureCount} features");
                result.Warnings.Add(
                    $"   Statistical rule of thumb: minimum {recommendedMin} samples (10× features)");
                result.Warnings.Add(
                    $"   Current dataset is {ratio:P0} of recommended minimum");
                result.Warnings.Add(
                    $"   Model performance may be poor due to insufficient data");
                result.Warnings.Add("");
                result.Suggestions.Add("💡 Consider:");
                result.Suggestions.Add($"   1. Collect more data (target: ≥{recommendedMin} samples)");
                result.Suggestions.Add("   2. Reduce feature count through feature selection");
                result.Suggestions.Add("   3. Use simpler models or increase regularization");
            }
            else if (sampleCount < recommendedMin * 2)
            {
                result.Warnings.Add(
                    $"⚠ Borderline dataset size: {sampleCount} samples for {featureCount} features");
                result.Warnings.Add(
                    $"   Recommended: ≥{recommendedMin * 2} samples for robust model");
                result.Warnings.Add(
                    $"   Performance may improve with more data");
            }
        }
        catch
        {
            // Non-critical check, ignore errors
        }
    }

}

/// <summary>
/// Result of data quality validation
/// </summary>
public class DataQualityResult
{
    public bool IsValid { get; set; }
    public string? ErrorMessage { get; set; }
    public List<string> Warnings { get; set; } = new();
    public List<string> Suggestions { get; set; } = new();

    /// <summary>
    /// Number of unique classes/values in label column (for classification tasks)
    /// </summary>
    public int UniqueClassCount { get; set; }

    /// <summary>
    /// Class distribution for classification tasks (class name -> sample count)
    /// </summary>
    public Dictionary<string, int>? ClassDistribution { get; set; }

    /// <summary>
    /// Ratio of majority to minority class (e.g., 10.0 means 10:1 imbalance)
    /// </summary>
    public double ImbalanceRatio { get; set; }
}
