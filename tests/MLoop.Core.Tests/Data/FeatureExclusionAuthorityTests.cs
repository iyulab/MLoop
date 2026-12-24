using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Data;

/// <summary>
/// The featurization-exclusion decision (DateTime / sparse / constant / identifier) is data-dependent, so it has
/// exactly one authority — <see cref="CsvDataLoader.DetermineExcludedColumns"/> — and every slice of
/// a run consumes that one decision.
/// </summary>
/// <remarks>
/// The regression these tests pin: a <em>near-constant</em> column — two distinct values across the
/// full file, the minority appearing in only a couple of rows — is genuinely constant inside one
/// train/test partition and not the other. Re-deriving the exclusion set per partition therefore
/// produces different feature widths, and the pipeline fitted on one width fails on the other with
/// "Schema mismatch for feature column 'Features': expected Vector&lt;Single, 30&gt;, got
/// Vector&lt;Single, 29&gt;". Synthetic imbalance fixtures never caught this because none of them
/// contained a column that only some partitions flatten.
/// </remarks>
public class FeatureExclusionAuthorityTests : IDisposable
{
    private readonly string _tempDirectory;
    private readonly MLContext _mlContext;
    private readonly CsvDataLoader _loader;

    public FeatureExclusionAuthorityTests()
    {
        _tempDirectory = Path.Combine(Path.GetTempPath(), $"MLoopExclusion_{Guid.NewGuid()}");
        Directory.CreateDirectory(_tempDirectory);
        _mlContext = new MLContext(seed: 42);
        _loader = new CsvDataLoader(_mlContext);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDirectory))
        {
            Directory.Delete(_tempDirectory, recursive: true);
        }
        GC.SuppressFinalize(this);
    }

    [Fact]
    public void AColumnTheCallerAlreadyExcluded_IsNotNarratedAgainByTheLoad()
    {
        var lines = new List<string> { "keep,event_date,label" };
        for (int i = 0; i < 40; i++)
            lines.Add($"{i},2024-01-{(i % 28) + 1:D2},{i % 2}");
        var csvPath = CreateCsv("narration.csv", lines);

        var said = new List<string>();
        var loader = new CsvDataLoader(_mlContext, said.Add);
        loader.LoadData(csvPath, "label", "binary-classification", featureExclusions: ["event_date"]);
        Assert.DoesNotContain(said, m => m.Contains("Removed excluded column", StringComparison.Ordinal));   // announced where it was decided

        // The partner: a load that decides for itself still says what it removed, so the line is not simply gone.
        said.Clear();
        loader.LoadData(csvPath, "label", "binary-classification");
        Assert.Contains(said, m => m.Contains("event_date", StringComparison.Ordinal));
    }

    [Fact]
    public void DetermineExcludedColumns_ReportsEachReason()
    {
        var lines = new List<string> { "keep,constant_col,sparse_col,event_date,customer_id,label" };
        for (int i = 0; i < 40; i++)
        {
            // sparse_col carries a value in 1 of 40 rows (97.5% missing → over the 90% threshold)
            var sparse = i == 0 ? "7" : "";
            lines.Add($"{i},SAME,{sparse},2024-01-{(i % 28) + 1:D2},C{i:D4}-X,{i % 2}");
        }
        var csvPath = CreateCsv("reasons.csv", lines);

        var excluded = CsvDataLoader.DetermineExcludedColumns(csvPath, "label", _ => { });

        Assert.Equal(SchemaDataTypes.ExcludedDateTime, ReasonFor(excluded, "event_date"));
        Assert.Equal(SchemaDataTypes.ExcludedSparse, ReasonFor(excluded, "sparse_col"));
        Assert.Equal(SchemaDataTypes.ExcludedConstant, ReasonFor(excluded, "constant_col"));
        Assert.Equal(SchemaDataTypes.ExcludedIdentifier, ReasonFor(excluded, "customer_id"));
        Assert.DoesNotContain(excluded, c => c.Name == "keep");
        Assert.DoesNotContain(excluded, c => c.Name == "label");
    }

    /// <summary>
    /// The decision asks the rules over one file; a load without a decision removes the columns rule by rule, each over what the last one
    /// left. Both must end at the same columns, a table that a rule leaves with one column included (its blank line is then a row).
    /// </summary>
    [Theory]
    [InlineData("list,when,empty,same,code,kept,label")]
    [InlineData("list,when,empty,same,code,label")]
    [InlineData("empty,same,label")]
    [InlineData("when,same")]
    [InlineData("same,same,kept,label")]
    public void DetermineExcludedColumns_DropsWhatTheRemovalChainDrops(string header)
    {
        var names = header.Split(',');
        var lines = new List<string> { header };
        for (int i = 0; i < 60; i++)
        {
            lines.Add(string.Join(',', names.Select(name => name switch
            {
                "list" => "\"[1, 2]\"",
                "when" => $"2024-01-{(i % 28) + 1:D2}",
                "empty" => i == 7 ? "x" : "",
                "same" => "k",
                "code" => $"id{i}",
                _ => (i % 7).ToString(),
            })));
            if (i == 30)
                lines.Add("");
        }
        var csvPath = CreateCsv("chain.csv", lines);
        var decidedSaid = new List<string>();
        var chainSaid = new List<string>();

        var decided = CsvDataLoader.DetermineExcludedColumns(csvPath, "label", decidedSaid.Add);

        var path = CsvDataLoader.RemoveStructuredColumns(csvPath, "label", log: chainSaid.Add);
        path = CsvDataLoader.RemoveDateTimeColumns(path, "label", chainSaid.Add);
        path = CsvDataLoader.RemoveSparseColumns(path, "label", log: chainSaid.Add);
        path = CsvDataLoader.RemoveConstantColumns(path, "label", chainSaid.Add);
        path = CsvDataLoader.RemoveIdentifierColumns(path, "label", log: chainSaid.Add);
        var left = File.ReadLines(path).First().Split(',');

        Assert.NotEmpty(decided);
        Assert.Equal(names.Except(left), decided.Select(c => c.Name).Distinct().OrderBy(name => Array.IndexOf(names, name)));
        Assert.Equal(chainSaid, decidedSaid);
    }

    [Fact]
    public void DetermineExcludedColumns_ListInEveryRow_IsStructured_NotTextNorIdentifier()
    {
        // A Parquet list column arrives as JSON text, one list per row. Read as text it became a
        // TF-IDF "Text Feature" of brackets and digits; a whitespace-free distinct one would even
        // have been called an identifier, which names the wrong reason.
        var lines = new List<string> { "keep,scores,meta,note,label" };
        for (int i = 0; i < 40; i++)
            lines.Add($"{i},\"[{i},{i + 1},{i % 3}]\",\"{{\"\"k\"\":{i}}}\",\"[draft] row {i % 4}\",{i % 2}");
        var csvPath = CreateCsv("structured.csv", lines);

        var messages = new List<string>();
        var excluded = CsvDataLoader.DetermineExcludedColumns(csvPath, "label", messages.Add);

        Assert.Equal(SchemaDataTypes.ExcludedStructured, ReasonFor(excluded, "scores"));
        Assert.Equal(SchemaDataTypes.ExcludedStructured, ReasonFor(excluded, "meta"));
        // Bracketed text that is not JSON is language, not structure.
        Assert.DoesNotContain(excluded, c => c.Name == "note");
        Assert.Contains(messages, m => m.Contains("'scores'") && m.Contains("list"));
    }

    [Fact]
    public void LoadData_DropsAStructuredColumn_FromTheFeatures()
    {
        // The removal chain itself, not only the decision: the loaded view has no such column.
        var lines = new List<string> { "x,scores,label" };
        for (int i = 0; i < 40; i++)
            lines.Add($"{i},\"[{i},{i * 2}]\",{i % 2}");
        var csvPath = CreateCsv("structured-load.csv", lines);

        var data = _loader.LoadData(csvPath, "label");

        Assert.Null(data.Schema.GetColumnOrNull("scores"));
    }

    [Fact]
    public void DetermineExcludedColumns_ProtectedColumn_IsNeverAnIdentifier()
    {
        // A recommendation's user column is one-row-per-user in a small file — exactly the shape the
        // identifier rule detects — and dropping it would remove the column the task is built on.
        var lines = new List<string> { "user,score,label" };
        for (int i = 0; i < 40; i++)
            lines.Add($"U{i:D3},{i * 1.5},{i % 2}");
        var csvPath = CreateCsv("protected.csv", lines);

        var unprotected = CsvDataLoader.DetermineExcludedColumns(csvPath, "label", _ => { });
        var protectedRun = CsvDataLoader.DetermineExcludedColumns(csvPath, "label", _ => { }, new[] { "user" });

        Assert.Equal(SchemaDataTypes.ExcludedIdentifier, ReasonFor(unprotected, "user"));
        Assert.Empty(protectedRun);
    }

    [Fact]
    public void LoadData_WithSharedExclusions_DropsTheIdentifierFromEveryPartition()
    {
        // The identifier rule is data-dependent like the other three, so it goes through the same
        // authority: the decision is taken once on the full file and both partitions apply it —
        // neither partition re-runs the rule on its own (smaller) slice.
        var header = "customer_id,f1,label";
        var full = new List<string> { header };
        for (int i = 0; i < 60; i++)
            full.Add($"C{i:D4}-X,{i % 7},{i % 2}");
        var fullPath = CreateCsv("id_full.csv", full);
        var trainPath = CreateCsv("id_train.csv", full.Take(41));
        var testPath = CreateCsv("id_test.csv", new[] { header }.Concat(full.Skip(41)));

        var exclusions = CsvDataLoader.DetermineExcludedColumns(fullPath, "label", _ => { })
            .Select(c => c.Name).ToList();

        var train = _loader.LoadData(trainPath, "label", "binary-classification", null, exclusions);
        var test = _loader.LoadData(testPath, "label", "binary-classification", null, exclusions);

        Assert.Contains("customer_id", exclusions);
        Assert.DoesNotContain("customer_id", ColumnNames(train));
        Assert.DoesNotContain("customer_id", ColumnNames(test));
        Assert.Equal(ColumnNames(train), ColumnNames(test));
    }

    [Fact]
    public void DetermineExcludedColumns_NothingToDrop_ReturnsEmpty()
    {
        var csvPath = CreateCsv("clean.csv", new[]
        {
            "a,b,label",
            "1,10,0",
            "2,20,1",
            "3,30,0"
        });

        Assert.Empty(CsvDataLoader.DetermineExcludedColumns(csvPath, "label", _ => { }));
    }

    [Fact]
    public void DetermineExcludedColumns_NearConstantColumn_DisagreesBetweenPartitions()
    {
        // Documents *why* the authority exists: the same rule, applied to two slices of one dataset,
        // legitimately reaches two different answers.
        var (trainPath, testPath) = CreateNearConstantSplit();

        var trainDecision = CsvDataLoader.DetermineExcludedColumns(trainPath, "label", _ => { });
        var testDecision = CsvDataLoader.DetermineExcludedColumns(testPath, "label", _ => { });

        Assert.Contains(trainDecision, c => c.Name == "near_constant");
        Assert.DoesNotContain(testDecision, c => c.Name == "near_constant");
    }

    [Fact]
    public void LoadData_WithSharedExclusions_GivesPartitionsTheSameSchema()
    {
        var (trainPath, testPath) = CreateNearConstantSplit();
        var fullPath = Path.Combine(_tempDirectory, "full.csv");
        File.WriteAllLines(fullPath,
            File.ReadAllLines(trainPath).Concat(File.ReadAllLines(testPath).Skip(1)));

        // One decision, taken from the full dataset, handed to both partitions.
        var exclusions = CsvDataLoader.DetermineExcludedColumns(fullPath, "label", _ => { })
            .Select(c => c.Name).ToList();

        var train = _loader.LoadData(trainPath, "label", "binary-classification", null, exclusions);
        var test = _loader.LoadData(testPath, "label", "binary-classification", null, exclusions);

        Assert.Equal(ColumnNames(train), ColumnNames(test));
        Assert.Contains("near_constant", ColumnNames(train));
    }

    [Fact]
    public void LoadData_WithoutSharedExclusions_PartitionSchemasDiverge()
    {
        // The pre-fix behaviour, kept as the negative control: each partition decides for itself and
        // the train view loses a column the test view keeps. Feeding these two into one pipeline is
        // the reported crash.
        var (trainPath, testPath) = CreateNearConstantSplit();

        var train = _loader.LoadData(trainPath, "label", "binary-classification");
        var test = _loader.LoadData(testPath, "label", "binary-classification");

        Assert.DoesNotContain("near_constant", ColumnNames(train));
        Assert.Contains("near_constant", ColumnNames(test));
    }

    [Fact]
    public void LoadData_WithEmptyExclusionSet_KeepsEveryColumn()
    {
        // An explicit "nothing is excluded" decision must be honoured, not treated as "undecided" —
        // otherwise the loader would quietly fall back to deciding for itself.
        var (trainPath, _) = CreateNearConstantSplit();

        var train = _loader.LoadData(trainPath, "label", "binary-classification", null, Array.Empty<string>());

        Assert.Contains("near_constant", ColumnNames(train));
    }

    [Fact]
    public void LoadData_NumericNearConstant_SharedExclusionsKeepFeatureWidthEqual()
    {
        // The reported crash is about the *merged* feature vector, and InferColumns only merges
        // adjacent numeric columns — a text near-constant column changes the column list without
        // changing Vector<Single, N>. This is the numeric shape, which is what actually produced
        // "expected Vector<Single, 7>, got Vector<Single, 8>" on 0.29.0.
        var (trainPath, testPath) = CreateNearConstantSplit(nearConstantValues: ("0", "1"));

        var exclusions = new List<string>(); // full data has two values → nothing excluded

        var train = _loader.LoadData(trainPath, "label", "binary-classification", null, exclusions);
        var test = _loader.LoadData(testPath, "label", "binary-classification", null, exclusions);

        Assert.Equal(FeatureWidth(train), FeatureWidth(test));
    }

    /// <summary>
    /// Total width of the numeric feature space: vector columns count for their size, scalars for one.
    /// This is the quantity ML.NET compares when it reports a "Schema mismatch for feature column".
    /// </summary>
    private static int FeatureWidth(Microsoft.ML.IDataView view) =>
        view.Schema
            .Where(c => c.Name != "label")
            .Sum(c => c.Type is Microsoft.ML.Data.VectorDataViewType vector ? vector.Size : 1);

    /// <summary>
    /// Builds a train/test pair where "near_constant" holds a single value in the train partition and
    /// two values in the test partition — the shape a stratified split produces when the off-value
    /// rows land on one side.
    /// </summary>
    private (string TrainPath, string TestPath) CreateNearConstantSplit(
        (string Common, string Rare)? nearConstantValues = null)
    {
        var (common, rare) = nearConstantValues ?? ("A", "B");
        var header = "f1,near_constant,label";
        var suffix = common + rare;

        var train = new List<string> { header };
        for (int i = 0; i < 60; i++)
            train.Add($"{i},{common},{i % 2}");

        var test = new List<string> { header };
        for (int i = 0; i < 20; i++)
            test.Add($"{i},{(i < 2 ? rare : common)},{i % 2}");

        return (CreateCsv($"train_{suffix}.csv", train), CreateCsv($"test_{suffix}.csv", test));
    }

    private static string ReasonFor(IReadOnlyList<ExcludedColumn> excluded, string name) =>
        excluded.Single(c => c.Name == name).Reason;

    private static string[] ColumnNames(Microsoft.ML.IDataView view) =>
        view.Schema.Select(c => c.Name).ToArray();

    private string CreateCsv(string fileName, IEnumerable<string> lines)
    {
        var path = Path.Combine(_tempDirectory, fileName);
        File.WriteAllLines(path, lines);
        return path;
    }
}
