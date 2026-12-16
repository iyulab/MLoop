using System.Globalization;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// A row with an empty label is not scored, by any command that scores a labeled file: the figures are those of the same file
/// without it. Every unlabeled row here looks like the positive class, so one counted as a negative is a mistake of the model.
/// </summary>
[Collection("FileSystem")]
public class UnlabeledRowsSeamTests : IDisposable
{
    private const int Unlabeled = 40;
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-unlabeled-rows-tests", Guid.NewGuid().ToString("N"));

    public UnlabeledRowsSeamTests() => Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    [Theory]
    [InlineData("binary-classification", "no", "yes")]
    [InlineData("binary-classification", "0", "1")]
    [InlineData("binary-classification", "NG", "OK")]
    [InlineData("multiclass-classification", "1", "2", "3")]
    [InlineData("multiclass-classification", "a", "b", "c")]
    [InlineData("regression")]
    public async Task TheScoreIsThatOfTheLabeledRows(string task, params string[] classes)
    {
        var (labeled, mixed) = WriteTables(classes);
        var (modelPath, experiment) = await TrainAsync(labeled, task);
        var engine = new EvaluationEngine();

        var expected = await engine.EvaluateAsync(modelPath, labeled, "label", task, trainedSchema: experiment.Config.InputSchema);
        var answered = await engine.EvaluateAsync(modelPath, mixed, "label", task, trainedSchema: experiment.Config.InputSchema);

        Assert.Equal(expected.Metrics.OrderBy(m => m.Key), answered.Metrics.OrderBy(m => m.Key));
        if (expected.Confusion is { } confusion)
            Assert.Equal(confusion.Counts.Select(r => r.Sum()), answered.Confusion!.Counts.Select(r => r.Sum()));

        // The row-by-row comparison, and the rows a slice is said to have
        var losses = await engine.RowLossesAsync(modelPath, mixed, "label", task, experiment.Config.InputSchema, null, default);
        Assert.Equal(File.ReadLines(labeled).Count() - 1, losses!.Value.Losses.Length);
        var slices = await EvaluationSlices.EvaluateAsync(engine, "site", mixed, modelPath, experiment, weightColumn: null);
        Assert.Equal(File.ReadLines(labeled).Count() - 1, slices.Sum(s => s.Rows));

        Assert.Equal(Unlabeled, await LabeledRows.CountUnlabeledAsync(mixed, "label", task));
        Assert.Contains($"{Unlabeled} row(s)", await LabeledRows.NoteAsync(mixed, "label", task));
        Assert.Null(await LabeledRows.NoteAsync(labeled, "label", task));
    }

    [Fact]
    public async Task ExplainDrawsItsRowsFromTheLabeledOnes()
    {
        var (labeled, mixed) = WriteTables(["no", "yes"]);
        var (modelPath, experiment) = await TrainAsync(labeled, "binary-classification");

        var expected = await ModelExplanation.ExplainAsync(new EvaluationEngine(), modelPath, labeled, experiment, null, repeats: 1);
        var answered = await ModelExplanation.ExplainAsync(new EvaluationEngine(), modelPath, mixed, experiment, null, repeats: 1);

        Assert.Equal(expected.Rows, answered.Rows);
        Assert.Equal(expected.Baseline, answered.Baseline);
    }

    [Fact]
    public async Task AFileWithNoLabelAtAllIsRefused()
    {
        var (labeled, _) = WriteTables(["no", "yes"]);
        var (modelPath, experiment) = await TrainAsync(labeled, "binary-classification");
        var empty = Path.Combine(_tempDir, "empty.csv");
        File.WriteAllLines(empty, ["a,b,site,label", "0.1,0.2,s1,", "0.9,0.2,s2,"]);

        var refusal = await Assert.ThrowsAsync<MissingLabelsException>(() => new EvaluationEngine().EvaluateAsync(
            modelPath, empty, "label", "binary-classification", trainedSchema: experiment.Config.InputSchema));

        Assert.Contains("'label'", refusal.Message);
    }

    /// <summary>A value that is no class of the model is not counted as one, also when the file holds only it and one class.</summary>
    [Theory]
    [InlineData("no", "yes")]
    [InlineData("NG", "OK")]
    public async Task AValueThatIsNoClassIsRefused_AndAnotherCaseOfTheHeaderIsNot(string negative, string positive)
    {
        var (labeled, mixed) = WriteTables([negative, positive]);
        var (modelPath, experiment) = await TrainAsync(labeled, "binary-classification");
        var lines = File.ReadAllLines(labeled);
        var file = Path.Combine(_tempDir, "other.csv");
        async Task<Dictionary<string, double>> Evaluate() => new((await new EvaluationEngine().EvaluateAsync(
            modelPath, file, "label", "binary-classification", trainedSchema: experiment.Config.InputSchema)).Metrics);

        File.WriteAllLines(file, lines.Select(l => l.EndsWith("," + negative, StringComparison.Ordinal) ? l[..^negative.Length] + "maybe" : l));
        var refusal = await Assert.ThrowsAsync<UnreadableLabelException>(Evaluate);
        Assert.Contains("'maybe'", refusal.Message);
        Assert.Contains($"({negative}, {positive})", refusal.Message);

        File.WriteAllLines(file, lines.Select(l => string.Join(',', l.Split(',')[1..])));
        Assert.Contains("the model reads: a.", (await Assert.ThrowsAsync<MLoop.Core.Data.ColumnLayoutException>(Evaluate)).Message);

        File.WriteAllLines(file, File.ReadAllLines(mixed).Select((l, i) => i == 0 ? "A,b,site,Label" : l));
        var expected = await new EvaluationEngine().EvaluateAsync(
            modelPath, mixed, "label", "binary-classification", trainedSchema: experiment.Config.InputSchema);
        Assert.Equal(expected.Metrics.OrderBy(m => m.Key), (await Evaluate()).OrderBy(m => m.Key));
        Assert.Contains($"{Unlabeled} row(s)", await LabeledRows.NoteAsync(file, "label", "binary-classification"));
    }

    /// <summary>The same classes written another way score as they do written as in training; nothing is matched by the order of the values.</summary>
    [Theory]
    [InlineData("0", "1", "0", "1.0")]
    [InlineData("0", "1", "0.00", "1")]
    [InlineData("1", "2", "1.0", "2")]
    [InlineData("no", "yes", "no ", "yes ")]
    [InlineData("bad", "good", "BAD", " Good")]
    public async Task AClassWrittenAnotherWayIsTheClass(string negative, string positive, string negativeAs, string positiveAs)
    {
        var (labeled, _) = WriteTables([negative, positive]);
        var (modelPath, experiment) = await TrainAsync(labeled, "binary-classification");
        var lines = File.ReadAllLines(labeled);
        var file = Path.Combine(_tempDir, "other.csv");
        string As(string line, string no, string yes) => line.EndsWith("," + negative, StringComparison.Ordinal)
            ? line[..^negative.Length] + no : line[..^positive.Length] + yes;
        async Task<Dictionary<string, double>> Evaluate(string path) => new((await new EvaluationEngine().EvaluateAsync(
            modelPath, path, "label", "binary-classification", trainedSchema: experiment.Config.InputSchema)).Metrics);

        // One row in three as in training: the two ways stand in one file.
        File.WriteAllLines(file, lines.Select((l, i) => i == 0 || i % 3 == 0 ? l : As(l, negativeAs, positiveAs)));
        Assert.Equal((await Evaluate(labeled)).OrderBy(m => m.Key), (await Evaluate(file)).OrderBy(m => m.Key));

        File.WriteAllLines(file, lines.Select((l, i) => i == 0 ? l : As(l, "cancelled", "active")));
        Assert.Contains("'active'", (await Assert.ThrowsAsync<UnreadableLabelException>(() => Evaluate(file))).Message);

        File.WriteAllLines(file, lines.Select(l => l[..l.LastIndexOf(',')]));
        Assert.Contains("no label column 'label'", (await Assert.ThrowsAsync<MissingLabelsException>(() => Evaluate(file))).Message);
    }

    /// <summary>A slice scores every row it counts, also one whose first value is a quoted <c>//…</c>, which without the quotes is a note.</summary>
    [Theory]
    [InlineData("owner", 7)]
    [InlineData("owner", 1)]
    [InlineData("# owner", 7)]
    [InlineData("//owner", 7)]
    public async Task ASliceScoresTheRowsWhoseFirstValueIsQuoted(string column, int every)
    {
        var (labeled, _) = WriteTables(["no", "yes"]);
        var (modelPath, experiment) = await TrainAsync(labeled, "binary-classification");
        var file = Path.Combine(_tempDir, "quoted.csv");
        File.WriteAllLines(file, File.ReadLines(labeled).Select((l, i) => i == 0 ? $"\"{column}\",{l}" : i % every == 0 ? $"\"//srv\",{l}" : $"web,{l}"));

        var engine = new EvaluationEngine();
        var expected = await EvaluationSlices.EvaluateAsync(engine, "site", labeled, modelPath, experiment, weightColumn: null);
        var answered = await EvaluationSlices.EvaluateAsync(engine, "site", file, modelPath, experiment, weightColumn: null);

        Assert.All(answered, slice => Assert.Null(slice.Error));
        Assert.Equal(expected.Select(s => (s.Value, s.Rows, s.Confusion!.Counts.Sum(r => r.Sum()))),
            answered.Select(s => (s.Value, s.Rows, s.Confusion!.Counts.Sum(r => r.Sum()))));
        Assert.Equal(expected.SelectMany(s => s.Metrics!.OrderBy(m => m.Key)), answered.SelectMany(s => s.Metrics!.OrderBy(m => m.Key)));
    }

    /// <summary>A series keeps its rows: one left out would close up the time between its neighbours.</summary>
    [Fact]
    public async Task ASeriesKeepsItsRows()
    {
        var (_, mixed) = WriteTables([]);

        Assert.Equal(0, await LabeledRows.CountUnlabeledAsync(mixed, "label", "forecasting"));
    }

    private (string Labeled, string Mixed) WriteTables(string[] classes)
    {
        var random = new Random(5);
        string Row(double a, string label) => string.Join(",", a.ToString("F4", CultureInfo.InvariantCulture),
            random.NextDouble().ToString("F4", CultureInfo.InvariantCulture), random.Next(2) == 0 ? "s1" : "s2", label);
        string Label(double a) => classes.Length switch
        {
            0 => (10 * a).ToString("F3", CultureInfo.InvariantCulture),
            2 => classes[a > 0.6 ? 1 : 0],
            _ => classes[a > 0.75 ? 2 : a > 0.45 ? 1 : 0],
        };
        var rows = Enumerable.Range(0, 300).Select(_ => random.NextDouble()).Select(a => Row(a, Label(a))).ToList();
        var labeled = Path.Combine(_tempDir, "labeled.csv");
        File.WriteAllLines(labeled, ["a,b,site,label", .. rows]);
        for (var i = 0; i < Unlabeled; i++)
            rows.Insert(i * 7, Row(0.95, ""));
        var mixed = Path.Combine(_tempDir, "mixed.csv");
        File.WriteAllLines(mixed, ["a,b,site,label", .. rows]);
        return (labeled, mixed);
    }

    private async Task<(string ModelPath, ExperimentData Experiment)> TrainAsync(string csv, string task)
    {
        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _tempDir);
        var originalOut = Console.Out;
        Console.SetOut(new StringWriter());
        try
        {
            var result = await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
            {
                ModelName = "unlabeled",
                DataFile = csv,
                LabelColumn = "label",
                Task = task,
                TimeLimitSeconds = 60,
                MaxTrials = 3,
            }, progress: null, CancellationToken.None);
            return (Path.Combine(store.GetExperimentPath("unlabeled", result.ExperimentId), ExperimentLayout.ModelFileName),
                await store.LoadAsync("unlabeled", result.ExperimentId, CancellationToken.None));
        }
        finally
        {
            Console.SetOut(originalOut);
        }
    }
}
