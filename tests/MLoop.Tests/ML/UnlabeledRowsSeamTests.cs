using System.Globalization;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;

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

        var refusal = await Assert.ThrowsAsync<UnreadableLabelException>(() => new EvaluationEngine().EvaluateAsync(
            modelPath, empty, "label", "binary-classification", trainedSchema: experiment.Config.InputSchema));

        Assert.Contains("'label'", refusal.Message);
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
