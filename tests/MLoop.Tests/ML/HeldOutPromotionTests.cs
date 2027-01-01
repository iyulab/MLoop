using System.Globalization;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// Two runs over one file hold out the same rows: the promotion pairs them there, and a model that only happened to score higher stays in
/// staging. Where the rows differ, or a model no longer answers as it did when it was measured, the recorded scores decide and say so.
/// </summary>
[Collection("FileSystem")]
public class HeldOutPromotionTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-held-out-promotion", Guid.NewGuid().ToString("N"));
    private readonly string _before = Directory.GetCurrentDirectory();
    private readonly FileSystemManager _files = new();
    private readonly ExperimentStore _store;
    private readonly ModelRegistry _registry;

    public HeldOutPromotionTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
        Directory.SetCurrentDirectory(_root);
        var project = new ProjectDiscovery(_files);
        _store = new ExperimentStore(_files, project);
        _registry = new ModelRegistry(_files, project, _store);
    }

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_before);
        if (Directory.Exists(_root))
            Directory.Delete(_root, true);
    }

    private string Write(string task, int rows = 600, int seed = 5)
    {
        var random = new Random(seed);
        var path = Path.Combine(_root, $"train-{rows}-{seed}.csv");
        using var file = new StreamWriter(path);
        file.WriteLine("weak,strong,lot,w,y");
        for (var i = 0; i < rows; i++)
        {
            double weak = random.NextDouble(), strong = random.NextDouble(), signal = 0.6 * weak + strong + 0.05 * random.NextDouble();
            var y = task switch
            {
                "regression" => signal.ToString("F4", CultureInfo.InvariantCulture),
                "binary-classification" => signal > 0.82 ? "yes" : "no",
                _ => signal > 1.05 ? "high" : signal > 0.6 ? "middle" : "low",
            };
            file.WriteLine(FormattableString.Invariant($"{weak:F4},{strong:F4},lot{i % 40},{1 + i % 3},{y}"));
        }
        return path;
    }

    // Without `strong` a model is left with little to go on; with it, it is plainly better on the very same rows.
    private async Task<TrainingResult> TrainAsync(
        string task, string data, bool strong, double split = 0.2, string? weight = null, string? group = null, string? metric = null, TrainerDescriptor? settings = null)
        => await new TrainingEngine(_files, _store).TrainAsync(new TrainingConfig
        {
            ModelName = "default",
            DataFile = data,
            LabelColumn = "y",
            Task = task,
            TestSplit = split,
            TimeLimitSeconds = 60,
            MaxTrials = 2,
            // One trial is the model: what a recorded setting trains again is that trial, not a blend it was part of.
            Ensemble = false,
            Metric = metric ?? (task == "regression" ? "r_squared" : "accuracy"),
            WeightColumn = weight,
            SplitGroup = group,
            Fixed = settings,
            ColumnOverrides = strong ? null : new Dictionary<string, string> { ["strong"] = "ignore" },
        }, null, TestContext.Current.CancellationToken);

    private Task<PromotionDecision> PromoteAsync(TrainingResult result, string task)
        => _registry.AutoPromoteAsync("default", result.ExperimentId, task == "regression" ? "r_squared" : "accuracy", cancellationToken: TestContext.Current.CancellationToken);

    [Theory]
    [InlineData("regression", null, null)]
    [InlineData("regression", "w", null)]
    [InlineData("binary-classification", null, null)]
    [InlineData("binary-classification", null, "lot")]
    [InlineData("multiclass-classification", null, null)]
    public async Task TheSameData_SplitTheSameWay_IsComparedRowByRow(string task, string? weight, string? group)
    {
        var data = Write(task);
        var first = await TrainAsync(task, data, strong: false, weight: weight, group: group);
        await _registry.PromoteAsync("default", first.ExperimentId, TestContext.Current.CancellationToken);

        // The same model again: no row tells the two apart, whatever the scores say.
        var again = await TrainAsync(task, data, strong: false, weight: weight, group: group);
        var kept = await PromoteAsync(again, task);
        Assert.False(kept.Promote);
        Assert.StartsWith($"it is not clearly better than production ({first.ExperimentId}) on the same ", kept.KeptReason);
        Assert.Contains("rows (the rows both held out)", kept.SameRows);

        // Other columns, the same rows: a model that reads more of them is compared there too, and goes in.
        var better = await TrainAsync(task, data, strong: true, weight: weight, group: group);
        var promoted = await PromoteAsync(better, task);
        Assert.True(promoted.Promote, promoted.KeptReason);
        Assert.StartsWith($"it is clearly better than production ({first.ExperimentId}) on the same ", promoted.SameRows);
        Assert.Null(promoted.RecordedScores);
        var history = await new MLoop.Ops.Services.FilePromotionManager(_root).GetHistoryAsync("default", TestContext.Current.CancellationToken);
        Assert.Contains(history, r => r.ExperimentId == better.ExperimentId && r.Comparison == promoted.SameRows);

        // The slot answers for itself: with production's experiment gone the rows are still paired.
        Directory.Delete(_store.GetExperimentPath("default", better.ExperimentId), true);
        var last = await TrainAsync(task, data, strong: true, weight: weight, group: group);
        Assert.Contains("(the rows both held out)", (await _registry.DecideAsync("default", last.ExperimentId, "accuracy", TestContext.Current.CancellationToken)).SameRows);
    }

    [Theory]
    [InlineData("other data")]
    [InlineData("other split")]
    [InlineData("threshold since")]
    [InlineData("no record")]
    public async Task WithoutTheSameRows_TheRecordedScoresDecide_AndSaySo(string difference)
    {
        const string task = "binary-classification";
        var data = Write(task);
        var first = await TrainAsync(task, data, strong: false);
        await _registry.PromoteAsync("default", first.ExperimentId, TestContext.Current.CancellationToken);
        var slot = _registry.GetProductionPath("default");
        if (difference == "threshold since")
            File.WriteAllText(Path.Combine(slot, ExperimentLayout.DecisionThresholdFileName), "{}");
        if (difference == "no record")
        {
            File.Delete(Path.Combine(slot, ExperimentLayout.ProductionRecordDirectory, ExperimentLayout.HeldOutLossesFileName));
            File.Delete(Path.Combine(_store.GetExperimentPath("default", first.ExperimentId), ExperimentLayout.HeldOutLossesFileName));
        }

        var second = await TrainAsync(task, difference == "other data" ? Write(task, seed: 6) : data, strong: true, split: difference == "other split" ? 0.3 : 0.2);
        var decision = await PromoteAsync(second, task);

        Assert.True(decision.Promote, decision.KeptReason);
        Assert.Null(decision.SameRows);
        Assert.StartsWith($"its recorded accuracy is better than production's ({first.ExperimentId}): ", decision.RecordedScores);
        Assert.Equal(decision.RecordedScores, decision.Comparison);
    }

    /// <summary>
    /// Both models answer "no" to nearly every row, so their wrong answers are the same rows; the one that ranks the rare rows higher is
    /// better at what the run was asked for.
    /// </summary>
    [Theory]
    [InlineData("auc")]
    [InlineData("auto")]
    public async Task WhereOneClassIsRare_ModelsChosenByTheirRanking_AreComparedByIt(string metric)
    {
        const string task = "binary-classification";
        var random = new Random(3);
        var data = Path.Combine(_root, "rare.csv");
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        File.WriteAllLines(data, Enumerable.Range(0, 8000).Select(_ =>
        {
            double weak = Normal(), strong = Normal(), p = 1 / (1 + Math.Exp(4.2 - 0.8 * weak - 0.9 * strong));
            return FormattableString.Invariant($"{weak:F4},{strong:F4},{(random.NextDouble() < p ? "yes" : "no")}");
        }).Prepend("weak,strong,y"));
        var first = await TrainAsync(task, data, strong: false, metric: metric);
        await _registry.PromoteAsync("default", first.ExperimentId, TestContext.Current.CancellationToken);

        var again = await _registry.DecideAsync("default", (await TrainAsync(task, data, strong: false, metric: metric)).ExperimentId, metric, TestContext.Current.CancellationToken);
        Assert.False(again.Promote);
        Assert.Contains("(the rows both held out): 1 - auc", again.SameRows);

        var better = await TrainAsync(task, data, strong: true, metric: metric);
        var decision = await _registry.DecideAsync("default", better.ExperimentId, metric, TestContext.Current.CancellationToken);
        Assert.True(decision.Promote, decision.KeptReason);
        Assert.Contains(string.Create(CultureInfo.InvariantCulture, $"1 - auc {1 - better.Metrics["auc"]:0.0000} vs {1 - first.Metrics["auc"]:0.0000}"), decision.SameRows);
    }

    /// <summary>What the candidate was optimized for decides the error the two are compared by, whatever production was optimized for.</summary>
    [Fact]
    public async Task ARegressionOptimizedForMae_IsComparedByTheAbsoluteError()
    {
        const string task = "regression";
        var data = Write(task);
        var first = await TrainAsync(task, data, strong: false);
        await _registry.PromoteAsync("default", first.ExperimentId, TestContext.Current.CancellationToken);

        var better = await TrainAsync(task, data, strong: true, metric: "mae");
        var decision = await _registry.DecideAsync("default", better.ExperimentId, "mae", TestContext.Current.CancellationToken);
        Assert.True(decision.Promote, decision.KeptReason);
        Assert.Contains(string.Create(CultureInfo.InvariantCulture, $"absolute_error {better.Metrics["mae"]:0.0000} vs {first.Metrics["mae"]:0.0000}"), decision.SameRows);

        await _registry.PromoteAsync("default", better.ExperimentId, TestContext.Current.CancellationToken);
        var back = await _registry.DecideAsync("default", first.ExperimentId, "r_squared", TestContext.Current.CancellationToken);
        Assert.False(back.Promote);
        Assert.Contains("squared_error", back.SameRows);
    }

    /// <summary>The settings a run recorded with a fit for the absolute error are trained again as that fit: one trial, the same model.</summary>
    [Fact]
    public async Task SettingsFittedForTheAbsoluteError_AreTrainedAgainSo()
    {
        const string task = "regression";
        var random = new Random(4);
        var data = Path.Combine(_root, "far.csv");
        File.WriteAllLines(data, Enumerable.Range(0, 600).Select(i =>
        {
            var x = random.NextDouble();
            return FormattableString.Invariant($"{x:F4},{random.NextDouble():F4},{(i % 20 == 0 ? 100 : x):F4}");
        }).Prepend("strong,weak,y"));
        var first = await TrainAsync(task, data, strong: true, metric: "mae");
        var (settings, _, refusal) = await RecordedSettings.OfAsync(_store, _registry, "default", first.ExperimentId, task, TestContext.Current.CancellationToken);
        Assert.True(settings is not null, refusal);
        Assert.Contains("AbsoluteError", settings.Params!.Keys);

        var again = await TrainAsync(task, data, strong: true, metric: "mae", settings: settings);

        var trial = Assert.Single(File.ReadLines(Path.Combine(_store.GetExperimentPath("default", again.ExperimentId), "trials.ndjson")), l => l.Length > 0);
        Assert.Contains("AbsoluteError", trial);
        Assert.Equal(first.Metrics["mae"], again.Metrics["mae"], 6);
    }

    [Fact]
    public async Task TooFewHeldOutRows_AreNoComparison()
    {
        var data = Write("regression", rows: 100);   // twenty held out
        var first = await TrainAsync("regression", data, strong: false);
        await _registry.PromoteAsync("default", first.ExperimentId, TestContext.Current.CancellationToken);

        Assert.Null((await PromoteAsync(await TrainAsync("regression", data, strong: true), "regression")).SameRows);
    }

    [Fact]
    public async Task TheRecordOfARunNotChosenByRanking_IsRightAndWrongAlone()
    {
        var result = await TrainAsync("binary-classification", Write("binary-classification"), strong: true);
        var path = Path.Combine(_store.GetExperimentPath("default", result.ExperimentId), ExperimentLayout.HeldOutLossesFileName);

        using var json = System.Text.Json.JsonDocument.Parse(File.ReadAllText(path));
        Assert.Equal(["measure", "rows", "calibrated", "misses"], json.RootElement.EnumerateObject().Select(p => p.Name));
        Assert.Matches("^[01]{120}$", json.RootElement.GetProperty("misses").GetString());
    }
}
