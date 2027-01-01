using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Data;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --label-transform log</c> / <c>label_transform: log</c> and <c>--metric mape</c> — a label of many sizes is learned as shares of it,
/// and every answer and metric stays in the label's own unit.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainLabelTransformTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-label-transform-" + Guid.NewGuid().ToString("N"));

    public TrainLabelTransformTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    // Labels from about 5 to 5,000: a product of what the columns say, with a few per cent of noise at every size.
    private static string Sizes(int rows = 600, string? last = null)
    {
        var rng = new Random(8);
        var csv = new StringBuilder("size,x,z,y\n");
        for (var i = 0; i < rows; i++)
        {
            var (size, x) = (rng.Next(4), rng.NextDouble());
            csv.Append(CultureInfo.InvariantCulture, $"s{size},{x:F4},{rng.NextDouble():F4},{5 * Math.Pow(10, size) * Math.Exp(x - .5 + .06 * (rng.NextDouble() - .5)):F4}\n");
        }
        return csv + (last is null ? "" : last + "\n");
    }

    private async Task ProjectAsync(string csv)
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", csv);
    }

    private static async Task TrainAsync(params string[] more)
    {
        var (exit, output, error) = await CliRunner.RunAsync(["train", "datasets/train.csv", "--label", "y", "--time", "60", "--no-promote", .. more.Contains("--max-trials") ? more : ["--max-trials", "6", .. more]]);
        Assert.True(exit == 0, error + "\n---\n" + output);
    }

    private static async Task<string> RefusedAsync(params string[] more)
    {
        var (exit, output, error) = await CliRunner.RunAsync(["train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "2", .. more]);
        Assert.Equal(1, exit);
        return string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }

    private static Task<ExperimentData> ExperimentAsync(string id)
    {
        var fileSystem = new FileSystemManager();
        return new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem)).LoadAsync("default", id, CancellationToken.None);
    }

    [Theory]
    [InlineData("regression", "log", false, null)]
    [InlineData("regression", " LOG ", false, null)]
    [InlineData("binary-classification", null, false, null)]
    [InlineData("regression", "sqrt", false, "the only one is 'log'")]
    [InlineData("binary-classification", "log", false, "applies to regression")]
    [InlineData("regression", "log", true, "cannot be exported to ONNX")]
    public void ADeclarationTheRunCouldNotHonour_IsRefusedWithTheReason(string task, string? transform, bool portable, string? expected)
    {
        var conflict = ModelTrainingConfig.LabelTransformConflict(new ModelDefinition { Task = task, Label = "y", LabelTransform = transform, Portable = portable });
        if (expected is null)
            Assert.Null(conflict);
        else
            Assert.Contains(expected, conflict);
    }

    [Fact]
    public async Task ALabelOfManySizes_IsAnsweredBetterAsAShareOfIt_InItsOwnUnit()
    {
        await ProjectAsync(Sizes());
        // One model either way: a blend of forests and trees reads these four sizes well without the logarithm.
        await TrainAsync("--no-ensemble");
        await TrainAsync("--no-ensemble", "--label-transform", "log");
        Assert.Contains("label_transform: log", await File.ReadAllTextAsync("mloop.yaml"));

        var (plain, log) = (await ExperimentAsync("exp-001"), await ExperimentAsync("exp-002"));
        Assert.Equal("log", log.Config.LabelTransform);
        Assert.True(log.Metrics!["mape"] < .5 * plain.Metrics!["mape"], $"as it is {plain.Metrics["mape"]}, as its logarithm {log.Metrics["mape"]}");
        Assert.True(log.Metrics["mape"] < .15, $"{log.Metrics["mape"]}");
        Assert.DoesNotContain(log.Config.InputSchema!.Columns, c => c.Name.Contains("Log", StringComparison.Ordinal));
        Assert.Contains("| Learned | the log of the label", await File.ReadAllTextAsync("models/default/staging/exp-002/report.md"));

        await File.WriteAllTextAsync("asked.csv", "size,x,z\ns0,0.5,0.5\ns3,0.5,0.5\n");
        var (exit, json, error) = await CliRunner.RunAsync("predict", "asked.csv", "--experiment", "exp-002", "--json");
        Assert.True(exit == 0, json + error);
        var answers = JsonDocument.Parse(json).RootElement.GetProperty("predictions").EnumerateArray().Select(p => p.GetProperty("score").GetDouble()).ToArray();
        Assert.InRange(answers[0], 4, 6);
        Assert.InRange(answers[1], 4000, 6000);

        // evaluate reads the same file the same way, whatever the model learned.
        (exit, json, error) = await CliRunner.RunAsync("evaluate", "exp-002", "datasets/train.csv", "--json");
        Assert.True(exit == 0, json + error);
        Assert.InRange(JsonDocument.Parse(json).RootElement.GetProperty("testMetrics").GetProperty("mape").GetDouble(), 0, .15);

        (exit, json, error) = await CliRunner.RunAsync("export", "onnx", "exp-002");
        Assert.NotEqual(0, exit);
        Assert.Contains("logarithm of its label", string.Join(' ', (json + error).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
    }

    [Fact]
    public async Task AnIntervalOfAModelThatLearnedTheLogarithm_IsAsWideAsTheValueIsLarge_AndHoldsWhatItSays()
    {
        await ProjectAsync(Sizes(1200));
        await TrainAsync("--label-transform", "log");
        var metrics = (await ExperimentAsync("exp-001")).Metrics!;
        Assert.Contains("interval_log_half_width_90", metrics.Keys);
        Assert.DoesNotContain("interval_half_width_90", metrics.Keys);

        // Rows made the way the trained ones were, after them.
        var fresh = Sizes(2000).Split('\n', StringSplitOptions.RemoveEmptyEntries)[1201..].Select(l => l.Split(',')).ToArray();
        await File.WriteAllTextAsync("asked.csv", "size,x,z\n" + string.Join('\n', fresh.Select(r => string.Join(',', r[..3]))) + "\n");
        var (exit, json, error) = await CliRunner.RunAsync("predict", "asked.csv", "--experiment", "exp-001", "--json");
        Assert.True(exit == 0, json + error);
        var answers = JsonDocument.Parse(json).RootElement.GetProperty("predictions").EnumerateArray().ToArray();
        Assert.Equal(fresh.Length, answers.Length);
        foreach (var size in fresh.Zip(answers).GroupBy(p => p.First[0]))
        {
            var bounds = size.Select(p => (Y: double.Parse(p.First[3], CultureInfo.InvariantCulture),
                Lower: p.Second.GetProperty("scoreLowerBound").GetDouble(), Upper: p.Second.GetProperty("scoreUpperBound").GetDouble())).ToArray();
            Assert.All(bounds, b => Assert.True(b.Lower > 0 && b.Upper / b.Lower < 4, $"{size.Key}: {b}"));
            var held = bounds.Count(b => b.Y >= b.Lower && b.Y <= b.Upper) / (double)bounds.Length;
            Assert.True(held > .75, $"{size.Key}: {held:P0} of the 90 % stated");
        }
    }

    [Fact]
    public async Task ABlendOfModelsThatLearnedTheLogarithm_AnswersInTheLabelsUnit()
    {
        // A curve that steps: neither the linear trials nor the trees have it to themselves, so a blend scores better than either.
        var rng = new Random(8);
        var csv = new StringBuilder("a,b,c,y\n");
        for (var i = 0; i < 700; i++)
        {
            var (a, b, c) = (rng.NextDouble(), rng.NextDouble(), rng.NextDouble());
            csv.Append(CultureInfo.InvariantCulture, $"{a:F4},{b:F4},{c:F4},{Math.Exp(2 + 4 * a + (b > .5 ? 1 : 0) * c + .5 * (rng.NextDouble() - .5)):F4}\n");
        }
        await ProjectAsync(csv.ToString());
        await TrainAsync("--label-transform", "log", "--ensemble", "--max-trials", "12");
        var experiment = await ExperimentAsync("exp-001");
        Assert.True(experiment.Result!.Ensemble!.IsBlend, experiment.Result.Ensemble.SkippedBecause);
        Assert.True(experiment.Metrics!["mape"] < .3, $"{experiment.Metrics["mape"]}");
    }

    [Fact]
    public async Task TrialsAreRankedByMape_WhenItIsTheMetric()
    {
        await ProjectAsync(Sizes());
        await TrainAsync("--metric", "mape");
        var trials = (await File.ReadAllLinesAsync("models/default/staging/exp-001/trials.ndjson")).Where(l => l.Length > 0).ToList();
        Assert.NotEmpty(trials);
        Assert.All(trials, t => Assert.Contains("\"mape\"", t));
    }

    [Fact]
    public async Task ALabelOfZero_IsRefusedByItsRow_AndLeavesMapeOut()
    {
        await ProjectAsync(Sizes(last: "s0,0.5,0.5,0"));
        Assert.Contains("row 601 of train.csv holds 0, and every label must be above zero", await RefusedAsync("--label-transform", "log"));
        Assert.Contains("row 601 of train.csv holds 0, and an error is no share of zero", await RefusedAsync("--metric", "mape"));

        await TrainAsync();
        var (exit, json, error) = await CliRunner.RunAsync("evaluate", "exp-001", "datasets/train.csv", "--json");
        Assert.True(exit == 0, json + error);
        Assert.False(JsonDocument.Parse(json).RootElement.GetProperty("testMetrics").TryGetProperty("mape", out _));
    }
}
