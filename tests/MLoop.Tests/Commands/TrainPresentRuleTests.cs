using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Evaluation;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --present-rule</c> / <c>present_rule:</c> — the way the answer is decided today is scored on the rows held out beside the model, and a model that
/// is not clearly better there stays in staging however good its own score is.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainPresentRuleTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-present-rule-" + Guid.NewGuid().ToString("N"));

    public TrainPresentRuleTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private async Task ProjectAsync(string task)
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", task);
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rng = new Random(3);
        var csv = new StringBuilder("a,b,c,y\n");
        for (var i = 0; i < 600; i++)
        {
            double a = 1 + rng.NextDouble(), b = 1 + rng.NextDouble(), c = rng.NextDouble();
            var y = task == "regression" ? (3 * a / b).ToString("F4", CultureInfo.InvariantCulture) : a / b > 1.1 ? "ng" : "ok";
            csv.Append(CultureInfo.InvariantCulture, $"{a:F4},{b:F4},{c:F4},{y}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
    }

    private static async Task<(JsonElement Result, JsonElement Promotion)> TrainAsync(params string[] more)
    {
        var (exit, output, error) = await CliRunner.RunAsync(["train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "2", "--json", .. more]);
        Assert.True(exit == 0, error + "\n---\n" + output);
        var events = output.Split('\n', StringSplitOptions.RemoveEmptyEntries).Where(l => l.StartsWith('{')).Select(l => JsonDocument.Parse(l).RootElement).ToList();
        JsonElement Of(string name) => events.Single(e => e.GetProperty("event").GetString() == name);
        return (Of("result"), Of("promotion"));
    }

    [Theory]
    [InlineData("binary-classification", "ng if a / b > 1.1", "ng if c > 0.5", "error_rate")]
    [InlineData("regression", "3 * a / b", "c", "squared_error")]
    public async Task AModel_IsPromotedOnlyWhereItIsClearlyBetterThanTheRule(string task, string right, string poor, string measure)
    {
        await ProjectAsync(task);

        var (kept, stays) = await TrainAsync("--present-rule", right);
        var rule = kept.GetProperty("presentRule");
        Assert.Equal(right, rule.GetProperty("rule").GetString());
        Assert.Equal(measure, rule.GetProperty("measure").GetString());
        Assert.InRange(rule.GetProperty("rows").GetInt32(), 90, 150);
        Assert.InRange(rule.GetProperty("present").GetDouble(), 0, 1e-6);
        Assert.NotEqual("ModelBetter", rule.GetProperty("verdict").GetString());
        Assert.False(stays.GetProperty("promoted").GetBoolean());
        Assert.Contains($"present rule", stays.GetProperty("keptInStagingReason").GetString());
        Assert.Contains($"present_rule: ", await File.ReadAllTextAsync("mloop.yaml"));

        // Declared now: read from mloop.yaml, and every way into production asks the same.
        var (again, _) = await TrainAsync();
        Assert.Equal(right, again.GetProperty("presentRule").GetProperty("rule").GetString());
        var (exit, _, error) = await CliRunner.RunAsync("promote", again.GetProperty("experimentId").GetString()!);
        Assert.NotEqual(0, exit);
        Assert.Contains("present rule", string.Join(' ', error.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));

        var (better, goes) = await TrainAsync("--present-rule", poor);
        Assert.Equal("ModelBetter", better.GetProperty("presentRule").GetProperty("verdict").GetString());
        Assert.True(goes.GetProperty("promoted").GetBoolean());
        var report = await File.ReadAllTextAsync(better.GetProperty("reportPath").GetString()!);
        Assert.Contains($"The model is clearly better than the present rule '{poor}'", report);
    }

    [Fact]
    public void ARuleTheFileCannotAnswer_IsRefusedBeforeAnExperimentExists()
    {
        File.WriteAllText("t.csv", "a,b,y\n1,2,ng\n2,1,ok\n");
        ModelDefinition Rule(string? text) => new() { Task = "binary-classification", Label = "y", PresentRule = text };

        Assert.Contains("'d'", TrainingInput.PresentRuleRefusal("t.csv", Rule("ng if d > 1"))!.Message);
        Assert.Contains("gives 'bad', and no row's y is that. Its answers: ng, ok", TrainingInput.PresentRuleRefusal("t.csv", Rule("bad if a > 1"))!.Message);
        Assert.Null(TrainingInput.PresentRuleRefusal("t.csv", Rule("NG if a > 1")));
        Assert.Null(TrainingInput.PresentRuleRefusal("t.csv", Rule(null)));
        Assert.Contains("does not say which answer", ModelTrainingConfig.PresentRuleConflict(Rule("a > 1")));
    }

    [Fact]
    public void ARuleThatCouldNotBeCompared_HoldsTheModelBack()
        => Assert.Equal("the model could not be compared with the present rule 'ng if a > 1': the run held out no rows",
            PresentRuleComparison.None("ng if a > 1", "the run held out no rows").Refusal());
}
