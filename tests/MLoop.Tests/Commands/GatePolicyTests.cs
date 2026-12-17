using System.Globalization;
using System.Text;
using System.Text.Json;
using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;

namespace MLoop.Tests.Commands;

/// <summary>
/// A model's <c>gate:</c> policy in <c>mloop.yaml</c> holds back a promotion the fixed gate would allow —
/// through <c>train</c>, <c>promote</c> and its history — and refuses when it cannot be judged.
/// </summary>
[Collection("FileSystem")]
public sealed class GatePolicyTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-gate-" + Guid.NewGuid().ToString("N"));

    public GatePolicyTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    /// <summary>x decides y, with a fifth of the labels flipped — no model answers every row right.</summary>
    private static string NoisyBinary(int rows, int seed)
    {
        var csv = new StringBuilder("x,z,y\n");
        var rng = new Random(seed);
        for (var i = 0; i < rows; i++)
        {
            var x = rng.NextDouble();
            var y = x > 0.5;
            if (rng.NextDouble() < 0.2) y = !y;
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(y ? "yes" : "no")}\n");
        }
        return csv.ToString();
    }

    private static async Task<JsonElement> HistoryAsync()
    {
        var (_, stdout, _) = await CliRunner.RunAsync("promote", "--history", "--json");
        return JsonDocument.Parse(stdout).RootElement.GetProperty("promotions");
    }

    [Fact]
    public async Task AClassLimit_HoldsBackTrainAndPromote_UntilForced_AndTheHistorySaysSo()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "binary-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", NoisyBinary(240, 3));
        await File.WriteAllTextAsync("datasets/recheck.csv", NoisyBinary(200, 9));

        // No 'yes' may be answered 'no' on the recheck set — impossible with flipped labels.
        // init writes the platform's line endings; the edits below are made on \n.
        var yaml = (await File.ReadAllTextAsync("mloop.yaml")).Replace("\r\n", "\n").Replace("    label: Label\n", "    label: y\n", StringComparison.Ordinal);
        Assert.Contains("    task: binary-classification\n", yaml);
        yaml = yaml.Replace("    task: binary-classification\n", """
                task: binary-classification
                gate:
                  data: datasets/recheck.csv
                  limits:
                    - actual: [yes]
                      predicted: [no]
                      max: 0

            """.Replace("\r", ""), StringComparison.Ordinal);
        await File.WriteAllTextAsync("mloop.yaml", yaml);
        var (validateExit, validateOut, validateErr) = await CliRunner.RunAsync("validate");
        Assert.True(validateExit == 0, validateErr + "\n---\n" + validateOut);

        // A first model would be promoted on its metrics alone; the policy holds it in staging and says by what.
        var (trainExit, trainOut, trainErr) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "10");
        Assert.True(trainExit == 0, trainErr + "\n---\n" + trainOut);
        Assert.Contains("gate policy refuses it", trainOut + trainErr);
        Assert.Equal(0, (await HistoryAsync()).GetArrayLength());

        var (refusedExit, refusedOut, _) = await CliRunner.RunAsync("promote", "exp-001", "--json");
        Assert.Equal(1, refusedExit);
        var error = JsonDocument.Parse(refusedOut).RootElement.GetProperty("error").GetString();
        Assert.Contains("does not pass the gate policy", error);
        Assert.Contains("of the rows labeled yes", error);
        Assert.Contains("were answered no", error);

        var (forcedExit, forcedOut, forcedErr) = await CliRunner.RunAsync("promote", "exp-001", "--json", "--force");
        Assert.True(forcedExit == 0, forcedOut + forcedErr);
        var record = Assert.Single((await HistoryAsync()).EnumerateArray());
        Assert.Equal("forced", record.GetProperty("gate").GetString());
        Assert.Contains("of the rows labeled yes", record.GetProperty("gateDetail").GetString());
    }

    [Fact]
    public void ALimitWithoutRowsOfItsClass_IsNotAPass_ButASliceWithoutThemIs()
    {
        var confusion = new MLoop.Core.Evaluation.ConfusionCounts(["no", "yes"], [[0, 0], [2, 40]]);
        MLoop.Ops.Configuration.GateLimit[] limits = [new() { Actual = ["no"], Predicted = ["yes"], Max = 0.001 }];

        Assert.Contains("rows labeled no cannot be judged", Assert.Single(MLoop.Ops.ML.GatePolicyCheck.Exceeded(limits, confusion, scope: null)));
        Assert.Empty(MLoop.Ops.ML.GatePolicyCheck.Exceeded(limits, confusion, "site=a"));
    }

    [Fact]
    public async Task APolicyWhoseEvaluationSetIsMissing_Refuses_AndValidateSaysSo()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "binary-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", NoisyBinary(240, 3));
        Assert.Equal(0, (await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "10", "--no-promote")).ExitCode);
        var yaml = (await File.ReadAllTextAsync("mloop.yaml")).Replace("\r\n", "\n").Replace("    task: binary-classification\n", """
                task: binary-classification
                gate:
                  data: datasets/gone.csv
                  better_than_production: true

            """.Replace("\r", ""), StringComparison.Ordinal);
        await File.WriteAllTextAsync("mloop.yaml", yaml);

        var (validateExit, validateOut, _) = await CliRunner.RunAsync("validate", "--json");
        var (promoteExit, promoteOut, _) = await CliRunner.RunAsync("promote", "exp-001", "--json");

        Assert.Equal(1, validateExit);
        Assert.Contains("gate.data", validateOut);
        Assert.Equal(1, promoteExit);
        Assert.Contains("evaluation set was not found", promoteOut);

        // A set that cannot be scored is a refusal like the others, not a failure.
        await File.WriteAllTextAsync("datasets/gone.csv", (await File.ReadAllTextAsync("datasets/train.csv")).Split('\n')[0] + "\n");
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--force")).ExitCode);
        Assert.Equal(0, (await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "3", "--no-promote")).ExitCode);
        var (unscoredExit, unscoredOut, _) = await CliRunner.RunAsync("promote", "exp-002", "--json");
        Assert.Equal(1, unscoredExit);
        Assert.Contains("cannot be scored", unscoredOut);

        // A history that cannot be read stops the promotion before production changes.
        await File.WriteAllTextAsync("models/default/promotion-history.json", "{oops");
        var (damagedExit, damagedOut, _) = await CliRunner.RunAsync("promote", "exp-002", "--force", "--json");
        Assert.Equal(1, damagedExit);
        Assert.Contains("promotion-history.json", damagedOut);
        Assert.DoesNotContain("BytePosition", damagedOut);
        Assert.Contains("exp-001", await File.ReadAllTextAsync("models/default/production/metadata.json"));
    }

    // ---- better_than_production, on deterministic regression models ----

    private static void WriteLinear(string path, int rows, int seed)
    {
        var random = new Random(seed);
        var lines = new List<string> { "X1,X2,Y" };
        for (var i = 0; i < rows; i++)
        {
            var x1 = random.NextDouble() * 10;
            var x2 = random.NextDouble() * 10;
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{x1:F4},{x2:F4},{2 * x1 + 3 * x2 + 1:F4}"));
        }
        File.WriteAllLines(path, lines);
    }

    private static async Task SeedRegressionAsync(string experimentId, bool scrambled, double recordedRSquared = 0.95)
    {
        var train = Path.GetFullPath($"train-{experimentId}.csv");
        WriteLinear(train, 60, 42);
        if (scrambled)
        {
            var lines = File.ReadAllLines(train);
            var labels = lines.Skip(1).Select(l => l[(l.LastIndexOf(',') + 1)..]).ToList();
            var random = new Random(5);
            labels = labels.OrderBy(_ => random.Next()).ToList();
            File.WriteAllLines(train, lines.Take(1).Concat(lines.Skip(1).Select((l, i) => l[..(l.LastIndexOf(',') + 1)] + labels[i])));
        }
        var ml = new MLContext(seed: 42);
        var inference = ColumnLayoutInference.Infer(ml, train, "Y").Options;
        var model = ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y", featureColumnName: "Features")
            .Fit(ml.Data.CreateTextLoader(inference).Load(train));

        var fileSystem = new FileSystemManager();
        var store = new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem));
        var path = store.GetExperimentPath("default", experimentId);
        Directory.CreateDirectory(path);
        ml.Model.Save(model, null, Path.Combine(path, ExperimentLayout.ModelFileName));
        await store.SaveAsync("default", new ExperimentData
        {
            ModelName = "default",
            ExperimentId = experimentId,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "regression",
            Config = new ExperimentConfig
            {
                DataFile = train,
                LabelColumn = "Y",
                Metric = "r_squared",
                TimeLimitSeconds = 10,
                TestSplit = 0.2,
                InputSchema = new InputSchemaInfo
                {
                    CapturedAt = DateTime.UtcNow,
                    Columns =
                    [
                        new ColumnSchema { Name = "X1", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new ColumnSchema { Name = "X2", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new ColumnSchema { Name = "Y", DataType = SchemaDataTypes.Numeric, Purpose = "Label" },
                    ],
                },
            },
            // The recorded metric says the scrambled model is fine — only the gate data can tell.
            Metrics = new Dictionary<string, double> { ["r_squared"] = recordedRSquared },
        }, CancellationToken.None);
    }

    [Fact]
    public async Task BetterThanProduction_RefusesAModelProductionBeatsOnTheGateData()
    {
        Directory.CreateDirectory(".mloop");
        await File.WriteAllTextAsync("mloop.yaml", """
            project: p
            models:
              default:
                task: regression
                label: Y
                gate:
                  data: recheck.csv
                  better_than_production: true
            """.Replace("\r", ""));
        WriteLinear("recheck.csv", 40, 7);
        await SeedRegressionAsync("exp-001", scrambled: false);
        await SeedRegressionAsync("exp-002", scrambled: true);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--json")).ExitCode);   // first model: nothing to be worse than

        var (exit, stdout, _) = await CliRunner.RunAsync("promote", "exp-002", "--json");

        Assert.Equal(1, exit);
        var error = JsonDocument.Parse(stdout).RootElement.GetProperty("error").GetString();
        Assert.Contains("production (exp-001) is better on the gate data", error);
        Assert.Contains("squared_error", error);
    }

    private static Task WriteGatedProjectAsync(string rule)
    {
        Directory.CreateDirectory(".mloop");
        WriteLinear("recheck.csv", 40, 7);
        return File.WriteAllTextAsync("mloop.yaml",
            $"project: p\nmodels:\n  default:\n    task: regression\n    label: Y\n    gate:\n      data: recheck.csv\n      {rule}: true\n");
    }

    [Fact]
    public async Task BetterThanProduction_RefusesAModelTheGateDataCannotTellFromProduction()
    {
        await WriteGatedProjectAsync("better_than_production");
        await SeedRegressionAsync("exp-001", scrambled: false);
        await SeedRegressionAsync("exp-002", scrambled: false, recordedRSquared: 0.99);   // the same model, with the better-looking score
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--json")).ExitCode);

        var (exit, stdout, _) = await CliRunner.RunAsync("promote", "exp-002", "--json");

        Assert.Equal(1, exit);
        Assert.Contains("it is not clearly better than production (exp-001) on the gate data", JsonDocument.Parse(stdout).RootElement.GetProperty("error").GetString());
        Assert.False(await NewRegistry().ShouldPromoteAsync("default", "exp-002", "r_squared"));
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-002", "--force", "--json")).ExitCode);
    }

    [Fact]
    public async Task TheRuleItReplaced_IsRefusedByItsNewName_AtValidateAndAtEveryPromotion()
    {
        // Ignored like any unknown key, the old name would leave a gate that judges nothing.
        await WriteGatedProjectAsync("no_worse_than_production");
        await SeedRegressionAsync("exp-001", scrambled: false);

        var (validateExit, validateOut, _) = await CliRunner.RunAsync("validate", "--json");
        var (promoteExit, promoteOut, _) = await CliRunner.RunAsync("promote", "exp-001", "--json");

        Assert.Equal(1, validateExit);
        Assert.Contains("gate.better_than_production", validateOut);
        Assert.Equal(1, promoteExit);
        Assert.Contains("gate.better_than_production", promoteOut);
        Assert.False(await NewRegistry().ShouldPromoteAsync("default", "exp-001", "r_squared"));
    }

    // ---- the recorded scores of two models trained on different data are not the comparison ----

    private static ModelRegistry NewRegistry()
    {
        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        return new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));
    }

    [Fact]
    public async Task WithAPairedGate_ACandidateThatFitsTheGateDataBetter_IsNotHeldBackByALowerRecordedScore()
    {
        // Production's recorded score (0.95) is from the data it was trained on; the candidate's (0.80) from the data it
        // was trained on. On the gate data — the rows the service sees now — the candidate is the one that fits.
        Directory.CreateDirectory(".mloop");
        await File.WriteAllTextAsync("mloop.yaml", """
            project: p
            models:
              default:
                task: regression
                label: Y
                gate:
                  data: recheck.csv
                  better_than_production: true
            """.Replace("\r", ""));
        WriteLinear("recheck.csv", 40, 7);
        await SeedRegressionAsync("exp-001", scrambled: true, recordedRSquared: 0.95);
        await SeedRegressionAsync("exp-002", scrambled: false, recordedRSquared: 0.80);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--json")).ExitCode);
        var registry = NewRegistry();

        Assert.True(await registry.ShouldPromoteOnMetricsAsync("default", "exp-002", "r_squared"));
        Assert.True(await registry.ShouldPromoteAsync("default", "exp-002", "r_squared"));
        Assert.Null(await registry.KeptInStagingReasonAsync("default", "exp-002", "r_squared"));
    }

    [Fact]
    public async Task WithAPairedGate_ACandidateProductionBeatsOnTheGateData_IsStillRefused_WhateverItsRecordedScore()
    {
        Directory.CreateDirectory(".mloop");
        await File.WriteAllTextAsync("mloop.yaml", """
            project: p
            models:
              default:
                task: regression
                label: Y
                gate:
                  data: recheck.csv
                  better_than_production: true
            """.Replace("\r", ""));
        WriteLinear("recheck.csv", 40, 7);
        await SeedRegressionAsync("exp-001", scrambled: false, recordedRSquared: 0.80);
        await SeedRegressionAsync("exp-002", scrambled: true, recordedRSquared: 0.99);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--json")).ExitCode);
        var registry = NewRegistry();

        Assert.False(await registry.ShouldPromoteAsync("default", "exp-002", "r_squared"));
        Assert.Contains("production (exp-001) is better on the gate data", await registry.KeptInStagingReasonAsync("default", "exp-002", "r_squared"));
    }

    [Fact]
    public async Task WithoutAGate_TheRecordedScoresStillDecide_AndTheReasonSaysHowToCompareOnTheSameRows()
    {
        Directory.CreateDirectory(".mloop");
        await File.WriteAllTextAsync("mloop.yaml", "project: p\nmodels:\n  default:\n    task: regression\n    label: Y\n");
        await SeedRegressionAsync("exp-001", scrambled: true, recordedRSquared: 0.95);
        await SeedRegressionAsync("exp-002", scrambled: false, recordedRSquared: 0.80);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--json")).ExitCode);
        var registry = NewRegistry();

        Assert.False(await registry.ShouldPromoteAsync("default", "exp-002", "r_squared"));
        var reason = await registry.KeptInStagingReasonAsync("default", "exp-002", "r_squared");
        Assert.StartsWith("it does not beat production (exp-001) on r_squared: 0.8 vs 0.95", reason);
        Assert.Contains("mloop evaluate exp-002 <data> --against production", reason);
        Assert.Contains("gate.better_than_production", reason);
    }

    // ---- which tasks class limits apply to ----

    /// <summary>
    /// Text and image classifiers answer with a class, so a class limit is judged on them like on a table classifier
    /// (`ConfusionCounts.Applies`); validate refused them before, and the gate refused them as «no classes».
    /// </summary>
    [Theory]
    [InlineData("text-classification", true)]
    [InlineData("image-classification", true)]
    [InlineData("multiclass-classification", true)]
    [InlineData("regression", false)]
    [InlineData("sentence-similarity", false)]
    public async Task ClassLimits_AreValidFor_EveryTaskThatAnswersWithAClass(string task, bool valid)
    {
        Directory.CreateDirectory(".mloop");
        // An image classifier is judged on a folder of pictures, a table model on a table.
        var data = task == "image-classification" ? "datasets/recheck" : "datasets/recheck.csv";
        Directory.CreateDirectory("datasets/recheck");
        await File.WriteAllTextAsync("datasets/recheck.csv", "text,y\nfine,ok\n");
        await File.WriteAllTextAsync("mloop.yaml", $"""
            project: p
            models:
              default:
                task: {task}
                label: y
                gate:
                  data: {data}
                  limits:
                    - actual: [defect]
                      predicted: [ok]
                      max: 0.05

            """.Replace("\r", ""));

        var (_, stdout, stderr) = await CliRunner.RunAsync("validate", "--json");

        Assert.Equal(!valid, (stdout + stderr).Contains("gate.limits", StringComparison.Ordinal));
        Assert.DoesNotContain("gate.data", stdout + stderr, StringComparison.Ordinal);   // the set was found, folder or file
    }

    /// <summary>An image classifier's gate set is a folder of pictures; a file there cannot be judged and says what is expected.</summary>
    [Fact]
    public async Task AnImageClassifiersGate_WantsAFolderOfPictures()
    {
        Directory.CreateDirectory(".mloop");
        Directory.CreateDirectory("datasets");
        await File.WriteAllTextAsync("datasets/recheck.csv", "path,y\n");
        var candidate = new ExperimentData
        {
            ModelName = "default",
            ExperimentId = "exp-001",
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "image-classification",
            Config = new ExperimentConfig
            {
                DataFile = "datasets/train",
                LabelColumn = "Label",
                TimeLimitSeconds = 60,
                Metric = "macro_accuracy",
                TestSplit = 0.2,
            },
        };
        var policy = new MLoop.Ops.Configuration.GatePolicy
        {
            Data = "datasets/recheck.csv",
            Limits = [new MLoop.Ops.Configuration.GateLimit { Actual = ["defect"], Predicted = ["ok"], Max = 0.05 }],
        };

        var refusal = await MLoop.Ops.ML.GatePolicyCheck.RefusalAsync(
            policy, _workspace, "default", "exp-001", candidate, null!, null!);

        Assert.Equal("the gate policy's evaluation set was not found: datasets/recheck.csv (a model for image-classification is judged on a folder of pictures)", refusal);
    }
}
