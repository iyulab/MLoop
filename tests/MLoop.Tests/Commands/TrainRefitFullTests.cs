using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.CLI.Commands;
using MLoop.Core.Training;
using MLoop.Ops.Configuration;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --refit-full</c> / <c>refit_full: true</c> — the saved model is fitted again on every row once it is measured, and every place that
/// shows the metrics says they are not that model's.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainRefitFullTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-refit-" + Guid.NewGuid().ToString("N"));

    public TrainRefitFullTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static string Table(int rows)
    {
        var csv = new StringBuilder("x1,x2,y\n");
        var rng = new Random(3);
        for (var i = 0; i < rows; i++)
        {
            var (x1, x2) = (rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1);
            csv.Append(CultureInfo.InvariantCulture, $"{x1:F4},{x2:F4},{(1.5 * x1 - x2 + (rng.NextDouble() - 0.5) > 0 ? "yes" : "no")}\n");
        }
        return csv.ToString();
    }

    private async Task ProjectAsync()
    {
        var (initExit, initOutput, _) = await CliRunner.RunAsync("init", "p", "--task", "binary-classification");
        Assert.True(initExit == 0, initOutput);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(240));
    }

    [Fact]
    public async Task TheSavedModelIsTheRefittedOne_AndEveryListOfMetricsSaysSo()
    {
        await ProjectAsync();
        string[] train = ["train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "3", "--no-promote"];
        var (plainExit, plainOutput, _) = await CliRunner.RunAsync([.. train, "--json"]);
        Assert.True(plainExit == 0, plainOutput);

        var (exit, output, _) = await CliRunner.RunAsync([.. train, "--refit-full", "--json"]);

        Assert.True(exit == 0, output);
        var result = output.Split('\n').Where(l => l.StartsWith('{')).Select(l => JsonDocument.Parse(l).RootElement)
            .Single(e => e.TryGetProperty("refit", out var r) && r.ValueKind == JsonValueKind.Object);
        Assert.Equal(240, result.GetProperty("refit").GetProperty("rows").GetInt64());

        const string Plain = "models/default/staging/exp-001", Refit = "models/default/staging/exp-002";
        // The same run, measured the same, with the same calibration - and another model in the file.
        Assert.Equal(await File.ReadAllTextAsync($"{Plain}/metrics.json"), await File.ReadAllTextAsync($"{Refit}/metrics.json"));
        var first = await CliRunner.RunAsync("predict", "datasets/train.csv", "--experiment", "exp-001", "--output", "a.csv");
        var second = await CliRunner.RunAsync("predict", "datasets/train.csv", "--experiment", "exp-002", "--output", "b.csv");
        Assert.True(first.ExitCode == 0 && second.ExitCode == 0, first.Stdout + second.Stdout);
        Assert.NotEqual(await File.ReadAllTextAsync("a.csv"), await File.ReadAllTextAsync("b.csv"));

        using var config = JsonDocument.Parse(await File.ReadAllTextAsync($"{Refit}/config.json"));
        Assert.True(config.RootElement.GetProperty("refitFull").GetBoolean());
        Assert.DoesNotContain("refitFull", await File.ReadAllTextAsync($"{Plain}/config.json"));
        Assert.Contains("not of the saved one", await File.ReadAllTextAsync($"{Refit}/report.md"));
        Assert.DoesNotContain("not of the saved one", await File.ReadAllTextAsync($"{Plain}/report.md"));

        var (_, listed, _) = await CliRunner.RunAsync("list", "--json");
        var rows = JsonDocument.Parse(listed).RootElement.GetProperty("experiments").EnumerateArray()
            .ToDictionary(e => e.GetProperty("experimentId").GetString()!, e => e.GetProperty("refitRows"));
        Assert.Equal(240, rows["exp-002"].GetInt64());
        Assert.Equal(JsonValueKind.Null, rows["exp-001"].ValueKind);
        var (_, table, _) = await CliRunner.RunAsync("list");
        Assert.Contains("[exp-002] fitted again on all 240 rows", table.ReplaceLineEndings(" "));
        var (_, compared, _) = await CliRunner.RunAsync("compare", "exp-001", "exp-002");
        Assert.Contains("refit on all 240", compared.ReplaceLineEndings(" "));
    }

    [Fact]
    public void WhereNothingIsSaid_OnlyASplitByTimeEndsInAFitOnEveryRow()
    {
        static bool Refits(bool? said, string? time, string task = "regression") => TrainingRunner.UsesFullRefit(
            ModelTrainingConfig.From(new ModelDefinition { Task = task, Label = "y", RefitFull = said, SplitTime = time }, "default", "train.csv", 60, 0.2));

        foreach (var task in new[] { "regression", "binary-classification", "multiclass-classification" })
        {
            Assert.True(Refits(null, "day", task));
            Assert.False(Refits(null, null, task));
            Assert.False(Refits(false, "day", task));
            Assert.True(Refits(true, null, task));
        }
        // The rows of many series made by the run itself: `panel.refit` is their choice.
        Assert.False(Refits(null, MLoop.Core.Forecasting.PanelRows.OriginColumn));
        Assert.False(Refits(null, null, "clustering"));
    }

    [Fact]
    public async Task ToldBothToRefitAndNotTo_IsRefused()
    {
        var (exit, output, error) = await CliRunner.RunAsync("train", "t.csv", "--refit-full", "--no-refit-full");

        Assert.Equal(1, exit);
        Assert.Contains("give one of them", output + error);
    }

    [Fact]
    public async Task RowsACallerDecidesBetweenModelsOn_AreNotLearned_WhateverTheYamlSays()
    {
        await ProjectAsync();
        var rows = await File.ReadAllLinesAsync("datasets/train.csv");
        await File.WriteAllLinesAsync("apart.csv", [rows[0], .. rows[181..]]);
        await File.WriteAllLinesAsync("datasets/train.csv", rows[..181]);
        await File.WriteAllTextAsync("mloop.yaml", "project: p\nmodels:\n  default:\n    task: binary-classification\n    label: y\n    refit_full: true\n");

        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--time", "60", "--max-trials", "2", "--no-promote", "--held-out", "apart.csv");

        Assert.True(exit == 0, output + error);
        using var metadata = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine("models", "default", "staging", "exp-001", "metadata.json")));
        var result = metadata.RootElement.GetProperty("result");
        Assert.Equal(60, result.GetProperty("testRows").GetInt32());
        Assert.False(result.TryGetProperty("refit", out var refit) && refit.ValueKind == JsonValueKind.Object, refit.ToString());
    }

    [Theory]
    [InlineData("ranking")]
    [InlineData("forecasting")]
    [InlineData("clustering")]
    [InlineData("recommendation")]
    [InlineData("text-classification")]
    public void ATaskWithNoTrainerSearch_IsRefusedByTheDefinitionAndByValidate(string task)
    {
        var definition = new ModelDefinition { Task = task, Label = "y", RefitFull = true };
        var errors = new List<ValidateCommand.ValidationError>();

        Assert.Contains($"not '{task}'", ModelTrainingConfig.RefitFullConflict(definition));
        ValidateCommand.ValidateModel("a", definition, errors, []);
        Assert.Contains(errors, e => e.Path == "models.a.refit_full");
    }

    [Fact]
    public void TheYamlKey_IsRead_AndReachesTheTrainingConfig()
    {
        Assert.Empty(ConfigKeyAudit.Find("refit_full: true\n", typeof(ModelDefinition)));
        var definition = new ModelDefinition { Task = "regression", Label = "y", RefitFull = true };
        Assert.Null(ModelTrainingConfig.RefitFullConflict(definition));
        Assert.True(ModelTrainingConfig.From(definition, "default", "train.csv", 60, 0.2).RefitFull);
    }
}
