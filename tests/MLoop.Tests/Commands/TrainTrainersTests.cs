using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.CLI.Commands;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --trainers</c> / <c>training.trainers</c> — the search among the trainers named and no other; a name the task does not have is
/// refused with those it has instead of being left out.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainTrainersTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-trainers-" + Guid.NewGuid().ToString("N"));

    public TrainTrainersTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static ModelDefinition Definition(string task, params string[] trainers)
        => new() { Task = task, Label = "y", Training = new TrainingSettings { Trainers = [.. trainers] } };

    [Fact]
    public void NamesOfTheTask_InAnyCase_ReachTheTrainingConfig()
    {
        var definition = Definition("multiclass-classification", "sdcamaximumentropy", "LightGbm");
        Assert.Null(ModelTrainingConfig.TrainersConflict(definition));
        Assert.Equal(["sdcamaximumentropy", "LightGbm"], ModelTrainingConfig.From(definition, "default", "train.csv", 60, 0.2).Trainers);
        Assert.Null(ModelTrainingConfig.TrainersConflict(Definition("clustering")));
    }

    [Theory]
    [InlineData("regression", "SdcaMaximumEntropy", "'SdcaMaximumEntropy' is not a trainer of regression; it has FastTree, FastForest")]
    [InlineData("clustering", "FastTree", "no trainers to choose among")]
    public void ANameTheRunCouldNotHonour_IsRefusedWithTheReason(string task, string trainer, string expected)
        => Assert.Contains(expected, ModelTrainingConfig.TrainersConflict(Definition(task, trainer)));

    [Fact]
    public void TheCommandLine_TakesThePlaceOfTheFile_AndTheYamlKeyIsRead()
    {
        var merger = new ConfigMerger();
        var file = new TrainingSettings { Trainers = ["FastTree"] };
        Assert.Equal(["LightGbm"], merger.MergeTrainingSettings(null, file, new TrainingSettings { Trainers = ["LightGbm"] }).Trainers);
        Assert.Equal(["FastTree"], merger.MergeTrainingSettings(null, file, new TrainingSettings()).Trainers);
        Assert.Empty(ConfigKeyAudit.Find("training:\n  trainers: [FastTree, LightGbm]\n", typeof(ModelDefinition)));
    }

    [Fact]
    public void Validate_RefusesAnUnknownName()
    {
        var errors = new List<ValidateCommand.ValidationError>();
        ValidateCommand.ValidateTrainingSettings("models.a.training", new TrainingSettings { Trainers = ["Catboost"] }, "regression", errors, []);
        ValidateCommand.ValidateTrainingSettings("models.b.training", new TrainingSettings { Trainers = ["FastTree"] }, "regression", errors, []);
        Assert.Equal(["models.a.training.trainers"], errors.Select(e => e.Path));
    }

    [Fact]
    public async Task Train_TriesTheTrainersNamedAndNoOther()
    {
        var (initExit, initOutput, _) = await CliRunner.RunAsync("init", "p", "--task", "binary-classification");
        Assert.True(initExit == 0, initOutput);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var csv = new StringBuilder("x,z,y\n");
        var rng = new Random(3);
        for (var i = 0; i < 200; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(x + rng.NextDouble() * 0.4 > 0.7 ? "true" : "false")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());

        var (refused, said, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--trainers", "FastTree,Catboost", "--max-trials", "1", "--time", "30");
        Assert.NotEqual(0, refused);
        Assert.Contains("'Catboost' is not a trainer", string.Join(' ', (said + error).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
        Assert.Empty(Directory.GetFiles("models", ExperimentLayout.TrialsFileName, SearchOption.AllDirectories));

        var (exit, output, _) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y",
            "--trainers", "LbfgsLogisticRegression, FastForest", "--max-trials", "6", "--time", "60", "--no-promote", "--json");
        Assert.True(exit == 0, output);
        var tried = output.Split('\n').Where(l => l.StartsWith('{')).Select(l => JsonDocument.Parse(l).RootElement)
            .Where(e => e.GetProperty("event").GetString() == "trial").Select(e => e.GetProperty("trainer").GetString()!.Split(' ')[0]).ToList();
        Assert.Equal(["FastForest", "LbfgsLogisticRegression"], tried.Distinct().Order(StringComparer.Ordinal));
    }
}
