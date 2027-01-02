using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Prediction;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --split-group</c> / <c>split_group:</c> — the rows of one lot, machine or person are held out together, the column is never a
/// feature, and a score measured that way is not set against one measured by row.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainSplitGroupTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-split-group-" + Guid.NewGuid().ToString("N"));

    public TrainSplitGroupTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static ModelDefinition Definition(string task = "binary-classification", string? group = "lot", string? weight = null,
        Dictionary<string, ColumnOverride>? columns = null)
        => new() { Task = task, Label = "y", SplitGroup = group, Weight = weight, Columns = columns };

    // Sixty lots of eight rows: a lot has its own place in (a, b) and one outcome, drawn apart from it — except that `carries` follows a.
    private static string Lots(bool numbers, bool carries = false, int lots = 60, bool withLot = true, int seed = 7)
    {
        var rng = new Random(seed);
        var csv = new StringBuilder(withLot ? "lot,a,b,y\n" : "a,b,y\n");
        for (var lot = 0; lot < lots; lot++)
        {
            var (a, b) = (rng.NextDouble(), rng.NextDouble());
            var positive = carries ? a > .5 : rng.Next(2) == 1;
            for (var i = 0; i < 8; i++)
                csv.Append(CultureInfo.InvariantCulture,
                    $"{(withLot ? numbers ? $"{202600001 + lot}," : $"L-{lot}," : "")}{a + .002 * rng.NextDouble():F5},{b + .002 * rng.NextDouble():F5},{(positive ? "bad" : "good")}\n");
        }
        return csv.ToString();
    }

    private async Task ProjectAsync(string csv, string task = "binary-classification")
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", task);
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", csv);
    }

    /// <summary>What the run said, its line wrapping undone.</summary>
    private static async Task<string> TrainAsync(params string[] more)
    {
        var (exit, output, error) = await CliRunner.RunAsync(["train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "4", .. more]);
        Assert.True(exit == 0, error + "\n---\n" + output);
        return string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }

    private static Task<ExperimentData> ExperimentAsync(string id)
    {
        var fileSystem = new FileSystemManager();
        return new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem)).LoadAsync("default", id, CancellationToken.None);
    }

    [Fact]
    public void ADeclarationTheRunCanHonour_HasNoConflict()
    {
        Assert.Null(ModelTrainingConfig.SplitGroupConflict(Definition()));
        Assert.Null(ModelTrainingConfig.SplitGroupConflict(Definition("clustering", group: " ")));
    }

    [Theory]
    [InlineData("ranking", "q", null, "group_column")]
    [InlineData("clustering", "lot", null, "applies to binary-classification")]
    [InlineData("regression", "Y", null, "is the label column")]
    [InlineData("regression", "lot", "LOT", "also the weight column")]
    public void ADeclarationTheRunCouldNotHonour_IsRefusedWithTheReason(string task, string group, string? weight, string expected)
        => Assert.Contains(expected, ModelTrainingConfig.SplitGroupConflict(Definition(task, group, weight)));

    [Fact]
    public void AGroupDeclaredAsAFeature_IsRefused()
        => Assert.Contains("never a feature",
            ModelTrainingConfig.SplitGroupConflict(Definition(columns: new() { ["lot"] = new ColumnOverride { Type = "categorical" } })));

    [Fact]
    public async Task AFileThatCannotBeSplitByIt_IsRefusedBeforeAnExperimentExists()
    {
        await File.WriteAllTextAsync("few.csv", "lot,a,y\nA,1,bad\nA,2,good\nB,3,bad\nB,4,good\n");
        Assert.Contains("it has 2 value(s)", TrainingInput.SplitGroupRefusal("few.csv", Definition())!.Message);
        Assert.Contains("Available columns: lot, a, y", TrainingInput.SplitGroupRefusal("few.csv", Definition(group: "batch"))!.Message);

        await File.WriteAllTextAsync("rare.csv", "lot,a,y\n" + string.Concat(Enumerable.Range(0, 20).Select(i => $"L{i},{i},{(i < 2 ? "bad" : "good")}\n")));
        Assert.Contains("every 'bad' row is in 2 of its 20 values", TrainingInput.SplitGroupRefusal("rare.csv", Definition())!.Message);
        Assert.Null(TrainingInput.SplitGroupRefusal("rare.csv", Definition(group: null)));
    }

    [Fact]
    public void BalancingSplitsByTheGroupToo()
    {
        File.WriteAllText("lots.csv", Lots(numbers: false));
        var balanced = TrainingInput.Balance(Path.GetFullPath("lots.csv"), "y", "1", .2, "lot");

        HashSet<string> LotsIn(string file) => [.. File.ReadLines(file).Skip(1).Select(l => CsvFieldParser.ParseFields(l)[0])];
        var (train, test) = (LotsIn(balanced.TrainFile), LotsIn(balanced.TestFile!));
        Assert.Empty(train.Intersect(test));
        Assert.Equal(60, train.Count + test.Count);
        Assert.InRange(test.Count, 9, 15);
        Assert.Equal(480 / 5, balanced.Split!.TestRows, 16.0);
    }

    [Fact]
    public async Task MergingAFileWithoutTheGroup_LeavesItsRowsWithoutOne()
    {
        await File.WriteAllTextAsync("a.csv", "lot,a,y\nL1,1,bad\n");
        await File.WriteAllTextAsync("b.csv", "a,y\n2,good\n");
        var merge = await TrainingDataFiles.MergeAsync(["a.csv", "b.csv"], weightColumn: null, splitGroup: "lot", "merged.csv");
        Assert.Null(merge.Error);
        Assert.Equal(["lot,a,y", "L1,1,bad", ",2,good"], (await File.ReadAllLinesAsync("merged.csv")).Select(l => l.Replace("\"", "")));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheModelIsMeasuredOnLotsItHasNotSeen_AndAnswersAFileWithOrWithoutTheColumn(bool numbers)
    {
        await ProjectAsync(Lots(numbers, carries: true));
        var said = await TrainAsync("--split-group", "lot", "--no-promote");

        Assert.Contains("Split by 'lot': 48 of its values to train on (384 rows), 12 others to test on (96 rows)", said);
        Assert.Contains("split_group: lot", await File.ReadAllTextAsync("mloop.yaml"));
        var experiment = await ExperimentAsync("exp-001");
        Assert.Equal("lot", experiment.Config.SplitGroup);
        Assert.Equal("Exclude", experiment.Config.InputSchema!.Columns.Single(c => c.Name == "lot").Purpose);
        Assert.True(experiment.Metrics!["auc"] > .8, $"a signal that holds in every lot is still learned: {experiment.Metrics["auc"]}");
        Assert.Contains("| Split by | lot (its values are held out whole) |", await File.ReadAllTextAsync("models/default/staging/exp-001/report.md"));

        await File.WriteAllTextAsync("with.csv", Lots(numbers, carries: true, seed: 8));
        await File.WriteAllTextAsync("without.csv", Lots(numbers, carries: true, withLot: false, seed: 8));
        var answers = new List<double>();
        foreach (var file in new[] { "with.csv", "without.csv" })
        {
            var (exit, json, stderr) = await CliRunner.RunAsync("evaluate", "exp-001", file, "--json");
            Assert.True(exit == 0, json + stderr);
            answers.Add(JsonDocument.Parse(json).RootElement.GetProperty("testMetrics").GetProperty("auc").GetDouble());
            (exit, json, stderr) = await CliRunner.RunAsync("predict", file, "--experiment", "exp-001", "--json");
            Assert.True(exit == 0, json + stderr);
        }
        Assert.Equal(answers[0], answers[1], 10);
    }

    [Fact]
    public async Task AScoreOnUnseenLots_IsNotSetAgainstAScoreByRow()
    {
        await ProjectAsync(Lots(numbers: false, carries: true));
        await TrainAsync();
        // As mloop.yaml declares it, without the option.
        var yaml = (await File.ReadAllTextAsync("mloop.yaml")).ReplaceLineEndings("\n");
        await File.WriteAllTextAsync("mloop.yaml", yaml.Replace("    label: y\n", "    label: y\n    split_group: lot\n"));
        await TrainAsync("--no-promote");
        var second = await ExperimentAsync("exp-002");
        Assert.Equal("lot", second.Config.SplitGroup);

        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        var registry = new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));
        var production = await registry.GetProductionAsync("default");
        Assert.Contains("on values of 'lot' held out whole", await registry.IncomparableWithProductionAsync("default", second, production));

        var (exit, json, _) = await CliRunner.RunAsync("compare", "exp-001", "exp-002", "--json");
        Assert.True(exit == 0, json);
        Assert.True(JsonDocument.Parse(json).RootElement.GetProperty("splitsDiffer").GetBoolean());
        var (bestExit, _, bestError) = await CliRunner.RunAsync("promote", "--best");
        Assert.Equal(1, bestExit);
        Assert.Contains("different kinds of test rows", bestError);
    }

    [Fact]
    public async Task AColumnThatNamesTheLotsAndNearlyTheLabel_IsOfferedAsTheSplit()
    {
        await ProjectAsync(Lots(numbers: false));
        var said = await TrainAsync("--no-promote");
        Assert.Contains("mloop train --split-group lot", said);
    }

    [Fact]
    public async Task ARegressionIsSplitByTheGroupToo()
    {
        var rng = new Random(2);
        var csv = new StringBuilder("lot,a,y\n");
        // Eighty lots, sixteen of them tested: of the five tested of twenty-four, a model of nothing can come to an R² of .4 by luck.
        for (var lot = 0; lot < 80; lot++)
            for (var (i, a, y) = (0, rng.NextDouble(), rng.NextDouble()); i < 8; i++)
                csv.Append(CultureInfo.InvariantCulture, $"L{lot},{a + .001 * rng.NextDouble():F5},{y + .01 * rng.NextDouble():F4}\n");
        await ProjectAsync(csv.ToString(), "regression");
        await TrainAsync("--no-promote");
        await TrainAsync("--no-promote", "--split-group", "lot");

        // By row a lot's other rows give its outcome away; held out whole, the same table says there was nothing to learn.
        var (byRow, byLot) = ((await ExperimentAsync("exp-001")).Metrics!["r_squared"], (await ExperimentAsync("exp-002")).Metrics!["r_squared"]);
        Assert.True(byRow > .5, $"by row {byRow}");
        Assert.True(byLot < .3, $"by lot {byLot}");
    }
}
