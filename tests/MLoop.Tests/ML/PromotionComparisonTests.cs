using System.Globalization;
using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.FileSystem;

namespace MLoop.Tests.ML;

/// <summary>
/// The automatic promotion sets a candidate against production on the same rows when the project has any, and promotes it only when it is
/// clearly better there. The world moved in these tests: production learned y = x, the rows now follow y = 10 − x.
/// </summary>
[Collection("FileSystem")]
public class PromotionComparisonTests : IDisposable
{
    private const string Old = "old", New = "new";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-promotion-rows-tests", Guid.NewGuid().ToString("N"));
    private readonly string _before = Directory.GetCurrentDirectory();

    public PromotionComparisonTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
        Directory.SetCurrentDirectory(_root);
        Configure(test: null);
    }

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_before);
        if (Directory.Exists(_root))
            Directory.Delete(_root, true);
    }

    [Fact]
    public async Task ACandidateThatFitsWhatProductionIsAskedNow_GoesIn_WhateverTheRecordedScoresSay()
    {
        await SeedAsync("exp-001", Old, recorded: 0.99, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.80, seed: 2);
        var registry = await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", New, rows: 60, weight: 2, seed: 3);

        var decision = await registry.AutoPromoteAsync("default", "exp-002", "r_squared");

        Assert.True(decision.Promote, decision.KeptReason);
        Assert.Contains("clearly better than production (exp-001) on the same 60 rows (production's answers with weighted feedback)", decision.SameRows);
        Assert.Equal("exp-002", (await registry.GetProductionAsync("default"))!.ExperimentId);
    }

    [Fact]
    public async Task ACandidateThatIsNoDifferent_StaysInStaging_ThoughItsRecordedScoreIsHigher()
    {
        await SeedAsync("exp-001", Old, recorded: 0.80, seed: 1);
        await SeedAsync("exp-002", Old, recorded: 0.99, seed: 1);
        var registry = await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", Old, rows: 60, weight: 2, seed: 3);

        var decision = await registry.AutoPromoteAsync("default", "exp-002", "r_squared");

        Assert.False(decision.Promote);
        Assert.StartsWith("it is not clearly better than production (exp-001) on the same 60 rows", decision.KeptReason);
        Assert.Equal("exp-001", (await registry.GetProductionAsync("default"))!.ExperimentId);
    }

    /// <summary>A retraining set is made of this feedback: on the rows it learned, the candidate would win without having learned anything new.</summary>
    [Fact]
    public async Task FeedbackTheCandidateWasTrainedOn_DoesNotJudgeIt()
    {
        await SeedAsync("exp-001", Old, recorded: 0.99, seed: 1);
        var registry = await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", New, rows: 60, weight: 2, seed: 3);
        var sample = Path.Combine(_root, "sample.csv");
        await new FileDataSampler(_root).SampleAsync("default", 100, SamplingStrategy.Recent, sample, new RetrainingColumns("y") { Inputs = ["x", "z"] });
        // x, z, y and the weight the sample was written with, which this model does not read
        File.WriteAllLines(sample, File.ReadAllLines(sample).Select(l => l[..l.LastIndexOf(',')]));
        await SeedAsync("exp-002", New, recorded: 0.80, seed: 2, trainedOn: sample);

        var decision = await registry.DecideAsync("default", "exp-002", "r_squared");

        Assert.Null(decision.SameRows);
        Assert.StartsWith("it does not beat production (exp-001) on r_squared: 0.8 vs 0.99", decision.KeptReason);

        // Answers given since are judged on, and only those.
        await AnswerAsync("exp-001", New, rows: 40, weight: 2, seed: 4);
        Assert.Contains("on the same 40 rows", (await registry.DecideAsync("default", "exp-002", "r_squared")).SameRows);
    }

    [Theory]
    [InlineData(60, null)] // no weight recorded: nothing says how the answers were chosen for labeling
    [InlineData(29, 2.0)]
    public async Task FeedbackWithoutWeights_OrTooLittleOfIt_LeavesTheRecordedScoresToDecide(int rows, double? weight)
    {
        await SeedAsync("exp-001", Old, recorded: 0.99, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.80, seed: 2);
        var registry = await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", New, rows, weight, seed: 3);

        var decision = await registry.DecideAsync("default", "exp-002", "r_squared");

        Assert.Null(decision.SameRows);
        Assert.StartsWith("it does not beat production", decision.KeptReason);
    }

    [Fact]
    public async Task TheDeclaredTestFileJudges_UntilThereIsWeightedFeedback()
    {
        Configure(test: "holdout.csv");
        WriteTable(Path.Combine(_root, "holdout.csv"), Old, 60, seed: 9);
        await SeedAsync("exp-001", Old, recorded: 0.80, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.99, seed: 2);
        var registry = await WithProductionAsync("exp-001");

        Assert.StartsWith("production (exp-001) is better on the same 60 rows (data.test, holdout.csv)",
            (await registry.DecideAsync("default", "exp-002", "r_squared")).KeptReason);

        await AnswerAsync("exp-001", New, rows: 60, weight: 2, seed: 3);
        Assert.True((await registry.DecideAsync("default", "exp-002", "r_squared")).Promote);
    }

    [Fact]
    public async Task RowsThatCannotBeScored_KeepProduction_AndSaySo()
    {
        Configure(test: "holdout.csv");
        WriteTable(Path.Combine(_root, "holdout.csv"), New, 60, seed: 9);
        await SeedAsync("exp-001", Old, recorded: 0.80, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.99, seed: 2);
        var registry = await WithProductionAsync("exp-001");
        File.WriteAllText(Path.Combine(_root, "models", "default", "staging", "exp-001", ExperimentLayout.ModelFileName), "not a model");

        var decision = await registry.DecideAsync("default", "exp-002", "r_squared");

        Assert.False(decision.Promote);
        Assert.StartsWith("it could not be set against production (exp-001) on the same rows", decision.KeptReason);
    }

    [Fact]
    public async Task RowsThatCannotBeRead_AreAReason_NotAFailure()
    {
        Configure(test: "holdout.xlsx");
        await SeedAsync("exp-001", Old, recorded: 0.80, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.99, seed: 2);
        var registry = await WithProductionAsync("exp-001");
        File.WriteAllBytes(Path.Combine(_root, "holdout.xlsx"), [1, 2, 3]);

        var decision = await registry.DecideAsync("default", "exp-002", "r_squared");

        Assert.False(decision.Promote);
        Assert.StartsWith("it could not be set against production (exp-001) on the same rows", decision.KeptReason);
    }

    /// <summary>A job over several files records the first as the file it was given, and reads the one they were merged into.</summary>
    [Fact]
    public async Task FeedbackMergedAfterTheNamedFile_DoesNotJudgeTheCandidateEither()
    {
        await SeedAsync("exp-001", Old, recorded: 0.99, seed: 1);
        var registry = await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", New, rows: 60, weight: 2, seed: 3);
        var merged = Path.Combine(_root, "merged.csv");
        await new FileDataSampler(_root).SampleAsync("default", 100, SamplingStrategy.Recent, merged, new RetrainingColumns("y") { Inputs = ["x", "z"] });
        File.WriteAllLines(merged, File.ReadAllLines(merged).Select(l => l[..l.LastIndexOf(',')]));
        await SeedAsync("exp-002", New, recorded: 0.80, seed: 2, trainedOn: merged, named: Path.Combine(_root, "train-exp-001.csv"));

        Assert.Null((await registry.DecideAsync("default", "exp-002", "r_squared")).SameRows);
    }

    [Fact]
    public async Task ATrainingFileWrittenOverSince_CannotSayWhatTheCandidateSaw()
    {
        await SeedAsync("exp-001", Old, recorded: 0.99, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.80, seed: 2);
        var registry = await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", New, rows: 60, weight: 2, seed: 3);
        Assert.NotNull((await registry.DecideAsync("default", "exp-002", "r_squared")).SameRows);

        WriteTable(Path.Combine(_root, "train-exp-002.csv"), New, 80, seed: 8);

        Assert.Null((await registry.DecideAsync("default", "exp-002", "r_squared")).SameRows);
    }

    /// <summary>A checkout in CI or a copy on another machine holds the same files under another folder.</summary>
    [Fact]
    public async Task InAProjectThatWasMoved_TheRowsTheCandidateTrainedOnAreStillFound()
    {
        await SeedAsync("exp-001", Old, recorded: 0.99, seed: 1);
        await SeedAsync("exp-002", New, recorded: 0.80, seed: 2, named: Path.Combine(_root, "train-exp-001.csv"));
        await WithProductionAsync("exp-001");
        await AnswerAsync("exp-001", New, rows: 60, weight: 2, seed: 3);
        var moved = _root + "-moved";
        Directory.SetCurrentDirectory(_before);
        Directory.Move(_root, moved);
        try
        {
            Directory.SetCurrentDirectory(moved);
            var fileSystem = new FileSystemManager();
            var discovery = new ProjectDiscovery(fileSystem);
            var registry = new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));

            Assert.NotNull((await registry.DecideAsync("default", "exp-002", "r_squared")).SameRows);
        }
        finally
        {
            Directory.SetCurrentDirectory(_before);
            Directory.Move(moved, _root);
        }
    }

    private void Configure(string? test)
        => File.WriteAllText(Path.Combine(_root, "mloop.yaml"),
            (test is null ? "" : $"data:\n  test: {test}\n") + "project: p\nmodels:\n  default:\n    task: regression\n    label: y\n");

    private static double Answer(string world, double x) => world == Old ? x : 10 - x;

    private static void WriteTable(string path, string world, int rows, int seed)
    {
        var random = new Random(seed);
        File.WriteAllLines(path, ["x,z,y", .. Enumerable.Range(0, rows).Select(_ => random.NextDouble() * 10).Select(x => string.Create(
            CultureInfo.InvariantCulture, $"{x:F4},{random.NextDouble():F4},{Answer(world, x) + random.NextDouble() - 0.5:F4}"))]);
    }

    private ModelRegistry Registry()
    {
        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        return new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));
    }

    private async Task<ModelRegistry> WithProductionAsync(string experimentId)
    {
        var registry = Registry();
        await registry.PromoteAsync("default", experimentId);
        return registry;
    }

    private async Task AnswerAsync(string experimentId, string world, int rows, double? weight, int seed)
    {
        var logger = new FilePredictionLogger(_root);
        var feedback = new FileFeedbackCollector(_root);
        var random = new Random(seed);
        for (var i = 0; i < rows; i++)
        {
            var x = Math.Round(random.NextDouble() * 10, 4);
            var id = $"p-{seed}-{i}";
            await logger.LogBatchAsync("default", experimentId,
                [new PredictionLogEntry("default", experimentId,
                    new Dictionary<string, object> { ["x"] = x, ["z"] = Math.Round(random.NextDouble(), 4) }, x, null, DateTimeOffset.UtcNow, id)]);
            await feedback.RecordFeedbackAsync(id, Answer(world, x) + random.NextDouble() - 0.5, "test", weight);
        }
    }

    private async Task SeedAsync(string experimentId, string world, double recorded, int seed, string? trainedOn = null, string? named = null)
    {
        var train = trainedOn ?? Path.Combine(_root, $"train-{experimentId}.csv");
        if (trainedOn is null)
            WriteTable(train, world, 80, seed);
        var ml = new MLContext(seed: 42);
        var model = ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "y", featureColumnName: "Features")
            .Fit(ml.Data.CreateTextLoader(ColumnLayoutInference.Infer(ml, train, "y").Options).Load(train));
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
                SourceDataFile = named,
                DataFileHash = await DataFingerprint.ComputeAsync(train),
                LabelColumn = "y",
                Metric = "r_squared",
                TimeLimitSeconds = 10,
                TestSplit = 0.2,
                InputSchema = new InputSchemaInfo
                {
                    CapturedAt = DateTime.UtcNow,
                    Columns =
                    [
                        new() { Name = "x", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new() { Name = "z", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new() { Name = "y", DataType = SchemaDataTypes.Numeric, Purpose = "Label" },
                    ],
                },
            },
            Metrics = new Dictionary<string, double> { ["r_squared"] = recorded },
        }, CancellationToken.None);
    }
}
