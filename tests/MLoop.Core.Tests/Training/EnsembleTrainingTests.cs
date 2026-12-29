using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Contracts;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Training;
using MLoop.Tests.Common;

namespace MLoop.Core.Tests.Training;

/// <summary>
/// A run asked for a blend (<see cref="TrainingConfig.Ensemble"/>) answers with one chain of the best trials when the blend
/// scores better out of fold, saves and reads it back as one model, and keeps the single model when it was not asked for.
/// </summary>
[Collection("FileSystem")]
[Trait(TestCategories.Category, TestCategories.Integration)]
public class EnsembleTrainingTests
{
    private sealed class BinaryRow
    {
        public float X1 { get; set; }
        public float X2 { get; set; }
        public float X3 { get; set; }
        public float X4 { get; set; }
        public bool Label { get; set; }
    }

    private sealed class RegressionRow
    {
        public float X1 { get; set; }
        public float X2 { get; set; }
        public float X3 { get; set; }
        public float X4 { get; set; }
        public float Label { get; set; }
    }

    // A noisy rule on a few columns: no single trainer is the whole answer, so the best few trials differ in how they are wrong.
    private static List<BinaryRow> NoisyBinary(int count = 900, int seed = 11)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ =>
        {
            float X() => (float)(random.NextDouble() * 2 - 1);
            var (x1, x2, x3, x4) = (X(), X(), X(), X());
            var logit = 1.6 * x1 - 1.2 * x2 + 1.5 * x3 * x4 + 0.8 * Math.Sin(3 * x1) + (random.NextDouble() - 0.5) * 2.5;
            return new BinaryRow { X1 = x1, X2 = x2, X3 = x3, X4 = x4, Label = logit > 0 };
        })];
    }

    private static List<RegressionRow> NoisyRegression(int count = 900)
    {
        var random = new Random(13);
        return [.. Enumerable.Range(0, count).Select(_ =>
        {
            float X() => (float)(random.NextDouble() * 2 - 1);
            var (x1, x2, x3, x4) = (X(), X(), X(), X());
            return new RegressionRow
            {
                X1 = x1, X2 = x2, X3 = x3, X4 = x4,
                Label = (float)(4 * x1 - 3 * x2 + 3 * x3 * x4 + 2 * Math.Sin(3 * x1) + (random.NextDouble() - 0.5) * 6),
            };
        })];
    }

    private sealed class InMemoryDataProvider(MLContext ctx, IDataView data) : IDataProvider
    {
        public IDataView LoadData(string filePath, string? labelColumn = null, string? taskType = null,
            IEnumerable<string>? preserveColumns = null, IReadOnlyCollection<string>? featureExclusions = null, DataKind? labelKind = null) => data;
        public bool ValidateLabelColumn(IDataView d, string labelColumn) => d.Schema.GetColumnOrNull(labelColumn).HasValue;
        public DataSchema GetSchema(IDataView d) => new() { Columns = [], RowCount = 0 };
        public (IDataView trainSet, IDataView testSet) SplitData(IDataView d, double testFraction = 0.2)
        {
            var split = ctx.Data.TrainTestSplit(d, testFraction: testFraction, seed: 42);
            return (split.TrainSet, split.TestSet);
        }
    }

    private static TrainingConfig Config(string task, string metric, bool ensemble, int maxTrials = 16) => new()
    {
        ModelName = "e",
        DataFile = "synthetic",
        LabelColumn = "Label",
        Task = task,
        TimeLimitSeconds = 120,
        Metric = metric,
        MaxTrials = maxTrials,
        Ensemble = ensemble,
    };

    [Fact]
    public async Task ABinaryRun_WithEnsemble_AnswersWithOneChainOfTheBestTrials()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data));

        var result = await runner.RunAsync(Config("binary-classification", "auc", ensemble: true));

        Assert.True(result.Trainer.Name == "Ensemble", result.Ensemble?.SkippedBecause);
        Assert.Contains("×", result.Trainer.Parameters!.Single(p => p.Key == "members").Value);
        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.True(outcome.IsBlend);
        Assert.Null(outcome.SkippedBecause);
        Assert.Equal(1.0, outcome.Members!.Sum(m => m.Weight), 6);
        Assert.True(outcome.OutOfFoldScore > outcome.BestSingleOutOfFoldScore, $"{outcome.OutOfFoldScore} vs {outcome.BestSingleOutOfFoldScore}");
        Assert.NotNull(result.Calibration);
        var scored = result.ScoringModel(ctx).Transform(ctx.Data.TrainTestSplit(data, 0.2, seed: 42).TestSet);
        Assert.Contains(scored.Schema, c => c.Name == "Probability");
        Assert.True(result.Metrics["auc"] > 0.5);
        // The blend's probabilities are calibrated on the blend's own out-of-fold answers (a single trial's mapping is fitted
        // to that trial's probabilities, not to their mean): the calibrated blend is no worse than the raw one, whose own probabilities are
        // already close to calibrated (on the eight binary public tables the calibrated blend's ECE moved by 0.002 on average, at most 0.006, when
        // the search averaged three folds instead of five). A mapping fitted to one member's probabilities would be off by several times that.
        // Read on 20,000 fresh rows of the same kind: on the 180 test rows the error of an ECE is larger than the difference looked for.
        var fresh = ctx.Data.LoadFromEnumerable(NoisyBinary(20_000, seed: 12));
        var own = CalibrationError.Binary(result.Model.Transform(fresh), "Label")!.Value;
        var calibrated = CalibrationError.Binary(result.ScoringModel(ctx).Transform(fresh), "Label")!.Value;
        Assert.True(calibrated <= own + 0.01, $"ECE {own} → {calibrated}");
        var testRows = ctx.Data.TrainTestSplit(data, 0.2, seed: 42).TestSet;
        Assert.Equal(CalibrationError.Binary(result.ScoringModel(ctx).Transform(testRows), "Label")!.Value, result.Metrics[CalibrationError.MetricName], 6);
    }

    [Fact]
    public async Task ABinaryRun_WeighsAForestInTheBlend_ThoughItsTrainerGivesNoProbability()
    {
        var ctx = new MLContext(seed: 42);
        // Labels that are mostly noise over a ball in the middle: the averaged trees of a forest do best, and boosting learns the noise.
        var random = new Random(5);
        float X() => (float)(random.NextDouble() * 2 - 1);
        var data = ctx.Data.LoadFromEnumerable(Enumerable.Range(0, 900).Select(_ =>
        {
            var (x1, x2, x3, x4) = (X(), X(), X(), X());
            return new BinaryRow { X1 = x1, X2 = x2, X3 = x3, X4 = x4, Label = random.NextDouble() < (x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 < 1.3 ? 0.65 : 0.35) };
        }).ToList());

        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("binary-classification", "auc", ensemble: true));

        var forest = result.Trials!.Where(t => t.Trainer.Name == "FastForest").Max(t => t.Metrics!["auc"]);
        var others = result.Trials!.Where(t => t.Trainer.Name != "FastForest").Max(t => t.Metrics!["auc"]);
        Assert.True(forest > others, $"The table should favour a forest: {forest} vs {others}.");
        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        if (outcome.IsBlend)
            Assert.Contains(outcome.Members!, m => m.Trainer == "FastForest");
        else
            Assert.Equal("FastForest", result.Trainer.Name);
    }

    [Fact]
    public async Task ABinaryEnsemble_SavesAsOneModelFile_AndReadsBackToTheSameProbabilities()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("binary-classification", "auc", ensemble: true));
        Assert.True(result.Trainer.Name == "Ensemble", result.Ensemble?.SkippedBecause);
        var test = ctx.Data.TrainTestSplit(data, 0.2, seed: 42).TestSet;
        var path = Path.Combine(Path.GetTempPath(), $"ensemble-run-{Guid.NewGuid():N}.zip");
        try
        {
            ctx.Model.Save(result.Model, data.Schema, path);
            var fresh = new MLContext();
            var loaded = fresh.Model.Load(path, out _);

            var before = result.Model.Transform(test).GetColumn<float>("Probability").ToArray();
            var after = loaded.Transform(test).GetColumn<float>("Probability").ToArray();
            Assert.Equal(before, after);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task ABinaryEnsemble_IsReadBackByTheScoringLayers_ThroughItsFileAndItsCalibrationBesideIt()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("binary-classification", "auc", ensemble: true));
        Assert.True(result.Trainer.Name == "Ensemble", result.Ensemble?.SkippedBecause);
        var test = ctx.Data.TrainTestSplit(data, 0.2, seed: 42).TestSet;
        var directory = Path.Combine(Path.GetTempPath(), $"ensemble-layers-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            var path = Path.Combine(directory, "model.zip");
            ctx.Model.Save(result.Model, data.Schema, path);
            result.Calibration!.WriteBeside(path);

            // The path every scoring command takes: the file, then the calibration beside it.
            var loaded = ScoringModel.Load(new MLContext(), path, _ => { }, task: null);
            var expected = result.ScoringModel(ctx).Transform(test);
            var scored = loaded.Transform(test);

            Assert.Equal(expected.GetColumn<float>("Probability").ToArray(), scored.GetColumn<float>("Probability").ToArray());
            Assert.Equal(expected.GetColumn<bool>("PredictedLabel").ToArray(), scored.GetColumn<bool>("PredictedLabel").ToArray());
            // The report's metrics are what the saved model answers when evaluated by the shared evaluator.
            Assert.Equal(result.Metrics[CalibrationError.MetricName], CalibrationError.Binary(scored, "Label")!.Value, 6);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private sealed class MulticlassRow
    {
        public float X1 { get; set; }
        public float X2 { get; set; }
        public float X3 { get; set; }
        public float X4 { get; set; }
        public string Label { get; set; } = "";
    }

    [Fact]
    public async Task AMulticlassRun_WithEnsemble_ServesTheBlendItReported_ThroughItsFileAndItsCalibrationBesideIt()
    {
        var ctx = new MLContext(seed: 42);
        var random = new Random(17);
        float X() => (float)(random.NextDouble() * 2 - 1);
        var data = ctx.Data.LoadFromEnumerable(Enumerable.Range(0, 900).Select(_ =>
        {
            var (x1, x2, x3, x4) = (X(), X(), X(), X());
            var at = 1.6 * x1 - 1.2 * x2 + 1.5 * x3 * x4 + 0.8 * Math.Sin(3 * x1) + (random.NextDouble() - 0.5) * 2.5;
            return new MulticlassRow { X1 = x1, X2 = x2, X3 = x3, X4 = x4, Label = at > 0.8 ? "high" : at < -0.8 ? "low" : "middle" };
        }).ToList());

        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("multiclass-classification", "log_loss", ensemble: true));

        Assert.True(result.Trainer.Name == "Ensemble", result.Ensemble?.SkippedBecause);
        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.True(outcome.OutOfFoldScore < outcome.BestSingleOutOfFoldScore, $"{outcome.OutOfFoldScore} vs {outcome.BestSingleOutOfFoldScore}");
        Assert.True(result.Calibration is { IsMulticlass: true });
        var test = ctx.Data.TrainTestSplit(data, 0.2, seed: 42).TestSet;
        var directory = Path.Combine(Path.GetTempPath(), $"ensemble-multiclass-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            var path = Path.Combine(directory, "model.zip");
            ctx.Model.Save(result.Model, data.Schema, path);
            result.Calibration!.WriteBeside(path);

            var scored = ScoringModel.Load(new MLContext(), path, _ => { }, task: null).Transform(test);

            Assert.Equal(result.Metrics["log_loss"], ctx.MulticlassClassification.Evaluate(scored, "Label").LogLoss, 5);
            Assert.All(scored.GetColumn<string>("PredictedLabel"), l => Assert.Contains(l, new[] { "high", "low", "middle" }));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task AMulticlassRunWithMoreClassesThanABlendIsMadeFor_KeepsTheSingleModel_AndSaysSo()
    {
        var ctx = new MLContext(seed: 42);
        var random = new Random(3);
        var data = ctx.Data.LoadFromEnumerable(Enumerable.Range(0, 620).Select(i =>
            new MulticlassRow { X1 = i % 31 + (float)random.NextDouble(), X2 = (float)random.NextDouble(), Label = $"c{i % 31}" }).ToList());

        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("multiclass-classification", "log_loss", ensemble: true, maxTrials: 2));

        Assert.Contains("at most 30", result.Ensemble!.SkippedBecause, StringComparison.Ordinal);
        Assert.NotEqual("Ensemble", result.Trainer.Name);
    }

    [Fact]
    public async Task ARegressionRun_WithEnsemble_AnswersWithOneChainOfTheBestTrials()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyRegression());
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data));

        var result = await runner.RunAsync(Config("regression", "rmse", ensemble: true));

        Assert.True(result.Trainer.Name == "Ensemble", result.Ensemble?.SkippedBecause);
        var scored = result.Model.Transform(ctx.Data.TrainTestSplit(data, 0.2, seed: 42).TestSet);
        Assert.Contains(scored.Schema, c => c.Name == "Score");
        Assert.True(double.IsFinite(result.Metrics["rmse"]));
    }

    private sealed class GappedRegressionRow
    {
        [VectorType(4)]
        public float[] Features { get; set; } = [];
        public float Label { get; set; }
    }

    // The file's numbers read as one Features vector, with a gap in every row — the shape a loaded table with
    // missing values has (scalar columns, as above, do not reach the interval's σ-model through Features).
    [Fact]
    public async Task ARegressionRun_WithEnsemble_OnRowsThatAllHaveAGap_AnswersWithTheBlendAndItsIntervals()
    {
        var ctx = new MLContext(seed: 42);
        var rows = NoisyRegression().Select((r, i) => new GappedRegressionRow
        {
            Features = [r.X1, i % 3 == 0 ? float.NaN : r.X2, i % 3 == 1 ? float.NaN : r.X3, i % 3 == 2 ? float.NaN : r.X4],
            Label = r.Label,
        }).ToList();
        var data = ctx.Data.LoadFromEnumerable(rows);
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data));

        var result = await runner.RunAsync(Config("regression", "rmse", ensemble: true));

        Assert.True(result.Trainer.Name == "Ensemble", result.Ensemble?.SkippedBecause);
        Assert.True(result.Metrics.ContainsKey("norm_interval_q_90"), "the per-row interval was fitted");
    }

    [Fact]
    public async Task WithoutTheRequest_TheRunHasNoEnsembleOutcome()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary(300));

        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("binary-classification", "auc", ensemble: false));

        Assert.Null(result.Ensemble);
    }

    [Fact]
    public async Task WithoutTheRequest_TheRunAnswersWithTheSingleBestModel()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());

        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("binary-classification", "auc", ensemble: false));

        Assert.NotEqual("Ensemble", result.Trainer.Name);
    }

    [Fact]
    public async Task AnotherTask_IgnoresTheRequest()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyRegression());

        var result = await new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data)).RunAsync(Config("clustering", "davies_bouldin_index", ensemble: true));

        Assert.Null(result.Ensemble);
        Assert.NotEqual("Ensemble", result.Trainer.Name);
    }

    // A clock that answers from a script: the first reading is the start of the run, every later one is the next entry (the last
    // repeats). The blend asks it twice — how much of the budget is left before fitting the members, and, after each member, whether
    // the budget has run out — so a script says which of those branches a run takes without waiting for any of them.
    private sealed class ScriptedClock(params double[] seconds) : TimeProvider
    {
        private int _readings;
        public override long TimestampFrequency => 1000;
        public override long GetTimestamp() => (long)(seconds[Math.Min(_readings++, seconds.Length - 1)] * 1000);
    }

    // The same script, but a reading past it throws: what the blend meets when something under it fails while it is fitted.
    private sealed class FailingClock(int okReadings) : TimeProvider
    {
        private int _readings;
        public override long TimestampFrequency => 1000;
        public override long GetTimestamp()
            => _readings++ < okReadings ? 0 : throw new InvalidOperationException("the clock failed");
    }

    [Fact]
    public async Task AFitTimeThatDoesNotFitInWhatIsLeft_KeepsTheSingleModel_AndNamesTheShortfall()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        // The run has used far more than its budget by the time the blend would start.
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data), timeProvider: new ScriptedClock(0, 100_000));

        var result = await runner.RunAsync(Config("binary-classification", "auc", ensemble: true));

        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.False(outcome.IsBlend);
        Assert.Contains("of the time budget are left", outcome.SkippedBecause, StringComparison.Ordinal);
        Assert.NotEqual("Ensemble", result.Trainer.Name);
        // The blend was weighed before it was given up, so the record still says what it would have scored.
        Assert.NotNull(outcome.OutOfFoldScore);
        Assert.NotNull(outcome.BestSingleOutOfFoldScore);
    }

    [Fact]
    public async Task ABlendThatRunsPastTheBudgetWhileItsMembersAreFitted_IsGivenUpForTheSingleModel()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        // Time is left when the members are estimated to fit (readings 1–2), and gone once the first member has been fitted.
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data), timeProvider: new ScriptedClock(0, 0, 100_000));

        var result = await runner.RunAsync(Config("binary-classification", "auc", ensemble: true));

        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.False(outcome.IsBlend);
        Assert.Contains("so the blend was given up", outcome.SkippedBecause, StringComparison.Ordinal);
        Assert.Contains("time budget ran out", outcome.SkippedBecause, StringComparison.Ordinal);
        Assert.NotEqual("Ensemble", result.Trainer.Name);
        Assert.NotNull(result.ScoringModel(ctx));
    }

    [Fact]
    public async Task TheBlendsProbabilityMapping_IsFittedOnTheBlendsOwnOutOfFoldAnswers_NotOnTheBestSingleTrials()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        var provider = new InMemoryDataProvider(ctx, data);

        var single = await new TrainingRunner(ctx, provider).RunAsync(Config("binary-classification", "auc", ensemble: false));
        var again = await new TrainingRunner(new MLContext(seed: 42), provider).RunAsync(Config("binary-classification", "auc", ensemble: false));
        var blend = await new TrainingRunner(ctx, provider).RunAsync(Config("binary-classification", "auc", ensemble: true));

        Assert.Equal("Ensemble", blend.Trainer.Name);
        var (single1, single2, blended) = (Assert.IsType<ProbabilityCalibration>(single.Calibration), Assert.IsType<ProbabilityCalibration>(again.Calibration), Assert.IsType<ProbabilityCalibration>(blend.Calibration));
        // The control: the same single run twice maps probabilities identically, so a difference below is the blend's and not noise —
        // and a blend calibrated on the best single trial's answers instead would land on exactly the single run's mapping.
        foreach (var p in new[] { 0.1, 0.3, 0.5, 0.7, 0.9 })
            Assert.Equal(single1.Map(p), single2.Map(p), 12);
        Assert.Contains(new[] { 0.1, 0.3, 0.5, 0.7, 0.9 }, p => Math.Abs(blended.Map(p) - single1.Map(p)) > 1e-6);
    }

    [Fact]
    public async Task ARunThatCouldOnlyTryOneTrial_KeepsTheSingleModel_AndSaysTooFewTrialsLeftAnswers()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data));

        var result = await runner.RunAsync(Config("binary-classification", "auc", ensemble: true, maxTrials: 1));

        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.False(outcome.IsBlend);
        Assert.Equal("fewer than two trials left answers to blend", outcome.SkippedBecause);
        Assert.NotEqual("Ensemble", result.Trainer.Name);
        Assert.Null(outcome.OutOfFoldScore);   // nothing was weighed
        Assert.True(result.Metrics["auc"] > 0.5);
    }

    [Fact]
    public async Task ABlendThatCannotBeFitted_LeavesTheSingleModelStanding_AndSaysWhy()
    {
        var ctx = new MLContext(seed: 42);
        var data = ctx.Data.LoadFromEnumerable(NoisyBinary());
        // Readings 1–2 let the blend start (the run's start, the time left); the one that follows a member fitted fails.
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data), timeProvider: new FailingClock(okReadings: 2));

        var result = await runner.RunAsync(Config("binary-classification", "auc", ensemble: true));

        // An extension never breaks the training it extends: the run still answers, with the model it had.
        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.False(outcome.IsBlend);
        Assert.Equal("the blend could not be fitted: the clock failed", outcome.SkippedBecause);
        Assert.NotNull(outcome.OutOfFoldScore);   // weighed before it failed
        Assert.NotEqual("Ensemble", result.Trainer.Name);
        Assert.True(result.Metrics["auc"] > 0.5);
    }

    [Fact]
    public async Task WhenOneTrialAlreadyRanksEveryRowRight_NoBlendBeatsIt_AndTheSingleModelStands()
    {
        var ctx = new MLContext(seed: 42);
        var random = new Random(5);
        // The classes sit apart on X1 with a gap between them: the best trial's out-of-fold AUC is 1, which no blend can exceed.
        var rows = Enumerable.Range(0, 600).Select(_ =>
        {
            var positive = random.Next(2) == 1;
            return new BinaryRow
            {
                X1 = (float)(random.NextDouble() * 0.4 + (positive ? 0.6 : -1.0)),
                X2 = (float)random.NextDouble(),
                X3 = (float)random.NextDouble(),
                X4 = (float)random.NextDouble(),
                Label = positive,
            };
        });
        var data = ctx.Data.LoadFromEnumerable(rows);
        var runner = new TrainingRunner(ctx, new InMemoryDataProvider(ctx, data));

        var result = await runner.RunAsync(Config("binary-classification", "auc", ensemble: true));

        var outcome = Assert.IsType<EnsembleOutcome>(result.Ensemble);
        Assert.False(outcome.IsBlend);
        Assert.Equal("no blend of the best trials scores better than the best one out of fold", outcome.SkippedBecause);
        Assert.NotEqual("Ensemble", result.Trainer.Name);
        Assert.Equal(1.0, result.Metrics["auc"], 3);
    }
}
