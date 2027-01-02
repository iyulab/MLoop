using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Tuning;

namespace MLoop.Search.Tests;

/// <summary>
/// The model a search returns is its best trial fitted again on the whole training partition, and that refit has to
/// reproduce the score that chose the trial. A solver whose result moves with the row count breaks the assumption:
/// a linear multiclass model scored 0.92 to 0.97 on the 80-row folds of the 120-row Iris partition and 0.67 on the 120 rows it was
/// then fitted on, its own training rows. The refit is scored on the rows it learned; one that falls far short does not stand.
/// </summary>
public sealed class RefitReproducesTests
{
    private sealed class Row
    {
        [LoadColumn(0)] public float SepalLength { get; set; }
        [LoadColumn(1)] public float SepalWidth { get; set; }
        [LoadColumn(2)] public float PetalLength { get; set; }
        [LoadColumn(3)] public float PetalWidth { get; set; }
        [LoadColumn(4)] public string Species { get; set; } = "";
    }

    private sealed record Accuracy(string Name = "micro_accuracy", bool HigherIsBetter = true) : IMetricPolicy;

    [Theory]
    [InlineData(0.97, 0.67, 0.03, true, false)]   // the Iris refit: far below what the folds scored
    [InlineData(0.92, 0.90, 0.02, true, true)]    // a little under is what a model scored on its own rows may do
    [InlineData(0.92, 0.99, 0.02, true, true)]    // better on its own rows, as a fitted model usually is
    [InlineData(10.0, 14.0, 0.5, false, false)]   // an error metric: smaller is better, so larger is the shortfall
    [InlineData(10.0, 9.0, 0.5, false, true)]
    [InlineData(0.05, 0.04, 0.02, true, true)]    // a small score: the standard errors are the slack
    [InlineData(0.05, -0.2, 0.02, true, false)]
    public void ARefitThatFallsFarShortOfItsValidatedScoreDoesNotReproduceIt(
        double validated, double learned, double standardError, bool higherIsBetter, bool reproduces)
        => Assert.Equal(reproduces, TrialRunner.RefitReproduces(validated, learned, standardError, higherIsBetter));

    // A loss that a model drives to zero has no share of itself to be slack with: a refit scoring 0.0113 against a validated 0.00001
    // (standard error 1e-8) is a good model, not a broken one. The metric's own smallest meaningful difference is the floor.
    [Theory]
    [InlineData(0.00001, 0.0113, 1e-8, 0.0, false)]    // no floor: 4 standard errors and a tenth of nothing
    [InlineData(0.00001, 0.0113, 1e-8, 0.05, true)]    // a floor of 0.05: the refit stands
    [InlineData(0.00001, 0.70, 1e-8, 0.05, false)]     // a refit at chance level is still caught
    public void ALossNearZeroHasAnAbsoluteSlack(double validated, double learned, double standardError, double absoluteSlack, bool reproduces)
        => Assert.Equal(reproduces, TrialRunner.RefitReproduces(validated, learned, standardError, higherIsBetter: false, absoluteSlack));

    [Fact]
    public void ARefitWithNoScoreToJudgeByStands()
        => Assert.True(TrialRunner.RefitReproduces(0.9, null, 0.01, true));

    [Fact]
    public void ALinearMulticlassWinnerWhoseRefitCollapsesOnIris_IsReplacedByATrialWhoseRefitLearnedItsRows()
    {
        var ml = new MLContext(1);
        var path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "iris.csv");
        var data = ml.Data.ShuffleRows(ml.Data.LoadFromTextFile<Row>(path, separatorChar: ',', hasHeader: true), seed: 8);
        // A split on which the top trial's refit does collapse: of 24 drawn, four do.
        var split = ml.Data.TrainTestSplit(data, 0.2, seed: 2);
        var roles = new ColumnRoles("Species",
            [new("SepalLength", ColumnRole.Numeric), new("SepalWidth", ColumnRole.Numeric), new("PetalLength", ColumnRole.Numeric), new("PetalWidth", ColumnRole.Numeric)]);
        // The space the collapse was seen in, written out: the guard is what is tested, not which penalties the catalog searches.
        var strongPenalties = new SearchSpace([
            SearchDimension.Single("L1Regularization", 0.03125f, 32768, logBase: true, defaultValue: 1),
            SearchDimension.Single("L2Regularization", 0.03125f, 32768, logBase: true, defaultValue: 0.1f),
        ]);
        var request = new SearchRequest(
            [.. CandidateCatalog.Multiclass(name => name is "SdcaMaximumEntropy" or "SdcaLogisticRegressionOva").Select(c => c with { Space = strongPenalties })],
            new Accuracy(),
            scored => new Dictionary<string, double> { ["micro_accuracy"] = ml.MulticlassClassification.Evaluate(scored, "Species").MicroAccuracy },
            TimeSpan.FromMinutes(2),
            new SearchSettings(Seed: 1, Threads: 1),
            MaxTrials: 40);

        var result = new TrialRunner(request, null).Run(split.TrainSet, roles);

        var learned = ml.MulticlassClassification.Evaluate(result.Model.Transform(split.TrainSet), "Species").MicroAccuracy;
        // The search's top score is the linear model's, whose refit falls short of it on these rows: the guard ran
        // and another trainer's refit stands in.
        Assert.Equal("SdcaMaximumEntropy", result.TopScoring.Trainer);
        Assert.True(result.RefitNotReproduced, $"top {result.TopScoring.Trainer}, kept {result.Best.Trainer}");
        Assert.NotEqual("SdcaMaximumEntropy", result.Best.Trainer);
        Assert.NotNull(result.FallbackReason);
        Assert.True(learned >= 0.75, $"the model scores {learned} on the rows it was fitted on (validated {result.Best.Metrics!["micro_accuracy"]}); fallback: {result.FallbackReason}");
    }

    private sealed class Reading
    {
        public string When { get; set; } = "";
        public float X { get; set; }
        public float Y { get; set; }
    }

    private sealed record Error(string Name = "mae", bool HigherIsBetter = false) : IMetricPolicy;

    // The rows validated on are the latest half, period by period, and may be easier than the ones before them. A refit scored on all the rows it learned then falls
    // short of a score those rows never gave, and the best trial was given up for a worse one.
    [Fact]
    public void ARunSplitByTime_WhoseEarlierRowsAreHarder_KeepsItsBestTrial()
    {
        var random = new Random(5);
        var rows = Enumerable.Range(0, 1000).Select(i =>
        {
            var x = (float)random.NextDouble() * 10;
            return new Reading { When = new DateTime(2024, 1, 1).AddDays(i / 5).ToString("yyyy-MM-dd"), X = x, Y = 3 * x + (float)(random.NextDouble() - 0.5) * (i < 500 ? 8 : 0.4f) };
        }).ToList();
        var ml = new MLContext(1);
        var data = ml.Data.LoadFromEnumerable(rows);
        var request = new SearchRequest(
            [.. CandidateCatalog.Regression(name => name is "FastTree" or "FastForest")],
            new Error(),
            scored => new Dictionary<string, double> { ["mae"] = ml.Regression.Evaluate(scored, "Y").MeanAbsoluteError },
            TimeSpan.FromMinutes(2),
            new SearchSettings(Seed: 1, Threads: 1),
            Stratify: false,
            MaxTrials: 4,
            Time: "When");

        var result = new TrialRunner(request, null).Run(data, new ColumnRoles("Y", [new("X", ColumnRole.Numeric)]));

        var learned = ml.Regression.Evaluate(result.Model.Transform(data), "Y").MeanAbsoluteError;
        Assert.True(learned > 1.3 * result.BestValidation.Mean["mae"], $"the rows before are no harder: {learned} against {result.BestValidation.Mean["mae"]}");
        Assert.False(result.RefitNotReproduced, result.FallbackReason);
        Assert.Same(result.TopScoring, result.Best);
    }
}
