using MLoop.Core.Prediction;

namespace MLoop.Core.Tests.Prediction;

public class ConfidencePolicyTests
{
    [Fact]
    public void Classification_MaxClassProbability()
    {
        var row = new PredictionRow
        {
            Probabilities = new() { ["A"] = 0.7, ["B"] = 0.2, ["C"] = 0.1 },
        };
        Assert.Equal(0.7, ConfidencePolicy.Compute(row, "multiclass-classification")!.Value, 6);
    }

    [Fact]
    public void Binary_ConfidentNegative_MaxOverBothClasses()
    {
        // A confident "False" (P(True)=0.02) must read as high-confidence via the max, not low.
        var row = new PredictionRow
        {
            Probabilities = new() { ["True"] = 0.02, ["False"] = 0.98 },
            Score = 0.02,
        };
        Assert.Equal(0.98, ConfidencePolicy.Compute(row, "binary-classification")!.Value, 6);
    }

    [Theory]
    // Anomaly confidence = distance from the 0.5 decision boundary: |score-0.5|*2.
    [InlineData(0.986, 0.972)]
    [InlineData(0.197, 0.606)]
    [InlineData(0.5, 0.0)]
    [InlineData(1.0, 1.0)]
    public void Anomaly_BoundaryDistance(double anomalyScore, double expected)
    {
        var row = new PredictionRow { IsAnomaly = true, AnomalyScore = anomalyScore };
        Assert.Equal(expected, ConfidencePolicy.Compute(row, "anomaly-detection")!.Value, 3);
    }

    // A table anomaly model judged against its own threshold T: the share of T between the score and T, up to one. With T = 0.5
    // (a model without the file) this is the rule above.
    [Theory]
    [InlineData(2.0, 2.0, 0.0)]     // on the threshold: no confidence either way
    [InlineData(0.0, 2.0, 1.0)]     // a perfect inlier
    [InlineData(1.0, 2.0, 0.5)]
    [InlineData(3.0, 2.0, 0.5)]
    [InlineData(4.0, 2.0, 1.0)]     // twice the threshold
    [InlineData(40.0, 2.0, 1.0)]    // far beyond: clamped, not above one
    public void Anomaly_DistanceFromTheModelsOwnThreshold(double anomalyScore, double threshold, double expected)
    {
        var row = new PredictionRow { IsAnomaly = anomalyScore > threshold, AnomalyScore = anomalyScore };
        Assert.Equal(expected, ConfidencePolicy.Compute(row, "anomaly-detection", anomalyThreshold: threshold)!.Value, 3);
    }

    [Fact]
    public void Anomaly_WithoutAThreshold_KeepsTheHalfBoundary()
    {
        var row = new PredictionRow { IsAnomaly = false, AnomalyScore = 0.25 };
        Assert.Equal(0.5, ConfidencePolicy.Compute(row, "anomaly-detection", anomalyThreshold: null)!.Value, 3);
        Assert.Equal(0.5, ConfidencePolicy.Compute(row, "anomaly-detection", anomalyThreshold: 0)!.Value, 3);
    }

    // Guard: a time-series-anomaly row carries the detector's RAW score (SrCnn spectral residual /
    // SSA raw score), not a [0,1] probability with a 0.5 boundary — applying the anomaly boundary rule
    // to it would fabricate a confidence. TS-anomaly stays null until its signal mapping lands (P3-3).
    [Fact]
    public void TimeSeriesAnomaly_RawScore_NoFabricatedConfidence()
    {
        var row = new PredictionRow { IsAnomaly = true, AnomalyScore = 0.85 };
        Assert.Null(ConfidencePolicy.Compute(row, "time-series-anomaly"));
    }

    [Theory]
    // Regression band normalized by residual_std (k=3): 1 - half/(3*std). std=2 -> denom=6.
    [InlineData(14.0, 16.0, 0.8333)]  // narrow (half=1) -> high
    [InlineData(12.0, 18.0, 0.5000)]  // moderate (half=3)
    [InlineData(8.0, 22.0, 0.0000)]   // wide (half=7) -> clamped to 0
    public void Regression_BandNormalizedByResidualStd(double lower, double upper, double expected)
    {
        var row = new PredictionRow { Score = 15.0, ScoreLowerBound = lower, ScoreUpperBound = upper };
        Assert.Equal(expected, ConfidencePolicy.Compute(row, "regression", residualStd: 2.0)!.Value, 3);
    }

    [Fact]
    public void Regression_NarrowerBand_IsMoreConfident()
    {
        var narrow = new PredictionRow { Score = 15.0, ScoreLowerBound = 14.0, ScoreUpperBound = 16.0 };
        var wide = new PredictionRow { Score = 15.0, ScoreLowerBound = 10.0, ScoreUpperBound = 20.0 };
        Assert.True(ConfidencePolicy.Compute(narrow, "regression", 3.0) >
                    ConfidencePolicy.Compute(wide, "regression", 3.0));
    }

    [Fact]
    public void Regression_ABandThatIsAFactor_IsAsSureOfASmallValueAsOfALargeOne()
    {
        // Twice and half the score: a half-width of ln 2 between logarithms, against three of their spread.
        var expected = 1 - Math.Log(2) / (3 * 0.5);
        foreach (var score in new[] { 5.0, 5000.0 })
        {
            var row = new PredictionRow { Score = score, ScoreLowerBound = score / 2, ScoreUpperBound = score * 2 };
            Assert.Equal(expected, ConfidencePolicy.Compute(row, "regression", residualStd: 0.5, ratioInterval: true)!.Value, 6);
        }
    }

    [Fact]
    public void Regression_BandWithoutResidualStd_FallsBackToScoreRelative()
    {
        // No residual scale (old model): 1 - min(half/|Score|, 1). half=3, |Score|=15 -> 0.8.
        var row = new PredictionRow { Score = 15.0, ScoreLowerBound = 12.0, ScoreUpperBound = 18.0 };
        Assert.Equal(0.8, ConfidencePolicy.Compute(row, "regression", residualStd: null)!.Value, 3);
    }

    [Fact]
    public void Regression_NoBand_ReturnsNull()
    {
        // A bare regression point estimate carries no confidence signal (Score is a target value).
        var row = new PredictionRow { Score = 12.5 };
        Assert.Null(ConfidencePolicy.Compute(row, "regression"));
    }

    // ranking/recommendation Scores are relative ranking scores / predicted ratings on the
    // label's own scale, not [0,1] confidences — clamping fabricated a constant 1.0 for every
    // recommendation row (rating 1-5 always clamps to 1). Honest null until the top-k score-margin
    // signal is designed.
    [Theory]
    [InlineData("ranking", 0.42)]
    [InlineData("ranking", -1.3)]
    [InlineData("recommendation", 3.96)]  // live: MatrixFactorization rating → was confidence 1.0
    public void RankingAndRecommendation_ScoreIsNotAConfidence_ReturnsNull(string taskType, double score)
    {
        var row = new PredictionRow { Score = score };
        Assert.Null(ConfidencePolicy.Compute(row, taskType));
    }

    [Fact]
    public void Probabilities_TakePrecedenceOverScore()
    {
        var row = new PredictionRow
        {
            Probabilities = new() { ["A"] = 0.9, ["B"] = 0.1 },
            Score = 0.3,
        };
        Assert.Equal(0.9, ConfidencePolicy.Compute(row, "binary-classification")!.Value, 6);
    }

    [Fact]
    public void NonFiniteOrOutOfRange_ClampedToUnitInterval()
    {
        var nan = new PredictionRow { Probabilities = new() { ["A"] = double.NaN } };
        Assert.Equal(0.0, ConfidencePolicy.Compute(nan, "binary-classification")!.Value, 6);
    }

    [Fact]
    public void NoSignal_ReturnsNull()
    {
        Assert.Null(ConfidencePolicy.Compute(new PredictionRow { ClusterId = 3 }, "clustering"));
    }
}
