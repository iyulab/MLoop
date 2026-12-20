using Microsoft.ML;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Evaluation;

/// <summary>The score of an answer that reads no feature: taken from the training rows, measured on the test rows.</summary>
public class ConstantAnswersTests
{
    private static readonly string[] RegressionMetrics = ["r_squared", "rmse", "mae", "mse"];
    private readonly MLContext _ml = new(1);

    private sealed class Number { public float Label { get; set; } public float Weight { get; set; } = 1; }

    private sealed class Dated { public string Month { get; set; } = ""; public float Label { get; set; } public float Weight { get; set; } = 1; }

    private sealed class Word { public string Label { get; set; } = ""; public float Weight { get; set; } = 1; }

    private sealed class Flag { public bool Label { get; set; } }

    private IDataView Numbers(params float[] labels) => _ml.Data.LoadFromEnumerable(labels.Select(l => new Number { Label = l }));

    private IDataView Words(params string[] labels) => _ml.Data.LoadFromEnumerable(labels.Select(l => new Word { Label = l }));

    [Fact]
    public void ARegression_IsAnsweredWithTheTrainingRowsMeanAndMedian()
    {
        var answers = ConstantAnswers.Of(Numbers(1, 2, 9), Numbers(2, 6), "regression", "Label", null, RegressionMetrics)!;

        Assert.Equal([(ConstantAnswer.Mean, 4.0), (ConstantAnswer.Median, 2.0)], answers.Select(a => (a.Answer, a.Value!.Value)));
        Assert.Equal(2.0, answers[0].Metrics["mae"], 9);
        Assert.Equal(2.0, answers[0].Metrics["rmse"], 9);
        Assert.Equal(0.0, answers[0].Metrics["r_squared"], 9);
        Assert.Equal(2.0, answers[1].Metrics["mae"], 9);
        Assert.Equal(Math.Sqrt(8), answers[1].Metrics["rmse"], 9);
        Assert.Equal(-1.0, answers[1].Metrics["r_squared"], 9);
    }

    [Fact]
    public void ALabelThatMovedOn_LeavesTheMeanBelowZero()
    {
        // The test rows' own mean is not known beforehand: R² 0 is out of reach of a constant when the label has moved.
        var answers = ConstantAnswers.Of(Numbers(1, 2, 3), Numbers(11, 12, 13), "regression", "Label", null, RegressionMetrics)!;
        Assert.True(answers[0].Metrics["r_squared"] < -100);
    }

    [Fact]
    public void ARunSplitByTime_IsAlsoAnsweredWithTheLatestLevel()
    {
        // Not in the order of time; the latest month's third row has no label and the fourth no weight.
        var train = _ml.Data.LoadFromEnumerable(new[]
        {
            new Dated { Month = "2024-03-01", Label = 30 }, new Dated { Month = "2024-01-01", Label = 2 }, new Dated { Month = "2024-03-01", Label = 34 },
            new Dated { Month = "2024-03-01", Label = float.NaN }, new Dated { Month = "2024-03-01", Label = 900, Weight = 0 }, new Dated { Month = "2024-02-01", Label = 10 },
        });
        var test = _ml.Data.LoadFromEnumerable(new[] { new Dated { Month = "2024-04-01", Label = 36 }, new Dated { Month = "2024-05-01", Label = 40 } });

        var answers = ConstantAnswers.Of(train, test, "regression", "Label", "Weight", RegressionMetrics, "Month")!;

        Assert.Equal([ConstantAnswer.Mean, ConstantAnswer.Median, ConstantAnswer.Latest], answers.Select(a => a.Answer));
        Assert.Equal(32, answers[2].Value!.Value, 9);
        Assert.Equal(6, answers[2].Metrics["mae"], 9);
        Assert.Equal(ConstantAnswer.Latest, ConstantAnswers.Best(answers, "r_squared")!.Value.Answer.Answer);
    }

    [Fact]
    public void Weights_CountInTheAnswerAndInItsScore()
    {
        var train = _ml.Data.LoadFromEnumerable(new[] { new Number { Label = 0, Weight = 3 }, new Number { Label = 8, Weight = 1 }, new Number { Label = 100, Weight = 0 } });
        var test = _ml.Data.LoadFromEnumerable(new[] { new Number { Label = 2, Weight = 1 }, new Number { Label = 6, Weight = 3 } });

        var answers = ConstantAnswers.Of(train, test, "regression", "Label", "Weight", RegressionMetrics)!;

        Assert.Equal(2.0, answers[0].Value!.Value, 9);
        Assert.Equal(3.0, answers[0].Metrics["mae"], 9);
        Assert.Equal(0.0, answers[1].Value!.Value, 9);
        Assert.Equal(5.0, answers[1].Metrics["mae"], 9);
    }

    [Fact]
    public void ATestLabelOfOneValue_HasNoRSquared()
    {
        var answers = ConstantAnswers.Of(Numbers(1, 2, 3), Numbers(5, 5), "regression", "Label", null, RegressionMetrics)!;
        Assert.All(answers, a => Assert.DoesNotContain("r_squared", a.Metrics.Keys));
        Assert.All(answers, a => Assert.Contains("mae", a.Metrics.Keys));
    }

    [Fact]
    public void AMulticlass_IsAnsweredWithTheTrainingRowsMostCommonClass()
    {
        // 'a' leads in training and not in the test rows, as happens when a split holds out whole groups or the latest rows.
        var answers = ConstantAnswers.Of(Words("a", "a", "b", "c"), Words("a", "b", "b", "c"), "multiclass-classification", "Label", null,
            ["micro_accuracy", "macro_accuracy", "log_loss"])!;

        var common = Assert.Single(answers, a => a.Answer == ConstantAnswer.MostCommonClass);
        Assert.Equal(0.25, common.Metrics["micro_accuracy"], 9);
        Assert.Equal(1.0 / 3, common.Metrics["macro_accuracy"], 9);
        var shares = Assert.Single(answers, a => a.Answer == ConstantAnswer.ClassShares);
        Assert.Equal(-(0.25 * Math.Log(0.5) + 0.75 * Math.Log(0.25)), shares.Metrics["log_loss"], 9);
    }

    [Fact]
    public void ClassesBroughtToOneCount_AreScoredByTheOneRightForMostTestRows()
    {
        var answers = ConstantAnswers.Of(Words("a", "a", "b", "b"), Words("a", "b", "b", "b"), "multiclass-classification", "Label", null, ["micro_accuracy"])!;
        Assert.Equal(0.75, Assert.Single(answers).Metrics["micro_accuracy"], 9);
    }

    [Fact]
    public void ATestClassNoTrainingRowHas_HasNoLogLoss()
    {
        var answers = ConstantAnswers.Of(Words("a", "a", "b"), Words("a", "z"), "multiclass-classification", "Label", null, ["micro_accuracy", "log_loss"])!;
        Assert.Equal([ConstantAnswer.MostCommonClass], answers.Select(a => a.Answer));
    }

    [Fact]
    public void ABinary_IsScoredByItsAccuracy()
    {
        IDataView Flags(params bool[] labels) => _ml.Data.LoadFromEnumerable(labels.Select(l => new Flag { Label = l }));
        var answers = ConstantAnswers.Of(Flags(false, false, true), Flags(false, false, false, true), "binary-classification", "Label", null, ["accuracy", "auc"])!;
        Assert.Equal(0.75, Assert.Single(answers).Metrics["accuracy"], 9);
        Assert.Null(ConstantAnswers.Best(answers, "auc"));
    }

    [Fact]
    public void AnotherTask_HasNone()
        => Assert.Null(ConstantAnswers.Of(Numbers(1, 2), Numbers(1, 2), "ranking", "Label", null, RegressionMetrics));

    [Fact]
    public void TheBetterAnswer_IsChosenByTheMetricsDirection()
    {
        // A skewed label: the median makes the smaller absolute error, the mean the smaller squared one.
        var answers = ConstantAnswers.Of(Numbers(1, 1, 1, 97), Numbers(1, 1, 1, 97), "regression", "Label", null, RegressionMetrics);
        Assert.Equal(ConstantAnswer.Median, ConstantAnswers.Best(answers, "mae")!.Value.Answer.Answer);
        Assert.Equal(ConstantAnswer.Mean, ConstantAnswers.Best(answers, "rmse")!.Value.Answer.Answer);
        Assert.Equal(ConstantAnswer.Mean, ConstantAnswers.Best(answers, "r_squared")!.Value.Answer.Answer);
    }
}
