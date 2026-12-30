using MLoop.Core.Evaluation;

namespace MLoop.Core.Tests.Evaluation;

/// <summary>
/// <see cref="ZeroHeavyLabel"/> — a regression judged by absolute error whose labels are mostly 0 has 0 as the answer to beat, which is said
/// before training, with the metric that judges amounts.
/// </summary>
public class ZeroHeavyLabelTests
{
    private static IEnumerable<string> Labels(int zeros, int others) =>
        Enumerable.Repeat("0", zeros).Concat(Enumerable.Range(1, others).Select(i => (i % 5 + 1).ToString(System.Globalization.CultureInfo.InvariantCulture)));

    [Fact]
    public void MostlyZeroLabelsJudgedByAbsoluteError_AreSaid_WithTheShareAndTheOtherMetric()
    {
        var said = ZeroHeavyLabel.Notice(Labels(70, 30), "regression", "mae");

        Assert.NotNull(said);
        Assert.Contains("70 %", said, StringComparison.Ordinal);
        Assert.Contains("rmse", said, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(40, 60, "regression", "mae")]        // fewer than half are 0: the median is not 0
    [InlineData(70, 30, "regression", "rmse")]       // a squared error judges amounts
    [InlineData(70, 30, "regression", "r_squared")]
    [InlineData(70, 30, "binary-classification", "mae")]
    public void AnythingElse_IsNotSaid(int zeros, int others, string task, string metric)
        => Assert.Null(ZeroHeavyLabel.Notice(Labels(zeros, others), task, metric));

    [Theory]
    [InlineData(null, null)]              // a label given alone: amounts, for more than two different numbers
    [InlineData("regression", "mae")]
    public void TheProfile_FlagsAMostlyZeroLabel_WithTheShareAndTheOtherMetric(string? task, string? metric)
    {
        var flag = ZeroHeavyLabel.ProfileFlag("sales", Labels(70, 30), task, metric);

        Assert.NotNull(flag);
        Assert.StartsWith("zero-heavy-label: sales (70 %", flag, StringComparison.Ordinal);
        Assert.Contains("metric: rmse", flag, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("regression", "rmse")]
    [InlineData("regression", "auto")]          // r_squared, a squared error
    [InlineData("binary-classification", "auto")]
    public void TheProfile_DoesNotFlagALabelAModelJudgesOtherwise(string task, string metric)
        => Assert.Null(ZeroHeavyLabel.ProfileFlag("sales", Labels(70, 30), task, metric));

    [Fact]
    public void TheProfile_DoesNotFlagALabelOfTwoValues_GivenAlone()
        => Assert.Null(ZeroHeavyLabel.ProfileFlag("churned", Enumerable.Repeat("0", 70).Concat(Enumerable.Repeat("1", 30)), null, null));

    [Fact]
    public void EmptyAndUnreadableCells_AreNotCounted_AndZeroIsReadInAnySpelling()
    {
        string[] labels = ["0.0", "0", "-0", "", "n/a", "3", "0e0"];

        Assert.Contains("80 %", ZeroHeavyLabel.Notice(labels, "regression", "MAE"), StringComparison.Ordinal);
        Assert.Null(ZeroHeavyLabel.Notice(["", "n/a"], "regression", "mae"));
    }
}
