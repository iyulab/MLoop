using MLoop.Core.Training;

namespace MLoop.Core.Tests.Training;

public class LabelNameCheckTests
{
    [Theory]
    [InlineData("regression", "Score")]
    [InlineData("ranking", "Score")]
    [InlineData("recommendation", "Score")]
    [InlineData("sentence-similarity", "Score")]
    [InlineData("binary-classification", "Score")]
    [InlineData("binary-classification", "Probability")]
    [InlineData("binary-classification", "PredictedLabel")]
    [InlineData("multiclass-classification", "Score")]
    [InlineData("multiclass-classification", "PredictedLabel")]
    [InlineData("anomaly-detection", "Score")]
    [InlineData("anomaly-detection", "PredictedLabel")]
    public void ALabelNamedLikeAnAnswer_IsRefused(string task, string label)
        => Assert.Contains($"Label column '{label}'", LabelNameCheck.Refusal(task, label), StringComparison.Ordinal);

    [Theory]
    [InlineData("regression", "score")]            // columns are told apart by case
    [InlineData("regression", "Probability")]      // not a column a regression answers in
    [InlineData("regression", "ScoreValue")]
    [InlineData("binary-classification", "Label")]
    [InlineData("clustering", null)]
    [InlineData("forecasting", "Score")]
    public void AnyOtherLabel_IsNot(string task, string? label)
        => Assert.Null(LabelNameCheck.Refusal(task, label));
}
