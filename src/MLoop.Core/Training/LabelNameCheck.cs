namespace MLoop.Core.Training;

/// <summary>
/// A label column named like a column the model answers in. ML.NET's trainers answer in <c>Score</c>, <c>Probability</c> and
/// <c>PredictedLabel</c>, and an answer takes the place of a column of its name: what is then read as the true value is the answer itself, so
/// every model compares equal to the truth and is reported as perfect.
/// </summary>
public static class LabelNameCheck
{
    /// <summary>
    /// The refusal for <paramref name="labelColumn"/> as the label of <paramref name="task"/>, or <see langword="null"/> when no answer takes its
    /// place. Names are told apart by case, as the columns are: a label <c>score</c> is read beside the answer <c>Score</c>.
    /// </summary>
    public static string? Refusal(string task, string? labelColumn)
    {
        string[] answers = Models.TaskTypes.Canonical(task) switch
        {
            "regression" or "ranking" or "recommendation" or "sentence-similarity" => ["Score"],
            "binary-classification" => ["Score", "Probability", "PredictedLabel"],
            "multiclass-classification" or "anomaly-detection" => ["Score", "PredictedLabel"],
            _ => [],
        };
        return !answers.Contains(labelColumn, StringComparer.Ordinal) ? null
            : $"Label column '{labelColumn}' has the name of a column a {task} model answers in ({string.Join(", ", answers)}): the answer would take the label's " +
              $"place and every score would compare the model with itself. Rename the column in the file (for example '{labelColumn}Value') and train again.";
    }
}
