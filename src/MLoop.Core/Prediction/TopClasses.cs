using System.Globalization;

namespace MLoop.Core.Prediction;

/// <summary>
/// How many of a classifier's class probabilities an answer carries: <c>POST /predict?topClasses=</c> and
/// <c>mloop predict --json --top-classes</c>. A label of hundreds of classes answers every row with all of them — measured, three
/// rows of a 303-class model came to 29,006 characters — when a caller that reads the predicted label and its confidence needs none,
/// and one that shows alternatives needs a few.
/// </summary>
public static class TopClasses
{
    /// <summary>The tasks whose rows carry <see cref="PredictionRow.Probabilities"/>.</summary>
    public static bool Applies(string? taskType) =>
        Models.TaskTypes.Canonical(taskType) is "binary-classification" or "multiclass-classification" or "text-classification" or "image-classification";

    /// <summary>
    /// The count asked for, or the reason it cannot be read: a whole number from 0. <paramref name="name"/> is how the caller wrote the
    /// option (<c>topClasses</c>, <c>--top-classes</c>), so the refusal names it.
    /// </summary>
    public static (int? Count, string? Error) Parse(string? raw, string name)
    {
        if (raw is null)
            return (null, null);
        return int.TryParse(raw.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out var count)
            ? (count, null)
            : (null, $"{name} must be a whole number from 0 (0 leaves the class probabilities out), got '{raw}'.");
    }

    /// <summary>
    /// The rows with at most <paramref name="count"/> class probabilities each — the most probable ones, the predicted label always among
    /// them — or with none when <paramref name="count"/> is 0. Kept classes keep their own probabilities, so they no longer sum to 1.
    /// </summary>
    public static List<PredictionRow> Keep(IReadOnlyList<PredictionRow> rows, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        return [.. rows.Select(row => Keep(row, count))];
    }

    private static PredictionRow Keep(PredictionRow row, int count)
    {
        if (row.Probabilities is not { } all || all.Count <= count)
            return row;
        if (count == 0)
            return row with { Probabilities = null };
        // Highest first; the predicted label before an equal one, so a tie at the cut never drops the answer itself.
        var kept = all
            .OrderByDescending(kv => kv.Value)
            .ThenBy(kv => string.Equals(kv.Key, row.PredictedLabel, StringComparison.Ordinal) ? 0 : 1)
            .Take(count)
            .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.Ordinal);
        return row with { Probabilities = kept };
    }
}
