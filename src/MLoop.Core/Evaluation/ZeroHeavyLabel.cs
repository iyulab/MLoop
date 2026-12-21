using System.Globalization;

namespace MLoop.Core.Evaluation;

/// <summary>
/// A regression whose labels are mostly 0 — sales of an item on most days, claims of most policies — judged by absolute error: the error is least
/// for the labels' median, which is 0, so answering 0 to every row is what a model has to beat, and a model that answers amounts near their mean
/// scores worse than it however well it learned them. Nothing is wrong with the data or the model; the metric asks for another answer than amounts.
/// </summary>
public static class ZeroHeavyLabel
{
    /// <summary>The share of 0 among the labels read as numbers from which it is said.</summary>
    public const double Share = 0.5;

    /// <summary>
    /// What to say before training on <paramref name="labels"/> for <paramref name="task"/> judged by <paramref name="metric"/>, or null.
    /// Empty cells and cells that are no number are not counted.
    /// </summary>
    public static string? Notice(IEnumerable<string> labels, string? task, string? metric)
    {
        if (Models.TaskTypes.Canonical(task) != "regression" || MetricNames.Canonical(task, metric) != "mae")
            return null;
        var (zeros, numbers) = (0, 0);
        foreach (var cell in labels)
        {
            if (!double.TryParse(cell, NumberStyles.Float, CultureInfo.InvariantCulture, out var value) || !double.IsFinite(value))
                continue;
            numbers++;
            if (value == 0)
                zeros++;
        }
        if (numbers == 0 || zeros < Share * numbers)
            return null;
        var share = Math.Round(100.0 * zeros / numbers);
        return $"{share.ToString(CultureInfo.InvariantCulture)} % of the labels are 0, so their median is 0: judged by mae, answering 0 to every row is " +
            "the answer to beat, and a model that answers amounts near their mean scores worse than it. To forecast amounts, set metric: rmse.";
    }
}
