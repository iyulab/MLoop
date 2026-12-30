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
        if (!JudgedByMae(task, metric) || Count(labels) is not { Percent: var share })
            return null;
        return $"{share.ToString(CultureInfo.InvariantCulture)} % of the labels are 0, so their median is 0: judged by mae, answering 0 to every row is " +
            "the answer to beat, and a model that answers amounts near their mean scores worse than it. To forecast amounts, set metric: rmse.";
    }

    /// <summary>
    /// The flag <c>mloop analyze profile</c> raises for <paramref name="label"/>, or null. With the model's <paramref name="task"/> known, as
    /// <see cref="Notice"/> judges it; without, for a label of more than two different numbers (amounts, not classes).
    /// </summary>
    public static string? ProfileFlag(string label, IEnumerable<string> cells, string? task, string? metric)
    {
        if (task is not null && !JudgedByMae(task, metric))
            return null;
        if (Count(cells) is not { } count || (task is null && count.Distinct <= 2))
            return null;
        return $"zero-heavy-label: {label} ({count.Percent.ToString(CultureInfo.InvariantCulture)} % of its values are 0, so their median is 0: " +
            "a regression judged by mae has answering 0 to every row as the answer to beat, and a model of amounts scores worse than it; " +
            "to forecast amounts, train with metric: rmse)";
    }

    private static bool JudgedByMae(string? task, string? metric) =>
        Models.TaskTypes.Canonical(task) == "regression" && MetricNames.Canonical(task, metric) == "mae";

    /// <summary>The share of 0, as a rounded percent, and the different numbers among the cells read as numbers; null when 0 is less than <see cref="Share"/>.</summary>
    private static (double Percent, int Distinct)? Count(IEnumerable<string> cells)
    {
        var (zeros, numbers) = (0, 0);
        var distinct = new HashSet<double>();
        foreach (var cell in cells)
        {
            if (!double.TryParse(cell, NumberStyles.Float, CultureInfo.InvariantCulture, out var value) || !double.IsFinite(value))
                continue;
            numbers++;
            if (distinct.Count <= 2)
                distinct.Add(value);
            if (value == 0)
                zeros++;
        }
        if (numbers == 0 || zeros < Share * numbers)
            return null;
        return (Math.Round(100.0 * zeros / numbers), distinct.Count);
    }
}
