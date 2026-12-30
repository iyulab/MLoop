using System.Globalization;
using MLoop.Core.Prediction;

namespace MLoop.Core.Forecasting;

/// <summary>What a model of many series missed by on the last <see cref="PanelRecipe.Horizon"/> dates of a history, forecast from the date before them.</summary>
/// <param name="Origin">The date the forecast was made from; nothing after it was read but the known-ahead cells.</param>
/// <param name="Rows">The dates forecast that have a value, over all series.</param>
/// <param name="Metrics"><c>mae</c>, <c>rmse</c>, <c>wape</c>, <c>mase</c> and <c>interval_coverage</c> (<see cref="PanelScores.Of"/>).</param>
/// <param name="BySeries">Each series' scaled error, the mean absolute error over that of repeating the last season; a series that never changed from one season to the next has none (NaN).</param>
public sealed record PanelScore(string Origin, int Rows, Dictionary<string, double> Metrics, IReadOnlyDictionary<string, double> BySeries);

/// <summary>Scores the forecasts of many series against what followed, in the series' own unit.</summary>
public static class PanelScores
{
    /// <summary>What two models are paired by: a series' scaled error (<see cref="PanelScore.BySeries"/>), one a series, so that every series counts alike.</summary>
    public const string ScaledError = "scaled_error";

    /// <summary>The rows of the last horizon dates of <paramref name="history"/> that have a value, made at the date before them, with their labels.</summary>
    /// <exception cref="InvalidOperationException">The history is too short, or cannot be forecast from that date (<see cref="PanelRows.ForecastRows"/>).</exception>
    public static (string Origin, IReadOnlyList<string[]> Rows) HeldOut(PanelRows.Panel history, PanelRecipe recipe)
    {
        ArgumentNullException.ThrowIfNull(history);
        ArgumentNullException.ThrowIfNull(recipe);
        var origin = history.LastStep - recipe.Horizon;
        if (origin < 0)
            throw new InvalidOperationException($"No date of {history.Source} has {recipe.Horizon} dates after it: the last {recipe.Horizon} dates with a value of '{recipe.Label}' are scored, " +
                "against the forecast made from the date before them.");
        return PanelRows.RowsAt(history, recipe, origin, withLabel: true);
    }

    /// <summary>
    /// <paramref name="forecasts"/> (<see cref="PanelRows.ReadBack(PanelRecipe, IReadOnlyList{string[]}, IReadOnlyList{PredictionRow})"/>) of <paramref name="heldOut"/>,
    /// scored: <c>mae</c> and <c>rmse</c> over all rows; <c>wape</c>, the summed absolute error over the summed absolute values; <c>mase</c>, the mean of
    /// the series' scaled errors; <c>interval_coverage</c>, the share of rows inside their band. A metric nothing can be measured by is left out.
    /// </summary>
    public static PanelScore Of(PanelRows.Panel history, PanelRecipe recipe, (string Origin, IReadOnlyList<string[]> Rows) heldOut, IReadOnlyList<PredictionRow> forecasts)
    {
        ArgumentNullException.ThrowIfNull(history);
        ArgumentNullException.ThrowIfNull(recipe);
        ArgumentNullException.ThrowIfNull(forecasts);
        var labelAt = PanelRows.Columns(recipe).Count - 1;
        var written = heldOut.Rows.Select(r => new PredictionRow { Score = double.Parse(r[labelAt], CultureInfo.InvariantCulture) }).ToList();
        var scored = PanelRows.ReadBack(recipe, heldOut.Rows, written).Zip(forecasts, (actual, forecast) =>
                (Series: actual.Series!, Actual: actual.Score!.Value, Forecast: forecast))
            .Where(r => r.Forecast.Score is { } s && double.IsFinite(s))
            .Select(r => (r.Series, r.Actual, Error: Math.Abs(r.Forecast.Score!.Value - r.Actual), r.Forecast.ScoreLowerBound, r.Forecast.ScoreUpperBound))
            .ToList();
        if (scored.Count == 0)
            throw new InvalidOperationException("The model gave no forecast to score.");

        var origin = history.LastStep - recipe.Horizon;
        var bySeries = scored.GroupBy(r => r.Series, StringComparer.Ordinal).ToDictionary(g => g.Key,
            g => SeasonalChange(history, recipe, g.Key, origin) is > 0 and var change ? g.Average(r => r.Error) / change : double.NaN, StringComparer.Ordinal);
        var metrics = new Dictionary<string, double>
        {
            ["mae"] = scored.Average(r => r.Error),
            ["rmse"] = Math.Sqrt(scored.Average(r => r.Error * r.Error)),
        };
        if (scored.Sum(r => Math.Abs(r.Actual)) is > 0 and var total)
            metrics["wape"] = scored.Sum(r => r.Error) / total;
        if (bySeries.Values.Where(double.IsFinite).ToList() is { Count: > 0 } scaled)
            metrics["mase"] = scaled.Average();
        if (scored.All(r => r.ScoreLowerBound is not null && r.ScoreUpperBound is not null))
            metrics["interval_coverage"] = scored.Average(r => r.Actual >= r.ScoreLowerBound && r.Actual <= r.ScoreUpperBound ? 1.0 : 0.0);
        return new PanelScore(heldOut.Origin, scored.Count, metrics, bySeries);
    }

    // The mean absolute change from one season to the next, up to the origin: what repeating the last season misses by.
    private static double SeasonalChange(PanelRows.Panel history, PanelRecipe recipe, string series, int origin)
    {
        var values = history.BySeries[series];
        return values.Where(kv => kv.Key <= origin && kv.Value.Value is not null
                && values.TryGetValue(kv.Key - recipe.Season, out var before) && before.Value is not null)
            .Select(kv => Math.Abs(kv.Value.Value!.Value - values[kv.Key - recipe.Season].Value!.Value))
            .DefaultIfEmpty(0).Average();
    }
}
