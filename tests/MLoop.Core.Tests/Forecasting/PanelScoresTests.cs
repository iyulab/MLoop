using System.Globalization;
using MLoop.Core.Forecasting;
using MLoop.Core.Prediction;

namespace MLoop.Core.Tests.Forecasting;

/// <summary><see cref="PanelScores"/> - the last horizon dates of a history, scored in the series' own unit.</summary>
public sealed class PanelScoresTests
{
    private static readonly PanelRecipe Recipe = new(["shop"], "date", "sales", Horizon: 2, Season: 2);

    // Ten days: a changes by 1 from one season (two days) to the next, b by 100; c never changes.
    private static PanelRows.Panel History(int days = 10, double lastOfA = 9) => PanelRows.FromRows([.. Enumerable.Range(0, days).SelectMany(d => new[] { "a", "b", "c" }.Select(shop =>
        new Dictionary<string, object>
        {
            ["date"] = new DateTime(2024, 1, 1).AddDays(d).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture),
            ["shop"] = shop,
            ["sales"] = shop == "c" ? 5.0 : (shop == "b" ? 100.0 : 1.0) * (d == days - 1 && shop == "a" ? lastOfA : d / 2),
        }))], Recipe);

    private static List<PredictionRow> Missing(PanelRows.Panel history, (string Origin, IReadOnlyList<string[]> Rows) heldOut, double by, double band) =>
        [.. PanelRows.ReadBack(Recipe, heldOut.Rows, [.. heldOut.Rows.Select(r => new PredictionRow { Score = double.Parse(r[^1], CultureInfo.InvariantCulture) })])
            .Select(r => r with { Score = r.Score + by, ScoreLowerBound = r.Score + by - band, ScoreUpperBound = r.Score + by + band })];

    [Fact]
    public void TheLastHorizonDatesAreScored_FromTheForecastMadeTheDayBeforeThem()
    {
        var history = History(lastOfA: 4);
        var heldOut = PanelScores.HeldOut(history, Recipe);

        Assert.Equal("2024-01-08", heldOut.Origin);
        Assert.Equal(3 * 2, heldOut.Rows.Count);

        // Every forecast 3 too high: a (4, 4) misses by 3 of its seasonal change of 1, b (400, 400) by 3 of 100, c (5, 5) has no change to scale by.
        var score = PanelScores.Of(history, Recipe, heldOut, Missing(history, heldOut, by: 3, band: 2));
        Assert.Equal(3, score.Metrics["mae"], 9);
        Assert.Equal(3, score.Metrics["rmse"], 9);
        Assert.Equal(6 * 3 / 818.0, score.Metrics["wape"], 9);
        Assert.Equal((3 + 0.03) / 2, score.Metrics["mase"], 9);
        Assert.Equal(0, score.Metrics["interval_coverage"]);
        Assert.True(double.IsNaN(score.BySeries["c"]));

        Assert.Equal(1, PanelScores.Of(history, Recipe, heldOut, Missing(history, heldOut, by: 3, band: 4)).Metrics["interval_coverage"]);
    }

    [Fact]
    public void TheValuesScored_AreInNothingTheModelReads()
    {
        var label = PanelRows.Columns(Recipe).Count - 1;
        var small = PanelScores.HeldOut(History(lastOfA: 4), Recipe).Rows;
        var huge = PanelScores.HeldOut(History(lastOfA: 1e6), Recipe).Rows;

        Assert.Equal(small.Select(r => string.Join(",", r[..label])), huge.Select(r => string.Join(",", r[..label])));
        Assert.NotEqual(small.Select(r => r[label]), huge.Select(r => r[label]));
    }

    [Fact]
    public void AHistoryNoLongerThanTheHorizon_IsRefused() =>
        Assert.Contains("2 dates after it", Assert.Throws<InvalidOperationException>(() => PanelScores.HeldOut(History(days: 2), Recipe)).Message, StringComparison.Ordinal);
}
