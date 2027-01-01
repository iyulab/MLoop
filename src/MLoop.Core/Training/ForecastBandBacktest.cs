using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Training;

/// <summary>
/// Scores a forecasting recipe on stretches of the training series it has not seen, to give the band the width it states
/// (<see cref="ForecastBandCalibration"/>). The model itself has one such stretch — the horizon it holds out — which is
/// too few to say how wide a band must be; the same recipe (window, horizon, no stabilization) is fitted again on the
/// series before each of several earlier origins and asked to forecast what followed, and every point it forecast is
/// scored by how many native half-widths it missed by.
/// </summary>
internal static class ForecastBandBacktest
{
    /// <summary>Scored points the origins together aim at: a quantile at 0.95 of fewer rests on the largest two or three.</summary>
    internal const int TargetScores = 400;

    /// <summary>
    /// Origins before the model's own held-out stretch: as many as give <see cref="TargetScores"/> forecast points at this
    /// horizon, between 4 and 16. The stretches do not overlap — each is one horizon before the next. (Measured on generated
    /// series: at a horizon of 100, four origins held 0.96 of a true future; at a horizon of 10, sixteen held 0.97.)
    /// </summary>
    internal static int Origins(int horizon) => Math.Clamp((TargetScores + horizon - 1) / Math.Max(1, horizon), 4, 16);

    /// <summary>
    /// The most points a backtest fit reads: the ones just before its origin, ten windows of them and at least 2,000. A fit
    /// costs time in proportion to its length and to the horizon (each point is forecast), and several of them on a long
    /// series would multiply the run; the recent points are the ones the forecast is made from. Fits shorter than four
    /// windows were worse than the model they stand for and made the band too wide (0.99 held at 1,000 points of a series
    /// of 10,000), while three thousand points held the same as twenty thousand.
    /// </summary>
    internal static int SeriesCap(int windowSize) => Math.Max(2_000, 10 * windowSize);

    /// <summary>
    /// Windows of past an origin needs to be compared with the last value. The window was chosen for the whole series; a run on little more than two of them
    /// would have chosen a shorter one, and with this one its error says nothing of the model (on monthly series it rose from 0.95 to 1.35 times the last
    /// value's as the origins went back, and not at all with a window of their own).
    /// </summary>
    internal const int ComparedWindows = 3;

    private sealed class Point
    {
        public float Value { get; set; }
    }

    /// <summary>One forecast and the band it came with.</summary>
    internal readonly record struct Forecast(float[] Values, float[] Lower, float[] Upper);

    /// <summary>
    /// What the forecasts of the earlier origins say: how wide the band must be, and how far the forecasts missed beside the
    /// last value before each origin repeated.
    /// </summary>
    /// <param name="Band">The calibration of the band, or null where the series cannot give enough scored points (then the native band stands).</param>
    /// <param name="Error">The mean absolute errors, or null where no origin could be forecast from.</param>
    internal readonly record struct Result(ForecastBandCalibration? Band, ErrorBesideLastValue? Error);

    /// <summary>Mean absolute errors over the same points: the forecast's, and that of the last known value repeated.</summary>
    internal readonly record struct ErrorBesideLastValue(double Forecast, double LastValue, int Origins);

    /// <summary>
    /// Forecasts from the held-out stretch's origin and from earlier ones, and reads what those forecasts say.
    /// </summary>
    /// <param name="mlContext">Context the backtest fits run in.</param>
    /// <param name="series">Every value of the training series, in order.</param>
    /// <param name="trainSize">The points the model was fitted on; the horizon after them is its held-out stretch.</param>
    /// <param name="horizon">Steps each forecast looks ahead.</param>
    /// <param name="windowSize">The SSA window of the run.</param>
    /// <param name="ownForecast">The model's own forecast at <paramref name="trainSize"/>, of the held-out stretch (null: it gave no band).</param>
    /// <param name="configuredSeriesLength">The series length the run was asked to use (0: the fit's own length).</param>
    /// <param name="cancellationToken">Checked between fits.</param>
    internal static Result Run(
        MLContext mlContext,
        IReadOnlyList<float> series,
        int trainSize,
        int horizon,
        int windowSize,
        int configuredSeriesLength,
        Forecast? ownForecast,
        CancellationToken cancellationToken)
    {
        var scores = new List<double>();
        var origins = 0;
        double missed = 0, lastMissed = 0;
        int points = 0, compared = 0;

        if (ownForecast is { } own && trainSize + horizon <= series.Count)
        {
            origins++;
            Add(trainSize, own);
        }

        var cap = SeriesCap(windowSize);
        for (int k = 1, last = Origins(horizon); k <= last; k++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var origin = trainSize - k * horizon;
            var start = Math.Max(0, origin - cap);
            var length = origin - start;
            if (length <= 2 * windowSize)
                break;   // the earlier origins are shorter still

            var forecast = FitAndForecast(mlContext, series, start, length, horizon, windowSize, configuredSeriesLength);
            origins++;
            Add(origin, forecast);
        }

        return new Result(
            ForecastBandCalibration.Fit(scores, ForecastOutput.ConfidenceLevel, origins, horizon, windowSize),
            points > 0 ? new ErrorBesideLastValue(missed / points, lastMissed / points, compared) : null);

        void Add(int origin, Forecast forecast)
        {
            AddScores(scores, series, origin, horizon, forecast);
            if (origin < ComparedWindows * windowSize)
                return;
            compared++;
            for (var h = 0; h < Math.Min(horizon, forecast.Values.Length); h++)
            {
                missed += Math.Abs((double)series[origin + h] - forecast.Values[h]);
                lastMissed += Math.Abs((double)series[origin + h] - series[origin - 1]);
                points++;
            }
        }
    }

    private static void AddScores(List<double> scores, IReadOnlyList<float> series, int origin, int horizon, Forecast forecast)
    {
        var steps = Math.Min(horizon, Math.Min(forecast.Values.Length, Math.Min(forecast.Lower.Length, forecast.Upper.Length)));
        for (var h = 0; h < steps; h++)
        {
            if (ForecastBandCalibration.Score(series[origin + h], forecast.Values[h], forecast.Lower[h], forecast.Upper[h]) is { } score)
                scores.Add(score);
        }
    }

    /// <summary>
    /// The recipe the run fitted — the same window and horizon, with the series length the run kept ahead of its fit by a
    /// horizon — fitted on <c>series[start .. start + length)</c>, and its forecast at the last of those points.
    /// </summary>
    internal static Forecast FitAndForecast(
        MLContext mlContext, IReadOnlyList<float> series, int start, int length, int horizon, int windowSize, int configuredSeriesLength)
    {
        var seriesLength = length + horizon;
        if (configuredSeriesLength > 0)
            seriesLength = Math.Max(windowSize + 1, Math.Min(configuredSeriesLength, seriesLength));

        var points = new Point[length];
        for (var i = 0; i < length; i++)
            points[i] = new Point { Value = series[start + i] };
        var view = mlContext.Data.LoadFromEnumerable(points);

        var pipeline = mlContext.Forecasting.ForecastBySsa(
            outputColumnName: ForecastOutput.ForecastColumnName,
            inputColumnName: nameof(Point.Value),
            windowSize: windowSize,
            seriesLength: seriesLength,
            trainSize: length,
            horizon: horizon,
            shouldStabilize: false,
            confidenceLowerBoundColumn: ForecastOutput.LowerBoundColumnName,
            confidenceUpperBoundColumn: ForecastOutput.UpperBoundColumnName,
            confidenceLevel: (float)ForecastOutput.ConfidenceLevel);

        var model = pipeline.Fit(view);
        return LastForecast(model.Transform(view));
    }

    /// <summary>The forecast, and its band, of the last row of <paramref name="scored"/>.</summary>
    internal static Forecast LastForecast(IDataView scored)
    {
        var forecastCol = scored.Schema[ForecastOutput.ForecastColumnName];
        var lowerCol = scored.Schema.GetColumnOrNull(ForecastOutput.LowerBoundColumnName);
        var upperCol = scored.Schema.GetColumnOrNull(ForecastOutput.UpperBoundColumnName);
        var wanted = new List<DataViewSchema.Column> { forecastCol };
        if (lowerCol.HasValue) wanted.Add(lowerCol.Value);
        if (upperCol.HasValue) wanted.Add(upperCol.Value);

        using var cursor = scored.GetRowCursor(wanted);
        var forecastGetter = cursor.GetGetter<VBuffer<float>>(forecastCol);
        var lowerGetter = lowerCol.HasValue ? cursor.GetGetter<VBuffer<float>>(lowerCol.Value) : null;
        var upperGetter = upperCol.HasValue ? cursor.GetGetter<VBuffer<float>>(upperCol.Value) : null;

        VBuffer<float> f = default, l = default, u = default;
        while (cursor.MoveNext())
        {
            forecastGetter(ref f);
            lowerGetter?.Invoke(ref l);
            upperGetter?.Invoke(ref u);
        }

        return new Forecast(f.DenseValues().ToArray(), l.DenseValues().ToArray(), u.DenseValues().ToArray());
    }
}
