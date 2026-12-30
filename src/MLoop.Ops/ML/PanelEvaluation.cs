using System.Globalization;
using Microsoft.ML;
using MLoop.Core.Evaluation;
using MLoop.Core.Forecasting;
using MLoop.Core.Prediction;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// What <c>mloop evaluate</c> and <c>POST /evaluate</c> measure of a model of many series (<c>panel-forecasting</c>): the last horizon dates of a
/// history are held out, forecast from the date before them, and scored in the series' own unit.
/// </summary>
public static class PanelEvaluation
{
    /// <summary>Why a column cannot weight or slice this evaluation, or <c>null</c> when neither was asked for.</summary>
    public static string? Refusal(string? weight, string? sliceBy) =>
        !string.IsNullOrWhiteSpace(weight) ? $"A weight ({weight.Trim()}) counts rows, and a forecast of many series is scored by date and series: evaluate without it."
        : !string.IsNullOrWhiteSpace(sliceBy) ? $"Slices ({sliceBy.Trim()}) are not made of a forecast of many series: evaluate without them, or on a file of the series you want apart."
        : null;

    /// <summary>
    /// The sentence to warn with when the model learned dates it is scored on, being fitted again on its whole table after it was measured
    /// (<see cref="MLoop.Core.Models.TestPeriod.RefitThrough"/>), or <c>null</c>.
    /// </summary>
    public static string? LearnedDatesWarning(string experimentId, ExperimentData experiment, string historyPath)
    {
        ArgumentNullException.ThrowIfNull(experiment);
        if (experiment.Config.Panel is not { } recipe || experiment.Result?.TestPeriod?.RefitThrough is not { } through
            || !DateTime.TryParse(through, CultureInfo.InvariantCulture, DateTimeStyles.None, out var learned)
            || PanelRows.Read(historyPath, recipe).BeforeLast(recipe.Horizon - 1) is not { } first || first > learned)
            return null;
        return $"{experimentId} was fitted on every date up to {through} (panel.refit), and the dates scored start at {PanelRows.Format(first)}: " +
            "it learned some of these answers, so the score is better than its forecasts will be. Give a history that ends at least one horizon later.";
    }

    /// <summary>The model's score on the last horizon dates of <paramref name="historyPath"/>.</summary>
    /// <exception cref="InvalidOperationException">The history cannot be read, or not forecast from the date before them.</exception>
    public static PanelScore Evaluate(string modelPath, ExperimentData experiment, string historyPath)
    {
        ArgumentNullException.ThrowIfNull(experiment);
        var recipe = experiment.Config.Panel ?? throw new InvalidOperationException("The experiment records no panel: it was not trained on many series.");
        var schema = experiment.Config.InputSchema ?? throw new InvalidOperationException("The experiment records no input schema; train it again.");
        var history = PanelRows.Read(historyPath, recipe);
        var heldOut = PanelScores.HeldOut(history, recipe);
        // Asked as the regression the rows were trained by; the label is not among what it is given.
        var asked = PanelRows.ByColumn(recipe, heldOut.Rows);
        foreach (var row in asked)
            row.Remove(PanelRows.LabelColumn);
        var answers = new PredictionService(new MLContext(seed: 42)).Predict(asked, schema, modelPath, "regression", experiment.Config.LabelColumn,
            RegressionInterval.FromMetrics("regression", experiment.Metrics)).Rows;
        return PanelScores.Of(history, recipe, heldOut, PanelRows.ReadBack(recipe, heldOut.Rows, answers));
    }

    /// <summary>
    /// The baseline on the same dates, and the two paired by each series' scaled error: the dates of one series miss together, so a series is
    /// one observation and not its dates.
    /// </summary>
    public static Comparison Compare(PanelScore candidate, ExperimentData candidateData, ComparisonBaseline baseline, string historyPath)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(candidateData);
        ArgumentNullException.ThrowIfNull(baseline);
        var (mine, other) = (candidateData.Config.Panel!, baseline.Data!.Config.Panel!);
        if (mine.Horizon != other.Horizon || !Same(mine.Label, other.Label) || !Same(mine.Time, other.Time)
            || !mine.Series.SequenceEqual(other.Series, StringComparer.OrdinalIgnoreCase) || mine.Season != other.Season)
            throw new InvalidOperationException($"against {baseline.ExperimentId}: it forecasts '{other.Label}' of {string.Join(", ", other.Series)} by {other.Time}, {other.Horizon} steps ahead with a season of {other.Season}; " +
                $"this one '{mine.Label}' of {string.Join(", ", mine.Series)} by {mine.Time}, {mine.Horizon} steps ahead with a season of {mine.Season} — the two are not scored on the same dates.");
        var score = Evaluate(baseline.ModelPath!, baseline.Data, historyPath);
        var names = candidate.BySeries.Keys.Intersect(score.BySeries.Keys).Order(StringComparer.Ordinal).ToList();
        var paired = PairedComparison.Compare(PanelScores.ScaledError, [.. names.Select(n => candidate.BySeries[n])], [.. names.Select(n => score.BySeries[n])]);
        return paired.Rows == 0
            ? new Comparison(baseline.ExperimentId!, score.Metrics, null, "No series changed from one season to the next, so none has an error to scale and pair.")
            : new Comparison(baseline.ExperimentId!, score.Metrics, paired, null);
    }

    private static bool Same(string a, string b) => string.Equals(a, b, StringComparison.OrdinalIgnoreCase);
}
