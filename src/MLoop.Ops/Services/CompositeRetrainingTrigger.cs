using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;
using MLoop.Ops.Interfaces;

namespace MLoop.Ops.Services;

/// <summary>
/// The retraining conditions a model is checked against when nobody names others — one list, read by
/// <c>mloop trigger check</c> and <c>GET /trigger</c> alike. Before it existed the CLI checked accuracy
/// and feedback volume while the API checked only the time since training, so the same model got two
/// different answers depending on which surface asked.
/// </summary>
public static class RetrainingDefaults
{
    /// <summary>Retrain when feedback accuracy falls below this.</summary>
    public const double AccuracyThreshold = 0.7;

    /// <summary>Retrain once this many feedback entries are available.</summary>
    public const int FeedbackVolume = 100;

    /// <summary>Retrain when the latest training is older than this many days.</summary>
    public const int IntervalDays = TimeBasedTrigger.DefaultRetrainingIntervalDays;

    /// <summary>Condition names — also what a caller matches to override one default.</summary>
    public const string AccuracyName = "accuracy_threshold";
    public const string FeedbackVolumeName = "feedback_count";
    public const string IntervalName = "Scheduled Retraining";
    public const string DriftName = "input_drift";
    public const string CoverageName = "interval_coverage";
    public const string ErrorRiseName = "error_rise";
    public const string ErrorChangeName = "error_change";

    /// <summary>
    /// How many times the error the model made on its held-out rows its feedback error must be established at before retraining is
    /// recommended (the lower end of the 95 % interval of the feedback RMSE, not its point estimate). Measured, not guessed
    /// (<c>scripts/error-rise-measure.py</c>, 27 table × seed cells of public regression tables): the error a model makes on fresh rows of
    /// its own distribution reads 0.87 to 1.18 times its held-out error — the held-out rows are a small sample — so a ratio of 1 reads
    /// that noise as a rise once the feedback is large (two thirds of the cells would fire), and 1.25 never does (none of 27), while a model
    /// whose error has doubled is caught on 100 rows every time and one whose error rose by half on 100 rows about half the time.
    /// </summary>
    public const double ErrorRiseRatio = 1.25;

    /// <summary>
    /// How far below the level an interval states its coverage may fall before retraining is recommended: a «90 %» interval that
    /// holds 86 % of the time is not what a retraining is for, one that holds 56 % is. A default, not a measurement — the same
    /// kind of number as <see cref="AccuracyThreshold"/>. The judgment is on evidence, not on the point estimate
    /// (<see cref="AccuracyUpperBound"/>).
    /// </summary>
    public const double CoverageShortfall = 0.05;

    /// <summary>Retrain when any input column's PSI against the training profile reaches this (significant drift).</summary>
    public const double DriftThreshold = MLoop.Core.Monitoring.DriftMeasure.SignificantThreshold;

    /// <summary>
    /// The feedback an accuracy judgment needs before it can recommend retraining — below it, a handful of wrong
    /// answers would read as a collapse. Counted as <see cref="FeedbackMetrics.EffectiveSampleSize"/>.
    /// </summary>
    public const int MinimumAccuracyFeedback = 30;

    /// <summary>The normal quantile of the accuracy interval: 95% two-sided.</summary>
    public const double AccuracyConfidenceZ = 1.959964;

    /// <summary>
    /// The upper end of the Wilson score interval for an accuracy of <paramref name="accuracy"/> on
    /// <paramref name="n"/> rows — the most accurate the model can plausibly be. Accuracy has dropped below a
    /// threshold when this is below it, not when the point estimate is: Wilson rather than the normal
    /// approximation because it stays inside [0, 1] and honest at the small counts feedback starts with.
    /// </summary>
    public static double AccuracyUpperBound(double accuracy, double n)
    {
        if (n <= 0)
            return 1;
        var z2 = AccuracyConfidenceZ * AccuracyConfidenceZ;
        var centre = accuracy + z2 / (2 * n);
        var margin = AccuracyConfidenceZ * Math.Sqrt(accuracy * (1 - accuracy) / n + z2 / (4 * n * n));
        return Math.Min(1, (centre + margin) / (1 + z2 / n));
    }

    /// <summary>
    /// How far below the accuracy a classifier made on its own held-out rows its accuracy on feedback must be established before
    /// <c>mloop retrain</c> calls it worse: the held-out score is itself read from a few hundred rows (± 0.01 to 0.02 at 300), so a
    /// model that is as good as it was must not read as worse for that alone. A default, as <see cref="AccuracyThreshold"/> is.
    /// </summary>
    public const double HeldOutAccuracyMargin = 0.02;

    /// <summary>
    /// Whether a classifier's accuracy on <paramref name="effectiveRows"/> rows of feedback is established below the accuracy it made on
    /// its held-out rows: the upper end of its 95 % interval (<see cref="AccuracyUpperBound"/>) under
    /// <paramref name="heldOutAccuracy"/> less <see cref="HeldOutAccuracyMargin"/>. Fewer than <see cref="MinimumAccuracyFeedback"/>
    /// effective rows say nothing. The fixed <see cref="AccuracyThreshold"/> asks «is it bad»; this asks «is it worse than it was» —
    /// a model that answered 0.96 and now answers 0.66 is not under 0.70, and has lost a third of what it knew.
    /// </summary>
    public static bool AccuracyFellBelowHeldOut(double accuracy, double effectiveRows, double heldOutAccuracy)
        => effectiveRows >= MinimumAccuracyFeedback
           && AccuracyUpperBound(accuracy, effectiveRows) < heldOutAccuracy - HeldOutAccuracyMargin;

    /// <summary>
    /// Whether a value model's error on feedback is established at <see cref="ErrorRiseRatio"/> times the RMSE it made on its held-out
    /// rows or more — the rule of <c>error_rise</c> (<see cref="ErrorLowerBound"/>), for a caller that holds the error itself.
    /// </summary>
    public static bool ErrorRoseAboveHeldOut(MLoop.DataStore.Interfaces.ValueError error, double heldOutRmse, double ratio = ErrorRiseRatio)
    {
        ArgumentNullException.ThrowIfNull(error);
        return error.EffectiveN >= MinimumAccuracyFeedback && heldOutRmse > 0 && ErrorLowerBound(error) >= ratio * heldOutRmse;
    }

    public static RetrainingCondition Accuracy(double threshold = AccuracyThreshold) =>
        new(ConditionType.AccuracyDrop, AccuracyName, threshold,
            $"Trigger retraining when accuracy drops below {threshold:P0}");

    public static RetrainingCondition Coverage(double shortfall = CoverageShortfall) =>
        new(ConditionType.IntervalCoverage, CoverageName, shortfall,
            $"Trigger retraining when the share of actual values inside the intervals the model stated is established more than {shortfall:P0} points below the level they stated");

    /// <summary>
    /// The lower end of the 95 % interval of the feedback's RMSE — the least the model can plausibly be off by on this feedback. A rise
    /// is established when this, not the point estimate, is over the ratio of the held-out error: a few large errors in thirty rows would
    /// otherwise read as a model that got worse. The mean of the squares is judged by its standard error (normal approximation, over
    /// the effective rows) and the root taken after.
    /// </summary>
    public static double ErrorLowerBound(MLoop.DataStore.Interfaces.ValueError error)
    {
        ArgumentNullException.ThrowIfNull(error);
        if (error.EffectiveN <= 0)
            return 0;
        var lower = error.MeanSquaredError - AccuracyConfidenceZ * error.SquaredErrorSd / Math.Sqrt(error.EffectiveN);
        return Math.Sqrt(Math.Max(0, lower));
    }

    public static RetrainingCondition ErrorRise(double ratio = ErrorRiseRatio) =>
        new(ConditionType.ErrorRise, ErrorRiseName, ratio,
            $"Trigger retraining when the error of a model that answers values is established at {ratio:0.##} times the error it made on its held-out rows or more");

    /// <summary>
    /// The confidence δ of the change detector <c>error_change</c> reads the error with — the value of the paper's experiments, and the
    /// only one its false-alarm behaviour was measured at (on long unchanged streams, under labelling that changes partway, with heavy
    /// weights). Not an option: another value is another, unmeasured condition.
    /// </summary>
    public const double ErrorChangeDelta = 0.002;

    public static RetrainingCondition ErrorChange() =>
        new(ConditionType.ErrorChange, ErrorChangeName, ErrorChangeDelta,
            "Trigger retraining when the error of a model that answers values changed for the worse while it was in production (read in the order the answers were given)");

    public static RetrainingCondition Feedback(int count = FeedbackVolume) =>
        new(ConditionType.FeedbackVolume, FeedbackVolumeName, count,
            $"Trigger retraining when {count}+ feedback entries are recorded for the production model's answers");

    public static RetrainingCondition Interval(int days = IntervalDays) =>
        new(ConditionType.TimeBased, IntervalName, days,
            $"Retrain if more than {days} days since last training");

    public static RetrainingCondition Drift(double threshold = DriftThreshold) =>
        new(ConditionType.DataDrift, DriftName, threshold,
            $"Trigger retraining when an input column's PSI against the training data reaches {threshold:0.##}");

    /// <summary>Every default condition, in the order they are reported.</summary>
    public static IReadOnlyList<RetrainingCondition> All { get; } = [Accuracy(), Coverage(), ErrorRise(), ErrorChange(), Feedback(), Interval(), Drift()];
}

/// <summary>
/// Evaluates every retraining condition type the project can measure by handing each condition to the
/// trigger that measures it — feedback accuracy and volume to <see cref="FeedbackBasedTrigger"/>, time
/// since training to <see cref="TimeBasedTrigger"/>, input drift to <see cref="DriftEvaluator"/> over the
/// prediction logs — and reports the results in the order given.
/// </summary>
public sealed class CompositeRetrainingTrigger : IRetrainingTrigger
{
    private readonly FeedbackBasedTrigger _feedback;
    private readonly TimeBasedTrigger _time;
    private readonly string _projectRoot;
    private readonly IPredictionLogger _predictionLogs;

    public CompositeRetrainingTrigger(string projectRoot, IFeedbackCollector feedbackCollector, IPredictionLogger predictionLogs)
    {
        _feedback = new FeedbackBasedTrigger(feedbackCollector, ProductionExperimentAsync, ProductionTaskAsync, ProductionHeldOutErrorAsync);
        _time = new TimeBasedTrigger(projectRoot);
        _projectRoot = projectRoot;
        _predictionLogs = predictionLogs ?? throw new ArgumentNullException(nameof(predictionLogs));
    }

    private async Task<string?> ProductionExperimentAsync(string modelName, CancellationToken cancellationToken) =>
        (await ReadProductionAsync(modelName, cancellationToken).ConfigureAwait(false))?.ExperimentId;

    private async Task<string?> ProductionTaskAsync(string modelName, CancellationToken cancellationToken) =>
        (await ReadProductionAsync(modelName, cancellationToken).ConfigureAwait(false))?.Task;

    /// <summary>The RMSE the production experiment made on the rows it held out at training, as promotion recorded it; null when none is.</summary>
    private async Task<double?> ProductionHeldOutErrorAsync(string modelName, CancellationToken cancellationToken) =>
        (await ReadProductionAsync(modelName, cancellationToken).ConfigureAwait(false))?.Metrics is { } metrics
        && metrics.TryGetValue("rmse", out var rmse) && double.IsFinite(rmse) && rmse > 0
            ? rmse
            : null;

    private Task<ProductionMetadata?> ReadProductionAsync(string modelName, CancellationToken cancellationToken) =>
        ProductionMetadata.ReadAsync(
            Path.Combine(_projectRoot, ExperimentLayout.ModelsDirectory, modelName, ExperimentLayout.ProductionDirectory),
            cancellationToken);

    /// <summary>
    /// Whether the window's inputs moved: some column's PSI is at <paramref name="threshold"/> or more <em>and</em> over what chance alone gives
    /// for a window of this size against a training set of this size across all the columns (<see cref="MLoop.Core.Monitoring.FeatureDrift"/> bound). A training set of
    /// 150 rows reads a window with nothing changed over 0.25 in most windows (74 of 200 simulated windows at fifty columns), so the bare threshold
    /// would ask for a retraining on noise.
    /// </summary>
    public static bool InputMoved(MLoop.Core.Monitoring.DriftReport report, double threshold)
    {
        ArgumentNullException.ThrowIfNull(report);
        return report.Judged.Any(f => f.Psi >= Math.Max(threshold, f.Bound));
    }

    public async Task<TriggerEvaluation> EvaluateAsync(
        string modelName,
        IEnumerable<RetrainingCondition> conditions,
        CancellationToken cancellationToken = default)
    {
        var list = conditions.ToList();
        var timeConditions = list.Where(c => c.Type == ConditionType.TimeBased).ToList();
        var driftConditions = list.Where(c => c.Type == ConditionType.DataDrift).ToList();
        // Everything else goes to the feedback trigger, which also reports the types nothing measures
        // yet (performance degradation) as unsupported rather than dropping them.
        var otherConditions = list.Where(c => c.Type is not (ConditionType.TimeBased or ConditionType.DataDrift)).ToList();

        var results = new List<ConditionResult>();
        if (otherConditions.Count > 0)
            results.AddRange((await _feedback.EvaluateAsync(modelName, otherConditions, cancellationToken)
                .ConfigureAwait(false)).ConditionResults);
        if (timeConditions.Count > 0)
            results.AddRange((await _time.EvaluateAsync(modelName, timeConditions, cancellationToken)
                .ConfigureAwait(false)).ConditionResults);
        if (driftConditions.Count > 0)
        {
            var check = await DriftEvaluator.CheckAsync(_projectRoot, _predictionLogs, modelName, cancellationToken: cancellationToken)
                .ConfigureAwait(false);
            foreach (var condition in driftConditions)
            {
                var report = check.Status == DriftCheckStatus.Measured ? check.Report : null;
                var psi = report?.MaxPsi;
                var moved = report is not null && InputMoved(report, condition.Threshold);
                var details = check.Message;
                if (report is not null && !moved && psi >= condition.Threshold)
                    details = $"{details} The largest PSI ({psi.Value.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture)}) is within what a window of {report.Rows} rows gives against this training set when nothing has changed.".TrimStart();
                results.Add(new ConditionResult(condition, moved, psi, details)
                {
                    Drift = report,
                });
            }
        }

        var ordered = results.OrderBy(r => list.IndexOf(r.Condition)).ToList();
        var met = ordered.Where(r => r.IsMet).ToList();

        return new TriggerEvaluation(
            ShouldRetrain: met.Count > 0,
            ConditionResults: ordered,
            RecommendedAction: met.Count > 0
                ? $"Retraining recommended due to: {string.Join(", ", met.Select(r => r.Condition.Name))}"
                : null,
            EvaluatedAt: DateTimeOffset.UtcNow);
    }

    /// <inheritdoc />
    public Task<IReadOnlyList<RetrainingCondition>> GetDefaultConditionsAsync(
        string modelName,
        CancellationToken cancellationToken = default) =>
        Task.FromResult(RetrainingDefaults.All);
}
