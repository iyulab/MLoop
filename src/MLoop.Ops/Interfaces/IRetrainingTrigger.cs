namespace MLoop.Ops.Interfaces;

/// <summary>
/// Evaluates conditions and triggers model retraining.
/// </summary>
public interface IRetrainingTrigger
{
    /// <summary>
    /// Evaluates whether retraining should be triggered based on conditions.
    /// </summary>
    /// <param name="modelName">Model to evaluate</param>
    /// <param name="conditions">Conditions to check</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Evaluation result with decision and reasoning</returns>
    Task<TriggerEvaluation> EvaluateAsync(
        string modelName,
        IEnumerable<RetrainingCondition> conditions,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Gets the default retraining conditions for a model.
    /// </summary>
    Task<IReadOnlyList<RetrainingCondition>> GetDefaultConditionsAsync(
        string modelName,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Condition that triggers retraining when met.
/// </summary>
public record RetrainingCondition(
    ConditionType Type,
    string Name,
    double Threshold,
    string? Description = null);

/// <summary>
/// Types of retraining conditions.
/// </summary>
public enum ConditionType
{
    /// <summary>Accuracy dropped below threshold.</summary>
    AccuracyDrop,

    /// <summary>Data drift detected.</summary>
    DataDrift,

    /// <summary>Time since last training exceeded threshold (days).</summary>
    TimeBased,

    /// <summary>Feedback recorded for the production model's answers reached the threshold (every entry counts, not only those since the last training).</summary>
    FeedbackVolume,

    /// <summary>Model performance degraded on recent data.</summary>
    PerformanceDegradation,

    /// <summary>
    /// The intervals a regression model states held less often than they say: the share of actual values inside them is
    /// established below the stated level (less a tolerance). The feedback counterpart of <see cref="AccuracyDrop"/> for an
    /// answer that is a value with an interval.
    /// </summary>
    IntervalCoverage,

    /// <summary>
    /// A model that answers values is further from the actual values than it was from the rows it held out at training: the feedback's
    /// RMSE is established at <see cref="RetrainingCondition.Threshold"/> times that error or more. The feedback counterpart of
    /// <see cref="AccuracyDrop"/> for an answer that is a value — whether or not it stated an interval.
    /// </summary>
    ErrorRise,

    /// <summary>
    /// The error of a model that answers values changed for the worse while it was in production: read in the order the answers were given,
    /// the most recent change a change detector found in it was upward (<see cref="MLoop.Ops.Services.ErrorChange"/>). Beside
    /// <see cref="ErrorRise"/>, not instead of it — a detector of change cannot see a gap that was there from the first answer, which the
    /// comparison with training time does; the comparison needs many rows after a change, which the detector does not.
    /// </summary>
    ErrorChange
}

/// <summary>
/// Result of trigger evaluation.
/// </summary>
public record TriggerEvaluation(
    bool ShouldRetrain,
    IReadOnlyList<ConditionResult> ConditionResults,
    string? RecommendedAction,
    DateTimeOffset EvaluatedAt);

/// <summary>
/// Result of evaluating a single condition. <paramref name="CurrentValue"/> is null when the condition could
/// not be measured — no feedback to compute an accuracy from, too few logged rows to compare, a condition the
/// trigger does not evaluate. Not measured is not zero: an accuracy of 0 would read as the model having failed.
/// </summary>
public record ConditionResult(
    RetrainingCondition Condition,
    bool IsMet,
    double? CurrentValue,
    string? Details)
{
    /// <summary>
    /// For a <see cref="ConditionType.DataDrift"/> condition that was measured: every profiled column's
    /// PSI, most moved first — which inputs moved, not only that something did.
    /// </summary>
    public MLoop.Core.Monitoring.DriftReport? Drift { get; init; }

    /// <summary>
    /// Whether the condition can be judged for this model at all. False for a condition that is about something the model does not do —
    /// accuracy of a model that answers a value, an error of one that answers a class — which is not the same as «not met»: nothing is
    /// wrong, nothing is being checked. True otherwise, including «no feedback yet» (that is waiting for data, not inapplicable).
    /// </summary>
    public bool Applies { get; init; } = true;

    /// <summary>
    /// True when the measured value is past the threshold and the condition is still not met, because the value's interval
    /// reaches back over it: «69.8 % against a 70 % floor — not met» reads as a contradiction until <see cref="Details"/> is
    /// shown. A presentation hint; the document a machine reads carries <see cref="Details"/> itself.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public bool PastThresholdButNotEstablished { get; init; }
}
