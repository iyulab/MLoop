namespace MLoop.DataStore.Interfaces;

/// <summary>
/// Collects ground truth feedback for model performance monitoring.
/// </summary>
public interface IFeedbackCollector
{
    /// <summary>
    /// Records feedback (ground truth) for a previous prediction.
    /// </summary>
    /// <param name="predictionId">ID of the original prediction</param>
    /// <param name="actualValue">The ground truth value</param>
    /// <param name="source">Where the value came from (a person, a reviewing model, a system) — free text, the caller's vocabulary</param>
    /// <param name="weight">
    /// How much this row counts when the feedback becomes training or evaluation data: the relative
    /// frequency it stands for (for a row reviewed with probability π, 1/π). Finite and not negative;
    /// <c>null</c> counts as 1.
    /// </param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="weight"/> is negative, NaN or infinite.</exception>
    Task RecordFeedbackAsync(
        string predictionId,
        object actualValue,
        string? source = null,
        double? weight = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Records feedback for many predictions in one pass over the prediction logs. A row that cannot be recorded
    /// (an empty id or value, a weight that cannot weight a row, an id no log line carries) is reported and the others
    /// are recorded; nothing is thrown for a row. Recording one by one reads the logs once per row — a file of
    /// thousands of rows would read them thousands of times.
    /// </summary>
    /// <remarks>
    /// Feedback is append-only and the latest entry for a prediction stands, so a prediction named by more than one
    /// row is recorded in row order and the last of its rows stands (the entries carry increasing timestamps; they are
    /// listed in <see cref="FeedbackBatchResult.Repeats"/>).
    /// </remarks>
    Task<FeedbackBatchResult> RecordFeedbackBatchAsync(
        IReadOnlyList<FeedbackRow> rows,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Gets feedback entries for a model within a time range.
    /// </summary>
    Task<IReadOnlyList<FeedbackEntry>> GetFeedbackAsync(
        string modelName,
        DateTimeOffset? from = null,
        DateTimeOffset? to = null,
        int limit = 1000,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Calculates accuracy metrics based on predictions vs feedback.
    /// </summary>
    /// <param name="modelName">The model name the metrics are for.</param>
    /// <param name="from">Only feedback recorded at or after this instant; null for no lower bound.</param>
    /// <param name="to">Only feedback recorded at or before this instant; null for no upper bound.</param>
    /// <param name="cancellationToken">Cancels the read.</param>
    /// <param name="experimentId">Scope the metrics to this experiment's answers; null for every answer under the model name.</param>
    /// <param name="valueAnswers">The model answers a value (a number on a scale — <c>TaskMetadata.AnswersAreValues</c>): an answer
    /// that stated no interval then has no accuracy either, for "the same value" is not a measure of a value (≈ 0 for every model,
    /// however good). Its feedback still counts in <see cref="FeedbackMetrics.TotalFeedback"/>; <see cref="FeedbackMetrics.Accuracy"/>
    /// is null unless a class or text answer is among it. Without it (the default) every answer without an interval is matched.</param>
    Task<FeedbackMetrics> CalculateMetricsAsync(
        string modelName,
        DateTimeOffset? from = null,
        DateTimeOffset? to = null,
        CancellationToken cancellationToken = default,
        string? experimentId = null,
        bool valueAnswers = false);
}

/// <summary>One row of a feedback batch: the prediction it answers and the ground truth, with where it sits in its source.</summary>
/// <param name="Row">The row's number in the source, counted from 1 under the header — what a rejection points back at.</param>
/// <param name="PredictionId">ID of the original prediction (surrounding white space is ignored).</param>
/// <param name="ActualValue">The ground truth value (surrounding white space is ignored in text).</param>
/// <param name="Source">Where the value came from; null for none.</param>
/// <param name="Weight">How much the row counts (see <see cref="IFeedbackCollector.RecordFeedbackAsync"/>); null counts as 1.</param>
public sealed record FeedbackRow(int Row, string PredictionId, object ActualValue, string? Source = null, double? Weight = null);

/// <summary>A row of a feedback batch that was not recorded, and why.</summary>
public sealed record FeedbackRejection(int Row, string PredictionId, string Reason);

/// <summary>A prediction named by more than one row of a feedback batch; the last of <see cref="Rows"/> stands.</summary>
public sealed record FeedbackRepeat(string PredictionId, IReadOnlyList<int> Rows);

/// <summary>What a feedback batch did: how many rows were recorded, which were not, and which predictions several rows named.</summary>
public sealed record FeedbackBatchResult(
    int Recorded,
    IReadOnlyList<FeedbackRejection> Rejected,
    IReadOnlyList<FeedbackRepeat> Repeats);

/// <summary>
/// Represents a feedback entry linking prediction to ground truth.
/// </summary>
/// <remarks>
/// <see cref="Timestamp"/> is when the feedback was recorded; <see cref="PredictedAt"/> is when the model gave the answer it is about —
/// the time of the prediction's log line, null for feedback recorded before entries carried it. A change in the world happens along the
/// time answers are given, not the time labels arrive, so a reading of the error over time orders by the second.
/// </remarks>
public record FeedbackEntry(
    string PredictionId,
    string ModelName,
    object PredictedValue,
    object ActualValue,
    string? Source,
    DateTimeOffset Timestamp,
    double? Weight = null,
    string? ExperimentId = null,
    PredictionInterval? Interval = null,
    DateTimeOffset? PredictedAt = null)
{
    /// <summary>The weight this entry counts with — 1 when none was recorded.</summary>
    public double EffectiveWeight => Weight ?? 1.0;

    /// <summary>
    /// The entry that stands for each prediction. Feedback is append-only, so recording it again for a
    /// prediction corrects it: the most recent entry wins, and each prediction is counted once.
    /// </summary>
    public static IReadOnlyList<FeedbackEntry> LatestPerPrediction(IEnumerable<FeedbackEntry> entries) =>
        entries
            .GroupBy(e => e.PredictionId)
            .Select(g => g.OrderByDescending(e => e.Timestamp).First())
            .ToList();

    /// <summary>Throws when <paramref name="weight"/> cannot weight a row: negative, NaN or infinite.</summary>
    public static void ValidateWeight(double? weight)
    {
        if (weight is { } w && (double.IsNaN(w) || double.IsInfinity(w) || w < 0))
            throw new ArgumentOutOfRangeException(nameof(weight), w,
                "A feedback weight is a finite number that is not negative (for a row reviewed with probability π, 1/π).");
    }
}

/// <summary>
/// Aggregated feedback metrics for model monitoring. When any entry carries a weight, <see cref="Accuracy"/>
/// counts each prediction by its weight (<see cref="Weighted"/>) — the estimate a sample drawn with unequal
/// probabilities needs; counts stay row counts.
/// </summary>
/// <param name="ModelName">The model name the metrics are for.</param>
/// <param name="TotalFeedback">Predictions with feedback counted — each once, its latest entry standing (rows, not
/// weights).</param>
/// <param name="Accuracy">Share of counted predictions whose answer matched the feedback; null without feedback.</param>
/// <param name="CalculatedAt">When these metrics were computed.</param>
/// <param name="Weighted">Whether any entry carried a weight, so <see cref="Accuracy"/> is a weighted estimate.</param>
/// <param name="EffectiveSampleSize">How many rows <see cref="Accuracy"/> is worth as evidence: the row count
/// unweighted, Kish's (Σw)² ÷ Σw² weighted — a few heavy rows carry less certainty than as many equal ones. Null
/// without feedback.</param>
/// <param name="ExperimentId">The experiment these metrics are scoped to, or null for every answer under the model
/// name.</param>
/// <param name="UnattributedFeedback">Scoped metrics only: feedback left out because neither it nor a prediction log
/// line names the experiment that answered (written before feedback recorded it, its log since pruned).</param>
/// <param name="IntervalCoverage">How often the actual value fell inside the interval the answer stated — present when any
/// counted prediction stated an interval and its actual value is a number; those predictions are read here and are left out of
/// <see cref="Accuracy"/>, which for a value answer is a match of two numbers and means nothing. Null otherwise.</param>
/// <param name="ValueError">How far the answers were from the actual values, over the counted feedback whose answer and actual value are both
/// numbers — asked for with <c>valueAnswers</c> (a class answer has no distance), and read whether or not the answer stated an interval, for a
/// point answer is off by some amount either way. Null when none is asked for or none has two numbers.</param>
public record FeedbackMetrics(
    string ModelName,
    int TotalFeedback,
    double? Accuracy,
    DateTimeOffset CalculatedAt,
    bool Weighted = false,
    double? EffectiveSampleSize = null,
    string? ExperimentId = null,
    int UnattributedFeedback = 0,
    IntervalCoverage? IntervalCoverage = null,
    ValueError? ValueError = null);

/// <summary>
/// The error of a value answer on its feedback: the mean of the squared differences between the actual value and the answer, by weight
/// (a row reviewed with probability π counts 1/π), with the spread of those squares so a reader can say how sure the mean is. What
/// <c>error_rise</c> compares with the error the model made on the rows it held out at training.
/// </summary>
/// <param name="MeanSquaredError">Weighted mean of (actual − answer)².</param>
/// <param name="SquaredErrorSd">Weighted standard deviation of (actual − answer)² — the spread of the squares, not of the errors.</param>
/// <param name="N">How many predictions were read (rows, not weights).</param>
/// <param name="EffectiveN">What the mean is worth as evidence: <see cref="N"/> unweighted, Kish's (Σw)² ÷ Σw² weighted.</param>
public sealed record ValueError(double MeanSquaredError, double SquaredErrorSd, int N, double EffectiveN)
{
    /// <summary>The root of <see cref="MeanSquaredError"/> — in the units of the value, like the model's own RMSE.</summary>
    public double Rmse => Math.Sqrt(MeanSquaredError);

    /// <summary>
    /// The rows this error was read from, one per prediction, in no particular order — what a reading of the error <em>over time</em> takes
    /// (<c>error_change</c>), from the same counted feedback as the summary. Empty when the error was not read from feedback.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public IReadOnlyList<ValueErrorRow> Rows { get; init; } = [];
}

/// <summary>One prediction's squared error on its feedback, with the weight it counts by and when the answer was given.</summary>
/// <param name="PredictionId">The prediction the feedback answered.</param>
/// <param name="PredictedAt">When the answer was given; null for feedback recorded before entries carried it.</param>
/// <param name="SquaredError">(actual − answer)².</param>
/// <param name="Weight">The weight the row counts by (<see cref="FeedbackEntry.EffectiveWeight"/>) — above zero.</param>
public sealed record ValueErrorRow(string PredictionId, DateTimeOffset? PredictedAt, double SquaredError, double Weight);

/// <summary>
/// The posterior check of a stated prediction interval: of the predictions that stated one, the share whose actual value fell
/// inside it, against the level they stated. A "90 % interval" that holds 72 % of the time has not told the truth, and nothing
/// else in the product can say so — it is the operation of the model that moves it.
/// </summary>
/// <param name="Nominal">The level the intervals stated (a share) — the mean of their levels, by weight, when a retrained model
/// stated another.</param>
/// <param name="Observed">The share of judged predictions whose actual value lay inside the interval (bounds included), counted
/// by weight when any feedback carries one.</param>
/// <param name="N">How many predictions were judged (rows, not weights).</param>
/// <param name="EffectiveN">What <see cref="Observed"/> is worth as evidence: <see cref="N"/> unweighted, Kish's (Σw)² ÷ Σw² weighted.</param>
/// <param name="Unjudged">Predictions of the same counted feedback that were not judged — answered without an interval (logged
/// before intervals were kept, or by a model that states none) or with an actual value that is not a number.</param>
public sealed record IntervalCoverage(double Nominal, double Observed, int N, double EffectiveN, int Unjudged);
