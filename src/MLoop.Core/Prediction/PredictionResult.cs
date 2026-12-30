namespace MLoop.Core.Prediction;

public class PredictionResult
{
    public required string TaskType { get; init; }
    public required List<PredictionRow> Rows { get; init; }
    public PredictionMetadata? Metadata { get; init; }
    public List<string>? Warnings { get; init; }
}

public record PredictionRow
{
    /// <summary>
    /// The id this prediction was logged under — what feedback names when it reports the actual value.
    /// Set only where the prediction was logged (<c>mloop serve</c>); <c>null</c> otherwise.
    /// </summary>
    public string? PredictionId { get; init; }

    /// <summary>The picture this row answers, as the table of pictures names it (<c>mloop predict</c>); <c>null</c> for a model that reads no pictures.</summary>
    public string? ImagePath { get; init; }

    /// <summary>The SHA-256 of the picture this row answers, sent by its contents (<c>POST /predict</c>); <c>null</c> otherwise.</summary>
    public string? ImageSha256 { get; init; }

    /// <summary>The series a forecast of many series is of (<c>panel-forecasting</c>); null for every other model.</summary>
    public string? Series { get; init; }

    /// <summary>The date that forecast is for, as <c>yyyy-MM-dd</c> (with the time when the series' dates carry one).</summary>
    public string? Date { get; init; }

    public string? PredictedLabel { get; init; }
    public Dictionary<string, double>? Probabilities { get; init; }
    public double? Score { get; init; }
    public int? ClusterId { get; init; }
    public double[]? Distances { get; init; }
    public bool? IsAnomaly { get; init; }
    public double? AnomalyScore { get; init; }

    // ② regression wave: split-conformal prediction interval around Score. Null unless the model
    // carries a conformal band (regression only, computed at train time — see TrainingRunner.ComputeConformalIntervals).
    // Gives the regression trust-loop signal the confidence probability gives classification.
    public double? ScoreLowerBound { get; init; }
    public double? ScoreUpperBound { get; init; }
    // Coverage LEVEL of the band (e.g. 0.90), NOT a per-row confidence — see Confidence below for that.
    public double? IntervalConfidence { get; init; }

    /// <summary>
    /// Normalized per-row confidence ∈ [0,1], derived by <see cref="ConfidencePolicy"/> from this row's
    /// task-family uncertainty signal (classification → max class probability, anomaly → decision-boundary
    /// distance, regression → conformal band width vs residual scale). MLoop owns this rule so consumers
    /// stop re-deriving it — do not confuse with <see cref="IntervalConfidence"/> (the band's coverage
    /// level). Null when the model exposes no usable confidence signal.
    /// </summary>
    public double? Confidence { get; init; }
}

/// <summary>
/// A regression prediction interval threaded from the stored metrics into
/// <c>PredictionService.Predict</c> so the regression rows can surface <c>[Score ± width]</c>.
/// Two modes, decided by <see cref="FromMetrics"/>:
/// <list type="bullet">
/// <item><b>Constant-width</b> (split-conformal, <c>interval_half_width_{pct}</c>): every row gets the
/// same <see cref="HalfWidth"/>.</item>
/// <item><b>Heteroscedastic</b> (normalized conformal, <c>norm_interval_q_{pct}</c> + <c>interval_beta</c>
/// plus a saved <c>residual-model.zip</c>): the width varies per row as
/// <c>q · (max(σ(x), 0) + β)</c> — wide where the σ-model predicts a large residual — so the band width
/// is itself the regression escalate signal. Falls back to constant-width when no
/// residual model is available for a row.</item>
/// </list>
/// Either is a distance in the label's unit, or, for a model that learned the logarithm of its label (<see cref="Ratio"/>), one between
/// logarithms: the interval is then the score divided and multiplied by the same factor, so it is as wide as the value is large and never reaches zero.
/// </summary>
public record RegressionInterval(double HalfWidth, double Confidence, double? NormalizedQ = null, double? Beta = null, double? ResidualStd = null, bool Ratio = false)
{
    /// <summary>
    /// The primary coverage level exposed at predict time. Training stores the 80/90/95 bands
    /// (<see cref="Training.TrainingRunner.ComputeConformalIntervals"/>); predict surfaces this one.
    /// </summary>
    public const double PrimaryConfidence = 0.90;

    /// <summary>True when this interval carries the normalized-conformal parameters for per-row widths
    /// (a <c>residual-model.zip</c> must also be loaded to produce σ(x)).</summary>
    public bool IsHeteroscedastic => NormalizedQ.HasValue && Beta.HasValue;

    /// <summary>The half-width for one row given its σ-model raw output. Heteroscedastic:
    /// <c>q · (max(σ_raw, 0) + β)</c>; otherwise the constant <see cref="HalfWidth"/>.</summary>
    public double WidthFor(double sigmaRaw) =>
        IsHeteroscedastic ? NormalizedQ!.Value * (Math.Max(sigmaRaw, 0.0) + Beta!.Value) : HalfWidth;

    /// <summary>The bounds around one row's <paramref name="score"/>, given its σ-model raw output when the row has one. The one place a width
    /// becomes bounds: served answers and prediction files both ask here.</summary>
    public (double Lower, double Upper) Around(double score, double? sigmaRaw = null)
    {
        var half = sigmaRaw is { } sigma ? WidthFor(sigma) : HalfWidth;
        return Ratio
            ? (score * Math.Exp(-half), Math.Min(score * Math.Exp(Math.Min(half, 700)), float.MaxValue))   // a Single column carries it
            : (score - half, score + half);
    }

    // The names the numbers are stored under. A width between logarithms has names of its own: read as one in the label's unit - by a version
    // that knows only that one - it would be an interval far too narrow, where a name it does not know is no interval.
    internal static string HalfWidthKey(int pct, bool ratio) => ratio ? $"interval_log_half_width_{pct}" : $"interval_half_width_{pct}";
    internal static string NormalizedQKey(int pct, bool ratio) => ratio ? $"norm_interval_log_q_{pct}" : $"norm_interval_q_{pct}";
    internal static string BetaKey(bool ratio) => ratio ? "interval_log_beta" : "interval_beta";
    internal static string ResidualStdKey(bool ratio) => ratio ? "interval_log_residual_std" : "residual_std";

    /// <summary>
    /// Builds the primary prediction interval from stored experiment metrics, or <c>null</c> when the
    /// task is not regression or the model carries no conformal band. Prefers the heteroscedastic band
    /// (normalized quantile + β) when present, else the constant-width band. Single source for both the
    /// serve <c>/predict</c> endpoint and the CLI <c>mloop predict</c> path, so the two never drift on
    /// which band key/level they expose.
    /// </summary>
    public static RegressionInterval? FromMetrics(string? taskType, IReadOnlyDictionary<string, double>? metrics)
    {
        if (taskType != "regression" || metrics is null)
            return null;

        int pct = (int)Math.Round(PrimaryConfidence * 100);

        bool ratio = metrics.ContainsKey(HalfWidthKey(pct, ratio: true));

        // residual_std (typical error scale) normalizes the regression band into a [0,1] confidence in
        // ConfidencePolicy — MLoop owns it, consumers don't easily have it. Absent on old models → null.
        double? residualStd = metrics.TryGetValue(ResidualStdKey(ratio), out var rs) ? rs : null;

        // Heteroscedastic band takes precedence: it needs the constant-width half-width as its fallback
        // (rows the σ-model can't score) plus the normalized quantile and β.
        if (metrics.TryGetValue(HalfWidthKey(pct, ratio), out var halfWidth))
        {
            if (metrics.TryGetValue(NormalizedQKey(pct, ratio), out var q) &&
                metrics.TryGetValue(BetaKey(ratio), out var beta))
                return new RegressionInterval(halfWidth, PrimaryConfidence, q, beta, residualStd, ratio);

            return new RegressionInterval(halfWidth, PrimaryConfidence, ResidualStd: residualStd, Ratio: ratio);
        }

        return null;
    }
}

public record PredictionMetadata(string ModelName, string ExperimentId, DateTime Timestamp);
