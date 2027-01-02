using MLoop.Core.Preprocessing;

namespace MLoop.Ops.Configuration;

/// <summary>
/// MLoop project configuration supporting multiple models
/// </summary>
public class MLoopConfig
{
    /// <summary>
    /// Project name
    /// </summary>
    public string? Project { get; set; }

    /// <summary>
    /// Model definitions keyed by model name.
    /// "default" is used when --name is omitted from CLI commands.
    /// </summary>
    public Dictionary<string, ModelDefinition> Models { get; set; } = new();

    /// <summary>
    /// Shared data path settings
    /// </summary>
    public DataSettings? Data { get; set; }

    /// <summary>
    /// Which columns are features, for every model that has no <c>features:</c> of its own.
    /// </summary>
    public MLoop.Core.Models.FeatureSelection? Features { get; set; }

    /// <summary>
    /// How long prediction logs and feedback are kept. Absent: kept until removed by hand.
    /// </summary>
    public RetentionSettings? Retention { get; set; }

    /// <summary>
    /// What a load does with a production model that changed after it was promoted. Absent: it answers and says so.
    /// </summary>
    public MLoop.Core.Models.IntegritySettings? Integrity { get; set; }
}

/// <summary>
/// <c>retention:</c> in mloop.yaml — the days of prediction logs and feedback to keep. <c>mloop logs prune</c>
/// removes older day-files, and <c>mloop serve</c> does so once a day while it runs.
/// </summary>
public class RetentionSettings
{
    /// <summary>Days kept besides today (UTC); at least 1.</summary>
    public int? Days { get; set; }
}

/// <summary>
/// Definition of a single ML model within the project
/// </summary>
public class ModelDefinition
{
    /// <summary>
    /// ML task type: regression, binary-classification, multiclass-classification
    /// </summary>
    public required string Task { get; set; }

    /// <summary>
    /// Label column name in the dataset
    /// </summary>
    public required string Label { get; set; }

    /// <summary>
    /// Model-specific training settings (overrides project defaults)
    /// </summary>
    public TrainingSettings? Training { get; set; }

    /// <summary>
    /// Model description for documentation purposes
    /// </summary>
    public string? Description { get; set; }

    /// <summary>
    /// Preprocessing pipeline steps executed before training via FilePrepper DataPipeline API.
    /// Steps are executed sequentially in order.
    /// </summary>
    public List<PrepStep>? Prep { get; set; }

    /// <summary>
    /// Column type overrides. Allows explicit specification of how columns should be treated.
    /// Overrides auto-detected column types during training and prediction.
    /// Key: column name, Value: column override settings
    /// </summary>
    public Dictionary<string, ColumnOverride>? Columns { get; set; }

    /// <summary>
    /// Which columns are features, by name, pattern or list file. In place of the project's own <c>features:</c>, not beside it.
    /// </summary>
    public MLoop.Core.Models.FeatureSelection? Features { get; set; }

    /// <summary>
    /// Number of clusters for clustering task.
    /// 0 or null = auto-select via silhouette search (k=2..10).
    /// </summary>
    public int? NumClusters { get; set; }

    /// <summary>
    /// Column whose values weight the rows in training: the relative frequency each row should have
    /// (for a row sampled with probability π, 1/π). Never used as a feature. Supported for
    /// binary-classification, multiclass-classification and regression.
    /// </summary>
    public string? Weight { get; set; }

    /// <summary>
    /// Column that says which group a row belongs to — its lot, machine or person. The rows of one group are held out together, from the
    /// test split and from the folds of the search alike, so the scores are for groups the model has not seen. Never used as a feature.
    /// Supported for binary-classification, multiclass-classification and regression.
    /// </summary>
    public string? SplitGroup { get; set; }

    /// <summary>
    /// The way the answer is decided today, as a rule (<see cref="MLoop.Core.Evaluation.PresentRule"/>): <c>ng if pressure / temperature > 0.27</c>, or for a
    /// regression the expression that gives the number. Training scores it on the rows it holds out and a model that is not clearly better there is not
    /// promoted. Supported for binary-classification and regression.
    /// </summary>
    public string? PresentRule { get; set; }

    /// <summary>
    /// The columns of a table that records whether something has happened to each row yet (<c>column</c>) and how long the row was watched
    /// (<c>time</c>). Never used as features; training on either as the label warns. Supported for binary-classification,
    /// multiclass-classification and regression.
    /// </summary>
    public MLoop.Core.Models.EventDeclaration? Event { get; set; }

    /// <summary>
    /// Column that says when a row is from — dates, or numbers that grow with time. The latest rows are held out, from the test split and
    /// from the search's validation alike, so the scores are for a period after the one trained on. Never used as a feature. Not together with
    /// <see cref="SplitGroup"/>. Supported for binary-classification, multiclass-classification and regression.
    /// </summary>
    public string? SplitTime { get; set; }

    /// <summary>
    /// What a regression learns in the label's place: <c>log</c>, for a label whose sizes lie orders of magnitude apart and whose error matters as a
    /// share of it. Answers, their intervals and the error metrics stay in the label's own unit. Every label must be above zero.
    /// </summary>
    public string? LabelTransform { get; set; }

    /// <summary>
    /// The image encoder a model reads its pictures through (an installed encoder's id): an <c>image-anomaly</c> model embeds its
    /// images with it (unset: the only image encoder installed), and an <c>image-classification</c> model given one is a linear
    /// head on its vectors instead of a TensorFlow transfer-learning model (unset: TensorFlow).
    /// </summary>
    public string? Encoder { get; set; }

    /// <summary>
    /// The most patches an <c>image-anomaly</c> model's bank holds. Unset: every patch of the images.
    /// </summary>
    public int? BankSize { get; set; }

    /// <summary>
    /// Train only with steps an ONNX runtime computes exactly, so the model can be exported with
    /// <c>mloop export onnx</c>: text columns are featurized by character n-grams instead of
    /// ML.NET's text featurizer. Binary classification, multiclass classification and regression.
    /// </summary>
    public bool? Portable { get; set; }

    /// <summary>
    /// Answer with a weighted blend of the trainer search's best few trials when the blend scores better out of fold
    /// (<c>mloop train --ensemble</c>). Left out, it does so where the time limit is 20 seconds or more; <c>false</c> keeps the single best model. The model is several models in one file: it takes longer to fit and to score.
    /// Binary and multiclass classification and regression. The trainer search stops in time for the members to be fitted within the time limit.
    /// </summary>
    public bool? Ensemble { get; set; }

    /// <summary>
    /// Once the model is measured on the held-out rows, fit the same trainer and settings again on every row and save that model
    /// (<c>mloop train --refit-full</c>). The metrics stay those of the model fitted without the held-out rows, and the experiment says so.
    /// Left out, it does so where the rows are split by time (<c>split_time:</c>); <c>false</c> saves the measured model. Binary classification,
    /// multiclass classification and regression.
    /// </summary>
    public bool? RefitFull { get; set; }

    /// <summary>
    /// Group column name for ranking task.
    /// Groups rows into query contexts for learning-to-rank.
    /// </summary>
    public string? GroupColumn { get; set; }

    /// <summary>
    /// Forecast horizon — number of future time steps to predict.
    /// Required for forecasting task.
    /// </summary>
    public int? Horizon { get; set; }

    /// <summary>
    /// How a <c>panel-forecasting</c> model reads its table of many series (<see cref="PanelDefinition"/>); <see cref="Horizon"/> says how far ahead.
    /// </summary>
    public PanelDefinition? Panel { get; set; }

    /// <summary>
    /// SSA window size (0 or null = auto: a quarter of series_length, at most <c>ForecastingWindow.MaximumDefault</c>).
    /// </summary>
    public int? WindowSize { get; set; }

    /// <summary>
    /// Number of past data points for SSA model (0 or null = auto: total rows).
    /// </summary>
    public int? SeriesLength { get; set; }

    /// <summary>
    /// The score above which a <c>time-series-anomaly</c> model flags a point (spectral-residual score, above 0 and below 1).
    /// Unset: 0.3, ML.NET's default. A lower value finds smaller spikes and flags more ordinary points; the guide tabulates the trade.
    /// </summary>
    public double? AnomalyThreshold { get; set; }

    /// <summary>
    /// The share of the training rows an <c>anomaly-detection</c> (table) model calls anomalous: the threshold is placed so that
    /// this share of the rows it was trained on score above it, and a later file is judged against that threshold. Above 0 and
    /// below 0.5; unset: 0.05. Set it to the share of unusual rows you expect — a table with more of them than this is flagged
    /// for the excess, a table with fewer is flagged for rows that are ordinary.
    /// </summary>
    public double? Contamination { get; set; }

    /// <summary>
    /// User column for recommendation task.
    /// </summary>
    public string? UserColumn { get; set; }

    /// <summary>
    /// Item column for recommendation task.
    /// </summary>
    public string? ItemColumn { get; set; }

    /// <summary>
    /// Rules a model must also pass to be promoted, judged on an evaluation set at the moment of
    /// promotion — on top of the fixed quality gate. <c>null</c> applies the fixed gate alone.
    /// </summary>
    public GatePolicy? Gate { get; set; }
}

/// <summary>
/// The <c>panel:</c> of a <c>panel-forecasting</c> model: which columns name a series, which holds the dates, which values are known ahead.
/// </summary>
public class PanelDefinition
{
    /// <summary>The columns that name a series together (a shop, or a shop and an item).</summary>
    public List<string>? Series { get; set; }

    /// <summary>The column of the dates.</summary>
    public string? Time { get; set; }

    /// <summary>The steps of one season (7 for days of a week). Unset: 7.</summary>
    public int? Season { get; set; }

    /// <summary>Columns whose values are known for the dates forecast — a planned promotion, a price. Every other column is not read.</summary>
    public List<string>? KnownAhead { get; set; }

    /// <summary>How the label is learned: <c>scaled</c> (unset: the difference from the series' level over the series' size), <c>difference</c> from the level, or <c>ratio</c> to it.</summary>
    public string? LabelForm { get; set; }

    /// <summary>
    /// The steps of a longer season around <see cref="Season"/>, a whole number of them: the year of daily data is 364, 52 weeks.
    /// The values one and two of them before the date forecast are then read too. Unset or 0: none.
    /// </summary>
    public int? LongSeason { get; set; }

    /// <summary>Whether the model, once measured on the latest dates, is fitted again on all of them. Unset: no, the model that was measured is kept, and its metrics are its own.</summary>
    public bool? Refit { get; set; }
}

/// <summary>
/// A project's own promotion rules (<c>gate:</c> under a model): judged on <see cref="Data"/> each time
/// the model would be promoted — by <c>promote</c>, by a training run, or through the REST API. A rule
/// the evaluation cannot judge refuses: a policy that silently passed when its data went missing would
/// be no policy.
/// </summary>
public class GatePolicy
{
    /// <summary>The labeled evaluation set the rules are judged on, relative to the project root.</summary>
    public string? Data { get; set; }

    /// <summary>Column of <see cref="Data"/> that weights its rows; defaults as <c>mloop evaluate --weight</c> does.</summary>
    public string? Weight { get; set; }

    /// <summary>
    /// Refuse a model that is not clearly better than the one in production on <see cref="Data"/> — judged row by row
    /// (<c>mloop evaluate --against production</c>): it passes only when the whole paired interval is on its side.
    /// </summary>
    public bool BetterThanProduction { get; set; }

    /// <summary>
    /// The rule <see cref="BetterThanProduction"/> replaced, which let through a model the rows could not tell from production.
    /// Read only to be refused by name: a key nothing reads is ignored, and a gate that stopped judging would promote.
    /// </summary>
    // TODO: remove in 0.61 — from then on the file's key audit reports it as any other unknown key.
    public bool? NoWorseThanProduction { get; set; }

    /// <summary>What a file that still asks for <see cref="NoWorseThanProduction"/> is told, wherever it is read.</summary>
    public const string RenamedRule =
        "gate.no_worse_than_production is no longer judged — write gate.better_than_production, which promotes a model only when it is clearly better than production on the gate data";

    /// <summary>Class-set limits a classifier must stay within, overall and in every slice.</summary>
    public List<GateLimit>? Limits { get; set; }

    /// <summary>Also apply <see cref="Limits"/> to each value of this column of <see cref="Data"/> (values with 30+ rows).</summary>
    public string? SliceBy { get; set; }

    /// <summary>Whether the policy has any rule to judge.</summary>
    [YamlDotNet.Serialization.YamlIgnore]
    [System.Text.Json.Serialization.JsonIgnore]
    public bool HasRules => BetterThanProduction || NoWorseThanProduction is true || Limits is { Count: > 0 };
}

/// <summary>
/// Of the rows labeled with one of <see cref="Actual"/>, at most <see cref="Max"/> may be answered with
/// one of <see cref="Predicted"/> — a class that must be caught, let through as a harmless one.
/// </summary>
public class GateLimit
{
    /// <summary>The label classes the limit is about.</summary>
    public List<string> Actual { get; set; } = [];

    /// <summary>The answers that count against it.</summary>
    public List<string> Predicted { get; set; } = [];

    /// <summary>The largest share allowed, from 0 to 1. Required: a limit without it cannot be judged, so it refuses.</summary>
    public double? Max { get; set; }
}

/// <summary>
/// Column type override for a single column.
/// Allows users to explicitly specify column treatment when auto-detection is incorrect.
/// </summary>
public class ColumnOverride
{
    /// <summary>
    /// Column type: "text", "categorical", "numeric", "answer-shares", or "ignore".
    /// - text: Treated as free-form text (TF-IDF featurization)
    /// - categorical: Treated as categorical (OneHotEncoding)
    /// - answer-shares: Each value read as the share of each class among its training rows (classification; many-valued columns)
    /// - numeric: Treated as numeric feature
    /// - ignore: Excluded from features entirely
    /// </summary>
    public required string Type { get; set; }

    /// <summary>
    /// A text column's text encoder (<c>mloop encoder install multilingual-minilm</c>): the column is also read as its
    /// sentence vector, beside its word and character n-grams — for what the n-grams cannot carry, such as meaning across
    /// paraphrases. Needs <c>type: text</c>; binary, multiclass and regression only.
    /// </summary>
    public string? Encoder { get; set; }

    /// <summary>
    /// Optional description for documentation
    /// </summary>
    public string? Description { get; set; }
}

/// <summary>
/// Training configuration settings
/// </summary>
public class TrainingSettings
{
    /// <summary>
    /// Maximum training time in seconds (default: 300)
    /// </summary>
    public int? TimeLimitSeconds { get; set; }

    /// <summary>
    /// At most this many trials of the trainer search, within the time limit (default: the time limit alone).
    /// </summary>
    public int? MaxTrials { get; set; }

    /// <summary>
    /// The trainers the search tries (default: every trainer of the task). A table whose good trainers are known is searched among them alone.
    /// </summary>
    public List<string>? Trainers { get; set; }

    /// <summary>
    /// How many epochs a deep-learning task trains for (default: 10). The time limit does not shorten such a fit.
    /// </summary>
    public int? Epochs { get; set; }

    /// <summary>
    /// Optimization metric (e.g., accuracy, auc, r2, rmse)
    /// </summary>
    public string? Metric { get; set; }

    /// <summary>
    /// Fraction of data to use for testing (default: 0.2)
    /// </summary>
    public double? TestSplit { get; set; }
}

/// <summary>
/// Data path settings
/// </summary>
public class DataSettings
{
    /// <summary>
    /// Path to training data file
    /// </summary>
    public string? Train { get; set; }

    /// <summary>
    /// Path to test data file
    /// </summary>
    public string? Test { get; set; }

    /// <summary>
    /// Path to prediction input file
    /// </summary>
    public string? Predict { get; set; }
}

/// <summary>
/// Default values and constants for configuration
/// </summary>
public static class ConfigDefaults
{
    // The name itself lives with the model-name rule, which Ops and the API also read.
    public const string DefaultModelName = MLoop.Core.Storage.ModelName.Default;
    public const int DefaultTimeLimitSeconds = 300;
    public const double DefaultTestSplit = 0.2;
    public const string DefaultMetric = "auto";

    /// <summary>
    /// Creates default training settings
    /// </summary>
    public static TrainingSettings CreateDefaultTrainingSettings() => new()
    {
        // TimeLimitSeconds intentionally left null: "unspecified" means auto-time (estimated
        // from data size), not a fixed 300s. The fixed 300s is only the fallback applied
        // downstream (`?? DefaultTimeLimitSeconds`) when auto-time is explicitly disabled.
        TimeLimitSeconds = null,
        Metric = DefaultMetric,
        TestSplit = DefaultTestSplit
    };
}
