using MLoop.Core.Models;

namespace MLoop.Ops.FileSystem;

/// <summary>
/// Manages experiment storage and ID generation for multi-model projects.
/// Each model has its own experiment namespace and index.
/// </summary>
public interface IExperimentStore
{
    /// <summary>
    /// Generates a unique experiment ID for a model (atomic operation).
    /// IDs are unique within a model namespace (e.g., default/exp-001, churn/exp-001).
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Generated experiment ID (e.g., "exp-001")</returns>
    Task<string> GenerateIdAsync(string modelName, CancellationToken cancellationToken = default);

    /// <summary>
    /// Saves experiment metadata and results.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experiment">Experiment data to save</param>
    /// <param name="cancellationToken">Cancellation token</param>
    Task SaveAsync(string modelName, ExperimentData experiment, CancellationToken cancellationToken = default);

    /// <summary>
    /// Loads experiment metadata.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experimentId">The experiment ID</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Experiment data</returns>
    Task<ExperimentData> LoadAsync(string modelName, string experimentId, CancellationToken cancellationToken = default);

    /// <summary>
    /// Lists experiments. If modelName is null, lists across all models.
    /// </summary>
    /// <param name="modelName">Model name to filter by, or null for all models</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Experiment summaries</returns>
    Task<IEnumerable<ExperimentSummary>> ListAsync(string? modelName = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Gets the experiment directory path.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experimentId">The experiment ID</param>
    /// <returns>Absolute path to experiment directory</returns>
    string GetExperimentPath(string modelName, string experimentId);

    /// <summary>
    /// Checks if an experiment exists.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experimentId">The experiment ID</param>
    /// <returns>True if experiment exists</returns>
    bool ExperimentExists(string modelName, string experimentId);
}

/// <summary>
/// Full experiment data with metadata, metrics, and configuration
/// </summary>
public class ExperimentData
{
    /// <summary>
    /// Model name this experiment belongs to
    /// </summary>
    public required string ModelName { get; init; }

    /// <summary>
    /// Unique experiment ID within the model namespace
    /// </summary>
    public required string ExperimentId { get; init; }

    /// <summary>
    /// When the experiment was created
    /// </summary>
    public required DateTime Timestamp { get; init; }

    /// <summary>
    /// Experiment status: Running, Completed, Failed
    /// </summary>
    public required string Status { get; init; }

    /// <summary>
    /// ML task type
    /// </summary>
    public required string Task { get; init; }

    /// <summary>
    /// Experiment configuration
    /// </summary>
    public required ExperimentConfig Config { get; init; }

    /// <summary>
    /// Training result (null if not completed)
    /// </summary>
    public ExperimentResult? Result { get; init; }

    /// <summary>
    /// Evaluation metrics (null if not available)
    /// </summary>
    public Dictionary<string, double>? Metrics { get; init; }

    /// <summary>
    /// Every completed trial of the search, in completion order. Empty for the task paths that fit a
    /// single pipeline instead of searching — nothing is written in that case.
    /// </summary>
    public IReadOnlyList<TrialRecord> Trials { get; init; } = [];

    /// <summary>
    /// Canonical name of the metric the search ranked trials by — what the leaderboard is sorted on.
    /// Can differ from <see cref="ExperimentConfig.Metric"/>: binary classification switches to
    /// <c>f1_score</c> when AUC turns out to be undefined.
    /// </summary>
    public string? RankingMetric { get; init; }

    /// <summary>
    /// The warnings the run raised, in order — about the data (a row-number column, text the model cannot read), the
    /// run, and the trained model (the performance diagnostics). Kept with the experiment so a person reviewing it
    /// later sees what the terminal said; empty when there were none and on experiments recorded before the field.
    /// </summary>
    public IReadOnlyList<string> Warnings { get; init; } = [];

    /// <summary>
    /// The text columns the model also reads through a text encoder, for the report to name. Not part of
    /// <c>metadata.json</c>: the record is <see cref="MLoop.Core.Storage.ExperimentLayout.TextEncodersFileName"/> beside the model, which every
    /// loading path reads — one copy, so the two cannot disagree.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public MLoop.Core.Models.TextEncodings? TextEncodings { get; init; }
}

/// <summary>
/// Experiment configuration
/// </summary>
public record ExperimentConfig
{
    /// <summary>The file training read. Saved from the project's root when it lies in the project (<c>ProjectPaths.AsRecorded</c>), so read it
    /// through <c>ProjectPaths.Resolve</c>; experiments of earlier versions hold a full path.</summary>
    public required string DataFile { get; init; }

    /// <summary>
    /// The file the run was given, when <see cref="DataFile"/> was prepared from it (<c>TrainingConfig.SourceDataFile</c>).
    /// Absent when the two are one file, and on experiments recorded before the field existed.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public string? SourceDataFile { get; init; }

    /// <summary>
    /// The fingerprint of <see cref="SourceDataFile"/>'s content, as <see cref="DataFileHash"/> is of the prepared file's. Absent when the
    /// two are one file, and on experiments recorded before the field existed.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public string? SourceDataFileHash { get; init; }

    /// <summary>
    /// The SHA-256 of <see cref="DataFile"/>'s content as the user had it
    /// (<c>sha256:&lt;hex&gt;</c>, see <c>MLoop.Core.Data.DataFingerprint</c>), so the experiment
    /// can say which data it saw rather than only where it looked. Null on experiments recorded
    /// before the field existed and on directory-based tasks, whose input is not one file.
    /// </summary>
    public string? DataFileHash { get; init; }

    public required string LabelColumn { get; init; }
    /// <summary>
    /// The training budget, in seconds, the run was granted. For an auto-time run
    /// (<see cref="AutoTime"/>) this is the sum of the budgets it chose — the probe, plus the main
    /// pass when one ran — not the configured limit auto-time replaced.
    /// </summary>
    public required int TimeLimitSeconds { get; init; }

    /// <summary>
    /// True when auto-time chose the budget. Null for a fixed budget and on experiments recorded
    /// before the field existed, which stored the configured limit even when auto-time ran.
    /// </summary>
    public bool? AutoTime { get; init; }

    public required string Metric { get; init; }
    public required double TestSplit { get; init; }
    // Settable: the experiment store marks the key columns read by name (KeyColumns) when it loads a record written before
    // training did.
    public InputSchemaInfo? InputSchema { get; set; }
    public string? GroupColumn { get; init; }
    // Recommendation user/item columns — persisted so predict can keep them individually
    // addressable for the model's key transforms (the same as GroupColumn for ranking).
    public string? UserColumn { get; init; }
    public string? ItemColumn { get; init; }
    // The column the rows were weighted by. When set, the recorded metrics are weighted by it too.
    public string? WeightColumn { get; init; }

    /// <summary>The column whose values were held out whole (<c>--split-group</c>); null when the rows were split one by one.</summary>
    public string? SplitGroup { get; init; }

    /// <summary>The column by whose time the latest rows were held out (<c>--split-time</c>); null when the split did not look at time.</summary>
    public string? SplitTime { get; init; }

    /// <summary>What the model learned in the label's place (<c>log</c>); null for the label itself. The recorded metrics are in the label's unit either way.</summary>
    public string? LabelTransform { get; init; }

    /// <summary>
    /// The group (ranking) and user and item (recommendation) columns: the model turns each into a key by its own name, so
    /// none of them is a slot of the merged feature vector - a numeric group id read as a feature widens the vector and the
    /// model refuses it.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public IReadOnlyList<string> KeyColumns => [.. new[] { GroupColumn, UserColumn, ItemColumn }.OfType<string>().Where(c => c.Length > 0)];
    // Trained with ONNX-expressible steps only (TrainingConfig.Portable). Absent when false.
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingDefault)]
    public bool Portable { get; init; }

    // The caller's input contract (MLoop.Core.Models.InputContract): how the training rows were prepared, compared with the
    // contract a prediction names. Absent when none was given.
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public string? InputContract { get; init; }

    // The run weighed a blend of the best trials, asked for or by default (TrainingConfig.Ensemble). Absent when false; what the run came to is in Result.Ensemble.
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingDefault)]
    public bool Ensemble { get; init; }

    // How a table of many series was turned into the rows the model forecasts from (TrainingConfig.Panel). Absent for every other model.
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Core.Forecasting.PanelRecipe? Panel { get; init; }

    // The run was to save a model fitted again on every row, asked for or by default (TrainingConfig.RefitFull). Absent when false; what the run came to is in Result.Refit.
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingDefault)]
    public bool RefitFull { get; init; }

    // The seed and threads MLoop's own trainer search ran with — enough to repeat it. Absent when
    // AutoML searched, or the task runs no search.
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Search.Candidates.SearchSettings? Search { get; init; }
}

/// <summary>
/// Experiment result
/// </summary>
public class ExperimentResult
{
    public required string BestTrainer { get; init; }

    /// <summary>
    /// The same trainer in parts — name, hyperparameters, fallback reason — so a reader
    /// (<c>list</c>, <c>compare</c>, the API) gets an identifier without parsing
    /// <see cref="BestTrainer"/>'s display form. Null on experiments written before this field
    /// existed, and on the failure record where no trainer ran.
    /// </summary>
    public TrainerDescriptor? Trainer { get; init; }

    public required double TrainingTimeSeconds { get; init; }

    /// <summary>
    /// The rows of the held-out partition the metrics were measured on. Null on experiments recorded before the field and on the
    /// task paths that keep no such partition — absent from <c>metadata.json</c> then.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public long? TestRows { get; init; }

    /// <summary>The periods trained and tested on, when the rows were split by time. Absent otherwise.</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Core.Models.TestPeriod? TestPeriod { get; init; }

    /// <summary>
    /// What answers that read no feature — the training rows' mean, median or most common class — score on the same test rows, by the names of
    /// <see cref="ExperimentData.Metrics"/>. Absent on experiments recorded before the field and for a task that has none.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public IReadOnlyList<MLoop.Core.Models.ConstantAnswer>? Baseline { get; init; }

    /// <summary>
    /// What the search validated the kept model's score at on the training rows, with its standard error — recorded so a reader
    /// that does not load the trials (<c>GET /experiments/{id}</c>) says what <c>mloop train</c> printed. Absent on experiments
    /// recorded before the field and where the path scores one split.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Core.Models.ValidatedScore? Validated { get; init; }

    /// <summary>
    /// The model against the declared way the answer is decided today (<c>present_rule</c>), on the held-out rows. The quality gate reads it: absent where no
    /// rule was declared.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Core.Evaluation.PresentRuleComparison? PresentRule { get; init; }

    /// <summary>
    /// What a run asked for a blend (<c>ensemble</c>) came to: the blend's members and weights and its out-of-fold score against the
    /// best single trial's, or why the single best model stands. Absent where a blend was not asked for.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Core.Models.EnsembleOutcome? Ensemble { get; init; }

    /// <summary>
    /// What the final fit on every row (<c>refit_full</c>, or the default under <c>split_time</c>) came to: the rows the saved model was fitted on, or why the measured
    /// model was saved. The metrics are never the refitted model's. Absent where there was to be none.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public MLoop.Core.Models.FullRefit? Refit { get; init; }
}

/// <summary>
/// Summary information for experiment listing
/// </summary>
public class ExperimentSummary
{
    /// <summary>
    /// Model name this experiment belongs to
    /// </summary>
    public required string ModelName { get; init; }

    /// <summary>
    /// Experiment ID
    /// </summary>
    public required string ExperimentId { get; init; }

    /// <summary>
    /// When the experiment was created
    /// </summary>
    public required DateTime Timestamp { get; init; }

    /// <summary>
    /// Experiment status
    /// </summary>
    public required string Status { get; init; }

    /// <summary>
    /// Best metric value achieved
    /// </summary>
    public double? BestMetric { get; set; }

    /// <summary>
    /// Label column used in training
    /// </summary>
    public string? LabelColumn { get; init; }

    /// <summary>
    /// Best trainer/algorithm selected by AutoML
    /// </summary>
    public string? BestTrainer { get; init; }

    /// <summary>
    /// The same trainer in parts, so a listing can show the trainer without the transforms in front
    /// of it, and name the reason a fallback ran, without taking <see cref="BestTrainer"/> apart.
    /// Null on experiments recorded before the descriptor existed.
    /// </summary>
    public TrainerDescriptor? Trainer { get; init; }

    /// <summary>
    /// Optimization metric name (e.g., "MacroAccuracy", "RSquared")
    /// </summary>
    public string? MetricName { get; set; }

    /// <summary>
    /// Training duration in seconds
    /// </summary>
    public double? TrainingTimeSeconds { get; init; }

    /// <summary>
    /// The column the rows were weighted by (<see cref="ExperimentConfig.WeightColumn"/>), null when
    /// unweighted. A weighted and an unweighted metric of the same name are not one scale, so
    /// rankings compare only experiments that agree on this. Entries of an index older than
    /// <see cref="ExperimentIndex.CurrentVersion"/> did not record it; the store fills it from each
    /// experiment's own record when it reads such an index.
    /// </summary>
    public string? WeightColumn { get; set; }

    /// <summary>
    /// The column whose values were held out whole (<see cref="ExperimentConfig.SplitGroup"/>), null for a split by row. A score on groups the
    /// model has not seen and one on more rows of the groups it has are not one scale either.
    /// </summary>
    public string? SplitGroup { get; set; }

    /// <summary>The column by whose time the latest rows were held out (<see cref="ExperimentConfig.SplitTime"/>), null when the split did not look at time.</summary>
    public string? SplitTime { get; set; }

    /// <summary>
    /// The rows the saved model was fitted on when it was fitted again on every one (<see cref="MLoop.Core.Models.FullRefit.Rows"/>): the
    /// metric beside it is then of the model fitted without the held-out rows. Null for every other experiment.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public long? RefitRows { get; set; }
}

/// <summary>
/// Per-model experiment index stored in models/{name}/experiment-index.json
/// </summary>
public class ExperimentIndex
{
    /// <summary>
    /// The index format this build writes. 2: every entry records <see cref="ExperimentSummary.WeightColumn"/>.
    /// 3: and <see cref="ExperimentSummary.SplitGroup"/>. 4: no count of pictures stands as the score of an <c>image-anomaly</c> run. 5: and <see cref="ExperimentSummary.SplitTime"/>.
    /// </summary>
    public const int CurrentVersion = 5;

    /// <summary>
    /// Format of this index; 0 when the file predates the field.
    /// </summary>
    public int Version { get; set; }

    /// <summary>
    /// Next experiment ID number
    /// </summary>
    public int NextId { get; set; } = 1;

    /// <summary>
    /// List of experiment summaries
    /// </summary>
    public List<ExperimentSummary> Experiments { get; set; } = new();
}
