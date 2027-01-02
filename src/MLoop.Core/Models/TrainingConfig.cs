using Microsoft.ML;

namespace MLoop.Core.Models;

/// <summary>
/// Configuration for model training
/// </summary>
/// <remarks>
/// A <c>record</c> so that pipeline stages which need to change one field (e.g. TrainingEngine
/// swapping <see cref="DataFile"/> for an encoding-converted copy) can use <c>with</c> instead of
/// re-listing every property in a hand-written constructor call. The hand-written form silently
/// dropped whatever it forgot — <see cref="TestDataFile"/> and the pre-featurizer fields were lost
/// on every encoding conversion — and each new property re-opened the same hole.
/// </remarks>
public record TrainingConfig
{
    /// <summary>
    /// Model name for multi-model support (defaults to "default")
    /// </summary>
    public required string ModelName { get; init; }

    /// <summary>
    /// Path to training data file
    /// </summary>
    public required string DataFile { get; init; }

    /// <summary>
    /// Label column name in the data
    /// </summary>
    public required string LabelColumn { get; init; }

    /// <summary>
    /// ML task type (binary-classification, multiclass-classification, regression)
    /// </summary>
    public required string Task { get; init; }

    /// <summary>
    /// Training time limit in seconds
    /// </summary>
    public int TimeLimitSeconds { get; init; } = 300;

    /// <summary>
    /// The optimization metric as it was given — the user's own spelling, kept so a message can
    /// quote it back. What the optimizer and the records use is <see cref="CanonicalMetric"/>.
    /// Defaults to <c>auto</c> — the task's primary metric — because a config does not know its task
    /// when this initializer runs, and the old default (<c>accuracy</c>) was a binary-classification
    /// name that every regression config built without a metric silently carried.
    /// </summary>
    public string Metric { get; init; } = Evaluation.MetricNames.Auto;

    /// <summary>
    /// <see cref="Metric"/> in MLoop's canonical vocabulary for this <see cref="Task"/>
    /// (<c>F1Score</c> → <c>f1_score</c>, <c>auto</c> → the task's primary metric), or the given
    /// spelling unchanged when <see cref="Evaluation.MetricNames"/> does not know it. Such a name
    /// never reaches training: <see cref="Evaluation.MetricNames.Rejection"/> refuses it at every
    /// producer, and the optimizer refuses it again rather than substituting the task default.
    /// </summary>
    /// <remarks>
    /// Derived here, at the one gate every producer of a config passes through (both CLI paths and
    /// the API's job runner), so the experiment config, the index and the report all record the
    /// name of the metric that was actually optimized instead of whatever was typed.
    /// </remarks>
    public string CanonicalMetric => Evaluation.MetricNames.Canonical(Task, Metric) ?? Metric;

    /// <summary>
    /// Test data split ratio
    /// </summary>
    public double TestSplit { get; init; } = 0.2;

    /// <summary>
    /// The data file the run was given, when <see cref="DataFile"/> is something prepared from it — a converted, composed,
    /// sampled, cleaned or split copy. It is the file the caller named; for <c>mloop train</c> over several files, the file
    /// they were merged into. Recorded with the experiment, so a later reader of the input columns has the
    /// caller's file to fall back on when the prepared copy is gone. Null when the training reads the named file itself.
    /// </summary>
    public string? SourceDataFile { get; init; }

    /// <summary>
    /// Path to separate test data file (when pre-split, e.g. for balanced training)
    /// </summary>
    public string? TestDataFile { get; init; }

    /// <summary>
    /// Whether to use automatic time estimation (true when --time not specified and YAML has no time_limit_seconds)
    /// </summary>
    public bool UseAutoTime { get; init; } = false;

    /// <summary>
    /// Column type overrides from mloop.yaml.
    /// Key: column name, Value: type string (text, categorical, numeric, ignore)
    /// </summary>
    /// <remarks>
    /// Includes <see cref="WeightColumn"/>, <see cref="SplitGroup"/>, <see cref="SplitTime"/> and <see cref="LabelTime"/> as <c>ignore</c>: a weight is not a feature, and every path
    /// that keeps a column out of the features (the saved schema, AutoML's column information) reads
    /// this one map. It is also in <see cref="ClaimedColumns"/>, so no exclusion heuristic removes it from the data. A weight that leaked into the features would let the model
    /// learn the sampling — a 1/π weight correlates with the label wherever the sampling did. Which group a row belongs to is as
    /// little a feature: the model is meant for groups it has not seen. The columns of <see cref="Event"/> are parts of the answer.
    /// </remarks>
    public Dictionary<string, string>? ColumnOverrides
    {
        get
        {
            string[] roles = [.. new[] { WeightColumn, SplitGroup, SplitTime, LabelTime }.OfType<string>().Where(c => c.Length > 0), .. Event?.ColumnsBeside(LabelColumn) ?? []];
            if (roles.Length == 0)
                return _columnOverrides;
            var merged = _columnOverrides is null
                ? new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                : new Dictionary<string, string>(_columnOverrides, StringComparer.OrdinalIgnoreCase);
            foreach (var role in roles)
                merged[role] = "ignore";
            return merged;
        }
        init => _columnOverrides = value;
    }

    private readonly Dictionary<string, string>? _columnOverrides;

    /// <summary>The columns something was declared about, without those that are in <see cref="ColumnOverrides"/> for their role.</summary>
    public IReadOnlyCollection<string> DeclaredColumns => _columnOverrides is null ? [] : _columnOverrides.Keys;

    /// <summary>
    /// The selection of features as it was declared. Training reads it against the columns of its file, into
    /// <see cref="ColumnOverrides"/> (<see cref="FeatureSelection.Applied"/>), before anything asks which columns are features.
    /// </summary>
    public FeatureSelection? Features { get; init; }

    /// <summary>
    /// <c>--balance</c> for a trainer that holds its own examples — image classification, whose examples are image
    /// paths read from a directory, not rows of a file balanced before training. The trainer oversamples its
    /// training partition by <see cref="Training.ClassBalance"/> after the split, so the held-out images stay
    /// distinct. Null for every task whose data file is balanced up front (the CSV classifiers).
    /// </summary>
    public string? Balance { get; init; }

    /// <summary>
    /// The column whose values weight the rows — the relative frequency each row should have (for a
    /// row sampled with probability π, 1/π). Null for unweighted training. Never a feature.
    /// </summary>
    public string? WeightColumn { get; init; }

    /// <summary>
    /// The column that says which group a row belongs to — its lot, machine or person. No group is on both sides of the test split
    /// or of a fold of the search (<see cref="MLoop.Search.Validation.GroupedParts"/>), so the reported score is for groups the model has not
    /// seen. Null splits by row. Never a feature. Not <see cref="GroupColumn"/>, a ranking's query, which the model reads when it answers.
    /// </summary>
    public string? SplitGroup { get; init; }

    /// <summary>The way the answer is decided today (<see cref="Evaluation.PresentRule"/>), scored beside the model on the held-out rows; null when none is declared.</summary>
    public string? PresentRule { get; init; }

    /// <summary>The columns that say whether an event has happened and how long each row was watched; null when none are declared. Never features.</summary>
    public EventDeclaration? Event { get; init; }

    /// <summary>
    /// The column that says when a row is from. The latest times are tested on, and the search validates its trials on the latest of the rest
    /// (<see cref="MLoop.Search.Validation.TimedParts"/>), so the reported score is for a later period than the one trained on. Null does not look at
    /// time. Never a feature: every time the model will be asked about is past the ones it has seen. Not together with <see cref="SplitGroup"/>.
    /// </summary>
    public string? SplitTime { get; init; }

    /// <summary>What a regression learns in the label's place: <c>log</c> (<see cref="MLoop.Core.Training.LogLabel"/>), or null for the label itself. Answers and metrics are in the label's unit either way.</summary>
    public string? LabelTransform { get; init; }

    /// <summary>
    /// With <see cref="SplitTime"/>: the column that says when a row's label is known, when that is later than the row's time — a row that
    /// forecasts from one day what happens on a later one. A row whose label is known in the period tested on, or in the one a trial is
    /// validated on, is not trained on there: it would have learned the answer. Null: a label is known at its row's time. Never a feature.
    /// </summary>
    public string? LabelTime { get; init; }

    /// <summary>
    /// With <see cref="SplitTime"/>: once the model is measured on the latest times, fit its pipeline again on every row, those times included, and
    /// keep that one. The metrics and the interval widths stay those of the model that had not seen the period tested. A blend is not fitted again.
    /// </summary>
    public bool RefitOnEveryRow { get; init; }

    /// <summary>
    /// How a table of many series is turned into the rows a regression forecasts from (<c>panel-forecasting</c>). Training reads
    /// <see cref="DataFile"/> by it into those rows before anything else, and the experiment records it, so a forecast builds its rows alike.
    /// </summary>
    public Forecasting.PanelRecipe? Panel { get; init; }

    /// <summary>
    /// prep 통계 변환을 ML.NET AutoML에 fold-내 fit으로 위임하기 위한 pre-featurizer.
    /// null이면 미적용. PrepFeaturizerBuilder가 생성한다.
    /// </summary>
    public IEstimator<ITransformer>? PreFeaturizer { get; init; }

    /// <summary>
    /// preFeaturizer가 참조하는 개별 컬럼 이름들. 이 컬럼들은 CsvDataLoader의
    /// InferColumns 병합(Features 벡터로 합쳐짐)에서 제외되어 개별 컬럼으로 유지되어야
    /// preFeaturizer(NormalizeMinMax("age","age") 등)가 입력 컬럼을 찾을 수 있다.
    /// null/빈 목록이면 보존 동작 없음(prep/통계 변환이 없는 경우).
    /// </summary>
    public List<string>? PreFeaturizerColumns { get; init; }

    /// <summary>
    /// The <c>prep:</c> steps the caller applied to <see cref="DataFile"/> before handing it over, as they are to be applied to rows
    /// scored later. Recorded with the experiment (<see cref="InputSchemaInfo.PrepSteps"/>).
    /// </summary>
    public List<Preprocessing.PrepStep>? AppliedPrepSteps { get; init; }

    /// <summary>
    /// The project's scripts that changed values of <see cref="DataFile"/> before it was handed over, null when none did. Recorded with the
    /// experiment (<see cref="InputSchemaInfo.PreprocessScripts"/>).
    /// </summary>
    public List<Preprocessing.ScriptRecord>? PreprocessScripts { get; init; }

    /// <summary>
    /// Columns featurization drops (DateTime / sparse / constant / identifier), decided once for the whole run by
    /// <see cref="Data.CsvDataLoader.DetermineExcludedColumns"/> and applied to every slice — the
    /// train partition, the test partition, and the saved input schema that predict and evaluate
    /// replay. Null means the decision has not been made upstream, in which case the loader falls
    /// back to deciding from whatever file it is handed.
    /// </summary>
    /// <remarks>
    /// Deciding per slice is the drift this field exists to prevent: a column that is constant only
    /// inside one partition changes that partition's feature width, and the pipeline fitted on the
    /// other width then fails with a "Schema mismatch for feature column 'Features'" error.
    /// </remarks>
    public IReadOnlyCollection<string>? FeatureExclusions { get; init; }

    /// <summary>
    /// String feature columns that hold categories and are one-hot encoded rather than featurized as
    /// text — decided once for the whole run by <see cref="Data.CategoryColumns.Decide"/>, like
    /// <see cref="FeatureExclusions"/>, and recorded as <c>Categorical</c> in the saved schema. A
    /// column the user typed keeps its declared type. Null means no decision was made upstream (an
    /// in-process caller), and every untyped string column is featurized as text, as before.
    /// </summary>
    public IReadOnlyCollection<string>? CategoryColumns { get; init; }

    /// <summary>
    /// Text columns read through a text encoder, each with the encoder's id (<c>mloop.yaml</c> column
    /// <c>encoder:</c>): the run embeds them once and trains on their sentence vectors beside their own featurization,
    /// and the model keeps the
    /// encoders' identities beside it (<see cref="TextEncodings"/>). Binary, multiclass and regression only.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TextEncoders { get; init; }

    /// <summary>The image encoder an <c>image-anomaly</c> model embeds with (an installed id); null: the only one installed.</summary>
    public string? ImageEncoder { get; init; }

    /// <summary>The most patches an <c>image-anomaly</c> bank holds; null: every patch of the images.</summary>
    public int? BankSize { get; init; }

    /// <summary>
    /// The type every load of this run reads the label as — decided once from the saved schema
    /// (<see cref="LabelKinds"/>), like <see cref="FeatureExclusions"/>. Null leaves each load to infer
    /// it, which two partitions of a file sorted by its label do differently.
    /// </summary>
    public Microsoft.ML.Data.DataKind? LabelKind { get; init; }

    /// <summary>
    /// Train only with steps an ONNX runtime computes exactly, so the model can be exported
    /// (<c>mloop export onnx</c>): text columns are featurized by
    /// <see cref="Training.PortableTextFeaturizer"/> instead of <c>FeaturizeText</c>.
    /// Binary classification, multiclass classification and regression.
    /// </summary>
    public bool Portable { get; init; }

    /// <summary>
    /// The caller's name for how the training rows were prepared (<see cref="InputContract"/>), recorded with the
    /// experiment so a prediction can be checked against it. Training does not read it. Null when none was given.
    /// </summary>
    public string? InputContract { get; init; }

    /// <summary>
    /// Number of clusters for clustering task (0 = auto-select via silhouette search)
    /// </summary>
    public int NumClusters { get; init; } = 0;

    /// <summary>
    /// Group column name for ranking task (groups rows into query contexts)
    /// </summary>
    public string? GroupColumn { get; init; }

    /// <summary>
    /// Forecast horizon — number of future time steps to predict (forecasting task)
    /// </summary>
    public int Horizon { get; init; } = 0;

    /// <summary>
    /// SSA window size for time series decomposition (0 = auto: series_length / 4)
    /// </summary>
    public int WindowSize { get; init; } = 0;

    /// <summary>
    /// Number of past data points to consider in SSA model (0 = auto: total rows)
    /// </summary>
    public int SeriesLength { get; init; } = 0;

    /// <summary>
    /// The spectral-residual score above which a <c>time-series-anomaly</c> model flags a point;
    /// <see langword="null"/> for <c>TrainingRunner.DefaultAnomalyThreshold</c>. Fixed when the model is trained — it is part of the saved detector.
    /// </summary>
    public double? AnomalyThreshold { get; init; }

    /// <summary>
    /// The share of the training rows a table <c>anomaly-detection</c> model calls anomalous (the threshold is the point that share
    /// of its own training scores exceed); <see langword="null"/> for <see cref="AnomalyScoring.DefaultContamination"/>.
    /// </summary>
    public double? Contamination { get; init; }

    /// <summary>
    /// User column name for recommendation task
    /// </summary>
    public string? UserColumn { get; init; }

    /// <summary>
    /// Item column name for recommendation task
    /// </summary>
    public string? ItemColumn { get; init; }

    /// <summary>
    /// The seed and threads MLoop's search runs with; <see langword="null"/> for its defaults. Internal:
    /// the search's measurements vary the seed.
    /// </summary>
    internal MLoop.Search.Candidates.SearchSettings? SearchSettings { get; init; }

    /// <summary>
    /// At most this many trials of the trainer search, within the time budget; <see langword="null"/> for the
    /// time budget alone. The search's seed is fixed, so with this set the search is the same on a fast machine
    /// and a slow one — the time budget is a cap on the clock, this one on the work. A task that does not search
    /// (<c>TrainingRunner.TimeBudgetUnused</c>) has no trials to count.
    /// </summary>
    public int? MaxTrials { get; init; }

    /// <summary>
    /// The trainers the search tries, by the names <c>TrainingRunner.TrainersOf</c> gives for the task; <see langword="null"/> or empty for all of them.
    /// </summary>
    public IReadOnlyList<string>? Trainers { get; init; }

    /// <summary>
    /// The trainer and hyperparameters to train instead of searching for them — an earlier run's; <see langword="null"/> to search. The run is one
    /// validated trial and its refit; <see cref="Trainers"/>, <see cref="MaxTrials"/> and <see cref="Ensemble"/> have nothing to act on.
    /// </summary>
    public TrainerDescriptor? Fixed { get; init; }

    /// <summary>
    /// Return the search's out-of-fold answers with the model (<c>TrainedModel.OutOfFold</c>). Set by the training engine when the
    /// project has metric scripts, which may read them; a regression's are not kept otherwise.
    /// </summary>
    public bool KeepOutOfFold { get; init; }

    /// <summary>
    /// Answer with a weighted blend of the search's best few trials instead of its single best (<see cref="MLoop.Core.Training.EnsembleChain"/>),
    /// when the blend scores better out of fold; the single model stands when it does not. <see langword="null"/> (the default) asks for
    /// one where the time limit is at least <see cref="MLoop.Core.Training.TrainingRunner.SecondsForABlend"/>; <see langword="true"/> at any limit;
    /// <see langword="false"/> never. A blend is several models, so fitting, loading and scoring cost a multiple of one. Binary
    /// and multiclass classification and regression only: another task ignores it.
    /// </summary>
    public bool? Ensemble { get; init; }

    /// <summary>
    /// Once the run is measured, fit the chosen trainer and settings again on every row, the held-out ones included, and save that model.
    /// The metrics stay the held-out rows' score of the model fitted without them, and so do the calibration, the prediction intervals and
    /// what a promotion is judged by. <see langword="null"/> (the default) asks for it where the rows are split by time (<see cref="SplitTime"/>): the
    /// rows held out are then the latest, which the model is most in need of. Elsewhere the metrics are those of the saved model itself. It costs
    /// one more fit after the time budget. Binary classification, multiclass classification and regression — another task is refused when it asks.
    /// </summary>
    public bool? RefitFull { get; init; }

    /// <summary>
    /// How many epochs a deep-learning fit runs; <see langword="null"/> for the module's default (10). A fit
    /// that trains by epochs takes no time budget, so this is the one dial on its cost. A task that does not
    /// count epochs (<c>TrainingRunner.EpochsUnused</c>) has nothing for it to set.
    /// </summary>
    public int? Epochs { get; init; }

    /// <summary>The columns beside the label that this run reads as something other than a feature: the ranking group, the recommendation user and item, the row weight, the column the rows are split by, the time a label is known, the event and its time.</summary>
    public IReadOnlyList<string> RoleColumns =>
        [.. new[] { GroupColumn, UserColumn, ItemColumn, WeightColumn, SplitGroup, SplitTime, LabelTime }.OfType<string>().Where(column => column.Length > 0), .. Event?.ColumnsBeside(LabelColumn) ?? []];

    /// <summary>
    /// Columns this run has claimed for a purpose of its own — the ranking group, the recommendation
    /// user and item, the row weight, pre-featurizer inputs, and every column the user gave an
    /// explicit type override other than <c>ignore</c>. No feature-exclusion heuristic drops one of
    /// these: a stated intent outranks a guess about the data. Handed to
    /// <see cref="Data.CsvDataLoader.DetermineExcludedColumns"/> as its protected set, from one
    /// place so the runner and the CLI cannot derive two different sets.
    /// </summary>
    public IReadOnlyList<string> ClaimedColumns
    {
        get
        {
            var claimed = new List<string>(RoleColumns);
            if (PreFeaturizerColumns is { Count: > 0 }) claimed.AddRange(PreFeaturizerColumns);
            if (TextEncoders is { Count: > 0 }) claimed.AddRange(TextEncoders.Keys);
            if (ColumnOverrides is not null)
            {
                claimed.AddRange(ColumnOverrides
                    .Where(kv => !string.Equals(kv.Value?.Trim(), "ignore", StringComparison.OrdinalIgnoreCase))
                    .Select(kv => kv.Key));
            }
            return claimed;
        }
    }
}
