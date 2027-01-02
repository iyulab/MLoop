using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Ops.Configuration;

/// <summary>
/// The one place a model definition (mloop.yaml merged with the caller's overrides) becomes a
/// <see cref="TrainingConfig"/> — shared by <c>mloop train</c> and <c>POST /train</c>, so a project
/// trains the same way whichever surface starts it. Before it, the API built its config from the
/// request alone: column overrides, the weight, and the ranking/recommendation/time-series columns of
/// the definition were never read, so an <c>ignore</c>d column was a feature and a weighted model was
/// trained unweighted.
/// </summary>
public static class ModelTrainingConfig
{
    /// <summary>The training configuration <paramref name="definition"/> describes.</summary>
    public static TrainingConfig From(
        ModelDefinition definition,
        string modelName,
        string dataFile,
        int timeLimitSeconds,
        double testSplit,
        string? testDataFile = null,
        bool useAutoTime = false,
        IEstimator<ITransformer>? preFeaturizer = null,
        List<string>? preFeaturizerColumns = null,
        List<MLoop.Core.Preprocessing.PrepStep>? appliedPrepSteps = null)
        => new()
        {
            ModelName = modelName,
            DataFile = dataFile,
            LabelColumn = definition.Label,
            Task = definition.Task,
            TimeLimitSeconds = timeLimitSeconds,
            MaxTrials = definition.Training?.MaxTrials,
            Trainers = definition.Training?.Trainers,
            Epochs = definition.Training?.Epochs,
            Metric = definition.Training?.Metric ?? ConfigDefaults.DefaultMetric,
            TestSplit = testSplit,
            TestDataFile = testDataFile,
            UseAutoTime = useAutoTime,
            ColumnOverrides = definition.Columns?.ToDictionary(kvp => kvp.Key, kvp => kvp.Value.Type),
            Features = definition.Features,
            TextEncoders = TextEncodersOf(definition),
            ImageEncoder = string.IsNullOrWhiteSpace(definition.Encoder) ? null : definition.Encoder.Trim(),
            BankSize = definition.BankSize,
            NumClusters = definition.NumClusters ?? 0,
            GroupColumn = definition.GroupColumn,
            Horizon = definition.Horizon ?? 0,
            WindowSize = definition.WindowSize ?? 0,
            SeriesLength = definition.SeriesLength ?? 0,
            AnomalyThreshold = definition.AnomalyThreshold,
            Contamination = definition.Contamination,
            UserColumn = definition.UserColumn,
            ItemColumn = definition.ItemColumn,
            PreFeaturizer = preFeaturizer,
            PreFeaturizerColumns = preFeaturizerColumns ?? [],
            AppliedPrepSteps = appliedPrepSteps,
            WeightColumn = string.IsNullOrWhiteSpace(definition.Weight) ? null : definition.Weight.Trim(),
            SplitGroup = string.IsNullOrWhiteSpace(definition.SplitGroup) ? null : definition.SplitGroup.Trim(),
            PresentRule = string.IsNullOrWhiteSpace(definition.PresentRule) ? null : definition.PresentRule.Trim(),
            Event = definition.Event,
            SplitTime = string.IsNullOrWhiteSpace(definition.SplitTime) ? null : definition.SplitTime.Trim(),
            LabelTransform = LabelTransformOf(definition),
            Portable = definition.Portable == true,
            Ensemble = definition.Ensemble,
            Panel = PanelOf(definition),
            RefitFull = definition.RefitFull == true,
        };

    /// <summary>
    /// The recipe of a <c>panel-forecasting</c> model's rows, or null for another task.
    /// </summary>
    /// <exception cref="InvalidOperationException">A panel model without series, dates or horizon, or with a label form that is none of the three.</exception>
    public static MLoop.Core.Forecasting.PanelRecipe? PanelOf(ModelDefinition definition)
    {
        if (!string.Equals(MLoop.Core.Models.TaskTypes.Canonical(definition.Task), MLoop.Core.Forecasting.PanelRows.Task, StringComparison.Ordinal))
            return null;
        return PanelConflict(definition) is { } conflict
            ? throw new InvalidOperationException(conflict)
            : new MLoop.Core.Forecasting.PanelRecipe(
                [.. definition.Panel!.Series!.Select(s => s.Trim())], definition.Panel.Time!.Trim(), definition.Label, definition.Horizon!.Value,
                definition.Panel.Season ?? 7, [.. (definition.Panel.KnownAhead ?? []).Select(k => k.Trim())],
                Enum.Parse<MLoop.Core.Forecasting.PanelLabelForm>(definition.Panel.LabelForm?.Trim() ?? "scaled", ignoreCase: true),
                definition.Panel.LongSeason, definition.Panel.Refit == true);
    }

    /// <summary>What a <c>panel-forecasting</c> model's definition lacks, or null.</summary>
    public static string? PanelConflict(ModelDefinition definition)
    {
        if (!string.Equals(MLoop.Core.Models.TaskTypes.Canonical(definition.Task), MLoop.Core.Forecasting.PanelRows.Task, StringComparison.Ordinal))
            return definition.Panel is null ? null : $"panel: applies to {MLoop.Core.Forecasting.PanelRows.Task}, not {definition.Task}.";
        if (definition.Panel?.Series is not { Count: > 0 } || definition.Panel.Series.Any(string.IsNullOrWhiteSpace))
            return "A panel-forecasting model names the columns of its series: panel: { series: [shop] }.";
        if (string.IsNullOrWhiteSpace(definition.Panel.Time))
            return "A panel-forecasting model names the column of its dates: panel: { time: date }.";
        if (definition.Horizon is not > 0)
            return "A panel-forecasting model says how many steps ahead it forecasts: horizon: 14.";
        if (definition.Panel.Season is <= 0)
            return "panel.season is the steps of one season and is above 0.";
        if (definition.Panel.LabelForm is { } form && !Enum.TryParse<MLoop.Core.Forecasting.PanelLabelForm>(form.Trim(), ignoreCase: true, out _))
            return $"panel.label_form '{form}' is none of scaled, difference, ratio.";
        if (definition.Panel.LongSeason is { } around and not 0 && (around <= (definition.Panel.Season ?? 7) || around % (definition.Panel.Season ?? 7) != 0))
            return $"panel.long_season is a whole number of seasons of {definition.Panel.Season ?? 7} steps, more than one (364 for the year of daily data), or 0 for none.";
        return null;
    }

    /// <summary>
    /// Why <paramref name="definition"/> cannot be trained as a blend, or <c>null</c>. A setting that silently did nothing would leave
    /// a single model where the user expects a blend.
    /// </summary>
    public static string? EnsembleConflict(ModelDefinition definition)
    {
        if (definition.Ensemble != true)
            return null;
        if (!MLoop.Core.Training.TrainingRunner.SupportsEnsemble(definition.Task))
            return $"ensemble: a blend is made for binary-classification, multiclass-classification or regression, not '{definition.Task}'.";
        return null;
    }

    /// <summary>
    /// Why <paramref name="definition"/> cannot end in a fit on every row, or <c>null</c>. Only a trainer search has a chosen trial to fit
    /// again; a setting that silently did nothing would leave a model that has not seen the rows the user wants it to have seen.
    /// </summary>
    public static string? RefitFullConflict(ModelDefinition definition)
        => definition.RefitFull == true && !MLoop.Core.Training.TrainingRunner.SupportsFullRefit(definition.Task)
            ? $"refit_full: a final fit on all rows is made for binary-classification, multiclass-classification or regression, not '{definition.Task}'."
            : null;

    /// <summary>
    /// Why <paramref name="definition"/> cannot be trained portable, or <c>null</c>. A setting that
    /// silently did nothing would leave a model the user expects to export unexportable.
    /// </summary>
    public static string? PortableConflict(ModelDefinition definition)
    {
        if (definition.Portable != true)
            return null;
        if (!MLoop.Core.Training.TrainingRunner.SupportsPreFeaturizer(definition.Task))
            return $"portable: a portable model is trained for binary-classification, multiclass-classification or regression, not '{definition.Task}'.";
        if (definition.Columns?.Where(c => MLoop.Core.Training.AnswerShares.IsType(c.Value.Type)).Select(c => $"'{c.Key}'").ToList() is { Count: > 0 } byShares)
            return $"portable: column {string.Join(", ", byShares)} is declared type: {MLoop.Core.Training.AnswerShares.TypeName}, which an exported graph does not carry.";
        return TextEncodersOf(definition) is { } encoders
            ? $"portable: column {string.Join(", ", encoders.Keys.Select(c => $"'{c}'"))} is read through a text encoder, which an exported graph does not carry."
            : null;
    }

    /// <summary>The columns <paramref name="definition"/> reads through a text encoder, with the encoders' ids; null when none.</summary>
    public static IReadOnlyDictionary<string, string>? TextEncodersOf(ModelDefinition definition)
    {
        var encoders = definition.Columns?
            .Where(c => !string.IsNullOrWhiteSpace(c.Value.Encoder))
            .ToDictionary(c => c.Key, c => c.Value.Encoder!.Trim());
        return encoders is { Count: > 0 } ? encoders : null;
    }

    /// <summary>
    /// Why the trial limit in <paramref name="definition"/> cannot be honoured, or <c>null</c>. A limit on trials a task
    /// does not run, or one below a single trial, would be set and silently meant nothing.
    /// </summary>
    public static string? MaxTrialsConflict(ModelDefinition definition)
    {
        if (definition.Training?.MaxTrials is not { } maxTrials)
            return null;
        if (maxTrials < 1)
            return $"max trials: {maxTrials} is not a number of trials; use 1 or more, or leave it unset for the time limit alone.";
        return MLoop.Core.Training.TrainingRunner.TimeBudgetUnused(definition.Task) is { } why
            ? $"max trials: '{definition.Task}' {why}, so it has no trials to count; leave --max-trials / training.max_trials unset."
            : null;
    }

    /// <summary>
    /// Why the trainers named in <paramref name="definition"/> cannot be honoured, or <c>null</c>: a task that searches no trainers, or a name that is
    /// none of the task's — refused with the names there are, since a search that quietly left it out would be another search than the one asked for.
    /// </summary>
    public static string? TrainersConflict(ModelDefinition definition)
    {
        if (definition.Training?.Trainers is not { Count: > 0 } named)
            return null;
        if (MLoop.Core.Training.TrainingRunner.TimeBudgetUnused(definition.Task) is { } why)
            return $"trainers: '{definition.Task}' {why}, so there are no trainers to choose among; leave --trainers / training.trainers unset.";
        var known = MLoop.Core.Training.TrainingRunner.TrainersOf(definition.Task);
        var unknown = named.Where(n => !known.Contains(n?.Trim() ?? "", StringComparer.OrdinalIgnoreCase)).ToList();
        return unknown.Count == 0 ? null
            : $"trainers: '{string.Join("', '", unknown)}' {(unknown.Count == 1 ? "is not a trainer" : "are not trainers")} of {definition.Task}; it has {string.Join(", ", known)}.";
    }

    /// <summary>
    /// Why the test split in <paramref name="definition"/> cannot be honoured, or <c>null</c>. It is the share of the rows held out to
    /// measure the model on, so it lies between 0 and 1: a share of nothing leaves the scores to be those of rows the model was trained on,
    /// reported as if they were a test's. A time series keeps its order and holds nothing out, so it has no share to refuse. An unsupervised
    /// task (clustering, anomaly detection) has no label to be scored against and may hold nothing out (0), but a share of every row or
    /// more leaves it nothing to train on.
    /// </summary>
    public static string? TestSplitConflict(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (definition.Training?.TestSplit is not { } share)
            return null;
        if (MLoop.Core.Training.TrainingRunner.IsTimeSeriesTask(definition.Task))
            return null;
        if (!MLoop.Core.Training.TrainingRunner.RequiresLabel(definition.Task))
            return share >= 0 && share < 1
                ? null
                : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"test split: {share} is not a share of the rows. For '{definition.Task}' it must be at least 0 and below 1: the part held out to measure the model on, with the rest to train it on.");
        return share > 0 && share < 1
            ? null
            : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"test split: {share} is not a share of the rows. It must be between 0 and 1 (exclusive): the part held out to measure the model on - with none held out the scores would be those of rows the model was trained on.");
    }

    /// <summary>
    /// Why the epoch count in <paramref name="definition"/> cannot be honoured, or <c>null</c>. A count for a task
    /// that does not train by epochs, or below one epoch, would be set and silently meant nothing.
    /// </summary>
    public static string? EpochsConflict(ModelDefinition definition)
    {
        if (definition.Training?.Epochs is not { } epochs)
            return null;
        if (epochs < 1)
            return $"epochs: {epochs} is not a number of epochs; use 1 or more, or leave it unset for the default.";
        return MLoop.Core.Training.TrainingRunner.EpochsUnused(definition.Task) is { } why
            ? $"epochs: '{definition.Task}' {why}, so it has no epoch count to set; leave --epochs / training.epochs unset."
            : null;
    }

    /// <summary>
    /// Why the anomaly threshold in <paramref name="definition"/> cannot be honoured, or <c>null</c>. It is a score of the spectral-residual
    /// detector, which lies above 0 and below 1, and only a <c>time-series-anomaly</c> model has one: set on another task it would be
    /// accepted and meant nothing.
    /// </summary>
    public static string? AnomalyThresholdConflict(ModelDefinition definition)
    {
        if (definition.AnomalyThreshold is not { } threshold)
            return null;
        if (!MLoop.Core.Training.TrainingRunner.SupportsAnomalyThreshold(definition.Task))
            return $"anomaly threshold: '{definition.Task}' has no detector score to set a threshold on; it is a setting of time-series-anomaly.";
        return MLoop.Core.Training.TrainingRunner.IsValidAnomalyThreshold(threshold)
            ? null
            : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"anomaly threshold: {threshold} is not a score threshold. It must be above 0 and below 1 (the default is {MLoop.Core.Training.TrainingRunner.DefaultAnomalyThreshold}); a lower value flags more points.");
    }

    /// <summary>
    /// Why the contamination in <paramref name="definition"/> cannot be honoured, or <c>null</c>. It is the share of the training rows
    /// a table anomaly model calls anomalous, so it lies above 0 and below one half, and only an <c>anomaly-detection</c> model has
    /// one: set on another task it would be accepted and meant nothing.
    /// </summary>
    public static string? ContaminationConflict(ModelDefinition definition)
    {
        if (definition.Contamination is not { } contamination)
            return null;
        if (!MLoop.Core.Training.TrainingRunner.SupportsContamination(definition.Task))
            return $"contamination: '{definition.Task}' has no table anomaly threshold to place; it is a setting of anomaly-detection.";
        return MLoop.Core.Models.AnomalyScoring.IsValidContamination(contamination)
            ? null
            : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"contamination: {contamination} is not a share of rows. It must be above 0 and below 0.5 (the default is {MLoop.Core.Models.AnomalyScoring.DefaultContamination}).");
    }

    /// <summary>
    /// Why the weight column in <paramref name="definition"/> cannot be honoured, or <c>null</c>.
    /// A weight that silently did nothing would train an unweighted model believed weighted.
    /// </summary>
    public static string? WeightConflict(ModelDefinition definition, string? balance = null)
    {
        var weight = definition.Weight?.Trim();
        if (string.IsNullOrEmpty(weight))
            return null;
        if (!RowWeights.Supports(definition.Task))
            return $"weight '{weight}': weighted training applies to binary-classification, multiclass-classification and regression, not '{definition.Task}'.";
        if (string.Equals(weight, definition.Label, StringComparison.OrdinalIgnoreCase))
            return $"weight '{weight}' is the label column; the weight must be a column of its own.";
        if (definition.Columns?.FirstOrDefault(c => string.Equals(c.Key.Trim(), weight, StringComparison.OrdinalIgnoreCase)) is { Key: not null } declared
            && !string.Equals(declared.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase))
            return $"weight '{weight}' is also declared as a {declared.Value.Type} column in mloop.yaml; a weight is never a feature.";
        if (!string.IsNullOrEmpty(balance) && !string.Equals(balance, "none", StringComparison.OrdinalIgnoreCase))
            return $"--balance and weight '{weight}' both change how often rows count; use one of them.";
        return null;
    }

    /// <summary>Why the <c>event:</c> of <paramref name="definition"/> cannot be kept to, or <c>null</c>.</summary>
    public static string? EventConflict(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (definition.Event is not { } declared)
            return null;
        var (column, time) = (declared.Column?.Trim(), declared.Time?.Trim());
        if (string.IsNullOrEmpty(column) || string.IsNullOrEmpty(time))
            return "event: names two columns: `column`, whether it has happened, and `time`, how long the row was watched.";
        if (string.Equals(column, time, StringComparison.OrdinalIgnoreCase))
            return $"event: '{column}' is both the event and its time; they are columns of their own.";
        if (!RowWeights.Supports(definition.Task))
            return $"event: applies to binary-classification, multiclass-classification and regression, not '{definition.Task}'.";
        if (definition.Columns?.FirstOrDefault(c => declared.ColumnsBeside(definition.Label).Contains(c.Key.Trim(), StringComparer.OrdinalIgnoreCase)
                && !string.Equals(c.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase)) is { Key: not null } feature)
            return $"event: '{feature.Key}' is also declared as a {feature.Value.Type} column in mloop.yaml; it says something of the answer and is never a feature.";
        return null;
    }

    /// <summary>Why the present rule in <paramref name="definition"/> cannot be scored beside its model, or <c>null</c>.</summary>
    public static string? PresentRuleConflict(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        return string.IsNullOrWhiteSpace(definition.PresentRule)
               || MLoop.Core.Evaluation.PresentRule.TryParse(definition.PresentRule, definition.Task, out _, out var problem)
            ? null
            : $"present rule: {problem}.";
    }

    /// <summary>
    /// Why the rows cannot be split by the group column in <paramref name="definition"/>, or <c>null</c>. A declaration that silently did
    /// nothing would report the score of a split by row as that of groups the model has not seen.
    /// </summary>
    public static string? SplitGroupConflict(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var group = definition.SplitGroup?.Trim();
        if (string.IsNullOrEmpty(group))
            return null;
        if (string.Equals(definition.Task, "ranking", StringComparison.OrdinalIgnoreCase))
            return $"split group '{group}': a ranking already holds its queries out whole (group_column); leave split_group unset.";
        if (!RowWeights.Supports(definition.Task))
            return $"split group '{group}': splitting by group applies to binary-classification, multiclass-classification and regression, not '{definition.Task}'.";
        if (string.Equals(group, definition.Label, StringComparison.OrdinalIgnoreCase))
            return $"split group '{group}' is the label column; the group must be a column of its own.";
        if (string.Equals(group, definition.Weight?.Trim(), StringComparison.OrdinalIgnoreCase))
            return $"split group '{group}' is also the weight column; a column has one of the two roles.";
        if (definition.Columns?.FirstOrDefault(c => string.Equals(c.Key.Trim(), group, StringComparison.OrdinalIgnoreCase)) is { Key: not null } declared
            && !string.Equals(declared.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase))
            return $"split group '{group}' is also declared as a {declared.Value.Type} column in mloop.yaml; the group is never a feature — the model is scored on groups it has not seen.";
        return null;
    }

    /// <summary>
    /// Why the rows cannot be split by the time column in <paramref name="definition"/>, or <c>null</c>. A declaration that silently did nothing
    /// would report the score of a split by row as that of a later period.
    /// </summary>
    public static string? SplitTimeConflict(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        var time = definition.SplitTime?.Trim();
        if (string.IsNullOrEmpty(time))
            return null;
        if (MLoop.Core.Training.TrainingRunner.IsTimeSeriesTask(definition.Task))
            return $"split time '{time}': {definition.Task} already holds out the end of the series; leave split_time unset.";
        if (!RowWeights.Supports(definition.Task))
            return $"split time '{time}': splitting by time applies to binary-classification, multiclass-classification and regression, not '{definition.Task}'.";
        if (definition.SplitGroup?.Trim() is { Length: > 0 } group)
            return $"split time '{time}' and split group '{group}' are both set: the rows are held out by one of them. Keep the one that says what the model will be asked about — a later time, or a new {group}.";
        if (string.Equals(time, definition.Label, StringComparison.OrdinalIgnoreCase))
            return $"split time '{time}' is the label column; the time must be a column of its own.";
        if (string.Equals(time, definition.Weight?.Trim(), StringComparison.OrdinalIgnoreCase))
            return $"split time '{time}' is also the weight column; a column has one of the two roles.";
        if (definition.Columns?.FirstOrDefault(c => string.Equals(c.Key.Trim(), time, StringComparison.OrdinalIgnoreCase)) is { Key: not null } declared
            && !string.Equals(declared.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase))
            return $"split time '{time}' is also declared as a {declared.Value.Type} column in mloop.yaml; the time itself is never a feature — the model is asked about times past the ones it has seen. Make a feature of its parts with the prep step extract-date.";
        return MLoop.Core.Training.AnswerShares.SplitTimeConflict(
            [.. (definition.Columns ?? []).Where(c => MLoop.Core.Training.AnswerShares.IsType(c.Value.Type)).Select(c => c.Key)], time);
    }

    /// <summary>What the definition asks a regression to learn in the label's place, as it is spelled in <see cref="MLoop.Core.Training.LogLabel.Name"/>; null for the label itself.</summary>
    public static string? LabelTransformOf(ModelDefinition definition)
        => string.IsNullOrWhiteSpace(definition.LabelTransform) ? null : definition.LabelTransform.Trim().ToLowerInvariant();

    /// <summary>Why the label cannot be transformed as <paramref name="definition"/> asks, or <c>null</c>.</summary>
    public static string? LabelTransformConflict(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (LabelTransformOf(definition) is not { } transform)
            return null;
        if (transform != MLoop.Core.Training.LogLabel.Name)
            return $"label transform '{definition.LabelTransform!.Trim()}' is not one: the only one is '{MLoop.Core.Training.LogLabel.Name}'.";
        if (!string.Equals(definition.Task, "regression", StringComparison.OrdinalIgnoreCase))
            return $"label transform '{transform}': it applies to regression, not '{definition.Task}'.";
        return definition.Portable == true
            ? $"label transform '{transform}': the step that puts the answers back in the label's unit cannot be exported to ONNX, which a portable model promises; use one of label_transform and portable."
            : null;
    }

    /// <summary>
    /// What to say of a model whose prep makes features of a date while its rows are split without looking at time, or <c>null</c>. Not a
    /// refusal: such a model may be meant for filling in the period it was trained on.
    /// </summary>
    public static string? TimeNotice(ModelDefinition definition)
    {
        ArgumentNullException.ThrowIfNull(definition);
        if (!RowWeights.Supports(definition.Task) || !string.IsNullOrWhiteSpace(definition.SplitTime) || !string.IsNullOrWhiteSpace(definition.SplitGroup)
            || definition.Prep?.FirstOrDefault(s => MLoop.Core.Preprocessing.PrepStepRules.Canonical(s.Type) == "extract-date" && !string.IsNullOrWhiteSpace(s.Column)) is not { } step)
            return null;
        return TimeNotice(step.Column!);
    }

    /// <param name="column">The date.</param>
    /// <param name="format">The form its dates are written in when a split by time does not read it.</param>
    internal static string TimeNotice(string column, string? format = null)
        => $"The model reads parts of the date '{column}', and is tested on rows drawn from the same period it is trained on. If it will be asked about later dates, "
           + $"that score is too good: hold out the latest rows instead, with --split-time {column} (split_time in mloop.yaml)"
           + (format is null ? "." : $", after a `prep:` step that writes its dates year first: `type: parse-datetime`, `column: {column}`, `format: {format}`.");
}
