using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Training;

namespace MLoop.Ops.Configuration;

/// <summary>
/// Builds the effective definition of a model from mloop.yaml and the command line, with priority:
/// CLI Args > mloop.yaml > Defaults
/// </summary>
public class ConfigMerger
{
    /// <summary>
    /// Gets effective model definition by merging model-specific settings with defaults
    /// </summary>
    public ModelDefinition GetEffectiveModelDefinition(
        MLoopConfig config,
        string modelName,
        string? cliLabel = null,
        string? cliTask = null,
        TrainingSettings? cliTraining = null)
    {
        // Get base model definition or create new one
        ModelDefinition? baseDefinition = null;
        config.Models.TryGetValue(modelName, out baseDefinition);

        // A blank task or label is no choice at all — the request body's `"labelColumn": ""` (a client writing «none» as an
        // empty string) read as a column named «» and failed the run with `Could not find input column ''`. The same
        // reading as a blank `dataFile`: absent, so mloop.yaml (then the task) decides.
        cliTask = string.IsNullOrWhiteSpace(cliTask) ? null : cliTask;
        cliLabel = string.IsNullOrWhiteSpace(cliLabel) ? null : cliLabel;

        // Determine final values with CLI override priority
        var task = cliTask
            ?? baseDefinition?.Task
            ?? throw new InvalidOperationException($"Task not specified for model '{modelName}'. Use --task (`task` in a POST /train body) or define in mloop.yaml");

        // Canonicalize once, here — the same reason the metric sentinel is resolved below: this is
        // the one place in the merge chain where the task is known, and everything downstream used
        // to normalize it again, differently. An unrecognized spelling is kept verbatim so the
        // caller's error message can quote what the user actually wrote.
        task = TaskTypes.Canonical(task) ?? task;

        // Label is optional for unsupervised tasks (TrainingRunner.RequiresLabel — single source).
        var label = cliLabel
            ?? baseDefinition?.Label
            ?? (TrainingRunner.LabelColumnMustBeNamed(task)
                ? throw new InvalidOperationException(
                    $"Label not specified for model '{modelName}'. Use the <label> argument (`labelColumn` in a POST /train body) or define in mloop.yaml")
                // A directory of images has its loader make the label column; the name it makes is this one. A folder of
                // normal pictures (image-anomaly) has no classes, so no label column to name.
                : DataLoaderFactory.IsDirectoryBased(task) && TrainingRunner.RequiresLabel(task) ? CocoDataLoader.DefaultLabelColumn : "");

        var training = MergeTrainingSettings(
            ConfigDefaults.CreateDefaultTrainingSettings(),
            baseDefinition?.Training,
            cliTraining);

        // "auto" is a *request* ("let the task decide"), not a *result*. Resolve it here — the one
        // place in the merge chain where the task is known — so everything downstream records the
        // metric the experiment actually optimized. Leaving the sentinel to flow through made
        // metadata.json/config.json/experiment-index report metricName "auto" for any model without
        // an explicit `training.metric` in mloop.yaml, i.e. models registered by
        // `train --name <new>` rather than `init` (which resolves via PrimaryMetricOrAuto itself).
        // That mislabels the score and makes direction lookups treat it as an unknown metric.
        // The same family — TaskMetadata is the authority; ConfigMerger was the one
        // consumer still missing from it.
        // Tasks with no canonical primary (object detection, unknown) keep "auto": that deferred
        // case is intentional and PrimaryMetricOrAuto preserves it.
        // A classifier is the exception: its `auto` is a decision the search takes (MetricNames.SearchObjective — AUC /
        // log-loss), so it flows on. Every record and the quality gate canonicalize it (TrainingConfig.CanonicalMetric —
        // TaskMetadata.AutoMetric: AUC for binary, macro_accuracy for multiclass), so nothing reads the sentinel as a metric.
        if (string.Equals(training.Metric, ConfigDefaults.DefaultMetric, StringComparison.OrdinalIgnoreCase)
            && MetricNames.SearchObjective(task, training.Metric) is null)
        {
            training.Metric = TaskMetadata.PrimaryMetricOrAuto(task);
        }

        return new ModelDefinition
        {
            Task = task,
            Label = label,
            Training = training,
            Description = baseDefinition?.Description,
            Prep = baseDefinition?.Prep,
            Columns = baseDefinition?.Columns,
            Features = baseDefinition?.Features ?? config.Features,
            NumClusters = baseDefinition?.NumClusters,
            GroupColumn = baseDefinition?.GroupColumn,
            Weight = baseDefinition?.Weight,
            SplitGroup = baseDefinition?.SplitGroup,
            PresentRule = baseDefinition?.PresentRule,
            Event = baseDefinition?.Event,
            SplitTime = baseDefinition?.SplitTime,
            LabelTransform = baseDefinition?.LabelTransform,
            Encoder = baseDefinition?.Encoder,
            BankSize = baseDefinition?.BankSize,
            Portable = baseDefinition?.Portable,
            Ensemble = baseDefinition?.Ensemble,
            RefitFull = baseDefinition?.RefitFull,
            Gate = baseDefinition?.Gate,
            Horizon = baseDefinition?.Horizon,
            Panel = baseDefinition?.Panel,
            WindowSize = baseDefinition?.WindowSize,
            SeriesLength = baseDefinition?.SeriesLength,
            AnomalyThreshold = baseDefinition?.AnomalyThreshold,
            Contamination = baseDefinition?.Contamination,
            UserColumn = baseDefinition?.UserColumn,
            ItemColumn = baseDefinition?.ItemColumn
        };
    }

    /// <summary>
    /// Merges training settings with priority: cli > model > defaults
    /// </summary>
    public TrainingSettings MergeTrainingSettings(
        TrainingSettings? defaults,
        TrainingSettings? modelSettings,
        TrainingSettings? cliSettings)
    {
        var merged = new TrainingSettings
        {
            // Leave TimeLimitSeconds unset (null) so an unspecified time flows through as
            // "auto-time" rather than a fixed 300s — the project workflow then honors the
            // documented auto-time default. Downstream resolves null via `?? DefaultTimeLimitSeconds`
            // when auto-time is off. Metric/TestSplit keep concrete defaults (no auto semantics).
            TimeLimitSeconds = null,
            Metric = ConfigDefaults.DefaultMetric,
            TestSplit = ConfigDefaults.DefaultTestSplit
        };

        // Apply defaults
        if (defaults != null)
        {
            ApplyTrainingSettings(merged, defaults);
        }

        // Apply model-specific settings
        if (modelSettings != null)
        {
            ApplyTrainingSettings(merged, modelSettings);
        }

        // Apply CLI settings (highest priority)
        if (cliSettings != null)
        {
            ApplyTrainingSettings(merged, cliSettings);
        }

        return merged;
    }

    private void ApplyTrainingSettings(TrainingSettings target, TrainingSettings source)
    {
        if (source.TimeLimitSeconds.HasValue)
            target.TimeLimitSeconds = source.TimeLimitSeconds;

        if (source.MaxTrials.HasValue)
            target.MaxTrials = source.MaxTrials;

        if (source.Trainers is { Count: > 0 })
            target.Trainers = source.Trainers;

        if (source.Epochs.HasValue)
            target.Epochs = source.Epochs;

        if (!string.IsNullOrWhiteSpace(source.Metric))
            target.Metric = source.Metric;

        if (source.TestSplit.HasValue)
            target.TestSplit = source.TestSplit;
    }
}
