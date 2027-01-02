using System.CommandLine;
using CsvHelper;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop validate - Validate project configuration
/// </summary>
public static class ValidateCommand
{
    // Which metric names are known is MetricNames' knowledge (MLoop.Core.Evaluation), the same
    // authority the optimizer reads. A local allowlist here once accepted spellings the optimizer
    // did not (`rSquared`, `log-loss`, `recall`), so `validate` passed a config that training then
    // silently optimized with the task default.

    private static readonly HashSet<string> ValidColumnTypes = new(StringComparer.OrdinalIgnoreCase)
    {
        "text", "categorical", "numeric", "ignore", MLoop.Core.Training.AnswerShares.TypeName
    };

    public static Command Create()
    {
        var verboseOption = new Option<bool>("--verbose", "-v")
        {
            Description = "Show detailed validation results",
            DefaultValueFactory = _ => false
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit the validation result as JSON to stdout instead of the human report. " +
                          "Progress and narration go to stderr."
        };

        var command = new Command("validate", "Validate project configuration (mloop.yaml)");
        command.Options.Add(verboseOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var verbose = parseResult.GetValue(verboseOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteAsync(verbose, json);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(bool verbose, bool jsonOutput = false)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            var ctx = CommandContext.TryCreate();
            if (ctx == null) return 1;

            var errors = new List<ValidationError>();
            var warnings = new List<ValidationWarning>();

            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule("[bold]MLoop Configuration Validation[/]").LeftJustified());
            AnsiConsole.WriteLine();

            // Check mloop.yaml exists
            var yamlPath = ctx.FileSystem.CombinePath(ctx.ProjectRoot, "mloop.yaml");
            if (!ctx.FileSystem.FileExists(yamlPath))
            {
                errors.Add(new ValidationError("mloop.yaml", "Configuration file not found"));
                DisplayResults(errors, warnings, verbose);
                EmitJson(errors, warnings, jsonOutput);
                return 1;
            }

            if (verbose)
            {
                ValueLine.Write("[grey]Config file: [/]", yamlPath);
                AnsiConsole.WriteLine();
            }

            // Load and validate config
            MLoopConfig config;
            try
            {
                config = await ctx.ConfigLoader.LoadUserConfigAsync(warnUnknownKeys: false);
            }
            catch (Exception ex)
            {
                errors.Add(new ValidationError("mloop.yaml", ex.Message));
                DisplayResults(errors, warnings, verbose);
                EmitJson(errors, warnings, jsonOutput);
                return 1;
            }

            // Keys nothing reads: the file is read leniently, so a misspelled setting is dropped without an error.
            foreach (var unknown in await ctx.ConfigLoader.FindUnknownKeysAsync())
                warnings.Add(new ValidationWarning(unknown.Path, unknown.Describe()));

            // Validate project name
            if (string.IsNullOrWhiteSpace(config.Project))
            {
                warnings.Add(new ValidationWarning("project", "Project name is not specified"));
            }

            ValidateFeatureSelection("features", config.Features, errors);
            foreach (var (path, selection) in (config.Models ?? []).Select(m => ($"models.{m.Key}.features", m.Value?.Features)).Prepend(("features", config.Features)))
                ValidateListFiles(path, selection, ctx.ProjectRoot, errors);
            foreach (var (name, model) in config.Models ?? [])
                ValidateJoinedTables($"models.{name}.prep", model?.Prep, ctx.ProjectRoot, errors);

            // Validate models section
            if (config.Models == null || config.Models.Count == 0)
            {
                errors.Add(new ValidationError("models", "No models defined. At least one model is required."));
            }
            else
            {
                foreach (var (modelName, modelDef) in config.Models)
                {
                    ValidateModel(modelName, modelDef, errors, warnings);
                    // The gate policy's evaluation set is a path: a promotion would refuse every model without it.
                    // An image classifier's set is a folder of pictures, as the gate reads it.
                    if (modelDef.Gate is { HasRules: true, Data: { Length: > 0 } gateData }
                        && !(MLoop.Core.Data.DataLoaderFactory.IsDirectoryBased(modelDef.Task)
                            ? Directory.Exists(ProjectPaths.Resolve(gateData, ctx.ProjectRoot))
                            : MLoop.Core.Data.TabularDataFile.Exists(ProjectPaths.Resolve(gateData, ctx.ProjectRoot))))
                        errors.Add(new ValidationError($"models.{modelName}.gate.data",
                            $"The gate policy's evaluation set was not found: {gateData} — every promotion of this model would be refused"));
                }
            }

            if (config.Retention?.Days is < 1 and var retentionDays)
                errors.Add(new ValidationError("retention.days",
                    $"The retention period must be at least 1 day (got {retentionDays}) — today's logs are always kept"));

            await ValidateScriptsAsync(ctx.ProjectRoot, errors, warnings);

            // Validate data paths and label column
            if (config.Data != null)
            {
                ValidateDataPaths(config.Data, ctx.ProjectRoot, ctx.FileSystem, errors, warnings);

                // Validate label columns exist in training data
                if (!string.IsNullOrWhiteSpace(config.Data.Train) && config.Models != null)
                {
                    var trainPath = ctx.FileSystem.CombinePath(ctx.ProjectRoot, config.Data.Train);
                    if (MLoop.Core.Data.TabularDataFile.Exists(trainPath))
                    {
                        // The header of a workbook or a Parquet file is the table's, not its bytes'.
                        string? table = null;
                        try { table = await MLoop.Core.Data.TabularDataFile.AsCsvAsync(trainPath); }
                        catch (Exception ex)
                        {
                            warnings.Add(new ValidationWarning("data.train", $"Training data could not be read as a table: {ex.Message}"));
                        }

                        if (table is not null)
                        {
                            ValidateLabelColumnsInCsv(table, config.Models, errors, warnings);
                            ValidateSeriesOrder(table, config.Models, errors, warnings);
                        }
                    }
                }
            }

            // Display results
            DisplayResults(errors, warnings, verbose);

            // Return appropriate exit code
            if (errors.Count > 0)
            {
                ErrorConsole.Error($"Validation failed: {errors.Count} error(s) above — fix them and run mloop validate again.");
                EmitJson(errors, warnings, jsonOutput);
                return 1;
            }

            if (warnings.Count > 0)
            {
                AnsiConsole.MarkupLine("[yellow]Validation passed with warnings.[/]");
                EmitJson(errors, warnings, jsonOutput);
                return 0;
            }

            AnsiConsole.MarkupLine("[green]Validation successful![/] Configuration is valid.");
            EmitJson(errors, warnings, jsonOutput);
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "validate");
            return 1;
        }
    }

    /// <summary>
    /// The <c>--json</c> counterpart to <see cref="DisplayResults"/> — same data, machine shape.
    /// No-op when <paramref name="jsonOutput"/> is false so every exit point can call it
    /// unconditionally rather than repeating the branch.
    /// </summary>
    private static void EmitJson(List<ValidationError> errors, List<ValidationWarning> warnings, bool jsonOutput)
    {
        if (!jsonOutput)
            return;

        var payload = new
        {
            Valid = errors.Count == 0,
            Errors = errors.Select(e => new { e.Path, e.Message }),
            // The findings of this validation, then what loading the configuration warned of (the old format).
            Warnings = warnings.Select(w => new { w.Path, w.Message })
                .Concat((JsonOutputScope.Warnings ?? []).Select(w => new { Path = "mloop.yaml", Message = w }))
        };
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(payload, new System.Text.Json.JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase
        }));
    }

    internal static void ValidateModel(
        string modelName,
        ModelDefinition model,
        List<ValidationError> errors,
        List<ValidationWarning> warnings)
    {
        var prefix = $"models.{modelName}";

        // Validate model name
        if (string.IsNullOrWhiteSpace(modelName))
        {
            errors.Add(new ValidationError(prefix, "Model name cannot be empty"));
            return;
        }

        // The message names the rule that was actually broken — a generic sentence cannot explain
        // why a well-formed name like `staging` was refused.
        var violation = MLoop.Core.Storage.ModelName.DescribeViolation(modelName);
        if (violation is not null)
        {
            errors.Add(new ValidationError(prefix, violation));
        }

        // Validate task type
        if (string.IsNullOrWhiteSpace(model.Task))
        {
            errors.Add(new ValidationError($"{prefix}.task", "Task type is required"));
        }
        else if (!TaskTypes.IsValid(model.Task))
        {
            errors.Add(new ValidationError($"{prefix}.task",
                $"Invalid task type '{model.Task}'. Valid values: {TaskTypes.Listed}"));
        }

        // Validate label — only for supervised tasks. The unsupervised tasks (anomaly-detection /
        // clustering / time-series-anomaly) are label-optional: merge/train/init/CsvDataLoader all
        // accept a missing label (a dummy is loaded), so requiring one here contradicted train.
        if (TrainingRunner.LabelColumnMustBeNamed(model.Task) && string.IsNullOrWhiteSpace(model.Label))
        {
            errors.Add(new ValidationError($"{prefix}.label", "Label column is required"));
        }

        // Validate task-specific required fields. These are mandatory at train time (TrainingRunner
        // throws without them), so validate must catch their absence rather than let `mloop train`
        // fail later — the same validate↔train parity restored. `init` writes defaults for
        // each (horizon: 10, group_column, user_column/item_column), so a fresh project still passes.
        var taskName = model.Task?.Trim() ?? "";
        if (MLoop.Ops.Configuration.ModelTrainingConfig.EnsembleConflict(model) is { } ensembleProblem)
            errors.Add(new ValidationError($"{prefix}.ensemble", ensembleProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.RefitFullConflict(model) is { } refitProblem)
            errors.Add(new ValidationError($"{prefix}.refit_full", refitProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.AnomalyThresholdConflict(model) is { } thresholdProblem)
            errors.Add(new ValidationError($"{prefix}.anomaly_threshold", thresholdProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.ContaminationConflict(model) is { } contaminationProblem)
            errors.Add(new ValidationError($"{prefix}.contamination", contaminationProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.SplitGroupConflict(model) is { } splitGroupProblem)
            errors.Add(new ValidationError($"{prefix}.split_group", splitGroupProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.PresentRuleConflict(model) is { } presentRuleProblem)
            errors.Add(new ValidationError($"{prefix}.present_rule", presentRuleProblem));

        if (MLoop.Ops.Configuration.ModelTrainingConfig.EventConflict(model) is { } eventProblem)
            errors.Add(new ValidationError($"{prefix}.event", eventProblem));

        if (MLoop.Ops.Configuration.ModelTrainingConfig.SplitTimeConflict(model) is { } splitTimeProblem)
            errors.Add(new ValidationError($"{prefix}.split_time", splitTimeProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.PanelConflict(model) is { } panelProblem)
            errors.Add(new ValidationError($"{prefix}.panel", panelProblem));
        if (MLoop.Ops.Configuration.ModelTrainingConfig.LabelTransformConflict(model) is { } labelTransformProblem)
            errors.Add(new ValidationError($"{prefix}.label_transform", labelTransformProblem));
        if (taskName.Equals("forecasting", StringComparison.OrdinalIgnoreCase) && (model.Horizon ?? 0) <= 0)
        {
            errors.Add(new ValidationError($"{prefix}.horizon",
                "Horizon (number of future steps) is required for the forecasting task and must be > 0"));
        }
        if (taskName.Equals("ranking", StringComparison.OrdinalIgnoreCase) && string.IsNullOrWhiteSpace(model.GroupColumn))
        {
            errors.Add(new ValidationError($"{prefix}.group_column",
                "Group column is required for the ranking task"));
        }
        if (taskName.Equals("recommendation", StringComparison.OrdinalIgnoreCase))
        {
            if (string.IsNullOrWhiteSpace(model.UserColumn))
                errors.Add(new ValidationError($"{prefix}.user_column",
                    "User column is required for the recommendation task"));
            if (string.IsNullOrWhiteSpace(model.ItemColumn))
                errors.Add(new ValidationError($"{prefix}.item_column",
                    "Item column is required for the recommendation task"));
        }

        // Validate training settings
        if (model.Training != null)
        {
            ValidateTrainingSettings($"{prefix}.training", model.Training, model.Task, errors, warnings);
        }

        // Validate prep steps
        if (model.Prep is { Count: > 0 })
        {
            ValidatePrepSteps($"{prefix}.prep", model.Prep, model.Task ?? "", errors, warnings, model.Label);
        }

        if (model.Gate is { } gate)
            ValidateGatePolicy($"{prefix}.gate", gate, model.Task, errors, warnings);

        ValidateFeatureSelection($"{prefix}.features", model.Features, errors);

        // Validate column overrides
        if (model.Columns is { Count: > 0 })
        {
            foreach (var (colName, colOverride) in model.Columns)
            {
                var colPrefix = $"{prefix}.columns.{colName}";
                if (string.IsNullOrWhiteSpace(colOverride.Type))
                {
                    errors.Add(new ValidationError(colPrefix, "Column type is required"));
                }
                else if (!ValidColumnTypes.Contains(colOverride.Type))
                {
                    errors.Add(new ValidationError($"{colPrefix}.type",
                        $"Invalid column type '{colOverride.Type}'. Valid values: {string.Join(", ", ValidColumnTypes)}"));
                }
                if (!string.IsNullOrWhiteSpace(colOverride.Encoder))
                {
                    if (!string.Equals(colOverride.Type?.Trim(), "text", StringComparison.OrdinalIgnoreCase))
                        errors.Add(new ValidationError($"{colPrefix}.encoder", "A text encoder reads a text column: set type: text"));
                    if (MLoop.Core.Models.TextEncodings.Unsupported(model.Task ?? "") is { } unsupported)
                        errors.Add(new ValidationError($"{colPrefix}.encoder", unsupported));
                }
            }

            // Warn if label column has an override
            if (!string.IsNullOrEmpty(model.Label) && model.Columns.ContainsKey(model.Label))
            {
                warnings.Add(new ValidationWarning($"{prefix}.columns.{model.Label}",
                    "Overriding the label column type may cause unexpected behavior"));
            }
        }
    }

    internal static void ValidateFeatureSelection(string prefix, MLoop.Core.Models.FeatureSelection? features, List<ValidationError> errors)
    {
        foreach (var (key, entries) in new[] { ("drop", features?.Drop), ("keep", features?.Keep) })
        {
            if (entries?.Any(string.IsNullOrWhiteSpace) == true)
                errors.Add(new ValidationError($"{prefix}.{key}", "An entry is a column's name, a pattern or @file; one is empty"));
        }
    }

    private static void ValidateJoinedTables(string prefix, List<PrepStep>? steps, string projectRoot, List<ValidationError> errors)
    {
        JoinedTable.Locate(steps, projectRoot);
        for (var i = 0; i < (steps?.Count ?? 0); i++)
        {
            if (JoinedTable.LocationProblem(steps![i]) is { } problem)
                errors.Add(new ValidationError($"{prefix}[{i}].file", problem));
        }
    }

    private static void ValidateListFiles(
        string prefix, MLoop.Core.Models.FeatureSelection? features, string projectRoot, List<ValidationError> errors)
    {
        foreach (var entry in (features?.Drop ?? []).Concat(features?.Keep ?? []).Where(entry => !string.IsNullOrWhiteSpace(entry)))
        {
            if (MLoop.Core.Models.FeatureSelection.ListFile(entry.Trim(), projectRoot) is { } file && !File.Exists(file))
                errors.Add(new ValidationError(prefix, $"The list of columns '{entry}' is not there; it is looked for from the folder of mloop.yaml"));
        }
    }

    internal static void ValidateTrainingSettings(
        string prefix,
        TrainingSettings training,
        string? task,
        List<ValidationError> errors,
        List<ValidationWarning> warnings)
    {
        // Validate the trial limit: one trial at least, and only for a task that searches
        if (training.MaxTrials.HasValue)
        {
            if (training.MaxTrials.Value < 1)
            {
                errors.Add(new ValidationError($"{prefix}.max_trials",
                    "Max trials must be 1 or more; leave it unset for the time limit alone"));
            }
            else if (MLoop.Core.Training.TrainingRunner.TimeBudgetUnused(task) is { } why)
            {
                errors.Add(new ValidationError($"{prefix}.max_trials",
                    $"Task '{task}' {why}, so it has no trials to count; remove max_trials"));
            }
        }

        // Validate the trainers named: the task's own, and only for a task that searches
        if (ModelTrainingConfig.TrainersConflict(new ModelDefinition { Task = task ?? "", Label = "", Training = training }) is { } trainersConflict)
            errors.Add(new ValidationError($"{prefix}.trainers", trainersConflict));

        // Validate the epoch count: one epoch at least, and only for a task that trains by epochs
        if (training.Epochs.HasValue)
        {
            if (training.Epochs.Value < 1)
            {
                errors.Add(new ValidationError($"{prefix}.epochs",
                    "Epochs must be 1 or more; leave it unset for the default"));
            }
            else if (MLoop.Core.Training.TrainingRunner.EpochsUnused(task) is { } why)
            {
                errors.Add(new ValidationError($"{prefix}.epochs",
                    $"Task '{task}' {why}, so it has no epoch count to set; remove epochs"));
            }
        }

        // Validate time limit
        if (training.TimeLimitSeconds.HasValue)
        {
            if (training.TimeLimitSeconds.Value <= 0)
            {
                errors.Add(new ValidationError($"{prefix}.time_limit_seconds",
                    "Time limit must be greater than 0"));
            }
            else if (training.TimeLimitSeconds.Value < 30)
            {
                warnings.Add(new ValidationWarning($"{prefix}.time_limit_seconds",
                    "Time limit less than 30 seconds may not produce good results"));
            }
            else if (training.TimeLimitSeconds.Value > 3600)
            {
                warnings.Add(new ValidationWarning($"{prefix}.time_limit_seconds",
                    "Time limit over 1 hour may be unnecessarily long for most datasets"));
            }
        }

        // Validate metric — the same refusal `mloop train` makes, so validate never passes a config
        // that training then rejects.
        var metricRejection = MetricNames.Rejection(task, training.Metric);
        if (metricRejection != null)
            errors.Add(new ValidationError($"{prefix}.metric", metricRejection));

        // Validate test split
        if (training.TestSplit.HasValue)
        {
            if (training.TestSplit.Value <= 0 || training.TestSplit.Value >= 1)
            {
                errors.Add(new ValidationError($"{prefix}.test_split",
                    "Test split must be between 0 and 1 (exclusive)"));
            }
            else if (TrainingRunner.IsTimeSeriesTask(task))
            {
                // Time-series tasks (forecasting / time-series-anomaly) ignore test_split: a random
                // split would break temporal order, so training feeds the full series and holds out
                // the last `horizon` rows internally. Surface the silent no-op rather than let the
                // value look effective (the heuristic <0.1 / >0.5 warnings below don't apply).
                warnings.Add(new ValidationWarning($"{prefix}.test_split",
                    "test_split is ignored for forecasting / time-series-anomaly tasks — they hold out "
                    + "the last 'horizon' rows (temporal split) instead, so this value has no effect"));
            }
            else if (training.TestSplit.Value < 0.1)
            {
                warnings.Add(new ValidationWarning($"{prefix}.test_split",
                    "Test split less than 0.1 may not provide reliable evaluation"));
            }
            else if (training.TestSplit.Value > 0.5)
            {
                warnings.Add(new ValidationWarning($"{prefix}.test_split",
                    "Test split greater than 0.5 leaves less data for training"));
            }
        }
    }

    private static void ValidateDataPaths(
        DataSettings data,
        string projectRoot,
        IFileSystemManager fileSystem,
        List<ValidationError> errors,
        List<ValidationWarning> warnings)
    {
        if (!string.IsNullOrWhiteSpace(data.Train))
        {
            var trainPath = fileSystem.CombinePath(projectRoot, data.Train);
            if (!fileSystem.FileExists(trainPath))
            {
                warnings.Add(new ValidationWarning("data.train",
                    $"Training data file not found: {data.Train}"));
            }
        }

        if (!string.IsNullOrWhiteSpace(data.Test))
        {
            var testPath = fileSystem.CombinePath(projectRoot, data.Test);
            if (!fileSystem.FileExists(testPath))
            {
                warnings.Add(new ValidationWarning("data.test",
                    $"Test data file not found: {data.Test}"));
            }
        }

        if (!string.IsNullOrWhiteSpace(data.Predict))
        {
            var predictPath = fileSystem.CombinePath(projectRoot, data.Predict);
            if (!fileSystem.FileExists(predictPath))
            {
                warnings.Add(new ValidationWarning("data.predict",
                    $"Prediction data file not found: {data.Predict}"));
            }
        }
    }

    /// <summary>
    /// prep 선언에서 평가 누수가 남는 변환을 찾아 경고 문구를 반환한다. train-time
    /// <see cref="Core.Preprocessing.PrepRouter.Route"/>와 동일한 task 인지 분기를 미러링한다(DRY):
    /// (1) median/rolling/resample(<see cref="PrepCategory.UnsupportedLeakageWarn"/>)는 task 무관 항상 누수,
    /// (2) normalize/scale/fill-mean(<see cref="PrepCategory.PreFeaturizer"/>)는 task가 preFeaturizer를
    /// 지원할 때만(binary/multiclass/regression) fold-내 fit으로 안전하고, 그 외 task(clustering/anomaly/
    /// ranking/recommendation)에선 CSV 단계 전역 적용돼 누수한다. 후자가 task-agnostic 검사가 놓치던 갭(T-B).
    /// 경고 문구는 <see cref="PrepStepClassifier"/> 공유(PrepRouter와 동일).
    /// </summary>
    internal static List<string> InspectPrepLeakage(List<PrepStep> prep, string task)
    {
        var supportsPreFeaturizer = TrainingRunner.SupportsPreFeaturizer(task);
        return [.. Enumerable.Range(0, prep.Count)
            .Select(i => PrepStepClassifier.LeakageWarning(prep, i, supportsPreFeaturizer)).OfType<string>()];
    }

    /// <summary>
    /// Informational model-class notes for PreFeaturizer-category steps (normalize/scale/fill-mean).
    /// D-P2c: MLoop's AutoML auto-selects the trainer, so "trees don't need scaling" cannot be a
    /// hard gate — the trainer class is unknown until train. This surfaces context, not a block.
    /// Leakage is reported separately by InspectPrepLeakage (no duplication here).
    /// </summary>
    internal static List<string> PrepPolicyNotes(List<PrepStep> prep, string task)
    {
        // Notes describe AutoML trainer-selection context, which only applies when the step
        // is fold-internal. On tasks that don't support the preFeaturizer the step is CSV-baked
        // and already flagged by InspectPrepLeakage — a trainer-context note there would contradict it.
        if (!TrainingRunner.SupportsPreFeaturizer(task))
            return [];

        var notes = new List<string>();
        foreach (var (i, step) in prep.Index())
        {
            if (PrepStepClassifier.IsFittedInTraining(prep, i, supportsPreFeaturizer: true))
            {
                notes.Add($"prep '{step.Type}'({step.Method}): AutoML picks the trainer — this matters when it picks a " +
                          "linear or distance-based one (e.g. SDCA, L-BFGS) and little for a tree. Context, not a prohibition.");
            }
        }
        return notes;
    }

    internal static void ValidatePrepSteps(
        string prefix,
        List<PrepStep> steps,
        string task,
        List<ValidationError> errors,
        List<ValidationWarning> warnings,
        string? label = null)
    {
        for (int i = 0; i < steps.Count; i++)
        {
            var step = steps[i];
            var stepPrefix = $"{prefix}[{i}]";

            // Validate step type
            if (PrepStepRules.Canonical(step.Type) is null)
            {
                errors.Add(new ValidationError($"{stepPrefix}.type", PrepStepRules.UnknownType(step.Type)));
                continue;
            }

            foreach (var problem in PrepStepRules.Problems(step))
                errors.Add(new ValidationError(stepPrefix, problem));
            if (PrepStepRules.LabelProblem(step, label) is { } labelProblem)
                errors.Add(new ValidationError(stepPrefix, labelProblem));
        }

        if (PrepStepRules.LabelProblem(steps, label) is { } madeOfTheLabel)
            errors.Add(new ValidationError(prefix, madeOfTheLabel));

        // Emit task-aware leakage warnings (always-leaky steps + PreFeaturizer steps on tasks
        // that ignore the preFeaturizer, mirroring train-time PrepRouter routing).
        foreach (var w in InspectPrepLeakage(steps, task))
            warnings.Add(new ValidationWarning(prefix, w));

        // D-P2c: informational model-class context (not a gate).
        // No dedicated info channel exists (only ValidationError / ValidationWarning); using [info]
        // prefix in the warnings list so the output displays alongside leakage warnings without
        // polluting error counts. A future refactor could extract a ValidationInfo type.
        foreach (var note in PrepPolicyNotes(steps, task))
            warnings.Add(new ValidationWarning(prefix, "[info] " + note));
    }

    private static void ValidateLabelColumnsInCsv(
        string csvPath,
        Dictionary<string, ModelDefinition> models,
        List<ValidationError> errors,
        List<ValidationWarning> warnings)
    {
        try
        {
            using var reader = EncodingDetector.OpenReader(csvPath);
            using var csv = CsvReader.Create(reader, CsvDialect.Reader());
            csv.ReadHeader();
            string[] headers = [.. csv.Headers];

            if (headers.Length == 0)
            {
                warnings.Add(new ValidationWarning("data.train", "Training CSV has no header row"));
                return;
            }

            var headerSet = new HashSet<string>(headers, StringComparer.OrdinalIgnoreCase);

            foreach (var (modelName, modelDef) in models)
            {
                if (!string.IsNullOrWhiteSpace(modelDef.Label) && !headerSet.Contains(modelDef.Label))
                {
                    errors.Add(new ValidationError($"models.{modelName}.label",
                        $"Label column '{modelDef.Label}' not found in training CSV. Available columns: {string.Join(", ", headers.Take(10))}{(headers.Length > 10 ? "..." : "")}"));
                }
            }
        }
        catch (Exception ex)
        {
            warnings.Add(new ValidationWarning("data.train",
                $"Could not read training CSV headers: {ex.Message}"));
        }
    }

    /// <summary>
    /// Says what the dates of the training file say about the order of a time-series model's rows, as <c>train</c> does. A model with prep
    /// steps is left to <c>train</c>: the steps may drop or gather rows, and it is their result that has to be in order.
    /// </summary>
    internal static void ValidateSeriesOrder(
        string csvPath, Dictionary<string, ModelDefinition> models, List<ValidationError> errors, List<ValidationWarning> warnings)
    {
        foreach (var (modelName, model) in models.Where(m => m.Value.Prep is not { Count: > 0 }))
        {
            try
            {
                var (refusal, doubts) = MLoop.Ops.ML.TrainingInput.SeriesOrderOf(csvPath, model);
                if (refusal is not null)
                    errors.Add(new ValidationError("data.train", $"Model '{modelName}': {refusal.Message} {refusal.Hint}"));
                warnings.AddRange(doubts.Select(doubt => new ValidationWarning("data.train", $"Model '{modelName}': {doubt}")));
            }
            catch (Exception ex) when (ex is IOException or CsvHelper.CsvFormatException or CsvHelper.CsvValidationException)
            {
                warnings.Add(new ValidationWarning("data.train", $"Could not read the order of the training rows: {ex.Message}"));
            }
        }
    }

    // Was a second, laxer rule than the one init and the resolver enforce — it accepted uppercase,
    // underscores and every reserved word, so `validate` passed configurations that `train` then
    // refused. The rule lives in MLoop.Core.Storage.ModelName now.
    internal static bool IsValidModelName(string name) => MLoop.Core.Storage.ModelName.IsValid(name);

    private static void DisplayResults(
        List<ValidationError> errors,
        List<ValidationWarning> warnings,
        bool verbose)
    {
        if (errors.Count > 0)
        {
            AnsiConsole.MarkupLine($"[red bold]Errors ({errors.Count}):[/]");
            foreach (var error in errors)
            {
                // A finding's path and message are data, not markup — and both routinely contain
                // brackets: an indexed path reads "models.default.prep[0]", and a note is prefixed
                // with a literal "[info] ". Interpolated raw, Spectre parses those as style tags and
                // throws, so the command whose whole job is to list configuration problems died while
                // listing them instead.
                AnsiConsole.MarkupLine(
                    $"  [red]✗[/] [cyan]{Markup.Escape(error.Path)}[/]: {Markup.Escape(error.Message)}");
            }
            AnsiConsole.WriteLine();
        }

        if (warnings.Count > 0)
        {
            AnsiConsole.MarkupLine($"[yellow bold]Warnings ({warnings.Count}):[/]");
            foreach (var warning in warnings)
            {
                AnsiConsole.MarkupLine(
                    $"  [yellow]⚠[/] [cyan]{Markup.Escape(warning.Path)}[/]: {Markup.Escape(warning.Message)}");
            }
            AnsiConsole.WriteLine();
        }

        if (verbose && errors.Count == 0 && warnings.Count == 0)
        {
            AnsiConsole.MarkupLine("[grey]No issues found.[/]");
            AnsiConsole.WriteLine();
        }

        // Summary
        var table = new Table()
            .Border(TableBorder.Rounded)
            .BorderColor(Color.Grey)
            .AddColumn("Check")
            .AddColumn("Status");

        table.AddRow("Config file exists", "[green]✓[/]");
        table.AddRow("YAML syntax valid", errors.Any(e => e.Path == "mloop.yaml") ? "[red]✗[/]" : "[green]✓[/]");
        table.AddRow("Models defined", errors.Any(e => e.Path == "models") ? "[red]✗[/]" : "[green]✓[/]");
        table.AddRow("Task types valid", errors.Any(e => e.Path.Contains(".task")) ? "[red]✗[/]" : "[green]✓[/]");
        table.AddRow("Labels specified", errors.Any(e => e.Path.Contains(".label")) ? "[red]✗[/]" : "[green]✓[/]");
        table.AddRow("Training settings", errors.Any(e => e.Path.Contains(".training")) ? "[red]✗[/]" :
            warnings.Any(w => w.Path.Contains(".training")) ? "[yellow]⚠[/]" : "[green]✓[/]");
        table.AddRow("Data paths", warnings.Any(w => w.Path.StartsWith("data.", StringComparison.Ordinal)) ? "[yellow]⚠[/]" : "[green]✓[/]");
        table.AddRow("Prep steps", errors.Any(e => e.Path.Contains(".prep")) ? "[red]✗[/]" :
            warnings.Any(w => w.Path.Contains(".prep")) ? "[yellow]⚠[/]" : "[green]✓[/]");

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    /// <summary>The structure of a model's <c>gate:</c> policy; its evaluation set's path is checked with the project root.</summary>
    internal static void ValidateGatePolicy(
        string prefix, GatePolicy gate, string? task, List<ValidationError> errors, List<ValidationWarning> warnings)
    {
        if (!gate.HasRules)
        {
            warnings.Add(new ValidationWarning(prefix, "The gate policy has no rule (better_than_production or limits) — it changes nothing"));
            return;
        }
        if (gate.NoWorseThanProduction is true)
            errors.Add(new ValidationError($"{prefix}.no_worse_than_production", $"{GatePolicy.RenamedRule}. Until then every promotion is refused"));
        if (string.IsNullOrWhiteSpace(gate.Data))
            errors.Add(new ValidationError($"{prefix}.data", "The gate policy has rules but no evaluation set to judge them on"));
        if (gate.Limits is { Count: > 0 } limits)
        {
            if (!MLoop.Core.Evaluation.ConfusionCounts.Applies(task))
                errors.Add(new ValidationError($"{prefix}.limits", $"Class limits apply to a model that answers with a class (binary, multiclass, text or image classification), not '{task}'"));
            for (var i = 0; i < limits.Count; i++)
            {
                var l = limits[i];
                if (l.Actual.Count == 0 || l.Predicted.Count == 0)
                    errors.Add(new ValidationError($"{prefix}.limits[{i}]", "A limit names both 'actual' and 'predicted' classes"));
                if (l.Max is not { } max)
                    errors.Add(new ValidationError($"{prefix}.limits[{i}].max", "A limit names the largest share allowed in 'max' (0 to 1); without it the limit cannot be judged and every promotion is refused"));
                else if (max is < 0 or > 1 || double.IsNaN(max))
                    errors.Add(new ValidationError($"{prefix}.limits[{i}].max", $"'max' is a share from 0 to 1, not {max}"));
            }
        }
        if (!string.IsNullOrWhiteSpace(gate.SliceBy) && gate.Limits is not { Count: > 0 })
            warnings.Add(new ValidationWarning($"{prefix}.slice_by", "slice_by applies the class limits per slice, and there are none"));
    }

    /// <summary>
    /// The project's scripts compile and implement what their folder runs: hooks in each stage folder,
    /// metric scripts, preprocessing scripts. A script that does not is an error — training would otherwise
    /// warn and go on without it — and a hook outside every stage folder, which nothing runs, a warning.
    /// The scripts are compiled into the project's script cache, so training starts from them.
    /// </summary>
    internal static async Task ValidateScriptsAsync(string projectRoot, List<ValidationError> errors, List<ValidationWarning> warnings)
    {
        var scripts = Path.Combine(projectRoot, ".mloop", "scripts");
        if (!Directory.Exists(scripts))
            return;

        var hooks = new MLoop.Core.Hooks.HookEngine(projectRoot, new NoticeLogger());
        foreach (var unplaced in hooks.UnplacedHooks())
            warnings.Add(new ValidationWarning(ScriptPath(Path.Combine(scripts, "hooks", unplaced)),
                "In .mloop/scripts/hooks/ itself, so it runs at no stage — move it into the folder of its stage (pre-train/, post-train/, …)"));

        foreach (var stage in Enum.GetValues<MLoop.Extensibility.Hooks.HookType>())
            await CheckAsync<MLoop.Extensibility.Hooks.IMLoopHook>(hooks.GetHookDirectory(stage), "IMLoopHook");
        await CheckAsync<MLoop.Extensibility.Metrics.IMLoopMetric>(Path.Combine(scripts, "metrics"), "IMLoopMetric");
        await CheckAsync<MLoop.Extensibility.Preprocessing.IPreprocessingScript>(Path.Combine(scripts, "preprocess"), "IPreprocessingScript");

        // Pattern detectors fed `mloop preprocess --incremental`, which was removed: its rules were never applied.
        var detectors = Path.Combine(scripts, "detectors");
        if (Directory.Exists(detectors) && Directory.EnumerateFiles(detectors, "*.cs").Any())
            warnings.Add(new ValidationWarning(ScriptPath(detectors),
                "Pattern detectors are no longer read — rule discovery (`preprocess --incremental`) was removed. Transform the data " +
                "with a script in .mloop/scripts/preprocess/ or declare steps with `mloop prep plan`"));

        string ScriptPath(string file) => Path.GetRelativePath(projectRoot, file).Replace(Path.DirectorySeparatorChar, '/');

        async Task CheckAsync<T>(string folder, string contract) where T : class
        {
            if (!Directory.Exists(folder))
                return;
            foreach (var file in Directory.GetFiles(folder, "*.cs", SearchOption.TopDirectoryOnly).Order(StringComparer.Ordinal))
            {
                var said = new List<string>();
                var loader = new MLoop.Core.Scripting.ScriptLoader(MLoop.Core.Scripting.ScriptLoader.CacheDirectoryFor(projectRoot), said.Add);
                if ((await loader.LoadScriptAsync<T>(file)).Count > 0)
                    continue;
                errors.Add(new ValidationError(ScriptPath(file), said.Count > 0
                    ? string.Join(" ", said.Select(line => line.Replace($"❌ Failed to load script {file}: ", "").Trim()))
                    : $"Compiles, but has no public class implementing {contract} — nothing in it would run"));
            }
        }
    }

    internal record ValidationError(string Path, string Message);
    internal record ValidationWarning(string Path, string Message);
}
