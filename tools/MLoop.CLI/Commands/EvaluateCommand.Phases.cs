using System.CommandLine;
using System.Globalization;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

// The phases of `mloop evaluate`, in the order ExecuteAsync runs them. Each shows its own error and
// returns null or an exit code, so ExecuteAsync reads as the sequence.
public static partial class EvaluateCommand
{
    /// <summary>The model an evaluation runs on; <see cref="ExitCode"/> is set when the command ends there (skipped, or an error already shown).</summary>
    private sealed record ModelResolution(string ModelPath, string ExperimentId, ExperimentData? Experiment, int? ExitCode)
    {
        public static ModelResolution Exit(int code) => new("", "", null, code);
    }

    /// <summary>The model named by the experiment id, or production — with its experiment record.</summary>
    private static async Task<ModelResolution> ResolveModelAsync(
        string? experimentId, string resolvedModelName, bool jsonOutput,
        FileSystemManager fileSystem, ExperimentStore experimentStore, ModelRegistry modelRegistry)
    {
        string resolvedModelPath;
        string resolvedExperimentId;
        ExperimentData? experimentData = null;

        if (string.IsNullOrEmpty(experimentId))
        {
            // Use production model for the specified model name
            var productionModel = await modelRegistry.GetProductionAsync(resolvedModelName, CancellationToken.None);

            if (productionModel == null)
            {
                AnsiConsole.MarkupLine($"[yellow]>[/] No production model found for '[cyan]{resolvedModelName}[/]'. Skipping evaluation.");
                AnsiConsole.MarkupLine($"[grey]Tip:[/] Train and promote a model first: [blue]mloop train --name {resolvedModelName}[/]");

                // Skipping is a reported outcome, not a failure — the exit code stays 0 — but it is
                // still an exit, so a --json consumer gets the same document shape with nothing
                // measured rather than an empty stdout it cannot parse. The document has to say
                // that it skipped: parseable is not the same as informative, and "no production
                // model" and "evaluated, metrics unavailable" are different answers.
                if (jsonOutput)
                    EmitJson(resolvedModelName, null, null, null, null, null,
                        skipped: "no-production-model");
                return ModelResolution.Exit(0);
            }

            resolvedExperimentId = productionModel.ExperimentId;
            resolvedModelPath = fileSystem.CombinePath(productionModel.ModelPath, ExperimentLayout.ModelFileName);
            experimentData = await experimentStore.LoadAsync(resolvedModelName, resolvedExperimentId, CancellationToken.None);

            AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
            AnsiConsole.MarkupLine($"[green]>[/] Using production model: [cyan]{resolvedExperimentId}[/]");
        }
        else
        {
            // Use specified experiment
            resolvedExperimentId = experimentId;

            var (candidatePath, refusal) = ExperimentModels.Find(experimentStore, resolvedModelName, resolvedExperimentId);
            if (candidatePath is null)
            {
                ErrorConsole.Error(
                    Markup.Escape(refusal!),
                    $"Run [blue]mloop list --name {resolvedModelName}[/] to see all experiments.");
                return ModelResolution.Exit(1);
            }

            experimentData = await experimentStore.LoadAsync(resolvedModelName, resolvedExperimentId, CancellationToken.None);
            resolvedModelPath = candidatePath;

            AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
            AnsiConsole.MarkupLine($"[green]>[/] Using experiment: [cyan]{resolvedExperimentId}[/]");
        }

        if (!File.Exists(resolvedModelPath))
        {
            ErrorConsole.Error(Markup.Escape(ExperimentModels.NoTrainedModel(resolvedExperimentId ?? "production")));
            return ModelResolution.Exit(1);
        }

        return new ModelResolution(resolvedModelPath, resolvedExperimentId, experimentData, null);
    }

    /// <summary>The test data: the argument, or the project's test set; a directory for directory-based tasks. Null after an error was shown.</summary>
    private static string? ResolveTestData(
        string? testDataFile, ExperimentData? experimentData, string projectRoot, FileSystemManager fileSystem, MLoopConfig? userConfig)
    {
        bool isDirectoryBased = DataLoaderFactory.IsDirectoryBased(experimentData?.Task);

        // Resolve test data path (a CSV file, or an image directory for directory-based tasks)
        string resolvedTestDataFile;

        if (string.IsNullOrEmpty(testDataFile))
        {
            if (isDirectoryBased)
            {
                var dir = DatasetDiscovery.FindDirectoryDataset(projectRoot, experimentData?.Task);
                if (dir == null)
                {
                    ErrorConsole.Error(
                        "No test data specified and no image dataset found (datasets/images, datasets/coco, datasets/yolo, or datasets/).",
                        "Pass a directory: mloop evaluate <experiment-id> <dir>");
                    return null;
                }
                resolvedTestDataFile = dir;
                ValueLine.Write("[green]>[/] Auto-detected: ", Path.GetRelativePath(projectRoot, resolvedTestDataFile));
            }
            else
            {
                // data.test of mloop.yaml, else datasets/test.csv
                var found = ProjectDataFiles.Resolve(DatasetRole.Test, userConfig, projectRoot, new DatasetDiscovery(fileSystem));

                if (found.Path == null)
                {
                    ErrorConsole.Error(
                        Markup.Escape(found.NotFoundMessage(DatasetRole.Test, "test data")),
                        "Create datasets/test.csv, set data.test in mloop.yaml, or specify a file: mloop evaluate <experiment-id> <test-file>");
                    return null;
                }

                resolvedTestDataFile = found.Path;
                ValueLine.Write("[green]>[/] Auto-detected: ", Path.GetRelativePath(projectRoot, resolvedTestDataFile));
            }
        }
        else
        {
            // GetFullPath normalizes separators and dot segments: the resolved path is echoed
            // to the user and into --json, where `…\demo\datasets/train.csv` read as two paths.
            resolvedTestDataFile = ProjectPaths.Resolve(testDataFile, projectRoot);

            // Directory-based tasks accept a directory (or a direct COCO .json); CSV tasks need a file.
            bool exists = isDirectoryBased
                ? (Directory.Exists(resolvedTestDataFile) || File.Exists(resolvedTestDataFile))
                : TabularDataFile.Exists(resolvedTestDataFile);
            if (!exists)
            {
                ErrorConsole.Error($"Test data not found: {resolvedTestDataFile}", ErrorConsole.PathNotFoundTip(projectRoot));
                return null;
            }

            ValueLine.Write("[green]>[/] Using test data: ", Path.GetRelativePath(projectRoot, resolvedTestDataFile));
        }

        AnsiConsole.WriteLine();
        return resolvedTestDataFile;
    }

    /// <summary>
    /// <paramref name="file"/> as a command run from <paramref name="projectRoot"/> names it: relative when it is in the project (spelled
    /// either way — a temporary folder reached through a link is the same place), the full path otherwise.
    /// </summary>
    internal static string ShownFromProjectRoot(string file, string projectRoot)
    {
        var full = Path.GetFullPath(file);
        if (ProjectPaths.IsWithin(full, projectRoot))
            return Path.GetRelativePath(projectRoot, full);
        if (ProjectPaths.IsWithinReal(full, projectRoot))
            return Path.GetRelativePath(ProjectPaths.RealPath(projectRoot), ProjectPaths.RealPath(full));
        return full;
    }

    /// <summary>
    /// A table test set read as a CSV and checked against the schema the model was trained on (a directory of images
    /// is not). Returns the file to read — null after an error was shown.
    /// </summary>
    private static async Task<string?> ValidateTestDataAsync(
        string resolvedTestDataFile, string? records, ExperimentData experimentData, string resolvedModelName,
        string resolvedExperimentId, FileSystemManager fileSystem, ProjectDiscovery projectDiscovery)
    {
        // Before the file becomes a CSV copy: the experiment fingerprinted the file the user gave.
        if (await ModelComparison.TrainingDataWarningAsync(experimentData!, resolvedTestDataFile) is { } leak)
            WarningConsole.Warn(Markup.Escape(leak));

        // As the user names it from the project root, so the suggested `mloop predict` finds it (a bare file name did not, for a file
        // under datasets/).
        var shownAs = ShownFromProjectRoot(resolvedTestDataFile, projectDiscovery.FindRoot());
        // A data file in another format (Parquet, Excel, JSON, TSV) is read as a table from here on.
        resolvedTestDataFile = await ScoringTable.OpenAsync(resolvedTestDataFile, experimentData.Task, WarningConsole.WarnText, records);

        var validator = new SchemaValidator(fileSystem, projectDiscovery);
        var validationResult = await validator.ValidateAsync(resolvedTestDataFile, resolvedModelName, resolvedExperimentId, shownAs);

        if (!validationResult.IsValid)
        {
            SchemaValidationReport.Refuse(validationResult, "test data");
            return null;
        }

        // Same reason as predict: a column that changed type passes validation, and the
        // measurement it produces is computed on values the loader turned into missing.
        foreach (var warning in validationResult.Warnings)
            WarningConsole.Warn(Markup.Escape(warning));

        // Each answer is scored against the row's label: a file without that column has nothing to score against. The generic
        // "label column not found" that followed sent the reader to change the label in mloop.yaml or `mloop train --label` - advice
        // for training, which changes what the model answers, not what the file holds.
        var label = experimentData!.Config.LabelColumn;
        if (MLoop.Core.Training.TrainingRunner.LabelColumnMustBeNamed(experimentData.Task) && !string.IsNullOrWhiteSpace(label)
            && SchemaValidator.HeaderOf(EncodingDetector.ConvertToUtf8WithBom(resolvedTestDataFile).convertedPath) is { } header
            && !header.Any(name => string.Equals(CanonicalText.Nfc(name), CanonicalText.Nfc(label), StringComparison.OrdinalIgnoreCase)))
        {
            ErrorConsole.Error(
                $"{shownAs} has no column '{label}', the label {resolvedExperimentId} was trained to answer: evaluate scores each row's answer against its label.",
                $"Evaluate on a file that has the '{label}' column; for answers on rows without labels, run mloop predict {shownAs}.");
            return null;
        }

        AnsiConsole.MarkupLine("[green]>[/] Schema validation passed");
        AnsiConsole.WriteLine();

        return resolvedTestDataFile;
    }

    /// <summary>
    /// A model of many series on a history: its last horizon dates are held out and scored (<see cref="PanelEvaluation"/>). The training run's
    /// metrics are in the unit of the label it learned (<c>label_form</c>) and not in the series', so they are not set beside these.
    /// </summary>
    private static async Task<int> EvaluatePanelAsync(
        string projectRoot, string modelPath, string modelName, string experimentId, ExperimentData experiment, string? testDataFile, string? records,
        string? weight, string? sliceBy, string? against, bool json,
        FileSystemManager fileSystem, ProjectDiscovery projectDiscovery, ExperimentStore experimentStore, ModelRegistry modelRegistry)
    {
        if (PanelEvaluation.Refusal(weight, sliceBy) is { } refusal)
        {
            ErrorConsole.Error(Markup.Escape(refusal));
            return 1;
        }
        var userConfig = string.IsNullOrEmpty(testDataFile) ? await new ConfigLoader(fileSystem, projectDiscovery).LoadUserConfigAsync() : null;
        if (ResolveTestData(testDataFile, experiment, projectRoot, fileSystem, userConfig) is not { } named)
            return 1;
        if (await ModelComparison.TrainingDataWarningAsync(experiment, named) is { } leak)
            WarningConsole.Warn(Markup.Escape(leak));
        var history = await ScoringTable.OpenAsync(named, experiment.Task, WarningConsole.WarnText, records);

        ComparisonBaseline? baseline = null;
        if (!string.IsNullOrWhiteSpace(against))
        {
            baseline = await ModelComparison.ResolveBaselineAsync(against.Trim(), modelName, experimentId, experiment, experimentStore, modelRegistry);
            if (baseline.Error is { } error)
            {
                ErrorConsole.Error(Markup.Escape(error));
                return 1;
            }
        }
        if (PanelEvaluation.LearnedDatesWarning(experimentId, experiment, history) is { } learned)
            WarningConsole.Warn(Markup.Escape(learned));
        if (baseline is not null && PanelEvaluation.LearnedDatesWarning(baseline.ExperimentId!, baseline.Data!, history) is { } learnedByOther)
            WarningConsole.Warn(Markup.Escape(learnedByOther));
        var score = await Task.Run(() => PanelEvaluation.Evaluate(modelPath, experiment, history));
        var comparison = baseline is null ? null : await Task.Run(() => PanelEvaluation.Compare(score, experiment, baseline, history));

        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[green]Evaluation Results[/]").LeftJustified());
        var table = new Table().Border(TableBorder.Rounded).AddColumn("Metric").AddColumn(new TableColumn("Test").RightAligned());
        foreach (var (name, value) in score.Metrics)
            table.AddRow(name, MetricSanitizer.Display(name, value));
        AnsiConsole.Write(table);
        AnsiConsole.MarkupLineInterpolated(
            $"[grey]{score.BySeries.Count} series, the {experiment.Config.Panel!.Horizon} dates after {score.Origin} ({score.Rows:N0} values), in the series' own unit. wape: error over values; mase: against repeating the last season, 1 is as good.[/]");
        AnsiConsole.WriteLine();
        if (comparison is not null)
        {
            var production = await modelRegistry.GetProductionAsync(modelName);
            ShowComparison(comparison, score.Metrics, experimentId, modelName, string.Equals(production?.ExperimentId, experimentId, StringComparison.Ordinal));
        }

        if (await BatchCommandHooks.RefusalAsync(MLoop.Extensibility.Hooks.HookType.PostEvaluate, projectRoot, modelName, experimentId, experiment.Task,
                experiment.Config.LabelColumn, history, modelPath, score.Metrics) is { } hookRefusal)
        {
            ErrorConsole.Error(Markup.Escape($"A post-evaluate hook refused this evaluation — {hookRefusal}"));
            return 1;
        }
        if (json)
            EmitJson(modelName, experimentId, named, trainingMetrics: null, testMetrics: score.Metrics, possibleOverfitting: null, comparison: comparison);
        return 0;
    }

    /// <summary>
    /// The Training and Difference cells of one metric. A metric the training run did not record is no value of zero: shown as "-", with no
    /// difference (a training <c>ece</c> that was never measured read 0.0000 and the test's 0.0006 as a rise of 0.0006, a log-loss reduction
    /// of 0.9994 against nothing). One recorded as undefined is the worst value of its direction: shown in words, with no difference to read.
    /// </summary>
    internal static (string Training, string Difference) TrainingColumns(
        string metricName, double testValue, IReadOnlyDictionary<string, double> trainingMetrics)
    {
        if (!trainingMetrics.TryGetValue(metricName, out var trainingValue))
            return ("-", "-");

        var undefined = MetricSanitizer.IsUndefinedSentinel(metricName, testValue) || MetricSanitizer.IsUndefinedSentinel(metricName, trainingValue);
        return (MetricSanitizer.Display(metricName, trainingValue),
            undefined ? "-" : FormatMetricDifference(metricName, testValue - trainingValue));
    }

    /// <summary>The metrics table against training, the confusion matrix, and the overfitting finding.</summary>
    private static (bool Overfitting, Dictionary<string, double> TrainingMetrics) ShowEvaluation(
        ExperimentData experimentData, Dictionary<string, double> testMetrics, ConfusionCounts? confusion,
        MetricBootstrapResult? uncertainty, string? weightColumn, string resolvedModelName, string resolvedExperimentId)
    {
        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[green]Evaluation Results[/]").LeftJustified());
        AnsiConsole.WriteLine();

        // Display results in table
        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Metric");
        table.AddColumn("Training");
        table.AddColumn("Test");
        table.AddColumn("Difference");

        // Get training metrics for comparison
        var trainingMetrics = experimentData.Metrics ?? new Dictionary<string, double>();

        foreach (var metricName in testMetrics.Keys)
        {
            var (trainingText, differenceText) = TrainingColumns(metricName, testMetrics[metricName], trainingMetrics);

            table.AddRow(
                metricName,
                trainingText,
                MetricSanitizer.Display(metricName, testMetrics[metricName]),
                differenceText);
        }

        AnsiConsole.Write(table);
        if (weightColumn is not null)
            AnsiConsole.MarkupLineInterpolated($"[grey]Each test row counts by its {weightColumn}.[/]");
        ShowUncertainty(uncertainty, experimentData.Task, testMetrics);
        AnsiConsole.WriteLine();
        if (confusion is not null)
            ShowConfusion(confusion, weightColumn is not null);

        // Only what was measured says anything about overfitting; an undefined metric's worst value would read as a collapse.
        var overfitting = DetectOverfitting(experimentData.Task ?? "",
            trainingMetrics.Where(m => !MetricSanitizer.IsUndefinedSentinel(m.Key, m.Value)).ToDictionary(m => m.Key, m => m.Value),
            testMetrics.Where(m => !MetricSanitizer.IsUndefinedSentinel(m.Key, m.Value)).ToDictionary(m => m.Key, m => m.Value));

        // Overfitting warning
        if (overfitting)
        {
            // Names the direction, because that is what the finding is. The previous sentence
            // said "large difference", which was also what the check measured — a model doing
            // better on test than on train got the overfitting warning.
            AnsiConsole.MarkupLine("[yellow]Warning:[/] The model scored notably better on its training data than on this test data — it may be overfitting. The table above has both values.");
            AnsiConsole.WriteLine();
        }

        AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Experiment: [cyan]{resolvedExperimentId}[/]");
        AnsiConsole.MarkupLine("[green]>[/] Evaluation complete!");
        AnsiConsole.WriteLine();

        return (overfitting, trainingMetrics);
    }

    /// <summary>
    /// One line under the metrics table: how far the task's main metric moves with the rows of this test file.
    /// It is the sampling noise of this file for this model — not the training-fold spread <c>train</c> shows.
    /// </summary>
    private static void ShowUncertainty(MetricBootstrapResult? uncertainty, string? task, Dictionary<string, double> testMetrics)
    {
        if (uncertainty is null)
            return;
        var primary = TaskMetadata.PrimaryMetric(task);
        if (primary is not null && uncertainty.Intervals.TryGetValue(primary, out var interval) && testMetrics.TryGetValue(primary, out var value))
        {
            AnsiConsole.MarkupLineInterpolated(
                $"[grey]{primary} {MetricSanitizer.Display(primary, value)}, {uncertainty.Level:P0} interval [[{MetricSanitizer.Display(primary, interval.Low)}, {MetricSanitizer.Display(primary, interval.High)}]] over {uncertainty.Rows:N0} test rows.[/]");
            return;
        }
        if (uncertainty.Note is { } note && !(primary is not null && uncertainty.Intervals.ContainsKey(primary)))
            AnsiConsole.MarkupLineInterpolated($"[grey]No interval for {primary ?? "these metrics"}: {note}.[/]");
    }
}
