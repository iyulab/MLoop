using System.CommandLine;
using Microsoft.ML;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.DataQuality;
using MLoop.Core.Diagnostics;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Extensibility;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

// The phases of `mloop train`, in the order ExecuteAsync runs them. Each reports its own failure
// (already printed) by returning null or an exit code, so ExecuteAsync reads as the sequence.
public static partial class TrainCommand
{
    private sealed record TrainSetup(
        string ProjectRoot,
        string ModelName,
        ConfigLoader ConfigLoader,
        MLoopConfig UserConfig,
        ModelDefinition Definition,
        bool RequiresLabel);

    /// <summary>The rows training will read, after the tabular preparation steps; <see cref="ExitCode"/> is set when the run ends there.</summary>
    private sealed record PreparedData(
        string DataFile,
        string? TestDataFile,
        List<string> AllDataFilesUsed,
        IEstimator<ITransformer>? PreFeaturizer,
        List<string> PreFeaturizerColumns,
        List<PrepStep> AppliedPrepSteps,
        List<ScriptRecord>? PreprocessScripts,
        int? ExitCode)
    {
        public static PreparedData Exit(int code) => new("", null, [], null, [], [], null, code);
    }

    /// <summary>Project, model name, configuration and the validated effective definition — null after an error was shown.</summary>
    private static async Task<TrainSetup?> ResolveSetupAsync(
        string? modelName, string? label, string? task, int? time, int? maxTrials, string? trainers, int? epochs, string? metric, double? testSplit,
        string? groupColumn, string? weight, string? balance, bool portable, bool? ensemble, bool? refitFull, string? encoder, int? bankSize,
        string? userColumn, string? itemColumn, string? splitGroup, string? presentRule, string? splitTime, string? labelTransform, FileSystemManager fileSystem, ProjectDiscovery projectDiscovery, Action<string?> noteTask)
    {
        // Find project root
        string projectRoot;
        try
        {
            projectRoot = projectDiscovery.FindRoot();
        }
        catch (InvalidOperationException)
        {
            ErrorConsole.Error(
                ProjectDiscovery.NotInsideProjectCause,
                ProjectDiscovery.NotInsideProjectGuidance);
            return null;
        }

        // Resolve model name (defaults to "default")
        var resolvedModelName = MLoop.Core.Storage.ModelName.Resolve(modelName);

        // Load configuration
        var configLoader = new ConfigLoader(fileSystem, projectDiscovery);
        var configMerger = new ConfigMerger();

        var userConfig = await configLoader.LoadUserConfigAsync();

        // Build CLI-provided training settings
        TrainingSettings? cliTraining = null;
        if (time.HasValue || maxTrials.HasValue || epochs.HasValue || !string.IsNullOrEmpty(metric) || testSplit.HasValue || !string.IsNullOrWhiteSpace(trainers))
        {
            cliTraining = new TrainingSettings
            {
                TimeLimitSeconds = time,
                MaxTrials = maxTrials,
                Trainers = trainers?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList(),
                Epochs = epochs,
                Metric = metric,
                TestSplit = testSplit
            };
        }

        // Get effective model definition (merges config with CLI overrides)
        ModelDefinition effectiveDefinition;
        try
        {
            effectiveDefinition = configMerger.GetEffectiveModelDefinition(
                userConfig,
                resolvedModelName,
                cliLabel: label,
                cliTask: task,
                cliTraining: cliTraining);
            noteTask(effectiveDefinition.Task);
        }
        catch (InvalidOperationException ex)
        {
            ErrorConsole.Error($"{ex.Message}");
            return null;
        }

        // Apply CLI --group-column override
        if (!string.IsNullOrEmpty(groupColumn))
            effectiveDefinition.GroupColumn = groupColumn;

        // Apply CLI --user-column / --item-column overrides
        if (!string.IsNullOrEmpty(userColumn))
            effectiveDefinition.UserColumn = userColumn;
        if (!string.IsNullOrEmpty(itemColumn))
            effectiveDefinition.ItemColumn = itemColumn;

        // Apply CLI --weight override, then refuse a weight the run could not honour — a weight
        // that silently did nothing would train an unweighted model the user believes weighted.
        if (!string.IsNullOrEmpty(weight))
            effectiveDefinition.Weight = weight;
        if (!string.IsNullOrWhiteSpace(splitGroup))
            effectiveDefinition.SplitGroup = splitGroup.Trim();
        if (!string.IsNullOrWhiteSpace(presentRule))
            effectiveDefinition.PresentRule = presentRule.Trim();
        if (!string.IsNullOrWhiteSpace(splitTime))
            effectiveDefinition.SplitTime = splitTime.Trim();
        if (!string.IsNullOrWhiteSpace(labelTransform))
            effectiveDefinition.LabelTransform = labelTransform.Trim();
        if ((ModelTrainingConfig.MaxTrialsConflict(effectiveDefinition)
             ?? ModelTrainingConfig.TrainersConflict(effectiveDefinition)
             ?? ModelTrainingConfig.TestSplitConflict(effectiveDefinition)
             ?? ModelTrainingConfig.EpochsConflict(effectiveDefinition)
             ?? ModelTrainingConfig.AnomalyThresholdConflict(effectiveDefinition)
             ?? ModelTrainingConfig.ContaminationConflict(effectiveDefinition)
             ?? TrainingInput.BalanceConflict(effectiveDefinition, balance)
             ?? ModelTrainingConfig.WeightConflict(effectiveDefinition, balance)
             ?? ModelTrainingConfig.SplitGroupConflict(effectiveDefinition) ?? ModelTrainingConfig.EventConflict(effectiveDefinition)
             ?? ModelTrainingConfig.PresentRuleConflict(effectiveDefinition)
             ?? ModelTrainingConfig.SplitTimeConflict(effectiveDefinition)
             ?? ModelTrainingConfig.PanelConflict(effectiveDefinition)
             ?? ModelTrainingConfig.LabelTransformConflict(effectiveDefinition)) is { } weightError)
        {
            ErrorConsole.Error(Markup.Escape(weightError));
            return null;
        }
        if (ModelTrainingConfig.TimeNotice(effectiveDefinition) is { } timeNotice)
            WarningConsole.Warn(timeNotice);

        if (!string.IsNullOrWhiteSpace(encoder))
            effectiveDefinition.Encoder = encoder;
        if (bankSize is not null)
            effectiveDefinition.BankSize = bankSize;

        if (portable)
            effectiveDefinition.Portable = true;
        if (ModelTrainingConfig.PortableConflict(effectiveDefinition) is { } portableError)
        {
            ErrorConsole.Error(Markup.Escape(portableError));
            return null;
        }
        if (ensemble is not null)
            effectiveDefinition.Ensemble = ensemble;
        if (ModelTrainingConfig.EnsembleConflict(effectiveDefinition) is { } ensembleError)
        {
            ErrorConsole.Error(Markup.Escape(ensembleError));
            return null;
        }
        if (refitFull is not null)
            effectiveDefinition.RefitFull = refitFull;
        if (ModelTrainingConfig.RefitFullConflict(effectiveDefinition) is { } refitError)
        {
            ErrorConsole.Error(Markup.Escape(refitError));
            return null;
        }

        // Task, label and the columns a task needs — one answer for this command and POST /train.
        if (TrainingInput.DefinitionRefusal(effectiveDefinition) is { } definitionRefusal)
        {
            ShowRefusal(definitionRefusal);
            return null;
        }

        var requiresLabel = TrainingRunner.RequiresLabel(effectiveDefinition.Task);

        // Refuse a metric the task's optimizer cannot take before any work starts — the run would
        // otherwise train for minutes on the task default while recording the name given here.
        var metricRejection = MetricNames.Rejection(
            effectiveDefinition.Task, effectiveDefinition.Training?.Metric ?? ConfigDefaults.DefaultMetric);
        if (metricRejection != null)
        {
            ErrorConsole.Error(Markup.Escape(metricRejection), "Set 'metric' in mloop.yaml or pass --metric with one of the names above.");
            return null;
        }

        return new TrainSetup(projectRoot, resolvedModelName, configLoader, userConfig, effectiveDefinition, requiresLabel);
    }

    // The message names files, columns and values of the user's, which may hold brackets.
    private static void ShowRefusal(TrainingInput.Refusal refusal)
    {
        if (refusal.Hint is null)
            ErrorConsole.Error(Markup.Escape(refusal.Message));
        else
            ErrorConsole.Error(Markup.Escape(refusal.Message), Markup.Escape(refusal.Hint));
    }

    /// <summary>
    /// The file or directory the run trains on, named and announced — null after an error was shown. When several files were merged
    /// into the one it returns, the files they came from are added to <paramref name="mergedSources"/>: they were used, and the
    /// unused-data scan after training must not name them.
    /// </summary>
    private static async Task<string?> ResolveDataFileAsync(
        ModelDefinition effectiveDefinition, string? dataFile, string[]? dataPaths, bool autoMerge,
        bool autoTime, bool noAutoTime, int? time, string? records, string projectRoot,
        MLoopConfig userConfig, FileSystemManager fileSystem, DatasetDiscovery datasetDiscovery, List<string> mergedSources, string modelName)
    {
        // Resolve data file path
        string? resolvedDataFile;
        var isDirectoryBased = DataLoaderFactory.IsDirectoryBased(effectiveDefinition.Task);

        // Validate --auto-time opt-in against contradictory inputs before doing any work.
        if (autoTime)
        {
            if (noAutoTime)
            {
                ErrorConsole.Error("--auto-time and --no-auto-time cannot be used together.");
                return null;
            }
            if (time.HasValue)
            {
                ErrorConsole.Error("--auto-time cannot be combined with an explicit --time value.");
                return null;
            }
            if (isDirectoryBased)
            {
                ErrorConsole.Error("--auto-time is not supported for image/directory training (time estimation probes CSV rows).");
                return null;
            }
            if (effectiveDefinition.Training?.MaxTrials.HasValue == true)
            {
                ErrorConsole.Error("--auto-time cannot be combined with a trial limit (--max-trials / training.max_trials): the limit already bounds the work, and the time estimate would run the same search twice.");
                return null;
            }
        }

        if (isDirectoryBased)
        {
            // Directory-based tasks consume a directory, not a CSV file: image
            // classification reads class subfolders (folder name = label); object
            // detection reads a COCO annotations file plus the referenced images.
            resolvedDataFile = TrainingInput.ResolveDirectoryDataset(effectiveDefinition.Task, dataFile, dataPaths, projectRoot);
            if (resolvedDataFile == null)
            {
                var missing = TrainingInput.DirectoryDatasetNotFound(effectiveDefinition.Task);
                ShowRefusal(missing);
                return null;
            }
            if (TrainingInput.DirectoryDatasetRefusal(effectiveDefinition.Task, resolvedDataFile) is { } wrongLayout)
            {
                ShowRefusal(wrongLayout);
                return null;
            }
        }
        // T4.3: Handle --data option for external data paths
        else if (dataPaths is { Length: > 0 })
        {
            // Resolve all paths (support relative and absolute)
            var resolvedPaths = new List<string>();
            foreach (var path in dataPaths)
            {
                var resolved = ProjectPaths.Resolve(path, projectRoot);
                if (!TabularDataFile.Exists(resolved))
                {
                    ErrorConsole.Error($"Data file not found: {path}", ErrorConsole.PathNotFoundTip(projectRoot));
                    return null;
                }
                resolvedPaths.Add(resolved);
            }

            if (resolvedPaths.Count == 1)
            {
                // Single file - use directly
                resolvedDataFile = resolvedPaths[0];
                ValueLine.Write("[green]>[/] Using external data: ", dataPaths[0]);
            }
            else
            {
                // Multiple files - validate and merge
                AnsiConsole.MarkupLine($"[blue]Merging {resolvedPaths.Count} external data files...[/]");

                foreach (var file in resolvedPaths)
                {
                    ValueLine.Write("    [grey]• [/]", Path.GetFileName(file));
                }

                var mergedPath = CsvMerger.MergedPath(projectRoot, modelName);
                Directory.CreateDirectory(Path.GetDirectoryName(mergedPath)!);
                var merge = await TrainingDataFiles.MergeAsync(
                    resolvedPaths, effectiveDefinition.Weight, effectiveDefinition.SplitGroup ?? effectiveDefinition.SplitTime, mergedPath, records);
                if (merge.Path is null)
                {
                    ErrorConsole.Error(Markup.Escape(merge.Error!), Markup.Escape(merge.Guidance!));
                    return null;
                }

                AnsiConsole.MarkupLine($"[green]✓[/] Merged [cyan]{merge.TotalRows}[/] rows from {resolvedPaths.Count} files");
                foreach (var (fileName, rowCount) in merge.RowsPerFile)
                {
                    AnsiConsole.MarkupLine($"    [grey]• {Markup.Escape(fileName)}: {rowCount} rows[/]");
                }
                AnsiConsole.WriteLine();

                resolvedDataFile = merge.Path;
                mergedSources.AddRange(resolvedPaths);
            }
        }
        // Auto-merge if requested and no specific data file provided
        else if (autoMerge && string.IsNullOrEmpty(dataFile))
        {
            var datasetsPath = datasetDiscovery.GetDatasetsPath(projectRoot);
            if (Directory.Exists(datasetsPath))
            {
                var csvHelper = new CsvHelperImpl();
                var csvMerger = new CsvMerger(csvHelper);

                AnsiConsole.MarkupLine("[blue]Scanning for mergeable CSV files...[/]");
                var mergeGroups = await csvMerger.DiscoverMergeableCsvsAsync(datasetsPath);

                if (mergeGroups.Count > 0)
                {
                    var primaryGroup = mergeGroups.First();
                    AnsiConsole.MarkupLine($"[green]>[/] Found [cyan]{primaryGroup.FilePaths.Count}[/] files with same schema (pattern: [yellow]{primaryGroup.DetectedPattern}[/])");

                    foreach (var file in primaryGroup.FilePaths)
                    {
                        ValueLine.Write("    [grey]• [/]", Path.GetFileName(file));
                    }

                    // Merge to a file of its own — train.csv is the project's training file, not an output
                    var mergedPath = CsvMerger.MergedPath(projectRoot, modelName);
                    Directory.CreateDirectory(Path.GetDirectoryName(mergedPath)!);
                    var mergeResult = await csvMerger.MergeAsync(primaryGroup.FilePaths, mergedPath);

                    if (mergeResult.Success)
                    {
                        AnsiConsole.MarkupLine($"[green]✓[/] Merged [cyan]{mergeResult.TotalRows}[/] rows into [cyan]{Markup.Escape(Path.GetRelativePath(projectRoot, mergedPath).Replace('\\', '/'))}[/]");
                        if (File.Exists(Path.Combine(datasetsPath, "train.csv")))
                            AnsiConsole.MarkupLine("[grey]  datasets/train.csv is not part of the merge and was left as it is — to train on it too, list the files with --data.[/]");
                        foreach (var (fileName, rowCount) in mergeResult.RowsPerFile)
                        {
                            AnsiConsole.MarkupLineInterpolated($"    [grey]• {fileName}: {rowCount} rows[/]");
                        }
                        AnsiConsole.WriteLine();

                        resolvedDataFile = mergedPath;
                        mergedSources.AddRange(primaryGroup.FilePaths);
                    }
                    else
                    {
                        AnsiConsole.MarkupLine($"[yellow]Warning:[/] Auto-merge failed: {mergeResult.Error}");
                        AnsiConsole.MarkupLine("[yellow]Falling back to standard discovery...[/]");
                        resolvedDataFile = await TrainDataValidator.ResolveDataFileAsync(dataFile, userConfig, projectRoot, datasetDiscovery, fileSystem);
                    }
                }
                else
                {
                    AnsiConsole.MarkupLine("[grey]No mergeable CSV groups found, using standard discovery[/]");
                    resolvedDataFile = await TrainDataValidator.ResolveDataFileAsync(dataFile, userConfig, projectRoot, datasetDiscovery, fileSystem);
                }
            }
            else
            {
                resolvedDataFile = await TrainDataValidator.ResolveDataFileAsync(dataFile, userConfig, projectRoot, datasetDiscovery, fileSystem);
            }
        }
        else
        {
            resolvedDataFile = await TrainDataValidator.ResolveDataFileAsync(dataFile, userConfig, projectRoot, datasetDiscovery, fileSystem);
        }

        if (resolvedDataFile == null && !string.IsNullOrEmpty(dataFile))
        {
            ErrorConsole.Error(Markup.Escape($"Data file not found: {dataFile}"), ErrorConsole.PathNotFoundTip(projectRoot));
            return null;
        }
        if (resolvedDataFile == null)
        {
            // The sentence every default data file says (evaluate · predict · preprocess already do): it names what mloop.yaml declared.
            var found = ProjectDataFiles.Resolve(DatasetRole.Train, userConfig, projectRoot, datasetDiscovery);
            ErrorConsole.Error(
                Markup.Escape(found.NotFoundMessage(DatasetRole.Train, "data file")),
                found.DeclaredMissing is null
                    ? "Create datasets/train.csv or specify a file: mloop train <data-file>"
                    : "Fix data.train in mloop.yaml, create datasets/train.csv, or specify a file: mloop train <data-file>");
            return null;
        }

        ValueLine.Write("[green]>[/] Using data: ", Path.GetRelativePath(projectRoot, resolvedDataFile));

        return resolvedDataFile;
    }

    /// <summary>
    /// CSV preprocessing (flatten, sampling, cleaning, class analysis, preprocessing, balancing, splitting) —
    /// tabular tasks only; image classification loads a directory and skips it.
    /// </summary>
    private static async Task<PreparedData> PrepareTabularDataAsync(
        string resolvedDataFile, ModelDefinition effectiveDefinition, string projectRoot, string? records,
        int? maxRows, string? samplingStrategy, int? seed, bool? dropMissingLabels, bool analyzeData,
        string? generateScript, string? balance, TrainJsonEmitter? events = null, bool allowUnreadText = false, string? heldOut = null)
    {
        var allDataFilesUsed = new List<string> { resolvedDataFile };
        string? testDataFile = null;
        IEstimator<ITransformer>? preFeaturizer = null;
        List<string> preFeaturizerColumns = new();
        List<PrepStep> appliedPrepSteps = new();
        var madeByScripts = PreparedFiles.ScriptsBehind(resolvedDataFile);

        // A file with nothing in it is said to be empty before any reader gets to it: the conversion below reports its parser's state.
        if (TrainingInput.EmptyDataFileRefusal(resolvedDataFile, effectiveDefinition.Task) is { } emptyRefusal)
        {
            ErrorConsole.Error(Markup.Escape(emptyRefusal), TrainingInput.EmptyDataFileGuidance);
            return PreparedData.Exit(1);
        }
        if (TrainingInput.HeaderOnlyDataFileRefusal(resolvedDataFile, effectiveDefinition.Task) is { } headerOnlyRefusal)
        {
            ErrorConsole.Error(Markup.Escape(headerOnlyRefusal), TrainingInput.HeaderOnlyDataFileGuidance);
            return PreparedData.Exit(1);
        }

        // A data file in another format (Parquet, Excel, JSON, TSV) is read as a table from here on.
        var namedDataFile = resolvedDataFile;
        try
        {
            resolvedDataFile = await TabularDataFile.AsCsvAsync(resolvedDataFile, records);
        }
        catch (EmptyTableFileException ex)
        {
            // A workbook or Parquet file with no cells: said as an empty CSV is, naming the user's file.
            ErrorConsole.Error(Markup.Escape(ex.Message), TrainingInput.EmptyDataFileGuidance);
            return PreparedData.Exit(1);
        }
        // A workbook or Parquet file with a header and no rows is a table with no rows now: refused as the CSV of that shape is, naming the user's file.
        if (TrainingInput.HeaderOnlyDataFileRefusal(resolvedDataFile, effectiveDefinition.Task, reportedAs: namedDataFile) is { } convertedHeaderOnlyRefusal)
        {
            ErrorConsole.Error(Markup.Escape(convertedHeaderOnlyRefusal), TrainingInput.HeaderOnlyDataFileGuidance);
            return PreparedData.Exit(1);
        }

        // Before any copy is made of it: the file is known by its bytes.
        if (effectiveDefinition.Prep is { Count: > 0 } declared && PreparedFiles.Refusal(resolvedDataFile, declared) is { } scaledAlready)
        {
            ErrorConsole.Error(Markup.Escape(scaledAlready));
            return PreparedData.Exit(1);
        }

        // Flatten multi-line quoted fields early so all downstream line-by-line processing is safe
        try
        {
            resolvedDataFile = CsvDataLoader.FlattenMultiLineQuotedFields(resolvedDataFile, CoreNarration.Sink, reportedAs: namedDataFile);
        }
        catch (UnterminatedQuoteException ex)
        {
            ErrorConsole.Error(Markup.Escape(ex.Message), "Close the quote in the data file - or train on another file: mloop train <data-file>");
            return PreparedData.Exit(1);
        }

        // Auto-sampling for large datasets (--max-rows)
        if (maxRows.HasValue && maxRows.Value > 0)
        {
            resolvedDataFile = await TrainingSample.ApplySamplingIfNeededAsync(
                resolvedDataFile,
                maxRows.Value,
                effectiveDefinition.Task,
                effectiveDefinition.Label,
                samplingStrategy,
                seed ?? 42,
                projectRoot);
        }

        // (allDataFilesUsed is declared above so it survives the directory-based bypass.)

        // Execute YAML-defined preprocessing pipeline (누수 안전: 통계 변환은 preFeaturizer로 이전).
        // It runs before the label checks below: a step can drop, add or reshape rows (filter-rows,
        // sample, explode), so missing labels and classes are counted on the rows training gets.
        if (effectiveDefinition.Prep is { Count: > 0 })
        {
            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule("[blue]Preprocessing Pipeline[/]").LeftJustified());
            AnsiConsole.WriteLine();
            try
            {
                var mlCtxForPrep = new MLContext(seed: 42);
                JoinedTable.Locate(effectiveDefinition.Prep, projectRoot);
                List<string> prepWarnings;
                (resolvedDataFile, preFeaturizer, prepWarnings, preFeaturizerColumns, appliedPrepSteps) =
                    await ApplyPrepAsync(resolvedDataFile, effectiveDefinition.Prep, mlCtxForPrep, effectiveDefinition.Task, effectiveDefinition.Label);

                allDataFilesUsed.Add(resolvedDataFile);
                if (TrainingInput.PrepColumnsRefusal(resolvedDataFile, preFeaturizerColumns, reportedAs: namedDataFile) is { } prepColumnsRefusal)
                {
                    ErrorConsole.Error(Markup.Escape(prepColumnsRefusal), "Fix the column name under prep: in mloop.yaml (mloop prep plan --remove <type> drops a step) - or train on a file that has the column.");
                    return PreparedData.Exit(1);
                }
                foreach (var w in prepWarnings)
                    AnsiConsole.MarkupLine($"[yellow]![/] {w}");
                ValueLine.Write("[green]>[/] Preprocessed data: ", Path.GetRelativePath(projectRoot, resolvedDataFile));
                if (preFeaturizer != null)
                    AnsiConsole.MarkupLine("[green]>[/] Statistical steps are fitted inside training on the training rows (no leak).");
                AnsiConsole.WriteLine();
            }
            catch (Exception ex)
            {
                ErrorConsole.Error(Markup.Escape($"Preprocessing pipeline failed: {ex.Message}"),
                    "Fix the step under prep: in mloop.yaml (mloop validate names what it lacks), or drop it: mloop prep plan --remove <type>");
                return PreparedData.Exit(1);
            }
        }

        if (TrainingInput.LabelColumnRefusal(resolvedDataFile, effectiveDefinition.Task, effectiveDefinition.Label, reportedAs: namedDataFile) is { } labelRefusal)
        {
            ErrorConsole.Error(Markup.Escape(labelRefusal), TrainingInput.LabelColumnGuidance);
            return PreparedData.Exit(1);
        }

        if (TrainingInput.KeyColumnsRefusal(resolvedDataFile, effectiveDefinition, reportedAs: namedDataFile) is { } keyRefusal)
        {
            ShowRefusal(keyRefusal);
            return PreparedData.Exit(1);
        }

        if (TrainingInput.WeightColumnRefusal(resolvedDataFile, effectiveDefinition, reportedAs: namedDataFile) is { } weightRefusal)
        {
            ShowRefusal(weightRefusal);
            return PreparedData.Exit(1);
        }

        if (TrainingInput.EventColumnsRefusal(resolvedDataFile, effectiveDefinition, reportedAs: namedDataFile) is { } eventRefusal)
        {
            ShowRefusal(eventRefusal);
            return PreparedData.Exit(1);
        }

        if (TrainingInput.SplitGroupRefusal(resolvedDataFile, effectiveDefinition, reportedAs: namedDataFile) is { } splitGroupRefusal)
        {
            ShowRefusal(splitGroupRefusal);
            return PreparedData.Exit(1);
        }

        var (orderRefusal, orderDoubts) = TrainingInput.SeriesOrderOf(resolvedDataFile, effectiveDefinition);
        if (orderRefusal is not null)
        {
            ShowRefusal(orderRefusal);
            return PreparedData.Exit(1);
        }
        foreach (var doubt in orderDoubts)
            WarningConsole.Warn(doubt);

        if (TrainingInput.PresentRuleRefusal(resolvedDataFile, effectiveDefinition) is { } presentRuleRefusal)
        {
            ShowRefusal(presentRuleRefusal);
            return PreparedData.Exit(1);
        }

        var splitTimeRefusal = TrainingInput.SplitTimeRefusal(resolvedDataFile, effectiveDefinition, reportedAs: namedDataFile);
        if (splitTimeRefusal is not null && heldOut is not null)
        {
            // A retraining turn's rows are answers as they were asked for, and a question need not carry the time: the turn's own rows are the test then.
            Notices.Warn($"Not split by the time in '{effectiveDefinition.SplitTime}': {splitTimeRefusal.Message} The model is tested on the rows set apart for the decision instead.");
            // Still no feature: the answers do not carry it.
            effectiveDefinition.Columns = new Dictionary<string, ColumnOverride>(effectiveDefinition.Columns ?? []) { [effectiveDefinition.SplitTime!] = new() { Type = "ignore" } };
            effectiveDefinition.SplitTime = null;
        }
        else if (splitTimeRefusal is not null)
        {
            ShowRefusal(splitTimeRefusal);
            return PreparedData.Exit(1);
        }

        if (TrainingInput.LabelRefusal(resolvedDataFile, effectiveDefinition, reportedAs: namedDataFile) is { } unusableLabel)
        {
            ShowRefusal(unusableLabel);
            return PreparedData.Exit(1);
        }

        if (TrainingInput.DuplicateColumnRefusal(resolvedDataFile, effectiveDefinition.Task, reportedAs: namedDataFile) is { } duplicateRefusal)
        {
            ErrorConsole.Error(Markup.Escape(duplicateRefusal), TrainingInput.DuplicateColumnGuidance);
            return PreparedData.Exit(1);
        }

        // A text task that cannot learn from this table is said to be that before an experiment is made (TextTaskInput).
        if (TrainingInput.TextDataRefusal(resolvedDataFile, effectiveDefinition, allowUnreadText, reportedAs: namedDataFile, projectRoot: projectRoot) is { } textRefusal)
        {
            ShowRefusal(textRefusal);
            return PreparedData.Exit(1);
        }

        // Handle missing label values (T4.2)
        // Default behavior: drop rows without a target wherever the label is one (DropsMissingLabelsByDefault)
        // The legacy spellings this used to list are folded before they get here
        // (TaskTypes.Canonical, applied in the config merge), so the question left is the
        // composed one: classes that live in a column, which is what dropping rows with a
        // missing label and balancing both act on.
        var isClassificationTask =
            TrainingRunner.IsClassification(effectiveDefinition.Task)
            && !DataLoaderFactory.IsDirectoryBased(effectiveDefinition.Task);

        // Use explicit parameter if provided, otherwise the task's default (see DropsMissingLabelsByDefault)
        var shouldDropMissingLabels = dropMissingLabels ?? TrainingInput.DropsMissingLabelsByDefault(effectiveDefinition.Task);

        if (shouldDropMissingLabels && !string.IsNullOrEmpty(effectiveDefinition.Label))
        {
            var csvHelper = new CsvHelperImpl();
            var labelHandler = new LabelValueHandler(csvHelper, new NoticeLogger());

            var labelAnalysis = await labelHandler.AnalyzeLabelColumnAsync(
                resolvedDataFile,
                effectiveDefinition.Label);

            if (!string.IsNullOrEmpty(labelAnalysis.Error))
            {
                AnsiConsole.MarkupLineInterpolated($"[yellow]Warning:[/] Label analysis error: {labelAnalysis.Error}");
            }
            else if (labelAnalysis.HasMissingValues)
            {
                WarningConsole.Warn($"Found {labelAnalysis.MissingCount}/{labelAnalysis.TotalRows} rows ({labelAnalysis.MissingPercentage:F1}%) with missing labels");

                // Create cleaned data file
                var cleanedDataPath = Path.Combine(
                    Path.GetDirectoryName(resolvedDataFile)!,
                    $"{Path.GetFileNameWithoutExtension(resolvedDataFile)}_cleaned{Path.GetExtension(resolvedDataFile)}");

                var cleanResult = await labelHandler.DropMissingLabelsAsync(
                    resolvedDataFile,
                    cleanedDataPath,
                    effectiveDefinition.Label);

                if (cleanResult.Success)
                {
                    AnsiConsole.MarkupLine($"[green]>[/] Dropped {cleanResult.DroppedRowCount} rows with missing labels");
                    ValueLine.Write("[green]>[/] Using cleaned data: ", Path.GetRelativePath(projectRoot, cleanResult.OutputPath!));
                    resolvedDataFile = cleanResult.OutputPath!;
                    allDataFilesUsed.Add(resolvedDataFile);
                }
                else
                {
                    ErrorConsole.Error(
                        $"Failed to clean label data: {cleanResult.Error}",
                        $"Run [blue]mloop info {Path.GetRelativePath(projectRoot, resolvedDataFile)}[/] to check the label column '{effectiveDefinition.Label}' exists and has values.");
                    return PreparedData.Exit(1);
                }
            }
            else
            {
                AnsiConsole.MarkupLineInterpolated($"[green]✓[/] Label column '{effectiveDefinition.Label}' has no empty values ({labelAnalysis.ValidCount} rows, {labelAnalysis.UniqueValueCount} unique {(labelAnalysis.UniqueValueCount == 1 ? "value" : "values")})");
            }
        }

        // T4.5: Class distribution analysis for classification tasks
        if (isClassificationTask && !string.IsNullOrEmpty(effectiveDefinition.Label))
        {
            try
            {
                var distributionResult = await TrainingInput.ClassesAsync(resolvedDataFile, effectiveDefinition.Label);

                TrainPresenter.DisplayClassDistribution(distributionResult);

                // Single-class early termination: cannot train a classifier with one class
                if (distributionResult.ClassCount <= 1)
                {
                    ErrorConsole.Error(TrainingInput.SingleClassRefusal, TrainingInput.SingleClassGuidance);
                    return PreparedData.Exit(1);
                }

                if (TrainingInput.BinaryLabelRefusal(effectiveDefinition.Task, effectiveDefinition.Label, TrainingInput.LabelValues(resolvedDataFile, effectiveDefinition.Label), "`--task regression` (or `--task multiclass-classification`) on this command") is { } binaryRefusal)
                {
                    ShowRefusal(binaryRefusal);
                    return PreparedData.Exit(1);
                }
            }
            catch (Exception ex)
            {
                AnsiConsole.MarkupLineInterpolated($"[yellow]Warning:[/] Class distribution analysis failed: {ex.Message}");
            }
        }

        // Data quality analysis if requested
        if (analyzeData || !string.IsNullOrEmpty(generateScript))
        {
            var analyzer = new DataQualityAnalyzer(new NoticeLogger());
            var issues = await analyzer.AnalyzeAsync(resolvedDataFile, effectiveDefinition.Label);

            // What training would refuse is the first thing a preflight owes: the same judgment, on the same exclusions.
            var checkConfig = MLoop.Core.Models.FeatureSelection.Applied(
                ModelTrainingConfig.From(effectiveDefinition, "preflight", resolvedDataFile, 0, 0), resolvedDataFile, projectRoot, Notices.Warn);
            var dates = TrainingEngine.DatesReadByParts(checkConfig, resolvedDataFile).Select(d => d.Column).ToList();
            if (TrainingRunner.ReadsFeatureColumns(checkConfig.Task)
                && TrainingEngine.NoFeatureColumnRefusal(checkConfig, resolvedDataFile,
                    CsvDataLoader.DetermineExcludedColumns(resolvedDataFile, checkConfig.LabelColumn, log: null, [.. checkConfig.ClaimedColumns, .. dates])) is { } noFeatures)
                issues.Insert(0, new DataQualityIssue { Type = DataQualityIssueType.NoUsableFeatures, Severity = IssueSeverity.Critical, Description = noFeatures });

            TrainPresenter.DisplayDataQualityIssues(issues);
            events?.Analysis(issues);

            // Generate preprocessing script if requested
            if (!string.IsNullOrEmpty(generateScript))
            {
                var scriptGenerator = new PreprocessingScriptGenerator(new NoticeLogger());
                var generated = await scriptGenerator.AnalyzeAndGenerateAsync(
                    resolvedDataFile,
                    generateScript,
                    effectiveDefinition.Label);

                if (generated)
                {
                    events?.Script(generateScript);
                    AnsiConsole.MarkupLine($"[green]✓[/] Generated preprocessing script: [cyan]{generateScript}[/]");
                    AnsiConsole.MarkupLine("[yellow]Next steps:[/]");
                    AnsiConsole.MarkupLine($"  1. Review the generated script: {generateScript}");
                    AnsiConsole.MarkupLine($"  2. Move it to .mloop/scripts/preprocess/ directory");
                    AnsiConsole.MarkupLine($"  3. Run 'mloop train' again to apply preprocessing automatically");
                    AnsiConsole.WriteLine();
                }
                else
                {
                    // Asked for a script and got none: say so, on the console and as a warning event — the file is
                    // simply not there, and under --json the generator's own "nothing critical" line is not shown.
                    WarningConsole.Warn("No preprocessing script was written: the data has no high or critical quality issue a script would fix.");
                }
            }

            // If only analyzing (not training), exit here
            if (analyzeData)
            {
                return PreparedData.Exit(0);
            }
        }

        // Execute preprocessing scripts if available (Roslyn .cs scripts)
        var preprocessingEngine = new PreprocessingEngine(
            projectRoot,
            new NoticeLogger());

        // A file the scripts prepared beforehand holds changed values too, whether or not they run on it again.
        List<ScriptRecord>? scriptsThatChangedValues = madeByScripts is { ChangedValues: true } ? [.. madeByScripts.Scripts] : null;
        if (preprocessingEngine.HasPreprocessingScripts())
        {
            AnsiConsole.WriteLine();

            try
            {
                var beforeScripts = resolvedDataFile;
                resolvedDataFile = await preprocessingEngine.ExecuteAsync(beforeScripts, effectiveDefinition.Label);
                if (PreprocessScripts.ChangedValues(beforeScripts, resolvedDataFile))
                {
                    // A second run that changes nothing (a clip, a fill) is harmless; one that does has converted the values twice.
                    if (madeByScripts is { ChangedValues: true })
                    {
                        ErrorConsole.Error(
                            Markup.Escape("The data file is an output of `mloop preprocess`, and the project's scripts, which training runs, change its values once more."),
                            Markup.Escape($"Train on the file it was made from ({madeByScripts.Input}): its rows go through the scripts once."));
                        return PreparedData.Exit(1);
                    }
                    scriptsThatChangedValues = PreprocessScripts.Of(projectRoot);
                }
                AnsiConsole.WriteLine();
            }
            catch (InvalidOperationException ex)
            {
                ErrorConsole.Out.MarkupLine("[red]Preprocessing failed:[/]");
                ErrorConsole.Out.WriteLine(ex.Message);
                return PreparedData.Exit(1);
            }
        }

        // Apply class balancing if requested (classification only — BalanceConflict refused the rest).
        // Split BEFORE balancing to prevent data leakage
        if (!string.IsNullOrEmpty(balance) && isClassificationTask && !string.IsNullOrEmpty(effectiveDefinition.Label))
        {
            var balanced = TrainingInput.Balance(resolvedDataFile, effectiveDefinition.Label, balance,
                effectiveDefinition.Training?.TestSplit ?? ConfigDefaults.DefaultTestSplit, effectiveDefinition.SplitGroup, effectiveDefinition.SplitTime);
            var balanceResult = balanced.Result;

            if (balanced.Split is { } splitResult)
            {
                AnsiConsole.WriteLine();
                AnsiConsole.Write(new Rule("[blue]Pre-Balance Split[/]").LeftJustified());
                AnsiConsole.WriteLine();
                AnsiConsole.MarkupLine($"[green]✓[/] {(string.IsNullOrEmpty(effectiveDefinition.SplitTime) ? "Stratified split" : "Split by time")}: train={splitResult.TrainRows}, test={splitResult.TestRows}");
                AnsiConsole.MarkupLine("[grey]  Test set is isolated from balancing to prevent data leakage.[/]");
                AnsiConsole.WriteLine();

                allDataFilesUsed.Add(splitResult.TrainFile);
                allDataFilesUsed.Add(splitResult.TestFile);
                testDataFile = splitResult.TestFile;
            }

            if (balanceResult.Applied && balanceResult.BalancedFilePath != null)
            {
                AnsiConsole.WriteLine();
                AnsiConsole.Write(new Rule(balanced.Split is null ? "[blue]Class Balancing[/]" : "[blue]Class Balancing (train only)[/]").LeftJustified());
                AnsiConsole.WriteLine();
                AnsiConsole.MarkupLineInterpolated($"[green]✓[/] {balanceResult.Message}");
                ValueLine.Write(balanced.Split is null ? "[green]>[/] Using balanced data: " : "[green]>[/] Balanced train: ",
                    Path.GetRelativePath(projectRoot, balanceResult.BalancedFilePath));
                if (balanced.TestFile is { } cleanTest)
                    ValueLine.Write("[green]>[/] Clean test: ", Path.GetRelativePath(projectRoot, cleanTest));

                var replicationRatio = (double)balanceResult.NewMinorityCount / balanceResult.OriginalMinorityCount;
                if (replicationRatio > 10)
                    AnsiConsole.MarkupLine($"[yellow]Warning:[/] Minority class replicated {replicationRatio:F0}x in train set.");
                AnsiConsole.WriteLine();

                allDataFilesUsed.Add(balanceResult.BalancedFilePath);
            }
            else if (!string.IsNullOrEmpty(balanceResult.Message))
            {
                AnsiConsole.MarkupLineInterpolated($"[grey]Balance:[/] {balanceResult.Message}");
            }
            resolvedDataFile = balanced.TrainFile;
        }

        // Rows the caller set apart are the test rows. Not where the data file went through scripts of the project's own, which the held-out
        // rows did not, nor where the project holds whole groups or the latest rows out: the split is then made here as for any training.
        if (heldOut is not null && testDataFile is null && string.IsNullOrEmpty(effectiveDefinition.SplitGroup) && string.IsNullOrEmpty(effectiveDefinition.SplitTime)
            && !preprocessingEngine.HasPreprocessingScripts())
        {
            testDataFile = await HeldOutRows.ForTrainingAsync(heldOut, resolvedDataFile, appliedPrepSteps, effectiveDefinition.Label, effectiveDefinition.Weight, effectiveDefinition.Task);
            // The caller decides between models on these rows: one that had learned them would win on them without being better.
            if (testDataFile is not null && effectiveDefinition.RefitFull == true)
            {
                Notices.Narrate("No final fit on every row: the rows tested on are the ones this model is then compared with production on, and it must not have learned them.");
                effectiveDefinition.RefitFull = false;
            }
        }

        return new PreparedData(resolvedDataFile, testDataFile, allDataFilesUsed, preFeaturizer, preFeaturizerColumns, appliedPrepSteps, scriptsThatChangedValues, null);
    }

    /// <summary>Fits under the progress display and returns the result; null when training produced none.</summary>
    private static async Task<TrainingResult?> RunTrainingAsync(
        TrainingEngine trainingEngine, TrainingConfig trainingConfig, string resolvedModelName, TrainJsonEmitter? events,
        CancellationToken cancellationToken)
    {
        TrainingResult? result = null;
        TrainingProgress? lastAutoTimeEvent = null;

        await AnsiConsole.Progress()
            .AutoClear(false)
            .HideCompleted(false)
            .Columns(
                new TaskDescriptionColumn(),
                new ProgressBarColumn(),
                new PercentageColumn(),
                new ElapsedTimeColumn())
            .StartAsync(async ctx =>
            {
                var progressTask = ctx.AddTask(TrainingProgressTracker.StartDescription(resolvedModelName), maxValue: 100);

                var progressTracker = new TrainingProgressTracker(trainingConfig.TimeLimitSeconds);

                var progress = new Progress<TrainingProgress>(p =>
                {
                    if (p.Phase.HasValue)
                    {
                        events?.Phase(p);
                        // The post-run probe summary keys off the last *probe* phase; the
                        // window boundaries (MainStart/Complete) every run now reports would
                        // otherwise overwrite it and silently drop the summary.
                        if (p.Phase is TrainingPhase.ProbeStart or TrainingPhase.ProbeComplete
                                     or TrainingPhase.ProbeConverged)
                            lastAutoTimeEvent = p;
                        progressTracker.EnterPhase(p);
                        progressTask.Description =
                            progressTracker.PhaseDescription(p, resolvedModelName) ?? progressTask.Description;
                        if (TrainingProgressTracker.FitPercent(p) is { } fitPercent)
                            progressTask.Value = fitPercent;
                        return;
                    }

                    events?.Trial(p);

                    progressTask.Description = TrainingProgressTracker.TrialDescription(p);

                    if (progressTracker.PercentFor(p) is { } percent)
                        progressTask.Value = percent;
                });

                result = await trainingEngine.TrainAsync(trainingConfig, progress, cancellationToken);
                progressTask.Value = 100;
                progressTask.StopTask();
            });

        // Display auto-time phase summary after progress bar completes
        if (lastAutoTimeEvent?.Phase == TrainingPhase.ProbeComplete)
        {
            TrainPresenter.DisplayProbeResult(
                lastAutoTimeEvent.ProbeTimeSeconds,
                lastAutoTimeEvent.Metric,
                lastAutoTimeEvent.TrialNumber,
                lastAutoTimeEvent.FinalTimeSeconds);
            AnsiConsole.WriteLine();
        }
        else if (lastAutoTimeEvent?.Phase == TrainingPhase.ProbeConverged)
        {
            TrainPresenter.DisplayProbeConverged(
                lastAutoTimeEvent.ProbeTimeSeconds,
                lastAutoTimeEvent.Metric);
            AnsiConsole.WriteLine();
        }

        return result;
    }

    /// <summary>
    /// The automatic promotion and what is said about it: the comparison with production, the gate's verdict
    /// and the threshold it applied, and the matching event for a stream consumer.
    /// </summary>
    private static async Task AutoPromoteAndReportAsync(
        string resolvedModelName, TrainingResult result, TrainingConfig trainingConfig,
        FileSystemManager fileSystem, ProjectDiscovery projectDiscovery, ExperimentStore experimentStore,
        TrainJsonEmitter? events)
    {
        AnsiConsole.WriteLine();
        var modelRegistry = new ModelRegistry(fileSystem, projectDiscovery, experimentStore);
        var primaryMetric = trainingConfig.CanonicalMetric;

        // Get current production model for comparison
        var production = await modelRegistry.GetProductionAsync(resolvedModelName, CancellationToken.None);

        // Show comparison if production model exists
        if (production?.Metrics != null && result.Metrics != null)
        {
            var testFile = ProjectDataFiles.Resolve(
                DatasetRole.Test, await new ConfigLoader(fileSystem, projectDiscovery).LoadUserConfigAsync(),
                projectDiscovery.FindRoot(), new DatasetDiscovery(fileSystem)).Path;
            TrainPresenter.DisplayProductionComparison(
                result, production,
                TrainPresenter.EvaluateAgainstProductionLine(result.ExperimentId, testFile is not null, resolvedModelName));
        }

        var decision = await modelRegistry.AutoPromoteAsync(
            resolvedModelName,
            result.ExperimentId,
            primaryMetric,
            new MLoop.Ops.Interfaces.PromotionOrigin(MLoop.Ops.Interfaces.PromotionVia.Cli),
            CancellationToken.None);
        var promoted = decision.Promote;

        // Resolve class count for quality gate threshold
        int? classCount = null;
        double? majorityClassRatio = null;
        string? gateRefusal = null;
        string? incomparable = null;
        // The label's shape (class count, majority share) is read for every run: the floor the gate applied is made of it, and
        // a promoted model's score is judged against that floor too (a few points above it on a few hundred rows is noise).
        try
        {
            var expData = await experimentStore.LoadAsync(resolvedModelName, result.ExperimentId, CancellationToken.None);
            var labelSchema = expData.Config?.InputSchema?.Columns?
                .FirstOrDefault(s => s.Name.Equals(trainingConfig.LabelColumn, StringComparison.OrdinalIgnoreCase));
            if (labelSchema?.UniqueValueCount > 0)
                classCount = labelSchema.UniqueValueCount;
            // Read alongside the class count so the threshold shown is the one the gate
            // applied — a display that omits it would understate why the model was held.
            majorityClassRatio = labelSchema?.MajorityClassRatio;

            if (!promoted)
            {
                gateRefusal = ModelRegistry.QualityGateRefusal(expData, primaryMetric);
                incomparable = await modelRegistry.IncomparableWithProductionAsync(resolvedModelName, expData, production);
            }
        }
        catch (Exception) { /* schema unavailable, use default threshold */ }

        // Display the threshold the gate actually applied: resolve "auto"/aliases to the
        // canonical key first (matches ShouldPromoteAsync), so image tasks show their 1/N
        // floor instead of a blank.
        var displayMetricKey = result.Metrics != null
            ? MetricPolicy.ResolveCanonicalMetricKey(primaryMetric, trainingConfig.Task, result.Metrics.Keys)
            : null;
        var floor = displayMetricKey != null
            ? MetricPolicy.FloorOf(displayMetricKey, classCount, majorityClassRatio, result.Baseline)
            : null;
        // Report the resolved key, not the raw request: the presenter both names the metric
        // in its messages and looks it up in result.Metrics. An unresolved sentinel made
        // every TryGetValue miss, so the staging *reason* silently vanished instead of
        // being shown.
        TrainPresenter.DisplayPromotionResult(promoted, displayMetricKey ?? primaryMetric, result, production, floor, majorityClassRatio, gateRefusal, incomparable, decision.PolicyRefusal, decision.SameRows, decision.RecordedScores);

        events?.Promotion(result.ExperimentId, promoted, decision.KeptReason);

        // Promoted or not, a model that ranks but answers one class at its threshold is told so.
        if (result.Metrics != null && MetricPolicy.SingleClassAtThreshold(result.Metrics) is { } gateWarning)
            WarningConsole.Warn($"Quality: {gateWarning}.");

        // A score above the gate's floor by less than the noise of measuring it on this many held-out rows is told so too.
        if (result.Metrics != null && displayMetricKey != null && result.Metrics.TryGetValue(displayMetricKey, out var heldOutScore)
            && MetricPolicy.IndistinguishableFromTheFloor(displayMetricKey, heldOutScore, floor?.Value, result.TestRows) is { } chanceWarning)
            WarningConsole.Warn($"Quality: {chanceWarning}.");
    }
}
