using System.CommandLine;
using Microsoft.ML;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.DataQuality;
using MLoop.Core.Diagnostics;
using MLoop.Core.Evaluation;
using MLoop.Core.Hooks;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Extensibility;
using MLoop.Extensibility.Hooks;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop train - Trains a model using AutoML with multi-model support
/// </summary>
public static partial class TrainCommand
{
    public static Command Create()
    {
        var dataFileArg = new Argument<string?>("data-file")
        {
            Description = "Path to training data (defaults to datasets/train.csv if omitted)",
            Arity = ArgumentArity.ZeroOrOne
        };

        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = $"Model name (default: '{ConfigDefaults.DefaultModelName}')"
        };

        var labelOption = new Option<string?>("--label", "-l")
        {
            Description = "Name of the label column"
        };

        var taskOption = new Option<string?>("--task", "-t")
        {
            Description = $"ML task type ({TaskTypes.Listed})"
        };

        var timeOption = new Option<int?>("--time")
        {
            Description = "Training time limit in seconds"
        };

        var maxTrialsOption = new Option<int?>("--max-trials")
        {
            Description = "Stop the trainer search after this many trials (within --time) — the same search on a fast machine and a slow one"
        };

        var trainersOption = new Option<string?>("--trainers")
        {
            Description = "Trainers the search tries, separated by commas (e.g. SdcaMaximumEntropy,LightGbm); without it, every trainer of the task. A name it does not have is refused with the ones it has"
        };

        var settingsFromOption = new Option<string?>("--settings-from")
        {
            Description = "Train the trainer and hyperparameters an earlier run settled on instead of searching again: an experiment id, or 'production'. One validated fit and its refit, so a table trained again every month takes minutes less; binary, multiclass and regression"
        };

        var epochsOption = new Option<int?>("--epochs")
        {
            Description = "Epochs a deep-learning task trains for (default 10) — the time limit does not shorten such a fit; text, sentence-similarity, NER, question-answering and object-detection tasks"
        };

        var metricOption = new Option<string?>("--metric")
        {
            Description = "Optimization metric (accuracy, auc, f1, r_squared, etc.). Default auto: AUC for binary classification (searched, recorded and judged for promotion), log-loss search judged on macro accuracy for multiclass, the task's primary metric otherwise"
        };

        var testSplitOption = new Option<double?>("--test-split")
        {
            Description = "Test data split ratio (0.0-1.0)"
        };

        var noPromoteOption = new Option<bool>("--no-promote")
        {
            Description = "Skip automatic promotion to production",
            DefaultValueFactory = _ => false
        };

        var analyzeDataOption = new Option<bool>("--analyze-data")
        {
            Description = "Analyze data quality without training (shows preprocessing recommendations)",
            DefaultValueFactory = _ => false
        };

        var generateScriptOption = new Option<string?>("--generate-script")
        {
            Description = "Generate preprocessing script from data quality analysis at specified path"
        };

        var autoMergeOption = new Option<bool>("--auto-merge")
        {
            Description = "Automatically detect and merge CSV files with same schema in datasets/ directory",
            DefaultValueFactory = _ => false
        };

        var dropMissingLabelsOption = new Option<bool?>("--drop-missing-labels")
        {
            Description = "Drop rows with missing label values (default: true wherever the label is a target to learn; "
                + "a time series keeps its rows)"
        };

        var dataOption = new Option<string[]?>("--data", "-d")
        {
            Description = "Path(s) to training data file(s). Supports external paths and multiple files for auto-merge",
            AllowMultipleArgumentsPerToken = true
        };

        var noAutoTimeOption = new Option<bool>("--no-auto-time")
        {
            Description = "Disable automatic time estimation (use default 300s)",
            DefaultValueFactory = _ => false
        };

        var autoTimeOption = new Option<bool>("--auto-time")
        {
            Description = "Force automatic time estimation based on data size, overriding any time_limit_seconds set in mloop.yaml",
            DefaultValueFactory = _ => false
        };

        var balanceOption = new Option<string?>("--balance")
        {
            Description = "Class balancing strategy: 'auto' (balance to 10:1 if ratio > 10:1), 'none' (no balancing), or target ratio (e.g., '5' for 5:1). Use without value for 'auto'.",
            Arity = ArgumentArity.ZeroOrOne
        };
        var weightOption = new Option<string?>("--weight")
        {
            Description = "Column that weights the rows (relative frequency, e.g. 1/π for sampled labels); never a feature. Binary, multiclass and regression"
        };
        var splitGroupOption = new Option<string?>("--split-group")
        {
            Description = "Column that says which lot, machine or person a row belongs to: its values are held out whole, so the score is for ones the model has not seen; never a feature. Binary, multiclass and regression. Saved to mloop.yaml (split_group)"
        };
        var presentRuleOption = new Option<string?>("--present-rule")
        {
            Description = "How the answer is decided today, e.g. \"ng if pressure / temperature > 0.27\" (a regression: the expression that gives the number). It is scored on the held-out rows beside the model, and a model that is not clearly better is not promoted. Binary classification and regression. Saved to mloop.yaml (present_rule)"
        };
        var splitTimeOption = new Option<string?>("--split-time")
        {
            Description = "Column that says when a row is from (dates, or numbers that grow with time): the latest rows are held out, so the score is for a later period than the one trained on; never a feature. Binary, multiclass and regression; not with --split-group. Saved to mloop.yaml (split_time)"
        };
        var labelTransformOption = new Option<string?>("--label-transform")
        {
            Description = "What a regression learns in the label's place: 'log', for a label whose sizes lie orders of magnitude apart and whose error matters as a share of it. Answers and metrics stay in the label's own unit; every label must be above zero. Saved to mloop.yaml (label_transform)"
        };
        // For `mloop retrain`, which sets its decision rows apart itself: they are this training's test rows, and all of the data file is learned from.
        var heldOutOption = new Option<string?>("--held-out") { Hidden = true };
        var encoderOption = new Option<string?>("--encoder")
        {
            Description = "Image encoder a picture model reads its images through (an installed encoder's id). image-anomaly: default the only one installed. image-classification: a linear head on the encoder's vectors, no TensorFlow (default: TensorFlow transfer learning)"
        };
        var bankSizeOption = new Option<int?>("--bank-size")
        {
            Description = "The most patches an image-anomaly model's bank holds (default: every patch of the images; with a limit, a greedy k-center coreset keeps the patches that cover what the images showed, chosen with a fixed seed)"
        };
        var inputContractOption = new Option<string?>("--input-contract")
        {
            Description = "Your name for how the training rows were prepared (e.g. the version of your own preprocessing), kept with the experiment. " +
                          "'mloop predict --input-contract' and POST /predict refuse rows prepared under another one, and warn when only one side names it"
        };
        var portableOption = new Option<bool>("--portable")
        {
            Description = "Train only with steps ONNX can express, so 'mloop export onnx' can export the model (text columns use character n-grams). Binary, multiclass and regression"
        };
        var allowUnreadTextOption = new Option<bool>(MLoop.Core.DeepLearning.TextTaskInput.AllowOption)
        {
            Description = "Train a text task (text-classification, sentence-similarity, ner, question-answering) on text the model cannot read — mostly letters above Latin-1, such as Korean. Refused without it: the model would learn from the digits and punctuation left over"
        };
        var ensembleOption = new Option<bool>("--ensemble")
        {
            Description = "Answer with a weighted blend of the best trials when it scores better out of fold, also where --time is under 20 seconds: from 20 on that is the default (binary and multiclass classification and regression)"
        };
        var noEnsembleOption = new Option<bool>("--no-ensemble")
        {
            Description = "Keep the single best trial, never a blend: a smaller model file that answers sooner, and as a rule errs more. Same as `ensemble: false`"
        };
        var refitFullOption = new Option<bool>("--refit-full")
        {
            Description = "Once the model is measured, fit the same trainer and settings again on every row, the held-out ones included, and save that model (binary, multiclass and regression). The metrics stay those of the model fitted without them. Takes one more fit after the time limit. The default with --split-time, whose held-out rows are the latest"
        };
        var noRefitFullOption = new Option<bool>("--no-refit-full")
        {
            Description = "Save the model the metrics were measured on, which has not learned the held-out rows - with --split-time, the latest ones. Same as `refit_full: false`"
        };
        var groupColumnOption = new Option<string?>("--group-column")
        {
            Description = "Group column for ranking task (groups rows into query contexts)"
        };

        var userColumnOption = new Option<string?>("--user-column")
        {
            Description = "User column for the recommendation task (who rated)"
        };
        var itemColumnOption = new Option<string?>("--item-column")
        {
            Description = "Item column for the recommendation task (what was rated)"
        };

        var maxRowsOption = new Option<int?>("--max-rows")
        {
            Description = "Maximum training rows. Data exceeding this is auto-sampled (random for regression/anomaly, stratified for classification)"
        };

        var samplingStrategyOption = new Option<string?>("--sampling-strategy")
        {
            Description = $"Sampling strategy when --max-rows is used: {string.Join(" or ", SamplingStrategies.Names.Select(n => $"'{n}'"))} (default: task-aware)"
        };

        var samplingStrategyAliasOption = new Option<string?>("--sampling")
        {
            Description = "Alias for --sampling-strategy"
        };
        samplingStrategyAliasOption.Hidden = true;

        var seedOption = new Option<int?>("--seed")
        {
            Description = "Random seed for sampling reproducibility (default: 42)"
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit newline-delimited JSON events (phase/trial/warning/result/promotion/error) on stdout instead of the rich display",
            DefaultValueFactory = _ => false
        };

        var command = new Command("train", "Train a model by searching ML.NET trainers in a time budget");
        command.Arguments.Add(dataFileArg);
        command.Options.Add(nameOption);
        command.Options.Add(labelOption);
        command.Options.Add(taskOption);
        command.Options.Add(timeOption);
        command.Options.Add(maxTrialsOption);
        command.Options.Add(trainersOption);
        command.Options.Add(settingsFromOption);
        command.Options.Add(epochsOption);
        command.Options.Add(metricOption);
        command.Options.Add(testSplitOption);
        command.Options.Add(noPromoteOption);
        command.Options.Add(allowUnreadTextOption);
        command.Options.Add(analyzeDataOption);
        command.Options.Add(generateScriptOption);
        command.Options.Add(autoMergeOption);
        command.Options.Add(dropMissingLabelsOption);
        command.Options.Add(dataOption);
        command.Options.Add(noAutoTimeOption);
        command.Options.Add(autoTimeOption);
        command.Options.Add(balanceOption);
        command.Options.Add(groupColumnOption);
        command.Options.Add(userColumnOption);
        command.Options.Add(itemColumnOption);
        command.Options.Add(weightOption);
        command.Options.Add(splitGroupOption);
        command.Options.Add(presentRuleOption);
        command.Options.Add(splitTimeOption);
        command.Options.Add(labelTransformOption);
        command.Options.Add(heldOutOption);
        command.Options.Add(encoderOption);
        command.Options.Add(bankSizeOption);
        command.Options.Add(portableOption);
        command.Options.Add(inputContractOption);
        command.Options.Add(ensembleOption);
        command.Options.Add(noEnsembleOption);
        command.Options.Add(refitFullOption);
        command.Options.Add(noRefitFullOption);
        command.Options.Add(maxRowsOption);
        command.Options.Add(samplingStrategyOption);
        command.Options.Add(samplingStrategyAliasOption);
        command.Options.Add(seedOption);
        command.Options.Add(jsonOption);
        var recordsOption = DataFileOptions.Records();
        command.Options.Add(recordsOption);

        command.SetAction((parseResult, cancellationToken) =>
        {
            var dataFile = parseResult.GetValue(dataFileArg);
            var name = parseResult.GetValue(nameOption);
            var label = parseResult.GetValue(labelOption);
            var task = parseResult.GetValue(taskOption);
            var time = parseResult.GetValue(timeOption);
            var metric = parseResult.GetValue(metricOption);
            var testSplit = parseResult.GetValue(testSplitOption);
            var noPromote = parseResult.GetValue(noPromoteOption);
            var analyzeData = parseResult.GetValue(analyzeDataOption);
            var generateScript = parseResult.GetValue(generateScriptOption);
            var autoMerge = parseResult.GetValue(autoMergeOption);
            var dropMissingLabels = parseResult.GetValue(dropMissingLabelsOption);
            var dataPaths = parseResult.GetValue(dataOption);
            var noAutoTime = parseResult.GetValue(noAutoTimeOption);
            var autoTime = parseResult.GetValue(autoTimeOption);
            var balance = parseResult.GetValue(balanceOption);
            var groupColumn = parseResult.GetValue(groupColumnOption);
            var userColumn = parseResult.GetValue(userColumnOption);
            var itemColumn = parseResult.GetValue(itemColumnOption);
            var maxRows = parseResult.GetValue(maxRowsOption);
            var samplingStrategy = parseResult.GetValue(samplingStrategyOption) ?? parseResult.GetValue(samplingStrategyAliasOption);
            var seed = parseResult.GetValue(seedOption);
            var json = parseResult.GetValue(jsonOption);
            // Handle --balance without argument: default to "auto"
            if (balance == null && parseResult.Tokens.Any(t => t.Value == "--balance" || t.Value == "-b"))
            {
                balance = "auto";
            }
            return ExecuteAsync(dataFile, name, label, task, time, metric, testSplit, noPromote, analyzeData, generateScript, autoMerge, dropMissingLabels, dataPaths, noAutoTime, autoTime, balance, groupColumn, maxRows, samplingStrategy, seed, json, parseResult.GetValue(recordsOption), parseResult.GetValue(weightOption), parseResult.GetValue(portableOption), parseResult.GetValue(encoderOption), parseResult.GetValue(bankSizeOption), parseResult.GetValue(maxTrialsOption), parseResult.GetValue(epochsOption), parseResult.GetValue(ensembleOption), parseResult.GetValue(noEnsembleOption), userColumn, itemColumn, parseResult.GetValue(allowUnreadTextOption), parseResult.GetValue(inputContractOption), parseResult.GetValue(splitGroupOption), parseResult.GetValue(splitTimeOption), parseResult.GetValue(labelTransformOption), parseResult.GetValue(heldOutOption), parseResult.GetValue(trainersOption), parseResult.GetValue(settingsFromOption), parseResult.GetValue(presentRuleOption), parseResult.GetValue(refitFullOption), parseResult.GetValue(noRefitFullOption), cancellationToken);
        });

        return command;
    }

    /// <summary>The exit code of a command ended by Ctrl-C (128 + SIGINT), as shells report it.</summary>
    internal const int StoppedByUserExitCode = 130;

    /// <summary>How long a stopped training has to leave the fit it is in and record what it finished before the process ends anyway.</summary>
    internal static readonly TimeSpan StopGrace = TimeSpan.FromSeconds(15);

    private static async Task<int> ExecuteAsync(
        string? dataFile,
        string? modelName,
        string? label,
        string? task,
        int? time,
        string? metric,
        double? testSplit,
        bool noPromote,
        bool analyzeData,
        string? generateScript,
        bool autoMerge,
        bool? dropMissingLabels,
        string[]? dataPaths,
        bool noAutoTime,
        bool autoTime,
        string? balance,
        string? groupColumn,
        int? maxRows = null,
        string? samplingStrategy = null,
        int? seed = null,
        bool json = false,
        string? records = null,
        string? weight = null,
        bool portable = false,
        string? encoder = null,
        int? bankSize = null,
        int? maxTrials = null,
        int? epochs = null,
        bool ensemble = false,
        bool noEnsemble = false,
        string? userColumn = null,
        string? itemColumn = null,
        bool allowUnreadText = false,
        string? inputContract = null,
        string? splitGroup = null,
        string? splitTime = null,
        string? labelTransform = null,
        string? heldOut = null,
        string? trainers = null,
        string? settingsFrom = null,
        string? presentRule = null,
        bool refitFull = false,
        bool noRefitFull = false,
        CancellationToken cancellationToken = default)
    {
        // --json reserves stdout for the event stream: every renderer and narrator in the training
        // path is silenced for the duration, and the real stdout is handed to the emitter. Disposed
        // in the finally below so the console is restored even on the error paths.
        using var machineOutput = json ? new MachineOutputScope() : null;
        var events = machineOutput is null ? null : new TrainJsonEmitter(machineOutput.Stdout);
        if (machineOutput is not null && events is not null)
        {
            // Every failure path in this command already ends at the stderr diagnostics sink — one
            // top-level catch plus a dozen validation early-returns. Hooking the sink emits the error
            // event from all of them instead of tagging each return site.
            machineOutput.ErrorSink = events.Error;
            machineOutput.WarningSink = events.Warning;
        }
        using var working = events?.SayWhileWorking(TrainJsonEmitter.Quiet, () => Environment.CpuUsage.TotalTime);

        // The task, once resolved, so a failure's advice can fit it.
        string? failedTask = task;

        try
        {
            if (SamplingStrategies.Refusal(samplingStrategy) is { } unknownStrategy)
            {
                ErrorConsole.Error(Markup.Escape(unknownStrategy), SamplingStrategies.RefusalTip);
                return 1;
            }
            if (MLoop.Core.Models.InputContract.Refusal(inputContract, "--input-contract") is { } contractRefusal)
            {
                ErrorConsole.Error(Markup.Escape(contractRefusal));
                return 1;
            }

            if (ensemble && noEnsemble)
            {
                ErrorConsole.Error("--ensemble asks for a blend and --no-ensemble for none; give one of them.");
                return 1;
            }

            if (refitFull && noRefitFull)
            {
                ErrorConsole.Error("--refit-full asks for a final fit on every row and --no-refit-full for none; give one of them.");
                return 1;
            }

            // Initialize components
            var fileSystem = new FileSystemManager();
            var projectDiscovery = new ProjectDiscovery(fileSystem);

            var setup = await ResolveSetupAsync(
                modelName, label, task, time, maxTrials, trainers, epochs, metric, testSplit, groupColumn, weight, balance, portable, noEnsemble ? false : ensemble ? true : null, noRefitFull ? false : refitFull ? true : null, encoder, bankSize,
                userColumn, itemColumn, splitGroup, presentRule, splitTime, labelTransform, fileSystem, projectDiscovery, resolved => failedTask = resolved);
            if (setup is null)
                return 1;
            var (projectRoot, resolvedModelName, configLoader, userConfig, effectiveDefinition, requiresLabel) = setup;

            // Before the data is read: a run told to take settings that are not there does not start.
            TrainerDescriptor? fixedSettings = null;
            if (!string.IsNullOrWhiteSpace(settingsFrom))
            {
                string[] searching = [.. maxTrials is not null ? ["--max-trials"] : Array.Empty<string>(), .. !string.IsNullOrWhiteSpace(trainers) ? ["--trainers"] : Array.Empty<string>(),
                    .. ensemble ? ["--ensemble"] : Array.Empty<string>(), .. autoTime ? ["--auto-time"] : Array.Empty<string>()];
                if (searching.Length > 0)
                {
                    ErrorConsole.Error($"--settings-from trains one recorded setting without a search, so {string.Join(", ", searching)} would do nothing; leave one or the other out.");
                    return 1;
                }
                var store = new ExperimentStore(fileSystem, projectDiscovery);
                var (settings, from, refusal) = await RecordedSettings.OfAsync(
                    store, new ModelRegistry(fileSystem, projectDiscovery, store), resolvedModelName, settingsFrom, effectiveDefinition.Task, cancellationToken);
                if (refusal is not null)
                {
                    ErrorConsole.Error(Markup.Escape(refusal), "Train without --settings-from to search.");
                    return 1;
                }
                fixedSettings = settings;
                AnsiConsole.MarkupLine($"[green]>[/] No search: the settings of [cyan]{Markup.Escape(from!)}[/] — {Markup.Escape(settings!.Display)}");
            }

            var datasetDiscovery = new DatasetDiscovery(fileSystem);
            var isDirectoryBased = DataLoaderFactory.IsDirectoryBased(effectiveDefinition.Task);

            // Options that shape a table's rows do nothing to a directory of images; say so rather than let them be believed.
            var tableOnly = new List<string>();
            if (maxRows is not null) tableOnly.Add("--max-rows");
            if (!string.IsNullOrEmpty(samplingStrategy)) tableOnly.Add("--sampling-strategy");
            if (seed is not null) tableOnly.Add("--seed");
            if (!string.IsNullOrEmpty(records)) tableOnly.Add("--records");
            if (autoMerge) tableOnly.Add("--auto-merge");
            if (dropMissingLabels is not null) tableOnly.Add("--drop-missing-labels");
            if (analyzeData) tableOnly.Add("--analyze-data");
            if (!string.IsNullOrEmpty(generateScript)) tableOnly.Add("--generate-script");
            if (dataPaths is { Length: > 1 }) tableOnly.Add("--data with several paths");
            if (TrainingInput.TableOnlyOptionsRefusal(effectiveDefinition.Task, tableOnly) is { } tableOnlyRefusal)
            {
                ErrorConsole.Error(tableOnlyRefusal);
                return 1;
            }

            // Before the data is read or an experiment made: a run whose runtime or encoder is missing cannot start.
            if (!analyzeData && TrainingInput.RuntimeRefusal(effectiveDefinition.Task, effectiveDefinition.Encoder) is { } notRunnable)
            {
                ErrorConsole.Error(Markup.Escape(notRunnable.Message), Markup.Escape(notRunnable.Hint ?? ""));
                return 1;
            }
            if (!analyzeData && TrainingInput.EncoderColumnsRefusal(effectiveDefinition) is { } encoderMissing)
            {
                ErrorConsole.Error(Markup.Escape(encoderMissing.Message), Markup.Escape(encoderMissing.Hint ?? ""));
                return 1;
            }

            var mergedSources = new List<string>();
            var resolvedDataFile = await ResolveDataFileAsync(
                effectiveDefinition, dataFile, dataPaths, autoMerge, autoTime, noAutoTime, time, records,
                projectRoot, userConfig, fileSystem, datasetDiscovery, mergedSources, resolvedModelName);
            if (resolvedDataFile is null)
                return 1;

            // Every step below may swap resolvedDataFile for a converted, flattened or split copy;
            // what the user is told they trained on is still the file they named.
            var sourceDataFile = resolvedDataFile;

            // The prepared tabular file, its held-out test file when a pre-balance split made one, and
            // every file the run touched (read by the unused-data scan after training). A directory of
            // images skips the tabular preparation.
            string? testDataFile = null;
            var allDataFilesUsed = new List<string> { resolvedDataFile };
            IEstimator<ITransformer>? preFeaturizer = null;
            List<string> preFeaturizerColumns = new();
            List<PrepStep> appliedPrepSteps = new();
            List<ScriptRecord>? preprocessScripts = null;

            if (!isDirectoryBased)
            {
                var prepared = await PrepareTabularDataAsync(
                    resolvedDataFile, effectiveDefinition, projectRoot, records, maxRows, samplingStrategy, seed,
                    dropMissingLabels, analyzeData, generateScript, balance, events, allowUnreadText, heldOut);
                if (prepared.ExitCode is { } exitCode)
                    return exitCode;
                resolvedDataFile = prepared.DataFile;
                testDataFile = prepared.TestDataFile;
                allDataFilesUsed = prepared.AllDataFilesUsed;
                preFeaturizer = prepared.PreFeaturizer;
                preFeaturizerColumns = prepared.PreFeaturizerColumns;
                appliedPrepSteps = prepared.AppliedPrepSteps;
                preprocessScripts = prepared.PreprocessScripts;
            }

            // Display data summary (CSV row/column counts — not applicable to an image directory)
            if (!isDirectoryBased)
                TrainPresenter.DisplayDataSummary(resolvedDataFile, effectiveDefinition.Label, sourceDataFile);

            // Determine auto-time eligibility:
            // - If --auto-time was explicitly specified, force auto-time even when mloop.yaml
            //   sets time_limit_seconds (the project-workflow opt-in; contradictions already rejected above).
            // - If --time was explicitly specified, use that value (no auto-time)
            // - If --no-auto-time was specified, use default 300s (no auto-time)
            // - If a trial limit is set (--max-trials / training.max_trials), no auto-time: the time is its ceiling
            // - If neither --time nor yaml time_limit_seconds is set, enable auto-time
            // A trial limit bounds the work itself — the time is then only its ceiling (the default, or --time):
            // an estimated budget would run the same fixed-seed search twice. Auto-time probing samples CSV rows,
            // which does not apply to image directories. The rule is the one a POST /train job follows.
            var useAutoTime = autoTime
                || (fixedSettings is null && !time.HasValue && !noAutoTime && TrainingInput.EstimatesTheBudget(effectiveDefinition));

            // Display training configuration (auto-time shows an "auto" limit, not the yaml/default seconds,
            // so the summary matches what the engine actually does — honest record vs. actual)
            TrainPresenter.DisplayTrainingConfig(resolvedDataFile, resolvedModelName, effectiveDefinition, testDataFile, useAutoTime, sourceDataFile, balance);

            // Validate label column exists (skip for unsupervised and directory-based tasks)
            if (requiresLabel && !isDirectoryBased)
                await TrainDataValidator.ValidateLabelColumnAsync(resolvedDataFile, effectiveDefinition.Label, resolvedModelName);

            // Initialize training components
            var modelNameResolver = new ModelNameResolver(fileSystem, projectDiscovery, configLoader);
            var experimentStore = new ExperimentStore(fileSystem, projectDiscovery);
            var trainingEngine = new TrainingEngine(
                fileSystem,
                experimentStore,
                projectRoot,
                new NoticeLogger());

            // Ensure model directory structure exists
            await modelNameResolver.EnsureModelDirectoryAsync(resolvedModelName);

            var trainingConfig = ModelTrainingConfig.From(
                effectiveDefinition,
                resolvedModelName,
                Path.GetFullPath(resolvedDataFile),
                effectiveDefinition.Training?.TimeLimitSeconds ?? ConfigDefaults.DefaultTimeLimitSeconds,
                testDataFile != null ? 0 : (effectiveDefinition.Training?.TestSplit ?? ConfigDefaults.DefaultTestSplit),
                testDataFile != null ? Path.GetFullPath(testDataFile) : null,
                useAutoTime,
                preFeaturizer,
                preFeaturizerColumns,
                appliedPrepSteps);
            if (fixedSettings is not null)
                trainingConfig = trainingConfig with { Fixed = fixedSettings, Trainers = null, MaxTrials = null, Ensemble = false };
            trainingConfig = trainingConfig with
            {
                SourceDataFile = Path.GetFullPath(sourceDataFile),
                InputContract = MLoop.Core.Models.InputContract.Normalize(inputContract),
                PreprocessScripts = preprocessScripts,
            };
            // A directory of images is not a file to balance up front: the trainer oversamples its own training split.
            if (DataLoaderFactory.IsDirectoryBased(trainingConfig.Task) && ClassBalance.Requested(balance))
                trainingConfig = trainingConfig with { Balance = balance };

            // The project's pre- and post-train hooks run inside TrainingEngine, the one place for
            // `mloop train` and `POST /train` alike. They used to run here as well, so each ran twice.

            // If auto-time, display static estimate before progress bar starts. A fit that takes no
            // budget (deep learning, time series) would have an estimate describing time nothing uses.
            if (useAutoTime && TrainingRunner.TimeBudgetUnused(trainingConfig.Task) is null)
            {
                var (rowCount, colCount, hasText, classCount) = TrainingEngine.CollectDataStats(
                    trainingConfig.DataFile, trainingConfig.LabelColumn, trainingConfig.Task);
                var staticEstimate = TimeEstimator.EstimateStatic(rowCount, colCount, trainingConfig.Task, classCount, hasText);
                TrainPresenter.DisplayAutoTimeEstimate(staticEstimate, rowCount, colCount, trainingConfig.Task, classCount);
                AnsiConsole.WriteLine();
            }

            // Train with progress display
            var result = await RunTrainingAsync(trainingEngine, trainingConfig, resolvedModelName, events, cancellationToken);

            if (result == null)
            {
                ErrorConsole.Error($"Training failed for model '[cyan]{resolvedModelName}[/]'");
                ErrorConsole.Out.WriteLine();
                ErrorConsole.Out.MarkupLine("[yellow]Suggestions:[/]");
                ErrorConsole.Out.MarkupLine("  [blue]>[/] Try increasing the time limit: [cyan]--time 120[/]");
                ErrorConsole.Out.MarkupLine("  [blue]>[/] Check data quality: [cyan]mloop analyze profile <data-file>[/]");
                ErrorConsole.Out.MarkupLine("  [blue]>[/] Verify label column exists and has valid values");
                return 1;
            }

            // Sync mloop.yaml if CLI overrode label or task
            await SyncYamlConfigAsync(configLoader, userConfig, resolvedModelName, effectiveDefinition, label, task, groupColumn, userColumn, itemColumn, splitGroup, presentRule, splitTime, labelTransform);

            // Emitted here, before auto-promote: the experiment is finished and recorded at this
            // point. A promotion that fails afterwards adds an error event and a non-zero exit, so a
            // consumer must not read "a result arrived" as "the command succeeded" — the exit code
            // is what says that.
            events?.Result(result, resolvedModelName);

            // Display results
            TrainPresenter.DisplayResults(result, resolvedModelName, promotionFollows: !noPromote, records, effectiveDefinition.Task,
                trainingConfig.WeightColumn);

            // T4.4: Performance diagnostics
            var performanceDiagnostics = new PerformanceDiagnostics();
            var diagnosticResult = performanceDiagnostics.Analyze(
                trainingConfig.Task,
                result.Metrics,
                rowCount: (int)Math.Min(result.RowCount, int.MaxValue),
                baseline: result.Baseline);

            TrainPresenter.DisplayDiagnostics(diagnosticResult);

            // The block above is narration, silent in machine mode; its warnings are not. A --json
            // consumer gets each as a warning event, as it gets every other warning of the run.
            foreach (var warning in diagnosticResult.Warnings)
                MachineOutputScope.ReportWarning(Markup.Escape(warning));

            // A post-train hook that refused the model keeps it from being promoted automatically.
            if (noPromote)
            {
                events?.Promotion(result.ExperimentId, promoted: false,
                    $"--no-promote was given — mloop promote {result.ExperimentId} promotes it");
            }
            else if (result.HookRefusal is { } hookRefusal)
            {
                AnsiConsole.WriteLine();
                WarningConsole.Warn(
                    $"Kept in staging: a post-train hook refused it — {hookRefusal}. " +
                    $"[blue]mloop promote {result.ExperimentId}[/] promotes it anyway.");
                events?.Promotion(result.ExperimentId, promoted: false, $"a post-train hook refused it ({hookRefusal})");
            }
            // Auto-promote to production
            else
            {
                await AutoPromoteAndReportAsync(resolvedModelName, result, trainingConfig, fileSystem, projectDiscovery, experimentStore, events);
            }

            // T4.6: Unused data warning - only scan project's datasets/ directory.
            // The scan targets CSV datasets, so skip it for image directory training.
            var datasetsDir = datasetDiscovery.GetDatasetsPath(projectRoot);
            if (!isDirectoryBased && Directory.Exists(datasetsDir))
            {
                // The files evaluate and predict read — by convention, or where mloop.yaml points them — are not
                // unused: training is not what they are for.
                var declaredElsewhere = new List<string>
                {
                    Path.Combine(datasetsDir, ProjectLayout.TestFileName),
                    Path.Combine(datasetsDir, ProjectLayout.PredictFileName),
                };
                if (!string.IsNullOrWhiteSpace(userConfig.Data?.Test))
                    declaredElsewhere.Add(ProjectPaths.Resolve(userConfig.Data.Test, projectRoot));
                if (!string.IsNullOrWhiteSpace(userConfig.Data?.Predict))
                    declaredElsewhere.Add(ProjectPaths.Resolve(userConfig.Data.Predict, projectRoot));

                var unusedDataScanner = new UnusedDataScanner();
                var scanResult = unusedDataScanner.Scan(datasetsDir, allDataFilesUsed.Concat(mergedSources), declaredElsewhere);
                TrainPresenter.DisplayUnusedDataWarning(scanResult);
            }

            return 0;
        }
        catch (MLoop.Core.Storage.InvalidModelNameException ex)
        {
            // A name that cannot be a directory is refused before anything is read or created.
            ErrorConsole.Error(ex.Message, "Choose a name of lowercase letters, digits and single hyphens, e.g. --name my-model.");
            return 1;
        }
        catch (Exception) when (cancellationToken.IsCancellationRequested)
        {
            // Stopped by the user: not a failure to diagnose.
            ErrorConsole.Error("Training was stopped before it finished; no model was saved.",
                "mloop list --all shows the experiment it had begun, with the trials it finished.");
            return StoppedByUserExitCode;
        }
        catch (Exception ex)
        {
            // DisplayTrainingError has existed since 0.28.0 (its CHANGELOG entry describes it as
            // already wired here) but was never actually called from this catch — every training
            // failure rendered through the generic DisplayError instead, losing the model name in
            // the heading and the "mloop analyze"/"mloop status" diagnostic hints the dedicated
            // path was built to add. resolvedModelName is recomputed here (pure function of
            // modelName, safe to redo) since the try-scoped local isn't visible in catch.
            var resolvedModelName = MLoop.Core.Storage.ModelName.Resolve(modelName);
            ErrorSuggestions.DisplayTrainingError(ex, resolvedModelName, dataFile, failedTask);
            return 1;
        }
    }

    /// <summary>
    /// Updates mloop.yaml when CLI-specified label, task, ranking group column, split group or split time differs from the
    /// stored config, so the next command reads the columns this model was trained with.
    /// </summary>
    internal static async Task SyncYamlConfigAsync(
        ConfigLoader configLoader,
        MLoopConfig userConfig,
        string modelName,
        ModelDefinition effectiveDefinition,
        string? cliLabel,
        string? cliTask,
        string? cliGroupColumn = null,
        string? cliUserColumn = null,
        string? cliItemColumn = null,
        string? cliSplitGroup = null,
        string? cliPresentRule = null,
        string? cliSplitTime = null,
        string? cliLabelTransform = null)
    {
        // Only sync if CLI actually overrode something
        if (string.IsNullOrEmpty(cliLabel) && string.IsNullOrEmpty(cliTask) && string.IsNullOrEmpty(cliGroupColumn)
            && string.IsNullOrEmpty(cliUserColumn) && string.IsNullOrEmpty(cliItemColumn) && string.IsNullOrEmpty(cliSplitGroup)
            && string.IsNullOrWhiteSpace(cliPresentRule)
            && string.IsNullOrEmpty(cliSplitTime) && string.IsNullOrEmpty(cliLabelTransform))
            return;

        var yamlModel = userConfig.Models.TryGetValue(modelName, out var m) ? m : null;

        bool needsUpdate = false;
        if (!string.IsNullOrEmpty(cliLabel) && (yamlModel == null || !string.Equals(yamlModel.Label, cliLabel, StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliTask) && (yamlModel == null || !string.Equals(yamlModel.Task, cliTask, StringComparison.OrdinalIgnoreCase)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliGroupColumn) && (yamlModel == null || !string.Equals(yamlModel.GroupColumn, cliGroupColumn, StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliUserColumn) && (yamlModel == null || !string.Equals(yamlModel.UserColumn, cliUserColumn, StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliItemColumn) && (yamlModel == null || !string.Equals(yamlModel.ItemColumn, cliItemColumn, StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliSplitGroup) && (yamlModel == null || !string.Equals(yamlModel.SplitGroup, cliSplitGroup, StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrWhiteSpace(cliPresentRule) && (yamlModel == null || !string.Equals(yamlModel.PresentRule, cliPresentRule.Trim(), StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliSplitTime) && (yamlModel == null || !string.Equals(yamlModel.SplitTime, cliSplitTime, StringComparison.Ordinal)))
            needsUpdate = true;
        if (!string.IsNullOrEmpty(cliLabelTransform) && (yamlModel == null || !string.Equals(yamlModel.LabelTransform, cliLabelTransform, StringComparison.OrdinalIgnoreCase)))
            needsUpdate = true;

        if (!needsUpdate)
            return;

        var changes = new List<(string Key, string Value)>();
        if (yamlModel != null)
        {
            // Update existing model definition
            if (!string.IsNullOrEmpty(cliLabel))
            {
                yamlModel.Label = cliLabel;
                changes.Add(("label", cliLabel));
            }
            if (!string.IsNullOrEmpty(cliTask))
            {
                yamlModel.Task = cliTask;
                changes.Add(("task", cliTask));
            }
            if (!string.IsNullOrEmpty(cliGroupColumn))
            {
                yamlModel.GroupColumn = cliGroupColumn;
                changes.Add(("group_column", cliGroupColumn));
            }
            if (!string.IsNullOrEmpty(cliUserColumn))
            {
                yamlModel.UserColumn = cliUserColumn;
                changes.Add(("user_column", cliUserColumn));
            }
            if (!string.IsNullOrEmpty(cliItemColumn))
            {
                yamlModel.ItemColumn = cliItemColumn;
                changes.Add(("item_column", cliItemColumn));
            }
            if (!string.IsNullOrEmpty(cliSplitGroup))
            {
                yamlModel.SplitGroup = cliSplitGroup;
                changes.Add(("split_group", cliSplitGroup));
            }
            if (!string.IsNullOrWhiteSpace(cliPresentRule))
            {
                yamlModel.PresentRule = cliPresentRule.Trim();
                changes.Add(("present_rule", cliPresentRule.Trim()));
            }
            if (!string.IsNullOrEmpty(cliSplitTime))
            {
                yamlModel.SplitTime = cliSplitTime;
                changes.Add(("split_time", cliSplitTime));
            }
            if (!string.IsNullOrEmpty(cliLabelTransform))
            {
                yamlModel.LabelTransform = cliLabelTransform;
                changes.Add(("label_transform", cliLabelTransform));
            }
        }
        else
        {
            // Create new model definition in yaml
            userConfig.Models[modelName] = new ModelDefinition
            {
                Task = effectiveDefinition.Task,
                Label = effectiveDefinition.Label,
                GroupColumn = effectiveDefinition.GroupColumn,
                UserColumn = effectiveDefinition.UserColumn,
                ItemColumn = effectiveDefinition.ItemColumn,
                SplitGroup = effectiveDefinition.SplitGroup,
                PresentRule = effectiveDefinition.PresentRule,
                SplitTime = effectiveDefinition.SplitTime,
                LabelTransform = effectiveDefinition.LabelTransform,
                Training = effectiveDefinition.Training
            };
        }

        try
        {
            if (!await configLoader.SaveModelAsync(userConfig, modelName, changes))
                WarningConsole.Warn(ConfigLoader.RewrittenWarning);
            var group = string.IsNullOrEmpty(effectiveDefinition.GroupColumn) ? "" : $", group_column={effectiveDefinition.GroupColumn}";
            var users = string.IsNullOrEmpty(effectiveDefinition.UserColumn) ? "" : $", user_column={effectiveDefinition.UserColumn}";
            var items = string.IsNullOrEmpty(effectiveDefinition.ItemColumn) ? "" : $", item_column={effectiveDefinition.ItemColumn}";
            var split = string.IsNullOrEmpty(effectiveDefinition.SplitGroup) ? "" : $", split_group={effectiveDefinition.SplitGroup}";
            var rule = string.IsNullOrEmpty(effectiveDefinition.PresentRule) ? "" : $", present_rule={effectiveDefinition.PresentRule}";
            var time = string.IsNullOrEmpty(effectiveDefinition.SplitTime) ? "" : $", split_time={effectiveDefinition.SplitTime}";
            var learned = string.IsNullOrEmpty(effectiveDefinition.LabelTransform) ? "" : $", label_transform={effectiveDefinition.LabelTransform}";
            var text = $"Updated mloop.yaml: model '{modelName}' → label={effectiveDefinition.Label}, task={effectiveDefinition.Task}{group}{users}{items}{split}{rule}{time}{learned}";
            AnsiConsole.MarkupLine($"[grey]{Markup.Escape(text)}[/]");
        }
        catch (Exception ex)
        {
            AnsiConsole.MarkupLineInterpolated($"[yellow]Warning:[/] Could not update mloop.yaml: {ex.Message}");
        }
    }

    /// <summary>
    /// prep 스텝을 누수 안전하게 라우팅한다. preFeaturizer를 소비하는 태스크
    /// (binary/multiclass/regression)에서만 통계 변환을 preFeaturizer로(fold-내 fit) 보낸다.
    /// 그 외 태스크(clustering/anomaly 등)는 preFeaturizer를 무시하므로 통계 변환을 CSV로 굽고
    /// (적용은 되나 누수) 경고를 남긴다 — 무성 누락 회귀 방지.
    /// 반환: (굽힌 데이터 경로, preFeaturizer, 경고 목록, preFeaturizer 컬럼, 채점할 행에 다시 적용할 스텝).
    /// </summary>
    internal static async Task<(string dataFile, IEstimator<ITransformer>? preFeaturizer, List<string> warnings, List<string> preFeaturizerColumns, List<PrepStep> appliedSteps)>
        ApplyPrepAsync(string dataFile, List<PrepStep> prep, MLContext ctx, string task, string? label = null)
    {
        if (prep.Select(step => PrepStepRules.LabelProblem(step, label)).Append(PrepStepRules.LabelProblem(prep, label)).OfType<string>().FirstOrDefault() is { } labelProblem)
            throw new InvalidOperationException($"prep: {labelProblem}");

        var route = new PrepRouter().Route(ctx, prep, TrainingRunner.SupportsPreFeaturizer(task));

        // A copy of this run's own, not a file beside the user's data: two runs on one file wrote and read one copy.
        var prepOutputPath = ScratchFiles.New("mloop_prep_", ".csv");

        // 통계 변환을 제외한 CSV 스텝만 적용(없으면 원본 경로 유지)
        var outFile = dataFile;
        var applied = new List<PrepStep>();
        if (route.CsvSteps.Count > 0)
        {
            var executor = new DataPipelineExecutor(new NoticeLogger());
            outFile = await executor.ExecuteAsync(dataFile, route.CsvSteps, prepOutputPath, applied);
        }

        return (outFile, route.PreFeaturizer, route.Warnings, route.PreFeaturizerColumns, applied);
    }
}
