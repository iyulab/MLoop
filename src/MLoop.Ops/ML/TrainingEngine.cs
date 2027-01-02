using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Contracts;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Hooks;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Extensibility.Hooks;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.Ops.ML;

/// <summary>
/// Complete training engine that orchestrates AutoML and experiment storage
/// </summary>
public class TrainingEngine : ITrainingEngine
{
    private readonly MLContext _mlContext;
    private readonly IDataProvider _dataLoader;
    private readonly IExperimentStore _experimentStore;
    private readonly IFileSystemManager _fileSystem;
    private readonly TrainingRunner _trainingRunner;
    private readonly HookEngine? _hookEngine;
    private readonly MLoop.Core.Metrics.MetricEngine? _metricEngine;
    private readonly string? _projectRoot;

    public TrainingEngine(
        IFileSystemManager fileSystem,
        IExperimentStore experimentStore,
        string? projectRoot = null,
        ILogger? logger = null)
    {
        _fileSystem = fileSystem ?? throw new ArgumentNullException(nameof(fileSystem));
        _experimentStore = experimentStore ?? throw new ArgumentNullException(nameof(experimentStore));
        _projectRoot = projectRoot;

        // Initialize ML.NET components
        _mlContext = new MLContext(seed: 42);
        _dataLoader = new CsvDataLoader(_mlContext, Notices.Narrate);
        // The runner's warnings go through this CLI's warning seam rather than being narrated by
        // Core: that is what makes them a `Warning:` line for a human and a `warning` event for a
        // consumer. Without it the AUC-fallback chain and the hook failures were console-only, and a
        // --json run never heard about them.
        _trainingRunner = new TrainingRunner(
            _mlContext, _dataLoader,
            warningSink: message => Notices.Warn(message),
            narrationSink: Notices.Narrate);

        // The one place training runs the project's hooks — for `mloop train` and `POST /train` alike.
        if (!string.IsNullOrEmpty(projectRoot))
        {
            _hookEngine = new HookEngine(projectRoot, logger ?? new NoticeLogger());
            _metricEngine = new MLoop.Core.Metrics.MetricEngine(projectRoot, logger ?? new NoticeLogger());
        }
    }

    public async Task<TrainingResult> TrainAsync(
        TrainingConfig config,
        IProgress<TrainingProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var stopwatch = Stopwatch.StartNew();
        var modelName = config.ModelName;
        // What this run warns about is kept with its experiment (metadata.json, report.md), not only shown.
        using var warnings = Notices.Collect();
        // The trials as they finish: a run that fails or is cancelled has no result to read them from.
        var finished = new FinishedTrials(progress);
        progress = finished;
        // A cancelled run stops inside the fit it is running, where ML.NET's training loop checks — not only between
        // steps. The switch is permanent for the context, and the context is this engine's: one per process for
        // `mloop train`, one per job for the server.
        using var stopFits = MLoop.Search.Validation.FitCancellation.Register(_mlContext, cancellationToken);

        // Generate experiment ID for this model
        var experimentId = await _experimentStore.GenerateIdAsync(modelName, cancellationToken);
        var experimentPath = _experimentStore.GetExperimentPath(modelName, experimentId);

        // Track original data file and temp file for cleanup (encoding conversion)
        string originalDataFile = config.DataFile;
        // What the data preparation leaves to clean up (a converted copy, a split directory) and the data's
        // fingerprint are recorded here as they are made, so the finally below sees them on any path.
        var input = new PreparedTrainingInput(config);
        // The budget training was actually granted. A fixed run is granted what it asked for;
        // auto-time replaces the configured value with the budgets it chose (probe, then main when
        // it runs), so the record states what ran rather than a default nobody used.
        var grantedSeconds = new StrongBox<int>(config.TimeLimitSeconds);
        // A fit that ignores its budget (deep learning, time series) would make the probe a whole second
        // training whose result is thrown away — measured: NER ran twice, 1,050 s.
        var autoTimed = config.UseAutoTime
                        && !DataLoaderFactory.IsDirectoryBased(config.Task)
                        && TrainingRunner.TimeBudgetUnused(config.Task) is null;

        try
        {
            // Create experiment directory
            await _fileSystem.CreateDirectoryAsync(experimentPath, cancellationToken);

            await PrepareInputAsync(input, cancellationToken);
            config = input.Config;
            // A metric script may read the search's out-of-fold answers; a project without one keeps none.
            if (_metricEngine?.HasMetrics() == true)
                config = config with { KeepOutOfFold = true };
            var dataFilePath = input.DataFilePath;
            var inputSchema = input.Schema;

            // Execute PreTrain hooks
            _hookEngine?.WarnAboutUnplacedHooks();
            if (_hookEngine != null && _hookEngine.HasHooks(HookType.PreTrain))
            {
                // The training data for the hook, read by the loader training itself uses. A text
                // loader built over column range [0, int.MaxValue] used to stand here; ML.NET refuses
                // that range, so any pre-train hook failed the whole run with "Parameter 'Max'".
                IDataView? trainData = null;
                try
                {
                    trainData = DataLoaderFactory.IsDirectoryBased(config.Task)
                        ? DataLoaderFactory.Create(config.Task, _mlContext).LoadData(dataFilePath, config.LabelColumn, config.Task)
                        : _dataLoader.LoadData(dataFilePath, config.LabelColumn, config.Task);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    Notices.Warn($"Pre-train hooks get no DataView: {ex.Message} — they can read Metadata[\"DataFile\"].");
                }

                var hookContext = new HookContext
                {
                    HookType = HookType.PreTrain,
                    HookName = string.Empty,  // Will be set by HookEngine
                    MLContext = _mlContext,
                    DataView = trainData,
                    Model = null,
                    ExperimentResult = null,
                    Metrics = null,
                    ProjectRoot = _projectRoot!,
                    Logger = new NoticeLogger(),
                    Metadata = new Dictionary<string, object>
                    {
                        ["DataFile"] = dataFilePath,
                        ["LabelColumn"] = config.LabelColumn,
                        ["TaskType"] = config.Task,
                        ["ModelName"] = modelName,
                        ["ExperimentId"] = experimentId,
                        ["TimeLimit"] = config.TimeLimitSeconds
                    }
                };

                var hooksPassed = await _hookEngine.ExecuteHooksAsync(HookType.PreTrain, hookContext);
                if (!hooksPassed)
                {
                    throw new InvalidOperationException("Training aborted by PreTrain hook");
                }
            }

            // Run AutoML (with optional auto-time two-phase training).
            // Auto-time probing samples CSV rows, which does not apply to image
            // directories — image classification always uses the single-pass path.
            TrainedModel trained;

            if (autoTimed)
            {
                trained = await RunAutoTimeTrainingAsync(config, dataFilePath, grantedSeconds, finished, cancellationToken);
            }
            else
            {
                // Fixed-budget runs get the same start boundary auto-time announces via its probe
                // phases: without it a consumer capturing the event stream sees nothing between the
                // pre-training summary and the first completed trial.
                progress?.Report(new TrainingProgress
                {
                    TrialNumber = 0,
                    TrainerName = "",
                    Metric = 0,
                    MetricName = "",
                    ElapsedSeconds = 0,
                    Phase = TrainingPhase.MainStart,
                    FinalTimeSeconds = config.TimeLimitSeconds
                });

                trained = await _trainingRunner.RunAsync(config, progress, cancellationToken);
            }

            stopwatch.Stop();

            // The uniform end-of-training-window marker, on every path (fixed budget, auto-time
            // main, auto-time converged): post-training steps — save, evaluate, promote — still run
            // after this, so a consumer can tell "still training" from "finalizing".
            progress?.Report(new TrainingProgress
            {
                TrialNumber = trained.Trials.Count,
                TrainerName = "",
                Metric = 0,
                MetricName = "",
                ElapsedSeconds = stopwatch.Elapsed.TotalSeconds,
                Phase = TrainingPhase.Complete
            });

            // Save model
            var modelPath = _fileSystem.CombinePath(experimentPath, ExperimentLayout.ModelFileName);
            // The model fitted again on every row when the run asked for one; everything below that judges the run reads trained.Model, which
            // is the one the metrics are of - the refitted model has seen the held-out rows.
            _mlContext.Model.Save(trained.RefittedModel ?? trained.Model, null, modelPath);

            // ② regression wave (heteroscedastic): persist the optional σ(x) model beside the main one
            // so predict/serve can widen the conformal band per row. Absent for non-regression tasks
            // and homoscedastic fallbacks — predict then uses the constant-width band.
            if (trained.ResidualModel != null)
            {
                var residualPath = _fileSystem.CombinePath(experimentPath, ExperimentLayout.ResidualModelFileName);
                _mlContext.Model.Save(trained.ResidualModel, null, residualPath);
            }

            // The probability calibration fitted with the model (a binary model's, on the search's out-of-fold
            // answers) lives beside it, where every scoring path applies it; the run's metrics are the calibrated model's.
            trained.Calibration?.WriteBeside(modelPath);
            // A forecasting model's band width, fitted on forecasts of points it had not seen — applied where the forecast is replayed.
            trained.ForecastBand?.WriteBeside(modelPath);
            // A table anomaly model's score definition and threshold - applied by every path that loads the model.
            trained.AnomalyScoring?.WriteBeside(modelPath);
            // The encoders of the text columns it reads as vectors — every loading path puts them in front of it.
            trained.TextEncodings?.WriteBeside(modelPath);
            // The encoder an image classifier reads its pictures through — the model saved is a head over its vectors.
            trained.ImageEncoding?.WriteBeside(modelPath);
            // An image-anomaly model is its bank: the header above is only the experiment's.
            trained.ImageAnomaly?.WriteBeside(modelPath);

            await SaveDriftProfileAsync(experimentPath, dataFilePath, inputSchema, config, modelPath, cancellationToken);
            SaveSeries(experimentPath, dataFilePath, config);

            // The project's metric scripts, over the rows the run's metrics were measured on — recorded with
            // them, and seen by the post-train hooks below.
            if (_metricEngine != null && trained.EvaluationData is { } evaluationData)
                await _metricEngine.AddToAsync(trained.Metrics, _mlContext, trained.ScoringModel(_mlContext).Transform(evaluationData),
                    config.Task, config.LabelColumn, modelName, experimentId, trained.EvaluationFile, trained.OutOfFold);

            await SaveHeldOutLossesAsync(experimentPath, trained, config, input.DataFileHash, cancellationToken);
            var presentRule = CompareWithPresentRule(trained, config);

            // Execute PostTrain hooks
            string? hookRefusal = null;
            if (_hookEngine != null && _hookEngine.HasHooks(HookType.PostTrain))
            {
                var hookContext = new HookContext
                {
                    HookType = HookType.PostTrain,
                    HookName = string.Empty,  // Will be set by HookEngine
                    MLContext = _mlContext,
                    DataView = null,
                    Model = trained.ScoringModel(_mlContext),
                    ExperimentResult = trained,
                    Metrics = trained.Metrics,
                    ProjectRoot = _projectRoot!,
                    Logger = new NoticeLogger(),
                    Metadata = new Dictionary<string, object>
                    {
                        ["LabelColumn"] = config.LabelColumn,
                        ["TaskType"] = config.Task,
                        ["ModelName"] = modelName,
                        ["ExperimentId"] = experimentId,
                        ["TimeLimit"] = config.TimeLimitSeconds,
                        ["BestTrainer"] = trained.BestTrainer,
                        ["ModelPath"] = modelPath
                    }
                };

                // The model is trained and will be saved; a refusal keeps it from being promoted.
                hookRefusal = await _hookEngine.RefusalAsync(HookType.PostTrain, hookContext);
            }

            WarnIfAccuracyDoesNotBeatTheMajorityClass(config, trained.Metrics, inputSchema);

            if (inputSchema is not null && trained.TrainingOnlyColumns is { Count: > 0 } trainingOnly)
                inputSchema = inputSchema.WithTrainingOnly(trainingOnly);

            // The columns a prep step's featurizer names were loaded as columns of their own; say so, or every
            // reader after training merges them into the feature vector and the model cannot find them.
            // The ranking group and the recommendation user and item are keyed by name as well.
            var readByName = (config.PreFeaturizerColumns ?? [])
                .Concat(new[] { config.GroupColumn, config.UserColumn, config.ItemColumn }.OfType<string>().Where(c => c.Length > 0))
                .ToList();
            if (inputSchema is not null && readByName.Count > 0)
                inputSchema = inputSchema.WithReadByName(readByName);

            // What was done to the file before this engine read it, so every row scored later is prepared alike.
            if (inputSchema is not null)
            {
                inputSchema.PrepSteps = config.AppliedPrepSteps ?? [];
                inputSchema.PreprocessScripts = config.PreprocessScripts;
            }

            // What the search validated the kept model at: recorded with the experiment and handed to the caller, one reading.
            var validated = ValidatedScore.OfWinner(trained.Trials, trained.RankingMetric);

            // Prepare experiment data
            var experimentData = new ExperimentData
            {
                ModelName = modelName,
                ExperimentId = experimentId,
                Timestamp = DateTime.UtcNow,
                Status = "completed",
                // A model of many series is recorded as the task it was declared as; its rows are a regression's (Config.Panel).
                Task = config.Panel is null ? config.Task : MLoop.Core.Forecasting.PanelRows.Task,
                Config = new ExperimentConfig
                {
                    DataFile = originalDataFile, // Store original path, not converted temp file
                    SourceDataFile = config.SourceDataFile == originalDataFile ? null : config.SourceDataFile,
                    SourceDataFileHash = input.SourceDataFileHash,
                    DataFileHash = input.DataFileHash,
                    LabelColumn = config.LabelColumn,
                    TimeLimitSeconds = grantedSeconds.Value,
                    AutoTime = autoTimed ? true : null,
                    Metric = config.CanonicalMetric,
                    TestSplit = config.TestSplit,
                    InputSchema = inputSchema,
                    GroupColumn = config.GroupColumn,
                    UserColumn = config.UserColumn,
                    ItemColumn = config.ItemColumn,
                    WeightColumn = config.WeightColumn,
                    SplitGroup = config.SplitGroup,
                    SplitTime = config.SplitTime,
                    LabelTransform = config.LabelTransform,
                    Portable = config.Portable,
                    InputContract = config.InputContract,
                    Panel = config.Panel,
                    Ensemble = trained.Ensemble is not null,
                    RefitFull = TrainingRunner.UsesFullRefit(config),
                    Search = trained.Search
                },
                Result = new ExperimentResult
                {
                    BestTrainer = trained.BestTrainer,
                    Trainer = trained.Trainer,
                    TrainingTimeSeconds = stopwatch.Elapsed.TotalSeconds,
                    Ensemble = trained.Ensemble,
                    Refit = trained.Refit,
                    TestRows = trained.TestRows,
                    TestPeriod = trained.TestPeriod,
                    Baseline = trained.Baseline,
                    Validated = validated,
                    PresentRule = presentRule
                },
                Metrics = trained.Metrics,
                Trials = trained.Trials,
                RankingMetric = trained.RankingMetric,
                // The run's warnings, then what the performance diagnostics say about the model — the ones `mloop
                // train` prints after it, recorded here so the experiment holds both.
                TextEncodings = trained.TextEncodings,
                Warnings = [.. warnings.Warnings.Concat(new MLoop.Core.Diagnostics.PerformanceDiagnostics()
                    .Analyze(config.Task, trained.Metrics, rowCount: (int)Math.Min(trained.RowCount, int.MaxValue), baseline: trained.Baseline).Warnings)
                    .Distinct(StringComparer.Ordinal)]
            };

            // Save experiment metadata
            await _experimentStore.SaveAsync(modelName, experimentData, cancellationToken);

            // The store contains a failed report write behind a warning, so the only way to know
            // whether there is a report to point at is to look.
            var reportPath = _fileSystem.CombinePath(experimentPath, ExperimentLayout.ReportFileName);

            return new TrainingResult
            {
                ExperimentId = experimentId,
                Trainer = trained.Trainer,
                Metrics = trained.Metrics,
                RankingMetric = trained.RankingMetric,
                TrainingTimeSeconds = stopwatch.Elapsed.TotalSeconds,
                ModelPath = modelPath,
                ReportPath = _fileSystem.FileExists(reportPath) ? reportPath : null,
                Schema = inputSchema ?? trained.Schema,
                RowCount = trained.RowCount,
                TestRows = trained.TestRows,
                TestPeriod = trained.TestPeriod,
                Baseline = trained.Baseline,
                Validated = validated,
                PresentRule = presentRule,
                Refit = trained.Refit,
                HookRefusal = hookRefusal
            };
        }
        catch (Exception ex)
        {
            stopwatch.Stop();

            // Save failed experiment
            var experimentData = new ExperimentData
            {
                ModelName = modelName,
                ExperimentId = experimentId,
                Timestamp = DateTime.UtcNow,
                Status = "failed",
                // A model of many series is recorded as the task it was declared as; its rows are a regression's (Config.Panel).
                Task = config.Panel is null ? config.Task : MLoop.Core.Forecasting.PanelRows.Task,
                Config = new ExperimentConfig
                {
                    DataFile = originalDataFile, // Store original path, not converted temp file
                    SourceDataFile = config.SourceDataFile == originalDataFile ? null : config.SourceDataFile,
                    SourceDataFileHash = input.SourceDataFileHash,
                    DataFileHash = input.DataFileHash,
                    LabelColumn = config.LabelColumn,
                    TimeLimitSeconds = grantedSeconds.Value,
                    AutoTime = autoTimed ? true : null,
                    Metric = config.CanonicalMetric,
                    TestSplit = config.TestSplit,
                    GroupColumn = config.GroupColumn,
                    UserColumn = config.UserColumn,
                    ItemColumn = config.ItemColumn,
                    WeightColumn = config.WeightColumn,
                    SplitGroup = config.SplitGroup,
                    SplitTime = config.SplitTime,
                    LabelTransform = config.LabelTransform,
                    Portable = config.Portable,
                    InputContract = config.InputContract,
                    Panel = config.Panel,
                    Ensemble = TrainingRunner.UsesEnsemble(config),
                    RefitFull = TrainingRunner.UsesFullRefit(config)
                },
                Result = new ExperimentResult
                {
                    BestTrainer = "none",
                    TrainingTimeSeconds = stopwatch.Elapsed.TotalSeconds
                },
                Trials = finished.Trials,
                RankingMetric = finished.RankingMetric,
                Warnings = warnings.Warnings
            };

            // Recorded even when the run was cancelled — that is when the record says what became of the experiment.
            await _experimentStore.SaveAsync(modelName, experimentData, CancellationToken.None);

            throw new InvalidOperationException(
                $"Training failed for experiment {modelName}/{experimentId}: {MLoop.Ops.FailureCause.Describe(ex)}",
                ex);
        }
        finally
        {
            // Clean up temp file from encoding conversion
            // ML.NET may have lazily loaded data, but by now training is complete
            if (input.TempEncodingFile != null && File.Exists(input.TempEncodingFile))
            {
                try { File.Delete(input.TempEncodingFile); } catch (IOException) { /* Ignore cleanup errors */ }
            }

            // The stratified split writes to a temp directory rather than datasets/, so routine
            // training leaves no artifacts behind for the user to wonder about or accidentally commit.
            if (input.StratifiedSplitDirectory != null && Directory.Exists(input.StratifiedSplitDirectory))
            {
                try { Directory.Delete(input.StratifiedSplitDirectory, recursive: true); }
                catch (IOException) { /* Ignore cleanup errors */ }
                catch (UnauthorizedAccessException) { /* Ignore cleanup errors */ }
            }
        }
    }

    /// <summary>
    /// <see cref="NoFeatureColumnMessage"/> when the table has columns beside the label and none is left to read as a
    /// feature once the rules' exclusions (<paramref name="exclusions"/>), the <c>ignore</c> overrides and the other
    /// roles (weight, group, user, item) are set aside, and the index columns every load removes
    /// (<see cref="CsvDataLoader.IsLikelyIndexColumn"/>); null otherwise. The one judgment training and
    /// <c>train --analyze-data</c> both ask, so the preflight and the refusal cannot disagree.
    /// </summary>
    public static string? NoFeatureColumnRefusal(TrainingConfig config, string dataFilePath, IReadOnlyList<ExcludedColumn> exclusions)
    {
        if (!File.Exists(dataFilePath)) return null;
        var ignored = (config.ColumnOverrides ?? [])
            .Where(kv => string.Equals(kv.Value?.Trim(), "ignore", StringComparison.OrdinalIgnoreCase))
            .Select(kv => kv.Key)
            .ToList();
        var left = CsvDataLoader.FeatureColumnsLeft(dataFilePath, config.LabelColumn,
            exclusions.Select(c => c.Name), ignored.Concat(config.RoleColumns));
        if (left.Any(c => !CsvDataLoader.IsLikelyIndexColumn(c))) return null;
        var index = CsvDataLoader.IndexColumns(dataFilePath);
        // a table of the label alone has no feature to lose — the loader says what is wrong with it
        return CsvDataLoader.FeatureColumnsLeft(dataFilePath, config.LabelColumn, [], []).Count == 0 && index.Count == 0
            ? null
            : NoFeatureColumnMessage(exclusions, ignored, index);
    }

    /// <summary>
    /// The refusal when no column is left to read as a feature: each column a rule excluded with its reason, each
    /// one declared <c>ignore</c>, each index column, and how to keep one — a type declared under the model's
    /// <c>columns:</c> is never excluded; an index column goes by its name, so it is kept by naming it.
    /// </summary>
    internal static string NoFeatureColumnMessage(
        IEnumerable<ExcludedColumn> excluded, IEnumerable<string> declaredIgnore, IReadOnlyList<string> indexColumns)
    {
        var removed = excluded.Select(c => $"{c.Name} ({c.Reason}{ExclusionReason(c.Reason)})").ToList();
        var ignored = declaredIgnore.ToList();
        var parts = new List<string>();
        if (removed.Count > 0) parts.Add("excluded from the features — " + string.Join("; ", removed));
        if (ignored.Count > 0) parts.Add("declared `type: ignore` — " + string.Join(", ", ignored));
        if (indexColumns.Count > 0) parts.Add("left out as the table's row index — " + string.Join(", ", indexColumns));
        var why = parts.Count > 0 ? string.Join(", and ", parts) : "given another role (weight, split group, split time, group, user or item)";
        return "No column is left to train on: every column except the label was " + why
            + ". To keep a column as a feature, declare how it is read under the model's `columns:` in mloop.yaml "
            + "(`type: text`, `categorical` or `numeric`) — a declared column is never excluded"
            + (ignored.Count > 0 ? ", and remove its `type: ignore`" : "")
            + (indexColumns.Count > 0 ? "; an index column is kept only under a name of its own in the file" : "")
            + "; otherwise unpack or derive features from the data first.";
    }

    /// <summary>
    /// What an exclusion reason means to the person reading the warning — and, where there is one, what
    /// to do about it. The markers are <see cref="SchemaDataTypes"/>' vocabulary.
    /// </summary>
    /// <summary>What a person reads when one column alone nearly reproduces the label: what it reaches, what the label's own majority gets, and what to check.</summary>
    internal static string SingleColumnCopyWarning(MLoop.Core.Diagnostics.SingleColumnFinding finding)
    {
        if (finding.IsRegression)
            return $"Column '{finding.Column}' alone explains {finding.Score:P0} of the label's variance — a column this close to the label is often computed from it " +
                   $"or recorded after it, and is then missing, or not the same, where the model is used. If it will not exist as it is now when the model is used, " +
                   $"exclude it: mloop features select --drop {finding.Column}. Training keeps it.{OrHoldItOut(finding)}";
        return $"Column '{finding.Column}' alone names the label for {finding.Score:P0} of rows (the most common class alone gets {finding.Baseline:P0}) — a column this " +
               $"close to the label is often computed from it or recorded after it, and is then missing, or not the same, where the model is used. If it will not exist " +
               $"as it is now when the model is used, exclude it: mloop features select --drop {finding.Column}. Training keeps it.{OrHoldItOut(finding)}";
    }

    // Dropping a lot's name leaves its rows on both sides of the split, where the other columns still tell the lots apart.
    private static string OrHoldItOut(MLoop.Core.Diagnostics.SingleColumnFinding finding) => finding.NamesGroups
        ? $" If its values name the lots, machines or people the rows came from, hold them out whole instead, so that the score is for ones the model has not seen: mloop train --split-group {finding.Column}."
        : "";

    /// <summary>The columns after the first that are as close to the label: their names and what each reaches, in one line.</summary>
    internal static string SingleColumnCopyAlso(IReadOnlyList<MLoop.Core.Diagnostics.SingleColumnFinding> others)
    {
        const int shown = 4;
        var list = string.Join(", ", others.Take(shown).Select(c => $"'{c.Column}' ({c.Score:P0}{(c.IsRegression ? " of the variance" : " of rows")})"));
        var more = others.Count > shown ? $", and {others.Count - shown} more" : "";
        return $"Also this close to the label: {list}{more} — same question for each: will it exist, as it is now, when the model is used?";
    }

    /// <summary>What a person reads when many rows are copies of others: how many, what it does to the score, and what to do about it.</summary>
    internal static string CopiedRowsWarning(MLoop.Core.Diagnostics.CopiedRowsFinding finding) =>
        $"{finding.Copied:N0} of {finding.Rows:N0} rows ({finding.Share:P0}) are the same as another row in every column the model reads, the label included — copies " +
        "fall on both sides of the split, so the score is partly for rows the model was trained on and can be far higher than on new ones. If rows were " +
        "recorded or joined more than once, keep one of each and train again: fileprepper drop-duplicates -i <file> -o <new file>. Training keeps them.";

    /// <summary>What a person reads when many rows come in tight sets that no column names: how many, what it does to the score, and how to hold the sets out whole.</summary>
    internal static string NearRowsWarning(MLoop.Core.Diagnostics.NearRowsFinding finding) =>
        $"About {finding.Share:P0} of rows are nearly the same as others in every column the model reads, in sets of about {finding.GroupSize}, and share their label — readings " +
        "of one thing, or of neighbouring moments. A set falls on both sides of the split, so the score is partly for things the model was trained on and can be far higher than on " +
        "new ones. If new rows will be of other things, add a column that names the thing and hold each out whole: mloop train --split-group <column>.";

    /// <summary>What a person reads when two columns together nearly reproduce the label: which, how, what each reaches alone, and what to check.</summary>
    internal static string ColumnPairWarning(MLoop.Core.Diagnostics.ColumnPairFinding finding)
    {
        var together = $"'{finding.First}' {finding.Operation} '{finding.Second}'";
        var says = finding.IsRegression
            ? $"Two columns together explain {finding.Score:P0} of the label's variance ({together}; the better of the two alone, {finding.Alone:P0})"
            : $"Two columns together name the label for {finding.Score:P0} of rows ({together}; the better of the two alone, {finding.Alone:P0})";
        return $"{says} — the label may be computed from them, or one of them recorded after it, and is then missing, or not the same, where the model is used. " +
               $"If one will not exist as it is now when the model is used, exclude that one, for example: mloop features select --drop {finding.Second}. Training keeps both.";
    }

    /// <summary>What a person reads when a label writes one class several ways: how many classes that makes, an example, and how to write them alike.</summary>
    internal static string ClassSpellingWarning(MLoop.Core.Diagnostics.ClassSpellingFinding finding, string label)
    {
        const int shown = 3;
        var examples = string.Join("; ", finding.Groups.Take(shown).Select(g => string.Join(", ", g.Take(4).Select(s => $"'{s.Spelling}' ({s.Rows:N0} rows)"))));
        var more = finding.Groups.Count > shown ? $"; and {finding.Groups.Count - shown} more" : "";
        return $"Label '{label}' has classes that differ only in letter case: {examples}{more}. Each spelling is learned and scored as a class of its own — " +
               $"{finding.Written:N0} classes, {finding.Folded:N0} without the case. If they are the same class, write them alike and train again: " +
               $"fileprepper string -m lower -c {label} -i <file> -o <new file>. Training keeps them apart.";
    }

    /// <summary>
    /// The date columns of <paramref name="dataFilePath"/> a run reads by their parts: in the tasks whose trainers learn a label from the columns of a row, those
    /// nothing is declared about. The time the rows are split by is one of them: the time itself is no feature, and its month or its day of the week comes round again in
    /// the later period. The rows made of many series are not: what they read of a date is the series' own.
    /// </summary>
    public static IReadOnlyList<DatePartsPlan> DatesReadByParts(TrainingConfig config, string dataFilePath)
        => config.Panel is null && RowWeights.Supports(config.Task)
            ? DateParts.Find(dataFilePath, new[] { config.LabelColumn }
                .Concat(config.ClaimedColumns.Where(c => !string.Equals(c, config.SplitTime, StringComparison.OrdinalIgnoreCase)))
                .Concat(config.DeclaredColumns))
            : [];

    /// <summary>
    /// What to say when the dates of <paramref name="dates"/> are read and the rows are split without looking at time, or <c>null</c> - also where the definition's own
    /// steps read a date, of which <see cref="Configuration.ModelTrainingConfig.TimeNotice(Configuration.ModelDefinition)"/> has said it. An hour alone comes round every day.
    /// </summary>
    internal static string? TimeNotice(TrainingConfig config, IReadOnlyList<DatePartsPlan> dates, IReadOnlyList<PrepStep>? declared)
        => string.IsNullOrEmpty(config.SplitTime) && string.IsNullOrEmpty(config.SplitGroup)
           && declared?.Any(s => PrepStepRules.Canonical(s.Type) == "extract-date") != true
           && dates.FirstOrDefault(d => d.Parts.Any(p => !p.EndsWith("_Hour", StringComparison.Ordinal) && !p.EndsWith("_Minute", StringComparison.Ordinal))) is { } date
            ? Configuration.ModelTrainingConfig.TimeNotice(date.Column, date.Format)
            : null;

    private static string DatePartsNote(DatePartsPlan date)
        => $"[Info] Date column '{date.Column}' is read by its parts: {string.Join(", ", date.Parts.Select(p => p[(date.Column.Length + 1)..]))}"
           + (date.Format is null ? "" : $" (written as {date.Format})")
           + $". To leave it out: `{date.Column}:` with `type: ignore` under the model's `columns:`.";

    /// <summary>What a person reads when nothing in a date column says whether the day or the month is written first.</summary>
    internal static string EitherWayDatesWarning(IReadOnlyList<string> columns)
        => $"Every date of {string.Join(", ", columns.Select(c => $"'{c}'"))} can be read with the month first or with the day first, and is read with the month first. "
           + "If the day is first, say so with a step under the model's `prep:`: `type: extract-date`, `column:`, `format: d/M/yyyy`.";

    internal static string ExclusionReason(string marker) => marker switch
    {
        SchemaDataTypes.ExcludedIdentifier => " — a distinct value in every row",
        SchemaDataTypes.ExcludedConstant => " — the same value in every row",
        SchemaDataTypes.ExcludedSparse => " — mostly missing",
        SchemaDataTypes.ExcludedDateTime => " — a date is not a feature as it is written; a `prep:` step makes one of it (`extract-date`, with the `format:` it is written in)",
        SchemaDataTypes.ExcludedStructured => " — a list or record in every row; unpack it into rows or columns first",
        _ => "",
    };

    /// <summary>
    /// Whether this run should replace ML.NET's uniform random split with a stratified one.
    /// </summary>
    /// <remarks>
    /// Only classification cares about class proportions. A caller that already supplied a test file
    /// (the <c>--balance</c> flow, which stratify-splits upstream before oversampling) is left alone —
    /// splitting again would discard its work. <c>TestSplit == 0</c> means the caller opted out of a
    /// holdout entirely and AutoML validates internally.
    /// </remarks>
    private static bool RequiresStratifiedSplit(TrainingConfig config) =>
        config.TestSplit > 0
        && string.IsNullOrEmpty(config.TestDataFile)
        // Rows split by their group are dealt by TrainingRunner, which spreads the classes over the sides too.
        && string.IsNullOrEmpty(config.SplitGroup)
        // And the latest rows are the test rows whatever their classes: a stratified draw would be from every period.
        && string.IsNullOrEmpty(config.SplitTime)
        && !string.IsNullOrEmpty(config.LabelColumn)
        // "Can I stratify on a class column" — classification, minus the tasks whose labels are
        // directory names. text-classification reads a CSV like the other two and had been left
        // out, so a text classifier got the uniform split this exists to avoid.
        && !DataLoaderFactory.IsDirectoryBased(config.Task)
        && TrainingRunner.IsClassification(config.Task);

    /// <summary>
    /// Two-phase auto-time training: static estimate -> probe run -> reactive estimate -> main run
    /// </summary>
    private async Task<TrainedModel> RunAutoTimeTrainingAsync(
        TrainingConfig config,
        string dataFilePath,
        StrongBox<int> grantedSeconds,
        FinishedTrials progress,
        CancellationToken cancellationToken)
    {
        // Collect data statistics for estimation
        var (rowCount, columnCount, hasTextFeatures, classCount) = CollectDataStats(dataFilePath, config.LabelColumn, config.Task);

        var staticEstimate = TimeEstimator.EstimateStatic(
            rowCount, columnCount, config.Task, classCount, hasTextFeatures);

        var probeTime = TimeEstimator.GetProbeTime(staticEstimate);

        // Phase 1: Quick Probe
        // `with` rather than a re-listed constructor: the earlier hand-written copies omitted
        // TestDataFile and the pre-featurizer fields, so auto-time (the default when --time is not
        // given) silently discarded any pre-split test set and the prep pre-featurizer.
        var probeConfig = config with { TimeLimitSeconds = probeTime, UseAutoTime = false };
        grantedSeconds.Value = probeTime;

        progress.Report(new TrainingProgress
        {
            TrialNumber = 0,
            TrainerName = "",
            Metric = 0,
            MetricName = "",
            ElapsedSeconds = 0,
            Phase = TrainingPhase.ProbeStart,
            ProbeTimeSeconds = probeTime
        });

        var probeTrainedModel = await _trainingRunner.RunAsync(probeConfig, progress, cancellationToken);
        var probeTrialCount = progress.Trials.Count;

        // The probe's outcome as the search judged it — its validation score. The test partition is what the
        // run reports; reading it here (to stop early, or to pick the probe over the main model) let the reported
        // score choose its own model.
        var (bestMetric, higherIsBetter) = SelectionScore(probeTrainedModel, config);

        var probe = new ProbeResult
        {
            // The multiplier reads a score in [0, 1] where higher is better; for an error metric (rmse) the
            // static estimate stands (0.9 → ×1.0) rather than an error of 13,000 reading as "converged".
            BestMetric = higherIsBetter ? bestMetric : 0.9,
            ProbeTimeSeconds = probeTime,
            TrialsCompleted = probeTrialCount
        };

        var finalTime = TimeEstimator.EstimateReactive(probe, staticEstimate);

        // Phase 2: Main Training (only if not already converged)
        if (higherIsBetter && bestMetric > 0.95)
        {
            progress.Report(new TrainingProgress
            {
                TrialNumber = probeTrialCount,
                TrainerName = "",
                Metric = bestMetric,
                MetricName = "",
                ElapsedSeconds = 0,
                Phase = TrainingPhase.ProbeConverged,
                ProbeTimeSeconds = probeTime
            });
            return probeTrainedModel;
        }

        progress.Report(new TrainingProgress
        {
            TrialNumber = probeTrialCount,
            TrainerName = "",
            Metric = bestMetric,
            MetricName = "",
            ElapsedSeconds = 0,
            Phase = TrainingPhase.ProbeComplete,
            ProbeTimeSeconds = probeTime,
            FinalTimeSeconds = finalTime
        });

        var mainConfig = config with { TimeLimitSeconds = finalTime, UseAutoTime = false };
        grantedSeconds.Value = probeTime + finalTime;
        progress.NextSearch();

        var mainResult = await _trainingRunner.RunAsync(mainConfig, progress, cancellationToken);

        // The better of probe and main by validation score — the same rows for both (one seed, one partition).
        var (mainMetric, _) = SelectionScore(mainResult, config);
        return (higherIsBetter ? mainMetric >= bestMetric : mainMetric <= bestMetric) ? mainResult : probeTrainedModel;
    }

    /// <summary>
    /// What a run does to its data before any hook or fit: fingerprint it, convert its encoding and flatten
    /// multi-line fields, validate it, decide the columns featurization drops and the categorical ones, capture
    /// the input schema and, for classification, stratify the split. What it leaves behind that needs cleaning
    /// up is recorded on <paramref name="input"/> as it is made, so a failure part-way still cleans up.
    /// </summary>
    private async Task PrepareInputAsync(PreparedTrainingInput input, CancellationToken cancellationToken)
    {
        var config = input.Config;
        var originalDataFile = config.DataFile;
        string dataFilePath = config.DataFile;
        InputSchemaInfo? inputSchema;

        if (config.Panel is { } panel)
        {
            // Many series: the table is read into one row a series, an origin and a step, and trained on as a regression of those rows.
            // The rows are split by their origin, and a row whose target date falls in the period tested or validated on is in neither part.
            input.StratifiedSplitDirectory = Path.Combine(Path.GetTempPath(), "mloop-panel-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(input.StratifiedSplitDirectory);
            var table = MLoop.Core.Forecasting.PanelRows.Read(dataFilePath, panel);
            var origins = MLoop.Core.Forecasting.PanelRows.TrainingOrigins(table, panel);
            if (panel.LongSeason is > 0 and var around && origins.LastOrDefault(-1) < around - 1)
                throw new InvalidOperationException($"No forecast origin of '{Path.GetFileName(originalDataFile)}' has {around} dates up to it (panel.long_season) and {panel.Horizon} after it (horizon): " +
                    "nothing could be learned from the longer season. Leave long_season out, or give a longer table.");
            var rowsPath = Path.Combine(input.StratifiedSplitDirectory, "rows.csv");
            var stepOf = origins.ToDictionary(origin => MLoop.Core.Forecasting.PanelRows.Format(table.DateOf(origin)), StringComparer.Ordinal);
            var originAt = MLoop.Core.Forecasting.PanelRows.Columns(panel).ToList().IndexOf(MLoop.Core.Forecasting.PanelRows.OriginColumn);
            var rowOrigins = new List<int>();
            var rows = MLoop.Core.Forecasting.PanelRows.Write(rowsPath, panel,
                MLoop.Core.Forecasting.PanelRows.Build(table, panel, origins, withLabel: true).Select(row =>
                {
                    rowOrigins.Add(stepOf[row[originAt]]);
                    return row;
                }));
            if (rows == 0)
                throw new InvalidOperationException($"No series of '{Path.GetFileName(originalDataFile)}' is long enough for a forecast {panel.Horizon} steps ahead with a season of {panel.Season}, or all of them are zero throughout.");
            var learned = MLoop.Core.Forecasting.PanelRows.LastOriginLearned(panel, rowOrigins, config.TestSplit);
            if (panel.LongSeason is > 0 and var back && learned < back - 1)
                throw new InvalidOperationException($"Only the period tested has {back} dates before it (panel.long_season) in '{Path.GetFileName(originalDataFile)}', and the model does not learn that period: " +
                    "nothing would be learned from the longer season. Leave long_season out, give a longer table, or set panel.refit: true to fit the model again on every row once it is measured.");
            Notices.Narrate($"[Info] {table.Names.Count} series, {origins.Count} forecast origins a season apart, {rows:N0} rows of one origin and one step ahead (horizon {panel.Horizon}, {(panel.LongSeason is > 0 ? $"longer season {panel.LongSeason}, " : "")}labels as {panel.Form.ToString().ToLowerInvariant()}).");
            if (MLoop.Core.Forecasting.PanelRows.LongSeasonNotice(table, panel, learned) is { } yearBack)
                Notices.Narrate($"[Info] {yearBack}");
            config = config with
            {
                Task = "regression",
                DataFile = rowsPath,
                LabelColumn = MLoop.Core.Forecasting.PanelRows.LabelColumn,
                SplitTime = MLoop.Core.Forecasting.PanelRows.OriginColumn,
                LabelTime = MLoop.Core.Forecasting.PanelRows.TargetColumn,
                RefitOnEveryRow = panel.Refit,
            };
            dataFilePath = rowsPath;
        }

        if (DataLoaderFactory.IsDirectoryBased(config.Task))
        {
            // Image classification: config.DataFile is a directory whose subfolders are
            // class labels (folder name = label). CSV preprocessing \u2014 encoding detection,
            // multi-line flattening, CSV quality validation, and column inference \u2014 does
            // not apply to an image directory, so it is bypassed entirely here.
            if (!Directory.Exists(dataFilePath))
            {
                throw new DirectoryNotFoundException(
                    $"Image classification expects a dataset directory, but it was not found: {dataFilePath}\n" +
                    "Lay images out as one subfolder per class (e.g. datasets/images/OK, datasets/images/NG).");
            }

            // For image classification the class count is the number of class subfolders;
            // it feeds the promotion quality gate's 1/N threshold. Object detection's
            // classes live in annotations, not folders, so leave it unknown there.
            int? classCount = string.Equals(config.Task, "image-classification", StringComparison.OrdinalIgnoreCase)
                ? ImageDirectoryLoader.CountClasses(dataFilePath)
                : null;
            inputSchema = BuildDirectoryInputSchema(config.LabelColumn, config.Task, classCount);
        }
        else
        {
            input.DataFileHash = await DataFingerprint.ComputeAsync(originalDataFile, cancellationToken);
            if (config.SourceDataFile is { } source && source != originalDataFile && File.Exists(source))
                input.SourceDataFileHash = await DataFingerprint.ComputeAsync(source, cancellationToken);

            // Handle encoding detection/conversion for non-UTF8 files (e.g., CP949/EUC-KR)
            // This ensures Korean and other non-ASCII text is read correctly throughout training
            var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(config.DataFile);

            // Use converted path for all training operations, original path for metadata
            if (detection.WasConverted)
            {
                input.TempEncodingFile = convertedPath;
                dataFilePath = convertedPath;
                Notices.Narrate($"[Info] Converted {detection.EncodingName} \u2192 UTF-8: {Path.GetFileName(originalDataFile)}");
            }

            // Flatten multi-line quoted fields in data rows (RFC 4180 multiline support)
            dataFilePath = CsvDataLoader.FlattenMultiLineQuotedFields(dataFilePath, Notices.Narrate);

            // Flatten multi-line quoted headers (ML.NET doesn't support them)
            dataFilePath = CsvDataLoader.FlattenMultiLineHeaders(dataFilePath, Notices.Narrate);

            // Values and column names without the white space around them, as a prediction reads them
            dataFilePath = PlainCells.Fitted(dataFilePath, config.Task, out var uneven);
            if (uneven is not null)
                Notices.Warn(uneven);
            if (!string.IsNullOrEmpty(config.TestDataFile))
                config = config with { TestDataFile = PlainCells.Fitted(config.TestDataFile, config.Task, out _) };

            // Update config DataFile so TrainingRunner uses the processed file
            if (dataFilePath != config.DataFile)
            {
                // `with` rather than a re-listed constructor: the previous hand-written copy
                // omitted TestDataFile and the pre-featurizer fields, so any dataset needing an
                // encoding conversion silently lost its pre-split test set and prep featurizer.
                config = config with { DataFile = dataFilePath };
            }

            config = FeatureSelection.Applied(config, dataFilePath, _projectRoot ?? Directory.GetCurrentDirectory(), Notices.Warn);

            if (config.Event is { } watched)
                Notices.Warn(watched.Caution(config.LabelColumn));

            // A date nobody declared anything about is read by its parts: the steps a user would declare, recorded with the model below, so every row
            // scored later goes through them. Before the checks and the exclusions, which then judge the parts like any column.
            var dates = DatesReadByParts(config, dataFilePath);
            if (dates.Count > 0)
            {
                var stepsDeclared = config.AppliedPrepSteps;
                dataFilePath = ScratchFiles.Advance(dataFilePath, DateParts.Apply(dataFilePath, dates), originalDataFile);
                config = config with
                {
                    DataFile = dataFilePath,
                    TestDataFile = string.IsNullOrEmpty(config.TestDataFile) ? config.TestDataFile : DateParts.Apply(config.TestDataFile, dates),
                    AppliedPrepSteps = [.. config.AppliedPrepSteps ?? [], .. dates.Select(d => d.Step)],
                };
                foreach (var date in dates)
                    Notices.Narrate(DatePartsNote(date));
                if (dates.Where(d => d.EitherWay).Select(d => d.Column).ToList() is { Count: > 0 } eitherWay)
                    Notices.Warn(EitherWayDatesWarning(eitherWay));
                if (TimeNotice(config, dates, stepsDeclared) is { } timeNotice)
                    Notices.Warn(timeNotice);
            }

            // Validate data quality before training (label column + dataset size)
            var dataQualityValidator = new DataQualityValidator(_mlContext);
            var qualityResult = dataQualityValidator.ValidateTrainingData(dataFilePath, config.LabelColumn, config.Task, config.ColumnOverrides?.Keys);

            if (!qualityResult.IsValid)
            {
                // Data quality issue detected - fail fast with clear error
                // Joined rather than concatenated with fixed separators: the second field this
                // used to interpolate was null on most of the paths that reach here, so the
                // message a user saw carried a blank line where an explanation was supposed to
                // be. Empty parts are dropped instead of rendered.
                throw new InvalidOperationException(
                    string.Join("\n", new[] { qualityResult.ErrorMessage }
                        .Concat(qualityResult.Suggestions)
                        .Where(part => !string.IsNullOrWhiteSpace(part))));
            }

            // Show warnings if any. Through the warning seam, not Console directly: data-quality
            // findings (class imbalance, starved classes) are exactly what a --json consumer
            // asked to receive as events instead of parsing "[Warning]" prose.
            foreach (var warning in qualityResult.Warnings)
            {
                // Blank entries are visual spacing between console blocks, not findings —
                // they keep their spacing role but must not become empty warning events.
                if (string.IsNullOrWhiteSpace(warning))
                    Notices.Narrate("");
                else
                    Notices.Warn(warning);
            }

            // Show suggestions if any
            if (qualityResult.Suggestions.Any())
            {
                Notices.Narrate("[Suggestions]");
                foreach (var suggestion in qualityResult.Suggestions)
                {
                    Notices.Narrate($"  {suggestion}");
                }
                Notices.Narrate("");
            }

            // Decide once, here, which columns featurization drops. Everything downstream — the
            // saved schema below, the train partition, the test partition — consumes this one
            // decision instead of re-deriving it from whatever slice it happens to hold. Deciding
            // per slice is unsound because the rules are data-dependent: a column that is
            // constant only inside one partition narrows that partition alone, and the pipeline
            // fitted on one width then fails on the other ("Schema mismatch for feature column
            // 'Features': expected Vector<Single, 30>, got Vector<Single, 29>").
            //
            // The full dataset is the deciding slice, matching the schema capture below: a column
            // is dropped because it carries no signal in the data as a whole, not because one
            // random partition happened to flatten it.
            // A model that reads no feature columns (a series, matrix factorization, a deep-learning
            // input) loses nothing to these exclusions, so they are made without being announced.
            // The removal chain runs silent: the warning below is the one announcement, and the
            // chain's own narration of the same columns printed each of them twice.
            var readsFeatures = TrainingRunner.ReadsFeatureColumns(config.Task);
            var featureExclusions = CsvDataLoader.DetermineExcludedColumns(
                dataFilePath, config.LabelColumn, log: null, config.ClaimedColumns);
            config = config with { FeatureExclusions = featureExclusions.Select(c => c.Name).ToList() };

            // Which untyped string columns hold categories (one-hot) rather than language (text
            // featurization) — decided once, from the full file, like the exclusions above, so the
            // training partition, the test partition and the saved schema all agree.
            IReadOnlyList<string> categoryColumns = readsFeatures
                ? CategoryColumns.Decide(dataFilePath,
                    skip: new[] { config.LabelColumn }
                        .Concat(config.FeatureExclusions)
                        .Concat(config.ClaimedColumns)
                        .Concat(config.ColumnOverrides?.Keys ?? Enumerable.Empty<string>()))
                : [];
            config = config with { CategoryColumns = categoryColumns };

            // Say which columns the model will not see, and why. The removal chain narrates this
            // as it goes, but as prose on the info channel — so a --json consumer, whose stdout
            // carries only events, learned nothing about it and had to re-derive the post-exclusion
            // schema to know what was actually trained on. The reasons are already structured
            // here, which is why this is a warning raised from the decision rather than a string
            // scraped out of the chain.
            // A type override naming a column the file does not have changes nothing and says nothing: the
            // role is looked up by name, finds no column, and the model trains as if it had not been written.
            if (readsFeatures && File.Exists(dataFilePath) && config.ColumnOverrides is { Count: > 0 } declaredOverrides)
            {
                var missing = CsvDataLoader.UnmatchedColumns(dataFilePath,
                    declaredOverrides.Keys.Where(k => !k.Equals(config.WeightColumn, StringComparison.OrdinalIgnoreCase)));
                if (missing.Count > 0)
                    Notices.Warn(
                        $"Column override(s) name no column of {Path.GetFileName(dataFilePath)}: {string.Join(", ", missing)} — " +
                        "check the spelling in the model's `columns:` of mloop.yaml; an override for a column the data lacks has no effect.");
            }

            // A date read by its parts was announced above; the column itself stays in the table, as no feature.
            foreach (var group in readsFeatures ? featureExclusions.Where(c => !dates.Any(d => d.Column.Equals(c.Name, StringComparison.OrdinalIgnoreCase))).GroupBy(c => c.Reason) : [])
            {
                Notices.Warn(
                    $"Excluded from features ({group.Key}): {string.Join(", ", group.Select(c => c.Name))}{ExclusionReason(group.Key)}");
            }

            // No column could be a feature: each was excluded by a rule, or declared `ignore`, or has another role
            // (weight, group, user, item). The search would run each trainer into the same "no column is a feature"
            // and stop after a few trials. Say it now, with what was removed and the way to keep a column (a
            // declared role is never excluded).
            if (readsFeatures && NoFeatureColumnRefusal(config, dataFilePath, featureExclusions) is { } noFeatureRefusal)
                throw new InvalidOperationException(noFeatureRefusal);

            // `Low` beside `low`: two classes to every trainer, usually one to the people who wrote them. Advice, not a merge — a code may mean
            // two things by `a` and `A`. A binary label is not asked: it has no room for a third class and is refused, or reads `Yes` as `yes`.
            if (MLoop.Core.Models.TaskTypes.Canonical(config.Task) is "multiclass-classification" or "text-classification"
                && MLoop.Core.Diagnostics.ClassSpellingCheck.Find(dataFilePath, config.LabelColumn) is { } spellings)
                Notices.Warn(ClassSpellingWarning(spellings, config.LabelColumn));

            // A column of strictly increasing integers reads as a row number — judged here, on the whole file
            // before the split, as the exclusions are: the shuffled partitions the loader sees no longer
            // increase, so a check there never fired in training. Advice, not an exclusion — a day counter can
            // be a real feature of a trend.
            var indexLike = readsFeatures
                ? CsvDataLoader.DetectMonotonicColumns(dataFilePath, config.LabelColumn)
                    .Where(c => !config.FeatureExclusions.Contains(c, StringComparer.OrdinalIgnoreCase)
                                && !config.ClaimedColumns.Contains(c, StringComparer.OrdinalIgnoreCase)
                                // The day of the year of daily rows counts up; it is no row number.
                                && !dates.Any(d => d.Parts.Contains(c, StringComparer.OrdinalIgnoreCase)))
                    .ToList()
                : [];
            if (indexLike.Count > 0)
            {
                Notices.Warn(
                    $"Possible ID/index column(s) (strictly increasing integers): {string.Join(", ", indexLike)} — " +
                    $"read as a feature, a row number lets the model learn the order of the rows. To exclude: " +
                    $"mloop features select --drop {indexLike[0]}");
            }

            // Whether a column was named below as what the rows came from: `--split-group` is said once.
            bool groupsNamed = false;

            // A column that by itself nearly is the label — judged on the whole file, here, like the exclusions: a copy of the
            // label (or something recorded after it) scores like the label in the data and is not there when the model is used,
            // and a copy with a little noise stays under the near-perfect-score warning. Advice, not an exclusion.
            if (readsFeatures && MLoop.Core.Diagnostics.SingleColumnLabelCheck.Applies(config.Task))
            {
                var notFeatures = (config.FeatureExclusions ?? [])
                    .Concat(config.ColumnOverrides?.Where(o => o.Value.Equals("ignore", StringComparison.OrdinalIgnoreCase)).Select(o => o.Key) ?? []);
                var copies = MLoop.Core.Diagnostics.SingleColumnLabelCheck.Find(dataFilePath, config.LabelColumn, config.Task, notFeatures);
                groupsNamed = copies.Any(c => c.NamesGroups);
                // The strongest column gets the whole sentence; the others are one line — the same paragraph said twice buries the run.
                if (copies.Count > 0)
                    Notices.Warn(SingleColumnCopyWarning(copies[0]));
                if (copies.Count > 1)
                    Notices.Warn(SingleColumnCopyAlso(copies.Skip(1).ToList()));
                // Two columns that hold the answer between them (a reading before and after it) pass the check above one by one.
                if (MLoop.Core.Diagnostics.ColumnPairLabelCheck.Find(dataFilePath, config.LabelColumn, config.Task,
                        notFeatures.Concat(config.RoleColumns).Concat(copies.Select(c => c.Column))) is { } pair)
                    Notices.Warn(ColumnPairWarning(pair));
            }

            // Rows written more than once land on both sides of the split, and the score is then partly for rows the model was trained
            // on. With a split group declared, what belongs together is held out together already. Advice, not a removal.
            if (readsFeatures && string.IsNullOrEmpty(config.SplitGroup))
            {
                var notRead = (config.FeatureExclusions ?? [])
                    .Concat(config.ColumnOverrides?.Where(o => o.Value.Equals("ignore", StringComparison.OrdinalIgnoreCase)).Select(o => o.Key) ?? [])
                    .Concat(config.RoleColumns);
                if (MLoop.Core.Diagnostics.CopiedRowsCheck.Find(dataFilePath, config.LabelColumn, config.Task, notRead) is { } copied)
                    Notices.Warn(CopiedRowsWarning(copied));
                else if (!groupsNamed && MLoop.Core.Diagnostics.NearRowsCheck.Find(dataFilePath, config.LabelColumn, config.Task, notRead) is { } near)
                    Notices.Warn(NearRowsWarning(near));
            }

            // Capture input schema before training (using enhanced detection).
            // Deliberately from the full dataset, not the train split — the schema must describe
            // every category the model may be asked to predict on.
            inputSchema = CaptureInputSchemaEnhanced(dataFilePath, config.LabelColumn, config.Task, config.ColumnOverrides, featureExclusions, config.CategoryColumns, config.WeightColumn, config.SplitGroup, config.SplitTime);

            // The label's type, decided from the whole file once — the schema just captured is what
            // evaluate and predict will load it as, so both partitions are loaded the same way.
            if (LabelKinds.AppliesAtTraining(config.Task)
                && inputSchema?.Columns.FirstOrDefault(c => c.Name.Equals(config.LabelColumn, StringComparison.OrdinalIgnoreCase)) is { } labelSchema)
            {
                config = config with { LabelKind = LabelKinds.For(config.Task, labelSchema.DataType) };
            }

            // Labels mostly 0 judged by absolute error: 0 to every row is the answer to beat, which a model of amounts does not.
            if (MLoop.Core.Evaluation.ZeroHeavyLabel.Notice(TrainingInput.LabelCells(dataFilePath, config.LabelColumn), config.Task, config.Metric) is { } zeroHeavy)
                Notices.Warn(zeroHeavy);

            // Stratify the train/test split for classification. The unstratified alternative is
            // ML.NET's TrainTestSplit (DataProviderBase.SplitData), which draws rows uniformly and
            // therefore leaves a rare class out of the test partition entirely with high probability
            // — 3 positives in 357 rows lands a positive-free test set about half the time, and every
            // classification metric that needs both classes is then undefined, which is what the
            // AUC-fallback chain was built to paper over.
            //
            // Note ML.NET's samplingKeyColumnName is NOT stratification: it is grouping (keeping equal
            // keys on one side to prevent leakage), so passing the label there would guarantee the
            // failure instead of preventing it. The split has to be done on the rows themselves.
            if (RequiresStratifiedSplit(config))
            {
                input.StratifiedSplitDirectory = Path.Combine(
                    Path.GetTempPath(), "mloop-split-" + Guid.NewGuid().ToString("N"));

                var split = new CsvSplitter().StratifiedSplit(
                    dataFilePath, config.LabelColumn, config.TestSplit,
                    outputDirectory: input.StratifiedSplitDirectory);

                // TestSplit stays on the config for provenance (the experiment records the fraction
                // that was actually requested); TrainingRunner switches to the pre-split path on the
                // presence of TestDataFile alone.
                config = config with { DataFile = split.TrainFile, TestDataFile = split.TestFile };

                Notices.Narrate(
                    $"[Info] Stratified split: train={split.TrainRows}, test={split.TestRows} " +
                    $"({string.Join(", ", split.PerClass.OrderBy(c => c.Value.Train + c.Value.Test)
                        .Select(c => $"'{c.Key}' {c.Value.Train}/{c.Value.Test}"))} as train/test)");
            }
        }

        input.Config = config;
        input.DataFilePath = dataFilePath;
        input.Schema = inputSchema;
    }

    /// <summary>
    /// How the model did on each held-out row, for the promotion to pair with production's (<see cref="HeldOutLosses"/>). The model is
    /// trained and saved: without this file the recorded scores are compared, so what goes wrong here is said and training goes on.
    /// </summary>
    private async Task SaveHeldOutLossesAsync(
        string experimentPath, TrainedModel trained, TrainingConfig config, string? dataFileHash, CancellationToken cancellationToken)
    {
        if (trained.EvaluationData is not { } heldOut || trained.EvaluationFile is null
            || MLoop.Core.Evaluation.PairedComparison.MeasureOf(config.Task) is null || TrainingRunner.IsTimeSeriesTask(config.Task))
            return;
        try
        {
            (await HeldOutLosses.OfAsync(trained.ScoringModel(_mlContext).Transform(heldOut), config.Task, config.LabelColumn, config.WeightColumn,
                trained.EvaluationFile, dataFileHash, trained.Calibration is not null,
                MetricPolicy.ResolveCanonicalMetricKey(config.CanonicalMetric, config.Task, trained.Metrics.Keys), cancellationToken))?.Write(experimentPath);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            Notices.Warn($"Could not write {ExperimentLayout.HeldOutLossesFileName}: {ex.Message} — the automatic promotion compares this model with production by the recorded scores.");
        }
    }

    /// <summary>
    /// The model against the declared present rule on the rows both answer. The model is trained and saved: what goes wrong here is the comparison's
    /// reason for not being there — which holds the model back from promotion — not the run's failure.
    /// </summary>
    private PresentRuleComparison? CompareWithPresentRule(TrainedModel trained, TrainingConfig config)
    {
        if (config.PresentRule is not { } rule)
            return null;
        if (trained.EvaluationData is not { } heldOut || trained.EvaluationFile is not { } file)
            return PresentRuleComparison.None(rule, "the run held out no rows");
        try
        {
            return PresentRuleComparison.Of(rule, trained.ScoringModel(_mlContext).Transform(heldOut), config.Task, config.LabelColumn, config.WeightColumn, file,
                MetricPolicy.ResolveCanonicalMetricKey(config.CanonicalMetric, config.Task, trained.Metrics.Keys));
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            return PresentRuleComparison.None(rule, ex.Message);
        }
    }

    /// <summary>The data a run trains on as <see cref="PrepareInputAsync"/> leaves it, with the temporary files it made.</summary>
    private sealed class PreparedTrainingInput(TrainingConfig config)
    {
        public TrainingConfig Config { get; set; } = config;
        public string DataFilePath { get; set; } = config.DataFile;
        public InputSchemaInfo? Schema { get; set; }

        /// <summary>
        /// The fingerprint of the data as the user has it — taken before any conversion or split makes a
        /// temporary copy, so the record names a file the user can check, not one only this process ever saw.
        /// Null for directory-based tasks, whose input is not one file.
        /// </summary>
        public string? DataFileHash { get; set; }

        /// <summary>The fingerprint of the file the data was prepared from, when that is another file (<c>TrainingConfig.SourceDataFile</c>).</summary>
        public string? SourceDataFileHash { get; set; }

        public string? TempEncodingFile { get; set; }
        public string? StratifiedSplitDirectory { get; set; }
    }

    /// <summary>
    /// A run's score for auto-time to judge it by, and its direction: the kept trial's validation score on the
    /// ranking metric (<see cref="TrainedModel.ValidationScore"/>) — or, where no search ran, the test-partition
    /// value of the task's primary metric, the only score such a run has.
    /// </summary>
    internal static (double Value, bool HigherIsBetter) SelectionScore(TrainedModel result, TrainingConfig config)
    {
        if (result.ValidationScore is { } validation && result.RankingMetric is { } ranked)
            return (validation, !MetricDirection.IsLowerBetter(ranked));
        return (GetPrimaryMetricValue(result.Metrics, config.CanonicalMetric, config.Task),
            !MetricDirection.IsLowerBetter(config.CanonicalMetric));
    }

    /// <summary>
    /// Collects basic data statistics from CSV for time estimation
    /// </summary>
    public static (int rowCount, int columnCount, bool hasTextFeatures, int classCount) CollectDataStats(
        string dataFilePath, string labelColumn, string task)
    {
        int rowCount = 0;
        int columnCount = 0;
        bool hasTextFeatures = false;
        var labelValues = new HashSet<string>();

        using var reader = new StreamReader(dataFilePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);

        var header = reader.ReadLine();
        if (string.IsNullOrEmpty(header))
            return (0, 0, false, 0);

        var columnNames = CsvFieldParser.ParseFields(header);
        columnCount = columnNames.Length;
        var labelIndex = Array.FindIndex(columnNames, c =>
            c.Equals(labelColumn, StringComparison.OrdinalIgnoreCase));

        // D2: class counting scans the FULL file — a sorted minority class appearing only past
        // row 1000 must not be missed, or a binary/multiclass label is misdetected as single-class
        // (Label=["OK"]), which corrupts time estimation and the promotion quality gate's 1/N
        // threshold. Text-feature detection stays sampled to the first 1000 rows: it is a heuristic
        // and the per-field scan is expensive.
        string? line;
        while ((line = reader.ReadLine()) != null)
        {
            if (!TableRows.IsRow(line, columnCount))
                continue;

            rowCount++;

            var fields = CsvFieldParser.ParseFields(line);

            // Collect label values for class counting (full-file scan)
            if (labelIndex >= 0 && labelIndex < fields.Length)
            {
                var value = fields[labelIndex].Trim();
                if (!string.IsNullOrEmpty(value))
                    labelValues.Add(value);
            }

            // Check for text features (any field with spaces likely text) — sampled heuristic
            if (!hasTextFeatures && rowCount <= 1000)
            {
                for (int i = 0; i < fields.Length; i++)
                {
                    if (i == labelIndex) continue;
                    var val = fields[i].Trim();
                    if (val.Contains(' ') && val.Length > 20
                        && !double.TryParse(val, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _))
                    {
                        hasTextFeatures = true;
                        break;
                    }
                }
            }
        }

        // Same composed question as the split above: a class count only means something when the
        // classes are values in a column.
        var isClassification =
            TrainingRunner.IsClassification(task) && !DataLoaderFactory.IsDirectoryBased(task);

        int classCount = isClassification ? labelValues.Count : 0;

        return (rowCount, columnCount, hasTextFeatures, classCount);
    }

    /// <summary>
    /// Gets the primary metric value from a metrics dictionary based on task type. Delegates to
    /// <see cref="TaskMetadata.ResolvePrimaryMetricValue"/> (the shared metric-value resolver) so
    /// the probe/main comparison here and the experiment index's BestMetric never diverge; an empty
    /// dictionary yields 0 to preserve this method's non-nullable contract.
    /// </summary>
    internal static double GetPrimaryMetricValue(Dictionary<string, double> metrics, string metricName, string task)
        => TaskMetadata.ResolvePrimaryMetricValue(metrics, metricName, task) ?? 0;

    /// <summary>
    /// Captures input schema with enhanced type detection using actual data values
    /// </summary>
    /// <summary>
    /// Builds the input schema for a directory-based model. At predict time the model
    /// consumes an image file path (string), so the schema advertises an ImagePath feature
    /// column plus the task's target columns: image classification has a single label column;
    /// object detection has a label vector (class names) plus a bounding-box vector.
    /// </summary>
    internal static InputSchemaInfo BuildDirectoryInputSchema(string labelColumn, string? task, int? classCount = null)
    {
        var label = string.IsNullOrWhiteSpace(labelColumn)
            ? ImageDirectoryLoader.DefaultLabelColumn
            : labelColumn;

        // Use MLoop's canonical dataType vocabulary (Numeric/Categorical/Text/Boolean), not the raw
        // .NET type name "String" — predict-time consumers map these to ML.NET DataKinds and a
        // classification label MUST resolve to String so the model's MapValueToKey accepts it.
        // ImagePath is a text feature; the class label is categorical.
        var columns = new List<ColumnSchema>
        {
            new ColumnSchema
            {
                Name = ImageDirectoryLoader.ImagePathColumn,
                DataType = SchemaDataTypes.Text,
                Purpose = "Feature"
            },
            new ColumnSchema
            {
                Name = label,
                DataType = SchemaDataTypes.Categorical,
                Purpose = "Label",
                // Class count (folder count) feeds the promotion quality gate's 1/N threshold
                // for image classification. Null when unknown (e.g. object detection, whose
                // classes come from annotations rather than subfolders).
                UniqueValueCount = classCount
            }
        };

        // Object detection additionally carries one bounding box (x0 y0 x1 y1) per labeled
        // object, so the label is a vector of class names alongside a float-vector of boxes.
        if (string.Equals(task, "object-detection", StringComparison.OrdinalIgnoreCase))
        {
            columns.Add(new ColumnSchema
            {
                Name = CocoDataLoader.BoundingBoxColumn,
                // The semantic name, like every other column this method writes. The raw .NET name
                // was tolerated only by ToDataKind's legacy branch and matched nothing in the
                // selections that ask "is this column numeric" — a producer speaking outside its own
                // vocabulary while its two sibling columns spoke it.
                DataType = SchemaDataTypes.Numeric,
                Purpose = "Label"
            });
        }

        return new InputSchemaInfo
        {
            CapturedAt = DateTime.UtcNow,
            Columns = columns
        };
    }

    /// <summary>
    /// Writes the training inputs' distribution beside the model — the reference drift is measured
    /// against (<see cref="ExperimentLayout.DriftProfileFileName"/>) — together with the distribution of
    /// the model's own answers over the same sampled rows. Only for models that read feature columns
    /// from a file; a failure is a warning, never a failed training.
    /// </summary>
    private async Task SaveDriftProfileAsync(
        string experimentPath, string dataFilePath, InputSchemaInfo? inputSchema, TrainingConfig config, string modelPath,
        CancellationToken cancellationToken)
    {
        if (inputSchema is null || !File.Exists(dataFilePath)
            || !MLoop.Core.Monitoring.DriftProfile.IsRecordedFor(config.Task))
            return;
        try
        {
            var sample = await MLoop.Core.Monitoring.DriftProfile.SampleCsvAsync(dataFilePath, cancellationToken: cancellationToken);
            // The columns that name a group of rows (a ranking's query, a recommendation's user and item) are identifiers: new
            // batches bring new ids, so profiled as inputs they read as the largest drift there is on every batch.
            var identifiers = new[] { config.GroupColumn, config.UserColumn, config.ItemColumn }.Where(c => !string.IsNullOrEmpty(c)).ToList();
            var profiled = new InputSchemaInfo
            {
                CapturedAt = inputSchema.CapturedAt,
                Columns = [.. inputSchema.Columns.Where(c => !identifiers.Contains(c.Name, StringComparer.OrdinalIgnoreCase))],
            };
            var profile = MLoop.Core.Monitoring.DriftProfile.Of(sample, profiled).ReadAs(config.Task)
                with
            { Prediction = AnswerProfile(sample, inputSchema, config, modelPath) };
            if (profile.Features.Count == 0 && profile.Texts is not { Count: > 0 } && profile.Prediction is null)
                return;
            await _fileSystem.WriteJsonAsync(
                _fileSystem.CombinePath(experimentPath, ExperimentLayout.DriftProfileFileName), profile, cancellationToken);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Whatever goes wrong in this side artifact, the model it describes is trained: a run that took minutes is not thrown away
            // for a profile (a table with a column the profile cannot name once failed here, after the search, with a dictionary error).
            Notices.Warn($"Could not write {ExperimentLayout.DriftProfileFileName}: {ex.Message} — drift cannot be measured for this model.");
        }
    }

    /// <summary>
    /// A forecasting model's series, copied beside it (<see cref="ExperimentLayout.SeriesFileName"/>): the model forecasts the points
    /// after it, so the forecast must not depend on the file it was read from staying where it was and as it was. A failure is a
    /// warning — the forecast then replays the file the config names, as before.
    /// </summary>
    internal static void SaveSeries(string experimentPath, string dataFilePath, TrainingConfig config)
    {
        if (!string.Equals(MLoop.Core.Models.TaskTypes.Canonical(config.Task), "forecasting", StringComparison.Ordinal)
            || !File.Exists(dataFilePath) || string.IsNullOrEmpty(config.LabelColumn))
            return;
        try
        {
            using var reader = new StreamReader(dataFilePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            if (reader.ReadLine() is not { } header)
                return;
            var fields = MLoop.Core.Prediction.CsvFieldParser.ParseFields(header);
            var column = Array.FindIndex(fields, f => f.Trim().Equals(config.LabelColumn, StringComparison.OrdinalIgnoreCase));
            if (column < 0)
                return;
            using var writer = new StreamWriter(Path.Combine(experimentPath, ExperimentLayout.SeriesFileName), false, new System.Text.UTF8Encoding(true));
            writer.WriteLine(config.LabelColumn);
            while (reader.ReadLine() is { } line)
            {
                if (line.Length == 0)
                    continue;
                var cells = MLoop.Core.Prediction.CsvFieldParser.ParseFields(line);
                writer.WriteLine(column < cells.Length ? cells[column].Trim() : "");
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Notices.Warn($"Could not write {ExperimentLayout.SeriesFileName}: {ex.Message} — the forecast will replay the training file, which has to stay where it is.");
        }
    }

    /// <summary>Rows of the drift sample the model is scored on for its answer profile.</summary>
    internal const int AnswerProfileRows = 5_000;

    /// <summary>
    /// The model's answers over the first <see cref="AnswerProfileRows"/> sampled rows it can answer, read the way a
    /// prediction log records them — scored through the same service <c>mloop serve</c> and
    /// <c>predict --json</c> use, so a class is spelled as the log spells it. <c>null</c> when the task's
    /// answer is not a class or a value, or when scoring fails (warned: input drift is still recorded).
    /// </summary>
    /// <remarks>
    /// The rows are training rows, so a model that memorized them answers them closer to their labels
    /// than it will answer new rows; the reference is then slightly sharper than live traffic. Accepted
    /// against the alternative of keeping the holdout's rows from inside the search, which no path
    /// exposes — and the input profile is built from the same rows, so both references describe one
    /// population.
    /// </remarks>
    private MLoop.Core.Monitoring.FeatureProfile? AnswerProfile(MLoop.Core.Monitoring.CsvSample sample, InputSchemaInfo schema, TrainingConfig config, string modelPath)
    {
        if (!MLoop.Core.Monitoring.DriftProfile.HasAnswerProfile(config.Task) || sample.Rows.Count == 0)
            return null;
        var dropped = schema.Columns.Where(c => c.Purpose == "Exclude").Select(c => c.Name)
            .Append(config.LabelColumn)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        // The loader removes an index column (a dataframe's, with an empty name or "Unnamed: 0") before it trains; the sample is read
        // from the file itself, and a row that kept it could not be scored ("Name cannot be null or white space").
        var kept = sample.Header.Select((name, i) => (Name: name.Trim(), Index: i))
            .Where(h => !dropped.Contains(h.Name) && !CsvDataLoader.IsLikelyIndexColumn(h.Name)).ToList();
        try
        {
            // A row the model cannot answer is not part of its answers, and one in the request would refuse all of them.
            var rows = InputRowCheck.AnswerableOfFile(
                    sample.Rows.Select(r => kept.ToDictionary(h => h.Name, h => (object)(h.Index < r.Length ? r[h.Index] ?? "" : ""), StringComparer.OrdinalIgnoreCase)),
                    schema, config.Task)
                .Take(AnswerProfileRows).ToArray();
            if (rows.Length == 0)
            {
                Notices.Warn("No sampled row has a value in the model's input columns — answer drift cannot be measured for this model.");
                return null;
            }
            var result = new PredictionService(_mlContext).Predict(rows, schema, modelPath, config.Task, config.LabelColumn);
            return MLoop.Core.Monitoring.DriftProfile.PredictionProfileOf(
                config.Task, result.Rows.Select(r => (object?)PredictionLogOutput.Of(r)).ToList());
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Notices.Warn($"Could not profile the model's answers: {ex.Message} — answer drift cannot be measured for this model.");
            return null;
        }
    }

    /// <summary>
    /// The layout training reads <paramref name="dataFile"/> by, or null when it cannot be inferred. The schema is then typed from the
    /// values alone, which can differ from what the model was trained on, so it is said: a prediction made from such a schema can be refused.
    /// </summary>
    internal static ColumnLayout? InferredLayout(MLContext mlContext, string dataFile, string? labelColumn)
    {
        try
        {
            // Without a label, as the training loader infers it: an empty name is no column, the inference refused it, and the
            // schema of every label-less model was typed from the values alone.
            return ColumnLayoutInference.Infer(mlContext, dataFile, string.IsNullOrEmpty(labelColumn) ? null : labelColumn);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Notices.Warn("The kinds of the columns were recorded from their values alone, because the layout training reads the file by could not be inferred: "
                + $"{ex.Message.TrimEnd('.')}. If training read a column as another kind, predictions of this model can be refused; check one before using it.");
            return null;
        }
    }

    private InputSchemaInfo? CaptureInputSchemaEnhanced(string dataFile, string labelColumn, string? taskType = null, Dictionary<string, string>? columnOverrides = null,
        IReadOnlyList<ExcludedColumn>? featureExclusions = null, IReadOnlyCollection<string>? categoryColumns = null,
        string? weightColumn = null, string? splitGroup = null, string? splitTime = null)
    {
        try
        {
            // Get all columns from the file with UTF-8 encoding
            string? firstLine;
            using (var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                firstLine = reader.ReadLine();
            }

            if (string.IsNullOrEmpty(firstLine))
            {
                return null;
            }

            var columnNames = CsvFieldParser.ParseFields(firstLine);

            // Read sample of data lines for type inference (not full file -- saves memory)
            var sampleLines = new List<string>();
            using (var sampleReader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
            {
                sampleReader.ReadLine(); // skip header
                string? sampleLine;
                while (sampleLines.Count < 1000 && (sampleLine = sampleReader.ReadLine()) != null)
                {
                    if (TableRows.IsRow(sampleLine, columnNames.Length))
                        sampleLines.Add(sampleLine);
                }
            }
            var dataLines = sampleLines.ToArray();

            // The inferred layout first; the values decide where it says nothing
            var layout = InferredLayout(_mlContext, dataFile, labelColumn);

            // Track label column's inferred DataKind.
            // CsvDataLoader converts Boolean labels -> String for MapValueToKey compatibility.
            // Schema must reflect this so PredictionEngine uses the correct type.
            var labelInferredKind = layout?.Options.Columns
                .FirstOrDefault(c => c.Name != null && c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                ?.DataKind;

            var columns = new List<ColumnSchema>();

            foreach (var colName in columnNames)
            {
                // An index column of a dataframe (an empty name, "Unnamed: 0") is removed before the model is trained and again before a
                // file is scored, so the model has no such input. Recorded as a feature, a column named "" could not be given to the
                // model's schema at all - every prediction of a model trained on such a file failed with "Name cannot be null or white space".
                if (CsvDataLoader.IsLikelyIndexColumn(colName))
                    continue;
                var colIndex = Array.IndexOf(columnNames, colName);
                var purpose = GetColumnPurposeEnhanced(colName, labelColumn, layout);
                var (dataType, categoricalValues, uniqueCount) = InferColumnTypeFromData(
                    colName, colIndex, dataLines, layout);

                // If label column was inferred as Boolean by InferColumns,
                // CsvDataLoader converts it to String (for MapValueToKey compatibility).
                // Record as "Categorical" so PredictionEngine overrides to String type.
                // Skip this for regression — Boolean labels become Single (numeric),
                // so schema should remain "Numeric" for regression tasks.
                var isRegressionCapture = string.Equals(taskType, "regression", StringComparison.OrdinalIgnoreCase)
                                       || string.Equals(taskType, "Regression", StringComparison.OrdinalIgnoreCase);
                if (purpose == "Label" && labelInferredKind == DataKind.Boolean && dataType == SchemaDataTypes.Numeric
                    && !isRegressionCapture)
                {
                    dataType = SchemaDataTypes.Categorical;
                }

                // A binary label written as other numbers (0.0 / 1.0, 1 / 2) is read as its two spellings, as OK / NG are
                // (CsvDataLoader): the schema records it so too, with its vocabulary, so that evaluate and predict name and score
                // the classes the way the data wrote them. Recorded as a number it had no vocabulary, and evaluate's metrics
                // read every actual label as the second class.
                if (purpose == "Label" && labelInferredKind is DataKind.Single or DataKind.Double && dataType == SchemaDataTypes.Numeric
                    && string.Equals(TaskTypes.Canonical(taskType), "binary-classification", StringComparison.Ordinal))
                {
                    dataType = SchemaDataTypes.Categorical;
                }

                // If InferColumns classified a text column as Ignored,
                // but InferColumnTypeFromData detected it as Text, override purpose to Feature.
                // This aligns schema metadata with TrainingRunner's BuildColumnInformation behavior.
                // Not for a column the exclusion decision already dropped: MarkColumnsAsExcluded
                // below records it as "Exclude", and announcing "→ Text Feature" first would tell
                // the user two contradictory things about the same column.
                if (purpose == "Ignore" && dataType == SchemaDataTypes.Text
                    && featureExclusions?.Any(e => e.Name.Equals(colName, StringComparison.OrdinalIgnoreCase)) != true)
                {
                    purpose = "Feature";
                    Notices.Narrate($"[Info] Column '{colName}' reclassified: Ignored → Text Feature");
                }

                // A string feature's recorded type is what training does with it: Categorical when the
                // run one-hot encodes it (CategoryColumns), Text when it featurizes it as text. The two
                // used to disagree — the schema said Categorical for columns training read as text.
                // A column of numbers keeps whatever the inference said, and so does a yes/no column — the
                // loader reads it as a boolean, never as a string to encode; a typed column is settled by the
                // override below.
                if (categoryColumns != null && purpose == "Feature" && dataType != SchemaDataTypes.Boolean
                    && IsStringColumn(colIndex, dataLines))
                {
                    if (categoryColumns.Contains(colName, StringComparer.OrdinalIgnoreCase))
                    {
                        if (dataType != SchemaDataTypes.Categorical)
                        {
                            var (values, count, _) = CollectCategoricalValues(colIndex, dataLines);
                            (dataType, categoricalValues, uniqueCount) = (SchemaDataTypes.Categorical, values, count);
                        }
                    }
                    else if (dataType == SchemaDataTypes.Categorical)
                    {
                        (dataType, categoricalValues) = (SchemaDataTypes.Text, null);
                    }
                }

                // Apply column type overrides from mloop.yaml
                if (columnOverrides != null &&
                    columnOverrides.TryGetValue(colName, out var overrideType))
                {
                    var normalizedType = overrideType.ToLowerInvariant();
                    var originalType = dataType;
                    var originalPurpose = purpose;

                    switch (normalizedType)
                    {
                        case "text":
                        case MLoop.Core.Training.AnswerShares.TypeName:
                            dataType = SchemaDataTypes.Text;
                            if (purpose != "Label") purpose = "Feature";
                            break;
                        case "categorical":
                            dataType = SchemaDataTypes.Categorical;
                            if (purpose != "Label") purpose = "Feature";
                            break;
                        case "numeric":
                            dataType = SchemaDataTypes.Numeric;
                            if (purpose != "Label") purpose = "Feature";
                            break;
                        case "ignore":
                            purpose = "Exclude";
                            break;
                    }

                    if (dataType != originalType || purpose != originalPurpose)
                    {
                        // The weight joins the overrides as `ignore` (TrainingConfig.ColumnOverrides) whether
                        // it came from mloop.yaml or --weight; name it for what it is, not where it was not.
                        var origin = string.Equals(colName, weightColumn, StringComparison.OrdinalIgnoreCase)
                            ? "weight column"
                            : string.Equals(colName, splitGroup, StringComparison.OrdinalIgnoreCase) ? "split group"
                            : string.Equals(colName, splitTime, StringComparison.OrdinalIgnoreCase) ? "split time" : "mloop.yaml";
                        Notices.Narrate($"[Info] Column '{colName}' overridden: {originalType}/{originalPurpose} → {dataType}/{purpose} ({origin})");
                    }
                }

                columns.Add(new ColumnSchema
                {
                    Name = colName,
                    DataType = dataType,
                    Purpose = purpose,
                    CategoricalValues = categoricalValues,
                    UniqueValueCount = uniqueCount,
                    // Settled with the column's values, once every row is counted (CollectCompleteCategoricalValues).
                    ReadAsText = purpose == "Feature" && dataType == SchemaDataTypes.Categorical
                        && (layout?.FileColumn(colName)?.Kind == DataKind.String || columnOverrides?.ContainsKey(colName) == true)
                });
            }

            // Mark the columns featurization drops (DateTime / sparse / constant / identifier) as "Exclude", so
            // the saved schema describes exactly the feature set the model was fitted on — predict
            // and evaluate replay it through CsvDataLoader.RemoveExcludedColumns.
            //
            // The set is not re-derived here. It is the same decision the loader applies, taken once
            // by CsvDataLoader.DetermineExcludedColumns: this method used to mirror the loader's
            // constant/sparse rules against its own 200-row sample, which is a second implementation
            // of a data-dependent rule and therefore a drift waiting to happen (CLAUDE.md
            // "Single-Source Authorities").
            MarkColumnsAsExcluded(columns, featureExclusions);

            // BUG-R2-06: Collect complete categorical values from the FULL file.
            // The 1000-row sample above is only for type inference heuristics.
            // For ordered data, the sample may miss categorical values that appear later.
            CollectCompleteCategoricalValues(dataFile, columns, columnNames);

            // Class numbers, and yes/no words written several ways, are loaded as values: what the data wrote is kept here.
            RecordValueClasses(dataFile, columns, columnNames, taskType);

            // A NER label cell is a sentence's worth of tags; its classes are the tags, not the cells.
            if (TaskTypes.Canonical(taskType) == "ner")
                CountLabelTags(dataFile, columns, columnNames, labelColumn);

            return new InputSchemaInfo
            {
                Columns = columns,
                CapturedAt = DateTime.UtcNow
            };
        }
        catch (Exception ex)
        {
            Notices.Warn($"Failed to capture input schema: {ex.Message}");
            return null;
        }
    }

    private string GetColumnPurposeEnhanced(
        string columnName,
        string labelColumn,
        ColumnLayout? layout)
    {
        // Exact match for label
        if (columnName == labelColumn)
            return "Label";

        // The inferred layout
        if (layout != null)
        {
            if (layout.Label == columnName)
                return "Label";
            if (layout.Of(ColumnLayoutPurpose.Ignore).Contains(columnName))
                return "Ignore";
        }

        // Default: treat as Feature
        return "Feature";
    }

    private (string DataType, List<string>? CategoricalValues, int? UniqueCount) InferColumnTypeFromData(
        string columnName,
        int colIndex,
        string[] dataLines,
        ColumnLayout? layout)
    {
        // First the inferred layout
        if (layout != null)
        {
            if (layout.Of(ColumnLayoutPurpose.Categorical).Contains(columnName))
            {
                var (values, count, filled) = CollectCategoricalValues(colIndex, dataLines);
                if (count > 0 && dataLines.Length > 0 && LooksLikeText(colIndex, dataLines, count)
                    && !CategoryColumns.IsCategory(Sample(colIndex, dataLines), count, filled, dataLines.Length))
                {
                    Notices.Narrate($"[Info] Column '{columnName}' reclassified: Categorical → Text (text-like content: {count} unique values in {dataLines.Length} rows)");
                    return (SchemaDataTypes.Text, null, count);
                }
                return (SchemaDataTypes.Categorical, values, count);
            }
            if (layout.Of(ColumnLayoutPurpose.Text).Contains(columnName))
                return (SchemaDataTypes.Text, null, null);
            // A number or a yes/no column the layout read as one, by its own name — the kind a prediction must
            // load it as (SchemaDataTypes.FeatureLoadKind). Recorded as a category, a yes/no column was loaded
            // as text at prediction and the model saw a missing value in every row.
            if (layout.FileColumn(columnName) is { Purpose: ColumnLayoutPurpose.Numeric } read)
                return read.Kind == DataKind.Boolean
                    ? (SchemaDataTypes.Boolean, null, null)
                    : (SchemaDataTypes.Numeric, null, null);
        }

        // Fallback: Infer type from actual values
        if (colIndex < 0 || dataLines.Length == 0)
            return ("Unknown", null, null);

        var uniqueValues = new HashSet<string>();
        int numericCount = 0;
        int missingCount = 0;
        int totalCount = 0;

        foreach (var line in dataLines)
        {
            var values = CsvFieldParser.ParseFields(line);
            if (colIndex >= values.Length)
                continue;

            var value = values[colIndex].Trim();
            if (string.IsNullOrEmpty(value))
                continue;

            totalCount++;
            uniqueValues.Add(value);

            // Numeric as the loader reads it — invariant, whatever the machine's culture.
            if (double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _))
            {
                numericCount++;
            }
            else if (NumericLabelCheck.ReadsAsNumberOrMissing(value))
            {
                missingCount++;
            }
        }

        if (totalCount == 0)
            return ("Unknown", null, null);

        // Determine type based on data analysis
        // NA among numbers is a missing number to the loader, so the model read the column as numbers. Counted as text it made the schema call
        // the column a category, and no prediction could be given to the model again.
        double numericRatio = numericCount == 0 ? 0 : (double)numericCount / (totalCount - missingCount);
        int uniqueCount = uniqueValues.Count;

        // High numeric ratio (>90%) = Numeric column
        if (numericRatio > 0.9)
        {
            return (SchemaDataTypes.Numeric, null, null);
        }

        // A category or text — the rule training featurizes by (CategoryColumns), not a copy of it.
        if (CategoryColumns.IsCategory(Sample(colIndex, dataLines), uniqueCount, totalCount, totalCount))
        {
            var categoricalValues = uniqueValues.OrderBy(v => v, StringComparer.Ordinal).ToList();
            return (SchemaDataTypes.Categorical, categoricalValues, uniqueCount);
        }

        return (SchemaDataTypes.Text, null, uniqueCount);
    }

    /// <summary>Whether some non-empty value of the column reads neither as a number nor as a missing one.</summary>
    private static bool IsStringColumn(int colIndex, string[] dataLines)
    {
        foreach (var line in dataLines)
        {
            var values = CsvFieldParser.ParseFields(line);
            if (colIndex < values.Length && values[colIndex].Trim() is { Length: > 0 } value
                && !NumericLabelCheck.ReadsAsNumberOrMissing(value))
                return true;
        }
        return false;
    }

    private (List<string>? Values, int Count, int Filled) CollectCategoricalValues(int colIndex, string[] dataLines)
    {
        var uniqueValues = new HashSet<string>();
        var filled = 0;

        foreach (var line in dataLines)
        {
            var values = CsvFieldParser.ParseFields(line);
            if (colIndex < values.Length)
            {
                var value = values[colIndex].Trim();
                if (!string.IsNullOrEmpty(value))
                {
                    filled++;
                    uniqueValues.Add(value);
                }
            }
        }

        return (uniqueValues.OrderBy(v => v, StringComparer.Ordinal).ToList(), uniqueValues.Count, filled);
    }

    /// <summary>
    /// Whether column <paramref name="colIndex"/> of <paramref name="dataLines"/> reads as natural
    /// text rather than categorical codes — <see cref="TextLikeness"/> decides; this only pulls the
    /// column's values out of CSV lines.
    /// </summary>
    public static bool LooksLikeText(int colIndex, string[] dataLines, int uniqueCount) =>
        TextLikeness.LooksLikeText(Sample(colIndex, dataLines), uniqueCount, dataLines.Length);

    /// <summary>The first non-empty values of a column, as many as <see cref="TextLikeness"/> reads.</summary>
    private static List<string> Sample(int colIndex, string[] dataLines)
    {
        var sample = new List<string>();
        foreach (var line in dataLines)
        {
            if (sample.Count >= TextLikeness.SampleSize)
                break;
            var fields = CsvFieldParser.ParseFields(line);
            if (colIndex >= fields.Length)
                continue;
            var value = fields[colIndex].Trim();
            if (!string.IsNullOrEmpty(value))
                sample.Add(value);
        }
        return sample;
    }

    /// <summary>
    /// Applies the run's single featurization-exclusion decision to the captured schema.
    /// </summary>
    /// <remarks>
    /// Columns already excluded for another reason (a "ignore" column override, or the label) keep
    /// their existing purpose — the exclusion set only ever adds exclusions.
    /// </remarks>
    private static void MarkColumnsAsExcluded(
        List<ColumnSchema> columns, IReadOnlyList<ExcludedColumn>? featureExclusions)
    {
        if (featureExclusions is null || featureExclusions.Count == 0) return;

        foreach (var exclusion in featureExclusions)
        {
            var index = columns.FindIndex(c => c.Name.Equals(exclusion.Name, StringComparison.OrdinalIgnoreCase));
            if (index < 0) continue;

            var col = columns[index];
            if (col.Purpose is "Label" or "Exclude") continue;

            columns[index] = new ColumnSchema
            {
                Name = col.Name,
                DataType = exclusion.Reason,
                Purpose = "Exclude",
                CategoricalValues = null,
                UniqueValueCount = exclusion.Reason == SchemaDataTypes.ExcludedConstant ? 1 : null
            };
        }
    }

    /// <summary>
    /// Collects the complete set of categorical values for every categorical column. The set
    /// must be complete to prevent predict-time failures when unseen categories appear.
    /// Memory-efficient: only stores unique values per column, not all rows.
    /// </summary>
    internal static void CollectCompleteCategoricalValues(
        string dataFile, List<ColumnSchema> columns, string[] columnNames)
    {
        // Find categorical columns that need complete value collection — both Features and the
        // Label. D2: the label is structurally critical (the promotion quality gate derives its
        // 1/N threshold from the label's UniqueValueCount), so a head-sampled single-class label
        // (Label=["OK"]) would corrupt the gate. Regression labels are Numeric, not Categorical,
        // so they are naturally excluded by the DataType check.
        var catColumns = new Dictionary<int, ColumnSchema>();
        foreach (var col in columns)
        {
            if (col.DataType == SchemaDataTypes.Categorical && (col.Purpose == "Feature" || col.Purpose == "Label"))
            {
                var idx = Array.IndexOf(columnNames, col.Name);
                if (idx >= 0) catColumns[idx] = col;
            }
        }

        if (catColumns.Count == 0) return;

        // Stream through file counting occurrences per value (no full-file memory load). Counts
        // rather than a plain set: the label's class distribution is what tells the promotion gate
        // how strong a "predict the majority class every time" model would be, and this pass already
        // visits every row, so measuring it costs no extra IO.
        var valueCounts = catColumns.ToDictionary(kv => kv.Key, _ => new Dictionary<string, int>(StringComparer.Ordinal));

        using var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        reader.ReadLine(); // skip header

        string? line;
        var cells = new CsvCells();
        while ((line = reader.ReadLine()) != null)
        {
            cells.Read(line);
            foreach (var (colIndex, counts) in valueCounts)
            {
                if (colIndex < cells.Count)
                {
                    var value = cells[colIndex].Trim();
                    if (!value.IsEmpty)
                        CollectionsMarshal.GetValueRefOrAddDefault(counts.GetAlternateLookup<ReadOnlySpan<char>>(), value, out _)++;
                }
            }
        }

        // Update column schemas with complete categorical values
        // ColumnSchema uses init-only properties, so replace items in the list
        foreach (var (colIndex, col) in catColumns)
        {
            var counts = valueCounts[colIndex];
            var listIndex = columns.IndexOf(col);
            if (listIndex >= 0)
            {
                columns[listIndex] = new ColumnSchema
                {
                    Name = col.Name,
                    DataType = col.DataType,
                    Purpose = col.Purpose,
                    CategoricalValues = counts.Keys.OrderBy(v => v, StringComparer.Ordinal).ToList(),
                    UniqueValueCount = counts.Count,
                    ReadAsText = col.ReadAsText && SchemaDataTypes.AreYesNoWords(counts.Keys),
                    // Only for the label: on a feature this number would describe nothing the
                    // pipeline acts on, and a plausible-looking value invites a use it cannot support.
                    MajorityClassRatio = col.Purpose == "Label" ? MajorityShare(counts) : null
                };
            }
        }
    }

    /// <summary>
    /// Records how the data wrote each class of a label the model holds as a value (<see cref="ColumnSchema.ClassSpellings"/>), and for
    /// classes written as numbers how many there are and the share of the most common one, from the whole file. Nothing to record for a label read as text, or for a task that does not answer with a class.
    /// </summary>
    internal static void RecordValueClasses(string dataFile, List<ColumnSchema> columns, string[] columnNames, string? taskType)
    {
        var listIndex = columns.FindIndex(c => c.Purpose == "Label");
        if (listIndex < 0)
            return;
        var label = columns[listIndex];
        var task = TaskTypes.Canonical(taskType);
        var numbers = task is not null && LabelKinds.AppliesAtTraining(task) && label.DataType == SchemaDataTypes.Numeric;
        var words = task == "binary-classification" && label.CategoricalValues is { Count: > 2 } values
            && BinaryLabelVocabulary.AreYesNoWords(values);
        var labelIndex = Array.IndexOf(columnNames, label.Name);
        if (labelIndex < 0 || !(numbers || words))
            return;

        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        using var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        reader.ReadLine(); // header
        var cells = new CsvCells();
        while (reader.ReadLine() is { } line)
        {
            cells.Read(line);
            if (labelIndex < cells.Count && cells[labelIndex].Trim() is { Length: > 0 } value)
                CollectionsMarshal.GetValueRefOrAddDefault(counts.GetAlternateLookup<ReadOnlySpan<char>>(), value, out _)++;
        }

        // Classes written as numbers are counted here, as classes written as words are in CollectCompleteCategoricalValues: the
        // promotion floor is made of the two figures, and without them a model that answers one class passed it.
        var classes = numbers ? NumericClassSpellings.Classes(counts) : null;
        columns[listIndex] = new ColumnSchema
        {
            Name = label.Name,
            DataType = label.DataType,
            Purpose = label.Purpose,
            CategoricalValues = label.CategoricalValues,
            UniqueValueCount = classes?.Count ?? label.UniqueValueCount,
            MajorityClassRatio = classes is null ? label.MajorityClassRatio : MajorityShare(classes.ToDictionary(c => c.Spelling, c => c.Rows)),
            ReadByName = label.ReadByName,
            ClassSpellings = classes is null ? BinaryLabelVocabulary.MostCommon(counts) : [.. classes.Select(c => c.Spelling)],
        };
    }

    /// <summary>
    /// Records a NER label's tags as its classes: the tag vocabulary, how many tags there are, and
    /// the share of words carrying the most common one. The quality gate reads these as it reads a
    /// class column's — a cell of tags counted as one class made N the number of distinct
    /// sentences, the 1/N floor effectively zero, and a model that answers O everywhere promotable.
    /// </summary>
    internal static void CountLabelTags(string dataFile, List<ColumnSchema> columns, string[] columnNames, string labelColumn)
    {
        var labelIndex = Array.FindIndex(columnNames, n => n.Equals(labelColumn, StringComparison.OrdinalIgnoreCase));
        var listIndex = columns.FindIndex(c => c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase));
        if (labelIndex < 0 || listIndex < 0)
            return;

        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        using var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        reader.ReadLine(); // header
        string? line;
        while ((line = reader.ReadLine()) != null)
        {
            var fields = CsvFieldParser.ParseFields(line);
            if (labelIndex >= fields.Length)
                continue;
            foreach (var tag in TagSequence.Split(fields[labelIndex]))
                counts[tag] = counts.GetValueOrDefault(tag) + 1;
        }

        var label = columns[listIndex];
        columns[listIndex] = new ColumnSchema
        {
            Name = label.Name,
            DataType = label.DataType,
            Purpose = label.Purpose,
            CategoricalValues = counts.Keys.OrderBy(v => v, StringComparer.Ordinal).ToList(),
            UniqueValueCount = counts.Count,
            MajorityClassRatio = MajorityShare(counts)
        };
    }

    /// <summary>
    /// The share of labelled rows in the most common class — the accuracy of a model that always
    /// predicts that class. Null when nothing was counted, so the caller can tell "not measured"
    /// from a genuine ratio.
    /// </summary>
    private static double? MajorityShare(Dictionary<string, int> counts)
    {
        if (counts.Count == 0) return null;

        long total = counts.Values.Sum(c => (long)c);
        return total > 0 ? counts.Values.Max() / (double)total : null;
    }

    /// <summary>
    /// Warns when the run's accuracy does not beat always predicting the most common class.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A high-looking accuracy on an imbalanced label can be worse than a constant: 0.986 against a
    /// 0.992 majority share was observed repeatedly in a downstream catalogue. The promotion gate
    /// already refuses that model <em>when it is judged on accuracy</em> — its floor is
    /// <c>max(1/N, majority share)</c>. This covers the gap that leaves: a run optimizing
    /// <c>f1_score</c> or a macro metric is judged by a floor that knows nothing about the majority
    /// share, so it can promote while its accuracy figure is meaningless.
    /// </para>
    /// <para>
    /// Silent when the gate's own metric is accuracy — it would say the same thing twice, once here
    /// and once as the staging reason.
    /// </para>
    /// </remarks>
    private static void WarnIfAccuracyDoesNotBeatTheMajorityClass(
        TrainingConfig config, IReadOnlyDictionary<string, double> metrics, InputSchemaInfo? schema)
    {
        var majorityShare = schema?.Columns?
            .FirstOrDefault(c => c.Name.Equals(config.LabelColumn, StringComparison.OrdinalIgnoreCase))
            ?.MajorityClassRatio;
        if (majorityShare is not > 0)
            return;

        var judgedOn = MetricPolicy.ResolveCanonicalMetricKey(config.CanonicalMetric, config.Task, metrics.Keys);
        if (judgedOn is "accuracy" or "micro_accuracy")
            return;

        if (!metrics.TryGetValue("accuracy", out var accuracy) || accuracy > majorityShare)
            return;

        // No markup in the text. The seam strips it before the event is emitted, but only when the
        // markup parses — an unescaped bracket anywhere in it and the raw string goes out verbatim.
        // A message a machine reads should not be carrying display tags in the first place.
        Notices.Warn(
            $"Accuracy {accuracy:F4} does not beat always predicting the most common class " +
            $"({majorityShare:P1} of rows). The model is judged on {judgedOn ?? "another metric"}, " +
            "so the promotion gate's accuracy floor does not apply here — read the accuracy figure " +
            "against that baseline, not against 0.");
    }
}
