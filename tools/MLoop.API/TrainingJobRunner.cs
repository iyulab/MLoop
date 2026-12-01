using System.Threading.Channels;
using MLoop.API;
using MLoop.CLI.Infrastructure.Configuration;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Training;

/// <summary>
/// Background service that processes training jobs from a queue.
/// Integrates with ASP.NET Core's hosted service lifecycle for graceful shutdown.
/// </summary>
public class TrainingJobRunner : BackgroundService
{
    private readonly Channel<string> _jobChannel;
    private readonly TrainingJobStore _jobStore;
    private readonly IServiceProvider _serviceProvider;
    private readonly ILogger<TrainingJobRunner> _logger;

    public TrainingJobRunner(
        TrainingJobStore jobStore,
        IServiceProvider serviceProvider,
        ILogger<TrainingJobRunner> logger)
    {
        _jobChannel = Channel.CreateUnbounded<string>(new UnboundedChannelOptions
        {
            SingleReader = true
        });
        _jobStore = jobStore;
        _serviceProvider = serviceProvider;
        _logger = logger;

        // Jobs a previous server process accepted and never started: the 202 promised to train them.
        foreach (var queued in jobStore.GetQueuedJobs())
            EnqueueJob(queued.JobId);
    }

    /// <summary>
    /// Enqueue a job ID for background processing.
    /// </summary>
    public void EnqueueJob(string jobId)
    {
        _jobChannel.Writer.TryWrite(jobId);
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        _logger.LogInformation("Training job runner started");

        await foreach (var jobId in _jobChannel.Reader.ReadAllAsync(stoppingToken))
        {
            var job = _jobStore.GetJob(jobId);
            if (job == null)
            {
                _logger.LogWarning("Job '{JobId}' not found in store, skipping", jobId);
                continue;
            }

            await ProcessJobAsync(job, stoppingToken);
        }

        _logger.LogInformation("Training job runner stopped");
    }

    /// <summary>
    /// Promotes the job's experiment when it beats production on the metric the job optimized —
    /// the same comparison <c>mloop train</c> makes. This used to pass the first key of the result's
    /// metric dictionary, which for binary classification is always <c>accuracy</c>, so a job
    /// trained for AUC was promoted (or not) on accuracy.
    /// </summary>
    public static Task<bool> PromoteIfBetterAsync(
        IModelRegistry registry,
        TrainingConfig config,
        TrainingResult result,
        MLoop.Ops.Interfaces.PromotionOrigin? origin,
        CancellationToken cancellationToken)
        => registry.AutoPromoteAsync(config.ModelName, result.ExperimentId, config.CanonicalMetric, origin, cancellationToken);

    private async Task ProcessJobAsync(TrainingJob job, CancellationToken stoppingToken)
    {
        try
        {
            _jobStore.UpdateStatus(job.JobId, JobStatus.Running, "Training started");
            _logger.LogInformation("Training job '{JobId}' started for model '{ModelName}'",
                job.JobId, job.ModelName);

            // Every warning the job raises — preparing the data and training, as `mloop train` prints them — is the
            // job's to report; collected in this job's flow, so a prediction served meanwhile adds nothing to it.
            using var warnings = WarningConsole.Collect();

            // Create a scoped service provider for this job
            using var scope = _serviceProvider.CreateScope();
            var trainingEngine = scope.ServiceProvider
                .GetRequiredService<MLoop.CLI.Infrastructure.ML.ITrainingEngine>();
            var registry = scope.ServiceProvider.GetRequiredService<IModelRegistry>();

            // The project's model definition, as `mloop train` reads it — columns, weight, the
            // ranking/recommendation/time-series columns — with the request in the command line's place.
            var (definition, refusal) = await TrainingDefinition.ResolveAsync(
                scope.ServiceProvider.GetRequiredService<ConfigLoader>(),
                new TrainingDefinition.Request(
                    ModelName: job.ModelName, Task: job.Task, Label: job.LabelColumn, TimeLimitSeconds: job.TimeLimitSeconds, Metric: job.Metric,
                    TestSplit: job.TestSplit, Weight: job.Weight, MaxTrials: job.MaxTrials, Epochs: job.Epochs, Ensemble: job.Ensemble, Portable: job.Portable),
                stoppingToken);
            if (definition is null)
                throw new InvalidOperationException(refusal);
            var projectRoot = scope.ServiceProvider.GetRequiredService<ProjectRootPath>().Value;
            var notes = new List<string>();
            var testSplit = definition.Training?.TestSplit ?? ConfigDefaults.DefaultTestSplit;
            string trainFile;
            string? testFile = null;
            if (DataLoaderFactory.IsDirectoryBased(definition.Task))
            {
                // A directory of images is read by its task's trainer, as `mloop train` hands it over: no table to
                // merge, sample or balance up front (the trainer oversamples its own training split).
                trainFile = Path.GetFullPath(job.DataFile);
            }
            else
            {
                // The data the job trains on, prepared as `mloop train` prepares its own: more files merged after
                // the first (a file without the weight column counts 1), then read as a table, sampled to
                // MaxRows, rows without a label dropped.
                var dataFile = job.DataFile;
                if (job.AdditionalDataFiles.Count > 0)
                {
                    var merge = await TrainingDataFiles.MergeAsync(
                        [Path.GetFullPath(job.DataFile), .. job.AdditionalDataFiles.Select(Path.GetFullPath)],
                        definition.Weight,
                        Path.Combine(projectRoot, ".mloop", "merged", $"{job.JobId}.csv"));
                    dataFile = merge.Path ?? throw new InvalidOperationException($"{merge.Error} {merge.Guidance}");
                }
                // A file with nothing to learn from is said to be that, as `mloop train` says it, before a reader reports its own state.
                if (TrainingInput.EmptyDataFileRefusal(dataFile, definition.Task) is { } emptyRefusal)
                    throw new InvalidOperationException($"{emptyRefusal} {TrainingInput.EmptyDataFileGuidance}");
                if (TrainingInput.HeaderOnlyDataFileRefusal(dataFile, definition.Task) is { } headerOnlyRefusal)
                    throw new InvalidOperationException($"{headerOnlyRefusal} {TrainingInput.HeaderOnlyDataFileGuidance}");
                if (TrainingInput.DuplicateColumnRefusal(dataFile, definition.Task) is { } duplicateRefusal)
                    throw new InvalidOperationException($"{duplicateRefusal} {TrainingInput.DuplicateColumnGuidance}");
                // A column read through a text encoder that cannot run yet fails here, as `mloop train` refuses it.
                if (TrainingInput.EncoderColumnsRefusal(definition) is { } encoderMissing)
                    throw new InvalidOperationException($"{encoderMissing.Message} {encoderMissing.Hint}");
                // A text task that cannot learn from the table fails here, before an experiment is made, as `mloop train` refuses it.
                if (TrainingInput.TextDataRefusal(dataFile, definition, job.AllowUnreadText) is { } textRefusal)
                    throw new InvalidOperationException($"{textRefusal.Message} {textRefusal.Hint}");
                var prepared = await TrainingInput.PrepareAsync(dataFile, definition, job.MaxRows, projectRoot);
                if (prepared.DroppedMissingLabels > 0)
                    notes.Add($"{prepared.DroppedMissingLabels} rows without a label dropped");

                // The classes, checked and balanced as `mloop train` does: one class refuses, an imbalance is noted,
                // and --balance splits off the test part before balancing the train part.
                trainFile = prepared.DataFile;
                if (MLoop.Core.Training.TrainingRunner.IsClassification(definition.Task) && !string.IsNullOrEmpty(definition.Label))
                {
                    MLoop.Core.Diagnostics.ClassDistributionResult? classes = null;
                    try
                    {
                        classes = await TrainingInput.ClassesAsync(trainFile, definition.Label);
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        notes.Add($"class distribution analysis failed: {ex.Message}");
                    }
                    if (classes is { Error: null, ClassCount: <= 1 })
                        throw new InvalidOperationException($"{TrainingInput.SingleClassRefusal} {TrainingInput.SingleClassGuidance}");
                    if (classes is { Error: null } && TrainingInput.BinaryLabelRefusal(definition.Task, definition.Label, classes.ClassDistribution.Keys) is { } binaryRefusal)
                        throw new InvalidOperationException($"{binaryRefusal} {TrainingInput.BinaryLabelGuidance}");
                    if (classes is { Error: null, NeedsAttention: true })
                        notes.Add(classes.Summary);

                    if (!string.IsNullOrEmpty(job.Balance))
                    {
                        var balanced = TrainingInput.Balance(trainFile, definition.Label, job.Balance, testSplit);
                        if (!string.IsNullOrEmpty(balanced.Result.Message))
                            notes.Add($"balance: {balanced.Result.Message}");
                        (trainFile, testFile) = (balanced.TrainFile, balanced.TestFile);
                    }
                }
            }
            if (notes.Count > 0)
                _jobStore.UpdateStatus(job.JobId, JobStatus.Running, "Training started — " + string.Join("; ", notes));

            var config = ModelTrainingConfig.From(definition, job.ModelName, trainFile,
                definition.Training?.TimeLimitSeconds ?? ConfigDefaults.DefaultTimeLimitSeconds,
                testFile is null ? testSplit : 0,
                testFile is null ? null : Path.GetFullPath(testFile));
            config = config with { SourceDataFile = Path.GetFullPath(job.DataFile) };
            if (DataLoaderFactory.IsDirectoryBased(config.Task) && ClassBalance.Requested(job.Balance))
                config = config with { Balance = job.Balance };

            var result = await trainingEngine.TrainAsync(config, cancellationToken: stoppingToken);

            var diagnostics = new MLoop.Core.Diagnostics.PerformanceDiagnostics().Analyze(
                config.Task, result.Metrics, rowCount: (int)Math.Min(result.RowCount, int.MaxValue));
            _jobStore.SetResult(job.JobId, result.ExperimentId, result.Metrics, result.BestTrainer,
                [.. warnings.Warnings.Concat(diagnostics.Warnings).Distinct(StringComparer.Ordinal)], result.Validated);

            // Decided before the job reads Completed, so a client that polls to completion and then reads
            // production sees the outcome — and the job says which it was.
            string? keptReason;
            if (!job.Promote)
                keptReason = "the request asked not to promote (\"promote\": false) — POST /promote promotes it";
            else if (result.HookRefusal is { } hookRefusal)
                // A post-train hook that refused the model keeps it from being promoted, as in `mloop train`.
                keptReason = $"a post-train hook refused it ({hookRefusal})";
            else
                keptReason = await PromoteIfBetterAsync(registry, config, result,
                    new MLoop.Ops.Interfaces.PromotionOrigin(MLoop.Ops.Interfaces.PromotionVia.Http, job.RequestedBy), stoppingToken)
                    ? null
                    : await registry.KeptInStagingReasonAsync(config.ModelName, result.ExperimentId, config.CanonicalMetric, stoppingToken)
                      ?? "it does not beat production";
            _jobStore.SetPromotion(job.JobId, keptReason is null, keptReason);
            _jobStore.UpdateStatus(job.JobId, JobStatus.Completed,
                $"Training completed: {result.BestTrainer} ({result.TrainingTimeSeconds:F1}s)"
                + (keptReason is null ? " — promoted to production" : $" — kept in staging: {keptReason}"));

            _logger.LogInformation("Training job '{JobId}' completed: {BestTrainer}, exp={ExperimentId}",
                job.JobId, result.BestTrainer, result.ExperimentId);
        }
        catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
        {
            _jobStore.UpdateStatus(job.JobId, JobStatus.Failed, "Training cancelled: server shutting down");
            _logger.LogWarning("Training job '{JobId}' cancelled due to server shutdown", job.JobId);
        }
        catch (Exception ex)
        {
            _jobStore.UpdateStatus(job.JobId, JobStatus.Failed, ex.Message);
            _logger.LogError(ex, "Training job '{JobId}' failed", job.JobId);
        }
    }
}
