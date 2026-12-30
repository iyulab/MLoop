using System.Threading.Channels;
using MLoop.API;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Training;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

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
    // The running jobs' own cancellation, each linked to the server's: DELETE /jobs/{id} stops one job, a shutdown all.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, CancellationTokenSource> _running = new();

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

    /// <summary>
    /// <c>DELETE /jobs/{id}</c>: a queued job is cancelled at once; a running one is stopped at its next safe point — a
    /// trainer search inside the fit it is running, a deep-learning fit where ML.NET's training loop checks — and ends
    /// <see cref="JobStatus.Cancelled"/>, production unchanged.
    /// </summary>
    public CancelOutcome Cancel(string jobId)
    {
        var outcome = _jobStore.RequestCancel(jobId);
        if (outcome == CancelOutcome.Requested && _running.TryGetValue(jobId, out var cts))
        {
            try { cts.Cancel(); }
            catch (ObjectDisposedException) { }   // the job ended between the two lines; its end is recorded
        }
        return outcome;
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
            // Cancelled while it waited: nothing to run.
            if (!_jobStore.TryStart(job.JobId, "Training started"))
                continue;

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
    public static Task<PromotionDecision> PromoteIfBetterAsync(
        IModelRegistry registry,
        TrainingConfig config,
        TrainingResult result,
        MLoop.Ops.Interfaces.PromotionOrigin? origin,
        CancellationToken cancellationToken)
        => registry.AutoPromoteAsync(config.ModelName, result.ExperimentId, config.CanonicalMetric, origin, cancellationToken);

    private async Task ProcessJobAsync(TrainingJob job, CancellationToken stoppingToken)
    {
        using var jobCancel = CancellationTokenSource.CreateLinkedTokenSource(stoppingToken);
        _running[job.JobId] = jobCancel;
        // Asked between leaving the queue and this line: honored now.
        if (job.CancelRequestedAt is not null)
            jobCancel.Cancel();
        var cancelToken = jobCancel.Token;
        string? experimentId = null;
        try
        {
            _logger.LogInformation("Training job '{JobId}' started for model '{ModelName}'",
                job.JobId, job.ModelName);

            // Every warning the job raises — preparing the data and training, as `mloop train` prints them — is the
            // job's to report; collected in this job's flow, so a prediction served meanwhile adds nothing to it.
            using var warnings = Notices.Collect();

            // Create a scoped service provider for this job
            using var scope = _serviceProvider.CreateScope();
            var trainingEngine = scope.ServiceProvider
                .GetRequiredService<MLoop.Ops.ML.ITrainingEngine>();
            var registry = scope.ServiceProvider.GetRequiredService<IModelRegistry>();

            // The project's model definition, as `mloop train` reads it — columns, weight, the
            // ranking/recommendation/time-series columns — with the request in the command line's place.
            var (definition, refusal) = await TrainingDefinition.ResolveAsync(
                scope.ServiceProvider.GetRequiredService<ConfigLoader>(),
                new TrainingDefinition.Request(
                    ModelName: job.ModelName, Task: job.Task, Label: job.LabelColumn, TimeLimitSeconds: job.TimeLimitSeconds, Metric: job.Metric,
                    TestSplit: job.TestSplit, Weight: job.Weight, MaxTrials: job.MaxTrials, Epochs: job.Epochs, Ensemble: job.Ensemble, Portable: job.Portable, SplitGroup: job.SplitGroup, PresentRule: job.PresentRule, SplitTime: job.SplitTime, LabelTransform: job.LabelTransform, RefitFull: job.RefitFull),
                cancelToken);
            if (definition is null)
                throw new InvalidOperationException(refusal);
            var projectRoot = scope.ServiceProvider.GetRequiredService<ProjectRootPath>().Value;
            var notes = new List<string>();
            if (ModelTrainingConfig.TimeNotice(definition) is { } timeNotice)
                notes.Add(timeNotice);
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
                        definition.SplitGroup ?? definition.SplitTime,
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
                if (TrainingInput.TextDataRefusal(dataFile, definition, job.AllowUnreadText, projectRoot: projectRoot) is { } textRefusal)
                    throw new InvalidOperationException($"{textRefusal.Message} {textRefusal.Hint}");
                var prepared = await TrainingInput.PrepareAsync(dataFile, definition, job.MaxRows, projectRoot);
                if (prepared.DroppedMissingLabels > 0)
                    notes.Add($"{prepared.DroppedMissingLabels} rows without a label dropped");

                // The classes, checked and balanced as `mloop train` does: one class refuses, an imbalance is noted,
                // and --balance splits off the test part before balancing the train part.
                trainFile = prepared.DataFile;
                var (orderRefusal, orderDoubts) = TrainingInput.SeriesOrderOf(trainFile, definition);
                if (orderRefusal is not null)
                    throw new InvalidOperationException($"{orderRefusal.Message} {orderRefusal.Hint}");
                notes.AddRange(orderDoubts);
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
                    if (classes is { Error: null } && TrainingInput.BinaryLabelRefusal(definition.Task, definition.Label, TrainingInput.LabelValues(trainFile, definition.Label), "the request's `task` field") is { } binaryRefusal)
                        throw new InvalidOperationException($"{binaryRefusal.Message} {binaryRefusal.Hint}");
                    if (classes is { Error: null, NeedsAttention: true })
                        notes.Add(classes.Summary);

                    if (!string.IsNullOrEmpty(job.Balance))
                    {
                        var balanced = TrainingInput.Balance(trainFile, definition.Label, job.Balance, testSplit, definition.SplitGroup, definition.SplitTime);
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
                testFile is null ? null : Path.GetFullPath(testFile),
                // No time limit in the request or mloop.yaml: estimated from the data, as `mloop train` does.
                useAutoTime: TrainingInput.EstimatesTheBudget(definition));
            config = config with { SourceDataFile = Path.GetFullPath(job.DataFile), InputContract = job.InputContract };
            if (DataLoaderFactory.IsDirectoryBased(config.Task) && ClassBalance.Requested(job.Balance))
                config = config with { Balance = job.Balance };

            cancelToken.ThrowIfCancellationRequested();
            var result = await trainingEngine.TrainAsync(config, cancellationToken: cancelToken);
            experimentId = result.ExperimentId;

            var diagnostics = new MLoop.Core.Diagnostics.PerformanceDiagnostics().Analyze(
                config.Task, result.Metrics, rowCount: (int)Math.Min(result.RowCount, int.MaxValue), baseline: result.Baseline);
            _jobStore.SetResult(job.JobId, result.ExperimentId, result.Metrics, result.BestTrainer,
                [.. warnings.Warnings.Concat(diagnostics.Warnings).Distinct(StringComparer.Ordinal)], result.Validated, result.Baseline, result.PresentRule, result.Refit);

            // The last point a cancellation stops the job: past it the job decides its promotion and finishes. A promotion
            // is not interrupted half way — it runs on the server's token, not the job's.
            if (!_jobStore.TryBeginFinishing(job.JobId))
                throw new OperationCanceledException(cancelToken);

            // Decided before the job reads Completed, so a client that polls to completion and then reads
            // production sees the outcome — and the job says which it was.
            string? keptReason;
            if (!job.Promote)
                keptReason = "the request asked not to promote (\"promote\": false) — POST /promote promotes it";
            else if (result.HookRefusal is { } hookRefusal)
                // A post-train hook that refused the model keeps it from being promoted, as in `mloop train`.
                keptReason = $"a post-train hook refused it ({hookRefusal})";
            else
                keptReason = (await PromoteIfBetterAsync(registry, config, result,
                    new MLoop.Ops.Interfaces.PromotionOrigin(MLoop.Ops.Interfaces.PromotionVia.Http, job.RequestedBy), stoppingToken)).KeptReason;
            _jobStore.SetPromotion(job.JobId, keptReason is null, keptReason);
            _jobStore.UpdateStatus(job.JobId, JobStatus.Completed,
                $"Training completed: {result.BestTrainer} ({result.TrainingTimeSeconds:F1}s)"
                + (keptReason is null ? " — promoted to production" : $" — kept in staging: {keptReason}"));

            _logger.LogInformation("Training job '{JobId}' completed: {BestTrainer}, exp={ExperimentId}",
                job.JobId, result.BestTrainer, result.ExperimentId);
        }
        // Judged by the request and the tokens, not the exception's type: a cancelled training surfaces wrapped (the engine
        // records the failed experiment and rethrows its own exception). A job asked to stop reads Cancelled even when the
        // server's shutdown is what stopped it first.
        catch (Exception) when (job.CancelRequestedAt is not null)
        {
            _jobStore.UpdateStatus(job.JobId, JobStatus.Cancelled, TrainingJobStore.CancelledMessage(experimentId));
            _logger.LogInformation("Training job '{JobId}' cancelled on request", job.JobId);
        }
        catch (Exception) when (stoppingToken.IsCancellationRequested)
        {
            _jobStore.UpdateStatus(job.JobId, JobStatus.Failed, "Training cancelled: server shutting down");
            _logger.LogWarning("Training job '{JobId}' cancelled due to server shutdown", job.JobId);
        }
        catch (Exception ex)
        {
            _jobStore.UpdateStatus(job.JobId, JobStatus.Failed, ex.Message);
            _logger.LogError(ex, "Training job '{JobId}' failed", job.JobId);
        }
        finally
        {
            _running.TryRemove(job.JobId, out _);
        }
    }
}
