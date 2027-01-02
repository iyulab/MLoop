using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

/// <summary>
/// The background training jobs of the project this server serves — one JSON file per job under
/// <c>.mloop/jobs/</c>, held in memory for reads and written through on every change.
/// Thread-safe for concurrent access from API endpoints and background tasks.
/// </summary>
/// <remarks>
/// The jobs used to live only in memory, so a restarted server answered 404 for a job a client was
/// still polling while the experiment it trained sat on disk. On load, a job that was running when
/// the previous process stopped is marked failed — its training did not finish — and a queued one
/// stays queued for <see cref="TrainingJobRunner"/> to pick up, since the 202 that accepted it
/// promised to train it.
/// </remarks>
public class TrainingJobStore
{
    /// <summary>Where the jobs live, under the project's <c>.mloop/</c>.</summary>
    public const string JobsDirectoryName = "jobs";

    /// <summary>The status message of a job the previous server process left running.</summary>
    public const string InterruptedMessage = "Interrupted: the server stopped while this job was running. Start it again with POST /train.";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new JsonStringEnumConverter() },
    };

    private readonly ConcurrentDictionary<string, TrainingJob> _jobs = new();
    private readonly string _directory;
    private readonly ILogger<TrainingJobStore> _logger;

    public TrainingJobStore(MLoop.API.ProjectRootPath projectRoot, ILogger<TrainingJobStore>? logger = null)
    {
        _directory = Path.Combine(projectRoot.Value, ".mloop", JobsDirectoryName);
        _logger = logger ?? NullLogger<TrainingJobStore>.Instance;
        Load();
    }

    public string CreateJob(TrainingJobRequest request, string? requestedBy = null)
    {
        var jobId = $"job-{MLoop.Core.Storage.TimestampKeys.Stamp(DateTime.UtcNow)}-{Guid.NewGuid().ToString()[..8]}";
        var job = new TrainingJob
        {
            JobId = jobId,
            ModelName = request.ResolveModelName(),
            DataFile = request.DataFile ?? throw new ArgumentException("A job needs its data.", nameof(request)),
            AdditionalDataFiles = request.AdditionalDataFiles ?? [],
            LabelColumn = request.LabelColumn ?? "",
            Task = request.Task ?? throw new ArgumentException("A job needs its task.", nameof(request)),
            TimeLimitSeconds = request.TimeLimitSeconds,
            MaxTrials = request.MaxTrials,
            Epochs = request.Epochs,
            Ensemble = request.Ensemble,
            Portable = request.Portable,
            RefitFull = request.RefitFull,
            InputContract = MLoop.Core.Models.InputContract.Normalize(request.InputContract),
            AllowUnreadText = request.AllowUnreadText,
            Metric = request.Metric,
            TestSplit = request.TestSplit,
            MaxRows = request.MaxRows,
            Weight = request.Weight,
            SplitGroup = request.SplitGroup,
            PresentRule = request.PresentRule,
            SplitTime = request.SplitTime,
            LabelTransform = request.LabelTransform,
            Balance = request.Balance,
            Promote = request.Promote,
            RequestedBy = requestedBy,
            Status = JobStatus.Queued,
            CreatedAt = DateTime.UtcNow
        };
        lock (job.SyncRoot)
        {
            Save(job);
        }
        _jobs[jobId] = job;
        return jobId;
    }

    public TrainingJob? GetJob(string jobId) =>
        _jobs.TryGetValue(jobId, out var job) ? job : null;

    public IReadOnlyList<TrainingJob> GetAllJobs() =>
        _jobs.Values.OrderByDescending(j => j.CreatedAt).ToList();

    /// <summary>The jobs waiting to train, oldest first — the order they were accepted in.</summary>
    public IReadOnlyList<TrainingJob> GetQueuedJobs() =>
        _jobs.Values.Where(j => j.Status == JobStatus.Queued).OrderBy(j => j.CreatedAt).ToList();

    /// <summary>
    /// A cancelled job keeps that status: a later update — the runner's own end of the job — does not overwrite it.
    /// </summary>
    public void UpdateStatus(string jobId, JobStatus status, string? message = null)
    {
        if (_jobs.TryGetValue(jobId, out var job))
        {
            lock (job.SyncRoot)
            {
                if (job.Status == JobStatus.Cancelled)
                    return;
                job.Status = status;
                if (message != null) job.StatusMessage = message;
                if (status is JobStatus.Completed or JobStatus.Failed or JobStatus.Cancelled)
                    job.CompletedAt = DateTime.UtcNow;
                Save(job);
            }
        }
    }

    /// <summary>The queued job moves to running; <c>false</c> when it is no longer queued (cancelled while it waited).</summary>
    public bool TryStart(string jobId, string message)
    {
        if (!_jobs.TryGetValue(jobId, out var job))
            return false;
        lock (job.SyncRoot)
        {
            if (job.Status != JobStatus.Queued)
                return false;
            job.Status = JobStatus.Running;
            job.StatusMessage = message;
            Save(job);
            return true;
        }
    }

    /// <summary>
    /// A running job enters the step that may change production; <c>false</c> when its cancellation was asked first —
    /// past this point a cancellation is refused, since a promotion half done would be worse than one finished.
    /// </summary>
    public bool TryBeginFinishing(string jobId)
    {
        if (!_jobs.TryGetValue(jobId, out var job))
            return false;
        lock (job.SyncRoot)
        {
            if (job.CancelRequestedAt is not null)
                return false;
            job.Finishing = true;
            return true;
        }
    }

    /// <summary>
    /// Asks for <paramref name="jobId"/> to be cancelled: a queued job is cancelled at once, a running one is marked and
    /// left for the runner to stop; a job that ended, or that is deciding its promotion, is left as it is.
    /// </summary>
    public CancelOutcome RequestCancel(string jobId)
    {
        if (!_jobs.TryGetValue(jobId, out var job))
            return CancelOutcome.NotFound;
        lock (job.SyncRoot)
        {
            switch (job.Status)
            {
                case JobStatus.Queued:
                    job.Status = JobStatus.Cancelled;
                    job.CancelRequestedAt = DateTime.UtcNow;
                    job.CompletedAt = job.CancelRequestedAt;
                    job.StatusMessage = CancelledBeforeStartMessage;
                    Save(job);
                    return CancelOutcome.Cancelled;
                case JobStatus.Running when job.Finishing:
                    return CancelOutcome.TooLate;
                case JobStatus.Running:
                    job.CancelRequestedAt ??= DateTime.UtcNow;
                    Save(job);
                    return CancelOutcome.Requested;
                default:
                    return CancelOutcome.AlreadyEnded;
            }
        }
    }

    /// <summary>The status message of a running job that stopped on request; names the experiment it kept, when it made one.</summary>
    public static string CancelledMessage(string? experimentId) =>
        "Cancelled on request (DELETE /jobs/{id}); production unchanged"
        + (experimentId is null
            ? " — an experiment it had begun is kept as a failed one."
            : $" — {experimentId} is kept in staging and was not promoted.");

    /// <summary>The status message of a job cancelled before it started.</summary>
    public const string CancelledBeforeStartMessage = "Cancelled before it started (DELETE /jobs/{id}).";

    /// <summary>Records what became of the job's experiment: promoted to production, or kept in staging and why.</summary>
    public void SetPromotion(string jobId, bool promoted, string? keptInStagingReason)
    {
        if (_jobs.TryGetValue(jobId, out var job))
        {
            lock (job.SyncRoot)
            {
                job.Promoted = promoted;
                job.KeptInStagingReason = promoted ? null : keptInStagingReason;
                Save(job);
            }
        }
    }

    public void SetResult(string jobId, string experimentId, Dictionary<string, double>? metrics, string? bestTrainer,
        IReadOnlyList<string>? warnings = null, MLoop.Core.Models.ValidatedScore? validated = null,
        IReadOnlyList<MLoop.Core.Models.ConstantAnswer>? baseline = null,
        MLoop.Core.Evaluation.PresentRuleComparison? ruleComparison = null,
        MLoop.Core.Models.FullRefit? refit = null)
    {
        if (_jobs.TryGetValue(jobId, out var job))
        {
            lock (job.SyncRoot)
            {
                job.ExperimentId = experimentId;
                job.Metrics = metrics;
                job.Validated = validated;
                job.Baseline = baseline;
                job.RuleComparison = ruleComparison;
                job.Refit = refit;
                job.BestTrainer = bestTrainer;
                job.Warnings = warnings ?? [];
                Save(job);
            }
        }
    }

    private string PathOf(string jobId) => Path.Combine(_directory, jobId + ".json");

    // Called under the job's lock, so two changes to one job cannot interleave their writes.
    // Written beside the target and moved over it, so a reader never sees half a file.
    private void Save(TrainingJob job)
    {
        try
        {
            Directory.CreateDirectory(_directory);
            var path = PathOf(job.JobId);
            var temp = path + ".tmp";
            File.WriteAllText(temp, JsonSerializer.Serialize(job, JsonOptions));
            File.Move(temp, path, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // The job still runs and answers from memory; only surviving a restart is lost.
            _logger.LogWarning(ex, "Could not record training job '{JobId}' to {Directory}", job.JobId, _directory);
        }
    }

    private void Load()
    {
        if (!Directory.Exists(_directory))
            return;

        foreach (var path in Directory.EnumerateFiles(_directory, "*.json"))
        {
            TrainingJob? job;
            try
            {
                job = JsonSerializer.Deserialize<TrainingJob>(File.ReadAllText(path), JsonOptions);
            }
            catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
            {
                _logger.LogWarning(ex, "Skipping unreadable training job record {Path}", path);
                continue;
            }
            if (job is null || Path.GetFileNameWithoutExtension(path) != job.JobId)
            {
                _logger.LogWarning("Skipping training job record {Path}: it does not name its own job", path);
                continue;
            }

            if (job.Status == JobStatus.Running)
            {
                // A job asked to stop was stopped, if by the server's end rather than its own safe point.
                job.Status = job.CancelRequestedAt is null ? JobStatus.Failed : JobStatus.Cancelled;
                job.StatusMessage = job.CancelRequestedAt is null ? InterruptedMessage : CancelledMessage(null);
                job.CompletedAt = DateTime.UtcNow;
                Save(job);
            }
            _jobs[job.JobId] = job;
        }
    }
}

public class TrainingJob
{
    [JsonIgnore]
    internal readonly object SyncRoot = new();

    public required string JobId { get; init; }
    public required string ModelName { get; init; }
    public required string DataFile { get; init; }
    public IReadOnlyList<string> AdditionalDataFiles { get; init; } = [];
    public required string LabelColumn { get; init; }
    public required string Task { get; init; }
    public int? TimeLimitSeconds { get; set; }
    public int? MaxTrials { get; set; }
    public int? Epochs { get; set; }
    public bool? Ensemble { get; set; }
    public bool Portable { get; set; }
    public bool? RefitFull { get; set; }
    /// <summary>The caller's input contract, kept with the experiment (<see cref="MLoop.Core.Models.InputContract"/>); null when none.</summary>
    public string? InputContract { get; set; }
    public bool AllowUnreadText { get; set; }
    public string Metric { get; set; } = "auto";
    public double? TestSplit { get; set; }
    public int? MaxRows { get; set; }
    public string? Weight { get; set; }
    public string? SplitGroup { get; set; }
    /// <summary>The rule the request asked to score beside the model; <see cref="RuleComparison"/> is what came of it.</summary>
    public string? PresentRule { get; set; }
    public string? SplitTime { get; set; }
    public string? LabelTransform { get; set; }
    public string? Balance { get; set; }
    /// <summary>Whether the job may promote its experiment; <c>false</c> is <c>--no-promote</c>.</summary>
    public bool Promote { get; init; } = true;
    /// <summary>The <c>sub</c> of the token that started the job; the promotion history names it when the job promotes.</summary>
    public string? RequestedBy { get; init; }

    public JobStatus Status { get; set; }
    public string? StatusMessage { get; set; }
    /// <summary>When a cancellation was asked for (<c>DELETE /jobs/{id}</c>); a running job stops at its next safe point.</summary>
    public DateTime? CancelRequestedAt { get; set; }
    /// <summary>The job is deciding its promotion, past the point a cancellation can stop it.</summary>
    [JsonIgnore]
    internal bool Finishing { get; set; }
    public DateTime CreatedAt { get; init; }
    public DateTime? CompletedAt { get; set; }

    // Result fields
    public string? ExperimentId { get; set; }
    public Dictionary<string, double>? Metrics { get; set; }
    /// <summary>What the search validated the model's score at on the training rows, with its standard error — as <c>mloop train</c> prints it.</summary>
    public MLoop.Core.Models.ValidatedScore? Validated { get; set; }

    /// <summary>What answers that read no feature score on the rows the model was tested on.</summary>
    public IReadOnlyList<MLoop.Core.Models.ConstantAnswer>? Baseline { get; set; }

    /// <summary>The model against the rule in use today, on the held-out rows; <c>null</c> when none was declared.</summary>
    public MLoop.Core.Evaluation.PresentRuleComparison? RuleComparison { get; set; }

    /// <summary>What a job asked for a final fit on every row came to; the metrics are never the refitted model's.</summary>
    public MLoop.Core.Models.FullRefit? Refit { get; set; }
    public string? BestTrainer { get; set; }
    /// <summary>Whether the experiment went to production; <c>null</c> until the job completes.</summary>
    public bool? Promoted { get; set; }
    /// <summary>Why the experiment stayed in staging, when it did.</summary>
    public string? KeptInStagingReason { get; set; }
    /// <summary>
    /// The warnings the job raised — the ones <c>mloop train</c> prints and reports as <c>--json</c> warning
    /// events: about the data (an index column, text the model cannot read) and the training, then the
    /// performance diagnostics' about the trained model (a near-perfect held-out score that may be a leak, an
    /// accuracy that hides a class). Empty when there are none; <c>null</c> until the job has a result.
    /// </summary>
    public IReadOnlyList<string>? Warnings { get; set; }
}

/// <summary>A <c>POST /train</c> body.</summary>
/// <param name="DataFile">The training data, within the project: a file, or for an image task a directory (as <c>mloop train &lt;dir&gt;</c>). Absent for an image task: the task's place under <c>datasets/</c>.</param>
/// <param name="LabelColumn">The label column (the request's, in the place of <c>--label</c>); absent: mloop.yaml's.</param>
/// <param name="Task">The task (in the place of <c>--task</c>); absent: mloop.yaml's.</param>
/// <param name="Name">The model; <c>default</c> when absent.</param>
/// <param name="Metric">The metric to optimize; <c>auto</c> leaves it to mloop.yaml, then the task.</param>
/// <param name="MaxRows">Rows to sample the data down to, as <c>--max-rows</c>.</param>
/// <param name="TimeLimitSeconds">The training budget; null leaves it to mloop.yaml, then the default — as an absent <c>--time</c> does.</param>
/// <param name="MaxTrials">At most this many trials of the trainer search, as <c>--max-trials</c>; null leaves it to mloop.yaml, then the time budget alone.</param>
/// <param name="Epochs">Epochs a deep-learning task trains for, as <c>--epochs</c>; null leaves it to mloop.yaml, then 10.</param>
/// <param name="Ensemble"><c>true</c> asks for a blend of the search's best trials, as <c>--ensemble</c> (binary and multiclass classification and regression); <c>false</c> keeps the single best, as <c>--no-ensemble</c>; absent leaves it to mloop.yaml's <c>ensemble:</c>, then to the time limit (a blend from 20 seconds on).</param>
/// <param name="Portable"><c>true</c> trains with ONNX-expressible steps only, as <c>--portable</c> (binary and multiclass classification, regression), so the experiment can be exported with <c>POST /experiments/{id}/export/onnx</c>; absent or <c>false</c> leaves it to mloop.yaml's <c>portable:</c>.</param>
/// <param name="TestSplit">The held-out share; null leaves it to mloop.yaml, then the default.</param>
/// <param name="Weight">The column that weights the rows, as <c>--weight</c> — the <c>weightColumn</c> <c>POST /samples</c> answers with.</param>
/// <param name="AdditionalDataFiles">
/// Files merged after <paramref name="DataFile"/>, as <c>mloop train --data a.csv b.csv</c> — a retraining set from
/// <c>POST /samples</c>, say. A file without the model's weight column counts its rows 1.
/// </param>
/// <param name="Balance">
/// Class balancing, as <c>--balance</c>: <c>auto</c>, <c>none</c> or a target ratio — the train part only, split off
/// from the test part first. Classification only, and not with a weight column.
/// </param>
/// <param name="Promote">
/// <c>false</c> keeps the experiment in staging, as <c>mloop train --no-promote</c> — for an application that decides
/// promotion itself (its own gate, a review) and then calls <c>POST /promote</c>. Absent or <c>true</c>: promoted when it
/// beats production and passes the gates, as <c>mloop train</c> does.
/// </param>
/// <param name="AllowUnreadText">
/// <c>true</c> trains a text task on text its model cannot read (mostly letters above Latin-1, such as Korean), as
/// <c>mloop train --allow-unread-text</c>; absent or <c>false</c>: the job fails before an experiment is made, saying what reads it instead.
/// </param>
/// <param name="InputContract">
/// Your name for how the training rows were prepared, as <c>mloop train --input-contract</c> — kept with the experiment and
/// returned by <c>GET /experiments</c> and <c>GET /info</c>. <c>POST /predict?inputContract=</c> is refused (409) when it names
/// another one, and answered with <c>inputContractUnchecked</c> when only one side names one. MLoop compares it and reads nothing in it.
/// </param>
/// <param name="SplitGroup">
/// The column that says which lot, machine or person a row belongs to, as <c>mloop train --split-group</c>: its values are held out whole, so
/// the reported metrics are for ones the model has not seen. Absent leaves it to mloop.yaml.
/// </param>
/// <param name="PresentRule">
/// The rule the answer is decided by today, as <c>mloop train --present-rule</c> (<c>ng if pressure / temperature > 0.27</c>; a regression: the expression
/// that gives the number): scored beside the model on the held-out rows, and a model that is not clearly better is not promoted. The job and the
/// experiment answer with the comparison as <c>presentRule</c>. Absent leaves it to mloop.yaml.
/// </param>
/// <param name="SplitTime">
/// The column that says when a row is from, as <c>mloop train --split-time</c>: the latest rows are held out, so the reported metrics are for a
/// period after the one trained on. Not together with <paramref name="SplitGroup"/>. Absent leaves it to mloop.yaml.
/// </param>
/// <param name="LabelTransform">
/// What a regression learns in the label's place, as <c>mloop train --label-transform</c>: <c>log</c>, with answers and metrics still in the label's
/// unit. Absent leaves it to mloop.yaml.
/// </param>
/// <param name="RefitFull">
/// <c>true</c> saves a model of the same trainer and settings fitted again on every row once it is measured, as <c>mloop train --refit-full</c>
/// (binary and multiclass classification, regression). The job's <c>metrics</c> are of the model fitted without the held-out rows; <c>refit</c>
/// says how many rows the saved one was fitted on. <c>false</c> saves the measured one, as
/// <c>--no-refit-full</c>; absent leaves it to mloop.yaml's <c>refit_full:</c>, then to the split (a final fit when it is by time).
/// </param>
[System.Text.Json.Serialization.JsonUnmappedMemberHandling(System.Text.Json.Serialization.JsonUnmappedMemberHandling.Disallow)]
public record TrainingJobRequest(
    string? DataFile,
    string? LabelColumn,
    string? Task,
    string? Name = null,
    int? TimeLimitSeconds = null,
    string Metric = "auto",
    double? TestSplit = null,
    int? MaxRows = null,
    IReadOnlyList<string>? AdditionalDataFiles = null,
    string? Weight = null,
    string? Balance = null,
    bool Promote = true,
    int? MaxTrials = null,
    int? Epochs = null,
    bool? Ensemble = null,
    bool Portable = false,
    bool AllowUnreadText = false,
    string? InputContract = null,
    string? SplitGroup = null,
    string? PresentRule = null,
    string? SplitTime = null,
    string? LabelTransform = null,
    bool? RefitFull = null)
{
    /// <summary>The model the job trains into — a method, not a property: a property would be a field of the request body
    /// (the schema listed <c>modelName</c> as an input the binder then ignored): the name through the model-name gate - it becomes a directory, and a name with
    /// <c>..</c> in it used to be one the job wrote into - and, when the request names none, the one <c>MLOOP_MODEL_NAME</c>
    /// names, else <c>default</c>, as every other endpoint resolves it (an image built for one model trained <c>default</c>
    /// from a request that named nothing, and predicted from the model the variable names).</summary>
    /// <exception cref="MLoop.Core.Storage.InvalidModelNameException">The request names a model that cannot be a directory.</exception>
    public string ResolveModelName() => MLoop.Core.Storage.ModelName.Resolve(Name);
}

public enum JobStatus
{
    Queued,
    Running,
    Completed,
    Failed,
    /// <summary>Stopped by a <c>DELETE /jobs/{id}</c>: production unchanged; an experiment it began is kept as a failed one.</summary>
    Cancelled
}

/// <summary>What <see cref="TrainingJobStore.RequestCancel"/> did.</summary>
public enum CancelOutcome
{
    NotFound,
    /// <summary>The job was queued and is now cancelled.</summary>
    Cancelled,
    /// <summary>The job is running and will stop at its next safe point.</summary>
    Requested,
    /// <summary>The job is deciding its promotion and finishes.</summary>
    TooLate,
    /// <summary>The job had already ended; nothing changed.</summary>
    AlreadyEnded
}
