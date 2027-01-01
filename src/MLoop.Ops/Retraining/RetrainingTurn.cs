using System.Globalization;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Interfaces;
using MLoop.Ops.ML;
using MLoop.Ops.Services;

namespace MLoop.Ops.Retraining;

/// <summary>What a turn asks of training: the files to train on, read as <c>mloop train</c> reads them, without promoting — and the rows the
/// turn keeps out, which are the training's test rows: none of the files' rows are set apart again.</summary>
public sealed record TurnTrainRequest(string ModelName, IReadOnlyList<string> DataFiles, string? WeightColumn, string HeldOutFile);

/// <summary>The experiment a training made, or why it made none.</summary>
public sealed record TurnTrainResult(string? ExperimentId, string? Error);

/// <summary>Trains one model the way <c>mloop train --no-promote</c> does. The command line supplies it; the turn does not train by itself.</summary>
public delegate Task<TurnTrainResult> TurnTrainer(TurnTrainRequest request, CancellationToken cancellationToken);

/// <summary>Everything a turn reads and calls, gathered by the caller.</summary>
public sealed record TurnContext(
    string ProjectRoot,
    string ModelName,
    Func<CancellationToken, Task<MLoopConfig>> LoadConfig,
    IExperimentStore Store,
    IModelRegistry Registry,
    IDatasetDiscovery Discovery,
    TurnTrainer Train)
{
    /// <summary>A line for a person watching the turn (training takes minutes); <c>null</c> says nothing.</summary>
    public Action<string>? Progress { get; init; }

    /// <summary>The clock; a test sets it.</summary>
    public Func<DateTimeOffset> Now { get; init; } = () => DateTimeOffset.UtcNow;
}

/// <summary>
/// One turn of the retraining loop: <c>mloop retrain</c>, run by the user's scheduler. It reads the labeled answers that arrived since
/// the last turn and decides — by the authorities the commands run by hand use — whether to do nothing, go back to the model production
/// replaced, or train and replace production with a model that is clearly better. Then it exits; the record of every turn is
/// <see cref="TurnLog"/>.
/// </summary>
/// <remarks>
/// <para>The order of a turn, each step only when the one before it leaves something to do:</para>
/// <list type="number">
/// <item>One turn of a model at a time: a second one says so and changes nothing.</item>
/// <item>The window: labeled answers since the last completed turn. None → nothing is trained (the inputs are read for drift, to say so).</item>
/// <item>Back: the model the current production replaced (<see cref="RollbackTarget"/>) against production on the window's labeled rows —
/// rows newer than either model's training. Clearly better (<see cref="PromotionComparison"/>) → it comes back, and the turn ends.</item>
/// <item>Worse: production's accuracy (or error) on its answers in the window against what it made on its held-out rows
/// (<see cref="RetrainingDefaults.AccuracyFellBelowHeldOut"/>, <see cref="RetrainingDefaults.ErrorRoseAboveHeldOut"/>). Not worse, and no
/// change being learned → production stays, nothing trained. The first window that finds it worse marks where the change began.</item>
/// <item>Train: the labeled answers since the change are split by their prediction id — a fixed 40 % kept out to decide on, before any
/// training — and two models are trained on the rest, alone and with the project's training file (which the change can make wrong).</item>
/// <item>Decide: each against production on the kept-out rows; the clearly better one, past the quality gate and the project's gate policy
/// (<see cref="ModelRegistry"/>), replaces production. A change stays open while a turn finds a model ahead of
/// production, clearly or not; two turns in a row that find none, with production no longer worse, close it.</item>
/// </list>
/// </remarks>
public static class RetrainingTurn
{
    /// <summary>Where a turn keeps the rows it trained and decided on, relative to the project root: <c>.mloop/retrain/&lt;model&gt;/&lt;turn&gt;</c>.
    /// The experiments a turn trains name these files, so they stay with the project (a CI run commits them).</summary>
    public static readonly string FilesRoot = Path.Combine(".mloop", "retrain");

    /// <summary>The folder of one turn's files.</summary>
    public static string FilesDirectory(string projectRoot, string model, string turn) => Path.Combine(projectRoot, FilesRoot, model, turn);

    /// <summary>The share of the labeled answers since a change kept out of every training, to decide between models on. They are also what the
    /// models are measured on when trained, so no further rows are lost to a test split.</summary>
    public const int KeptOutPercent = 40;

    /// <summary>A change is learned once this many turns in a row trained during it and found no model ahead of production.</summary>
    public const int ChangeClosesAfter = 2;

    /// <summary>How many of the models production held before a turn sets against it, newest first.</summary>
    public const int FormerModelsCompared = 5;

    /// <summary>Whether the answer <paramref name="predictionId"/> is one of the rows kept out to decide on — fixed by the id, so a row kept out once is kept out in every later turn.</summary>
    public static bool IsKeptOut(string predictionId)
    {
        ArgumentNullException.ThrowIfNull(predictionId);
        // FNV-1a over the id's characters: stable across processes and platforms, unlike string.GetHashCode.
        var hash = 2166136261u;
        foreach (var c in predictionId)
            hash = (hash ^ c) * 16777619u;
        return hash % 100 < KeptOutPercent;
    }

    /// <summary>Runs one turn and returns its finished record (also appended to <see cref="TurnLog"/>).</summary>
    public static async Task<TurnRecord> RunAsync(TurnContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        var model = ModelName.Require(context.ModelName);
        var started = context.Now();

        // A name nothing in the project has is a slip of the command line: recording the turn would make a folder for it under models/.
        if (await UnknownModelAsync(context, model, cancellationToken) is { } unknown)
            return Unrecorded(context, model, "turn-0001", started, unknown.Message, unknown);

        try
        {
            return await RunRecordedAsync(context, model, started, cancellationToken);
        }
        catch (IOException io) when (DiskFull.Is(io))
        {
            // Not even the turn's start could be written: it ran nothing and is in no record, so only this answer says so.
            var lines = await TurnLog.ReadAsync(context.ProjectRoot, model, cancellationToken);
            return Unrecorded(context, model, NextTurn(lines), started, DiskFullReason, DiskFullError(io));
        }
    }

    private static TurnRecord Unrecorded(TurnContext context, string model, string turn, DateTimeOffset started, string reason, TurnError error) => new()
    {
        Turn = turn,
        Event = "finished",
        Model = model,
        StartedAt = started,
        FinishedAt = context.Now(),
        Outcome = TurnOutcomes.Failed,
        Reason = reason,
        Error = error,
        ProcessId = Environment.ProcessId,
    };

    /// <summary>Why <paramref name="model"/> is no model of the project — neither trained nor declared — or null when it is one.</summary>
    private static async Task<TurnError?> UnknownModelAsync(TurnContext context, string model, CancellationToken cancellationToken)
    {
        var modelsRoot = Path.Combine(context.ProjectRoot, ExperimentLayout.ModelsDirectory);
        if (Directory.Exists(Path.Combine(modelsRoot, model)))
            return null;
        MLoopConfig config;
        try
        {
            config = await context.LoadConfig(cancellationToken);
        }
        catch (UnreadableConfigException)
        {
            return null; // the turn itself names the line
        }
        if (config.Models.ContainsKey(model))
            return null;
        var trained = Directory.Exists(modelsRoot) ? Directory.EnumerateDirectories(modelsRoot).Select(d => Path.GetFileName(d)!) : [];
        var known = config.Models.Keys.Concat(trained).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToList();
        return new TurnError($"This project has no model '{model}', trained or declared.",
            (known.Count > 0 ? $"It has: {string.Join(", ", known)}. To start a new one: " : "Train and promote it first: ") + $"mloop train <data> --name {model}.");
    }

    private static string NextTurn(IReadOnlyList<TurnRecord> lines)
        => $"turn-{lines.Select(l => l.Turn).Distinct(StringComparer.Ordinal).Count() + 1:0000}";

    private const string DiskFullReason = "the disk is full";

    private static TurnError DiskFullError(IOException io) => new($"The disk is full ({io.Message.TrimEnd('.')}).", DiskFullHint);

    private static async Task<TurnRecord> RunRecordedAsync(TurnContext context, string model, DateTimeOffset started, CancellationToken cancellationToken)
    {
        var lockPath = LockPath(context.ProjectRoot, model);
        var turnLock = ExclusiveFileLock.TryAcquire(lockPath);
        if (turnLock is null)
        {
            // A reader of the history holds the lock for an instant to see whether a turn runs; that is not another turn.
            await Task.Delay(ProbeWait, cancellationToken);
            turnLock = ExclusiveFileLock.TryAcquire(lockPath);
        }
        using var held = turnLock;
        var lines = await TurnLog.ReadAsync(context.ProjectRoot, model, cancellationToken);
        var turnId = NextTurn(lines);
        if (turnLock is null)
        {
            var running = TurnLog.Turns(lines).LastOrDefault(t => t.Event == "started");
            var skipped = new TurnRecord
            {
                Turn = turnId,
                Event = "finished",
                Model = model,
                StartedAt = started,
                FinishedAt = context.Now(),
                Outcome = TurnOutcomes.Skipped,
                Reason = $"another turn of '{model}' is running{(running is null ? "" : $" ({running.Turn}, started {running.StartedAt:u})")}; this one changed nothing",
                ProcessId = Environment.ProcessId,
            };
            await TurnLog.AppendAsync(context.ProjectRoot, skipped, cancellationToken);
            return skipped;
        }

        await TurnLog.AppendAsync(context.ProjectRoot, new TurnRecord
        {
            Turn = turnId,
            Event = "started",
            Model = model,
            StartedAt = started,
            ProcessId = Environment.ProcessId,
        }, cancellationToken);

        // A turn killed between putting a model in place and removing the replaced one left a copy of it; most turns promote nothing.
        ProductionSlot.RecoverIfIdle(context.ProjectRoot, model, context.Registry.GetProductionPath(model));
        await CloseStoppedAsync(context.ProjectRoot, model, lines, cancellationToken);

        var turn = new Turn(context, model, turnId, started, TurnLog.Turns(lines));
        TurnRecord record;
        try
        {
            record = await turn.RunAsync(cancellationToken);
        }
        catch (TurnFailure failure)
        {
            record = turn.Finish(TurnOutcomes.Failed, failure.Message) with { Error = new TurnError(failure.Message, failure.Hint) };
        }
        catch (IOException io) when (DiskFull.Is(io))
        {
            record = turn.Finish(TurnOutcomes.Failed, DiskFullReason) with { Error = DiskFullError(io) };
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            record = turn.Finish(TurnOutcomes.Failed, ex.Message) with
            {
                Error = new TurnError(ex.Message, "Close the program that holds the file, or give this account the right to it; production still answers as before, and the next turn reads the same labels again."),
            };
        }

        try
        {
            await TurnLog.AppendAsync(context.ProjectRoot, record, CancellationToken.None);
        }
        catch (IOException io) when (DiskFull.Is(io))
        {
            // The account cannot be written either; the next turn records this one as stopped, with what became of production.
        }
        return record;
    }

    private static readonly TimeSpan ProbeWait = TimeSpan.FromMilliseconds(300);

    private static string LockPath(string projectRoot, string model) => ExclusiveFileLock.PathFor(projectRoot, $"{model}-retrain");

    /// <summary>Whether a turn of <paramref name="model"/> is running on this machine: its lock goes with its process.</summary>
    public static bool IsRunning(string projectRoot, string model)
    {
        try
        {
            using var probe = ExclusiveFileLock.TryAcquire(LockPath(projectRoot, model));
            return probe is null;
        }
        catch (Exception ex) when (ex is UnauthorizedAccessException or IOException)
        {
            // The lock file cannot even be made: nobody holds it.
            return false;
        }
    }

    /// <summary>
    /// Gives every turn that was stopped its end line. Only the holder of the turn lock can say that a turn without one is not running.
    /// </summary>
    private static async Task CloseStoppedAsync(string projectRoot, string model, IReadOnlyList<TurnRecord> lines, CancellationToken cancellationToken)
    {
        var stopped = TurnLog.Turns(lines).Where(t => t.Event == "started").ToList();
        if (stopped.Count == 0)
            return;
        try
        {
            var history = await new FilePromotionManager(projectRoot).GetHistoryAsync(model, cancellationToken);
            foreach (var start in stopped)
                await TurnLog.AppendAsync(projectRoot, TurnLog.Stopped(start, history), cancellationToken);
        }
        catch (Exception ex) when (ex is IOException or UnreadableStateFileException)
        {
            // The account of an earlier turn is not worth this one; the next turn writes it.
        }
    }

    private const string DiskFullHint = "Free space where the project is; production still answers as before, and the next turn starts over.";

    /// <summary>A failure the turn names, with what to do next; production is untouched.</summary>
    public sealed class TurnFailure(string message, string hint) : Exception(message)
    {
        public string Hint { get; } = hint;
    }

    private sealed class Turn(TurnContext context, string model, string turnId, DateTimeOffset started, IReadOnlyList<TurnRecord> previous)
    {
        private readonly List<TurnTraining> _trained = [];
        private readonly List<TurnComparison> _compared = [];
        private TurnEvidence? _evidence;
        private DateTimeOffset? _changeSince;
        public string? ProductionBefore { get; private set; }
        private string? _productionAfter;
        private string Root => context.ProjectRoot;

        public TurnRecord Finish(string outcome, string reason) => new()
        {
            Turn = turnId,
            Event = "finished",
            Model = model,
            StartedAt = started,
            FinishedAt = context.Now(),
            Outcome = outcome,
            ProductionBefore = ProductionBefore,
            ProductionAfter = _productionAfter ?? ProductionBefore,
            Evidence = _evidence,
            ChangeSince = outcome == TurnOutcomes.Failed ? LastCompleted?.ChangeSince : _changeSince,
            Trained = _trained.Count > 0 ? [.. _trained] : null,
            Compared = _compared.Count > 0 ? [.. _compared] : null,
            Reason = reason,
            ProcessId = Environment.ProcessId,
        };

        /// <summary>How many turns just before this one trained during the change and found no model even ahead of production.</summary>
        private int KeptAfterTrainingInARow()
        {
            var n = 0;
            foreach (var t in previous.Where(t => t.Event == "finished" && t.Outcome is { } o && TurnOutcomes.Consumes(o)).Reverse())
            {
                if (t.Outcome != TurnOutcomes.Kept || t.Trained is not { Count: > 0 } || Ahead(t.Compared ?? []))
                    break;
                n++;
            }
            return n;
        }

        /// <summary>Whether a model trained in the turn did better than production on the kept-out rows, clearly or not.</summary>
        private static bool Ahead(IEnumerable<TurnComparison> compared) => compared.Any(c => c.Purpose == "promotion" && c.Difference < 0);

        private TurnRecord? LastCompleted => previous.LastOrDefault(t => t.Event == "finished" && t.Outcome is { } o && TurnOutcomes.Consumes(o));

        private MLoopConfig _config = null!;

        private const string RetrainByHand = "Retrain it by hand: mloop sample create, mloop train, mloop evaluate --against production, mloop promote.";

        /// <summary>
        /// A turn trains what mloop.yaml declares. Said on every turn, not only on the one that has to train: a scheduler's run is when
        /// somebody can still put the file back in time.
        /// </summary>
        private void RequireDeclared(string task, string label)
        {
            _config.Models.TryGetValue(model, out var declared);
            if (string.IsNullOrWhiteSpace(declared?.Task) || string.IsNullOrWhiteSpace(declared.Label))
            {
                var what = !File.Exists(Path.Combine(Root, "mloop.yaml")) ? "mloop.yaml is missing"
                    : declared is null ? $"mloop.yaml does not declare the model '{model}'"
                    : $"mloop.yaml declares '{model}' without its {(string.IsNullOrWhiteSpace(declared.Task) ? "task" : "label")}";
                throw new TurnFailure($"{what}, so a turn cannot train.",
                    $"Put the file back as it was, or declare the model under models: {model}: with task: {task} and label: {label} (what production was trained with). Production still answers as before.");
            }
            if (!Serves(TaskTypes.Canonical(declared.Task)))
                throw new TurnFailure($"mloop.yaml declares '{model}' as {declared.Task}, and production is a {task} model; mloop retrain keeps table models that answer a class or a number learning.",
                    $"Put back task: {task} if the change was not meant. {RetrainByHand}");
        }

        public async Task<TurnRecord> RunAsync(CancellationToken cancellationToken)
        {
            // Read inside the turn, so that a file that cannot be read is a failed turn in the record like any other.
            try
            {
                _config = await context.LoadConfig(cancellationToken);
            }
            catch (UnreadableConfigException ex)
            {
                throw new TurnFailure($"{ex.Message.TrimEnd('.')}.",
                    "Fix the line it names (mloop validate checks the file); production still answers as before, and the next turn runs once the file reads.");
            }
            var production = await context.Registry.GetProductionOrNoneAsync(model, cancellationToken);
            if (production is null)
                throw new TurnFailure($"No model of '{model}' is in production, so there is nothing to keep learning.",
                    $"Train and promote the first one: mloop train <data> --name {model}; then the next turn reads its feedback.");
            ProductionBefore = production.ExperimentId;
            var productionData = await context.Store.LoadAsync(model, production.ExperimentId, cancellationToken);
            var task = productionData.Task;
            if (!Serves(task))
                throw new TurnFailure($"'{model}' is a {task} model; mloop retrain keeps table models that answer a class or a number learning.",
                    RetrainByHand);
            RequireDeclared(task, productionData.Config.LabelColumn);

            var since = TurnLog.WindowStart(previous);
            _changeSince = LastCompleted?.ChangeSince;
            var feedback = new FileFeedbackCollector(Root);
            // A label being written was stamped before this turn started and belongs to this window: the next one starts after it.
            await LineAppend.SettleAsync(Root, LineAppend.Feedback, cancellationToken);
            var all = FeedbackEntry.LatestPerPrediction(await feedback.GetFeedbackAsync(model, limit: int.MaxValue, cancellationToken: cancellationToken));
            bool InWindow(FeedbackEntry f) => (since is null || f.Timestamp > since) && f.Timestamp <= started;
            var window = all.Where(InWindow).ToList();
            var valueAnswers = TaskMetadata.AnswersAreValues(task);

            // New is since the last completed turn, even when an earlier window was left open for having too few labels to judge.
            var lastTurn = LastCompleted?.Evidence?.Until;
            if (!window.Any(f => lastTurn is null || f.Timestamp > lastTurn))
            {
                var moved = await InputsMovedAsync(lastTurn, cancellationToken);
                _evidence = new TurnEvidence(lastTurn, started, 0, 0, null, null, null, null, null, null, false, moved?.Moved);
                return Finish(TurnOutcomes.NothingNew, moved is { Moved: true }
                    ? $"no labeled answer arrived since the last turn, so there is nothing to learn from — and the inputs moved ({moved.Value.Where}). " +
                      $"Record the actual values of production's answers (mloop feedback add --prediction-id <id> --actual-value <value> --weight 1, or --from-file) and the next turn learns from them"
                    : "no labeled answer arrived since the last turn; nothing was trained");
            }

            // How production did on its own answers in the window, against its held-out rows.
            var metrics = await feedback.CalculateMetricsAsync(model, from: since?.AddTicks(1), to: started, cancellationToken: cancellationToken,
                experimentId: production.ExperimentId, valueAnswers: valueAnswers);
            _evidence = Evidence(since, window.Count, metrics, production.Metrics, valueAnswers) with { WeightedRows = window.Count(f => f.Weight is > 0) };

            // ① Back: is a model production held before clearly better again, on rows newer than both?
            if (await RollbackAsync(production.ExperimentId, window, cancellationToken) is { } rolledBack)
                return rolledBack;

            // ② Worse: the first window that says so marks where the change began.
            if (_evidence.Worse && _changeSince is null)
                _changeSince = since ?? window.Min(f => f.Timestamp);
            if (_changeSince is null)
            {
                var tooFew = _evidence.EffectiveRows is not { } n || n < RetrainingDefaults.MinimumAccuracyFeedback;
                _evidence = _evidence with { TooFewToJudge = tooFew ? true : null };
                return Finish(TurnOutcomes.Kept, tooFew
                    ? $"{Describe(_evidence)}; that is too few to tell whether it got worse (at least {RetrainingDefaults.MinimumAccuracyFeedback} rows' worth of labels with a recorded weight), so nothing was trained — the labels of the next turns are read with these"
                    : $"{Describe(_evidence)}; nothing says it got worse, so nothing was trained");
            }

            // ③ Train on the labeled answers since the change, the decision rows kept out first.
            var since0 = _changeSince.Value;
            var recent = all.Where(f => f.Timestamp >= since0 && f.Timestamp <= started).ToList();
            var decisionIds = recent.Where(f => IsKeptOut(f.PredictionId) && f.Weight is > 0).Select(f => f.PredictionId).ToHashSet(StringComparer.Ordinal);
            var trainIds = recent.Where(f => !IsKeptOut(f.PredictionId)).Select(f => f.PredictionId).ToHashSet(StringComparer.Ordinal);
            var directory = FilesDirectory(Root, model, turnId);
            Directory.CreateDirectory(directory);
            var columns = new RetrainingColumns(productionData.Config.LabelColumn, productionData.Config.WeightColumn)
            {
                // As they stand in the training file, which these rows are merged with: the prep steps are applied to both.
                // The column the rows are split by is no feature of the model, and the training needs it: it is taken from the answers that carry it.
                Inputs = [.. Inputs(productionData)
                    .Concat(new[] { productionData.Config.SplitTime, productionData.Config.SplitGroup }.OfType<string>().Where(c => c.Length > 0))
                    .Distinct(StringComparer.OrdinalIgnoreCase)],
            };
            var sampler = new FileDataSampler(Root);
            var decisionFile = Path.Combine(directory, "kept-out.csv");
            var (decisionWeight, decisionRows) = await sampler.WriteLabeledAnswersAsync(model, f => decisionIds.Contains(f.PredictionId), decisionFile, columns, cancellationToken);
            var decisionN = EffectiveRows(recent.Where(f => decisionIds.Contains(f.PredictionId)));
            if (decisionN < PromotionComparison.MinimumRows)
                return Finish(TurnOutcomes.Kept, $"{Describe(_evidence)}; the labeled answers kept out since the change to decide on are {decisionN:0.#} effective rows, " +
                    $"fewer than the {PromotionComparison.MinimumRows} a comparison needs (labels without a recorded weight are not counted: mloop feedback add --weight 1) — they add up over the next turns, nothing was trained");

            if (decisionRows < PromotionComparison.MinimumRows)
                return Finish(TurnOutcomes.Kept, $"{Describe(_evidence)}; of the {decisionIds.Count} labeled answers kept out since the change to decide on, {decisionRows} still have " +
                    $"their inputs in the prediction log, fewer than the {PromotionComparison.MinimumRows} a comparison needs (logs prune drops old days: retention.days) — nothing was trained");

            var recentFile = Path.Combine(directory, "recent.csv");
            var (recentWeight, recentRows) = trainIds.Count == 0 ? (null, 0)
                : await sampler.WriteLabeledAnswersAsync(model, f => trainIds.Contains(f.PredictionId), recentFile, columns, cancellationToken);
            var original = ProjectDataFiles.Resolve(DatasetRole.Train, _config, Root, context.Discovery);
            var originalPath = original.Path is { } o && File.Exists(o) ? o : null;
            if (recentRows < PromotionComparison.MinimumRows && originalPath is null)
                throw new TurnFailure(
                    $"{original.NotFoundMessage(DatasetRole.Train, "training file").TrimEnd('.')}, and the labeled answers since the change ({recentRows} to train on) are too few to learn from alone (at least {PromotionComparison.MinimumRows}).",
                    $"Production still answers with {ProductionBefore}. Put the training file back (or set data.train in mloop.yaml), or wait for more labeled answers.");

            var weight = recentWeight ?? productionData.Config.WeightColumn;
            // A recipe that cannot run is in the record with the reason, so that a turn that trained one model says why not two.
            if (recentRows >= PromotionComparison.MinimumRows)
                await TrainAsync("recent", [recentFile], weight, recentRows, recentRows, decisionFile, cancellationToken);
            else
                _trained.Add(new TurnTraining("recent", null, 0, 0, [],
                    $"not trained: {recentRows} labeled answers since the change to learn from, fewer than the {PromotionComparison.MinimumRows} a model of them alone needs"));
            if (originalPath is not null)
            {
                var files = recentRows > 0 ? new[] { originalPath, recentFile } : [originalPath];
                await TrainAsync("original-and-recent", files, weight, TrainingRows(originalPath) + recentRows, recentRows, decisionFile, cancellationToken);
            }
            else
                _trained.Add(new TurnTraining("original-and-recent", null, 0, 0, [],
                    $"not trained: {original.NotFoundMessage(DatasetRole.Train, "training file").TrimEnd('.')}"));
            if (_trained.All(t => t.ExperimentId is null))
            {
                var errors = _trained.Where(t => t.Error is not null && !t.Error.StartsWith("not trained:", StringComparison.Ordinal)).Select(t => t.Error!).ToList();
                if (errors.Count > 0 && errors.All(DiskFull.IsText))
                    throw new TurnFailure("The disk is full: the training could not write its files.", DiskFullHint);
                throw new TurnFailure($"No model could be trained: {(errors.FirstOrDefault() ?? _trained[0].Error!).TrimEnd('.')}.",
                    $"Production still answers with {ProductionBefore}. Fix what the message names; the next turn tries again.");
            }

            // ④ Decide on the kept-out rows.
            var best = default(TurnComparison);
            foreach (var candidate in _trained.Where(t => t.ExperimentId is not null))
            {
                // The kept-out answers were set apart by their id before anything was trained, so none of them is a row a candidate learned
                // from; leaving out rows whose inputs merely equal a training row's would drop different answers and decide on fewer rows
                // than kept-out.csv holds.
                var comparison = await PromotionComparison.CompareOnRowsAsync(Root, model, candidate.ExperimentId!, ProductionBefore, decisionFile, decisionWeight,
                    leaveOutTrained: false, context.Store, context.Registry, cancellationToken);
                var entry = Entry("promotion", comparison, $"the {decisionRows} labeled answers since the change kept out of training", decisionWeight, decisionN);
                _compared.Add(entry);
                if (comparison.CandidateBetter && (best is null || entry.Difference < best.Difference))
                    best = entry;
            }
            if (best is null)
            {
                // A model trained on more of the change can be better without being shown so on a few dozen rows. While one is ahead of
                // production the change stays open: more rows show it, or show it is not. Two turns in a row with none ahead, and
                // production no longer worse, close it.
                var closes = !_evidence.Worse && !Ahead(_compared) && KeptAfterTrainingInARow() >= ChangeClosesAfter - 1;
                if (closes)
                    _changeSince = null;
                return Finish(TurnOutcomes.Kept, $"{Describe(_evidence)}; no model trained in this turn was clearly better than {ProductionBefore} on the rows kept out" +
                    (closes ? $" — nor ahead of it at all, in this turn or the one before: the change is learned, and the next turn trains only if production gets worse again"
                        : " — the change stays open, and the next turn learns from more rows"));
            }

            var chosen = await context.Store.LoadAsync(model, best.Candidate, cancellationToken);
            var metric = MetricNames.Canonical(_config.Models.TryGetValue(model, out var definition) ? definition.Training?.Metric : null) ?? productionData.Config.Metric;
            if (ModelRegistry.QualityGateRefusal(chosen, metric) is { } gate)
                return Finish(TurnOutcomes.Kept, $"{best.Candidate} was clearly better on the rows kept out, but the quality gate refuses it: {gate}");
            if (await context.Registry.GatePolicyRefusalAsync(model, best.Candidate, cancellationToken) is { } policy)
                return Finish(TurnOutcomes.Kept, $"{best.Candidate} was clearly better on the rows kept out, but the project's gate refuses it: {policy}");

            await new FilePromotionManager(Root).BackupProductionAsync(model, cancellationToken);
            await context.Registry.PromoteAsync(model, best.Candidate, PromotionActions.AutoPromote, null,
                new PromotionOrigin(PromotionVia.Retrain, turnId), CancellationToken.None);
            _productionAfter = best.Candidate;
            return Finish(TurnOutcomes.Promoted, $"{Describe(_evidence)}; {best.Candidate} is clearly better than {ProductionBefore} on {best.Rows} labeled rows kept out of its training " +
                string.Create(CultureInfo.InvariantCulture, $"({best.Measure} {best.CandidateLoss:0.0000} vs {best.BaselineLoss:0.0000}, difference {best.Difference:+0.0000;-0.0000}, 95% interval {best.Low:+0.0000;-0.0000} to {best.High:+0.0000;-0.0000}); it answers from the next request"));
        }

        private static IEnumerable<string> Inputs(ExperimentData experiment)
            => experiment.Config.InputSchema is { } schema ? MLoop.Core.Preprocessing.ScoringPrep.InputColumns(schema).Select(c => c.Name) : [];

        private async Task<TurnRecord?> RollbackAsync(string productionId, List<FeedbackEntry> window, CancellationToken cancellationToken)
        {
            // The models production held before, newest first: the one it replaced (RollbackTarget's own answer), then the earlier ones — after
            // a change learned in several promotions, the model from before the change is several back. Each is one RollbackTarget accepts.
            var history = await new FilePromotionManager(Root).GetHistoryAsync(model, cancellationToken);
            var (replaced, _) = RollbackTarget.Resolve(history, productionId);
            var former = (replaced is null ? [] : new[] { replaced })
                .Concat(history.Select(r => r.ExperimentId).Reverse())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Where(id => !id.Equals(productionId, StringComparison.OrdinalIgnoreCase)
                             && RollbackTarget.Resolve(history, productionId, id).ExperimentId is not null
                             && context.Store.ExperimentExists(model, id))
                .Take(FormerModelsCompared)
                .ToList();
            if (former.Count == 0)
                return null;
            var ids = window.Where(f => f.Weight is > 0).Select(f => f.PredictionId).ToHashSet(StringComparer.Ordinal);
            if (EffectiveRows(window.Where(f => ids.Contains(f.PredictionId))) < PromotionComparison.MinimumRows)
                return null;
            var directory = FilesDirectory(Root, model, turnId);
            Directory.CreateDirectory(directory);
            var file = Path.Combine(directory, "window.csv");
            var inputs = new List<string>();
            string? label = null, weightColumn = null;
            foreach (var id in former.Prepend(productionId))
            {
                var data = await context.Store.LoadAsync(model, id, cancellationToken);
                label ??= data.Config.LabelColumn;
                weightColumn ??= data.Config.WeightColumn;
                inputs.AddRange(Inputs(data));
            }
            var columns = new RetrainingColumns(label!, weightColumn) { Inputs = [.. inputs.Distinct(StringComparer.OrdinalIgnoreCase)] };
            var (weight, rows) = await new FileDataSampler(Root).WriteLabeledAnswersAsync(model, f => ids.Contains(f.PredictionId), file, columns, cancellationToken);
            if (rows == 0)
                return null;

            TurnComparison? best = null;
            foreach (var target in former)
            {
                context.Progress?.Invoke($"Comparing {target}, a model production held before, with {productionId} on the {rows} labeled answers since the last turn");
                // Both models were trained before any of these answers was given: nothing to leave out.
                var comparison = await PromotionComparison.CompareOnRowsAsync(Root, model, target, productionId, file, weight, leaveOutTrained: false,
                    context.Store, context.Registry, cancellationToken);
                var entry = Entry("rollback", comparison, $"the {rows} labeled answers since the last turn", weight, EffectiveRows(window.Where(f => ids.Contains(f.PredictionId))));
                _compared.Add(entry);
                if (comparison.CandidateBetter && (best is null || entry.Difference < best.Difference))
                    best = entry;
            }
            if (best is null)
                return null;

            await new FilePromotionManager(Root).BackupProductionAsync(model, cancellationToken);
            await context.Registry.PromoteAsync(model, best.Candidate, PromotionActions.Rollback, null, new PromotionOrigin(PromotionVia.Retrain, turnId), CancellationToken.None);
            _productionAfter = best.Candidate;
            _changeSince = null;
            var which = best.Candidate.Equals(replaced, StringComparison.OrdinalIgnoreCase) ? $"the model {productionId} replaced" : "a model production held before";
            return Finish(TurnOutcomes.RolledBack, $"{best.Candidate}, {which}, is clearly better again on {best.Rows} labeled answers since the last turn " +
                string.Create(CultureInfo.InvariantCulture, $"({best.Measure} {best.CandidateLoss:0.0000} vs {best.BaselineLoss:0.0000}, difference {best.Difference:+0.0000;-0.0000}, 95% interval {best.Low:+0.0000;-0.0000} to {best.High:+0.0000;-0.0000}); nothing was trained"));
        }

        private async Task TrainAsync(string recipe, IReadOnlyList<string> files, string? weight, int rows, int labeledRows, string heldOutFile, CancellationToken cancellationToken)
        {
            context.Progress?.Invoke($"Training on {rows} rows ({(recipe == "recent" ? "the labeled answers since the change" : "the training file and the labeled answers since the change")})");
            var relative = files.Select(f => Path.GetRelativePath(Root, f)).ToList();
            TurnTrainResult result;
            try
            {
                result = await context.Train(new TurnTrainRequest(model, files, weight, heldOutFile), cancellationToken);
            }
            catch (Exception ex) when (ex is not OperationCanceledException and not IOException)
            {
                result = new TurnTrainResult(null, ex.Message);
            }
            var error = result.ExperimentId is null ? result.Error ?? "the training made no experiment" : null;
            // A full disk is said as such: the training's own words for it name a temporary file and advise on the data.
            if (error is not null && DiskFull.IsText(error))
                error = "the disk is full: the training could not write its files";
            _trained.Add(new TurnTraining(recipe, result.ExperimentId, error is null ? rows : 0, error is null ? labeledRows : 0, relative, error, weight));
        }

        private async Task<(bool Moved, string Where)?> InputsMovedAsync(DateTimeOffset? since, CancellationToken cancellationToken)
        {
            var logs = new FilePredictionLogger(Root);
            var answered = await logs.GetLogsAsync(model, from: since?.AddTicks(1), to: started, limit: DriftEvaluator.DefaultWindowRows, cancellationToken: cancellationToken);
            if (answered.Count < DriftEvaluator.MinimumRows)
                return null;
            var check = await DriftEvaluator.CheckAsync(Root, logs, model, windowRows: answered.Count, cancellationToken: cancellationToken);
            if (check is not { Status: DriftCheckStatus.Measured, Report: { } report })
                return null;
            var moved = CompositeRetrainingTrigger.InputMoved(report, RetrainingDefaults.DriftThreshold);
            var top = report.Judged.OrderByDescending(f => f.Psi).FirstOrDefault();
            return (moved, top is null ? "" : string.Create(CultureInfo.InvariantCulture, $"PSI {top.Psi:0.00} on '{top.Column}' over the last {report.Rows} answers"));
        }

        private TurnEvidence Evidence(DateTimeOffset? since, int labeled, FeedbackMetrics metrics, IReadOnlyDictionary<string, double>? held, bool valueAnswers)
        {
            if (valueAnswers)
            {
                var heldOut = held is not null && held.TryGetValue("rmse", out var r) && double.IsFinite(r) ? r : (double?)null;
                if (metrics.ValueError is not { } error)
                    return new TurnEvidence(since, started, labeled, 0, "rmse", null, null, null, heldOut, null, false);
                var low = RetrainingDefaults.ErrorLowerBound(error);
                var high = Math.Sqrt(error.MeanSquaredError + RetrainingDefaults.AccuracyConfidenceZ * error.SquaredErrorSd / Math.Sqrt(Math.Max(error.EffectiveN, 1)));
                return new TurnEvidence(since, started, labeled, error.N, "rmse", error.Rmse, low, high, heldOut, error.EffectiveN,
                    heldOut is { } h && RetrainingDefaults.ErrorRoseAboveHeldOut(error, h));
            }
            var accuracyHeld = held is null ? null
                : held.TryGetValue("accuracy", out var a) ? a : held.TryGetValue("micro_accuracy", out var m) ? m : (double?)null;
            if (metrics.Accuracy is not { } accuracy)
                return new TurnEvidence(since, started, labeled, 0, "accuracy", null, null, null, accuracyHeld, null, false);
            var n = metrics.EffectiveSampleSize ?? metrics.TotalFeedback;
            return new TurnEvidence(since, started, labeled, metrics.TotalFeedback, "accuracy", accuracy,
                LowerBound(accuracy, n), RetrainingDefaults.AccuracyUpperBound(accuracy, n), accuracyHeld, n,
                accuracyHeld is { } heldAccuracy && RetrainingDefaults.AccuracyFellBelowHeldOut(accuracy, n, heldAccuracy));
        }

        private static double LowerBound(double accuracy, double n) => 1 - RetrainingDefaults.AccuracyUpperBound(1 - accuracy, n);

        private static string Describe(TurnEvidence e) => e.Value is not { } v
            ? $"{e.LabeledRows} labeled answers since the last turn, none of production's to measure it on"
            : string.Create(CultureInfo.InvariantCulture,
                $"{e.ProductionRows} labeled answers of production since the last turn: {e.Measure} {v:0.###} (95% interval {e.Low:0.###} to {e.High:0.###})") +
              (e.HeldOut is { } h ? string.Create(CultureInfo.InvariantCulture, $", {h:0.###} on its held-out rows") : "") +
              (e.Worse ? " — worse than it was" : "");

        private static TurnComparison Entry(string purpose, RowsComparison comparison, string rowsFrom, string? weight, double effectiveRows) =>
            (comparison.Paired is { } p && comparison.NotCompared is null
                ? new TurnComparison(purpose, comparison.CandidateId, comparison.BaselineId, p.Rows, rowsFrom, p.Measure, p.Candidate, p.Baseline, p.Difference, p.Low, p.High, p.Verdict.ToString())
                : new TurnComparison(purpose, comparison.CandidateId, comparison.BaselineId, comparison.Paired?.Rows ?? 0, rowsFrom, comparison.Paired?.Measure,
                    null, null, null, null, null, null, comparison.NotCompared))
            with
            { Weight = weight, EffectiveRows = Math.Round(effectiveRows, 1) };

        private static double EffectiveRows(IEnumerable<FeedbackEntry> entries)
        {
            double sum = 0, squares = 0;
            foreach (var w in entries.Select(f => f.Weight ?? 0).Where(w => w > 0))
            {
                sum += w;
                squares += w * w;
            }
            return squares <= 0 ? 0 : sum * sum / squares;
        }

        private static int TrainingRows(string path)
        {
            try
            {
                return Math.Max(0, File.ReadLines(path).Count(l => l.Length > 0) - 1);
            }
            catch (IOException)
            {
                return 0;
            }
        }
    }

    /// <summary>The tasks a turn keeps learning: table models that answer a class or a number.</summary>
    public static bool Serves(string? task) => task is "binary-classification" or "multiclass-classification" or "regression";
}
