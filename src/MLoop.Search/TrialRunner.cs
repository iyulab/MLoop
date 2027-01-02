using System.Diagnostics;
using System.Globalization;
using Microsoft.ML;
using MLoop.Search.Candidates;
using MLoop.Search.Tuning;
using MLoop.Search.Validation;

namespace MLoop.Search;

/// <summary>What a search needs besides the data: the trainers, the metric, the scorer, the budget.</summary>
/// <param name="Candidates">The trainers to try (<see cref="CandidateCatalog"/>).</param>
/// <param name="Metric">The metric trials are ranked by.</param>
/// <param name="Score">The metrics of a scored validation part — the host's metric authority, weights included.</param>
/// <param name="Budget">Wall-clock time for the search, the refit of the best included.</param>
/// <param name="Settings">Seed and threads.</param>
/// <param name="Weight">The column that weights rows, if any — trained on, never a feature.</param>
/// <param name="Stratify">Whether folds keep the label's proportions (classification).</param>
/// <param name="MaxTrials">At most this many trials — for comparing two searches trial for trial; <see langword="null"/> for the budget alone.</param>
/// <param name="Preprocess">
/// Steps fitted ahead of the featurizer in every trial — on each fold's training rows only, so a statistic
/// such as a column's mean never sees the rows that score it — and kept in the refit model. They transform
/// columns in place: a column keeps its name and its type.
/// </param>
/// <param name="KeepOutOfFold">
/// Keep a classifier's or a regression's answers on its validated parts (<see cref="OutOfFoldScores"/>), so the kept trial's can be
/// returned (<see cref="SearchResult.OutOfFold"/>) — what a calibration of the refit model is fitted on. Costs one more
/// pass over each validated part; trials whose score falls well outside the top's standard error drop theirs.
/// </param>
/// <param name="SampleLargeTables">
/// Probe a table of <see cref="SearchSample.ProbeRows"/> rows or more, and search a sample of it when the first trial on all the rows
/// would take more than a tenth of the budget (<see cref="SearchSample"/>). Off, the search is on all the rows whatever the first trial costs.
/// </param>
/// <param name="KeepTopOutOfFold">
/// Also keep the answers of the best this-many trials, whatever their distance from the top, and of the best two of each trainer, and return them with the
/// pipelines that made them (<see cref="SearchResult.Retained"/>) — what an ensemble of the best trials is chosen and weighted
/// on. Needs <see cref="KeepOutOfFold"/>. Costs memory in proportion to the rows and
/// this number, and nothing when 0 (the default), which keeps only what a calibration of the kept trial needs.
/// </param>
/// <param name="AsServed">
/// Rewrites a validated part's scored rows as the model will answer once served (a calibration fitted to the part), before they are
/// measured: the holdout and each of its slices are measured on the one rewrite, so a calibration is fitted once per part, not once per
/// slice. The answers kept for a calibration of the refit model (<see cref="KeepOutOfFold"/>) stay the model's own. Null: measured as scored.
/// </param>
/// <param name="Probed">
/// Told what probing decided as soon as it has, before the search's first trial (<see cref="SamplingOutcome.FirstTrialSeconds"/>): a first trial
/// that will take longer than the whole budget can be said at the start rather than after it. Not called for a table that is not probed.
/// </param>
/// <param name="FirstTrialPastBudget">
/// Told the trainer's name the moment a trial passes the whole budget before any trial has scored — a search always finishes until one
/// has, so the run goes on, and this is when the person can still choose to stop it. Called once at most.
/// </param>
/// <param name="Group">
/// The column that says which group a row belongs to — its lot, machine or person: no group is on both sides of a fold
/// (<see cref="GroupedParts"/>), so a trial is scored, and a calibration fitted, on groups its model has not seen. Never a feature: its role is
/// <see cref="ColumnRole.Ignored"/>. Null: the folds are dealt by row.
/// </param>
/// <param name="BudgetWithBlend">
/// The time for the search and the fit of a blend of its best trials (<see cref="KeepTopOutOfFold"/>) after it. The search goes on past <paramref name="Budget"/>
/// for as long as fitting the costliest blend it could be asked for still fits in this; <paramref name="Budget"/> is what it is given at the least. Null: <paramref name="Budget"/> alone.
/// </param>
/// <param name="Fixed">
/// The hyperparameters to train instead of searching: one trial of the one candidate at this point, validated and refit as a search's best is.
/// When it fails there is no model — other hyperparameters would be another training than the one asked for. Null: a search.
/// </param>
/// <param name="Time">
/// The column that says when a row is from: trials are validated on the latest rows and fitted on those before (<see cref="TimedParts"/>). Never a
/// feature, as <paramref name="Group"/>, and not together with it.
/// </param>
/// <param name="LabelTime">
/// With <paramref name="Time"/>: the column that says when a row's label is known, when that is later than the row's own time — a row that
/// forecasts from one day what happens a week later. A row whose label is known in the validated period is not fitted on (<see cref="TimedParts.Overlapping"/>).
/// Never a feature. Null: a row's label is known at its time.
/// </param>
/// <param name="Learned">
/// The column the trainers learn in the label's place - a transformation of it, made ahead of the search. Folds, scores and the answers kept still
/// read the label, so <paramref name="Answer"/> has to undo it. Null: the label itself.
/// </param>
/// <param name="Answer">A step after the trainer that rewrites its <c>Score</c>; part of every trial's pipeline and of the refit model.</param>
/// <param name="TryAbsoluteErrorFit">
/// Once the search has ended, also validate its best few settings fitted for the absolute error (<see cref="AbsoluteErrorFit"/>), on the
/// same parts, and choose again among all the trials. For a regression ranked by the mean absolute error: the trainers minimize the squared one.
/// </param>
/// <param name="FixedAbsoluteError">With <paramref name="Fixed"/>: the settings are those of a trial that was fitted for the absolute error, and are fitted so again.</param>
public sealed record SearchRequest(
    IReadOnlyList<TrainerCandidate> Candidates,
    IMetricPolicy Metric,
    Func<IDataView, IReadOnlyDictionary<string, double>> Score,
    TimeSpan Budget,
    SearchSettings Settings,
    string? Weight = null,
    bool Stratify = true,
    int? MaxTrials = null,
    IEstimator<ITransformer>? Preprocess = null,
    bool KeepOutOfFold = false,
    int KeepTopOutOfFold = 0,
    bool SampleLargeTables = true,
    Func<IDataView, IDataView>? AsServed = null,
    string? Group = null,
    TimeSpan? BudgetWithBlend = null,
    Action<SamplingOutcome>? Probed = null,
    Action<string>? FirstTrialPastBudget = null,
    SearchPoint? Fixed = null,
    string? Time = null,
    string? LabelTime = null,
    string? Learned = null,
    Func<MLContext, IEstimator<ITransformer>>? Answer = null,
    bool TryAbsoluteErrorFit = false,
    bool FixedAbsoluteError = false);

/// <summary>A trial whose answers on its validated parts were kept beyond the winner's (<see cref="SearchRequest.KeepTopOutOfFold"/>).</summary>
/// <param name="Trial">The trial.</param>
/// <param name="OutOfFold">Its answers on every row of the partition once, each by the model fitted without that row's fold.</param>
/// <param name="Pipeline">Builds the trial's pipeline in a context — fit it on the whole partition to get the member's final model.</param>
/// <param name="FitSeconds">
/// About how long fitting <paramref name="Pipeline"/> on the whole partition takes: a fold's fit and scoring scaled up by the
/// share of the partition a fold leaves out — the estimate the search itself reserves for the refit of its best trial. 0 when unknown.
/// </param>
public sealed record RetainedTrial(
    TrialResult Trial, OutOfFoldScores OutOfFold, Func<MLContext, IEstimator<ITransformer>> Pipeline, double FitSeconds = 0);

/// <summary>A finished search: every trial, the best, and the best refit on the whole partition.</summary>
/// <param name="Trials">Every trial in the order it finished, failures included.</param>
/// <param name="Best">
/// The trial the model is refit from: the highest-scoring (<see cref="TopScoring"/>) — or, when its model is at least
/// <see cref="TrialRunner.LargeModelSize"/>, the smallest model (<see cref="TrainerCandidate.ModelSize"/>) within one
/// standard error of its score.
/// </param>
/// <param name="BestValidation">The best trial's fold scores.</param>
/// <param name="Model">The best pipeline refit on the whole training partition — or, when that refit failed, its first fold's model.</param>
/// <param name="FallbackReason">Why <see cref="Model"/> is a fold's model, or <see langword="null"/>.</param>
/// <param name="Folds">How the partition was validated.</param>
/// <param name="TopScoring">The trial with the highest score — <see cref="Best"/> itself unless a smaller model scored within its standard error.</param>
/// <param name="OutOfFold">
/// <see cref="Best"/>'s answers on its validated parts, when the request kept them (<see cref="SearchRequest.KeepOutOfFold"/>)
/// and the pipeline is a classifier or a regression; <see langword="null"/> otherwise.
/// </param>
/// <param name="Retained">
/// The best <see cref="SearchRequest.KeepTopOutOfFold"/> trials, and the best two of each trainer, with their answers, best first; <see langword="null"/> when none were asked for.
/// </param>
/// <param name="Sampling">How many rows the search ran on and the model was fitted on, when the table was probed (<see cref="SearchSample"/>); null below it.</param>
/// <param name="RefitSeconds">How long fitting the model took once the trials were done: the refit of the chosen trial, scoring it on the rows it learned, and any refit that stood in.</param>
/// <param name="RefitRows">How many rows the model was fitted on.</param>
/// <param name="RefitNotReproduced">
/// True when the refit of the trial the search chose scored far below its validated score on the very rows of that score, which it had learned, so
/// <paramref name="Best"/> is the trial whose refit stands in (<see cref="FallbackReason"/> says which and why).
/// </param>
/// <param name="FitOn">
/// Fits <see cref="Best"/>'s pipeline on other rows of the same columns — more of them than the partition it was searched on, once it has been
/// measured. Answers no model, and why, when the fit fails or does not reproduce the validated score on the rows of that score.
/// </param>
public sealed record SearchResult(
    IReadOnlyList<TrialResult> Trials,
    TrialResult Best,
    ValidationScore BestValidation,
    ITransformer Model,
    string? FallbackReason,
    FoldPlan Folds,
    TrialResult TopScoring,
    OutOfFoldScores? OutOfFold = null,
    IReadOnlyList<RetainedTrial>? Retained = null,
    SamplingOutcome? Sampling = null,
    bool RefitNotReproduced = false,
    double RefitSeconds = 0,
    int RefitRows = 0,
    Func<IDataView, CancellationToken, (ITransformer? Model, string? Why)>? FitOn = null)
{
    /// <summary>
    /// The row of the training partition each of <see cref="OutOfFold"/>'s rows is, by position; null without them. The same for every
    /// trial's answers (<see cref="Retained"/>): one plan validates them all.
    /// </summary>
    public IReadOnlyList<int>? OutOfFoldRows { get; init; }
}

/// <summary>What probing a large table decided (<see cref="SearchSample"/>).</summary>
/// <param name="Rows">Rows of the training partition.</param>
/// <param name="SearchRows">Rows the trials ran on — <paramref name="Rows"/> unless the table was sampled.</param>
/// <param name="RefitRows">Rows the model was fitted on: <paramref name="Rows"/>, or the sample when a refit on all of them would not fit the time budget.</param>
/// <param name="ProbeSeconds">How long the probe took, the search's clock included.</param>
/// <param name="FirstTrialSeconds">
/// How long the first trial on <paramref name="SearchRows"/> rows is predicted to take (<see cref="SearchSample.FirstTrialSeconds"/>); a floor
/// when <paramref name="ProbeCut"/>. Null when the probe failed.
/// </param>
/// <param name="ProbeCut">Whether the probe was stopped before it finished — even the smallest sample is over the allowance for a first trial.</param>
public sealed record SamplingOutcome(int Rows, int SearchRows, int RefitRows, double ProbeSeconds, double? FirstTrialSeconds = null, bool ProbeCut = false)
{
    /// <summary>Whether the trials ran on fewer rows than the table has.</summary>
    public bool Sampled => SearchRows < Rows;
}

/// <summary>No trial of a search produced a score. <see cref="Trials"/> says why each failed.</summary>
public sealed class SearchFailedException(IReadOnlyList<TrialResult> trials, string message, bool allTrainersRetired = false) : Exception(message)
{
    /// <summary>The trials run, every one failed.</summary>
    public IReadOnlyList<TrialResult> Trials { get; } = trials;

    /// <summary>
    /// Whether the search stopped because every trainer had failed <see cref="TrialRunner.FailuresToRetire"/> times in a row —
    /// before its time budget ran out, so more time would not have changed it. False when the budget ended with nothing scored.
    /// </summary>
    public bool AllTrainersRetired { get; } = allTrainersRetired;
}

/// <summary>
/// Runs a search: ECI picks the trainer, its cost-frugal tuner picks the
/// settings, the validator scores the pipeline as a mean over folds, and the best is refit on the whole
/// training partition.
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item><b>The first trial always finishes</b>, whatever the budget — a search returns a model.</item>
/// <item><b>A large top model gives way to the smallest model within one standard error of its score</b> — the
/// one-standard-error rule of model selection, applied from <see cref="LargeModelSize"/>. Two trials inside that margin cannot be told apart on these rows,
/// and the larger model costs time to fit, save, load and score: measured, a forest of 1,135 trees of 1,510 leaves
/// (a 193 MB model) led one of 27 trees of 252 leaves (1 MB) by 0.006 R², inside its holdout's standard error.
/// Size is read from the trial's settings (<see cref="TrainerCandidate.ModelSize"/>), so the choice depends on
/// the trials alone, never on the clock.</item>
/// <item><b>The refit is budgeted</b>: the search stops starting trials once the time left is what refitting
/// the chosen trial is expected to take (its fit on one fold's training rows × the share those rows are of the
/// partition — parts ⁄ (parts − 1), for folds and holdout alike), and a trial still running at that
/// point stops inside its fit and is dropped — it is neither a result nor a failure.</item>
/// <item><b>A blend's fit is budgeted too</b> (<see cref="SearchRequest.BudgetWithBlend"/>): on a small table fitting the members takes a second
/// or two of a minute, and the search has the rest.</item>
/// <item><b>A trial that cannot finish is not started.</b> Past the first success, a schema whose last trial
/// took longer than the time left before the refit is not proposed — the tuner grows a schema's settings
/// from there, so its next trial would take at least as long, be cut at the deadline, and be dropped. A trainer the budget stops late
/// (<see cref="TrainerCandidate.ManyClassTextTrialsOfTheOpener"/>) is held to the same before its first trial. The draw goes to the schemas that still fit, so the tail of the budget is spent on cheaper
/// trainers; the search ends when none fits.</item>
/// <item><b>A failed trial is recorded and the search goes on</b>; the tuner reads it as the worst loss.</item>
/// <item><b>Cancellation by the caller stops at once</b> and throws; budget expiry keeps the best.</item>
/// <item><b>A seed fixes the search; the clock only ends it.</b> The tuners and the schema proposer read each
/// trial's loss and its schema's relative cost (<see cref="TrainerCandidate.InitialCost"/>), never its measured
/// time — so the same seed on the same data proposes the same trials in the same order on any machine, and a
/// budget decides how many of them run. Measured time goes to <see cref="TrialResult.RuntimeSeconds"/>, the
/// refit reserve, and — near the end of a budget — which schemas still fit; there, and only there, a busy
/// machine can draw differently from an idle one.</item>
/// </list>
/// </remarks>
public sealed class TrialRunner
{
    /// <summary>
    /// The model size (<see cref="TrainerCandidate.ModelSize"/>, trees × leaves) from which the search keeps a smaller
    /// model within one standard error of the top score. A gradient-boosted model of ten million leaves is about
    /// 200 MB on disk and takes seconds to save, load and score, so above it a point of score inside the margin is not
    /// worth the model. Below it the rule cost score: on sixteen public tables, keeping the top-scoring trial instead
    /// of the smallest model within one standard error was better by up to 0.0066 RMSE and 0.0063 AUC (twice its standard
    /// error on two tables) and worse on none the rule touched, at 60 and 240 seconds; the largest top model in those
    /// runs was 6.7 million leaves (150 MB, 6.7 s to score 4,100 rows). The rule used to start at a hundred thousand
    /// leaves, which an ordinary model of a few hundred trees reaches.
    /// </summary>
    public const double LargeModelSize = 10_000_000;

    /// <summary>
    /// How many failures in a row, without one scored trial, retire a trainer from the search. A trainer whose first few trials —
    /// the cheapest settings it has — all fail (a native library that is not there, a column it cannot read) is not going to
    /// succeed on a later setting, and each further try spends budget a trainer that works could use. A trainer that has
    /// scored is never retired: its failures belong to the settings that failed, which the tuner already steers away from.
    /// </summary>
    public const int FailuresToRetire = 3;

    /// <summary>Cells up to which the search keeps the training rows in memory (50 million: a few hundred megabytes).</summary>
    internal const long CacheCellLimit = 50_000_000;

    /// <summary>What a text cell weighs against a number's four bytes: a kilobyte of language, so a corpus of long documents is not kept whole.</summary>
    internal const int TextCellWeight = 250;

    internal static bool KeepsRowsInMemory(long rows, int columns, int textColumns)
        => rows * (columns - textColumns + (long)TextCellWeight * textColumns) <= CacheCellLimit;

    /// <summary>The time since a search began, as its <see cref="TimeProvider"/> counts it.</summary>
    private sealed class SearchClock(TimeProvider time)
    {
        private readonly long _started = time.GetTimestamp();

        public TimeSpan Elapsed => time.GetElapsedTime(_started);
    }

    private readonly SearchRequest _request;
    private readonly ITrialSink? _sink;
    private readonly TimeProvider _time;

    public TrialRunner(SearchRequest request, ITrialSink? sink = null) : this(request, sink, TimeProvider.System)
    {
    }

    /// <summary>
    /// A runner that reads the time a search has taken from <paramref name="time"/>, so a test can say how long a trial
    /// took rather than wait for it. Only what the search measures goes through it: a trial is still stopped inside its
    /// fit by the machine's own timer.
    /// </summary>
    internal TrialRunner(SearchRequest request, ITrialSink? sink, TimeProvider time)
    {
        _time = time ?? throw new ArgumentNullException(nameof(time));
        _request = request ?? throw new ArgumentNullException(nameof(request));
        if (request.Candidates.Count == 0)
            throw new ArgumentException("A search needs at least one candidate trainer.", nameof(request));
        if (request.Fixed is not null && request.Candidates.Count != 1)
            throw new ArgumentException("Fixed hyperparameters are of one candidate trainer.", nameof(request));
        ArgumentOutOfRangeException.ThrowIfNegative(request.KeepTopOutOfFold);
        if (request.KeepTopOutOfFold > 0 && !request.KeepOutOfFold)
            throw new ArgumentException("Keeping the best trials' answers needs the answers kept (KeepOutOfFold).", nameof(request));
        if (request.Group is not null && request.Time is not null)
            throw new ArgumentException("The folds follow the groups or the time, not both.", nameof(request));
        if (request.LabelTime is not null && request.Time is null)
            throw new ArgumentException("A label time is read against the rows' time: it needs Time.", nameof(request));
        _sink = sink;
    }

    /// <summary>Searches <paramref name="train"/> (the training partition) for <paramref name="roles"/>' label.</summary>
    public SearchResult Run(IDataView train, ColumnRoles roles, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(train);
        ArgumentNullException.ThrowIfNull(roles);
        var clock = new SearchClock(_time);
        var settings = _request.Settings;
        var keys = FoldPlan.LabelKeys(train, roles.Label);
        var ties = TiesOf(train);
        // Every fold of every trial reads the training rows several times, and from a file each read parses them again — measured, a
        // linear or SDCA trial of a few seconds took a fifth of that once the rows were in memory, and sixteen public tables made 28 %
        // more trials in the same minute. Kept in memory when they fit (about four bytes a numeric cell, a kilobyte a text one); a table past the limit is
        // read from its source as before.
        var textColumns = roles.Of(ColumnRole.Text).Count;
        var trainInMemory = KeepsRowsInMemory(keys.Length, train.Schema.Count, textColumns);
        if (trainInMemory)
            train = RowCache.Of(new MLContext(settings.Seed), train);
        var columns = new TrainerColumns(_request.Learned ?? roles.Label, "Features", _request.Weight);
        var withMissingValues = Featurizer.ColumnsWithMissingValues(train, roles);

        var candidates = textColumns > 0 && _request.Candidates.Any(c => c.ReadsText) ? _request.Candidates.Where(c => c.ReadsText) : _request.Candidates;
        var withCategories = roles.Of(ColumnRole.Categorical).Any(c => c != roles.Label);
        var schemas = candidates.Select(c => (Id: c.Name, Candidate: withCategories ? c.ForCategories() : c)).ToList();
        // A trainer that fits a model per class costs the more the more classes there are (TrainerCandidate.CostFor): the proposer
        // starts from that, so a label of a hundred classes does not open with a trainer that takes seconds a fold on a few thousand rows.
        var classes = _request.Stratify ? keys.Distinct(StringComparer.Ordinal).Count() : 1;
        var withText = textColumns > 0;
        var proposer = new EciSchemaProposer([.. schemas.Select(s => (s.Id, s.Candidate.CostFor(classes, withText)))], settings.Seed);
        var tuners = schemas.ToDictionary(s => s.Id, s => new CostFrugalTuner(s.Candidate.Space, settings.Seed, startingPoints: [.. s.Candidate.StartingPoints.Select(s.Candidate.Space.PointOf)]), StringComparer.Ordinal);

        // A large table is probed: the first trial on a sample says what one trial on all the rows would cost, and when that is
        // more than the search can spend, the search runs on a sample (SearchSample). Below the threshold none of this runs.
        var searchTrain = train;
        var searchKeys = (IReadOnlyList<string>)keys;
        var searchTies = ties;
        SamplingOutcome? sampling = null;
        bool[]? sampled = null;
        int[]? sampledRows = null;   // the partition's row at each place of the sample
        if (_request.SampleLargeTables && keys.Length >= SearchSample.ProbeRows)
        {
            var probe = ProbeSeconds(train, roles, keys, ties, schemas, classes, withMissingValues, columns, trainInMemory, clock, cancellationToken);
            var probeSeconds = probe?.Seconds;
            var folds = ties.SameShapeAtAnySize(keys, _request.Stratify, settings.Seed);
            // A probe cut short says even the smallest sample's first trial is over the allowance: the search runs on that sample.
            var searchRows = probe is not { } timed ? keys.Length
                : timed.Cut ? Math.Min(SearchSample.ProbeSample, keys.Length)
                : SearchSample.RowsToSearch(keys.Length, _request.Budget.TotalSeconds, timed.Seconds, SearchSample.ProbeSample, folds);
            if (searchRows < keys.Length)
            {
                var keep = SearchSample.Stratified(keys, _request.Stratify, searchRows, settings.Seed);
                searchTrain = SearchSample.Rows(new MLContext(settings.Seed), train, keep,
                    cache: trainInMemory ? searchRows * SearchSample.CopyBelow <= keys.Length : KeepsRowsInMemory(searchRows, train.Schema.Count, textColumns));
                searchKeys = [.. keys.Where((_, i) => keep[i])];
                sampled = keep;
                sampledRows = [.. Enumerable.Range(0, keys.Length).Where(i => keep[i])];
                searchTies = ties.Kept(keep);
            }
            sampling = new SamplingOutcome(keys.Length, searchRows, keys.Length, probeSeconds ?? 0,
                probe is { } measured ? SearchSample.FirstTrialSeconds(searchRows, measured.Seconds, SearchSample.ProbeSample, folds) : null,
                probe?.Cut ?? false);
            _request.Probed?.Invoke(sampling);
        }
        var plan = searchTies.Plan(searchKeys, _request.Stratify, settings.Seed);
        // What a refit of the winner costs against the fit the trial measured: on all the rows, the sample's fit scaled by the rows.
        var scale = (double)keys.Length / searchKeys.Count;

        var trials = new List<TrialResult>();
        var tried = new Dictionary<string, int>(StringComparer.Ordinal);
        var lastSeconds = new Dictionary<string, double>(StringComparer.Ordinal);
        var failuresWithoutScore = new Dictionary<string, int>(StringComparer.Ordinal);
        var retired = new HashSet<string>(StringComparer.Ordinal);
        var scored = new List<Scored>();
        Scored? best = null;     // the highest score so far
        var toldPastBudget = false;   // FirstTrialPastBudget was called

        // A trainer that has not scored once and keeps failing - or finishing with a metric its rows leave undefined - is retired; one that
        // has scored is not (see FailuresToRetire).
        void CountWithoutScore(string trainer, string schemaId)
        {
            if (!scored.Any(t => t.Trial.Trainer == trainer)
                && (failuresWithoutScore[schemaId] = failuresWithoutScore.GetValueOrDefault(schemaId) + 1) >= FailuresToRetire)
                retired.Add(schemaId);
        }

        // What a schema's next trial is expected to take: what its last one took, and before the first, what is known of a trainer the budget stops late.
        double? Expected(string schemaId)
            => lastSeconds.TryGetValue(schemaId, out var last) ? last
                : withText && schemas.First(s => s.Id == schemaId).Candidate is { ManyClassTextTrialsOfTheOpener: { } times } late && classes >= late.ManyClassTextFrom
                    ? times * scored[0].Trial.RuntimeSeconds : null;

        // A search on a sample has time for a handful of trials, and each trainer opens with its smallest model: spread over the trainers, they are all
        // openings, and a model of four trees is what the table gets. So the trainer that leads is taken through the settings it is known to do well at first.
        string? LeaderToFollow(string trainer)
            => schemas.First(s => s.Candidate.Name == trainer) is var (id, candidate) && tried.GetValueOrDefault(id) is > 0 and var n && n <= candidate.StartingPoints.Count ? id : null;

        // On a sample a starting point is held to the trees the time left pays for (TimedStart). False when what fits is not worth a trial; the point is
        // null when the trainer's next trial is not a starting point of a timed trainer.
        var timings = schemas.ToDictionary(s => s.Id, _ => new List<(SearchPoint Point, double Seconds)>(), StringComparer.Ordinal);
        bool StartWithin(string schemaId, double left, out SearchPoint? start)
        {
            start = null;
            var candidate = schemas.First(s => s.Id == schemaId).Candidate;
            if (sampled is null || left < WorthHoldingFor * _request.Budget.TotalSeconds || timings[schemaId].Count == 0 || tried[schemaId] > candidate.StartingPoints.Count)
                return true;
            start = TimedStart.Within(candidate.Space.PointOf(candidate.StartingPoints[tried[schemaId] - 1]), timings[schemaId], left);
            return start is not null;
        }

        double RefitSeconds(Scored trial) => RefitReserve(trial.FitSeconds * plan.Parts / Math.Max(plan.Parts - 1, 1), scale);
        double ReserveFor(Scored trial) => AbsoluteErrorTrials(scored) is { Count: > 0 } again
            ? AbsoluteErrorCost * (RefitSeconds(trial) + again.Sum(t => t.Trial.RuntimeSeconds ?? 0))
            : RefitSeconds(trial);

        for (var trialId = 0; ; trialId++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var reserve = best is null ? 0 : ReserveFor(Choose(scored, best));
            var deadline = SearchSeconds(scored, plan.Parts, scale) - reserve;
            if (best is not null && clock.Elapsed.TotalSeconds >= deadline)
                break;
            if (_request.Fixed is not null && trialId > 0)
                break;
            if (_request.MaxTrials is { } max && trialId >= max && best is not null)
                break;

            // Past the first success, only a schema whose last trial fits the time left may run next.
            var left = Math.Min(deadline - clock.Elapsed.TotalSeconds, WithAFitToFollow(deadline + reserve - clock.Elapsed.TotalSeconds, plan, scale));
            bool Fits(string id) => !retired.Contains(id) && (best is null || ((Expected(id) is not { } expected || expected <= left) && StartWithin(id, left, out _)));
            var schemaId = sampled is not null && best is not null && LeaderToFollow(best.Trial.Trainer) is { } leader && Fits(leader) ? leader : proposer.Propose(Fits);
            if (schemaId is null)
                break;
            var schema = schemas.First(s => s.Id == schemaId);
            var point = _request.Fixed ?? tuners[schemaId].Propose(trialId);
            if (best is not null && StartWithin(schemaId, left, out var start) && start is not null)
                point = start;
            tried[schemaId] = tried.GetValueOrDefault(schemaId) + 1;
            var trialContext = new MLContext(settings.Seed);
            // The trial's pipeline, made in a given context — the trial's own, and again for the refit, whose
            // context must not be one a budget cut has stopped (FitCancellation marks the context, not the fit).
            IEstimator<ITransformer> PipelineIn(MLContext context) => PipelineFor(context, train.Schema, roles, withMissingValues, columns, schema.Candidate, point, plan.FoldOf.Count, _request.FixedAbsoluteError);
            IEstimator<ITransformer> AbsoluteErrorPipelineIn(MLContext context) => PipelineFor(context, train.Schema, roles, withMissingValues, columns, schema.Candidate, point, plan.FoldOf.Count, absoluteError: true);

            // Past the first success, a trial that would eat the refit's time stops inside its fit
            // (FitCancellation): one fit can be most of a budget, so stopping between folds is not enough.
            // A trial that finished with an undefined metric ends the first trial's grace too: the rows leave the metric undefined, the
            // next is no likelier to be the one model the search owes, and an SDCA fit of a few rows on a line runs its 30,000 passes.
            using var budgetCut = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var runsToItsEnd = best is null && !trials.Exists(t => t.Succeeded);
            if (!runsToItsEnd)
                budgetCut.CancelAfter(TimeSpan.FromSeconds(Math.Max(left, 0)));
            // A trial the budget does not cut says so the moment it passes the budget, not when it ends.
            using var pastBudget = runsToItsEnd && !toldPastBudget && _request.FirstTrialPastBudget is { } tell
                ? new Timer(_ =>
                {
                    if (!Interlocked.Exchange(ref toldPastBudget, true))
                        tell(schema.Candidate.Name);
                }, null, TimeSpan.FromSeconds(Math.Max(_request.Budget.TotalSeconds - clock.Elapsed.TotalSeconds, 0)), Timeout.InfiniteTimeSpan)
                : null;

            var started = clock.Elapsed;
            var parameters = _request.FixedAbsoluteError ? FittedAbsolutely(Parameters(point)) : Parameters(point);
            // A trial cut by the budget records nothing, so its schema keeps the last finished duration.
            void Took(double seconds) => lastSeconds[schemaId] = seconds;
            // Cut to leave room for a fit after it, a trial leaves time that a quicker trainer can use; its own trainer is out of it.
            bool GoOn()
            {
                Took(double.PositiveInfinity);
                return best is not null && _request.BudgetWithBlend is not null;
            }
            IEstimator<ITransformer>? pipeline = null;
            // The trial's answers on its validated parts, when the request keeps them; a part that is not binary ends it.
            OutOfFoldScores? outOfFold = null;
            var readable = _request.KeepOutOfFold;
            void Keep(IDataView part)
            {
                if (readable && OutOfFoldScores.Read(part, roles.Label, _request.Weight, outOfFold, regression: true) is { } rows)
                    outOfFold = rows;
                else
                    (readable, outOfFold) = (false, null);
            }
            try
            {
                // Built inside the trial: a trainer that cannot even be constructed is a failed trial, not a failed search.
                pipeline = PipelineIn(trialContext);
                var score = Validator.Validate(trialContext, searchTrain, plan, pipeline, _request.Score, budgetCut.Token,
                    _request.KeepOutOfFold ? Keep : null, _request.AsServed);
                var seconds = (clock.Elapsed - started).TotalSeconds;
                Took(seconds);
                timings[schemaId].Add((point, seconds));
                var trial = new TrialResult
                {
                    Trainer = schema.Candidate.Name,
                    Parameters = parameters,
                    Metrics = AnsweredEveryFold(score) ? score.Mean : new Dictionary<string, double>(StringComparer.Ordinal),
                    Folds = score.Folds,
                    StandardDeviation = score.StandardDeviation,
                    StandardError = score.StandardError,
                    FoldMetrics = score.IsHoldout ? null : score.FoldMetrics,
                    RuntimeSeconds = seconds,
                };
                trials.Add(trial);
                if (_request.Metric.TryScore(trial, out var value))
                {
                    var loss = _request.Metric.HigherIsBetter ? -value : value;
                    tuners[schemaId].Update(trialId, point, loss, schema.Candidate.CostFor(classes, withText));
                    proposer.Update(schemaId, loss, schema.Candidate.CostFor(classes, withText));
                    var entry = new Scored(trial, value, score, PipelineIn, seconds / plan.Folds, TrainerCandidate.ModelSize(point))
                    {
                        OutOfFold = outOfFold,
                        AbsoluteErrorPipeline = AbsoluteErrorPipelineIn,
                    };
                    scored.Add(entry);
                    if (best is null || _request.Metric.IsBetter(value, best.Value))
                        best = entry;
                    DropDistantOutOfFold(scored, best);
                }
                else
                {
                    tuners[schemaId].Update(trialId, point, double.MaxValue, schema.Candidate.CostFor(classes, withText));
                    proposer.Update(schemaId, double.NaN, schema.Candidate.CostFor(classes, withText));
                    CountWithoutScore(schema.Candidate.Name, schemaId);
                }
                _sink?.Completed(trial, _request.Metric.Name);
                if (best is null && clock.Elapsed >= _request.Budget)
                    break;
            }
            catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
            {
                throw;
            }
            catch (OperationCanceledException) when (best is not null || budgetCut.IsCancellationRequested)
            {
                if (GoOn())
                    continue;
                break;   // the budget's cut: the trial is dropped, the search ends with what it has
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // A fit the budget's cut stopped can surface as an exception other than OperationCanceledException
                // (a trainer that wraps or loses the cancellation); that is the cut, not a trainer that cannot fit.
                if (budgetCut.IsCancellationRequested)
                {
                    if (GoOn())
                        continue;
                    break;
                }

                var seconds = (clock.Elapsed - started).TotalSeconds;
                Took(seconds);
                var failed = new TrialResult { Trainer = schema.Candidate.Name, Parameters = parameters, RuntimeSeconds = seconds, Error = WhyItFailed(schema.Candidate.Name, ex) };
                trials.Add(failed);
                tuners[schemaId].Update(trialId, point, double.MaxValue, schema.Candidate.CostFor(classes, withText));
                proposer.Update(schemaId, double.NaN, schema.Candidate.CostFor(classes, withText));
                _sink?.Completed(failed, _request.Metric.Name);
                CountWithoutScore(schema.Candidate.Name, schemaId);
                if (best is null && clock.Elapsed >= _request.Budget)
                    break;
            }
        }

        if (best is not { } top)
        {
            var why = string.Join("; ", trials.Where(t => t.Error is not null).Select(t => $"{t.Trainer}: {t.Error}").Distinct().Take(5));
            var allRetired = retired.Count == schemas.Count;
            throw new SearchFailedException(trials, allRetired
                ? $"No trial produced a score: every trainer failed {FailuresToRetire} times in a row and was retired ({trials.Count} tried in {clock.Elapsed.TotalSeconds:0} s of {_request.Budget.TotalSeconds:0} s): {why}"
                : $"No trial produced a score in {_request.Budget.TotalSeconds:0} s ({trials.Count} tried): {why}", allRetired);
        }

        cancellationToken.ThrowIfCancellationRequested();
        // The best few settings are each tried once more, fitted for the absolute error, and the same rule chooses among all the trials.
        foreach (var trial in AbsoluteErrorTrials(scored))
        {
            if (clock.Elapsed.TotalSeconds + AbsoluteErrorCost * (trial.Trial.RuntimeSeconds ?? 0) + AbsoluteErrorCost * RefitSeconds(trial) > RefitOverrun * _request.Budget.TotalSeconds)
                continue;
            var absolute = FittedForAbsoluteError(trial, searchTrain, plan, roles, clock, cancellationToken);
            trials.Add(absolute.Trial);
            _sink?.Completed(absolute.Trial, _request.Metric.Name);
            if (double.IsNaN(absolute.Value))
                continue;
            scored.Add(absolute);
            if (_request.Metric.IsBetter(absolute.Value, top.Value))
                top = absolute;
        }
        var winner = Choose(scored, top);
        // The model is fitted on all the rows unless the search ran on a sample and a refit on all of them would take more than
        // the share of the budget SearchSample allows — then on the sample and as many more rows as the time left pays for.
        var winnerRefitSeconds = winner.FitSeconds * plan.Parts / Math.Max(plan.Parts - 1, 1);
        // The partition is read from its file when it is too big to keep, all of it for every pass over a part: no more rows than can be kept are taken then.
        bool Kept(int rows) => trainInMemory ? (long)rows * SearchSample.CopyBelow <= keys.Length : KeepsRowsInMemory(rows, train.Schema.Count, textColumns);
        var refitRows = sampled is null || SearchSample.RefitsOnAllRows(keys.Length, searchKeys.Count, winnerRefitSeconds, _request.Budget.TotalSeconds)
            ? keys.Length
            : SearchSample.RowsToRefit(keys.Length, searchKeys.Count, winnerRefitSeconds,
                (_request.BudgetWithBlend ?? _request.Budget).TotalSeconds * (1 - BlendOverheadShare) - clock.Elapsed.TotalSeconds,
                trainInMemory ? null : Kept);
        var refitData = refitRows == keys.Length ? train
            : refitRows == searchKeys.Count ? searchTrain
            : SearchSample.Rows(new MLContext(settings.Seed), train, SearchSample.Widened(keys, _request.Stratify, sampled!, refitRows, settings.Seed), Kept(refitRows));

        // The refit fits in a context of its own: the winner's trial context may carry the budget's cut, set as
        // the trial finished — measured on a CI runner, the refit then died with OperationCanceledException.
        // The caller's cancellation stops the refit too; the budget does not — the refit was reserved for.
        ITransformer Refit(Scored trial) => FitWhole(trial, refitData, cancellationToken);

        // A trial's score is earned on the rows its folds trained on, and the model is the same pipeline fitted on more of
        // them. That the two agree is an assumption, and a solver whose result moves with the row count breaks it (a linear
        // model scored 0.97 on 80-row folds and 0.67 on the 120 rows it was then fitted on, its own training rows). The refit is
        // scored on the rows it learned: one that falls far short of the validated score did not reproduce what chose it, and
        // the next-best trial's refit stands in, as long as the time allows. It is scored on the rows the trial was validated on — every
        // row, over the folds; with a held-out part, that part alone. The other rows may be harder or easier (the periods before the
        // latest one, when the rows are split by time), and their score is not one to set beside the validated one.
        var validatedRows = plan.IsHoldout ? ValidatedRows(searchTrain, plan) : refitData;
        string? fallback = null;
        var notReproduced = false;
        ITransformer? model = null;
        var used = winner;
        ITransformer? bestEffort = null;
        Scored? bestEffortOf = null;
        var bestEffortScore = double.NaN;
        var doubts = new List<string>();
        var lastRefitSeconds = 0.0;
        var refitStarted = clock.Elapsed;
        var winnerLearned = double.NaN;
        var attempts = new List<Scored> { winner };
        // The alternatives are the best trial of each other trainer: another setting of the trainer whose refit fell short is
        // the same solver on the same rows, and no better a bet than the one that failed.
        attempts.AddRange(BestFirst(scored).Where(e => !ReferenceEquals(e, winner) && e.Trial.Trainer != winner.Trial.Trainer)
            .DistinctBy(e => e.Trial.Trainer).Take(RefitAlternatives));
        for (var attempt = 0; attempt < attempts.Count; attempt++)
        {
            var candidate = attempts[attempt];
            if (attempt > 0 && clock.Elapsed.TotalSeconds + lastRefitSeconds > RefitOverrun * _request.Budget.TotalSeconds)
                break;
            var attemptStarted = clock.Elapsed;
            ITransformer fitted;
            try
            {
                fitted = Refit(candidate);
            }
            catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
            {
                if (attempt > 0)
                    continue;   // an alternative that cannot be refit is not one
                // The pipeline fitted on four fifths of the rows; refit on all of them did not. Its first fold's model stands in.
                fallback = $"Refit on the whole training partition failed ({ex.GetBaseException().Message}); the model is the best trial's first fold.";
                var view = new HoldoutView(searchTrain, plan.FoldOf, plan.Validated[0]);
                var fallbackContext = new MLContext(settings.Seed);
                model = winner.Pipeline(fallbackContext).Fit(fallbackContext.Data.FilterRowsByColumn(view, HoldoutView.ColumnName, 0, 0.5));
                break;
            }
            lastRefitSeconds = (clock.Elapsed - attemptStarted).TotalSeconds;

            var learned = ScoreOn(fitted, validatedRows);
            if (attempt == 0 && learned is { } first)
                winnerLearned = first;
            if (Reproduces(candidate, learned))
            {
                model = fitted;
                used = candidate;
                notReproduced = attempt > 0;
                if (notReproduced)
                    fallback = $"The refit of {winner.Trial.Trainer} scored {Format(winnerLearned)} on the rows it learned, against {Format(winner.Value)} validated; " +
                        $"the model is the refit of {used.Trial.Trainer} ({Format(learned!.Value)} on the rows it learned, {Format(used.Value)} validated).";
                break;
            }
            doubts.Add(Format(learned!.Value));
            if (bestEffort is null || _request.Metric.IsBetter(learned.Value, bestEffortScore))
                (bestEffort, bestEffortOf, bestEffortScore) = (fitted, candidate, learned.Value);
        }
        if (model is null && bestEffort is not null && bestEffortOf is not null)
        {
            // None of the refits reproduced its validated score: the one that learned its rows best stands.
            model = bestEffort;
            used = bestEffortOf;
            notReproduced = true;
            fallback = $"No refit reproduced its validated score on the rows it learned ({string.Join(", ", doubts)} against " +
                $"{Format(winner.Value)} validated for {winner.Trial.Trainer}); the model is the refit of {used.Trial.Trainer}.";
        }
        if (model is null)
            throw new SearchFailedException(trials, "No refit produced a model.", false);
        IReadOnlyList<RetainedTrial>? retained = _request.KeepTopOutOfFold > 0
            ? [.. ForABlend([.. BestFirst(scored).Where(e => e.OutOfFold is not null)], e => e.Trial.Trainer, _request.KeepTopOutOfFold)
                .Select(e => new RetainedTrial(e.Trial, e.OutOfFold!, e.Pipeline, e.FitSeconds * plan.Parts / Math.Max(plan.Parts - 1, 1) * scale))]
            : null;
        return new SearchResult(trials, used.Trial, used.Score, model, fallback, plan, top.Trial, used.OutOfFold, retained,
            sampling is null ? null : sampling with { RefitRows = refitRows }, notReproduced,
            RefitSeconds: (clock.Elapsed - refitStarted).TotalSeconds, RefitRows: refitRows, FitOn: (rows, cancel) => refitRows < keys.Length
                ? (null, "a fit on all of them would take more of the time budget than it may")
                : FitOn(used, rows, validatedRows, roles.Label, textColumns, cancel))
        {
            OutOfFoldRows = used.OutOfFold is { } answers ? RowsOf(answers) : null,
        };

        IReadOnlyList<int> RowsOf(OutOfFoldScores answers)
        {
            var validated = plan.ValidatedRows();
            return [.. answers.Position.Select(p => sampledRows is null ? validated[p] : sampledRows[validated[p]])];
        }
    }

    private (ITransformer? Model, string? Why) FitOn(Scored trial, IDataView rows, IDataView validatedRows, string label, int textColumns, CancellationToken cancellationToken)
    {
        try
        {
            var again = KeepsRowsInMemory(FoldPlan.LabelKeys(rows, label).Length, rows.Schema.Count, textColumns)
                ? RowCache.Of(new MLContext(_request.Settings.Seed), rows) : rows;
            var fitted = FitWhole(trial, again, cancellationToken);
            var learned = ScoreOn(fitted, validatedRows);
            return Reproduces(trial, learned)
                ? (fitted, null)
                : (null, $"it scored {Format(learned!.Value)} on the rows it learned, against {Format(trial.Value)} validated");
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            return (null, ex.GetBaseException().Message);
        }
    }

    // The groups or the times of the rows, and the times their labels are known.
    private RowTies TiesOf(IDataView train)
    {
        if (_request.Time is not { } time)
            return new RowTies(_request.Group is { } group ? GroupedParts.Keys(train, group) : null, null);
        if (_request.LabelTime is not { } labelTime)
            return new RowTies(null, TimedParts.Read(GroupedParts.Keys(train, time)).Order ?? throw new ArgumentException($"Column '{time}' holds a cell that is no time.", nameof(train)));
        var (times, labelTimes, problem) = TimedParts.Read(GroupedParts.Keys(train, time), GroupedParts.Keys(train, labelTime));
        return problem is { } p
            ? throw new ArgumentException($"Row {p.Row} of '{time}' or '{labelTime}' holds '{p.Cell}', which is no time like the others.", nameof(train))
            : new RowTies(null, times, labelTimes);
    }

    // One fit of a trial's pipeline, in a context of its own.
    private ITransformer FitWhole(Scored trial, IDataView rows, CancellationToken cancellationToken)
    {
        var context = new MLContext(_request.Settings.Seed);
        using var stop = FitCancellation.Register(context, cancellationToken);
        return trial.Pipeline(context).Fit(rows);
    }

    /// <summary>The parameter a trial fitted for the absolute error is recorded with, beside the settings it shares with the trial it was made from.</summary>
    public const string AbsoluteErrorParameter = "AbsoluteError";

    // How many of the best trials are fitted for the absolute error - their order by the squared error's fit is not their order by this one - the share of
    // the budget that may take from the search, and what one costs: measured, fitting twice and scoring the rows between took 2 to 3 times one fit.
    private const int AbsoluteErrorTries = 5;
    private const double AbsoluteErrorShare = 0.25;
    private const double AbsoluteErrorCost = 2.5;

    // The trials to fit for the absolute error, best first: those that together fit the share of the budget. None when it is not asked for.
    private List<Scored> AbsoluteErrorTrials(List<Scored> scored)
    {
        var chosen = new List<Scored>();
        if (!_request.TryAbsoluteErrorFit)
            return chosen;
        var left = AbsoluteErrorShare * _request.Budget.TotalSeconds;
        foreach (var trial in BestFirst(scored))
        {
            var cost = AbsoluteErrorCost * (trial.Trial.RuntimeSeconds ?? 0);
            if (cost > left)
                continue;
            chosen.Add(trial);
            left -= cost;
            if (chosen.Count == AbsoluteErrorTries)
                break;
        }
        return chosen;
    }

    private static IReadOnlyList<KeyValuePair<string, string>> FittedAbsolutely(IReadOnlyList<KeyValuePair<string, string>> settings)
        => [.. settings, new(AbsoluteErrorParameter, "true")];

    // The trial's settings fitted for the absolute error and scored on the same parts. A fit that fails is a failed trial (its value NaN).
    private Scored FittedForAbsoluteError(Scored trial, IDataView data, FoldPlan plan, ColumnRoles roles, SearchClock clock, CancellationToken cancellationToken)
    {
        var parameters = FittedAbsolutely(trial.Trial.Parameters ?? []);
        var started = clock.Elapsed;
        double Seconds() => (clock.Elapsed - started).TotalSeconds;
        var pipeline = trial.AbsoluteErrorPipeline!;
        OutOfFoldScores? outOfFold = null;
        try
        {
            var context = new MLContext(_request.Settings.Seed);
            var score = Validator.Validate(context, data, plan, pipeline(context), _request.Score, cancellationToken,
                _request.KeepOutOfFold ? part => outOfFold = OutOfFoldScores.Read(part, roles.Label, _request.Weight, outOfFold, regression: true) : null, _request.AsServed);
            var result = trial.Trial with
            {
                Parameters = parameters,
                Metrics = score.Mean,
                Folds = score.Folds,
                StandardDeviation = score.StandardDeviation,
                StandardError = score.StandardError,
                FoldMetrics = score.IsHoldout ? null : score.FoldMetrics,
                RuntimeSeconds = Seconds(),
            };
            return new Scored(result, _request.Metric.TryScore(result, out var value) ? value : double.NaN, score, pipeline, Seconds() / plan.Folds, trial.Size) { OutOfFold = outOfFold };
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            var failed = new TrialResult { Trainer = trial.Trial.Trainer, Parameters = parameters, RuntimeSeconds = Seconds(), Error = WhyItFailed(trial.Trial.Trainer, ex) };
            return new Scored(failed, double.NaN, trial.Score, pipeline, 0, trial.Size);
        }
    }

    // How many trials beyond the chosen one may be refit when a refit does not reproduce its validated score, and how far past the
    // budget the search may run to do it (the refits it reserved time for are the first; each further one needs the time of the last).
    private const int RefitAlternatives = 3;
    private const double RefitOverrun = 1.5;

    // The share of the time limit under which a starting point is tried whole: a trial cut there loses little, and one held to fewer trees may not have needed it.
    private const double WorthHoldingFor = 0.05;

    // A refit is scored on the rows its trial was validated on, which it has learned, and may fall short of the validated score by this many standard errors, or this
    // share of the score, whichever is wider — a model scored on its own rows does not usually do worse than on rows it never saw.
    private const double RefitSlackErrors = 4;
    private const double RefitSlackShare = 0.1;

    private static IDataView ValidatedRows(IDataView rows, FoldPlan plan)
        => new MLContext().Data.FilterRowsByColumn(new HoldoutView(rows, plan.FoldOf, plan.Validated[0]), HoldoutView.ColumnName, 0.5, 1.5);

    // The request's metric of the model on the rows, or null when it has none to judge by.
    private double? ScoreOn(ITransformer model, IDataView rows)
    {
        try
        {
            var scored = model.Transform(rows);
            if (_request.AsServed is { } asServed)
                scored = asServed(scored);
            return _request.Score(scored).TryGetValue(_request.Metric.Name, out var value) && double.IsFinite(value) ? value : null;
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            return null;
        }
    }

    // Whether a regression could be measured on every validated part. One that answers a part with something that is no number has no metric there, and the
    // mean of the parts that are left is not its score: on a table with a few far-out labels the part without them alone is several times easier, so
    // a model that answered no number on two parts of three won the search. A classifier is not judged so: a part can lack a class.
    private bool AnsweredEveryFold(ValidationScore score)
        => _request.Stratify || score.FoldMetrics.All(part => part.Values.Any(double.IsFinite));

    // Whether a refit's score on the validated rows, which it learned, is close enough to the trial's validated score. No score to judge by: it is.
    private bool Reproduces(Scored trial, double? learned)
    {
        var error = trial.Score.StandardError is { } errors && errors.TryGetValue(_request.Metric.Name, out var se) && double.IsFinite(se) ? se : 0;
        return RefitReproduces(trial.Value, learned, error, _request.Metric.HigherIsBetter, _request.Metric.AbsoluteSlack);
    }

    /// <summary>
    /// What a failed trial says. LightGBM that finds no split - the part holds fewer rows than two leaves need - gives a tree with no
    /// nodes, and ML.NET throws <c>Value cannot be null. (Parameter 'items')</c> on reading it, which names nothing the reader has.
    /// </summary>
    internal static string WhyItFailed(string trainer, Exception ex)
    {
        var cause = ex.GetBaseException();
        return cause is ArgumentNullException { ParamName: "items" } && trainer.StartsWith("LightGbm", StringComparison.Ordinal)
            ? "no split was found: a fold has too few rows for two leaves of MinimumExampleCountPerLeaf rows each"
            : cause.Message;
    }

    internal static bool RefitReproduces(double validated, double? learned, double standardError, bool higherIsBetter, double absoluteSlack = 0)
    {
        if (learned is not { } value)
            return true;
        var shortfall = higherIsBetter ? validated - value : value - validated;
        return shortfall <= Math.Max(Math.Max(RefitSlackErrors * standardError, RefitSlackShare * Math.Abs(validated)), absoluteSlack);
    }

    private static string Format(double value) => value.ToString("0.####", System.Globalization.CultureInfo.InvariantCulture);

    // The refit the search reserves time for: on all the rows (the sample's fit scaled by the rows) when that is within the share of
    // the budget SearchSample allows, else the sample's own.
    private double RefitReserve(double sampleRefitSeconds, double scale)
        => scale > 1 && sampleRefitSeconds * scale <= SearchSample.RefitShare * _request.Budget.TotalSeconds ? sampleRefitSeconds * scale
            : scale > 1 && _request.BudgetWithBlend is null ? Math.Max(sampleRefitSeconds, SearchSample.PartRefitShare * _request.Budget.TotalSeconds)
            : sampleRefitSeconds;

    /// <summary>The most members a blend is fitted from (<see cref="Ensemble.EnsembleSelection.DefaultMaxMembers"/>), and how far past its estimate their fit may run.</summary>
    private const double BlendFitSlack = 1.25, BlendOverheadShare = 0.03;

    // How long the search may run, the refit of its best included: its own budget, or longer where a blend of any trials it has kept would still be
    // fitted in time. Fits are timed by the folds, and a blend takes a little beside its fits.
    private double SearchSeconds(List<Scored> scored, int parts, double scale)
    {
        if (_request.BudgetWithBlend is not { } whole)
            return _request.Budget.TotalSeconds;
        var costliest = ForABlend([.. BestFirst(scored).Where(e => e.OutOfFold is not null)], e => e.Trial.Trainer, _request.KeepTopOutOfFold)
            .Select(e => e.FitSeconds * parts / Math.Max(parts - 1, 1) * scale)
            .OrderDescending().Take(Ensemble.EnsembleSelection.DefaultMaxMembers).Sum()
            // The members may be these trials fitted for the absolute error, which are tried after the search.
            * (_request.TryAbsoluteErrorFit ? AbsoluteErrorCost : 1);
        return Math.Max(_request.Budget.TotalSeconds, whole.TotalSeconds * (1 - BlendOverheadShare) - BlendFitSlack * costliest);
    }

    // How long a trial of a search with a blend after it may take of the time left: a trial that could not be fitted again on every row is no use,
    // alone or in the blend, and what it took says what that fit takes. Without a blend the time left is the trial's.
    private double WithAFitToFollow(double left, FoldPlan plan, double scale)
    {
        if (_request.BudgetWithBlend is null)
            return left;
        var fitsPerTrial = (double)plan.Parts / Math.Max(plan.Parts - 1, 1) / plan.Folds;
        var onEveryRow = left / (1 + fitsPerTrial * scale);
        // A refit too long for every row is made on the sample (RefitReserve).
        return RefitReserve(onEveryRow * fitsPerTrial, scale) >= onEveryRow * fitsPerTrial * scale ? onEveryRow : left / (1 + fitsPerTrial);
    }

    private IEstimator<ITransformer> PipelineFor(
        MLContext context, DataViewSchema schema, ColumnRoles roles, IReadOnlySet<string> withMissingValues, TrainerColumns columns,
        TrainerCandidate candidate, SearchPoint point, int rows, bool absoluteError = false)
    {
        var featurizer = Featurizer.Build(context, schema, roles, withMissingValues, columns.Features)
            ?? throw new InvalidOperationException("No column is a feature: every column is the label or ignored.");
        var featurized = _request.Preprocess is { } preprocess ? preprocess.Append(featurizer) : featurizer;
        // For the absolute error the trainer is fitted twice; what is around it - the features kept, the label undone - is the same.
        IEstimator<ITransformer> Trainer(TrainerColumns read) => candidate.Build(context, TrainerCandidate.FittedToRows(point, rows), read, _request.Settings);
        var trainer = absoluteError ? new AbsoluteErrorFit(Trainer, columns) : Trainer(columns);
        // Text is featurized again on every pass of the trainer unless the features are kept: measured on 1,000 long documents of 20 classes,
        // an L-BFGS trial took 62 s without and 38 s with, an SDCA trial 17 s and 7 s, with the same scores.
        IEstimator<ITransformer> trained = roles.Of(ColumnRole.Text).Any(c => c != roles.Label)
            ? new FeaturesInMemory(context, featurized, trainer, columns, rows) : featurized.Append(trainer);
        return _request.Answer is { } answer ? trained.Append(answer(context)) : trained;
    }

    // The search's own first trial — the cheapest schema at its starting setting — on a stratified sample of SearchSample.ProbeSample rows,
    // timed; null when the trial fails (the search then runs on all the rows and records the failure itself). Made from a twin of the
    // proposer and the tuner, so the search proposes exactly what it would have; the probe's time is on the search's clock. A probe
    // is stopped at SearchSample.ProbeCutShare of the allowance for a first trial — a table so wide or a trainer so slow that 10,000 rows
    // already pass the allowance would otherwise spend the budget on measuring it — and reports that it was cut.
    private (double Seconds, bool Cut)? ProbeSeconds(
        IDataView train, ColumnRoles roles, string[] keys, RowTies ties, List<(string Id, TrainerCandidate Candidate)> schemas, int classes,
        IReadOnlySet<string> withMissingValues, TrainerColumns columns, bool trainInMemory, SearchClock clock, CancellationToken cancellationToken)
    {
        var settings = _request.Settings;
        var keep = SearchSample.Stratified(keys, _request.Stratify, SearchSample.ProbeSample, settings.Seed);
        var probeKeys = keys.Where((_, i) => keep[i]).ToArray();
        var started = clock.Elapsed;
        try
        {
            var data = SearchSample.Rows(new MLContext(settings.Seed), train, keep, cache: !trainInMemory);
            var probePlan = ties.Kept(keep).Plan(probeKeys, _request.Stratify, settings.Seed);
            var withText = roles.Of(ColumnRole.Text).Count > 0;
            var first = new EciSchemaProposer([.. schemas.Select(s => (s.Id, s.Candidate.CostFor(classes, withText)))], settings.Seed).Propose();
            var schema = schemas.First(s => s.Id == first);
            var point = _request.Fixed ?? new CostFrugalTuner(schema.Candidate.Space, settings.Seed, startingPoints: [.. schema.Candidate.StartingPoints.Select(schema.Candidate.Space.PointOf)]).Propose(0);
            var context = new MLContext(settings.Seed);
            var pipeline = PipelineFor(context, train.Schema, roles, withMissingValues, columns, schema.Candidate, point, probeKeys.Length, _request.FixedAbsoluteError);
            var fitStarted = clock.Elapsed;
            var cutAfter = SearchSample.ProbeCutShare * SearchSample.FirstTrialShare * _request.Budget.TotalSeconds;
            using var cut = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            cut.CancelAfter(TimeSpan.FromSeconds(cutAfter));
            try
            {
                Validator.Validate(context, data, probePlan, pipeline, _request.Score, cut.Token, asServed: _request.AsServed);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException && !cancellationToken.IsCancellationRequested && cut.IsCancellationRequested)
            {
                return ((clock.Elapsed - fitStarted).TotalSeconds, true);   // stopped inside its fit (or failed because it was)
            }
            var seconds = (clock.Elapsed - fitStarted).TotalSeconds;
            return (seconds, seconds >= cutAfter);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not OutOfMemoryException)
        {
            return null;
        }
    }

    private sealed record Scored(
        TrialResult Trial, double Value, ValidationScore Score, Func<MLContext, IEstimator<ITransformer>> Pipeline, double FitSeconds, double Size)
    {
        /// <summary>The trial's answers on its validated parts, while it could still be kept (<see cref="DropDistantOutOfFold"/>).</summary>
        public OutOfFoldScores? OutOfFold { get; set; }

        /// <summary>The same settings fitted for the absolute error (<see cref="AbsoluteErrorFit"/>); null on a trial that is that fit.</summary>
        public Func<MLContext, IEstimator<ITransformer>>? AbsoluteErrorPipeline { get; init; }
    }

    // Out-of-fold answers are a few numbers per row per trial. Only a trial that Choose could keep needs them — the
    // top, or one within its standard error — so a trial further than twice that from the top drops its own. The
    // margin is read from the scores alone, so which trials keep theirs is as repeatable as the search.
    // A request for the best few trials' answers (KeepTopOutOfFold) spares those whatever their distance from the top.
    private void DropDistantOutOfFold(List<Scored> scored, Scored top)
    {
        var keeps = KeepsOutOfFold([.. scored.Select(e => e.Value)], scored.IndexOf(top), 2 * Margin(top), _request.Metric.HigherIsBetter, _request.KeepTopOutOfFold,
            [.. scored.Select(e => e.Trial.Trainer)]);
        for (var i = 0; i < scored.Count; i++)
        {
            if (!keeps[i])
                scored[i].OutOfFold = null;
        }
    }

    /// <summary>
    /// Which trials keep their answers: the top, any within <paramref name="margin"/> of its score, and the best
    /// <paramref name="keepTop"/> by score whatever their distance (the earlier trial between two of one score), with the best
    /// <see cref="KeptOfEachTrainer"/> of each trainer beside them.
    /// </summary>
    internal static bool[] KeepsOutOfFold(IReadOnlyList<double> values, int top, double margin, bool higherIsBetter, int keepTop, IReadOnlyList<string>? trainers = null)
    {
        var floor = higherIsBetter ? values[top] - margin : values[top] + margin;
        var keeps = new bool[values.Count];
        for (var i = 0; i < values.Count; i++)
            keeps[i] = i == top || (higherIsBetter ? values[i] >= floor : values[i] <= floor);
        if (keepTop > 0)
        {
            var order = Enumerable.Range(0, values.Count);
            foreach (var i in ForABlend([.. higherIsBetter ? order.OrderByDescending(i => values[i]) : order.OrderBy(i => values[i])], i => trainers?[i] ?? "", keepTop))
                keeps[i] = true;
        }
        return keeps;
    }

    /// <summary>
    /// How many of each trainer's trials a blend may choose from, however many of another trainer scored better. A blend gains from a member that is
    /// wrong elsewhere, and a trainer of another kind is that even when it scores worse: with the best trials alone, one trainer's many
    /// settings can take every place.
    /// </summary>
    internal const int KeptOfEachTrainer = 2;

    // The trials a blend is chosen from, in the order given (best first): the first so many, and the first few of each trainer.
    private static IEnumerable<T> ForABlend<T>(IReadOnlyList<T> bestFirst, Func<T, string> trainerOf, int keepTop)
    {
        var seen = new Dictionary<string, int>(StringComparer.Ordinal);
        for (var i = 0; i < bestFirst.Count; i++)
        {
            var ofTrainer = seen[trainerOf(bestFirst[i])] = seen.GetValueOrDefault(trainerOf(bestFirst[i])) + 1;
            if (i < keepTop || ofTrainer <= KeptOfEachTrainer)
                yield return bestFirst[i];
        }
    }

    // Best score first; between two of one score the earlier trial (the sort is stable).
    private IEnumerable<Scored> BestFirst(List<Scored> scored)
        => _request.Metric.HigherIsBetter ? scored.OrderByDescending(e => e.Value) : scored.OrderBy(e => e.Value);

    private double Margin(Scored top)
        => top.Score.StandardError is { } errors && errors.TryGetValue(_request.Metric.Name, out var se) && double.IsFinite(se) ? se : 0;

    private Scored Choose(List<Scored> scored, Scored top)
    {
        var margin = Margin(top);
        return scored[Choose([.. scored.Select(t => (t.Value, t.Size))], scored.IndexOf(top), margin, _request.Metric)];
    }

    /// <summary>
    /// The trial kept: when the top-scoring trial's model is at least <see cref="LargeModelSize"/>, the smallest model
    /// within <paramref name="margin"/> of its score — the better score, then the earlier trial, between two of one
    /// size; otherwise the top trial itself.
    /// </summary>
    internal static int Choose(IReadOnlyList<(double Value, double Size)> trials, int top, double margin, IMetricPolicy metric)
    {
        if (trials[top].Size < LargeModelSize)
            return top;
        var floor = metric.HigherIsBetter ? trials[top].Value - margin : trials[top].Value + margin;
        var chosen = top;
        for (var i = 0; i < trials.Count; i++)
        {
            var (value, size) = trials[i];
            var inside = metric.HigherIsBetter ? value >= floor : value <= floor;
            if (inside && (size < trials[chosen].Size || (size == trials[chosen].Size && metric.IsBetter(value, trials[chosen].Value))))
                chosen = i;
        }
        return chosen;
    }

    private static IReadOnlyList<KeyValuePair<string, string>> Parameters(SearchPoint point)
        => [.. point.Space.Dimensions.Select(d => new KeyValuePair<string, string>(d.Name, d.Kind == DimensionKind.Choice
            ? point.Choice(d.Name)
            : point[d.Name].ToString("R", CultureInfo.InvariantCulture)))];
}
