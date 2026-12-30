using System.Text.Json;
using System.Text.Json.Serialization;
using MLoop.Core.Storage;
using MLoop.Ops.Interfaces;

namespace MLoop.Ops.Retraining;

/// <summary>How a turn of <c>mloop retrain</c> ended — the words of its record's <c>outcome</c>.</summary>
public static class TurnOutcomes
{
    /// <summary>No labeled answer arrived since the last turn: nothing was read, trained or changed.</summary>
    public const string NothingNew = "nothing-new";

    /// <summary>Production stays: nothing says it got worse, or no candidate was clearly better.</summary>
    public const string Kept = "kept";

    /// <summary>A model trained in this turn replaced production.</summary>
    public const string Promoted = "promoted";

    /// <summary>The model production replaced came back, being clearly better again.</summary>
    public const string RolledBack = "rolled-back";

    /// <summary>Another turn of the same model was running: this one did nothing.</summary>
    public const string Skipped = "skipped";

    /// <summary>The turn could not do its work; production answers as before. The only outcome with a non-zero exit code.</summary>
    public const string Failed = "failed";

    /// <summary>The turn is running now — only in what <c>mloop retrain --history</c> shows, never in the file.</summary>
    public const string Running = "running";

    /// <summary>The turn was stopped (killed, or the machine went down) before it wrote how it ended.</summary>
    public const string DidNotFinish = "did-not-finish";

    /// <summary>The outcomes of a turn that ran to its end; a label is new when it arrived after the last of them.</summary>
    public static bool Consumes(string outcome) => outcome is NothingNew or Kept or Promoted or RolledBack;
}

/// <summary>What a turn read: the labeled answers that arrived since the last turn, and how production did on them.</summary>
/// <param name="Since">The start of the window (<see cref="TurnLog.WindowStart"/>); <c>null</c> when no turn has judged its labels yet.</param>
/// <param name="Until">The end of the window: when this turn started.</param>
/// <param name="LabeledRows">Answers of this model given a label in the window (the latest label per answer).</param>
/// <param name="ProductionRows">Of those, the answers the model in production when the turn started gave — what <see cref="Value"/> is read from.</param>
/// <param name="Measure"><c>accuracy</c> or <c>rmse</c>; <c>null</c> when nothing could be measured.</param>
/// <param name="Value">Production's <see cref="Measure"/> on its answers in the window (weighted where the labels carry weights).</param>
/// <param name="Low">The lower end of its 95 % interval.</param>
/// <param name="High">The upper end of its 95 % interval.</param>
/// <param name="HeldOut">The same measure on the rows production held out when it was trained.</param>
/// <param name="EffectiveRows">What the reading is worth as evidence: the rows, or Kish's size when weighted.</param>
/// <param name="Worse">Production is established worse than it was (the rule of <c>RetrainingDefaults</c>).</param>
/// <param name="InputsMoved">With no labels to read, whether the inputs production answered in the window moved from its training data.</param>
/// <param name="WeightedRows">Of <see cref="LabeledRows"/>, the labels recorded with a weight — those count by their weight in
/// <see cref="Value"/> and decide between models; a label without one is learned from but does not decide.</param>
/// <param name="TooFewToJudge"><c>true</c> when the labels were too few to tell whether production got worse: the window stays open, and
/// the next turn reads these labels with its own.</param>
public sealed record TurnEvidence(
    DateTimeOffset? Since,
    DateTimeOffset Until,
    int LabeledRows,
    int ProductionRows,
    string? Measure,
    double? Value,
    double? Low,
    double? High,
    double? HeldOut,
    double? EffectiveRows,
    bool Worse,
    bool? InputsMoved = null,
    int? WeightedRows = null,
    bool? TooFewToJudge = null);

/// <summary>One model a turn trained, or tried to.</summary>
/// <param name="Recipe"><c>recent</c> (the labeled rows since the change alone) or <c>original-and-recent</c> (the project's training file and those rows).</param>
/// <param name="ExperimentId">The experiment it made; <c>null</c> when it failed before making one.</param>
/// <param name="Rows">The rows it was given: the training file's and the labeled rows'; 0 when it was not trained.</param>
/// <param name="LabeledRows">Of those, the labeled answers.</param>
/// <param name="Files">The files it was trained on, relative to the project.</param>
/// <param name="Error">Why it failed, or why it was not trained; <c>null</c> when it trained.</param>
/// <param name="Weight">The column each row's weight was read from (the labels' recorded weights); <c>null</c> when every row counted once.</param>
public sealed record TurnTraining(string Recipe, string? ExperimentId, int Rows, int LabeledRows, IReadOnlyList<string> Files, string? Error = null, string? Weight = null);

/// <summary>Two models set against each other on the same labeled rows.</summary>
/// <param name="Purpose"><c>promotion</c> (a trained candidate against production) or <c>rollback</c> (the model production replaced against it).</param>
/// <param name="Candidate">The model that would take production.</param>
/// <param name="Baseline">The model in production.</param>
/// <param name="Rows">The rows compared on.</param>
/// <param name="RowsFrom">Which rows: the labeled answers kept out of training since the change, or those of this turn's window.</param>
/// <param name="Measure"><c>error_rate</c>, <c>squared_error</c> or <c>absolute_error</c> — what a row's loss is.</param>
/// <param name="CandidateLoss">The candidate's mean loss on the rows (weighted).</param>
/// <param name="BaselineLoss">The baseline's.</param>
/// <param name="Difference">Candidate − baseline; negative favours the candidate.</param>
/// <param name="Low">The lower end of the 95 % paired interval of the difference.</param>
/// <param name="High">Its upper end.</param>
/// <param name="Verdict"><c>CandidateBetter</c>, <c>BaselineBetter</c> or <c>Indistinguishable</c>; <c>null</c> when no comparison was made.</param>
/// <param name="NotCompared">Why no comparison was made.</param>
/// <param name="Weight">The column each row's weight was read from; <c>null</c> when every row counted once.</param>
/// <param name="EffectiveRows">What the rows are worth as evidence: Kish's size of their weights (the rows themselves when unweighted).</param>
public sealed record TurnComparison(
    string Purpose,
    string Candidate,
    string Baseline,
    int Rows,
    string RowsFrom,
    string? Measure,
    double? CandidateLoss,
    double? BaselineLoss,
    double? Difference,
    double? Low,
    double? High,
    string? Verdict,
    string? NotCompared = null,
    string? Weight = null,
    double? EffectiveRows = null);

/// <summary>Why a turn failed, and what to do about it.</summary>
public sealed record TurnError(string Message, string Hint);

/// <summary>
/// One line of <c>models/&lt;name&gt;/retrain-turns.jsonl</c>. A turn writes a line with <see cref="Event"/> <c>started</c> when it begins
/// and one with <c>finished</c> when it ends; a turn with a start and no end did not finish (it was stopped). The finished line holds the
/// whole account: what was read, trained and compared, what was decided and why.
/// </summary>
public sealed record TurnRecord
{
    public required string Turn { get; init; }
    public required string Event { get; init; }
    public required string Model { get; init; }
    public required DateTimeOffset StartedAt { get; init; }
    public DateTimeOffset? FinishedAt { get; init; }
    public string? Outcome { get; init; }
    public string? ProductionBefore { get; init; }
    public string? ProductionAfter { get; init; }
    public TurnEvidence? Evidence { get; init; }

    /// <summary>When the change this turn learns from began to show: the start of the window that first found production worse. <c>null</c> when no change is being learned.</summary>
    public DateTimeOffset? ChangeSince { get; init; }
    public IReadOnlyList<TurnTraining>? Trained { get; init; }
    public IReadOnlyList<TurnComparison>? Compared { get; init; }
    public string? Reason { get; init; }
    public TurnError? Error { get; init; }
    public int? ProcessId { get; init; }

    /// <summary>The record's JSON: camelCase names, nulls left out of the file but kept for <c>--json</c> by the caller's own options.</summary>
    public static JsonSerializerOptions FileOptions { get; } = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };
}

/// <summary>The turn record file of one model: appended under a short lock of its own, read line by line.</summary>
public static class TurnLog
{
    /// <summary><c>models/&lt;name&gt;/retrain-turns.jsonl</c>.</summary>
    public static string PathFor(string projectRoot, string modelName)
        => Path.Combine(projectRoot, ExperimentLayout.ModelsDirectory, ModelName.Require(modelName), ExperimentLayout.RetrainTurnsFileName);

    /// <summary>Appends one line. A skipped turn writes beside a running one, so every append is made under the log's own lock.</summary>
    public static async Task AppendAsync(string projectRoot, TurnRecord record, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);
        var path = PathFor(projectRoot, record.Model);
        await LineAppend.AppendAsync(projectRoot, $"{record.Model}-retrain-log", path,
            JsonSerializer.Serialize(record, TurnRecord.FileOptions) + "\n", flushToDisk: true, cancellationToken);
    }

    /// <summary>Every line, oldest first. A line that cannot be read (a write the machine going down cut off) is left out.</summary>
    public static async Task<IReadOnlyList<TurnRecord>> ReadAsync(string projectRoot, string modelName, CancellationToken cancellationToken = default)
    {
        var path = PathFor(projectRoot, modelName);
        if (!File.Exists(path))
            return [];
        var records = new List<TurnRecord>();
        using var reader = await LineAppend.OpenToReadAsync(path, cancellationToken);
        while (await reader.ReadLineAsync(cancellationToken) is { } line)
        {
            if (string.IsNullOrWhiteSpace(line))
                continue;
            try
            {
                if (JsonSerializer.Deserialize<TurnRecord>(line, TurnRecord.FileOptions) is { } record)
                    records.Add(record);
            }
            catch (JsonException)
            {
                // A line cut short: the turn it belonged to shows as one that did not finish.
            }
        }
        return records;
    }

    /// <summary>
    /// The account of a turn that has a start and no end. What it was doing is not known; whether it had changed production is: the
    /// promotion history names the turn that made each change.
    /// </summary>
    public static TurnRecord Stopped(TurnRecord start, IEnumerable<PromotionRecord> history)
    {
        ArgumentNullException.ThrowIfNull(start);
        ArgumentNullException.ThrowIfNull(history);
        var change = history.LastOrDefault(r => r.Via == PromotionVia.Retrain && r.By == start.Turn && r.Timestamp >= start.StartedAt);
        return start with
        {
            Event = "finished",
            Outcome = TurnOutcomes.DidNotFinish,
            ProductionBefore = change?.PreviousExperimentId,
            ProductionAfter = change?.ExperimentId,
            Reason = change is null
                ? "the turn was stopped before it wrote how it ended (or the disk had no room for it); it had not changed production"
                : $"the turn was stopped before it wrote how it ended (or the disk had no room for it), after it had changed production from {change.PreviousExperimentId} to {change.ExperimentId} ({change.Action}); " +
                  $"what it decided on is under {RetrainingTurn.FilesRoot.Replace('\\', '/')}/{start.Model}/{start.Turn}",
        };
    }

    /// <summary>
    /// Where the next turn's window of labeled answers starts: the end of the last turn that judged its labels; <c>null</c> when none has. A turn whose
    /// labels were too few to tell anything leaves them to the next one, and a turn that finds no new label in between leaves them too - it read none -
    /// so a model that gets a few labels now and then is still judged.
    /// </summary>
    public static DateTimeOffset? WindowStart(IEnumerable<TurnRecord> lines)
        => lines.LastOrDefault(t => t.Event == "finished" && t.Outcome is TurnOutcomes.Kept or TurnOutcomes.Promoted or TurnOutcomes.RolledBack
            && t.Evidence?.TooFewToJudge != true)?.Evidence?.Until;

    /// <summary>
    /// The turns, newest last, one entry per turn: its finished line, or its started line when it has none (it did not finish).
    /// </summary>
    public static IReadOnlyList<TurnRecord> Turns(IEnumerable<TurnRecord> lines)
        => [.. lines.GroupBy(l => l.Turn, StringComparer.Ordinal)
            .Select(g => g.LastOrDefault(l => l.Event == "finished") ?? g.First())
            .OrderBy(r => r.StartedAt)];
}
