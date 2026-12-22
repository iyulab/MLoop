using System.Text.Json;
using System.Text.Json.Serialization;
using MLoop.Core.Models;
using MLoop.Core.Monitoring;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;

namespace MLoop.Ops.Services;

/// <summary>Whether drift could be measured, and if not, why.</summary>
public enum DriftCheckStatus
{
    /// <summary>The window was compared with the production model's training profile.</summary>
    Measured = 0,

    /// <summary>No model is in production.</summary>
    NoProduction = 1,

    /// <summary>The production model has no drift profile — trained before profiles existed, or a task that reads no feature columns.</summary>
    NoProfile = 2,

    /// <summary>Too few logged predictions of the production model to compare.</summary>
    TooFewRows = 3,
}

/// <summary>A drift check: the overall report, and one per slice when a slice column was named.</summary>
public sealed record DriftCheck(
    DriftCheckStatus Status,
    string? ExperimentId,
    int Rows,
    DriftReport? Report,
    IReadOnlyList<SliceDrift>? Slices,
    string Message)
{
    /// <summary>The window's answers against a period taken as usual; <c>null</c> when none was named or it could not be read (<see cref="Message"/> says why).</summary>
    public UsualReading? Usual { get; init; }
}

/// <summary>A period of the log whose answers are taken as usual, either end open; what is in the compared window is never part of it.</summary>
public sealed record UsualPeriod(DateTimeOffset? From, DateTimeOffset? To);

/// <summary>One slice's drift — the rows whose slice column holds <paramref name="Value"/>.</summary>
public sealed record SliceDrift(string Value, DriftReport Report);

/// <summary>
/// Compares the production model's recent inputs — its own logged predictions, newest first — with
/// the distribution it was trained on (<see cref="ExperimentLayout.DriftProfileFileName"/>). Computed
/// when asked; nothing runs in between.
/// </summary>
public static class DriftEvaluator
{
    /// <summary>Logged predictions compared by default: the most recent this many.</summary>
    public const int DefaultWindowRows = 5_000;

    /// <summary>
    /// Fewer logged predictions than this, and a PSI says more about chance than about drift. A column is cut in ten bins, and with no change at
    /// all the PSI of a window of n rows is about 9 ÷ n — 0.09 at a hundred rows, so ten columns read "moderate" in nearly every window and
    /// "significant" (the level a retraining trigger acts on) in one window of twelve, thirty columns in one of four. At three hundred rows
    /// the level is read against what chance alone gives across the profile's columns (<see cref="DriftMeasure.NoDriftBound"/>): read against 0.1
    /// flat, fifty columns reached "moderate" one window in five and two hundred one in two; read this way, 2–10 % at any width (simulated: two hundred columns, a thousand windows over
    /// two hundred profiles - about 10 % against a 5,000-row profile, about 4 % against a 500-row one).
    /// </summary>
    public const int MinimumRows = 300;

    /// <summary>
    /// A training profile of fewer rows than this is itself a noisy sample: with nothing changed, a profile of 100 rows read a window as
    /// moved in up to a fifth of the windows (38 of 200 at two hundred columns with 1 % categories; simulated), from 150 rows at most 15
    /// of 200 in any shape tried. The reading is not refused — a small table is the common case — but the answer says how much weight it bears.
    /// </summary>
    public const int SmallProfileRows = 150;

    private static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
    };

    /// <summary>Checks <paramref name="modelName"/>'s production model.</summary>
    /// <param name="projectRoot">The project directory.</param>
    /// <param name="logs">The prediction logs to read the recent inputs from.</param>
    /// <param name="modelName">The model.</param>
    /// <param name="windowRows">How many of the most recent logged predictions to compare.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    /// <param name="sliceColumn">An input column to report drift per value of (values with at least <see cref="MinimumRows"/> rows).</param>
    /// <param name="usual">A period of the log to read the window's answers against as well (<see cref="UsualSwing"/>).</param>
    public static async Task<DriftCheck> CheckAsync(
        string projectRoot, IPredictionLogger logs, string modelName,
        int windowRows = DefaultWindowRows, string? sliceColumn = null, CancellationToken cancellationToken = default, UsualPeriod? usual = null)
    {
        ArgumentNullException.ThrowIfNull(logs);
        var production = Path.Combine(projectRoot, ExperimentLayout.ModelsDirectory, modelName, ExperimentLayout.ProductionDirectory);
        var metadata = await ProductionMetadata.ReadAsync(production, cancellationToken).ConfigureAwait(false);
        if (metadata?.ExperimentId is not { } experimentId)
            return new DriftCheck(DriftCheckStatus.NoProduction, null, 0, null, null,
                $"No model is in production for '{modelName}'.");

        var profilePath = Path.Combine(production, ExperimentLayout.DriftProfileFileName);
        if (!File.Exists(profilePath))
            return new DriftCheck(DriftCheckStatus.NoProfile, experimentId, 0, null, null,
                // A task whose model reads no feature columns never has a profile, so retraining would not start anything.
                metadata.Task is { } task && !DriftProfile.IsRecordedFor(task)
                    ? $"The production model ({experimentId}) is {(IsVowel(task[0]) ? "an" : "a")} {task} model: it reads no feature columns, so there is no input to profile and drift is not measured for it."
                    : $"The production model ({experimentId}) has no drift profile — it was trained before profiles were recorded. "
                      + "Retrain and promote to start measuring drift.");
        var profile = await JsonRecord.ReadAsync<DriftProfile>(profilePath, Options, cancellationToken).ConfigureAwait(false);
        // A text model's profile written before text tasks left their tables' other columns out still lists them — read it as the model does.
        profile = profile.ReadAs(metadata.Task);

        var trained = profile.Features.Select(f => f.Column).ToHashSet(StringComparer.Ordinal);
        // Only what this model answered: another experiment's predictions describe another model's traffic.
        var answered = (await logs.GetLogsAsync(modelName, limit: Math.Max(windowRows, 1) * 2, cancellationToken: cancellationToken).ConfigureAwait(false))
            .Where(e => string.Equals(e.ExperimentId, experimentId, StringComparison.OrdinalIgnoreCase))
            .Take(windowRows)
            .ToList();
        // The profile is of the rows training read, which were prepared; the server logs a row as it was sent.
        var inputs = await PreparedAsync(answered.Select(e => new Dictionary<string, object>(e.Input, StringComparer.Ordinal)), Path.Combine(production, ExperimentLayout.ModelFileName), cancellationToken).ConfigureAwait(false);
        var entries = answered.Select((e, i) => new Logged(AsRead(inputs[i], trained), e.Output)).ToList();
        if (entries.Count < MinimumRows)
            return new DriftCheck(DriftCheckStatus.TooFewRows, experimentId, entries.Count, null, null,
                $"{entries.Count} logged predictions of {experimentId}; at least {MinimumRows} are needed to compare. "
                + "Predictions are logged with `mloop predict --log` and by `mloop serve`.");

        var report = Compare(profile, entries);
        IReadOnlyList<SliceDrift>? slices = null;
        if (!string.IsNullOrWhiteSpace(sliceColumn))
        {
            if (!trained.Contains(sliceColumn, StringComparer.OrdinalIgnoreCase) && !entries.Any(e => e.Input.ContainsKey(sliceColumn)))
                throw new MLoop.Core.Data.UnusableColumnException(
                    $"No logged prediction has a column '{sliceColumn}' to slice by. Columns: {string.Join(", ", entries.SelectMany(e => e.Input.Keys).Distinct(StringComparer.OrdinalIgnoreCase))}.");
            slices = entries
                .GroupBy(r => r.Input.TryGetValue(sliceColumn, out var v) ? Text(v) : "(missing)", StringComparer.Ordinal)
                .Where(g => g.Count() >= MinimumRows)
                .Select(g => new SliceDrift(g.Key, Compare(profile, g.ToList())))
                .OrderByDescending(s => s.Report.MaxPsi)
                .ToList();
        }

        var top = report.Judged.FirstOrDefault();
        var message = top is null
            ? $"No profiled feature to compare for {experimentId}."
            : $"{Describe(report.Level)} over {entries.Count} predictions of {experimentId}: most moved '{top.Column}' "
              + $"(PSI {top.Psi:F3}; {top.MostChangedBin}: {top.ReferenceShare:P0} → {top.CurrentShare:P0}).";
        if (top is not null && profile.Rows < SmallProfileRows)
            message += $" The training profile holds only {profile.Rows} rows, so chance alone moves a PSI more than usual: read a \"moderate\" as weak evidence.";
        if (report.Prediction is { } answers)
            message += $" Answers: {Describe(answers.Level).ToLowerInvariant()} (PSI {answers.Psi:F3}; "
                       + $"{answers.MostChangedBin}: {answers.ReferenceShare:P0} → {answers.CurrentShare:P0}).";
        if (DescribeRange(report) is { } range)
            message += " " + range;
        if (DescribeTrend(report) is { } trend)
            message += " " + trend;
        UsualReading? reading = null;
        if (usual is not null)
        {
            (reading, var said) = await ReadUsualAsync(logs, modelName, experimentId, usual, answered, profile.Prediction, cancellationToken).ConfigureAwait(false);
            message += " " + said;
        }
        return new DriftCheck(DriftCheckStatus.Measured, experimentId, entries.Count, report, slices, message) { Usual = reading };
    }

    /// <summary>Logged answers of a usual period read at most: the newest this many.</summary>
    private const int UsualRows = 1_000_000;

    private static async Task<(UsualReading? Reading, string Said)> ReadUsualAsync(
        IPredictionLogger logs, string modelName, string experimentId, UsualPeriod period, IReadOnlyList<PredictionLogEntry> window,
        FeatureProfile? answers, CancellationToken cancellationToken)
    {
        if (answers is null)
            return (null, "Usual period: not read — this model has no answer profile (classification and regression record one).");
        // Both are the newest first of one log, so what the window and the period share is the period's first entries.
        var shared = window.Count(e => !(e.Timestamp < period.From) && !(e.Timestamp > period.To));
        var before = (await logs.GetLogsAsync(modelName, period.From, period.To, UsualRows, cancellationToken).ConfigureAwait(false))
            .Where(e => string.Equals(e.ExperimentId, experimentId, StringComparison.OrdinalIgnoreCase))
            .Skip(shared)
            .Reverse()
            .Select(e => (object?)e.Output).ToList();
        if (UsualSwing.Read(before, [.. window.Select(e => (object?)e.Output)], answers.IsNumeric) is not { } reading)
            return (null, $"Usual period: not read — it holds {before.Count:N0} answers of {experimentId} besides the window, and at least {UsualSwing.MinimumWindows} windows of {window.Count:N0} are needed.");
        return (reading, DescribeUsual(reading));
    }

    /// <summary>A sentence saying whether the window's answers are within the usual period's own swing.</summary>
    public static string DescribeUsual(UsualReading reading)
        => $"Against the usual period ({reading.Windows} windows), the answers are {(reading.Outside ? "outside" : "within")} its own swing "
           + $"(PSI {reading.Distance:F3}; its windows reach {reading.UsualLargest:F3}, median {reading.UsualMedian:F3}; most moved {reading.MostChangedBin}: {reading.UsualShare:P1} → {reading.CurrentShare:P1}).";

    /// <summary>The reading for machines, as <c>usual</c> beside the drift signal.</summary>
    public static UsualSignal? Signal(UsualReading? reading) => reading is null ? null : new(
        reading.Outside, reading.Distance, reading.UsualLargest, reading.UsualMedian, reading.Windows, reading.Rows,
        reading.MostChangedBin, reading.UsualShare, reading.CurrentShare);

    private sealed record SchemaRecord(InputSchemaInfo? InputSchema);

    // The logged rows with the prep steps of the model's experiment applied, and the columns they were sent with. As they are when the experiment recorded no steps.
    private static async Task<IReadOnlyList<Dictionary<string, object>>> PreparedAsync(
        IEnumerable<Dictionary<string, object>> logged, string modelFile, CancellationToken cancellationToken)
    {
        Dictionary<string, object>[] rows = [.. logged];
        try
        {
            if (await ExperimentRecordLocation.FindAsync(modelFile, cancellationToken).ConfigureAwait(false) is not { } record)
                return rows;
            var schema = (await JsonRecord.ReadAsync<SchemaRecord>(
                Path.Combine(record.Directory, ExperimentLayout.ConfigFileName), Options, cancellationToken).ConfigureAwait(false)).InputSchema;
            if (schema?.PrepSteps is not { Count: > 0 })
                return rows;
            var prepared = ScoringPrep.Apply(rows, schema, []);
            foreach (var (sent, row) in rows.Zip(prepared))
                foreach (var (name, value) in sent)
                    row.TryAdd(name, value);
            return prepared;
        }
        catch (Exception ex) when (ex is IOException or JsonException or InvalidDataException or UnauthorizedAccessException)
        {
            // Drift is measured on what there is: a column the preparation would have made then reads as missing, and is named.
            return rows;
        }
    }

    /// <summary>A logged row with one value per column: of fields that differ only in case, the one the answer was read from.</summary>
    private static Dictionary<string, object?> AsRead(IEnumerable<KeyValuePair<string, object>> input, HashSet<string> trained)
    {
        var row = new Dictionary<string, object?>(StringComparer.OrdinalIgnoreCase);
        foreach (var (name, value) in input.OrderBy(field => trained.Contains(field.Key)))
            row[name] = value;
        return row;
    }

    private sealed record Logged(IReadOnlyDictionary<string, object?> Input, object? Output);

    private static DriftReport Compare(DriftProfile profile, IReadOnlyCollection<Logged> entries)
        => DriftMeasure.Compare(profile, entries.Select(e => e.Input).ToList(), entries.Select(e => e.Output).ToList());

    /// <summary>
    /// The drift signal for machines — one shape for <c>mloop trigger check --json</c>, <c>mloop drift
    /// --json</c> and the REST API: the window size, the inputs' level, every column's PSI (most moved
    /// first) with the values it saw past the training range, the columns where that count is more than chance
    /// gives (<c>rangeNotable</c>, apart from <c>level</c>), and the answers' drift — <c>null</c> when the model
    /// was trained without an answer profile.
    /// </summary>
    public static DriftSignal Signal(DriftReport report) => new(
        report.Rows,
        report.Level.ToString(),
        report.MaxPsi,
        [.. report.RangeNotable.Select(f => f.Column)],
        [.. report.Features.Select(Signal)],
        report.Prediction is { } p ? Signal(p) : null);

    /// <summary>
    /// A sentence naming the columns whose values left the training range by more than chance allows, or <c>null</c> when none did. It is read apart
    /// from the PSI level: the PSI barely sees a share of the values leaving the range.
    /// </summary>
    public static string? DescribeRange(DriftReport report)
    {
        const int Shown = 5;
        var notable = report.RangeNotable;
        if (notable.Count == 0)
            return null;
        var parts = notable.Take(Shown).Select(f =>
        {
            var r = f.Range!;
            var sides = new List<string>();
            if (r.Above > 0)
                sides.Add($"{r.Above:N0} of {r.WindowValues:N0} above the training maximum");
            if (r.Below > 0)
                sides.Add($"{r.Below:N0} of {r.WindowValues:N0} below the training minimum");
            return $"'{f.Column}' ({string.Join(", ", sides)})";
        });
        var more = notable.Count > Shown ? $" and {notable.Count - Shown} more" : "";
        return $"Values past the training range, counted apart from the PSI: {string.Join(", ", parts)}{more}.";
    }

    /// <summary>
    /// A sentence naming the columns that rose through the whole training file (<see cref="FeatureDrift.Trend"/>) — a serial number, a counter, a time — or
    /// <c>null</c> when none did. Every window lies past such a column's training range, so it is measured and shown but not counted in the level or the
    /// retraining trigger.
    /// </summary>
    public static string? DescribeTrend(DriftReport report)
    {
        var trend = report.Features.Where(f => f.Trend).Select(f => $"'{f.Column}'").ToList();
        if (trend.Count == 0)
            return null;
        return $"{string.Join(", ", trend)} rose through the whole training file (a serial number, a counter or a time), so every later window lies past its training range — "
               + "shown above, but left out of the level and the retraining trigger.";
    }

    private static FeatureDriftSignal Signal(FeatureDrift f) => new(
        f.Column,
        f.Psi,
        f.Level.ToString(),
        f.MostChangedBin,
        f.ReferenceShare,
        f.CurrentShare,
        f.Bound,
        f.Range is { } r ? new RangeCountsSignal(r.Below, r.Above, r.WindowValues, r.ReferenceValues, r.P, r.Notable) : null,
        f.Trend);

    private static string Describe(DriftLevel level) => level switch
    {
        DriftLevel.Significant => "Significant drift",
        DriftLevel.Moderate => "Moderate drift",
        _ => "No meaningful drift",
    };

    private static string Text(object? value) => value switch
    {
        null => "(missing)",
        JsonElement { ValueKind: JsonValueKind.String } j => j.GetString() ?? "(missing)",
        JsonElement j => j.GetRawText(),
        _ => Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture) ?? "(missing)",
    };

    private static bool IsVowel(char c) => "aeiouAEIOU".Contains(c);
}

// The drift signal as a client reads it (mloop drift --json, trigger check --json, GET /drift and GET /trigger). The property names
// are fixed on the records, so each host writes them the same way whatever naming policy its serializer has; a null property is
// written or left out as the host's options say.

/// <summary>The whole-window drift: its size, its level, the worst column and what each column and the answers did.</summary>
public sealed record DriftSignal(
    [property: JsonPropertyName("rows")] int Rows,
    [property: JsonPropertyName("level")] string Level,
    [property: JsonPropertyName("maxPsi")] double MaxPsi,
    [property: JsonPropertyName("rangeNotable")] IReadOnlyList<string> RangeNotable,
    [property: JsonPropertyName("features")] IReadOnlyList<FeatureDriftSignal> Features,
    [property: JsonPropertyName("prediction")] FeatureDriftSignal? Prediction);

/// <summary>The answers against a period taken as usual: <c>outside</c> when their PSI is over the largest of the period's own windows.</summary>
public sealed record UsualSignal(
    [property: JsonPropertyName("outside")] bool Outside,
    [property: JsonPropertyName("psi")] double Psi,
    [property: JsonPropertyName("usualLargest")] double UsualLargest,
    [property: JsonPropertyName("usualMedian")] double UsualMedian,
    [property: JsonPropertyName("windows")] int Windows,
    [property: JsonPropertyName("rows")] int Rows,
    [property: JsonPropertyName("mostChangedBin")] string MostChangedBin,
    [property: JsonPropertyName("usualShare")] double UsualShare,
    [property: JsonPropertyName("currentShare")] double CurrentShare);

/// <summary>One column's (or the answers') drift. <c>trend</c> is written only when true: the column rose through the whole training file and is not counted in the level.</summary>
public sealed record FeatureDriftSignal(
    [property: JsonPropertyName("column")] string Column,
    [property: JsonPropertyName("psi")] double Psi,
    [property: JsonPropertyName("level")] string Level,
    [property: JsonPropertyName("mostChangedBin")] string MostChangedBin,
    [property: JsonPropertyName("referenceShare")] double ReferenceShare,
    [property: JsonPropertyName("currentShare")] double CurrentShare,
    [property: JsonPropertyName("noDriftBound")] double NoDriftBound,
    [property: JsonPropertyName("range")] RangeCountsSignal? Range,
    [property: JsonPropertyName("trend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool Trend = false);

/// <summary>How many of a numeric column's values left the range it was trained on.</summary>
public sealed record RangeCountsSignal(
    [property: JsonPropertyName("below")] int Below,
    [property: JsonPropertyName("above")] int Above,
    [property: JsonPropertyName("windowValues")] int WindowValues,
    [property: JsonPropertyName("referenceValues")] int ReferenceValues,
    [property: JsonPropertyName("p")] double P,
    [property: JsonPropertyName("notable")] bool Notable);
