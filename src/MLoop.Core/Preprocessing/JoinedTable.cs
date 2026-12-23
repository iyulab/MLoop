using System.Collections.Concurrent;
using System.Security.Cryptography;
using FilePrepper.Pipeline;
using FilePrepper.Tasks.WindowOps;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Core.Preprocessing;

/// <summary>
/// The other table of a <c>join-aggregate</c> step: its rows aggregated by the key, one row a key, joined to the rows a model reads. Training
/// and every command that scores read it here, so the same key gives the same values in both.
/// </summary>
public static class JoinedTable
{
    /// <summary>One column the step adds: <paramref name="Column"/> of the other table, by <paramref name="Method"/>, as <paramref name="Output"/>.</summary>
    public sealed record Aggregate(string Column, AggregationMethod Method, string Output);

    // The aggregated table of a step, for as long as its file is the one read: a server joins it to every request.
    private static readonly ConcurrentDictionary<string, (long Length, DateTime Written, DataPipeline Table)> Read = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, (long Length, DateTime Written, string Sha256)> Hashed = new(StringComparer.Ordinal);
    private const int MostTables = 32;

    /// <summary>
    /// <paramref name="text"/> as <c>column:function[:output]</c>, or null when it is not that. Without an output the name is
    /// <c>column_function</c>. A column's own name may hold a colon.
    /// </summary>
    public static Aggregate? Parse(string? text)
    {
        var parts = (text ?? "").Split(':');
        for (var named = 1; named >= 0; named--)
        {
            var function = parts.Length - 1 - named;
            if (function < 1 || !PrepStepRules.TryParseAggregation(parts[function].Trim(), out var method))
                continue;
            var column = string.Join(':', parts[..function]).Trim();
            var output = named == 1 ? parts[^1].Trim() : $"{column}_{parts[function].Trim().ToLowerInvariant()}";
            return column.Length == 0 || output.Length == 0 ? null : new Aggregate(column, method, output);
        }
        return null;
    }

    /// <summary>The columns <paramref name="step"/> adds.</summary>
    public static IReadOnlyList<string> Outputs(PrepStep step)
        => [.. (step?.Aggregates ?? []).Select(Parse).OfType<Aggregate>().Select(a => a.Output)];

    /// <summary>
    /// Says where the file of each <c>join-aggregate</c> step in <paramref name="steps"/> is: under <paramref name="projectRoot"/>. One that lies
    /// outside the project — by its path or by a link — is not given a place, and the step refuses to run: the model would not have it elsewhere.
    /// </summary>
    public static void Locate(IEnumerable<PrepStep>? steps, string projectRoot)
    {
        foreach (var step in steps ?? [])
        {
            if (!IsJoin(step) || string.IsNullOrWhiteSpace(step.File))
                continue;
            var path = ProjectPaths.Resolve(step.File, projectRoot);
            step.LocatedFile = ProjectPaths.IsWithinReal(path, projectRoot) ? path : null;
        }
    }

    /// <summary>What a command that scores says of the other tables of <paramref name="schema"/>: one that is no longer the file training read.</summary>
    public static IEnumerable<string> Notes(InputSchemaInfo? schema)
        => (schema?.StepsForScoring ?? []).Where(s => IsJoin(s) && s.FileSha256 is not null && File.Exists(s.LocatedFile) && Sha256(s.LocatedFile!) != s.FileSha256)
            .Select(s => $"The table '{s.File}' joined by '{s.On}' has changed since the model was trained: the rows are scored with what it holds now.");

    /// <summary><paramref name="step"/> as it is recorded with a model: with the fingerprint of the file it read.</summary>
    internal static PrepStep Recorded(PrepStep step)
    {
        var recorded = step.For();
        recorded.FileSha256 = Sha256(Located(step));
        return recorded;
    }

    /// <summary><paramref name="rows"/> with the step's columns; a key the other table does not have leaves them empty, a count 0.</summary>
    internal static DataPipeline Join(DataPipeline rows, PrepStep step)
    {
        if (PrepStepRules.Problems(step).FirstOrDefault() is { } problem)
            throw new InvalidOperationException(problem);
        var aggregates = step.Aggregates!.Select(a => Parse(a)!).ToList();
        if (aggregates.FirstOrDefault(a => rows.ColumnNames.Contains(a.Output, StringComparer.OrdinalIgnoreCase)) is { } taken)
            throw new InvalidOperationException($"'join-aggregate' would add a column '{taken.Output}', which the data has already: name it anew, '{taken.Column}:{taken.Method.ToString().ToLowerInvariant()}:<name>'");

        var joined = rows.Join(Aggregated(step, aggregates), KeyIn(rows, step), step.On!, JoinType.Left);
        var counts = aggregates.Where(a => a.Method == AggregationMethod.Count).Select(a => a.Output).ToArray();
        return counts.Length == 0 ? joined : joined.FillMissing(counts, FillMethod.Constant, "0");
    }

    /// <summary>Why training on <paramref name="rows"/> with <paramref name="step"/> would learn nothing from the other table, or null: no row's key is in it.</summary>
    internal static string? NothingJoins(DataPipeline rows, PrepStep step)
    {
        var keys = Aggregated(step, step.Aggregates!.Select(a => Parse(a)!).ToList()).GetColumn(step.On!).ToHashSet(StringComparer.Ordinal);
        var asked = rows.GetColumn(KeyIn(rows, step)).Where(k => !string.IsNullOrWhiteSpace(k)).Distinct(StringComparer.Ordinal).ToList();
        return asked.Any(keys.Contains)
            ? null
            : $"no value of '{step.On}' in the data is in '{step.File}' (the data has {Few(asked)}; the table has {Few(keys)}). A key is compared as it is written: 7 is not 7.0";
    }

    /// <summary>The key column of <paramref name="rows"/>, spelled as there.</summary>
    private static string KeyIn(DataPipeline rows, PrepStep step)
        => rows.ColumnNames.FirstOrDefault(c => c == step.On)
           ?? rows.ColumnNames.FirstOrDefault(c => string.Equals(CanonicalText.Nfc(c.Trim()), CanonicalText.Nfc(step.On!.Trim()), StringComparison.OrdinalIgnoreCase))
           ?? throw new InvalidOperationException($"'join-aggregate' matches rows by '{step.On}', which the data does not have. Its columns: {string.Join(", ", rows.ColumnNames)}");

    private static string Few(IEnumerable<string> values)
        => values.Take(3).Select(v => $"'{v}'").ToList() is { Count: > 0 } some ? string.Join(", ", some) : "none";

    private static DataPipeline Aggregated(PrepStep step, IReadOnlyList<Aggregate> aggregates)
    {
        var path = Located(step);
        var file = new FileInfo(path);
        var key = string.Join('\u001f', [path, step.On!, .. step.Aggregates!]);
        if (Read.TryGetValue(key, out var known) && known.Length == file.Length && known.Written == file.LastWriteTimeUtc)
            return known.Table;

        var csv = TabularDataFile.AsCsvAsync(path).GetAwaiter().GetResult();
        var (utf8, _) = EncodingDetector.ConvertToUtf8WithBom(csv);
        var table = DataPipeline.FromCsvAsync(CsvDataLoader.FlattenMultiLineQuotedFields(utf8)).GetAwaiter().GetResult();
        string Named(string name) => table.ColumnNames.FirstOrDefault(c => c.Trim() == CanonicalText.Nfc(name))
            ?? throw new InvalidOperationException($"'join-aggregate' reads '{name}', which '{step.File}' does not have. Its columns: {string.Join(", ", table.ColumnNames)}");

        // Aggregated under names of its own, so that an output may have the name of a column of the other table.
        const string own = "\u0001";
        var on = Named(step.On!);
        var result = table.GroupBy(on).Aggregate([.. aggregates.Select(a => (Named(a.Column), a.Method)).Distinct()], suffixFormat: own + "{method}");
        var values = aggregates.ToDictionary(a => a.Output, a => result.GetColumn($"{Named(a.Column)}{own}{a.Method.ToString().ToLowerInvariant()}").ToList(), StringComparer.Ordinal);
        var keys = result.GetColumn(on).ToList();
        if (keys.Count == 0)
            throw new InvalidOperationException($"'{step.File}' has no row with a value in '{step.On}'");
        var aggregated = DataPipeline.FromData(keys.Select((k, i) =>
        {
            var row = new Dictionary<string, string>(StringComparer.Ordinal) { [step.On!] = k };
            foreach (var a in aggregates)
                row[a.Output] = values[a.Output][i];
            return row;
        }));

        if (Read.Count >= MostTables)
            Read.Clear();
        Read[key] = (file.Length, file.LastWriteTimeUtc, aggregated);
        return aggregated;
    }

    /// <summary>Why the file of a <c>join-aggregate</c> step cannot be read where <see cref="Locate"/> looked, or null.</summary>
    public static string? LocationProblem(PrepStep step)
        => !IsJoin(step) || string.IsNullOrWhiteSpace(step.File) ? null
            : step.LocatedFile is null
                ? $"'join-aggregate' reads '{step.File}', which is not in the project: put the table inside it and name it by its path from the project's folder"
            : !System.IO.File.Exists(step.LocatedFile) ? $"'join-aggregate' reads '{step.File}', which is not there" : null;

    private static string Located(PrepStep step)
        => LocationProblem(step) is { } problem ? throw new InvalidOperationException(problem) : step.LocatedFile!;

    private static bool IsJoin(PrepStep step) => PrepStepRules.Canonical(step.Type) == "join-aggregate";

    private static string Sha256(string path)
    {
        var file = new FileInfo(path);
        if (Hashed.TryGetValue(path, out var known) && known.Length == file.Length && known.Written == file.LastWriteTimeUtc)
            return known.Sha256;
        using var stream = File.OpenRead(path);
        var sha = Convert.ToHexStringLower(SHA256.HashData(stream));
        if (Hashed.Count >= MostTables)
            Hashed.Clear();
        Hashed[path] = (file.Length, file.LastWriteTimeUtc, sha);
        return sha;
    }
}
