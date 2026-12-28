using System.Runtime.InteropServices;
using MLoop.Core.Data;

namespace MLoop.Core.Diagnostics;

/// <summary>Rows of a table that are copies of another of its rows, the label included.</summary>
/// <param name="Copied">Rows that have at least one copy (every row of a set of equal rows counts).</param>
/// <param name="Rows">Rows of the table with a label.</param>
/// <param name="ByChance">The share of rows that would have an equal one if the columns were unrelated: how readily these values repeat by themselves.</param>
public sealed record CopiedRowsFinding(long Copied, long Rows, double ByChance)
{
    public double Share => (double)Copied / Rows;
}

/// <summary>
/// Whether many rows of a table are copies of one another. When a row was recorded or joined more than once, a random split puts copies on
/// both sides, and the held-out score is partly for rows the model was trained on: a table of random labels written four times over scores an AUC near 1.
/// <para>
/// Equal rows are also what a table of few categories has, where they are separate cases and new data will repeat them as well. So the share of
/// copied rows is set against what the columns' own values would give by chance, and a table that repeats readily is not reported. The thresholds come from 39
/// public tables. Seven have a tenth of their rows copied. Keeping copies on one side of the split lowered a forest's score clearly on three
/// (AUC by 0.15 and 0.03, an RMSE raised by 0.08) and slightly on one, all four reported; it changed nothing on three, of which one is reported.
/// </para>
/// It only reports: nothing is removed and no promotion rule reads it.
/// </summary>
public static class CopiedRowsCheck
{
    /// <summary>Share of rows with a copy at or above which a table is reported.</summary>
    public const double ShareThreshold = 0.10;

    /// <summary>Share of rows expected to have an equal one by chance above which a table is not reported: its rows repeat by themselves.</summary>
    public const double ChanceThreshold = 0.005;

    /// <summary>Fewer rows than this are not judged.</summary>
    public const int MinRows = 100;

    /// <summary>Different rows whose values are counted, column by column, for the chance of a repeat.</summary>
    private const int ValueRows = 20_000;

    /// <summary>
    /// Different rows held at once. Past it, only rows whose hash falls in half as many places are kept, again and again: copies share a
    /// hash, so they stay or go together and the share of copied rows stays true, which a sample of rows would lower.
    /// </summary>
    internal const int MaxKeys = 1_000_000;

    /// <summary>
    /// The copied rows of <paramref name="path"/>, or null when there are too few, when they are what the columns give by chance, or when the
    /// file cannot be read. <paramref name="skip"/> names columns the model does not read: rows that differ only there are copies to it.
    /// </summary>
    public static CopiedRowsFinding? Find(string path, string label, string? task, IEnumerable<string>? skip = null)
        => Find(path, label, task, skip, MaxKeys);

    internal static CopiedRowsFinding? Find(string path, string label, string? task, IEnumerable<string>? skip, int maxKeys)
    {
        if (!SingleColumnLabelCheck.Applies(task) || string.IsNullOrEmpty(label) || !File.Exists(path)) return null;
        try
        {
            return FindCore(path, label, skip, maxKeys);
        }
        catch
        {
            return null; // an advisory; reading failures belong to the load that follows
        }
    }

    private static CopiedRowsFinding? FindCore(string path, string label, IEnumerable<string>? skip, int maxKeys)
    {
        string[]? header = null;
        int labelIndex = -1;
        int[] read = [];
        Dictionary<string, int>[] values = [];
        var counts = new Dictionary<ulong, int>();
        ulong mask = 0;
        long rows = 0;
        int different = 0;

        foreach (var record in TableRows.ReadRecords(path, int.MaxValue, includeHeader: true))
        {
            if (header is null)
            {
                header = record;
                labelIndex = Array.FindIndex(header, h => h.Trim().Equals(label, StringComparison.OrdinalIgnoreCase));
                if (labelIndex < 0) return null;
                var skipped = new HashSet<string>(skip ?? [], StringComparer.OrdinalIgnoreCase);
                read = [.. Enumerable.Range(0, header.Length).Where(c => c == labelIndex
                    || (!skipped.Contains(header[c].Trim()) && !CsvDataLoader.IsLikelyIndexColumn(header[c].Trim())))];
                if (read.Length < 2) return null; // no feature column to compare
                values = [.. read.Select(_ => new Dictionary<string, int>(StringComparer.Ordinal))];
                continue;
            }
            if (record.Length < header.Length || string.IsNullOrWhiteSpace(record[labelIndex])) continue;

            var key = KeyOf(record, read);
            rows++;
            if ((key & mask) != 0) continue;
            CollectionsMarshal.GetValueRefOrAddDefault(counts, key, out var seen)++;
            if (seen) continue;
            // A row's values are counted once, however often it is written: the copies would make them look common.
            if (different < ValueRows)
            {
                different++;
                for (int i = 0; i < read.Length; i++)
                    CollectionsMarshal.GetValueRefOrAddDefault(values[i], record[read[i]].Trim(), out _)++;
            }
            while (counts.Count > maxKeys)
            {
                mask = (mask << 1) | 1;
                foreach (var gone in counts.Keys.Where(k => (k & mask) != 0).ToList()) counts.Remove(gone);
            }
        }
        if (rows < MinRows || counts.Count == 0) return null;

        long kept = 0, copied = 0;
        foreach (var n in counts.Values)
        {
            kept += n;
            if (n > 1) copied += n;
        }
        var share = (double)copied / kept;
        if (share < ShareThreshold) return null;

        // Two rows are equal by chance with the product, over the columns, of the chance that two cells of the column are.
        // A column whose every value differs makes that 0: no two rows are equal by themselves.
        var pairs = different * (different - 1.0);
        var equal = pairs == 0 ? 1 : values.Aggregate(1.0, (chance, v) => chance * v.Values.Sum(n => n * (n - 1.0)) / pairs);
        var byChance = -double.ExpM1(-(rows - 1) * equal);
        return byChance > ChanceThreshold ? null : new CopiedRowsFinding((long)Math.Round(share * rows), rows, byChance);
    }

    /// <summary>A 64-bit hash of the cells read (FNV-1a over their characters, then mixed so that its low bits serve as a sample).</summary>
    private static ulong KeyOf(string[] record, int[] read)
    {
        const ulong prime = 1099511628211;
        ulong h = 14695981039346656037;
        foreach (var c in read)
        {
            foreach (var ch in record[c].AsSpan().Trim()) h = (h ^ ch) * prime;
            h = (h ^ 0x1FFFF) * prime; // past every character: "ab","c" is another row than "a","bc"
        }
        h = (h ^ (h >> 33)) * 0xff51afd7ed558ccd;
        h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53;
        return h ^ (h >> 33);
    }
}
