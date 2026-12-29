using System.Runtime.InteropServices;
using MLoop.Core.Data;

namespace MLoop.Core.Diagnostics;

/// <summary>Classes of a label that differ from one another only in letter case.</summary>
/// <param name="Groups">The spellings of each class written more than one way, most rows first within a group, the group of most rows first.</param>
/// <param name="Written">Classes as the label writes them.</param>
/// <param name="Folded">Classes when letter case is not read.</param>
public sealed record ClassSpellingFinding(IReadOnlyList<IReadOnlyList<(string Spelling, long Rows)>> Groups, int Written, int Folded);

/// <summary>
/// Whether a label writes one class several ways, <c>Low</c> beside <c>low</c>. Each spelling is a class of its own to a trainer, which then has to
/// guess which of them a row was written with, and every per-class figure is of a part of the class.
/// It only reports: some codes do mean two things by <c>a</c> and <c>A</c>.
/// </summary>
public static class ClassSpellingCheck
{
    /// <summary>Different label values past which the label is not judged: it is not a set of classes.</summary>
    private const int MaxValues = 100_000;

    /// <summary>The classes of <paramref name="label"/> in <paramref name="path"/> written more than one way, or null when there are none or the file cannot be read.</summary>
    public static ClassSpellingFinding? Find(string path, string label)
    {
        if (string.IsNullOrEmpty(label) || !File.Exists(path)) return null;
        try
        {
            return Of(CountsOf(path, label));
        }
        catch
        {
            return null; // an advisory; reading failures belong to the load that follows
        }
    }

    private static Dictionary<string, long> CountsOf(string path, string label)
    {
        var counts = new Dictionary<string, long>(StringComparer.Ordinal);
        int labelIndex = -1;
        foreach (var record in TableRows.ReadRecords(path, int.MaxValue, includeHeader: true))
        {
            if (labelIndex < 0)
            {
                labelIndex = Array.FindIndex(record, h => h.Trim().Equals(label, StringComparison.OrdinalIgnoreCase));
                if (labelIndex < 0) return [];
                continue;
            }
            if (record.Length <= labelIndex || string.IsNullOrWhiteSpace(record[labelIndex])) continue;
            CollectionsMarshal.GetValueRefOrAddDefault(counts, record[labelIndex].Trim(), out _)++;
            if (counts.Count > MaxValues) return [];
        }
        return counts;
    }

    internal static ClassSpellingFinding? Of(IReadOnlyDictionary<string, long> counts)
    {
        var classes = counts.GroupBy(c => c.Key, StringComparer.OrdinalIgnoreCase).ToList();
        if (classes.Count == counts.Count) return null;
        var several = classes.Where(c => c.Count() > 1)
            .OrderByDescending(c => c.Sum(s => s.Value))
            .Select(c => (IReadOnlyList<(string, long)>)[.. c.OrderByDescending(s => s.Value).Select(s => (s.Key, s.Value))])
            .ToList();
        return new ClassSpellingFinding(several, counts.Count, classes.Count);
    }
}
