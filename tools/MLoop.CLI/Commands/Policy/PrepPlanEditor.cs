using FilePrepper.Pipeline;
using MLoop.Core.Data;
using MLoop.Core.Preprocessing;

namespace MLoop.CLI.Commands.Policy;

/// <summary>
/// Pure, filesystem-free editing of a model's prep step list. Upsert key is
/// (normalized type, column-set) — D-P2a: the same transform may target different
/// column groups, and re-issuing the same (type, columns) is idempotent. A <c>replace-values</c> step writes one value, so a column
/// commonly has several: what it writes is part of its key, and a cell it names is taken out of the others.
/// </summary>
public static class PrepPlanEditor
{
    /// <summary>Upsert: replace a step with the same (type, column-set), else append.</summary>
    public static void SetStep(List<PrepStep> steps, PrepStep step)
    {
        if (IsReplacement(step))
        {
            // Left in a step before this one the cell would be gone when this one looks for it.
            foreach (var other in steps.Where(s => IsReplacement(s) && ColumnKey(s) == ColumnKey(step) && (s.To ?? "") != (step.To ?? "")).ToList())
            {
                var left = (other.Values ?? []).Where(value => step.Values?.Any(v => SameCell(v, value)) != true).ToList();
                if (left.Count == 0)
                    steps.Remove(other);
                else
                    other.Values = left;
            }
        }

        var idx = steps.FindIndex(s => SameTarget(s, step));
        if (idx >= 0) steps[idx] = step;
        else steps.Add(step);
    }

    /// <summary>
    /// Removes steps matching type (and columns, if provided). Returns removed count.
    /// An empty (non-null) <paramref name="columns"/> list is treated the same as
    /// <c>null</c> — a type-only match (no column filtering).
    /// </summary>
    public static int RemoveStep(List<PrepStep> steps, string type, IReadOnlyList<string>? columns)
    {
        var normType = Norm(type);
        var colKey = columns is { Count: > 0 } ? ColumnKeyOf(columns) : null;
        return steps.RemoveAll(s =>
            string.Equals(Norm(s.Type), normType, StringComparison.Ordinal)
            && (colKey == null || ColumnKey(s) == colKey));
    }

    /// <summary>Parses "type[:method]" — e.g. "normalize:z-score" → ("normalize","z-score").</summary>
    public static (string Type, string? Method) ParseSet(string setArg)
    {
        var i = setArg.IndexOf(':');
        return i < 0
            ? (setArg.Trim(), null)
            : (setArg[..i].Trim(), setArg[(i + 1)..].Trim());
    }

    internal static bool SameTarget(PrepStep a, PrepStep b) =>
        string.Equals(Norm(a.Type), Norm(b.Type), StringComparison.Ordinal)
        && ColumnKey(a) == ColumnKey(b)
        && (!IsReplacement(a) || (a.To ?? "") == (b.To ?? ""))
        // A column may be held from both sides (gte and lt): each comparison is a step of its own, set again to correct its value.
        && string.Equals(a.Operator ?? "", b.Operator ?? "", StringComparison.OrdinalIgnoreCase)
        // A model may read several tables, or one by several keys: the table and the key are what a step is of.
        && (a.File ?? "") == (b.File ?? "") && (a.On ?? "") == (b.On ?? "");

    private static bool IsReplacement(PrepStep step) => PrepStepRules.Canonical(step.Type) == "replace-values";

    /// <summary>Whether two entries of <c>values</c> name the same cells — asked of the step itself, which reads <c>99.0</c> as <c>99</c> and <c>007</c> as a code of its own.</summary>
    private static bool SameCell(string a, string b)
    {
        const string cell = "cell", taken = "\u0001";
        var (written, held) = (CanonicalText.Nfc(a), CanonicalText.Nfc(b));
        return written == held
            || DataPipeline.FromData([new Dictionary<string, string> { [cell] = held }])
                .ReplaceValues([cell], new Dictionary<string, string> { [written] = taken })
                .GetColumn(cell).Single() == taken;
    }

    private static string Norm(string s) => s.ToLowerInvariant().Replace('_', '-');

    private static string ColumnKey(PrepStep s) =>
        s.Columns is { Count: > 0 } ? ColumnKeyOf(s.Columns) : (s.Column ?? "");

    private static string ColumnKeyOf(IReadOnlyList<string> cols) =>
        string.Join(",", cols.OrderBy(c => c, StringComparer.Ordinal));
}
