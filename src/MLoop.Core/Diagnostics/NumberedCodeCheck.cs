using System.Globalization;
using MLoop.Core.Data;

namespace MLoop.Core.Diagnostics;

/// <summary>A number column whose values tell the label apart one by one, and not by their size.</summary>
/// <param name="Column">Column name as the file writes it.</param>
/// <param name="ByValue">The share of the label's variance explained on rows left out when every value is read on its own.</param>
/// <param name="BySize">The same when the values are read in order, in the number of ranges that does best.</param>
/// <param name="Distinct">How many values it has in the rows read.</param>
public sealed record NumberedCodeFinding(string Column, double ByValue, double BySize, int Distinct);

/// <summary>
/// Columns of numbers that are codes: a department, a shop, a user. A file has no types, so a model reads such a column by size, where 4170 lies between
/// 4169 and 4171 and means nothing by it. Declared <c>type: categorical</c> it is read value by value.
/// <para>
/// Each column of whole numbers is read both ways on rows left out: by the mean label of its value (drawn towards the mean of all where the value has few
/// rows), and by that of the range it falls in, for 2 to 128 ranges of equal rows. It is reported when the first is better by more than chance and by a
/// hundredth of the label's variance. Not reported: a column that names what the rows came from only because it was measured there (the size of a problem
/// solved twenty times): the other columns then repeat with it as well.
/// </para>
/// <para>
/// On 193 public tables it spoke on eleven: on seven of codes, and on four of amounts, among them gains and losses that take a few exact values. So it only
/// reports: what a column holds is for a person to say.
/// </para>
/// </summary>
public static class NumberedCodeCheck
{
    /// <summary>The least the values one by one must explain beyond their size, as a share of the label's variance.</summary>
    public const double LeastGain = 0.01;

    /// <summary>The least the gain must be in standard errors of its mean over the rows.</summary>
    public const double LeastErrors = 4;

    /// <summary>Fewer values than this are told apart by a few splits of a tree.</summary>
    public const int LeastValues = 10;

    /// <summary>The fewest rows a value has on average.</summary>
    public const int RowsPerValue = 3;

    /// <summary>Rows read: more are sampled, uniformly and with a fixed seed.</summary>
    public const int MaxRows = 30_000;

    // How often the other number columns repeat where this one does, from which they all name one thing the rows came from.
    private const double RepeatsWithOthers = 0.7;
    private const int ManyValued = 20, FewestOthers = 3;

    private const int Folds = 5, MostClasses = 10;
    private static readonly int[] s_ranges = [2, 4, 8, 16, 32, 64, 128];
    private static readonly double[] s_drawn = [1, 10, 50];

    /// <summary>
    /// The columns of <paramref name="path"/> that read like codes, the one that gains most first. <paramref name="skip"/> names columns that are not features, or whose
    /// type is declared. Empty when there is none, or the file cannot be read or is too small.
    /// </summary>
    public static IReadOnlyList<NumberedCodeFinding> Find(string path, string label, string? task, IEnumerable<string>? skip = null)
    {
        if (!SingleColumnLabelCheck.Applies(task) || string.IsNullOrEmpty(label) || !File.Exists(path)) return [];
        try
        {
            return FindCore(path, label, Models.TaskTypes.Canonical(task!) == "regression", skip);
        }
        catch
        {
            return []; // an advisory; reading failures belong to the load that follows
        }
    }

    private static IReadOnlyList<NumberedCodeFinding> FindCore(string path, string label, bool regression, IEnumerable<string>? skip)
    {
        string[]? header = null;
        int labelIndex = -1, seen = 0, cap = MaxRows;
        var rows = new List<string[]>();
        var rng = new Random(20270101);
        foreach (var record in TableRows.ReadRecords(path, int.MaxValue, includeHeader: true))
        {
            if (header is null)
            {
                header = record;
                labelIndex = Array.FindIndex(header, h => h.Trim().Equals(label, StringComparison.OrdinalIgnoreCase));
                if (labelIndex < 0) return [];
                cap = Math.Min(MaxRows, SingleColumnLabelCheck.RowCap(header.Length));
                continue;
            }
            if (record.Length < header.Length || string.IsNullOrWhiteSpace(record[labelIndex])
                || (regression && double.IsNaN(Number(record[labelIndex])))) continue;
            seen++;
            if (rows.Count < cap) rows.Add(record);
            else if (rng.Next(seen) is var j && j < cap) rows[j] = record;
        }
        if (header is null || rows.Count < SingleColumnLabelCheck.MinRows) return [];

        var targets = Targets([.. rows.Select(r => r[labelIndex].Trim())], regression);
        if (targets.Length == 0) return [];
        var folds = rows.Select(_ => rng.Next(Folds)).ToArray();

        var skipSet = new HashSet<string>(skip ?? [], StringComparer.OrdinalIgnoreCase) { label };
        var numbers = new List<(string Name, double[] Values)>();
        for (int c = 0; c < header.Length; c++)
        {
            var name = header[c].Trim();
            if (name.Length == 0 || name.Equals(label, StringComparison.OrdinalIgnoreCase) || CsvDataLoader.IsLikelyIndexColumn(name)) continue;
            if (Numbers(rows, c) is { } values) numbers.Add((name, values));
        }

        var manyValued = numbers.Where(n => n.Values.Where(v => !double.IsNaN(v)).Distinct().Take(ManyValued).Count() == ManyValued).ToList();
        var findings = new List<NumberedCodeFinding>();
        foreach (var (name, values) in numbers)
        {
            if (skipSet.Contains(name) || values.Any(v => !double.IsNaN(v) && v != Math.Round(v))) continue;
            if (Read(values, targets, folds) is { } finding && !RepeatsWithTheOthers(values, [.. manyValued.Where(o => o.Name != name).Select(o => o.Values)]))
                findings.Add(finding with { Column = name });
        }
        return [.. findings.OrderByDescending(f => f.ByValue - f.BySize)];
    }

    // What is explained: the rank of a number, which no long tail decides, or one 0/1 for a class (two classes need one).
    private static double[][] Targets(string[] labels, bool regression)
    {
        if (regression)
        {
            var values = labels.Select(Number).ToArray();
            var ranks = SingleColumnLabelCheck.Ranks(values);
            return ranks.Distinct().Take(2).Count() < 2 ? [] : [ranks];
        }
        var classes = labels.GroupBy(l => l, StringComparer.Ordinal).OrderByDescending(g => g.Count()).ThenBy(g => g.Key, StringComparer.Ordinal).Select(g => g.Key).ToArray();
        return classes.Length < 2 ? [] : [.. classes.Take(classes.Length == 2 ? 1 : MostClasses).Select(c => labels.Select(l => l == c ? 1.0 : 0).ToArray())];
    }

    private static double[]? Numbers(List<string[]> rows, int column)
    {
        var values = new double[rows.Count];
        var found = 0;
        for (int i = 0; i < values.Length; i++)
        {
            var cell = rows[i][column].Trim();
            values[i] = Number(cell);
            if (!double.IsNaN(values[i])) found++;
            else if (cell.Length > 0 && !cell.Equals("nan", StringComparison.OrdinalIgnoreCase)) return null;   // a column with a word in it is no number column
        }
        return found * 2 >= values.Length ? values : null;
    }

    private static NumberedCodeFinding? Read(double[] values, double[][] targets, int[] folds)
    {
        var rows = Enumerable.Range(0, values.Length).Where(i => !double.IsNaN(values[i])).ToArray();
        if (rows.Length < SingleColumnLabelCheck.MinRows) return null;
        var sorted = rows.Select(i => values[i]).ToArray();
        Array.Sort(sorted);
        var distinct = sorted.Distinct().ToArray();
        if (distinct.Length < LeastValues || rows.Length < RowsPerValue * distinct.Length) return null;

        var value = rows.Select(i => Array.BinarySearch(distinct, values[i])).ToArray();
        // Where each value starts among the sorted rows: equal values always share a range.
        var start = new int[distinct.Length];
        for (int i = sorted.Length - 1, v = distinct.Length - 1; i >= 0; i--)
        {
            if (sorted[i] != distinct[v]) v--;
            start[v] = i;
        }
        var y = targets.Select(t => rows.Select(i => t[i]).ToArray()).ToArray();
        var fold = rows.Select(i => folds[i]).ToArray();

        var bySize = Best(s_ranges.Select(k => Errors([.. value.Select(v => (int)((long)start[v] * k / rows.Length))], k, y, fold, 10)));
        var byValue = Best(s_drawn.Select(drawn => Errors(value, distinct.Length, y, fold, drawn)));

        double all = y.Sum(t => { var mean = t.Average(); return t.Sum(v => (v - mean) * (v - mean)); }) / rows.Length;
        if (all <= 0) return null;
        var gains = bySize.Zip(byValue, (s, v) => s - v).ToArray();
        var gain = gains.Average();
        var error = Math.Sqrt(gains.Sum(g => (g - gain) * (g - gain)) / gains.Length / gains.Length);
        return gain >= LeastGain * all && gain >= LeastErrors * error
            ? new NumberedCodeFinding("", 1 - byValue.Average() / all, 1 - bySize.Average() / all, distinct.Length)
            : null;
    }

    private static double[] Best(IEnumerable<double[]> errors) => errors.MinBy(e => e.Average())!;

    // The squared error of every row when it is told by the rows of its group in the other folds, and by `drawn` rows of the mean of all.
    private static double[] Errors(int[] group, int groups, double[][] targets, int[] folds, double drawn)
    {
        var errors = new double[group.Length];
        foreach (var y in targets)
        {
            var sums = new double[Folds + 1, groups];
            var counts = new double[Folds + 1, groups];
            var (foldSums, foldCounts) = (new double[Folds + 1], new double[Folds + 1]);
            for (int i = 0; i < group.Length; i++)
            {
                foreach (var f in (ReadOnlySpan<int>)[folds[i], Folds])
                {
                    sums[f, group[i]] += y[i];
                    counts[f, group[i]]++;
                    foldSums[f] += y[i];
                    foldCounts[f]++;
                }
            }
            for (int i = 0; i < group.Length; i++)
            {
                var (f, g) = (folds[i], group[i]);
                var mean = (foldSums[Folds] - foldSums[f]) / Math.Max(1, foldCounts[Folds] - foldCounts[f]);
                var told = (sums[Folds, g] - sums[f, g] + drawn * mean) / (counts[Folds, g] - counts[f, g] + drawn);
                errors[i] += (y[i] - told) * (y[i] - told);
            }
        }
        return errors;
    }

    private static bool RepeatsWithTheOthers(double[] values, double[][] others)
    {
        if (others.Length < FewestOthers) return false;
        var order = Enumerable.Range(0, values.Length).Where(i => !double.IsNaN(values[i])).OrderBy(i => values[i]).ToArray();
        long pairs = 0, same = 0;
        for (int i = 1; i < order.Length; i++)
        {
            if (values[order[i]] != values[order[i - 1]]) continue;
            pairs += others.Length;
            foreach (var other in others)
                if (other[order[i]] == other[order[i - 1]]) same++;
        }
        return pairs > 0 && same >= RepeatsWithOthers * pairs;
    }

    private static double Number(string cell)
        => double.TryParse(cell.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) && double.IsFinite(v) ? v : double.NaN;
}
