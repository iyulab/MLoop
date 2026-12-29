using System.Globalization;
using MLoop.Core.Data;

namespace MLoop.Core.Diagnostics;

/// <summary>Rows that come in tight sets: nearly the same in every column, and mostly alike in the label.</summary>
/// <param name="Share">Share of the rows looked at that are in such a set.</param>
/// <param name="GroupSize">Rows in the middle one of the sets, the row itself included.</param>
/// <param name="Rows">Rows of the table with a label.</param>
public sealed record NearRowsFinding(double Share, int GroupSize, long Rows);

/// <summary>
/// Whether many rows of a table are readings of the same thing though no column names it: eight measurements of one machine, a visit a day of one
/// patient. A random split puts some on each side, a model recognises the thing, and the held-out score is not one of things it has not seen.
/// <see cref="CopiedRowsCheck"/> sees only rows that are equal.
/// <para>
/// A sample of rows is compared with every row. The distances from a row to its nearest ones grow gradually in an ordinary table; from a
/// reading of a thing they are small up to the last other reading and then jump. A row counts when one distance among its nearest twenty is five times
/// the one before. A table is reported when a quarter of the rows count and the rows before the jump share the label far more than any two rows do. On 41
/// public tables one read above a quarter (0.33): mixtures measured at several ages, where the same mixture is the thing; keeping a mixture on
/// one side of the split raised a forest's error there from 5.0 to 6.1. The others read 0.19 or less. Readings that spread as wide as the things differ are not seen:
/// the voice recordings of 42 patients read nothing.
/// </para>
/// It only reports: nothing is removed and no promotion rule reads it.
/// </summary>
public static class NearRowsCheck
{
    /// <summary>Share of rows in a tight set at or above which a table is reported.</summary>
    public const double ShareThreshold = 0.25;

    /// <summary>How much of the label's own disagreement between two rows must be gone inside the sets.</summary>
    public const double AgreementThreshold = 0.5;

    /// <summary>Fewer rows than this are not judged.</summary>
    public const int MinRows = 100;

    /// <summary>Cells (rows × columns) past which a table is not judged: a sample of its rows would take the sets apart, and all of them take too long.</summary>
    public const int MaxCells = 4_000_000;

    private const int Sampled = 300;
    private const int Nearest = 20;
    private const double Jump = 5;

    /// <summary>
    /// The tight sets of rows in <paramref name="path"/>, or null when there are too few, or the table is too small, too large or cannot be read.
    /// <paramref name="skip"/> names columns the model does not read.
    /// </summary>
    public static NearRowsFinding? Find(string path, string label, string? task, IEnumerable<string>? skip = null)
    {
        if (!SingleColumnLabelCheck.Applies(task) || string.IsNullOrEmpty(label) || !File.Exists(path)) return null;
        try
        {
            return FindCore(path, label, Models.TaskTypes.Canonical(task!) == "regression", skip);
        }
        catch
        {
            return null; // an advisory; reading failures belong to the load that follows
        }
    }

    private static NearRowsFinding? FindCore(string path, string label, bool regression, IEnumerable<string>? skip)
    {
        string[]? header = null;
        int labelIndex = -1;
        int[] read = [];
        var rows = new List<string[]>();
        var target = new List<double>();
        var labels = new List<string>();
        foreach (var record in TableRows.ReadRecords(path, int.MaxValue, includeHeader: true))
        {
            if (header is null)
            {
                header = record;
                labelIndex = Array.FindIndex(header, h => h.Trim().Equals(label, StringComparison.OrdinalIgnoreCase));
                if (labelIndex < 0) return null;
                var skipped = new HashSet<string>(skip ?? [], StringComparer.OrdinalIgnoreCase);
                read = [.. Enumerable.Range(0, header.Length).Where(c => c != labelIndex
                    && !skipped.Contains(header[c].Trim()) && !CsvDataLoader.IsLikelyIndexColumn(header[c].Trim()))];
                if (read.Length == 0) return null;
                continue;
            }
            if (record.Length < header.Length || string.IsNullOrWhiteSpace(record[labelIndex])) continue;
            if (regression)
            {
                if (!double.TryParse(record[labelIndex].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) || !double.IsFinite(v)) continue;
                target.Add(v);
            }
            else labels.Add(record[labelIndex].Trim());
            rows.Add([.. read.Select(c => record[c].Trim())]);
            if ((long)rows.Count * read.Length > MaxCells) return null;
        }
        int n = rows.Count;
        if (n < MinRows) return null;

        var columns = Enumerable.Range(0, read.Length).Select(c => ColumnOf([.. rows.Select(r => r[c])])).OfType<Column>().ToArray();
        if (columns.Length == 0) return null;
        var classes = regression ? null : SingleColumnLabelCheck.Codes(labels);

        var rng = new Random(20261228);
        var sample = Enumerable.Range(0, n).ToArray();
        rng.Shuffle(sample);
        sample = sample[..Math.Min(Sampled, n)];

        var found = new (int Size, double Apart)[sample.Length];
        Parallel.For(0, sample.Length, s => found[s] = SetOf(sample[s], n, columns, (i, j) => Apart(i, j, classes, target)));

        var sets = found.Where(f => f.Size > 0).ToList();
        var share = (double)sets.Count / sample.Length;
        if (share < ShareThreshold) return null;

        double any = 0;
        const int pairs = 20_000;
        for (int p = 0; p < pairs; p++) any += Apart(rng.Next(n), rng.Next(n), classes, target);
        any /= pairs;
        if (any <= 0 || sets.Average(f => f.Apart) > any * (1 - AgreementThreshold)) return null;

        return new NearRowsFinding(share, sets.Select(f => f.Size).Order().ElementAt(sets.Count / 2), n);
    }

    /// <summary>How far two rows' labels are from each other: 0 or 1 of classes, the difference of numbers.</summary>
    private static double Apart(int i, int j, int[]? classes, List<double> target)
        => classes is null ? Math.Abs(target[i] - target[j]) : classes[i] == classes[j] ? 0 : 1;

    /// <summary>The size of the tight set row <paramref name="i"/> is in and how far its labels are from the row's; size 0 when it is in none.</summary>
    private static (int Size, double Apart) SetOf(int i, int n, Column[] columns, Func<int, int, double> apart)
    {
        // The nearest rows, nearest first; one more than the jumps looked for.
        var distance = new double[Nearest + 1];
        var row = new int[Nearest + 1];
        Array.Fill(distance, double.PositiveInfinity);
        for (int j = 0; j < n; j++)
        {
            if (j == i) continue;
            double d = 0;
            for (int c = 0; c < columns.Length && d < distance[Nearest]; c++) d += columns[c].SquaredDistance(i, j);
            if (d >= distance[Nearest]) continue;
            int at = Nearest;
            for (; at > 0 && distance[at - 1] > d; at--)
            {
                distance[at] = distance[at - 1];
                row[at] = row[at - 1];
            }
            distance[at] = d;
            row[at] = j;
        }
        // A row equal to another in every column says nothing of near ones: a table of few values has them by itself.
        if (distance[0] == 0) return (0, 0);

        int last = 0;
        double largest = 0;
        for (int k = 0; k < Nearest && double.IsFinite(distance[k + 1]); k++)
        {
            var ratio = Math.Sqrt(distance[k + 1] / distance[k]);
            if (ratio <= largest) continue;
            largest = ratio;
            last = k;
        }
        return largest < Jump ? (0, 0) : (last + 2, Enumerable.Range(0, last + 1).Average(k => apart(i, row[k])));
    }

    private sealed record Column(double[]? Numbers, int[]? Codes)
    {
        public double SquaredDistance(int i, int j)
        {
            if (Numbers is null) return Codes![i] == Codes[j] ? 0 : 1;
            var d = Numbers[i] - Numbers[j];
            return d * d;
        }
    }

    /// <summary>A column on the scale of its standard deviation, a missing number at the median; or its codes. Null for a column that puts no two rows nearer: constant, or text that differs on most rows.</summary>
    private static Column? ColumnOf(string[] cells)
    {
        var (_, numbers) = SingleColumnLabelCheck.LevelsOf(cells);
        if (numbers is null)
        {
            var codes = SingleColumnLabelCheck.Codes(cells);
            var different = codes.Max() + 1;
            return different < 2 || different * 2 > cells.Length ? null : new Column(null, codes);
        }
        var present = numbers.Where(v => !double.IsNaN(v)).Order().ToArray();
        var median = present[present.Length / 2];
        var filled = numbers.Select(v => double.IsNaN(v) ? median : v).ToArray();
        var mean = filled.Average();
        var deviation = Math.Sqrt(filled.Average(v => (v - mean) * (v - mean)));
        return deviation > 0 ? new Column([.. filled.Select(v => (v - mean) / deviation)], null) : null;
    }
}
