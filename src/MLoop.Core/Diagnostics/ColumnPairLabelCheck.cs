using System.Globalization;
using MLoop.Core.Data;

namespace MLoop.Core.Diagnostics;

/// <summary>Two numeric columns that together reproduce the label where neither does alone.</summary>
/// <param name="First">The first column, as the file writes it.</param>
/// <param name="Second">The second column.</param>
/// <param name="Operation">What of the two follows the label: <c>-</c>, <c>/</c>, <c>+</c> or <c>*</c>.</param>
/// <param name="Score">Classification: how often it names the label (leave-one-out). Regression: share of the label's variance it explains.</param>
/// <param name="Alone">The same of the better of the two columns by itself.</param>
/// <param name="IsRegression">Which of the two readings the numbers carry.</param>
public sealed record ColumnPairFinding(string First, string Second, char Operation, double Score, double Alone, bool IsRegression);

/// <summary>
/// Whether one step of arithmetic on two columns nearly is the label: a reading before and after the outcome, a paid and an owed amount, a price and a
/// quantity. Each column passes <see cref="SingleColumnLabelCheck"/>, a tree finds the pair, and the score is of a model that has the answer in its input.
/// <para>
/// The measures and the thresholds are those of the single-column check. The two together must also leave no more than half of what the better one leaves
/// unexplained, so that a strong column beside any other is not reported as a pair. A class is looked for in differences and ratios,
/// a number in sums and products as well. It only reports: nothing is excluded and no promotion rule reads it.
/// </para>
/// </summary>
public static class ColumnPairLabelCheck
{
    /// <summary>Numeric columns past which the pairs are not looked at: a hundred make 4,950.</summary>
    public const int MaxColumns = 100;

    /// <summary>Rows each pair is first read on; the ones that come near the threshold are then read on all the rows kept.</summary>
    private const int ScreenRows = 1_000;

    private const int MaxRows = 20_000;
    private const double ScreenSlack = 0.10;

    /// <summary>
    /// The pair of <paramref name="path"/>'s columns that is closest to <paramref name="label"/>, or null when none passes the threshold, or the file cannot be
    /// read. <paramref name="skip"/> names columns that are not features, and the ones reported by themselves already.
    /// </summary>
    public static ColumnPairFinding? Find(string path, string label, string? task, IEnumerable<string>? skip = null)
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

    private static ColumnPairFinding? FindCore(string path, string label, bool regression, IEnumerable<string>? skip)
    {
        string[]? header = null;
        int labelIndex = -1, seen = 0, cap = MaxRows;
        var rows = new List<string[]>();
        var rng = new Random(20261228);
        foreach (var record in TableRows.ReadRecords(path, int.MaxValue, includeHeader: true))
        {
            if (header is null)
            {
                header = record;
                labelIndex = Array.FindIndex(header, h => h.Trim().Equals(label, StringComparison.OrdinalIgnoreCase));
                if (labelIndex < 0) return null;
                cap = Math.Min(MaxRows, SingleColumnLabelCheck.RowCap(header.Length));
                continue;
            }
            if (record.Length < header.Length || string.IsNullOrWhiteSpace(record[labelIndex])
                || (regression && double.IsNaN(Number(record[labelIndex])))) continue;
            seen++;
            if (rows.Count < cap) rows.Add(record);
            else if (rng.Next(seen) is var j && j < cap) rows[j] = record;
        }
        if (header is null || rows.Count < SingleColumnLabelCheck.MinRows) return null;

        // The first rows of the list are the screen: a file sorted by its label would otherwise show the screen one class.
        for (int i = rows.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (rows[i], rows[j]) = (rows[j], rows[i]);
        }

        var target = regression ? rows.Select(r => Number(r[labelIndex])).ToArray() : null;
        var classes = regression ? null : SingleColumnLabelCheck.Codes(rows.Select(r => r[labelIndex].Trim()));
        if (regression ? target!.Distinct().Take(2).Count() < 2 : classes!.Max() < 1) return null;

        var skipSet = new HashSet<string>(skip ?? [], StringComparer.OrdinalIgnoreCase) { label };
        var columns = new List<(string Name, double[] Values)>();
        for (int c = 0; c < header.Length; c++)
        {
            var name = header[c].Trim();
            if (name.Length == 0 || skipSet.Contains(name) || CsvDataLoader.IsLikelyIndexColumn(name)) continue;
            var (_, numeric) = SingleColumnLabelCheck.LevelsOf([.. rows.Select(r => r[c].Trim())]);
            if (numeric is null || numeric.Where(v => !double.IsNaN(v)).Distinct().Take(3).Count() < 3) continue;
            columns.Add((name, numeric));
            if (columns.Count > MaxColumns) return null;
        }

        double threshold = regression ? SingleColumnLabelCheck.RegressionThreshold : SingleColumnLabelCheck.ClassificationThreshold;
        int screen = Math.Min(ScreenRows, rows.Count);
        ColumnPairFinding? best = null;
        double strongest = 0;
        for (int a = 0; a < columns.Count; a++)
        {
            for (int b = a + 1; b < columns.Count; b++)
            {
                foreach (var operation in regression ? "-/+*" : "-/")
                {
                    if (rows.Count > screen
                        && Closeness(Combine(columns[a].Values, columns[b].Values, operation, screen), target, classes).Reduction < threshold - ScreenSlack) continue;
                    var (score, reduction) = Closeness(Combine(columns[a].Values, columns[b].Values, operation, rows.Count), target, classes);
                    if (reduction < threshold || reduction <= strongest) continue;
                    var first = Closeness(columns[a].Values, target, classes);
                    var second = Closeness(columns[b].Values, target, classes);
                    var alone = first.Reduction >= second.Reduction ? first : second;
                    if (1 - reduction > (1 - alone.Reduction) / 2) continue;
                    strongest = reduction;
                    best = new ColumnPairFinding(columns[a].Name, columns[b].Name, operation, score, alone.Score, regression);
                }
            }
        }
        return best;
    }

    private static double Number(string cell)
        => double.TryParse(cell.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) && double.IsFinite(v) ? v : double.NaN;

    private static double[] Combine(double[] a, double[] b, char operation, int rows)
    {
        var values = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            var v = operation switch
            {
                '-' => a[i] - b[i],
                '/' => a[i] / b[i],
                '+' => a[i] + b[i],
                _ => a[i] * b[i],
            };
            values[i] = double.IsFinite(v) ? v : double.NaN;
        }
        return values;
    }

    /// <summary>The single-column measure of these values over the first rows of the label: the score a person reads, and the share of the errors or of the variance removed.</summary>
    private static (double Score, double Reduction) Closeness(double[] values, double[]? target, int[]? classes)
    {
        var levels = SingleColumnLabelCheck.CutAtDeciles(values)
            ?? SingleColumnLabelCheck.Codes(values.Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
        if (classes is not null)
        {
            var (accuracy, _, lambda) = SingleColumnLabelCheck.LeaveOneOutReduction(levels, classes.Length == values.Length ? classes : classes[..values.Length]);
            return (accuracy, lambda);
        }
        var y = target!.Length == values.Length ? target : target[..values.Length];
        var r2 = Math.Max(SingleColumnLabelCheck.AdjustedCorrelationRatio(levels, y), SingleColumnLabelCheck.SquaredRankCorrelation(values, y));
        return (r2, r2);
    }
}
