using System.Globalization;
using System.Text;
using FilePrepper.Pipeline;
using FilePrepper.Utils;
using MLoop.Core.Data;
using MLoop.Core.Prediction;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Preprocessing;

/// <summary>A date column and the steps that turn it into its parts.</summary>
/// <param name="Column">The column as the file names it.</param>
/// <param name="Parts">The columns made of it.</param>
/// <param name="Format">The form its dates are written in when it is one the general reader does not take (<c>d/M/yyyy</c>), or null.</param>
/// <param name="EitherWay">Whether every cell can be read with the day first as well as with the month first, which it is read with.</param>
/// <param name="Steps">The <c>prep</c> steps that make the parts, as a user could declare them.</param>
public sealed record DatePartsPlan(string Column, IReadOnlyList<string> Parts, string? Format, bool EitherWay, IReadOnlyList<PrepStep> Steps);

/// <summary>
/// Reads a date column by its parts — year, month, day, day of the week and of the year, hour, minute — when nothing is declared about it. A trainer cannot
/// read a date: its text is a category no later row has, so the column was left out, and with it the hour of the day and the season.
/// The steps are the ones a user would declare (<c>extract-date</c>), recorded with the model, so the rows scored later are read the same way.
/// </summary>
/// <remarks>
/// The date as one number (days since a fixed day) is not made: it helps on rows drawn from the same days, and misleads on later ones.
/// The week and the quarter are left to the day of the year and the month, which hold them.
/// </remarks>
public static class DateParts
{
    private static readonly string[] Parts = ["Year", "Month", "Day", "Hour", "Minute", "DayOfWeek", "DayOfYear"];

    /// <summary>Cells read as a date for the column to be one, as a share of those that are not empty.</summary>
    private const double LeastRead = 0.8;

    private const int ChunkRows = 20_000;

    /// <summary>
    /// What to make of the date columns of <paramref name="path"/>, a table with one record a line. A column in <paramref name="skip"/>, one whose parts the
    /// table has already, and one whose cells are not dates are left as they are. A part that is the same in every row is not made.
    /// </summary>
    public static IReadOnlyList<DatePartsPlan> Find(string path, IEnumerable<string> skip)
    {
        ArgumentNullException.ThrowIfNull(path);
        ArgumentNullException.ThrowIfNull(skip);
        var left = skip.Select(s => s.Trim()).ToHashSet(StringComparer.OrdinalIgnoreCase);
        using var lines = File.ReadLines(path, Encoding.UTF8).GetEnumerator();
        if (!lines.MoveNext())
            return [];
        var header = CsvFieldParser.ParseFields(lines.Current);
        var names = header.Select(h => h.Trim()).ToList();
        var taken = names.ToHashSet(StringComparer.OrdinalIgnoreCase);

        // The sample every other reader of dates judges by (CsvDataLoader.RemoveDateTimeColumns).
        var sample = File.ReadLines(path, Encoding.UTF8).Skip(1).Take(10).Select(CsvFieldParser.ParseFields).ToList();
        var dated = Enumerable.Range(0, names.Count)
            .Where(c => !left.Contains(names[c]) && !Parts.Any(p => taken.Contains($"{names[c]}_{p}"))
                && DateTimeDetector.IsDateTimeColumn(names[c], [.. sample.Where(r => c < r.Length).Select(r => r[c]).Where(v => !string.IsNullOrWhiteSpace(v))]))
            .ToList();
        if (dated.Count == 0)
            return [];

        var cells = dated.ConvertAll(_ => new Dictionary<string, int>(StringComparer.Ordinal));
        while (lines.MoveNext())
        {
            var row = CsvFieldParser.ParseFields(lines.Current);
            for (var i = 0; i < dated.Count; i++)
                if (dated[i] < row.Length && !string.IsNullOrWhiteSpace(row[dated[i]]))
                    cells[i][row[dated[i]].Trim()] = cells[i].GetValueOrDefault(row[dated[i]].Trim()) + 1;
        }
        return [.. dated.Select((c, i) => Plan(names[c], cells[i])).OfType<DatePartsPlan>()];
    }

    private static DatePartsPlan? Plan(string column, Dictionary<string, int> cells)
    {
        long rows = cells.Values.Sum(n => (long)n);
        long Reads(Func<string, bool> read) => cells.Where(c => read(c.Key)).Sum(c => (long)c.Value);
        var asWritten = Reads(c => DateText.TryParse(c, out _));
        var (format, inFormat) = DateTimeDetector.OtherFormats.Select(f => (Format: f, Rows: Reads(c => DateText.TryParseExact(c, f, out _)))).MaxBy(f => f.Rows);
        // Written with slashes, a 13th month says the day comes first; a table of days up to the 12th does not say, and is read month first.
        var usesFormat = inFormat > asWritten;
        if (rows == 0 || Math.Max(asWritten, inFormat) < LeastRead * rows)
            return null;

        var steps = new List<PrepStep>();
        if (usesFormat)
            steps.Add(new PrepStep { Type = "parse-datetime", Column = column, Format = format });
        var made = Made(column, cells.Keys, [.. steps, Extract(column, Parts)]);
        // By rows, not by values: a part is worth a column when two rows differ in it.
        var varying = Parts.Where(p => made.Values.Select(v => v[Array.IndexOf(Parts, p)]).Where(v => v.Length > 0).Distinct(StringComparer.Ordinal).Skip(1).Any()).ToList();
        if (varying.Count == 0)
            return null;
        steps.Add(Extract(column, varying));
        return new DatePartsPlan(column, [.. varying.Select(p => $"{column}_{p}")], usesFormat ? format.Replace("'", "", StringComparison.Ordinal) : null,
            EitherWay: !usesFormat && inFormat == rows && varying.Any(p => p is not ("Hour" or "Minute")), steps);
    }

    private static PrepStep Extract(string column, IEnumerable<string> parts)
        => new() { Type = "extract-date", Column = column, Features = [.. parts.Select(p => p.ToLowerInvariant())], RemoveOriginal = true };

    /// <summary>The parts <paramref name="steps"/> make of each of <paramref name="cells"/>, by the steps themselves: the rows scored later go through the same.</summary>
    private static Dictionary<string, string[]> Made(string column, IEnumerable<string> cells, IReadOnlyList<PrepStep> steps)
    {
        var distinct = cells.ToList();
        var pipeline = DataPipeline.FromData(distinct.Select(c => new Dictionary<string, string>(StringComparer.Ordinal) { [column] = c }));
        foreach (var step in steps)
            pipeline = DataPipelineExecutor.Apply(pipeline, step);
        var columns = DataPipelineExecutor.DateParts(steps[^1]).Select(p => pipeline.GetColumn($"{column}_{p}").ToList()).ToList();
        return distinct.Select((cell, i) => (cell, parts: columns.ConvertAll(c => c[i] ?? "").ToArray())).ToDictionary(c => c.cell, c => c.parts, StringComparer.Ordinal);
    }

    /// <summary>
    /// <paramref name="path"/> with each date column of <paramref name="plans"/> replaced by its parts: a new file, written a chunk of rows at a time.
    /// </summary>
    public static string Apply(string path, IReadOnlyList<DatePartsPlan> plans)
    {
        ArgumentNullException.ThrowIfNull(path);
        ArgumentNullException.ThrowIfNull(plans);
        var target = ScratchFiles.New("mloop_dates_", ".csv");
        using var writer = new StreamWriter(target, false, new UTF8Encoding(true));
        int[] at = [];
        int[] kept = [];
        var isHeader = true;
        foreach (var chunk in File.ReadLines(path, Encoding.UTF8).Chunk(ChunkRows))
        {
            var rows = chunk.Select(CsvFieldParser.ParseFields).ToList();
            if (isHeader)
            {
                var names = rows[0].Select(h => h.Trim()).ToList();
                at = [.. plans.Select(p => names.FindIndex(n => n.Equals(p.Column, StringComparison.OrdinalIgnoreCase)))];
                kept = [.. Enumerable.Range(0, names.Count).Except(at)];
                writer.WriteLine(CsvFieldParser.FormatLine(kept.Select(c => rows[0][c]).Concat(plans.SelectMany(p => p.Parts))));
                rows.RemoveAt(0);
                isHeader = false;
            }
            var made = plans.Select((p, i) => Made(p.Column, rows.Select(r => Cell(r, at[i])).Distinct(StringComparer.Ordinal), p.Steps)).ToList();
            foreach (var row in rows)
                // A line that is no row (blank) stays one.
                writer.WriteLine(row.Length <= 1 && kept.Length + at.Length > 1
                    ? ""
                    : CsvFieldParser.FormatLine(kept.Where(c => c < row.Length).Select(c => row[c]).Concat(plans.SelectMany((_, i) => made[i][Cell(row, at[i])]))));
        }
        return target;

        static string Cell(string[] row, int column) => column >= 0 && column < row.Length ? row[column].Trim() : "";
    }
}
