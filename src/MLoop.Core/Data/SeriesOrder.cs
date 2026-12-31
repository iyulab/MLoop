using System.Globalization;
using CsvHelper;
using MLoop.Core.Prediction;

namespace MLoop.Core.Data;

/// <summary>
/// Whether the rows of a series are in the order of their times. A time-series model reads the values row by row and never sees the
/// date beside them, so a file sorted newest first, or with days left out, trains without a word — and its reported error, taken on
/// rows in the same order, may even look better.
/// </summary>
public static class SeriesOrder
{
    private const int DetectionRows = 200;

    /// <summary>What the dates of a file say about its order.</summary>
    /// <param name="Problem">Why the file cannot be read as a series: its rows go back in time. <c>null</c> when they do not.</param>
    /// <param name="Mend">What to do about <paramref name="Problem"/>.</param>
    /// <param name="Doubts">What may be wrong and may be meant: times that repeat, steps longer than the usual one.</param>
    public sealed record Finding(string? Problem, string? Mend, IReadOnlyList<string> Doubts)
    {
        /// <summary>Nothing to say: in order, or with no one column of dates to tell by.</summary>
        public static readonly Finding None = new(null, null, []);
    }

    private sealed record Reading(double[] At, bool Dates)
    {
        public int Back { get; } = Enumerable.Range(1, Math.Max(0, At.Length - 1)).Count(i => At[i] < At[i - 1]);
    }

    /// <summary>
    /// Reads the date columns of the CSV file at <paramref name="path"/> beside the series <paramref name="valueColumn"/>. A file with
    /// no such column, or with a cell in its one column that is no date, is taken to be in order, as nothing in it says otherwise. Of
    /// several, see <see cref="OfSeveral"/>.
    /// </summary>
    public static Finding Read(string path, string? valueColumn)
    {
        ArgumentNullException.ThrowIfNull(path);
        var sample = Records(path).Take(DetectionRows + 1).ToList();
        if (sample.Count < 3)
            return Finding.None;
        var header = sample[0];
        var dated = Enumerable.Range(0, header.Length)
            .Where(c => !string.Equals(header[c], valueColumn?.Trim(), StringComparison.OrdinalIgnoreCase)
                        && DateTimeDetector.IsDateTimeColumn(header[c], sample.Skip(1).Select(r => Cell(r, c))))
            .ToList();
        if (dated.Count == 0)
            return Finding.None;
        var cells = Records(path).Skip(1).Select(r => dated.ConvertAll(c => Cell(r, c))).ToList();
        return OfSeveral([.. dated.Select((c, i) => (header[c], (IReadOnlyList<string>)cells.ConvertAll(row => row[i])))]);
    }

    /// <summary>
    /// What several date columns say together. Which of them says when a row is from is not known, so rows are refused only when they go
    /// back in every one; where they go back in some, that is a doubt. A column of one date throughout tells no order and is left out.
    /// </summary>
    public static Finding OfSeveral(IReadOnlyList<(string Column, IReadOnlyList<string> Times)> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);
        if (columns is [var only])
            return Of(only.Column, only.Times);
        var read = columns.Where(c => c.Times.Distinct(StringComparer.Ordinal).Skip(1).Any())
            .Select(c => (c.Column, Finding: Of(c.Column, c.Times), IsRead: Understood(c.Times) is not null)).ToList();
        var back = read.Where(c => c.Finding.Problem is not null).ToList();
        var others = read.Where(c => c.Finding.Problem is null).ToList();

        if (back.Count == 0)
            return others is [var one] ? one.Finding : Finding.None;
        if (others.Count == 0)
            return back is [var single]
                ? single.Finding
                : new Finding(back[0].Finding.Problem, $"Sort the rows by the column that says when a row is from ({Names(back)}: the rows go back in each), "
                    + "earliest first. If the file holds several series one after another, keep one of them.", []);

        var unread = others.Where(c => !c.IsRead).ToList();
        var inOrder = others.Where(c => c.IsRead).ToList();
        var beside = inOrder.Count > 0 ? $"but not in {Names(inOrder)}" : $"and {Names(unread)} has cells that are no date";
        var doubt = $"The rows go back in time in {Names(back)}, {beside}. Rows are read as they stand in the file: "
            + $"if {Names(back)} says when a row is from, sort the rows by it, earliest first.";
        return new Finding(null, null, inOrder is [var time] ? [doubt, .. time.Finding.Doubts] : [doubt]);

        static string Names(IEnumerable<(string Column, Finding, bool)> of) => string.Join(" or ", of.Select(c => $"'{c.Column}'"));
    }

    /// <summary>What <paramref name="times"/>, the cells of <paramref name="column"/> in the order of the rows, say.</summary>
    public static Finding Of(string column, IReadOnlyList<string> times)
    {
        ArgumentNullException.ThrowIfNull(times);
        if (times.Count < 2 || Understood(times) is not { } reading)
            return Finding.None;
        var at = reading.At;
        var steps = Enumerable.Range(1, at.Length - 1).ToList();

        var back = steps.Where(i => at[i] < at[i - 1]).ToList();
        if (back.Count > 0 && !(reading.Dates && OnlyClocksSetBack(at, back)))
        {
            var which = back.Count == steps.Count
                ? $"its rows run from the latest to the earliest ('{times[0]}' to '{times[^1]}' in '{column}')"
                : $"in '{column}', data row {back[0] + 1} ('{times[back[0]]}') is earlier than the row before it ('{times[back[0] - 1]}')"
                  + (back.Count == 1 ? "" : $", and so are {back.Count - 1} more");
            return new Finding($"The series is not in the order of time: {which}. A time-series model reads the rows as they stand in the file.",
                $"Sort the rows by '{column}', earliest first. If the file holds several series one after another, keep one of them.", []);
        }

        var doubts = new List<string>();
        var repeated = steps.Where(i => at[i] == at[i - 1]).ToList();
        if (repeated.Count > 0)
            doubts.Add($"{repeated.Count} of {at.Length} rows have the same '{column}' as the row before (the first is data row {repeated[0] + 1}, '{times[repeated[0]]}'). "
                + "Every row is read as the next step of one series: if the file holds several series or repeats a row, keep one row for each time. "
                + "If another column holds the finer time, the rows are read in their order.");

        if (reading.Dates)
        {
            var forward = steps.Where(i => at[i] > at[i - 1]).ToList();
            var lengths = forward.Select(i => at[i] - at[i - 1]).Order().ToList();
            var usual = lengths.Count == 0 ? 0 : lengths[lengths.Count / 2];
            var worked = usual == TimeSpan.TicksPerDay ? at.Select(t => new DateTime((long)t).DayOfWeek).ToHashSet() : null;
            var longer = forward.Where(i => at[i] - at[i - 1] > 1.5 * usual && !(worked is not null && OverDaysOff(at[i - 1], at[i], worked))).ToList();
            if (longer.Count > 0)
                doubts.Add($"The times in '{column}' are not evenly spaced: {longer.Count} of {forward.Count} steps are longer than the usual {Length(usual)} "
                    + $"(the first is from '{times[longer[0] - 1]}' to '{times[longer[0]]}'). Rows are read one step each, so the time left out is closed up. "
                    + "Where points are missing, add their rows with a value.");
        }
        return new Finding(null, null, doubts);
    }

    /// <summary>
    /// The cells as places in time, or <c>null</c> when some are none. A date written with the day or the month first is read the way that
    /// puts the rows in order: nothing in "03/04/2025" says which it is, and a file in order must not be refused for the guess.
    /// </summary>
    private static Reading? Understood(IReadOnlyList<string> times)
    {
        if (Values(times, c => double.TryParse(c, NumberStyles.Float, CultureInfo.InvariantCulture, out var n) && double.IsFinite(n) ? n : null) is { } numbers)
            return new Reading(numbers, Dates: false);
        return new[] { Values(times, Date), Values(times, DayFirst) }
            .OfType<double[]>()
            .Select(at => new Reading(at, Dates: true))
            .MinBy(r => r.Back);
    }

    private const DateTimeStyles AsWritten = DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal | DateTimeStyles.NoCurrentDateDefault;

    private static readonly string[] DayFirstFormats =
        [.. from separator in new[] { "/", "-", "." } from time in new[] { "", " H:m", " H:m:s" } select $"d'{separator}'M'{separator}'yyyy{time}"];

    // A time of day alone has no place in time: it starts again every midnight.
    private static double? Date(string cell)
        => DateTime.TryParse(cell, CultureInfo.InvariantCulture, AsWritten, out var date) && date.Year > 1 ? date.Ticks : null;

    private static double? DayFirst(string cell)
        => DateTime.TryParseExact(cell, DayFirstFormats, CultureInfo.InvariantCulture, AsWritten, out var date) ? date.Ticks : null;

    private static double[]? Values(IReadOnlyList<string> cells, Func<string, double?> read)
    {
        var values = new double[cells.Count];
        for (var i = 0; i < values.Length; i++)
        {
            if (read(cells[i]) is not { } value)
                return null;
            values[i] = value;
        }
        return values;
    }

    /// <summary>Whether the rows go back only as a local clock does at the end of summer time: an hour at most, once a year.</summary>
    private static bool OnlyClocksSetBack(double[] at, List<int> back)
        => back.All(i => at[i - 1] - at[i] <= TimeSpan.TicksPerHour)
           && back.Zip(back.Skip(1), (a, b) => at[b] - at[a]).All(apart => apart > 300.0 * TimeSpan.TicksPerDay);

    /// <summary>Whether a longer step of daily data leaves out only days of the week the series never has, as business days do.</summary>
    private static bool OverDaysOff(double from, double to, HashSet<DayOfWeek> worked)
    {
        for (var day = new DateTime((long)from).Date.AddDays(1); day < new DateTime((long)to).Date; day = day.AddDays(1))
            if (worked.Contains(day.DayOfWeek))
                return false;
        return true;
    }

    private static string Length(double ticks)
    {
        var span = TimeSpan.FromTicks((long)ticks);
        var (count, unit) = span.TotalDays >= 1 ? (span.TotalDays, "day") : span.TotalHours >= 1 ? (span.TotalHours, "hour")
            : span.TotalMinutes >= 1 ? (span.TotalMinutes, "minute") : (span.TotalSeconds, "second");
        return $"{count.ToString("0.##", CultureInfo.InvariantCulture)} {unit}{(count == 1 ? "" : "s")}";
    }

    private static string Cell(string[] record, int column) => column < record.Length ? record[column].Trim() : "";

    private static IEnumerable<string[]> Records(string path)
    {
        using var reader = EncodingDetector.OpenReader(path);
        using var csv = CsvReader.Create(reader, CsvDialect.Reader(hasHeader: false, trim: true));
        while (csv.Read())
            yield return CsvDialect.Record(csv);
    }
}
