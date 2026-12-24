using System.Globalization;
using CsvHelper;

namespace MLoop.Core.Data;

/// <summary>
/// Which lines of a delimited file are rows. Training and sampling read a file through a loader that skips a blank line, so a
/// report that counted one would state more rows than anything reads, with a row of missing values to go with each. A file of
/// one column is the exception: a blank line there is a record of one empty value - a gap in a series - the way the series
/// commands read it. Every place that counts the lines of a table asks here; two loops that each decided had disagreed (a
/// table with two blank lines after three rows was 5 rows in <c>info</c>, 3 in <c>sample</c>).
/// </summary>
public static class TableRows
{
    /// <summary>Whether <paramref name="line"/>, a line after the header of a file of <paramref name="columnCount"/> columns, is a row.</summary>
    public static bool IsRow(string line, int columnCount)
    {
        ArgumentNullException.ThrowIfNull(line);
        return columnCount == 1 || !string.IsNullOrWhiteSpace(line);
    }

    /// <summary>
    /// The first <paramref name="maxRecords"/> records after the header (the header too, first, when <paramref name="includeHeader"/>), read as CSV: a quoted field that holds line breaks is one record
    /// (the fields of its second line are not a row of their own), a blank line is none. For a check that reads a sample of a table's values
    /// from the file as the user wrote it, where <see cref="IsRow"/> over lines would see the pieces of such a field as rows.
    /// </summary>
    public static IEnumerable<string[]> ReadRecords(string path, int maxRecords = int.MaxValue, bool includeHeader = false)
    {
        ArgumentNullException.ThrowIfNull(path);
        using var reader = new StreamReader(path, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        using var csv = CsvReader.Create(reader, CsvDialect.Reader(hasHeader: false, trim: true));
        if (!csv.Read())
            yield break; // no header
        if (includeHeader)
            yield return CsvDialect.Record(csv);
        for (var taken = 0; taken < maxRecords && csv.Read(); taken++)
            yield return CsvDialect.Record(csv);
    }

    /// <summary>
    /// The header and at most <paramref name="capacity"/> of its records, each equally likely to be among them (reservoir sampling, the same
    /// ones for the same <paramref name="seed"/>). A record shorter than the header is not counted. The capacity is asked for once the
    /// header is read. Only the records taken are made into strings, so a long table costs little more than reading it.
    /// </summary>
    public static (string[]? Header, List<string[]> Records) Sample(string path, Func<string[], int> capacity, int seed)
    {
        ArgumentNullException.ThrowIfNull(path);
        ArgumentNullException.ThrowIfNull(capacity);
        var records = new List<string[]>();
        using var reader = new StreamReader(path, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        using var csv = CsvReader.Create(reader, CsvDialect.Reader(hasHeader: false, trim: true));
        if (!csv.Read())
            return (null, records);

        var header = CsvDialect.Record(csv);
        var most = capacity(header);
        var random = new Random(seed);
        var seen = 0;
        while (csv.Read())
        {
            if (csv.FieldCount < header.Length)
                continue;
            seen++;
            if (records.Count < most)
                records.Add(CsvDialect.Record(csv));
            else if (random.Next(seen) is var at && at < most)
                records[at] = CsvDialect.Record(csv);
        }
        return (header, records);
    }

    /// <summary>
    /// The records of a table file, counted by reading it as CSV: a quoted field that holds line breaks is one record, a blank line
    /// is none. Where the lines are not yet folded (<see cref="IsRow"/> sees lines), a count of lines is more than the table holds.
    /// </summary>
    public static async Task<int> CountAsync(string path, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(path);
        var count = 0;
        await foreach (var _ in new CsvHelperImpl().ReadRowsAsync(path, cancellationToken: cancellationToken).ConfigureAwait(false))
            count++;
        return count;
    }
}
