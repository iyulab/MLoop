namespace MLoop.Core.Prediction;

/// <summary>
/// RFC 4180 compliant CSV field parser.
/// Handles commas inside quoted fields correctly.
/// </summary>
public static class CsvFieldParser
{
    /// <summary>
    /// The values of a CSV line, split and unquoted as <see cref="CsvCells"/> reads it (RFC 4180, a quote inside an unquoted field being text).
    /// A pass over many lines that does not need every value as a string uses <see cref="CsvCells"/> itself.
    /// </summary>
    public static string[] ParseFields(string line)
    {
        var cells = Cells(line);
        var fields = new string[cells.Count];
        for (var i = 0; i < fields.Length; i++)
            fields[i] = cells[i].ToString();
        return fields;
    }

    /// <summary>The fields of <paramref name="line"/> as <see cref="ParseFields"/> splits them, each with the white space outside its quotes.</summary>
    internal static string[] ParseRawFields(string line)
    {
        var cells = Cells(line);
        var fields = new string[cells.Count];
        for (var i = 0; i < fields.Length; i++)
            fields[i] = (cells.Raw(i).Trim() is ['"', .., '"'] ? cells[i] : cells.Raw(i)).ToString();
        return fields;
    }

    [ThreadStatic]
    private static CsvCells? _cells;

    private static CsvCells Cells(string line) => (_cells ??= new CsvCells()).Read(line);

    /// <summary>
    /// Formats fields into a RFC 4180 compliant CSV line.
    /// Fields containing commas, quotes, newlines or white space at an end are quoted, and a first field the loader would take for the start of a note (<see cref="ReadsAsNote"/>).
    /// </summary>
    public static string FormatLine(IEnumerable<string> fields)
    {
        var line = string.Join(",", fields.Select(Quote));
        if (!ReadsAsNote(line))
            return line;
        var end = line.IndexOf(',') is >= 0 and var comma ? comma : line.Length;
        return $"\"{line[..end]}\"{line[end..]}";
    }

    /// <summary>Whether ML.NET's loader passes over <paramref name="line"/> as a note: the header <c>#,name,price</c> and the row <c>#12,pen,3</c> too, unless their first cell is in quotes.</summary>
    public static bool ReadsAsNote(string line) => line is ['#', ..] or ['/', '/', ..];

    /// <summary>
    /// One field as RFC 4180 writes it: quoted, with its quotes doubled, when it holds a comma, a quote or a
    /// line break, or starts or ends with white space (read without the quotes, that is lost); as it is otherwise. The one rule every CSV writer in MLoop uses — copies of it disagreed
    /// on line breaks, and a field holding one split its row in two.
    /// </summary>
    public static string Quote(string field)
    {
        if (field.Contains(',') || field.Contains('"') || field.Contains('\n') || field.Contains('\r')
            || (field.Length > 0 && (char.IsWhiteSpace(field[0]) || char.IsWhiteSpace(field[^1]))))
        {
            return "\"" + field.Replace("\"", "\"\"") + "\"";
        }
        return field;
    }
}
