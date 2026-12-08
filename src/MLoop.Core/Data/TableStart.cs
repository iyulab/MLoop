using System.Text;
using System.Text.RegularExpressions;
using MLoop.Core.Training;

namespace MLoop.Core.Data;

/// <summary>
/// Where the table of a delimited text file starts. Exports write lines above the header: the separator line a spreadsheet program reads
/// (<c>sep=;</c>), comments (<c># made by …</c>, <c>// …</c>), blank lines. ML.NET's loader skips some of them and a reader of the first line takes them for the
/// header, so one file was a table to one command and had "no such column" for the next.
/// </summary>
public static partial class TableStart
{
    // The lines above a header are a few. A file whose first lines are all comments is not looked through for one.
    private const int MostLines = 100;

    // Rows looked at to tell a header from a row.
    private const int MostRows = 20;

    /// <summary>How many lines of <paramref name="path"/> stand above its header; 0 for nearly every file, and for a file of one column, where a line is a value.</summary>
    public static int LinesAbove(string path)
    {
        var above = new List<string>();
        string? header = null;
        var under = new List<string>();
        using (var reader = EncodingDetector.OpenReader(path))
        {
            while (above.Count < MostLines && reader.ReadLine() is { } line)
            {
                if (!IsNote(line))
                {
                    header = line;
                    break;
                }
                above.Add(line);
            }
            while (above.Count > 0 && header is not null && under.Count < MostRows && reader.ReadLine() is { } row)
                under.Add(row);
        }
        if (above.Count == 0 || header is null)
            return 0;

        var separator = above.Select(SeparatorOf).FirstOrDefault(s => s is not null)
            ?? new[] { ',', ';', '\t', '|' }.MaxBy(s => Cells(header, s));
        var width = Cells(header, separator);
        if (width < 2)
            return 0;
        // "#,name,price" is the header when the line under it is a row; "# months,USD,count" above a header is a note as wide as the table.
        return above[^1].TrimStart() is ['#', ..] or ['/', ..] && Cells(above[^1], separator) == width && IsRowLike(header, under, separator)
            ? above.Count - 1
            : above.Count;
    }

    /// <summary>Whether <paramref name="line"/> is a row like those under it: a number, or nothing, wherever they have numbers. A header has names there.</summary>
    private static bool IsRowLike(string line, List<string> rows, char separator)
    {
        var cells = Split(line, separator);
        var numeric = Enumerable.Range(0, cells.Length)
            .Where(i => rows.Select(row => Split(row, separator)).Any(row => i < row.Length && row[i].Length > 0 && NumericLabelCheck.ReadsAsNumberOrMissing(row[i])))
            .ToList();
        return numeric.Count > 0
            ? numeric.All(i => NumericLabelCheck.ReadsAsNumberOrMissing(cells[i]))
            : cells.Any(cell => NumericLabelCheck.ReadsAsNumberOrMissing(cell));
    }

    private static string[] Split(string line, char separator)
        => [.. line.Split(separator).Select(cell => cell.Trim().Trim('"').Trim())];

    /// <summary><paramref name="path"/> from its header on: the same path when nothing stands above it, else a temporary UTF-8 copy.</summary>
    public static string FromHeader(string path)
    {
        var above = LinesAbove(path);
        if (above == 0)
            return path;
        var copy = ScratchFiles.New("mloop_start_", Path.GetExtension(path));
        using var reader = EncodingDetector.OpenReader(path);
        using var writer = new StreamWriter(copy, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        for (var i = 0; i < above; i++)
            reader.ReadLine();
        var buffer = new char[1 << 16];
        int read;
        while ((read = reader.Read(buffer, 0, buffer.Length)) > 0)
            writer.Write(buffer, 0, read);
        return copy;
    }

    private static bool IsNote(string line)
    {
        var text = line.Trim();
        return text.Length == 0 || text[0] == '#' || text.StartsWith("//", StringComparison.Ordinal) || SeparatorLine().IsMatch(line);
    }

    private static char? SeparatorOf(string line) => SeparatorLine().Match(line) is { Success: true } match ? match.Groups[1].Value[0] : null;

    private static int Cells(string line, char separator)
    {
        var cells = 1;
        var inQuotes = false;
        foreach (var c in line)
        {
            if (c == '"')
                inQuotes = !inQuotes;
            else if (c == separator && !inQuotes)
                cells++;
        }
        return cells;
    }

    // Saved again by a spreadsheet program the line may be quoted, or filled up with separators to the table's width.
    [GeneratedRegex("^\\s*\"?sep=([,;|\\t])\"?[,;|\\t\\s]*$", RegexOptions.IgnoreCase)]
    private static partial Regex SeparatorLine();
}
