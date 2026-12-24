using System.Buffers;
using System.Text;
using MLoop.Core.Models;
using MLoop.Core.Prediction;

namespace MLoop.Core.Data;

/// <summary>
/// A table's cells as every reader of it should see them: without the white space around a value or a column name, and — for a file a
/// model answers or is scored on — as many in each row as the header names.
/// </summary>
/// <remarks>
/// Rows read as named values (<c>--json</c>, the server) lose that white space as they are read, while ML.NET's loader keeps it. So a file
/// of padded cells was answered one way and scored another (every category an unseen one), and a model trained on it never met its own
/// categories again. One step before both, at training as at scoring, makes them one reading.
/// <para>Names that only that white space tells apart stay apart (<see cref="HeaderLine"/>), and a line that starts with <c>//</c> is a note
/// wherever it stands, as it is to ML.NET's loader; such a value belongs in double quotes.</para>
/// <para>A question-answering table is left as it is: its answers are positions in the text.</para>
/// </remarks>
public static class PlainCells
{
    /// <summary>
    /// <paramref name="csvPath"/> without the white space around its cells and the lines of nothing else, each row with the header's number of cells: a cell that is not there is an
    /// empty one, and what stands after the last column is left out. The same path when there is nothing to change, else a temporary UTF-8 copy.
    /// <paramref name="uneven"/> says so when such a row lost or lacked a value, or a line was passed over as a note; empty cells at the end of a row are nothing to say.
    /// </summary>
    /// <exception cref="InvalidDataException">Most rows have more values than the header has names: which value is whose would be a guess.</exception>
    public static string Fitted(string csvPath, string? task, out string? uneven)
    {
        uneven = null;
        if (TaskTypes.Canonical(task) == "question-answering" || !File.Exists(csvPath))
            return csvPath;

        // One record a line, in UTF-8, as the steps after this one make it too.
        var (utf8, _) = EncodingDetector.ConvertToUtf8WithBom(csvPath);
        var flat = ScratchFiles.Advance(utf8, CsvDataLoader.FlattenMultiLineQuotedFields(utf8), csvPath);
        flat = ScratchFiles.Advance(flat, CsvDataLoader.FlattenMultiLineHeaders(flat), csvPath);

        var (width, named) = (0, 0);
        var changes = false;
        var (rows, longRows, unevenRows, firstLine, firstCells) = (0, 0, 0, 0, 0);
        var number = 0;
        var (notes, firstNote) = (0, 0);
        foreach (var line in File.ReadLines(flat, Encoding.UTF8))
        {
            number++;
            var (cells, padded) = Inspect(line);
            if (number == 1)
            {
                // One column is no table: a comma in its text is the text's.
                if (cells < 2)
                    break;
                width = cells;
                // A header may end in separators: there is no value to miss under a column without a name.
                named = Array.FindLastIndex(CsvFieldParser.ParseFields(line), name => !string.IsNullOrWhiteSpace(name)) + 1;
            }
            else if (!TableRows.IsRow(line, width))
            {
                changes |= line.Length > 0;
                continue;
            }
            else if (IsNote(line))
            {
                changes = true;
                if (notes++ == 0)
                    firstNote = number;
                continue;
            }
            else
                rows++;
            changes |= padded || CsvFieldParser.ReadsAsNote(line);
            if (cells == width)
                continue;
            changes = true;
            if (cells < width ? cells >= named : CsvFieldParser.ParseFields(line).Skip(width).All(string.IsNullOrWhiteSpace))
                continue;
            if (cells > width)
                longRows++;
            if (unevenRows++ == 0)
                (firstLine, firstCells) = (number, cells);
        }

        // Two slashes before most rows are the first column's values (//server/share), not notes.
        var slashed = notes > rows;
        if (slashed)
            (rows, notes) = (rows + notes, 0);

        if (longRows * 2 > rows)
        {
            if (flat != csvPath)
                ScratchFiles.Release(flat);
            throw new InvalidDataException($"{longRows} of the {rows} rows have more values than the header has names (line {firstLine} has {firstCells}, the header {width}), " +
                "so which value belongs to which column is not known. Name every column in the header, a column of row numbers too.");
        }

        var result = csvPath;
        if (changes)
        {
            result = ScratchFiles.New("mloop_cells_", ".csv");
            using var writer = new StreamWriter(result, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
            var first = true;
            foreach (var line in File.ReadLines(flat, Encoding.UTF8))
            {
                var (cells, padded) = Inspect(line);
                if (first)
                {
                    first = false;
                    writer.WriteLine(HeaderLine(line));
                    continue;
                }
                if (!TableRows.IsRow(line, width) || (!slashed && IsNote(line)))
                    continue;
                writer.WriteLine(!padded && cells == width && !CsvFieldParser.ReadsAsNote(line)
                    ? line
                    : CsvFieldParser.FormatLine(CsvFieldParser.ParseFields(line).Select(field => field.Trim())
                        .Take(width).Concat(Enumerable.Repeat("", Math.Max(0, width - cells)))));
            }
        }
        if (flat != csvPath)
            ScratchFiles.Release(flat);
        if (unevenRows > 0)
            uneven = $"{unevenRows} row(s) do not have the {width} cells the header names (line {firstLine} has {firstCells}): a cell that is not there is read as empty, " +
                     "and what stands after the last column is not read. Complete those rows; a value with a comma in it belongs in double quotes.";
        if (notes > 0)
        {
            var said = $"{notes} line(s) that start with // are read as notes, not as rows (the first is line {firstNote}). A first value that starts with // belongs in double quotes.";
            uneven = uneven is null ? said : $"{uneven} {said}";
        }
        return result;
    }

    private static readonly SearchValues<char> QuoteOrWhiteSpace = SearchValues.Create(
        [.. Enumerable.Range(0, char.MaxValue + 1).Select(c => (char)c).Where(c => c == '"' || char.IsWhiteSpace(c))]);

    private static bool IsNote(string line) => line.AsSpan().TrimStart() is ['/', '/', ..];

    /// <summary>
    /// The header without the white space around its names. Names that would be one name without it stay as they are written, in double quotes:
    /// beside <c>price</c>, <c>" price"</c> is another column, and a file with both is read by its <c>price</c>.
    /// </summary>
    private static string HeaderLine(string line)
    {
        var written = CsvFieldParser.ParseRawFields(line);
        var shared = written.GroupBy(name => CanonicalText.Nfc(name.Trim()), StringComparer.Ordinal)
            .Where(same => same.Distinct(StringComparer.Ordinal).Count() > 1).Select(same => same.Key).ToHashSet(StringComparer.Ordinal);
        return CsvFieldParser.FormatLine(written.Select(name => shared.Contains(CanonicalText.Nfc(name.Trim())) ? name : name.Trim()));
    }

    /// <summary>How many cells a line has (as <see cref="CsvFieldParser.ParseFields"/> splits it), and whether white space stands at an end of one.</summary>
    private static (int Cells, bool Padded) Inspect(string line)
    {
        // No quote and no white space: every comma is a separator, and nothing is padded.
        if (line.AsSpan().IndexOfAny(QuoteOrWhiteSpace) < 0)
            return (line.AsSpan().Count(',') + 1, false);

        var cells = 1;
        var padded = line.Length > 0 && (char.IsWhiteSpace(line[0]) || char.IsWhiteSpace(line[^1]));
        var inQuotes = false;
        var atStart = true;
        for (var i = 0; i < line.Length; i++)
        {
            var c = line[i];
            if (inQuotes)
            {
                if (c != '"')
                    continue;
                if (i + 1 < line.Length && line[i + 1] == '"')
                {
                    i++;
                    continue;
                }
                inQuotes = false;
                padded |= char.IsWhiteSpace(line[i - 1]);
            }
            else if (c == '"' && atStart)
            {
                inQuotes = true;
                atStart = false;
                padded |= i + 1 < line.Length && char.IsWhiteSpace(line[i + 1]);
            }
            else if (c == ',')
            {
                cells++;
                atStart = true;
                padded |= (i > 0 && char.IsWhiteSpace(line[i - 1])) || (i + 1 < line.Length && char.IsWhiteSpace(line[i + 1]));
            }
            else if (!char.IsWhiteSpace(c))
                atStart = false;
        }
        return (cells, padded);
    }
}
