namespace MLoop.Core.Prediction;

/// <summary>
/// The cells of one CSV line at a time, each read where it stands in the line: the same cells as <see cref="CsvFieldParser.ParseFields"/>
/// gives, without a string for every one. For a pass over a whole table that looks at a few columns, or only asks whether a cell is empty
/// or a number - on a table of a million rows and dozens of columns, making those strings is most of what such a pass costs.
/// </summary>
/// <remarks>One instance is used for all the lines of a file; a cell is good until the next <see cref="Read"/>.</remarks>
public sealed class CsvCells
{
    // Where each cell ends: the position of the separator after it, and the length of the line for the last one.
    private int[] _ends = new int[32];
    private string _line = "";

    /// <summary>How many cells the line has.</summary>
    public int Count { get; private set; }

    /// <summary>The value of a cell, without the white space around it and without its quotes.</summary>
    public ReadOnlySpan<char> this[int index]
    {
        get
        {
            var cell = Raw(index).Trim();
            if (cell is not ['"', .., '"'])
                return cell;
            cell = cell[1..^1];
            return cell.Contains("\"\"", StringComparison.Ordinal) ? cell.ToString().Replace("\"\"", "\"") : cell;
        }
    }

    /// <summary>A cell as the line writes it: its quotes and the white space around it included.</summary>
    internal ReadOnlySpan<char> Raw(int index)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Count);
        var start = index == 0 ? 0 : _ends[index - 1] + 1;
        return _line.AsSpan(start, _ends[index] - start);
    }

    /// <summary>
    /// Splits <paramref name="line"/>. A quote opens a quoted field only where a field starts (white space in front of it is skipped); a
    /// quote anywhere else in a field is part of its text, as CsvHelper and ML.NET's TextLoader read it.
    /// Toggling on every quote took <c>12" pipe,11,1</c> for one quoted field - the rest of the line - and every reader built on
    /// this lost the columns after it.
    /// </summary>
    /// <returns>This instance.</returns>
    public CsvCells Read(string line)
    {
        ArgumentNullException.ThrowIfNull(line);
        _line = line;
        Count = 0;
        if (!line.Contains('"'))
        {
            for (var i = 0; i < line.Length; i++)
            {
                if (line[i] == ',')
                    End(i);
            }
            End(line.Length);
            return this;
        }

        var inQuotes = false;
        var atFieldStart = true;
        for (var i = 0; i < line.Length; i++)
        {
            var c = line[i];
            if (inQuotes)
            {
                if (c != '"')
                    continue;
                if (i + 1 < line.Length && line[i + 1] == '"')
                    i++; // an escaped quote
                else
                    inQuotes = false;
            }
            else if (c == '"' && atFieldStart)
            {
                inQuotes = true;
                atFieldStart = false;
            }
            else if (c == ',')
            {
                End(i);
                atFieldStart = true;
            }
            else if (!char.IsWhiteSpace(c))
            {
                atFieldStart = false;
            }
        }
        End(line.Length);
        return this;
    }

    private void End(int position)
    {
        if (Count == _ends.Length)
            Array.Resize(ref _ends, _ends.Length * 2);
        _ends[Count++] = position;
    }
}
