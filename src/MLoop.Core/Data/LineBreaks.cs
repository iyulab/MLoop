namespace MLoop.Core.Data;

/// <summary>
/// How a line break inside a value is read: as one space. A table file's quoted cell that spans lines is joined that way before training
/// reads it (<see cref="CsvDataLoader.FlattenMultiLineQuotedFields"/>), so a value that arrives outside a file - a row of a JSON request -
/// is read by the same rule, and the model sees the text it was trained on.
/// </summary>
public static class LineBreaks
{
    /// <summary>What stands where a line ended inside a value.</summary>
    public const char Joiner = ' ';

    /// <summary>
    /// A text cell as every model reads it, in training and in scoring — a file's cells through <see cref="PlainCells"/>, a served row's
    /// values through this: each line break as <see cref="Joiner"/> (<see cref="AsOneLine"/>), then the
    /// white space at both ends (<see cref="char.IsWhiteSpace(char)"/>) removed. An exported graph does not hold this step; its manifest states it
    /// (<c>textReading</c>) for the host that feeds the graph.
    /// </summary>
    public static string AsRead(string value) => AsOneLine(value).Trim();

    /// <summary>
    /// <paramref name="value"/> with every line break (<c>\r\n</c>, <c>\n</c>, <c>\r</c> - the ends a line reader knows) read as
    /// <see cref="Joiner"/>; the same instance when it holds none.
    /// </summary>
    public static string AsOneLine(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        if (value.AsSpan().IndexOfAny('\r', '\n') < 0)
            return value;

        var joined = new System.Text.StringBuilder(value.Length);
        for (var i = 0; i < value.Length; i++)
        {
            var c = value[i];
            if (c == '\r')
            {
                if (i + 1 < value.Length && value[i + 1] == '\n')
                    i++;
                joined.Append(Joiner);
            }
            else if (c == '\n')
                joined.Append(Joiner);
            else
                joined.Append(c);
        }
        return joined.ToString();
    }
}
