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
