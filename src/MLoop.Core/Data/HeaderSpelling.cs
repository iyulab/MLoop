using System.Text;
using MLoop.Core.Models;
using MLoop.Core.Prediction;

namespace MLoop.Core.Data;

/// <summary>
/// A table's column names written as the model was trained on them. A model finds its columns by their exact spelling, while rows
/// given as JSON are matched as text (<see cref="PredictionService"/>): the same file was answered one way and failed the other.
/// </summary>
public static class HeaderSpelling
{
    /// <summary>
    /// The file at <paramref name="path"/> with every column name that differs from a trained one only in letter case or Unicode form
    /// written as trained: <paramref name="path"/> itself when none does, otherwise a new UTF-8 file. Of several such columns one is the model's. The rows are copied as they are.
    /// </summary>
    public static string AsTrained(string path, InputSchemaInfo trainedSchema)
    {
        using var reader = new StreamReader(path, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        // A header cell broken over lines (an open quote) is not complete on this line; it is flattened before this is asked again.
        if (reader.ReadLine() is not { Length: > 0 } line || line.Count(c => c == '"') % 2 != 0)
            return path;

        var header = CsvFieldParser.ParseFields(line);
        if (!Respell(header, trainedSchema))
            return path;

        var respelled = ScratchFiles.New("mloop_header_", ".csv");
        using var writer = new StreamWriter(respelled, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        writer.WriteLine(CsvFieldParser.FormatLine(header));
        var buffer = new char[64 * 1024];
        for (int read; (read = reader.Read(buffer)) > 0;)
            writer.Write(buffer, 0, read);
        return respelled;
    }

    private const string SetAside = " (not read, column ";

    /// <summary>Whether <paramref name="name"/> is the name given to a column that only its spelling told from one of the model's.</summary>
    internal static bool IsSetAside(string? name) => name?.Contains(SetAside, StringComparison.Ordinal) == true;

    private static bool Respell(string[] header, InputSchemaInfo trainedSchema)
    {
        var trained = PredictionService.SchemaNamesByText(trainedSchema);
        var exact = trainedSchema.Columns.Select(c => c.Name).ToHashSet(StringComparer.Ordinal);
        var asWritten = header.Where(exact.Contains).ToHashSet(StringComparer.Ordinal);
        var taken = header.Select(name => name.Trim()).Where(exact.Contains).ToHashSet(StringComparer.Ordinal);
        var changed = false;
        for (var i = header.Length - 1; i >= 0; i--)
        {
            var written = header[i].Trim();
            if ((exact.Contains(written) && (header[i] == written || !asWritten.Contains(written))) || !trained.TryGetValue(CanonicalText.Nfc(written), out var name))
                continue;
            // The name is the column's that has it as trained, else the last one's. Another that differs only in case, or
            // in the white space around it, gets a name of its own: the steps after this one look names up without regard to either, and would
            // read it for the model's column.
            header[i] = taken.Add(name) ? name : $"{written}{SetAside}{i + 1})";
            changed = true;
        }
        return changed;
    }
}
