using System.Globalization;
using System.Security.Cryptography;
using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Preprocessing;

/// <summary>A preprocessing script of the project, by its file name and what the file held.</summary>
public sealed record ScriptRecord(string Name, string Sha256);

/// <summary>
/// The project's preprocessing scripts (<c>.mloop/scripts/preprocess/</c>) as a model remembers them. Training runs them, scoring does not: a script may
/// choose rows, which scoring must not, and nothing in it says so. A model trained on values a script changed therefore answers raw values
/// as if they were changed ones, and the commands that score a file say it.
/// </summary>
public static class PreprocessScripts
{
    /// <summary>The scripts of the project in the order they run.</summary>
    public static List<ScriptRecord> Of(string projectRoot)
    {
        var directory = Path.Combine(projectRoot, ".mloop", "scripts", "preprocess");
        return !Directory.Exists(directory)
            ? []
            : [.. Directory.GetFiles(directory, "*.cs", SearchOption.TopDirectoryOnly)
                .OrderBy(f => Path.GetFileName(f), StringComparer.Ordinal)
                .Select(f => new ScriptRecord(Path.GetFileName(f), Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(f)))))];
    }

    /// <summary>
    /// Whether <paramref name="output"/> holds anything <paramref name="input"/> does not: a column, or a row whose values differ. Rows left out or
    /// put in another order, and columns left out, are no change to what the model reads of a row. A number is the same however it is written.
    /// </summary>
    public static bool ChangedValues(string input, string output)
    {
        using var before = TableRows.ReadRecords(EncodingDetector.ConvertToUtf8WithBom(input).convertedPath, includeHeader: true).GetEnumerator();
        using var after = TableRows.ReadRecords(EncodingDetector.ConvertToUtf8WithBom(output).convertedPath, includeHeader: true).GetEnumerator();
        if (!before.MoveNext() || !after.MoveNext())
            return true;

        var names = before.Current.Select(CanonicalText.Nfc).ToList();
        var columns = after.Current.Select(name => names.IndexOf(CanonicalText.Nfc(name))).ToArray();
        if (columns.Contains(-1))
            return true;

        var known = new HashSet<string>(StringComparer.Ordinal);
        while (before.MoveNext())
            known.Add(Key(columns.Select(c => c < before.Current.Length ? before.Current[c] : "")));
        while (after.MoveNext())
            if (!known.Contains(Key(after.Current)))
                return true;
        return false;
    }

    /// <summary>
    /// What a command that scores <paramref name="file"/> says when the model was trained on values its project's scripts changed: that they are not
    /// run here. Null when none did, or when the file is what <c>mloop preprocess</c> made with the same scripts.
    /// </summary>
    public static string? Note(string file, InputSchemaInfo? schema)
    {
        if (schema?.PreprocessScripts is not { Count: > 0 } scripts)
            return null;
        var made = PreparedFiles.ScriptsBehind(file);
        if (made is not null && made.Scripts.SequenceEqual(scripts))
            return null;
        var names = string.Join(", ", scripts.Select(s => s.Name));
        return made is null
            ? $"The model was trained on values that preprocessing scripts changed ({names}), and scoring does not run them: the rows are read as the file "
                + "has them. Unless they are prepared already, score what `mloop preprocess <file> -o <prepared file>` writes."
            : $"The file was made by `mloop preprocess` with other scripts than the model was trained with ({names}): they were edited, added or removed "
                + "since. Its values may not be the ones the model learned from; train again, or prepare the file with the scripts as they were.";
    }

    private static string Key(IEnumerable<string> cells) => string.Join('\u001f', cells.Select(cell =>
        double.TryParse(cell, NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
            ? number.ToString("R", CultureInfo.InvariantCulture)
            : cell.Trim()));
}
