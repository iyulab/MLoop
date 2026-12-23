using System.Security.Cryptography;
using System.Text.Json;
using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Core.Preprocessing;

/// <summary>
/// The files <c>mloop prep run</c> wrote with a scale in them, and those <c>mloop preprocess</c> wrote, known by what they hold: a scaled value looks like
/// any other, so a model that scales its columns itself would scale such a file once more and answer without a word.
/// </summary>
/// <remarks>
/// A file is refused rather than taken as already prepared. <c>prep run</c> scales by the numbers of the file it was given, which are the
/// training file's only when it was given that one, and a scale fitted inside the model cannot be passed over; the file it was made from is
/// right in every case. A file saved again by another program holds other bytes and is not known.
/// </remarks>
public static class PreparedFiles
{
    /// <summary>The record, one line a file, in the project's <c>.mloop</c> folder.</summary>
    public const string FileName = "prepared-files.jsonl";

    private const string Lock = "prepared-files";

    private sealed record Line(string Sha256, string Input, string Output, IReadOnlyList<string> Scaled, DateTimeOffset At,
        [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
        IReadOnlyList<ScriptRecord>? Scripts = null,
        [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingDefault)]
        bool ChangedValues = false);

    /// <summary>What <c>mloop preprocess</c> made a file with: the scripts as they were, the file it read, and whether they changed values of it.</summary>
    public sealed record MadeByScripts(IReadOnlyList<ScriptRecord> Scripts, string Input, bool ChangedValues);

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    /// <summary>Records that <paramref name="output"/> is <paramref name="input"/> after <paramref name="steps"/>; nothing when none of them scales a column.</summary>
    public static async Task RecordAsync(string projectRoot, string input, string output, IEnumerable<PrepStep> steps, CancellationToken cancellationToken = default)
    {
        if (ScaledBy(steps) is not { Count: > 0 } scaled)
            return;
        await AppendAsync(projectRoot, new Line(Sha256Of(output), Shown(projectRoot, input), Shown(projectRoot, output), [.. scaled], DateTimeOffset.UtcNow),
            cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Records that <paramref name="output"/> is what the project's scripts, as they are now, made of <paramref name="input"/>.</summary>
    public static Task RecordScriptsAsync(string projectRoot, string input, string output, CancellationToken cancellationToken = default)
        => AppendAsync(projectRoot, new Line(Sha256Of(output), Shown(projectRoot, input), Shown(projectRoot, output), [], DateTimeOffset.UtcNow,
            PreprocessScripts.Of(projectRoot), PreprocessScripts.ChangedValues(input, output)), cancellationToken);

    /// <summary>How <c>mloop preprocess</c> made <paramref name="file"/>; null when it is not a known output of it.</summary>
    public static MadeByScripts? ScriptsBehind(string file)
    {
        if (RecordFor(file) is not { } record)
            return null;
        var sha256 = Sha256Of(file);
        return Read(record).LastOrDefault(l => l.Sha256 == sha256 && l.Scripts is not null) is { } line
            ? new MadeByScripts(line.Scripts!, line.Input, line.ChangedValues)
            : null;
    }

    private static async Task AppendAsync(string projectRoot, Line line, CancellationToken cancellationToken)
        => await LineAppend.AppendAsync(projectRoot, Lock, [(Path.Combine(projectRoot, ".mloop", FileName), JsonSerializer.Serialize(line, Json) + "\n")],
            cancellationToken: cancellationToken).ConfigureAwait(false);

    /// <summary>
    /// Why a model of <paramref name="schema"/> cannot read <paramref name="file"/>: it would scale columns that <c>prep run</c> scaled already. Null when
    /// it would not, or when the file is not a known output.
    /// </summary>
    public static string? Refusal(string file, InputSchemaInfo? schema)
        => schema is null ? null : Refusal(file, [.. ScaledBy(schema.StepsForScoring), .. schema.ReadByNameColumns]);

    /// <summary>Why <paramref name="file"/> cannot be trained on with <paramref name="steps"/>, by the same rule.</summary>
    public static string? Refusal(string file, IEnumerable<PrepStep> steps) => Refusal(file, ScaledBy(steps));

    private static string? Refusal(string file, IReadOnlyCollection<string> scales)
    {
        if (scales.Count == 0 || RecordFor(file) is not { } record)
            return null;
        var sha256 = Sha256Of(file);
        var known = Read(record).LastOrDefault(l => l.Sha256 == sha256 && l.Scaled.Count > 0);
        var twice = known?.Scaled.Intersect(scales, StringComparer.OrdinalIgnoreCase).ToList();
        return twice is not { Count: > 0 }
            ? null
            : $"The file is an output of `mloop prep run`, which scaled {string.Join(", ", twice)}, and the same step would scale it once more. "
                + $"Give the file it was made from ({known!.Input}): its rows are prepared as the training rows were.";
    }

    private static List<string> ScaledBy(IEnumerable<PrepStep> steps)
        => [.. steps.Where(s => PrepStepRules.Canonical(s.Type) == "normalize").SelectMany(ScoringPrep.ColumnsOf).Distinct(StringComparer.OrdinalIgnoreCase)];

    /// <summary>The record of the project the file is in, or of the one the command runs in for a file from elsewhere (a converted copy, too).</summary>
    private static string? RecordFor(string file) => Above(Path.GetDirectoryName(Path.GetFullPath(file))) ?? Above(Directory.GetCurrentDirectory());

    private static string? Above(string? directory)
    {
        for (; directory is not null; directory = Path.GetDirectoryName(directory))
            if (Path.Combine(directory, ".mloop", FileName) is var record && File.Exists(record))
                return record;
        return null;
    }

    private static IEnumerable<Line> Read(string record)
    {
        using var stream = new FileStream(record, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var reader = new StreamReader(stream);
        while (reader.ReadLine() is { } text)
        {
            Line? line = null;
            try
            {
                line = JsonSerializer.Deserialize<Line>(text, Json);
            }
            catch (JsonException)
            {
                // a line a crash cut short
            }
            if (line is { Sha256: not null, Scaled: not null })
                yield return line;
        }
    }

    /// <summary>The SHA-256 of the file's text: without the byte order mark, which a copy made for reading has and the file may not.</summary>
    private static string Sha256Of(string file)
    {
        using var stream = File.OpenRead(file);
        Span<byte> start = stackalloc byte[3];
        if (stream.ReadAtLeast(start, 3, throwOnEndOfStream: false) < 3 || !start.SequenceEqual(new byte[] { 0xEF, 0xBB, 0xBF }))
            stream.Position = 0;
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    private static string Shown(string projectRoot, string path)
        => ProjectPaths.IsWithin(Path.GetFullPath(path), projectRoot) ? Path.GetRelativePath(projectRoot, Path.GetFullPath(path)).Replace('\\', '/') : path;
}
