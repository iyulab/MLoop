using System.Security.Cryptography;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace MLoop.Core.Export;

/// <summary>
/// The machine-readable description written beside an exported ONNX graph: what to feed it, what it
/// answers, how to read the answer, and which trained model it came from — enough for a runtime
/// without ML.NET to use the graph and for a reader to check it is the model they think it is.
/// </summary>
public sealed record OnnxManifest
{
    /// <summary>
    /// Version of this manifest's shape. Raised when a field changes meaning: 2 is a manifest with <see cref="Encoder"/> —
    /// the graph beside it is a head that reads an encoder's vectors, not a whole model, and a reader that knows only 1
    /// must not take it for one.
    /// </summary>
    public int ManifestVersion { get; init; } = 1;

    /// <summary>The graph file, relative to the manifest.</summary>
    public required string OnnxFile { get; init; }

    /// <summary>SHA-256 of the graph file, lowercase hex.</summary>
    public required string OnnxSha256 { get; init; }

    /// <summary>SHA-256 of the ML.NET model the graph was converted from, lowercase hex.</summary>
    public required string SourceModelSha256 { get; init; }

    public required string ModelName { get; init; }
    public required string ExperimentId { get; init; }

    /// <summary>The task the model was trained for (canonical name).</summary>
    public required string Task { get; init; }

    /// <summary>The MLoop version that wrote the export.</summary>
    public string? MloopVersion { get; init; }

    /// <summary>When the export was written (UTC).</summary>
    public DateTimeOffset ExportedAt { get; init; }

    public required IReadOnlyList<OnnxTensorSpec> Inputs { get; init; }

    /// <summary>Inputs the graph declares that no output depends on; feed any value of the type.</summary>
    public IReadOnlyList<OnnxTensorSpec> UnusedInputs { get; init; } = [];

    public required IReadOnlyList<OnnxOutputSpec> Outputs { get; init; }

    /// <summary>
    /// The encoder whose vectors the graph reads, with the rules that take a picture to them; null when the graph reads
    /// the data's columns itself (<see cref="ManifestVersion"/> 1).
    /// </summary>
    public OnnxEncoderInfo? Encoder { get; init; }

    /// <summary>How to read the answer: label column, classes and decision rule.</summary>
    public required OnnxLabelInfo Label { get; init; }

    /// <summary>The experiment's recorded test metrics.</summary>
    public IReadOnlyDictionary<string, double>? Metrics { get; init; }

    /// <summary>The column that weighted the rows in training and in the metrics, if any.</summary>
    public string? WeightColumn { get; init; }

    /// <summary>
    /// Whether the model was trained portable — with text featurized by character n-gram counts, which are case-sensitive.
    /// The text they count is the cell as <see cref="TextReading"/> reads it, not as it was written.
    /// </summary>
    public bool Portable { get; init; }

    /// <summary>
    /// The input contract the model was trained under (<see cref="Models.InputContract"/>): a consumer scoring the graph
    /// itself compares it with the contract of the rows it prepares, as <c>mloop predict</c> does. Null when none.
    /// </summary>
    public string? InputContract { get; init; }

    /// <summary>
    /// The <c>prep:</c> steps training applied to its file, in order, a fill by a statistic written as the value it came to, a normalization with the scale it came to (<see cref="Preprocessing.PrepStep.Scale"/>). The graph does not
    /// hold them: a consumer applies those that change a row (not <c>filter-rows</c>, <c>sample</c>, <c>drop-duplicates</c>) before it
    /// scores the row. Null when there were none.
    /// </summary>
    public IReadOnlyList<Preprocessing.PrepStep>? PrepSteps { get; init; }

    /// <summary>
    /// How the model read every text cell, in training and in <c>mloop predict</c>: a rule the graph does not hold, so a host applies it to each
    /// <c>string</c> input before it feeds the graph. Without it a value with a line break or white space at an end gets another answer than the
    /// server's. Null when the graph has no string input.
    /// </summary>
    public OnnxTextReading? TextReading { get; init; }

    /// <summary>
    /// The binary model's decision threshold, when one was chosen (<c>mloop threshold</c>): the graph does
    /// not apply it — its <c>PredictedLabel</c> is the trainer's own — so a consumer answering as the model
    /// does compares the probability with it, after <see cref="Calibration"/> when there is one
    /// (<see cref="OnnxDecisionRecipe"/>). Null when the model answers at its trainer's threshold.
    /// </summary>
    public Models.DecisionThreshold? DecisionThreshold { get; init; }

    /// <summary>
    /// The probability calibration beside the model, when one was fit — not in the graph, which carries
    /// the trained model's own probability. Apply it (then <see cref="DecisionThreshold"/>) to answer as
    /// <c>mloop predict</c> does.
    /// </summary>
    public Models.ProbabilityCalibration? Calibration { get; init; }

    /// <summary>How the graph compared with the model on data rows (<c>--verify</c>); null when not checked.</summary>
    public OnnxVerificationResult? Verification { get; init; }

    /// <summary>
    /// What the caller asked to have written into the manifest (<c>--annotation</c>, the request's <c>annotations</c>):
    /// opaque text pairs mloop does not read — a consumer's own identifiers, for instance the version of the preprocessing
    /// that feeds the graph. They are part of this file, so whatever signs or hashes the manifest covers them. Null when none.
    /// </summary>
    public IReadOnlyDictionary<string, string>? Annotations { get; init; }

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        // A file people read too: keep "Score > 0" as written rather than \u003E.
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public string ToJson() => JsonSerializer.Serialize(this, JsonOptions);

    public static OnnxManifest FromJson(string json) =>
        JsonSerializer.Deserialize<OnnxManifest>(json, JsonOptions)
        ?? throw new InvalidDataException("The ONNX manifest is empty.");

    /// <summary>SHA-256 of a file, lowercase hex.</summary>
    public static string Sha256Of(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }
}

/// <summary>How a text cell is read before the graph sees it (<see cref="Data.LineBreaks.AsRead"/>).</summary>
public sealed record OnnxTextReading
{
    /// <summary>The rule as MLoop applies it: <see cref="Data.LineBreaks.AsRead"/>.</summary>
    public static OnnxTextReading Mloop { get; } = new();

    /// <summary>What stands for each line break — <c>\r\n</c>, <c>\n</c> or <c>\r</c>, each one break.</summary>
    public string LineBreak { get; init; } = Data.LineBreaks.Joiner.ToString();

    /// <summary>
    /// Whether white space at both ends is then removed: U+0009–U+000D, U+0020, U+0085, U+00A0 and the Unicode space, line and paragraph
    /// separators (.NET's <see cref="char.IsWhiteSpace(char)"/>).
    /// </summary>
    public bool TrimEnds { get; init; } = true;

    /// <summary>The rule in words, for a reader of the manifest.</summary>
    public string Rule { get; init; } =
        "Replace each line break (\\r\\n, \\n or \\r) with one space, then remove the white space at both ends (U+0009-U+000D, U+0020, U+0085, U+00A0 and the Unicode space, line and paragraph separators); apply to every string input.";
}

/// <summary>How an exported model's answer reads.</summary>
public sealed record OnnxLabelInfo
{
    /// <summary>The label column the model was trained on; null for unsupervised tasks.</summary>
    public string? Column { get; init; }

    /// <summary>
    /// Class names. Binary: <c>[negative, positive]</c> — <c>PredictedLabel</c> true means the second.
    /// Multiclass: in <c>Score</c> slot order. Null when the model carries no names.
    /// </summary>
    public IReadOnlyList<string>? Classes { get; init; }

    /// <summary>The rule that turns the outputs into the answer <c>mloop predict</c> gives, in words (<see cref="OnnxDecisionRecipe.Describe"/>).</summary>
    public string? Decision { get; init; }
}
