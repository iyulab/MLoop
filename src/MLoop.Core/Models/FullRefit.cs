using System.Text.Json.Serialization;

namespace MLoop.Core.Models;

/// <summary>
/// What a run asked to serve a model fitted on every row (<see cref="TrainingConfig.RefitFull"/>) came to: how many rows the saved
/// model was fitted on — or why the model the metrics were measured on is the one saved.
/// </summary>
/// <remarks>
/// The run's metrics are the held-out rows' score of the model fitted without them. The refitted model has seen those rows, so nothing
/// the run has can score it: the metrics say how the same trainer and settings did on rows they had not seen, not how this model does.
/// </remarks>
public sealed record FullRefit
{
    /// <summary>The rows the saved model was fitted on, the held-out ones included; <see langword="null"/> when it was not refitted.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? Rows { get; init; }

    /// <summary>Why the measured model was saved as it is, or <see langword="null"/> when the refitted one was.</summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SkippedBecause { get; init; }

    /// <summary>The sentence a reader of the metrics needs beside them.</summary>
    public string Note() => Rows is { } rows
        ? $"The saved model was fitted again on all {rows.ToString("N0", System.Globalization.CultureInfo.InvariantCulture)} rows, the held-out ones included; the metrics are of the model fitted without them, not of the saved one."
        : $"A fit on all rows was asked for; the model the metrics were measured on was saved instead: {SkippedBecause}.";
}
