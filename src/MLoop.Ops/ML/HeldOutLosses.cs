using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Metrics;
using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Ops.ML;

/// <summary>
/// How a model did on each of its held-out rows, and which rows those were (<see cref="ExperimentLayout.HeldOutLossesFileName"/>, written at
/// the end of training). Two models of one file, split alike, were scored on the same rows: with this the promotion pairs them row by row
/// (<see cref="PairedComparison"/>) instead of setting one recorded score against the other, whose difference may be a single row.
/// Of the data it holds the label's class at most, never another column's value.
/// </summary>
/// <param name="Measure">What the run's model is compared by (<see cref="PairedComparison.MeasureOf"/>).</param>
/// <param name="Rows">Identifies the held-out rows and their order: equal for two runs only when the rows are the same.</param>
/// <param name="Calibrated">Whether a calibration fitted in training was part of the model that was scored.</param>
/// <param name="Misses">A classifier's losses, a character a row: <c>1</c> a wrong class, <c>0</c> the right one, <c>-</c> no answer.</param>
/// <param name="SquaredErrors">A regressor's squared errors, whatever it is compared by, so that it can be set against a run compared by another; null for a row without an answer.</param>
/// <param name="Weights">What each row counts for, when the run was weighted.</param>
/// <param name="Ranking">
/// The metric of the rows' order the run chose its binary model by (<c>auc</c>, <c>auprc</c>); two runs with the same one are compared by it.
/// Null for a run chosen by another metric.
/// </param>
/// <param name="Scores">With <paramref name="Ranking"/>: the positive class's probability on each row; null for a row without an answer.</param>
/// <param name="Positives">With <paramref name="Ranking"/>: each row's class, <c>1</c> the positive one.</param>
public sealed record HeldOutLosses(
    string Measure,
    string Rows,
    bool Calibrated,
    string? Misses = null,
    float?[]? SquaredErrors = null,
    float[]? Weights = null,
    string? Ranking = null,
    float?[]? Scores = null,
    string? Positives = null)
{
    private static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    /// <summary>
    /// The losses of <paramref name="scored"/>, the held-out rows as the saved model answers them — or <c>null</c> for a task that has no
    /// per-row loss, or rows nothing identifies.
    /// </summary>
    /// <param name="scored">The scored rows.</param>
    /// <param name="task">The model's task.</param>
    /// <param name="labelColumn">The label.</param>
    /// <param name="weightColumn">The column the run weighted its rows by.</param>
    /// <param name="file">The file the rows were read from, and their places in it when they are a part of it.</param>
    /// <param name="dataFileHash">The fingerprint of the training data, which the places are places in.</param>
    /// <param name="calibrated">Whether <paramref name="scored"/> has the calibration fitted in training applied.</param>
    /// <param name="metric">The metric the run chose its model by.</param>
    public static async Task<HeldOutLosses?> OfAsync(
        IDataView scored, string task, string labelColumn, string? weightColumn, ScoredFile? file, string? dataFileHash, bool calibrated, string? metric,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(scored);
        if (file is null || PairedComparison.MeasureOf(task, metric) is not { } measure
            || await IdentityAsync(file, dataFileHash, cancellationToken) is not { } rows
            || PairedComparison.RowLosses(scored, task, labelColumn) is not { Length: > 0 } losses)
            return null;
        var weights = string.IsNullOrEmpty(weightColumn) ? null : Array.ConvertAll(RowWeights.Read(scored, weightColumn), w => (float)w);
        // Every row, in the order of the losses: a row without a label is in both.
        var ranked = PairedComparison.IsRanking(metric) && CustomMetricInputs.Of(scored, task, labelColumn) is { Scores: float[] probability, Labels: bool[] label }
            && probability.Length == losses.Length ? (Probability: probability, Label: label) : default((float[] Probability, bool[] Label)?);
        return measure == PairedComparison.ErrorRate
            ? new HeldOutLosses(measure, rows, calibrated,
                Misses: string.Create(losses.Length, losses, (text, from) =>
                {
                    for (var i = 0; i < text.Length; i++)
                        text[i] = double.IsNaN(from[i]) ? '-' : from[i] > 0 ? '1' : '0';
                }), Weights: weights,
                Ranking: ranked is null ? null : metric,
                Scores: ranked is { } r ? Array.ConvertAll(r.Probability, p => float.IsFinite(p) ? p : (float?)null) : null,
                Positives: ranked is { } l ? string.Concat(l.Label.Select(p => p ? '1' : '0')) : null)
            : new HeldOutLosses(measure, rows, calibrated,
                SquaredErrors: Array.ConvertAll(losses, l => (float)l is var f && float.IsFinite(f) ? f : (float?)null), Weights: weights);
    }

    // A file of held-out rows is known by its content; a part of the training data by that data's content and the places in it.
    private static async Task<string?> IdentityAsync(ScoredFile file, string? dataFileHash, CancellationToken cancellationToken)
    {
        if (file.RowIds is null)
            return await DataFingerprint.ComputeAsync(file.Path(), cancellationToken);
        if (!DataFingerprint.IsFingerprint(dataFileHash))
            return null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(Encoding.UTF8.GetBytes(dataFileHash!));
        var place = new byte[sizeof(long)];
        foreach (var id in file.RowIds())
        {
            BinaryPrimitives.WriteInt64LittleEndian(place, id);
            hash.AppendData(place);
        }
        return DataFingerprint.Prefix + Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>Writes the record into <paramref name="folder"/>.</summary>
    public void Write(string folder)
        => AtomicFile.WriteAllText(Path.Combine(folder, ExperimentLayout.HeldOutLossesFileName), JsonSerializer.Serialize(this, Options));

    /// <summary>
    /// The record in <paramref name="folder"/> of the model file <paramref name="modelPath"/> — or <c>null</c> when there is none, when it cannot
    /// be read, or when the model no longer answers as it did then: a decision threshold was chosen since, or its calibration changed.
    /// </summary>
    public static HeldOutLosses? Of(string folder, string modelPath)
    {
        var path = Path.Combine(folder, ExperimentLayout.HeldOutLossesFileName);
        if (!File.Exists(path))
            return null;
        HeldOutLosses? kept;
        try
        {
            kept = JsonSerializer.Deserialize<HeldOutLosses>(File.ReadAllText(path), Options);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
        if (kept is null || kept.Losses().Length == 0
            || File.Exists(Path.Combine(Path.GetDirectoryName(modelPath)!, ExperimentLayout.DecisionThresholdFileName)))
            return null;
        var calibration = ProbabilityCalibration.ReadBeside(modelPath);
        return kept.Calibrated == (calibration is not null) && calibration is null or { FitOn: ProbabilityCalibration.TrainingFitSource } ? kept : null;
    }

    /// <summary>
    /// <paramref name="candidate"/> against <paramref name="baseline"/>, row by row — or <c>null</c> when they were not measured on the same rows
    /// in the same way.
    /// </summary>
    public static PairedResult? Compare(HeldOutLosses candidate, HeldOutLosses baseline)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(baseline);
        // Two regressions are compared by what the candidate was optimized for, as everywhere: both records hold the errors for either.
        var absolute = candidate is { Measure: PairedComparison.AbsoluteError, SquaredErrors: not null } && baseline.SquaredErrors is not null;
        var (c, b) = absolute ? (Array.ConvertAll(candidate.Losses(), Math.Sqrt), Array.ConvertAll(baseline.Losses(), Math.Sqrt)) : (candidate.Losses(), baseline.Losses());
        if ((candidate.Measure != baseline.Measure && (candidate.SquaredErrors is null || baseline.SquaredErrors is null)) || candidate.Rows != baseline.Rows || c.Length != b.Length
            || (candidate.Weights is null) != (baseline.Weights is null) || (candidate.Weights is not null && candidate.Weights.Length != c.Length))
            return null;
        var weights = candidate.Weights is { } w ? Array.ConvertAll(w, v => (double)v) : null;
        return candidate is { Ranking: { } metric, Scores: { } cs, Positives: { } positives } && PairedComparison.IsRanking(metric)
               && baseline.Ranking == metric && baseline.Scores is { } bs && cs.Length == c.Length && bs.Length == c.Length && positives.Length == c.Length
            ? PairedComparison.CompareRanking(metric, [.. positives.Select(p => p == '1')], Array.ConvertAll(cs, s => s ?? float.NaN), Array.ConvertAll(bs, s => s ?? float.NaN), weights)
            : PairedComparison.Compare(candidate.Measure, c, b, weights);
    }

    /// <summary>How many rows count, as a sample of equal rows would: (Σw)²/Σw² of the rows with a loss.</summary>
    public double EffectiveRows()
    {
        double sum = 0, squares = 0;
        var losses = Losses();
        for (var i = 0; i < losses.Length; i++)
        {
            var w = double.IsNaN(losses[i]) ? 0 : Weights is { } weights && i < weights.Length ? weights[i] : 1.0;
            sum += w;
            squares += w * w;
        }
        return squares > 0 ? sum * sum / squares : 0;
    }

    private double[] Losses()
        => Misses is { } misses ? [.. misses.Select(m => m switch { '1' => 1.0, '0' => 0.0, _ => double.NaN })]
            : SquaredErrors is { } errors ? Array.ConvertAll(errors, e => e ?? double.NaN)
            : [];
}
