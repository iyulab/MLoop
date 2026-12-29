using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MLoop.Core.Runtime;

namespace MLoop.Core.Export;

/// <summary>How an exported graph compared with the model it came from, on the same rows.</summary>
public sealed record OnnxVerificationResult
{
    /// <summary>Rows both were run on.</summary>
    public required int Rows { get; init; }

    /// <summary>The largest absolute difference per numeric output (<c>Score</c>, <c>Probability</c>).</summary>
    public required IReadOnlyDictionary<string, double> MaxAbsDifference { get; init; }

    /// <summary>
    /// For a model that answers a value (a regression, a ranking), what <see cref="Tolerance"/> is compared with: the largest difference as a share of
    /// the answer it is in - of the median answer where that one is larger, and of 1 where both are smaller. A <c>Single</c> holds seven digits, so
    /// two sums of the same numbers in another order are further apart the larger the answers are. Null for a classifier, whose outputs have one scale.
    /// </summary>
    public double? MaxRelativeDifference { get; init; }

    /// <summary>Rows whose <c>PredictedLabel</c> differs.</summary>
    public required int LabelMismatches { get; init; }

    /// <summary>The largest numeric difference that still passes.</summary>
    public required double Tolerance { get; init; }

    /// <summary>The ONNX Runtime version the graph ran on.</summary>
    public string? Runtime { get; init; }

    /// <summary>
    /// What was compared, when it is not the graph against the model on the same table rows — for an exported head, the
    /// path from pictures; null otherwise.
    /// </summary>
    public string? Covers { get; init; }

    /// <summary>
    /// How the manifest's decision rule, applied to the graph's outputs, compared with the answer
    /// <c>mloop predict</c> gives (the model with its calibration and threshold); null when the model
    /// has neither, and the graph's own answer is that answer.
    /// </summary>
    public OnnxLayeredCheck? Layered { get; init; }

    /// <summary>Every numeric output within <see cref="Tolerance"/> and no label differs — the graph's own and, when there are layers, the rule's.</summary>
    public bool Passed => LabelMismatches == 0 && (MaxRelativeDifference is { } share ? share <= Tolerance : MaxAbsDifference.Values.All(d => d <= Tolerance))
                          && (Layered is null || (Layered.LabelMismatches == 0 && Layered.MaxAbsDifference.Values.All(d => d <= Tolerance)));
}

/// <summary>
/// The manifest's decision rule replayed, against <c>mloop predict</c>'s answer: a binary rule on the graph's outputs, a multiclass
/// temperature on the model's own scores (the graph's agreement with the model is the comparison of the outputs themselves).
/// </summary>
public sealed record OnnxLayeredCheck
{
    /// <summary>The largest absolute difference per probability output after the rule.</summary>
    public required IReadOnlyDictionary<string, double> MaxAbsDifference { get; init; }

    /// <summary>Rows whose answer under the rule differs.</summary>
    public required int LabelMismatches { get; init; }
}

/// <summary>
/// Runs an exported graph in ONNX Runtime on data rows and compares its outputs with the ML.NET
/// model's — the check that the conversion said what the model says.
/// </summary>
/// <remarks>
/// A conversion that reports success can still be wrong: ML.NET 5.0.1's converter writes a reloaded
/// all-lengths n-gram extractor as counting only its longest length, and the graph then answered
/// differently from the model on every row while every step reported success. Only running both on
/// the same rows shows it. ONNX Runtime's native library is not part of MLoop; it is resolved from
/// the on-demand runtime (<c>mloop runtime install onnxruntime</c>) when installed, and otherwise from
/// wherever the process can already load it.
/// </remarks>
public static class OnnxVerification
{
    /// <summary>Default numeric tolerance: float32 arithmetic in a different order, not a different answer.</summary>
    public const double DefaultTolerance = 1e-4;

    /// <summary>Default number of rows compared.</summary>
    public const int DefaultRows = 1000;

    /// <summary>
    /// Runs <paramref name="onnxPath"/> and <paramref name="model"/> on the first
    /// <paramref name="maxRows"/> rows of <paramref name="input"/> and compares the outputs
    /// <see cref="OnnxExport.Write"/> listed in <paramref name="export"/>. With a
    /// <paramref name="recipe"/> that has layers, also replays it on the graph's outputs and compares
    /// that with <paramref name="layered"/> — the model as <c>mloop predict</c> scores with it.
    /// </summary>
    public static OnnxVerificationResult Compare(
        ITransformer model,
        IDataView input,
        OnnxExportResult export,
        string onnxPath,
        int maxRows = DefaultRows,
        double tolerance = DefaultTolerance,
        OnnxDecisionRecipe? recipe = null,
        ITransformer? layered = null)
    {
        if (OnnxRuntimeNative.Unavailable() is { } unavailable)
            throw new InvalidOperationException(unavailable);

        var rows = Math.Min(maxRows, CountRows(input, maxRows));
        var expected = model.Transform(input);

        // ONNX Runtime warns, on stderr, about shape metadata it merges leniently — which ML.NET's
        // converter writes for every one-hot column. Noise to a user; errors still surface.
        using var options = Embedding.OnnxSessionOptions.Create();
        using var session = new InferenceSession(onnxPath, options);
        var feeds = export.Inputs.Concat(export.UnusedInputs).Select(spec => Feed(spec, input, rows)).ToList();
        using var outputs = session.Run(feeds);
        var byName = outputs.ToDictionary(o => o.Name, o => (NamedOnnxValue)o);

        var differences = new Dictionary<string, double>();
        double? relative = null;
        var labelMismatches = 0;
        foreach (var output in export.Outputs)
        {
            if (!byName.TryGetValue(output.Name, out var actual))
                throw new InvalidOperationException($"The graph did not produce '{output.Name}'.");

            switch (actual.Value)
            {
                case Tensor<float> floats when output.Column != "PredictedLabel":
                    var (answers, graph) = (ExpectedFloats(expected, output.Column, rows), floats.ToArray());
                    differences[output.Column] = MaxDifference(answers, graph);
                    if (export.Outputs.Count == 1)   // a value and nothing beside it
                        relative = MaxShare(answers, graph);
                    break;
                case Tensor<bool> bools:
                    labelMismatches = Math.Max(labelMismatches, Mismatches(
                        expected.GetColumn<bool>(output.Column).Take(rows).ToArray(), bools.ToArray()));
                    break;
                case Tensor<string> strings:
                    labelMismatches = Math.Max(labelMismatches, Mismatches(
                        expected.GetColumn<ReadOnlyMemory<char>>(output.Column).Take(rows).Select(v => v.ToString()).ToArray(),
                        strings.ToArray()));
                    break;
                case Tensor<uint> keys:
                    labelMismatches = Math.Max(labelMismatches, Mismatches(
                        expected.GetColumn<uint>(output.Column).Take(rows).ToArray(), keys.ToArray()));
                    break;
                case Tensor<float> floatLabels:
                    labelMismatches = Math.Max(labelMismatches, Mismatches(
                        expected.GetColumn<float>(output.Column).Take(rows).ToArray(), floatLabels.ToArray()));
                    break;
                default:
                    throw new InvalidOperationException(
                        $"Cannot compare output '{output.Name}' of type {actual.Value?.GetType().Name}.");
            }
        }

        return new OnnxVerificationResult
        {
            Rows = rows,
            MaxAbsDifference = differences,
            MaxRelativeDifference = relative,
            LabelMismatches = labelMismatches,
            Tolerance = tolerance,
            Runtime = SafeVersion(),
            Layered = recipe is { HasLayers: true } && layered is not null
                ? CompareLayered(recipe, layered.Transform(input), expected, byName, export, rows)
                : null,
        };
    }

    /// <summary>What a head's comparison from pictures covers, and what it does not.</summary>
    public const string FromPictures =
        "From pictures: each is preprocessed, run through the encoder in ONNX Runtime, pooled and normalized, and scored by the head graph; " +
        "the answers are compared with the model's own for the same pictures. The preprocessing on both sides is MLoop's: an implementation " +
        "elsewhere checks its own against encoder.conformance.";

    /// <summary>The head graph's scores for <paramref name="vectors"/>, one row each.</summary>
    public static float[][] RunHead(string onnxPath, IReadOnlyList<float[]> vectors)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        if (OnnxRuntimeNative.Unavailable() is { } unavailable)
            throw new InvalidOperationException(unavailable);
        if (vectors.Count == 0)
            return [];

        var width = vectors[0].Length;
        var flat = new float[vectors.Count * width];
        for (var i = 0; i < vectors.Count; i++)
            vectors[i].CopyTo(flat, i * width);
        using var options = Embedding.OnnxSessionOptions.Create();
        using var session = new InferenceSession(onnxPath, options);
        using var outputs = session.Run(
            [NamedOnnxValue.CreateFromTensor(OnnxLinearHead.InputName, new DenseTensor<float>(flat, [vectors.Count, width]))],
            [OnnxLinearHead.ScoreOutputName]);
        var scores = outputs[0].AsTensor<float>();
        var classes = scores.Dimensions[1];
        return [.. Enumerable.Range(0, vectors.Count).Select(r => Enumerable.Range(0, classes).Select(c => scores[r, c]).ToArray())];
    }

    /// <summary>
    /// Compares an exported head with the model it came from, starting from pictures: <paramref name="vectors"/> are the
    /// encoder's for the pictures <paramref name="scored"/> holds the model's own answers for, in the same order;
    /// <paramref name="classes"/> are the class names in the head's output order.
    /// </summary>
    public static OnnxVerificationResult CompareHead(
        string onnxPath, IReadOnlyList<float[]> vectors, IDataView scored, IReadOnlyList<string> classes, double tolerance = DefaultTolerance)
    {
        ArgumentNullException.ThrowIfNull(scored);
        ArgumentNullException.ThrowIfNull(classes);
        var rows = vectors.Count;
        var graph = RunHead(onnxPath, vectors);
        var expected = ExpectedFloats(scored, "Score", rows);
        var labels = scored.GetColumn<ReadOnlyMemory<char>>("PredictedLabel").Take(rows).Select(v => v.ToString()).ToArray();
        var answered = graph.Select(row => classes[Array.IndexOf(row, row.Max())]).ToArray();
        return new OnnxVerificationResult
        {
            Rows = rows,
            MaxAbsDifference = new Dictionary<string, double> { ["Score"] = MaxDifference(expected, [.. graph.SelectMany(row => row)]) },
            LabelMismatches = Mismatches(labels, answered),
            Tolerance = tolerance,
            Runtime = SafeVersion(),
            Covers = FromPictures,
        };
    }

    private static OnnxLayeredCheck CompareLayered(
        OnnxDecisionRecipe recipe, IDataView expected, IDataView modelOutputs, Dictionary<string, NamedOnnxValue> graph, OnnxExportResult export, int rows)
    {
        Tensor<T> Output<T>(string column)
        {
            var spec = export.Outputs.FirstOrDefault(o => o.Column == column)
                ?? throw new InvalidOperationException($"The graph has no '{column}' output to apply the decision rule to.");
            return graph[spec.Name].Value as Tensor<T>
                ?? throw new InvalidOperationException($"The graph's '{column}' output is not {typeof(T).Name}.");
        }

        if (recipe.Task == "multiclass-classification")
        {
            // The temperature raises each probability to the power 1/T, and below 1 that has no Lipschitz bound at zero: two scores
            // that agree to 1e-9 (the graph's 0 and the model's 9.6e-10 for a class that is never the answer) come out 0.005 apart
            // at T = 3.5. The graph's agreement with the model is the comparison above; what is checked here is that the rule, the
            // one a consumer is told to apply, gives mloop predict's answer on the model's own scores - which it either does or does not.
            var modelScore = ExpectedFloats(modelOutputs, "Score", rows);
            var width = modelScore.Length / Math.Max(rows, 1);
            var answered = Enumerable.Range(0, rows)
                .SelectMany(r => recipe.AnswerMulticlass(modelScore[(r * width)..((r + 1) * width)]))
                .ToArray();
            return new OnnxLayeredCheck
            {
                MaxAbsDifference = new Dictionary<string, double> { ["Score"] = MaxDifference(ExpectedFloats(expected, "Score", rows), answered) },
                LabelMismatches = 0,
            };
        }

        var probability = Output<float>("Probability").ToArray();
        var label = Output<bool>("PredictedLabel").ToArray();
        var answers = Enumerable.Range(0, rows).Select(r => recipe.AnswerBinary(probability[r], label[r])).ToArray();
        return new OnnxLayeredCheck
        {
            MaxAbsDifference = new Dictionary<string, double>
            {
                ["Probability"] = MaxDifference(ExpectedFloats(expected, "Probability", rows), answers.Select(a => a.Probability).ToArray()),
            },
            LabelMismatches = Mismatches(expected.GetColumn<bool>("PredictedLabel").Take(rows).ToArray(), answers.Select(a => a.Label).ToArray()),
        };
    }

    private static NamedOnnxValue Feed(OnnxTensorSpec spec, IDataView data, int rows)
    {
        var column = data.Schema.GetColumnOrNull(spec.Name)
            ?? throw new InvalidOperationException($"The data has no column '{spec.Name}' to feed the graph.");
        int[] shape = [rows, spec.Width];
        // A vector column (a merged numeric range, the loader's group of yes/no columns) and a
        // scalar one are fed the same way: rows × width values in slot order.
        return spec.ElementType switch
        {
            "float32" => NamedOnnxValue.CreateFromTensor(spec.Name, new DenseTensor<float>(Values<float>(data, column, rows), shape)),
            "float64" => NamedOnnxValue.CreateFromTensor(spec.Name, new DenseTensor<double>(Values<double>(data, column, rows), shape)),
            "bool" => NamedOnnxValue.CreateFromTensor(spec.Name, new DenseTensor<bool>(Values<bool>(data, column, rows), shape)),
            "int32" => NamedOnnxValue.CreateFromTensor(spec.Name, new DenseTensor<int>(Values<int>(data, column, rows), shape)),
            "int64" => NamedOnnxValue.CreateFromTensor(spec.Name, new DenseTensor<long>(Values<long>(data, column, rows), shape)),
            "string" => NamedOnnxValue.CreateFromTensor(spec.Name, new DenseTensor<string>(
                Values<ReadOnlyMemory<char>>(data, column, rows).Select(v => v.ToString()).ToArray(), shape)),
            _ => throw new InvalidOperationException($"Cannot feed input '{spec.Name}' of element type {spec.ElementType}."),
        };
    }

    private static T[] Values<T>(IDataView data, DataViewSchema.Column column, int rows) =>
        column.Type is VectorDataViewType
            ? data.GetColumn<VBuffer<T>>(column).Take(rows).SelectMany(b => b.DenseValues()).ToArray()
            : data.GetColumn<T>(column).Take(rows).ToArray();

    private static float[] ExpectedFloats(IDataView scored, string column, int rows) =>
        scored.Schema[column].Type is VectorDataViewType
            ? scored.GetColumn<VBuffer<float>>(column).Take(rows).SelectMany(b => b.DenseValues()).ToArray()
            : scored.GetColumn<float>(column).Take(rows).ToArray();

    private static double MaxDifference(float[] expected, float[] actual)
    {
        if (expected.Length != actual.Length)
            return double.PositiveInfinity;
        double worst = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            if (float.IsNaN(expected[i]) && float.IsNaN(actual[i]))
                continue;
            worst = Math.Max(worst, Math.Abs((double)expected[i] - actual[i]));
        }
        return worst;
    }

    // The largest difference as a share of the answer's size, which is at least the median's and at least 1: a row whose answer is near zero
    // may be the difference of two large sums.
    private static double MaxShare(float[] expected, float[] actual)
    {
        if (expected.Length != actual.Length)
            return double.PositiveInfinity;
        var sizes = expected.Where(float.IsFinite).Select(v => Math.Abs((double)v)).Order().ToArray();
        var least = Math.Max(1, sizes.Length == 0 ? 0 : sizes[sizes.Length / 2]);
        double worst = 0;
        for (var i = 0; i < expected.Length; i++)
        {
            if (expected[i].Equals(actual[i]))
                continue;
            var share = Math.Abs((double)expected[i] - actual[i]) / Math.Max(least, Math.Abs((double)expected[i]));
            worst = Math.Max(worst, double.IsNaN(share) ? double.PositiveInfinity : share);
        }
        return worst;
    }

    private static int Mismatches<T>(T[] expected, T[] actual)
    {
        if (expected.Length != actual.Length)
            return Math.Max(expected.Length, actual.Length);
        var count = 0;
        for (var i = 0; i < expected.Length; i++)
            if (!EqualityComparer<T>.Default.Equals(expected[i], actual[i]))
                count++;
        return count;
    }

    private static int CountRows(IDataView data, int cap)
    {
        var count = 0;
        using var cursor = data.GetRowCursor([]);
        while (count < cap && cursor.MoveNext())
            count++;
        return count;
    }

    private static string? SafeVersion()
    {
        try { return "onnxruntime " + OrtEnv.Instance().GetVersionString(); }
        catch (Exception) { return null; }
    }
}
