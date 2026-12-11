using System.Buffers.Binary;
using System.Text;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using Microsoft.ML.Transforms;

namespace MLoop.Core.Export;

/// <summary>
/// The linear head of a classifier trained on an encoder's vectors, as numbers: a vector is multiplied by
/// <see cref="Scale"/> slot by slot, then by <see cref="Weights"/>, <see cref="Biases"/> are added, and a softmax gives one
/// probability per class.
/// </summary>
/// <param name="Dimension">The length of the vector the head reads.</param>
/// <param name="Classes">How many classes it scores.</param>
/// <param name="Scale">One factor per vector slot.</param>
/// <param name="Weights">Class by class, <see cref="Dimension"/> values each.</param>
/// <param name="Biases">One per class.</param>
public sealed record LinearHead(int Dimension, int Classes, float[] Scale, float[] Weights, float[] Biases);

/// <summary>
/// Reads the linear head out of a trained model and writes it as an ONNX graph of the default operator set only
/// (<c>Mul</c>, <c>MatMul</c>, <c>Add</c>, <c>Softmax</c>; float tensors, no strings) — a graph the runtimes that read nothing
/// but <c>ai.onnx</c> can run. ML.NET's converter is not used for it: it writes <c>ai.onnx.ml</c> operators and string tensors.
/// </summary>
/// <remarks>
/// The graph is written field by field in protocol-buffer wire format. It is five tensors and four nodes of a fixed shape, and
/// writing them here keeps the package's dependencies as they are.
/// </remarks>
public static class OnnxLinearHead
{
    /// <summary>The graph's input: the encoder's vectors, <c>[pictures, dimension]</c>.</summary>
    public const string InputName = "embedding";

    /// <summary>The graph's output: one probability per class, <c>[pictures, classes]</c>.</summary>
    public const string ScoreOutputName = "Score" + OnnxExport.OutputSuffix;

    /// <summary>The version of the default operator set the graph is written for.</summary>
    public const int OperatorSetVersion = 13;

    private const long IrVersion = 8;
    private const int FloatElementType = 1;   // TensorProto.DataType.FLOAT
    private const int IntAttributeType = 2;   // AttributeProto.AttributeType.INT

    /// <summary>
    /// The head in <paramref name="model"/>, which reads its vectors from <paramref name="vectorColumn"/>.
    /// </summary>
    /// <exception cref="OnnxExportException">
    /// The model is not a scaling followed by a maximum-entropy classifier over that column — nothing is written for a model
    /// only part of which is understood.
    /// </exception>
    public static LinearHead Read(ITransformer model, string vectorColumn)
    {
        ArgumentNullException.ThrowIfNull(model);
        NormalizingTransformer? normalizer = null;
        MaximumEntropyModelParameters? parameters = null;
        string? featureColumn = null;
        foreach (var step in Flatten(model))
        {
            switch (step)
            {
                // The encoding in front of the head, and the two label mappings around it, are not part of the arithmetic.
                case Models.ImageEncodingLayer or ValueToKeyMappingTransformer or KeyToValueMappingTransformer:
                    break;
                case NormalizingTransformer n when normalizer is null:
                    normalizer = n;
                    break;
                case ISingleFeaturePredictionTransformer<object> { Model: MaximumEntropyModelParameters p } prediction when parameters is null:
                    (parameters, featureColumn) = (p, prediction.FeatureColumnName);
                    break;
                case IEnumerable<ITransformer>:
                    break;
                default:
                    throw Refuse($"it has a step the head's graph does not express ({step.GetType().Name})");
            }
        }
        if (normalizer is null || parameters is null)
            throw Refuse("it is not a scaling followed by a maximum-entropy classifier");

        if (normalizer.GetNormalizerModelParameters(0) is not NormalizingTransformer.AffineNormalizerModelParameters<System.Collections.Immutable.ImmutableArray<float>> affine)
            throw Refuse("its scaling is not one factor per vector slot");
        var scale = affine.Scale.ToArray();
        if (!affine.Offset.IsDefaultOrEmpty && affine.Offset.Any(o => o != 0f))
            throw Refuse("its scaling shifts the vector as well as scaling it");
        if (!ScalesInto(normalizer, vectorColumn, scale.Length, featureColumn))
            throw Refuse($"its scaling does not read '{vectorColumn}' into the classifier's features");

        VBuffer<float>[] rows = [];
        parameters.GetWeights(ref rows, out var classes);
        var biases = parameters.GetBiases().ToArray();
        var dimension = scale.Length;
        if (classes < 2 || rows.Length != classes || biases.Length != classes || rows.Any(r => r.Length != dimension))
            throw Refuse("its classifier's weights do not have one row per class over the vector's slots");

        var weights = new float[classes * dimension];
        for (var c = 0; c < classes; c++)
            rows[c].DenseValues().ToArray().CopyTo(weights, c * dimension);
        if (!scale.All(float.IsFinite) || !weights.All(float.IsFinite) || !biases.All(float.IsFinite))
            throw Refuse("its head holds a value that is not a finite number");

        return new LinearHead(dimension, classes, scale, weights, biases);
    }

    /// <summary>Writes <paramref name="head"/> as an ONNX model to <paramref name="destination"/>.</summary>
    public static void Write(LinearHead head, Stream destination)
    {
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(destination);

        // MatMul reads [pictures, dimension] x [dimension, classes]: the weights go in transposed.
        var transposed = new float[head.Weights.Length];
        for (var c = 0; c < head.Classes; c++)
            for (var d = 0; d < head.Dimension; d++)
                transposed[d * head.Classes + c] = head.Weights[c * head.Dimension + d];

        var graph = new ProtoWriter();
        graph.Message(1, Node("Mul", "scaled", [InputName, "scale"], "scaled"));
        graph.Message(1, Node("MatMul", "weighted", ["scaled", "weights"], "weighted"));
        graph.Message(1, Node("Add", "logits", ["weighted", "biases"], "logits"));
        graph.Message(1, Node("Softmax", "score", ["logits"], ScoreOutputName, axis: 1));
        graph.String(2, "linear_head");
        graph.Message(5, Tensor("scale", [head.Dimension], head.Scale));
        graph.Message(5, Tensor("weights", [head.Dimension, head.Classes], transposed));
        graph.Message(5, Tensor("biases", [head.Classes], head.Biases));
        graph.Message(11, ValueInfo(InputName, head.Dimension));
        graph.Message(12, ValueInfo(ScoreOutputName, head.Classes));

        var opset = new ProtoWriter();
        opset.Int(2, OperatorSetVersion);   // the default domain is the empty string, which is not written

        var model = new ProtoWriter();
        model.Int(1, IrVersion);
        model.String(2, "mloop");
        model.Message(7, graph);
        model.Message(8, opset);
        destination.Write(model.Bytes);
    }

    private static ProtoWriter Node(string operation, string name, string[] inputs, string output, int? axis = null)
    {
        var node = new ProtoWriter();
        foreach (var input in inputs)
            node.String(1, input);
        node.String(2, output);
        node.String(3, name);
        node.String(4, operation);
        if (axis is { } value)
        {
            var attribute = new ProtoWriter();
            attribute.String(1, "axis");
            attribute.Int(3, value);
            attribute.Int(20, IntAttributeType);
            node.Message(5, attribute);
        }
        return node;
    }

    private static ProtoWriter Tensor(string name, long[] dimensions, float[] values)
    {
        var tensor = new ProtoWriter();
        foreach (var dimension in dimensions)
            tensor.Int(1, dimension);
        tensor.Int(2, FloatElementType);
        tensor.String(8, name);
        var raw = new byte[values.Length * sizeof(float)];
        for (var i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * sizeof(float)), values[i]);
        tensor.Bytes_(9, raw);
        return tensor;
    }

    // A float tensor of [pictures, width]: the first dimension is named, not fixed.
    private static ProtoWriter ValueInfo(string name, int width)
    {
        var rows = new ProtoWriter();
        rows.String(2, "pictures");
        var columns = new ProtoWriter();
        columns.Int(1, width);
        var shape = new ProtoWriter();
        shape.Message(1, rows);
        shape.Message(1, columns);
        var tensor = new ProtoWriter();
        tensor.Int(1, FloatElementType);
        tensor.Message(2, shape);
        var type = new ProtoWriter();
        type.Message(1, tensor);
        var info = new ProtoWriter();
        info.String(1, name);
        info.Message(2, type);
        return info;
    }

    // Whether the scaling, given the vector column alone, makes the column the classifier reads.
    private static bool ScalesInto(NormalizingTransformer normalizer, string vectorColumn, int dimension, string? featureColumn)
    {
        var schema = new DataViewSchema.Builder();
        schema.AddColumn(vectorColumn, new VectorDataViewType(NumberDataViewType.Single, dimension));
        try
        {
            return featureColumn is not null && normalizer.GetOutputSchema(schema.ToSchema()).GetColumnOrNull(featureColumn) is not null;
        }
        catch (Exception)
        {
            return false;
        }
    }

    private static OnnxExportException Refuse(string why) =>
        new($"This model cannot be exported to ONNX: {why}; the export writes the head of an image classifier trained through an image encoder.");

    private static IEnumerable<ITransformer> Flatten(ITransformer transformer)
    {
        yield return transformer;
        if (transformer is IEnumerable<ITransformer> chain)
        {
            foreach (var inner in chain)
            {
                foreach (var step in Flatten(inner))
                    yield return step;
            }
        }
    }

    /// <summary>Protocol-buffer wire format, the three field kinds an ONNX model of this shape uses.</summary>
    private sealed class ProtoWriter
    {
        private readonly MemoryStream _stream = new();

        public ReadOnlySpan<byte> Bytes => _stream.GetBuffer().AsSpan(0, (int)_stream.Length);

        public void Int(int field, long value)
        {
            Varint((ulong)field << 3);
            Varint((ulong)value);
        }

        public void String(int field, string value) => Bytes_(field, Encoding.UTF8.GetBytes(value));

        public void Message(int field, ProtoWriter message) => Bytes_(field, message.Bytes);

        public void Bytes_(int field, ReadOnlySpan<byte> value)
        {
            Varint(((ulong)field << 3) | 2);
            Varint((ulong)value.Length);
            _stream.Write(value);
        }

        private void Varint(ulong value)
        {
            while (value >= 0x80)
            {
                _stream.WriteByte((byte)(value | 0x80));
                value >>= 7;
            }
            _stream.WriteByte((byte)value);
        }
    }
}
