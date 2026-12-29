using System.Buffers.Binary;

namespace MLoop.Core.Export;

/// <summary>The pieces of an ONNX graph written here beside what ML.NET's converter writes, and the fields of a graph that is there.</summary>
internal static class OnnxGraph
{
    public const int FloatType = 1;
    public const int StringType = 8;
    public const int BoolType = 9;

    /// <summary>The fields of a message by their numbers in the format's own definition.</summary>
    public const int ModelGraph = 7, GraphNode = 1, GraphInitializer = 5, GraphOutput = 12;

    private const int IntAttribute = 2;

    /// <summary>A field of a message: its number, where it starts, where its value starts and where it ends.</summary>
    public readonly record struct Field(int Number, int Start, int ValueStart, int End);

    /// <summary>The top-level fields of a protocol-buffer message.</summary>
    public static List<Field> Fields(ReadOnlySpan<byte> message)
    {
        var fields = new List<Field>();
        var at = 0;
        while (at < message.Length)
        {
            var start = at;
            var key = Varint(message, ref at);
            var value = at;
            switch (key & 7)
            {
                case 0: Varint(message, ref at); break;
                case 1: at += 8; break;
                case 2:
                    var length = Varint(message, ref at);
                    value = at;
                    at = checked(at + (int)length);
                    break;
                case 5: at += 4; break;
                default: throw new InvalidDataException($"The converted graph has a field of an unknown wire type ({key & 7}).");
            }
            if (at > message.Length)
                throw new InvalidDataException("The converted graph ends inside a field.");
            fields.Add(new Field((int)(key >> 3), start, value, at));
        }
        return fields;
    }

    /// <summary><paramref name="model"/> with its graph written again by <paramref name="graph"/>, which is given the graph as it is.</summary>
    public static byte[] Rewrite(ReadOnlySpan<byte> model, Func<byte[], OnnxProtoWriter> graph)
    {
        var written = new OnnxProtoWriter();
        foreach (var field in Fields(model))
        {
            if (field.Number == ModelGraph)
                written.Message(ModelGraph, graph(model[field.ValueStart..field.End].ToArray()));
            else
                written.Raw(model[field.Start..field.End]);
        }
        return written.Bytes.ToArray();
    }

    private static ulong Varint(ReadOnlySpan<byte> message, ref int at)
    {
        ulong value = 0;
        for (var shift = 0; shift < 64; shift += 7)
        {
            var part = message[at++];
            value |= (ulong)(part & 0x7F) << shift;
            if (part < 0x80)
                return value;
        }
        throw new InvalidDataException("The converted graph has a number that does not end.");
    }

    public static OnnxProtoWriter Node(string operation, string name, string[] inputs, string output, (string Name, long Value)[]? attributes = null)
    {
        var node = new OnnxProtoWriter();
        foreach (var input in inputs)
            node.String(1, input);
        node.String(2, output);
        node.String(3, name);
        node.String(4, operation);
        foreach (var (attribute, value) in attributes ?? [])
        {
            var written = new OnnxProtoWriter();
            written.String(1, attribute);
            written.Int(3, value);
            written.Int(20, IntAttribute);
            node.Message(5, written);
        }
        return node;
    }

    public static OnnxProtoWriter Floats(string name, long[] dimensions, float[] values)
    {
        var tensor = new OnnxProtoWriter();
        foreach (var dimension in dimensions)
            tensor.Int(1, dimension);
        tensor.Int(2, FloatType);
        tensor.String(8, name);
        var raw = new byte[values.Length * sizeof(float)];
        for (var i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * sizeof(float)), values[i]);
        tensor.Bytes_(9, raw);
        return tensor;
    }

    public static OnnxProtoWriter Strings(string name, string[] values)
    {
        var tensor = new OnnxProtoWriter();
        tensor.Int(1, values.Length);
        tensor.Int(2, StringType);
        foreach (var value in values)
            tensor.String(6, value);
        tensor.String(8, name);
        return tensor;
    }

    public static OnnxProtoWriter ValueInfo(string name, int type, int width)
    {
        var rows = new OnnxProtoWriter();
        rows.String(2, "rows");
        var columns = new OnnxProtoWriter();
        columns.Int(1, width);
        var shape = new OnnxProtoWriter();
        shape.Message(1, rows);
        shape.Message(1, columns);
        var tensor = new OnnxProtoWriter();
        tensor.Int(1, type);
        tensor.Message(2, shape);
        var typed = new OnnxProtoWriter();
        typed.Message(1, tensor);
        var info = new OnnxProtoWriter();
        info.String(1, name);
        info.Message(2, typed);
        return info;
    }
}
