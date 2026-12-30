using System.Buffers.Binary;
using System.Text;

namespace MLoop.Core.Export;

/// <summary>Protocol-buffer wire format, the three field kinds the ONNX models written here use.</summary>
internal sealed class OnnxProtoWriter
{
    private readonly MemoryStream _stream = new();

    public ReadOnlySpan<byte> Bytes => _stream.GetBuffer().AsSpan(0, (int)_stream.Length);

    public void Int(int field, long value)
    {
        Varint((ulong)field << 3);
        Varint((ulong)value);
    }

    public void String(int field, string value) => Bytes_(field, Encoding.UTF8.GetBytes(value));

    public void Message(int field, OnnxProtoWriter message) => Bytes_(field, message.Bytes);

    public void Bytes_(int field, ReadOnlySpan<byte> value)
    {
        Varint(((ulong)field << 3) | 2);
        Varint((ulong)value.Length);
        _stream.Write(value);
    }

    /// <summary>A list of whole numbers as one field.</summary>
    public void Integers(int field, IEnumerable<int> values)
    {
        var list = new OnnxProtoWriter();
        foreach (var value in values)
            list.Varint((ulong)value);
        Bytes_(field, list.Bytes);
    }

    /// <summary>A list of numbers as one field.</summary>
    public void Floats(int field, IEnumerable<float> values)
    {
        var list = new MemoryStream();
        Span<byte> four = stackalloc byte[sizeof(float)];
        foreach (var value in values)
        {
            BinaryPrimitives.WriteSingleLittleEndian(four, value);
            list.Write(four);
        }
        Bytes_(field, list.GetBuffer().AsSpan(0, (int)list.Length));
    }

    /// <summary>Fields already in wire format.</summary>
    public void Raw(ReadOnlySpan<byte> fields) => _stream.Write(fields);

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
