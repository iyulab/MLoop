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
