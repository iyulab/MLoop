using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace MLoop.Search.Networks;

/// <summary>
/// The few array operations a small network needs. Every one works element by element — no sum runs across a vector register —
/// so the answer does not depend on how wide the machine's registers are.
/// </summary>
internal static class Kernels
{
    /// <summary><c>c = a · b</c> for a of rows × inner, b of inner × columns, all row by row.</summary>
    public static void Multiply(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int rows, int inner, int columns)
    {
        c[..(rows * columns)].Clear();
        for (var i = 0; i < rows; i++)
            AddCombination(a.Slice(i * inner, inner), b, c.Slice(i * columns, columns), columns);
    }

    /// <summary><c>c += aᵀ · b</c> for a of rows × left, b of rows × columns: the gradient of a layer's weights.</summary>
    public static void AddTransposedMultiply(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int rows, int left, int columns)
    {
        // Four rows at a time, so each weight is read and written once for four of them.
        var i = 0;
        for (; i + 4 <= rows; i += 4)
        {
            var b0 = b.Slice(i * columns, columns);
            var b1 = b.Slice((i + 1) * columns, columns);
            var b2 = b.Slice((i + 2) * columns, columns);
            var b3 = b.Slice((i + 3) * columns, columns);
            for (var j = 0; j < left; j++)
                AddFour(c.Slice(j * columns, columns), b0, a[i * left + j], b1, a[(i + 1) * left + j], b2, a[(i + 2) * left + j], b3, a[(i + 3) * left + j]);
        }
        for (; i < rows; i++)
        {
            for (var j = 0; j < left; j++)
                AddOne(c.Slice(j * columns, columns), b.Slice(i * columns, columns), a[i * left + j]);
        }
    }

    /// <summary><c>to = fromᵀ</c>.</summary>
    public static void Transpose(ReadOnlySpan<float> from, Span<float> to, int rows, int columns)
    {
        const int block = 16;
        for (var i0 = 0; i0 < rows; i0 += block)
        {
            for (var j0 = 0; j0 < columns; j0 += block)
            {
                for (var i = i0; i < Math.Min(i0 + block, rows); i++)
                {
                    for (var j = j0; j < Math.Min(j0 + block, columns); j++)
                        to[j * rows + i] = from[i * columns + j];
                }
            }
        }
    }

    // c += Σ weights[k] · rows[k]
    private static void AddCombination(ReadOnlySpan<float> weights, ReadOnlySpan<float> rows, Span<float> c, int columns)
    {
        var k = 0;
        for (; k + 4 <= weights.Length; k += 4)
        {
            AddFour(c, rows.Slice(k * columns, columns), weights[k], rows.Slice((k + 1) * columns, columns), weights[k + 1],
                rows.Slice((k + 2) * columns, columns), weights[k + 2], rows.Slice((k + 3) * columns, columns), weights[k + 3]);
        }
        for (; k < weights.Length; k++)
            AddOne(c, rows.Slice(k * columns, columns), weights[k]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddFour(
        Span<float> c, ReadOnlySpan<float> x0, float w0, ReadOnlySpan<float> x1, float w1, ReadOnlySpan<float> x2, float w2, ReadOnlySpan<float> x3, float w3)
    {
        ref var to = ref MemoryMarshal.GetReference(c);
        ref var r0 = ref MemoryMarshal.GetReference(x0);
        ref var r1 = ref MemoryMarshal.GetReference(x1);
        ref var r2 = ref MemoryMarshal.GetReference(x2);
        ref var r3 = ref MemoryMarshal.GetReference(x3);
        Vector<float> v0 = new(w0), v1 = new(w1), v2 = new(w2), v3 = new(w3);
        nuint i = 0, n = (nuint)c.Length, step = (nuint)Vector<float>.Count;
        for (; i + step <= n; i += step)
        {
            var sum = Vector.LoadUnsafe(ref to, i);
            sum = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref r0, i), v0, sum);
            sum = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref r1, i), v1, sum);
            sum = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref r2, i), v2, sum);
            sum = Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref r3, i), v3, sum);
            sum.StoreUnsafe(ref to, i);
        }
        for (; i < n; i++)
        {
            ref var at = ref Unsafe.Add(ref to, i);
            at = MathF.FusedMultiplyAdd(Unsafe.Add(ref r3, i), w3, MathF.FusedMultiplyAdd(Unsafe.Add(ref r2, i), w2,
                MathF.FusedMultiplyAdd(Unsafe.Add(ref r1, i), w1, MathF.FusedMultiplyAdd(Unsafe.Add(ref r0, i), w0, at))));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddOne(Span<float> c, ReadOnlySpan<float> x, float w)
    {
        ref var to = ref MemoryMarshal.GetReference(c);
        ref var from = ref MemoryMarshal.GetReference(x);
        var v = new Vector<float>(w);
        nuint i = 0, n = (nuint)c.Length, step = (nuint)Vector<float>.Count;
        for (; i + step <= n; i += step)
            Vector.FusedMultiplyAdd(Vector.LoadUnsafe(ref from, i), v, Vector.LoadUnsafe(ref to, i)).StoreUnsafe(ref to, i);
        for (; i < n; i++)
        {
            ref var at = ref Unsafe.Add(ref to, i);
            at = MathF.FusedMultiplyAdd(Unsafe.Add(ref from, i), w, at);
        }
    }

    /// <summary><c>x = x · scale + add</c>.</summary>
    public static void ScaleAndAdd(Span<float> x, float scale, ReadOnlySpan<float> add)
    {
        var i = 0;
        for (var by = new Vector<float>(scale); i + Vector<float>.Count <= x.Length; i += Vector<float>.Count)
            (new Vector<float>(x[i..]) * by + new Vector<float>(add[i..])).CopyTo(x[i..]);
        for (; i < x.Length; i++)
            x[i] = x[i] * scale + add[i];
    }

    /// <summary><c>x += add</c>.</summary>
    public static void Add(Span<float> x, ReadOnlySpan<float> add)
    {
        var i = 0;
        for (; i + Vector<float>.Count <= x.Length; i += Vector<float>.Count)
            (new Vector<float>(x[i..]) + new Vector<float>(add[i..])).CopyTo(x[i..]);
        for (; i < x.Length; i++)
            x[i] += add[i];
    }

    /// <summary><c>x *= scale</c>.</summary>
    public static void Scale(Span<float> x, float scale)
    {
        var i = 0;
        for (var by = new Vector<float>(scale); i + Vector<float>.Count <= x.Length; i += Vector<float>.Count)
            (new Vector<float>(x[i..]) * by).CopyTo(x[i..]);
        for (; i < x.Length; i++)
            x[i] *= scale;
    }

    /// <summary><c>x *= by</c>, value by value.</summary>
    public static void MultiplyBy(Span<float> x, ReadOnlySpan<float> by)
    {
        var i = 0;
        for (; i + Vector<float>.Count <= x.Length; i += Vector<float>.Count)
            (new Vector<float>(x[i..]) * new Vector<float>(by[i..])).CopyTo(x[i..]);
        for (; i < x.Length; i++)
            x[i] *= by[i];
    }

    /// <summary>One Adam step on <paramref name="weights"/>, for a gradient that comes in four parts; each weight has its own share of the rate.</summary>
    public static void Adam(
        Span<float> weights, ReadOnlySpan<float> g0, ReadOnlySpan<float> g1, ReadOnlySpan<float> g2, ReadOnlySpan<float> g3,
        Span<float> first, Span<float> second, ReadOnlySpan<float> rates, float firstKept, float secondKept, float firstScale, float secondScale)
    {
        const float Tiny = 1e-8f;
        var i = 0;
        var width = Vector<float>.Count;
        Vector<float> keep1 = new(firstKept), add1 = new(1 - firstKept), keep2 = new(secondKept), add2 = new(1 - secondKept),
            scale1 = new(firstScale), scale2 = new(secondScale), tiny = new(Tiny);
        for (; i + width <= weights.Length; i += width)
        {
            var g = new Vector<float>(g0[i..]) + new Vector<float>(g1[i..]) + new Vector<float>(g2[i..]) + new Vector<float>(g3[i..]);
            var m = new Vector<float>(first[i..]) * keep1 + g * add1;
            var v = new Vector<float>(second[i..]) * keep2 + g * g * add2;
            m.CopyTo(first[i..]);
            v.CopyTo(second[i..]);
            (new Vector<float>(weights[i..]) - m * scale1 * new Vector<float>(rates[i..]) / (Vector.SquareRoot(v * scale2) + tiny)).CopyTo(weights[i..]);
        }
        for (; i < weights.Length; i++)
        {
            var g = g0[i] + g1[i] + g2[i] + g3[i];
            first[i] = first[i] * firstKept + g * (1 - firstKept);
            second[i] = second[i] * secondKept + g * g * (1 - secondKept);
            weights[i] -= first[i] * firstScale * rates[i] / (MathF.Sqrt(second[i] * secondScale) + Tiny);
        }
    }

    /// <summary>
    /// The mish of each value, <c>x · tanh(ln(1 + eˣ))</c>, in place; its slope there goes to <paramref name="slope"/> when that is not empty.
    /// </summary>
    public static void Mish(Span<float> x, Span<float> slope)
    {
        var i = 0;
        var width = Vector<float>.Count;
        for (; i + width <= x.Length; i += width)
        {
            var (value, rise) = Mish(new Vector<float>(x[i..]));
            value.CopyTo(x[i..]);
            if (!slope.IsEmpty)
                rise.CopyTo(slope[i..]);
        }
        if (i == x.Length)
            return;
        // The last few go through the same vector arithmetic, so a value does not depend on its position.
        Span<float> tail = stackalloc float[width];
        tail.Clear();
        x[i..].CopyTo(tail);
        var (last, lastRise) = Mish(new Vector<float>(tail));
        last.CopyTo(tail);
        tail[..(x.Length - i)].CopyTo(x[i..]);
        if (slope.IsEmpty)
            return;
        lastRise.CopyTo(tail);
        tail[..(x.Length - i)].CopyTo(slope[i..]);
    }

    private static (Vector<float> Value, Vector<float> Slope) Mish(Vector<float> x)
    {
        // Past ±20 the exponential no longer changes the answer, and unbounded it would overflow.
        var e = Vector.Exp(Vector.Min(Vector.Max(x, new Vector<float>(-NetworkParameters.WildestExponent)), new Vector<float>(NetworkParameters.WildestExponent)));
        var squared = (Vector<float>.One + e) * (Vector<float>.One + e);
        var tanh = (squared - Vector<float>.One) / (squared + Vector<float>.One);
        var sigmoid = e / (Vector<float>.One + e);
        return (x * tanh, tanh + x * sigmoid * (Vector<float>.One - tanh * tanh));
    }
}
