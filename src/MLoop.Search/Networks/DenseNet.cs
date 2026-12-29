using System.Runtime.InteropServices;

namespace MLoop.Search.Networks;

/// <summary>What a small network is trained with.</summary>
/// <param name="Width">Units of each hidden layer.</param>
/// <param name="Layers">Hidden layers.</param>
/// <param name="LearningRate">The top of the learning-rate schedule.</param>
/// <param name="Steps">Batches read, whatever the rows: a table's rows are gone over as often as that takes.</param>
/// <param name="Seed">Draws the starting weights and the order of the rows.</param>
public sealed record NetworkOptions(int Width = 256, int Layers = 3, double LearningRate = 0.07, int Steps = 1500, int Seed = 1);

/// <summary>
/// A fully connected network that answers a number: inputs brought to one scale, a factor per input, hidden layers of mish units, one output.
/// </summary>
/// <remarks>
/// The recipe is RealMLP's in its simple form (Holzmüller et al., 2024): each input less its median, over its middle half, and softly bounded, so
/// a wild value cannot take over; a learned factor per input at a higher learning rate, which lets the net drop a column; weights kept at unit
/// scale and divided by the square root of the inputs; a learning rate that rises and falls four times. The label is standardized, and an answer
/// stays inside the labels the net was shown.
/// <para>
/// A batch is worked in a fixed number of shares, so the sums are made in the same order and the model is the same however many processors there are.
/// </para>
/// </remarks>
internal sealed class DenseNet
{
    private const int BatchRows = 256;
    private const int Shares = 4;
    private const float Bound = NetworkParameters.Bound;
    private const float ScaleRate = 6f, BiasRate = 0.1f;
    private const float Momentum = 0.9f, SquareMomentum = 0.95f;

    private readonly int _inputs, _width, _layers;
    private readonly float[] _centre, _spread;   // per input
    private readonly float[] _weights;           // the factors, then each layer's weights and biases
    private readonly float _labelMean, _labelSpread, _lowest, _highest;

    private DenseNet(int inputs, int width, int layers, float[] centre, float[] spread, float[] weights, float labelMean, float labelSpread, float lowest, float highest)
        => (_inputs, _width, _layers, _centre, _spread, _weights, _labelMean, _labelSpread, _lowest, _highest)
            = (inputs, width, layers, centre, spread, weights, labelMean, labelSpread, lowest, highest);

    /// <summary>The number of inputs a row must have.</summary>
    public int Inputs => _inputs;

    // A layer's place among the weights: its matrix of From × To, then To biases.
    private readonly record struct Layer(int Weights, int Biases, int From, int To)
    {
        public float Scale => 1f / MathF.Sqrt(From);
    }

    private static Layer[] LayersOf(int inputs, int width, int hidden)
    {
        var layers = new Layer[hidden + 1];
        var at = inputs;
        for (var i = 0; i <= hidden; i++)
        {
            var from = i == 0 ? inputs : width;
            var to = i == hidden ? 1 : width;
            layers[i] = new Layer(at, at + from * to, from, to);
            at += from * to + to;
        }
        return layers;
    }

    /// <summary>Trains a net on rows laid end to end in <paramref name="x"/>.</summary>
    /// <param name="x">The features, <paramref name="inputs"/> a row; brought to the net's scale in place.</param>
    /// <param name="inputs">Features a row.</param>
    /// <param name="y">The labels.</param>
    /// <param name="rowWeights">What each row weighs, or null.</param>
    /// <param name="options">How to train.</param>
    /// <param name="cancellationToken">Stops the training between two steps.</param>
    public static DenseNet Train(float[] x, int inputs, float[] y, float[]? rowWeights, NetworkOptions options, CancellationToken cancellationToken = default)
    {
        var rows = y.Length;
        var (centre, spread) = Scales(x, inputs, rows);
        for (var i = 0; i < rows; i++)
            Prepare(x.AsSpan(i * inputs, inputs), centre, spread);

        double sum = 0, squares = 0, total = 0;
        for (var i = 0; i < rows; i++)
        {
            double w = rowWeights?[i] ?? 1;
            total += w;
            sum += w * y[i];
            squares += w * y[i] * y[i];
        }
        var mean = sum / total;
        var deviation = Math.Sqrt(Math.Max(squares / total - mean * mean, 0));
        if (!(deviation > 0))
            deviation = 1;
        var meanWeight = (float)(total / rows);

        var random = new Random(options.Seed);
        var layers = LayersOf(inputs, options.Width, options.Layers);
        var weights = new float[layers[^1].Biases + 1];
        var rates = new float[weights.Length];
        weights.AsSpan(0, inputs).Fill(1f);
        rates.AsSpan(0, inputs).Fill(ScaleRate);
        foreach (var layer in layers)
        {
            rates.AsSpan(layer.Weights, layer.From * layer.To).Fill(1f);
            rates.AsSpan(layer.Biases, layer.To).Fill(BiasRate);
            if (layer.To == 1)
                continue;   // the output starts at zero: the first answer is the mean
            foreach (ref var w in weights.AsSpan(layer.Weights, layer.From * layer.To + layer.To))
                w = Normal(random);
        }

        var batch = Math.Min(BatchRows, rows);
        var shares = Enumerable.Range(0, Shares).Select(_ => new Workspace(inputs, options.Width, options.Layers, (batch + Shares - 1) / Shares, weights.Length)).ToArray();
        var transposed = layers.Select(l => new float[l.From * l.To]).ToArray();
        var first = new float[weights.Length];
        var second = new float[weights.Length];
        var order = Enumerable.Range(0, rows).ToArray();
        var next = rows;
        double firstLeft = 1, secondLeft = 1;
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = Math.Min(Shares, Environment.ProcessorCount) };
        for (var step = 0; step < options.Steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (next + batch > rows)
            {
                random.Shuffle(order);
                next = 0;
            }
            var from = next;
            next += batch;
            // The first layer's inputs need no gradient but the factors', which are read through its weights like any other layer's.
            for (var l = 0; l < layers.Length; l++)
                Kernels.Transpose(weights.AsSpan(layers[l].Weights, layers[l].From * layers[l].To), transposed[l], layers[l].From, layers[l].To);

            Parallel.For(0, Shares, parallel, s =>
            {
                var start = batch * s / Shares;
                var count = batch * (s + 1) / Shares - start;
                shares[s].Gradient.AsSpan().Clear();
                if (count > 0)
                    shares[s].Learn(x, y, rowWeights, order.AsSpan(from + start, count), weights, layers, transposed, (float)mean, (float)deviation, 2f / (batch * meanWeight));
            });

            var rate = options.LearningRate * Schedule((double)step / options.Steps);
            firstLeft *= Momentum;
            secondLeft *= SquareMomentum;
            var firstScale = (float)(rate / (1 - firstLeft));
            var secondScale = (float)(1 / (1 - secondLeft));
            var (g0, g1, g2, g3) = (shares[0].Gradient, shares[1].Gradient, shares[2].Gradient, shares[3].Gradient);
            const int Piece = 16_384;
            Parallel.For(0, (weights.Length + Piece - 1) / Piece, parallel, p =>
            {
                var end = Math.Min((p + 1) * Piece, weights.Length);
                Kernels.Adam(weights.AsSpan((p * Piece)..end), g0.AsSpan((p * Piece)..end), g1.AsSpan((p * Piece)..end), g2.AsSpan((p * Piece)..end), g3.AsSpan((p * Piece)..end),
                    first.AsSpan((p * Piece)..end), second.AsSpan((p * Piece)..end), rates.AsSpan((p * Piece)..end), Momentum, SquareMomentum, firstScale, secondScale);
            });
        }
        return new DenseNet(inputs, options.Width, options.Layers, centre, spread, weights, (float)mean, (float)deviation, y.Min(), y.Max());
    }

    /// <summary>The learning rate's share of its top at a point of the training: up and down four times, each time slower.</summary>
    private static double Schedule(double done) => 0.5 * (1 - Math.Cos(2 * Math.PI * Math.Log2(1 + 15 * done)));

    private static float Normal(Random random)
        => (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));

    // Each input's median, and one over the width of its middle half - or, where that is nothing, two over its whole width; 0 for a constant.
    private static (float[] Centre, float[] Spread) Scales(float[] x, int inputs, int rows)
    {
        var centre = new float[inputs];
        var spread = new float[inputs];
        Parallel.For(0, inputs, () => new float[rows], (j, _, column) =>
        {
            var n = 0;
            for (var i = 0; i < rows; i++)
            {
                if (float.IsFinite(x[i * inputs + j]))
                    column[n++] = x[i * inputs + j];
            }
            if (n == 0)
                return column;
            var values = column.AsSpan(0, n);
            values.Sort();
            centre[j] = Quantile(values, 0.5);
            var middle = Quantile(values, 0.75) - Quantile(values, 0.25);
            var whole = values[^1] - values[0];
            spread[j] = middle > 0 ? 1 / middle : whole > 0 ? 2 / whole : 0;
            if (!float.IsFinite(spread[j]))
                spread[j] = 0;
            return column;
        }, _ => { });
        return (centre, spread);
    }

    private static float Quantile(ReadOnlySpan<float> sorted, double at)
    {
        var place = at * (sorted.Length - 1);
        var below = (int)place;
        var above = Math.Min(below + 1, sorted.Length - 1);
        return (float)(sorted[below] + (place - below) * ((double)sorted[above] - sorted[below]));
    }

    // To the net's scale; a missing value to the median.
    private static void Prepare(Span<float> row, float[] centre, float[] spread)
    {
        for (var j = 0; j < row.Length; j++)
        {
            var z = Math.Clamp((row[j] - centre[j]) * spread[j], -NetworkParameters.WildestInput, NetworkParameters.WildestInput);
            row[j] = float.IsNaN(z) ? 0 : z / MathF.Sqrt(1 + z / Bound * (z / Bound));
        }
    }

    /// <summary>A reader of rows, with its own room to work in; one per thread.</summary>
    public Func<ReadOnlySpan<float>, float> Reader()
    {
        var layers = LayersOf(_inputs, _width, _layers);
        var input = new float[_inputs];
        var now = new float[Math.Max(_width, 1)];
        var then = new float[Math.Max(_width, 1)];
        return row =>
        {
            row.CopyTo(input);
            Prepare(input, _centre, _spread);
            for (var j = 0; j < input.Length; j++)
                input[j] *= _weights[j];
            var from = input;
            foreach (var layer in layers)
            {
                var to = ReferenceEquals(from, now) ? then : now;
                Forward(from, to, _weights, layer, 1);
                if (layer.To > 1 || !layer.Equals(layers[^1]))
                    Kernels.Mish(to.AsSpan(0, layer.To), default);
                from = to;
            }
            return Math.Clamp(from[0] * _labelSpread + _labelMean, _lowest, _highest);
        };
    }

    private static void Forward(float[] from, float[] to, float[] weights, Layer layer, int rows)
    {
        Kernels.Multiply(from, weights.AsSpan(layer.Weights, layer.From * layer.To), to, rows, layer.From, layer.To);
        var scale = layer.Scale;
        var biases = weights.AsSpan(layer.Biases, layer.To);
        for (var i = 0; i < rows; i++)
            Kernels.ScaleAndAdd(to.AsSpan(i * layer.To, layer.To), scale, biases);
    }

    // What one share of a batch works in.
    private sealed class Workspace(int inputs, int width, int hidden, int rows, int weightCount)
    {
        public readonly float[] Gradient = new float[weightCount];
        private readonly float[] _raw = new float[rows * inputs];
        private readonly float[] _scaled = new float[rows * inputs];
        private readonly float[] _back = new float[rows * inputs];
        private readonly float[][] _values = [.. Enumerable.Range(0, hidden + 1).Select(i => new float[rows * (i == hidden ? 1 : width)])];
        private readonly float[][] _slopes = [.. Enumerable.Range(0, hidden).Select(_ => new float[rows * width])];
        private readonly float[][] _errors = [.. Enumerable.Range(0, hidden + 1).Select(i => new float[rows * (i == hidden ? 1 : width)])];

        public void Learn(
            float[] x, float[] y, float[]? rowWeights, ReadOnlySpan<int> order, float[] weights, Layer[] layers, float[][] transposed, float mean, float deviation, float scale)
        {
            var n = order.Length;
            for (var i = 0; i < n; i++)
            {
                x.AsSpan(order[i] * inputs, inputs).CopyTo(_raw.AsSpan(i * inputs));
                for (var j = 0; j < inputs; j++)
                    _scaled[i * inputs + j] = _raw[i * inputs + j] * weights[j];
            }
            for (var l = 0; l < layers.Length; l++)
            {
                Forward(l == 0 ? _scaled : _values[l - 1], _values[l], weights, layers[l], n);
                if (l < hidden)
                    Kernels.Mish(_values[l].AsSpan(0, n * width), _slopes[l].AsSpan(0, n * width));
            }
            for (var i = 0; i < n; i++)
                _errors[hidden][i] = (_values[hidden][i] - (y[order[i]] - mean) / deviation) * scale * (rowWeights?[order[i]] ?? 1f);

            for (var l = layers.Length - 1; l >= 0; l--)
            {
                var layer = layers[l];
                var error = _errors[l];
                var below = l == 0 ? _scaled : _values[l - 1];
                var biases = Gradient.AsSpan(layer.Biases, layer.To);
                for (var i = 0; i < n; i++)
                    Kernels.Add(biases, error.AsSpan(i * layer.To, layer.To));
                // The layer's own scale, once on the errors: it is in the gradient of the weights and of what is below.
                Kernels.Scale(error.AsSpan(0, n * layer.To), layer.Scale);
                Kernels.AddTransposedMultiply(below, error, Gradient.AsSpan(layer.Weights, layer.From * layer.To), n, layer.From, layer.To);
                var down = l == 0 ? _back : _errors[l - 1];
                Kernels.Multiply(error, transposed[l], down, n, layer.To, layer.From);
                if (l > 0)
                    Kernels.MultiplyBy(down.AsSpan(0, n * width), _slopes[l - 1].AsSpan(0, n * width));
            }
            for (var i = 0; i < n; i++)
            {
                for (var j = 0; j < inputs; j++)
                    Gradient[j] += _back[i * inputs + j] * _raw[i * inputs + j];
            }
        }
    }

    /// <summary>What the net computes, taken apart.</summary>
    public NetworkParameters Parameters() => new()
    {
        Centre = [.. _centre],
        Spread = [.. _spread],
        Factors = _weights[.._inputs],
        Layers = [.. LayersOf(_inputs, _width, _layers).Select(l => new NetworkLayer(
            l.From, l.To, _weights[l.Weights..(l.Weights + l.From * l.To)], _weights[l.Biases..(l.Biases + l.To)], l.Scale))],
        LabelSpread = _labelSpread,
        LabelMean = _labelMean,
        Lowest = _lowest,
        Highest = _highest,
    };

    /// <summary>The net as text: base64 of its numbers.</summary>
    public string Write()
    {
        int[] shape = [1, _inputs, _width, _layers];
        float[] label = [_labelMean, _labelSpread, _lowest, _highest];
        using var stream = new MemoryStream();
        stream.Write(MemoryMarshal.AsBytes<int>(shape));
        foreach (var numbers in new[] { label, _centre, _spread, _weights })
            stream.Write(MemoryMarshal.AsBytes<float>(numbers));
        return Convert.ToBase64String(stream.GetBuffer(), 0, (int)stream.Length);
    }

    /// <summary>The net <see cref="Write"/> wrote.</summary>
    public static DenseNet Read(ReadOnlySpan<char> text)
    {
        var bytes = new byte[text.Length / 4 * 3];
        if (!Convert.TryFromBase64Chars(text, bytes, out var length) || length < 16)
            throw new InvalidDataException("The network in this model cannot be read.");
        var shape = MemoryMarshal.Cast<byte, int>(bytes.AsSpan(0, 16));
        var (version, inputs, width, layers) = (shape[0], shape[1], shape[2], shape[3]);
        if (version != 1)
            throw new InvalidDataException($"The network in this model was written in form {version}; this version reads form 1.");
        var numbers = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(16, length - 16));
        var weights = LayersOf(inputs, width, layers)[^1].Biases + 1;
        if (numbers.Length != 4 + 2 * inputs + weights)
            throw new InvalidDataException("The network in this model is not whole.");
        return new DenseNet(inputs, width, layers, numbers.Slice(4, inputs).ToArray(), numbers.Slice(4 + inputs, inputs).ToArray(),
            numbers[(4 + 2 * inputs)..].ToArray(), numbers[0], numbers[1], numbers[2], numbers[3]);
    }
}
