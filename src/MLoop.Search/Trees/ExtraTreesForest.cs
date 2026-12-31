using System.Numerics;
using System.Runtime.InteropServices;
using MLoop.Search.Networks;

namespace MLoop.Search.Trees;

/// <summary>What a forest of extra trees is trained with.</summary>
/// <param name="Trees">How many trees; the answer is their mean.</param>
/// <param name="Leaves">The most leaves of a tree. From the number of rows up a tree grows until its leaves hold one answer each.</param>
/// <param name="FeatureFraction">The share of the features a split is chosen among, drawn anew for every split.</param>
/// <param name="Seed">Draws the features and the thresholds.</param>
/// <param name="RowsPerLeaf">The fewest rows a leaf holds.</param>
public sealed record ExtraTreesOptions(int Trees = 100, int Leaves = int.MaxValue, double FeatureFraction = 1, int Seed = 1, int RowsPerLeaf = 1);

/// <summary>
/// A regression forest of extremely randomized trees (Geurts et al., 2006): every tree reads all the rows, and a split takes, of one random
/// threshold for each feature drawn, the one that leaves the least spread.
/// </summary>
/// <remarks>
/// A threshold is drawn between the lowest and the highest value the feature has in the node, from the values themselves and not from bins of them. The mean
/// of many such trees has no steps where one tree has, which is what it adds to boosted trees. A missing value goes the way of the values above the threshold.
/// <para>A tree is grown from the seed and its number alone, so the forest is the same however many processors there are.</para>
/// </remarks>
internal sealed class ExtraTreesForest : IRowModel
{
    /// <summary>What a forest's text starts with, where a network's has 1.</summary>
    public const int Form = 2;

    /// <summary>The same for a forest that answers the log-odds of its trees' mean.</summary>
    public const int LogOddsForm = 3;

    // A node is a row of the three: the feature it asks of and where its right side starts (its left side is the next node), or -1 and the leaf's answer.
    private readonly int[] _feature, _right, _roots;
    private readonly float[] _value;
    private readonly bool _logOdds;

    private ExtraTreesForest(int inputs, int[] roots, int[] feature, int[] right, float[] value, bool logOdds)
        => (Inputs, _roots, _feature, _right, _value, _logOdds) = (inputs, roots, feature, right, value, logOdds);

    /// <inheritdoc/>
    public int Inputs { get; }

    /// <summary>
    /// Trains a forest on rows laid end to end in <paramref name="x"/>. With <paramref name="logOdds"/> the answers it learns are shares from 0 to 1, and it gives the
    /// log-odds of the share.
    /// </summary>
    public static ExtraTreesForest Train(float[] x, int inputs, float[] y, float[]? rowWeights, ExtraTreesOptions options, CancellationToken cancellationToken = default, bool logOdds = false)
    {
        var rows = y.Length;
        var columns = new float[x.Length];
        Parallel.For(0, inputs, j =>
        {
            for (var i = 0; i < rows; i++)
                columns[j * rows + i] = x[i * inputs + j];
        });
        // The spread is told from sums of squares of what is left when the mean is taken out.
        double sum = 0, total = 0;
        for (var i = 0; i < rows; i++)
        {
            sum += (double)y[i] * (rowWeights?[i] ?? 1);
            total += rowWeights?[i] ?? 1;
        }
        var mean = (float)(sum / total);
        var centred = Array.ConvertAll(y, v => v - mean);

        var trees = new Tree[options.Trees];
        var parallel = new ParallelOptions { CancellationToken = cancellationToken, MaxDegreeOfParallelism = Environment.ProcessorCount };
        Parallel.For(0, trees.Length, parallel, () => new Grower(columns, inputs, centred, rowWeights, options, cancellationToken), (t, _, grower) =>
        {
            trees[t] = grower.Grow(unchecked(options.Seed * 1_000_003 + t));
            return grower;
        }, _ => { });

        var roots = new int[trees.Length];
        var nodes = 0;
        for (var t = 0; t < trees.Length; t++)
        {
            roots[t] = nodes;
            nodes = checked(nodes + trees[t].Feature.Length);
        }
        var (feature, right, value) = (new int[nodes], new int[nodes], new float[nodes]);
        for (var t = 0; t < trees.Length; t++)
        {
            trees[t].Feature.CopyTo(feature, roots[t]);
            trees[t].Value.CopyTo(value, roots[t]);
            for (var n = 0; n < trees[t].Right.Length; n++)
            {
                right[roots[t] + n] = trees[t].Right[n] + roots[t];
                if (trees[t].Feature[n] < 0)
                    value[roots[t] + n] += mean;
            }
        }
        return new ExtraTreesForest(inputs, roots, feature, right, value, logOdds);
    }

    /// <summary>How far a share is held off 0 and 1 for its log-odds.</summary>
    internal const double Edge = 1e-6;

    /// <inheritdoc/>
    public Func<ReadOnlySpan<float>, float> Reader() => Answer;

    private float Answer(ReadOnlySpan<float> row)
    {
        double sum = 0;
        foreach (var root in _roots)
        {
            var node = root;
            for (var feature = _feature[node]; feature >= 0; feature = _feature[node])
                node = row[feature] <= _value[node] ? node + 1 : _right[node];
            sum += _value[node];
        }
        var mean = sum / _roots.Length;
        return (float)(_logOdds ? Math.Log(Math.Max(mean, Edge) / Math.Max(1 - mean, Edge)) : mean);
    }

    /// <inheritdoc/>
    public string Write()
    {
        // Where a right side starts is told by the order of the nodes, and the feature fits two bytes: a forest is large.
        int[] shape = [_logOdds ? LogOddsForm : Form, Inputs, _roots.Length, _feature.Length];
        var features = Array.ConvertAll(_feature, f => (ushort)(f + 1));   // 0 for a leaf
        using var stream = new MemoryStream(16 + 6 * _feature.Length);
        stream.Write(MemoryMarshal.AsBytes<int>(shape));
        stream.Write(MemoryMarshal.AsBytes<float>(_value));
        stream.Write(MemoryMarshal.AsBytes<ushort>(features));
        return Convert.ToBase64String(stream.GetBuffer(), 0, (int)stream.Length);
    }

    /// <summary>The forest <see cref="Write"/> wrote, of its bytes.</summary>
    public static ExtraTreesForest Read(ReadOnlySpan<byte> bytes)
    {
        InvalidDataException Broken() => new("The forest in this model is not whole.");
        var shape = MemoryMarshal.Cast<byte, int>(bytes[..16]);
        var (inputs, trees, nodes) = (shape[1], shape[2], shape[3]);
        if (inputs < 1 || trees < 1 || nodes < trees || bytes.Length != 16 + 6L * nodes)
            throw Broken();
        var value = MemoryMarshal.Cast<byte, float>(bytes.Slice(16, 4 * nodes)).ToArray();
        var features = MemoryMarshal.Cast<byte, ushort>(bytes[(16 + 4 * nodes)..]);
        var (roots, feature, right) = (new int[trees], new int[nodes], new int[nodes]);
        var above = new Stack<int>();   // the splits whose right side has not come yet
        var tree = 0;
        for (var n = 0; n < nodes; n++)
        {
            if (n == 0 || (feature[n - 1] < 0 && above.Count == 0))
            {
                if (tree == trees)
                    throw Broken();
                roots[tree++] = n;
            }
            else if (feature[n - 1] < 0)
                right[above.Pop()] = n;
            feature[n] = features[n] - 1;
            if (feature[n] >= inputs)
                throw Broken();
            if (feature[n] >= 0)
                above.Push(n);
        }
        return tree == trees && above.Count == 0 && feature[^1] < 0 ? new ExtraTreesForest(inputs, roots, feature, right, value, shape[0] == LogOddsForm) : throw Broken();
    }

    /// <summary>The nodes tree by tree, for a reader that writes the forest in another form.</summary>
    public ForestNodes Nodes() => new() { Roots = [.. _roots], Feature = [.. _feature], Right = [.. _right], Value = [.. _value], LogOdds = _logOdds };

    // xorshift64* from a seed spread by splitmix64: a tree of every row draws once for each feature of each node.
    private struct Draw
    {
        private ulong _state;

        public Draw(int seed)
        {
            var z = (ulong)(uint)seed + 0x9E3779B97F4A7C15;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
            _state = (z ^ (z >> 31)) | 1;
        }

        private uint Next()
        {
            _state ^= _state >> 12;
            _state ^= _state << 25;
            _state ^= _state >> 27;
            return (uint)((_state * 0x2545F4914F6CDD1D) >> 32);
        }

        /// <summary>A whole number from 0 up to and without <paramref name="bound"/>.</summary>
        public int Below(int bound) => (int)(((ulong)Next() * (uint)bound) >> 32);

        /// <summary>A number from 0 up to and without 1.</summary>
        public double Share() => Next() * (1.0 / (1L << 32));
    }

    private readonly record struct Tree(int[] Feature, int[] Right, float[] Value);

    // Grows one tree after another in the same room.
    private sealed class Grower(float[] columns, int inputs, float[] y, float[]? weights, ExtraTreesOptions options, CancellationToken cancellationToken)
    {
        private readonly int _rows = y.Length;
        private readonly int _drawn = Math.Clamp((int)Math.Round(options.FeatureFraction * inputs), 1, inputs);
        private readonly int[] _order = new int[y.Length], _aside = new int[y.Length];
        private readonly int[] _features = new int[inputs];
        private readonly float[] _y = new float[y.Length], _x = new float[y.Length];
        private readonly float[]? _w = weights is null ? null : new float[y.Length];
        private readonly List<Node> _nodes = [];

        private struct Node
        {
            public int Start, Count, Feature, Left, Right;
            public float Value;       // the answer
            public float Threshold;
            public double Gain;       // what its split takes from the spread; 0 for none
        }

        public Tree Grow(int seed)
        {
            var random = new Draw(seed);
            for (var i = 0; i < _rows; i++)
                _order[i] = i;
            for (var j = 0; j < inputs; j++)
                _features[j] = j;   // the draws of the tree before have moved them
            _nodes.Clear();
            _nodes.Add(Ready(0, _rows, ref random));
            // The split that takes most from the spread comes first, so that a tree of few leaves has the best of them. A tree with leaves for every
            // row makes every split there is, and makes them where it is: that is the quicker order.
            var every = options.Leaves >= _rows;
            var open = new PriorityQueue<int, double>();
            var next = new Stack<int>();
            void Open(int at)
            {
                if (_nodes[at].Gain <= 0)
                    return;
                if (every)
                    next.Push(at);
                else
                    open.Enqueue(at, -_nodes[at].Gain);
            }
            Open(0);
            for (var leaves = 1; leaves < options.Leaves && (every ? next.TryPop(out var at) : open.TryDequeue(out at, out _)); leaves++)
            {
                var node = _nodes[at];
                var left = Part(node);
                node.Left = _nodes.Count;
                node.Right = _nodes.Count + 1;
                _nodes[at] = node;
                _nodes.Add(Ready(node.Start, left, ref random));
                _nodes.Add(Ready(node.Start + left, node.Count - left, ref random));
                Open(node.Right);
                Open(node.Left);
            }
            return Laid();
        }

        // The tree with every left side next to its node.
        private Tree Laid()
        {
            var tree = new Tree(new int[_nodes.Count], new int[_nodes.Count], new float[_nodes.Count]);
            var next = 0;
            var waiting = new Stack<(int Node, int Above)>();
            waiting.Push((0, -1));
            while (waiting.TryPop(out var here))
            {
                var node = _nodes[here.Node];
                var at = next++;
                if (here.Above >= 0)
                    tree.Right[here.Above] = at;
                if (node.Left == 0)
                {
                    (tree.Feature[at], tree.Value[at]) = (-1, node.Value);
                    continue;
                }
                (tree.Feature[at], tree.Value[at]) = (node.Feature, node.Threshold);
                waiting.Push((node.Right, at));
                waiting.Push((node.Left, -1));
            }
            return tree;
        }

        // The rows of a node, those that go left first; how many do.
        private int Part(in Node node)
        {
            var column = columns.AsSpan(node.Feature * _rows, _rows);
            var order = _order.AsSpan(node.Start, node.Count);
            int left = 0, right = 0;
            foreach (var row in order)
            {
                if (column[row] <= node.Threshold)
                    order[left++] = row;
                else
                    _aside[right++] = row;
            }
            _aside.AsSpan(0, right).CopyTo(order[left..]);
            return left;
        }

        // A node with its answer and the split it would take.
        private Node Ready(int start, int count, ref Draw random)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var node = new Node { Start = start, Count = count };
            var order = _order.AsSpan(start, count);
            var ys = _y.AsSpan(0, count);
            var xs = _x.AsSpan(0, count);
            double sum = 0, squares = 0, total = count;
            if (_w is null)
            {
                for (var i = 0; i < count; i++)
                {
                    double v = ys[i] = y[order[i]];
                    sum += v;
                    squares += v * v;
                }
            }
            else
            {
                total = 0;
                for (var i = 0; i < count; i++)
                {
                    double w = _w[i] = weights![order[i]];
                    double v = y[order[i]];
                    ys[i] = (float)(v * w);
                    total += w;
                    sum += v * w;
                    squares += v * v * w;
                }
            }
            node.Value = (float)(sum / total);
            var spread = squares - sum * sum / total;
            if (count < 2 * options.RowsPerLeaf || !(spread > 1e-10 * squares))
                return node;

            var fewest = options.RowsPerLeaf;
            var left = _features.Length;
            for (var asked = 0; left > 0 && (asked < _drawn || node.Gain <= 0); asked++)
            {
                var pick = random.Below(left--);
                var feature = _features[pick];
                (_features[pick], _features[left]) = (_features[left], feature);

                var column = columns.AsSpan(feature * _rows, _rows);
                float low = float.PositiveInfinity, high = float.NegativeInfinity;
                var missing = false;
                for (var i = 0; i < count; i++)
                {
                    var v = xs[i] = column[order[i]];
                    if (v < low) low = v;
                    if (v > high) high = v;
                    missing |= float.IsNaN(v);
                }
                if (!(low < high) && !(missing && low <= high))
                    continue;   // one value, or none
                var (from, to) = ((double)Math.Clamp(low, float.MinValue, float.MaxValue), (double)Math.Clamp(high, float.MinValue, float.MaxValue));
                var threshold = (float)(from + random.Share() * (to - from));
                if (!missing && threshold >= high)
                    threshold = low;

                var (leftSum, leftTotal) = Below(xs, ys, _w is null ? default : _w.AsSpan(0, count), threshold);
                var rightTotal = total - leftTotal;
                if (!(leftTotal > 0) || !(rightTotal > 0))
                    continue;
                if (fewest > 1 && (leftTotal < fewest * total / count || rightTotal < fewest * total / count))
                    continue;   // weighted rows are counted by their share of the weight
                var rightSum = sum - leftSum;
                var gain = leftSum * leftSum / leftTotal + rightSum * rightSum / rightTotal - sum * sum / total;
                // A split that takes nothing is still a split: what it parts may be split again. It is taken when no other is left.
                gain = Math.Max(gain, 1e-12 * spread);
                if (gain > node.Gain)
                    (node.Gain, node.Feature, node.Threshold) = (gain, feature, threshold);
            }
            return node;
        }

        // The sum of the answers, and the weight, of the rows at or below the threshold.
        private static (double Sum, double Total) Below(ReadOnlySpan<float> x, ReadOnlySpan<float> y, ReadOnlySpan<float> w, float threshold)
        {
            const int Piece = 4096;   // rows summed in single precision before they are added up in double
            double sum = 0, total = 0;
            var bound = new Vector<float>(threshold);
            var i = 0;
            while (x.Length - i >= Vector<float>.Count)
            {
                var (sums, totals, counts) = (Vector<float>.Zero, Vector<float>.Zero, Vector<int>.Zero);
                for (var end = Math.Min(i + Piece, x.Length - Vector<float>.Count + 1); i < end; i += Vector<float>.Count)
                {
                    var below = Vector.LessThanOrEqual(new Vector<float>(x[i..]), bound);
                    sums += Vector.ConditionalSelect(below, new Vector<float>(y[i..]), Vector<float>.Zero);
                    if (w.IsEmpty)
                        counts -= below;
                    else
                        totals += Vector.ConditionalSelect(below, new Vector<float>(w[i..]), Vector<float>.Zero);
                }
                sum += Vector.Sum(sums);
                total += w.IsEmpty ? Vector.Sum(counts) : Vector.Sum(totals);
            }
            for (; i < x.Length; i++)
            {
                if (x[i] <= threshold)
                {
                    sum += y[i];
                    total += w.IsEmpty ? 1 : w[i];
                }
            }
            return (sum, total);
        }
    }
}
