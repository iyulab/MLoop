using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search;
using MLoop.Search.Validation;

namespace MLoop.Core.Training;

/// <summary>
/// Reads a column by the answers its values had (<c>type: answer-shares</c>): each value - an address, a product code - becomes the share of each
/// class among the training rows that hold it, and how many rows those are. For a column of thousands of values, which one-hot encoding
/// turns into as many features and text featurization into pieces of words.
/// </summary>
/// <remarks>
/// <para>
/// A share is smoothed toward the class's share of all rows by <see cref="Smoothing"/> rows and written as the logarithm of its ratio to it, so a
/// value never seen in training reads as zeros: nothing is known of it.
/// </para>
/// <para>
/// Counting costs one pass, so the shares are counted on every training row also when the search and the model are fitted on a sample of them
/// (<see cref="SearchSample"/>) - a large table's rows are then used where the trainers cannot afford them.
/// </para>
/// <para>
/// A training row is given the shares counted without its own part of the rows (<see cref="Parts"/> parts, whole groups when the run is split by
/// group): with its own label in them, a value of one row would spell out that row's answer.
/// </para>
/// </remarks>
public static class AnswerShares
{
    /// <summary>The <c>type:</c> of a column read this way.</summary>
    public const string TypeName = "answer-shares";

    /// <summary>How many rows of the table's own class shares each value's count starts from.</summary>
    public const double Smoothing = 10;

    internal const int Parts = 5;

    /// <summary>The column the shares of <paramref name="column"/> are read from.</summary>
    public static string ColumnOf(string column) => column + ".shares";

    /// <summary>Whether a column of a model of <paramref name="task"/> can be read by its answers' shares.</summary>
    public static bool Supports(string? task)
        => Models.TaskTypes.Canonical(task) is "binary-classification" or "multiclass-classification";

    /// <summary>
    /// Why columns declared <see cref="TypeName"/> cannot be read in a run split by <paramref name="splitTime"/>, or <c>null</c>. The shares a training row is given
    /// are counted on rows before and after it: the search would choose its model with answers of the periods it is scored on.
    /// </summary>
    public static string? SplitTimeConflict(IReadOnlyList<string> declared, string? splitTime)
        => declared.Count == 0 || string.IsNullOrWhiteSpace(splitTime) ? null
            : $"split time '{splitTime.Trim()}': column {string.Join(", ", declared.Select(c => $"'{c}'"))} is declared type: {TypeName}, whose shares count the answers of later rows too, " +
              "so the model would be chosen knowing what came after. Declare it text or categorical, or leave split_time unset.";

    /// <summary>The columns declared <see cref="TypeName"/>.</summary>
    public static IReadOnlyList<string> Declared(IReadOnlyDictionary<string, string>? overrides)
        => [.. (overrides ?? new Dictionary<string, string>()).Where(o => IsType(o.Value)).Select(o => o.Key)];

    /// <summary>Whether <paramref name="type"/> is <see cref="TypeName"/>.</summary>
    public static bool IsType(string? type) => string.Equals(type?.Trim(), TypeName, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Counts the shares of <paramref name="columns"/> on <paramref name="train"/> and adds them to it, each row's counted without its own part.
    /// </summary>
    /// <returns>The roles with the shares as numbers and the columns themselves left out, the step that adds the shares to other rows, and the training rows.</returns>
    public static (ColumnRoles Roles, ITransformer Step, IDataView Train) FitAndApply(
        MLContext mlContext, ColumnRoles roles, IDataView train, IReadOnlyList<string> columns, string? group = null, string? weight = null, int seed = 0)
    {
        var labels = FoldPlan.LabelKeys(train, roles.Label);
        var classOf = labels.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).Select((k, i) => (k, i)).ToDictionary(x => x.k, x => x.i, StringComparer.Ordinal);
        var label = Array.ConvertAll(labels, l => classOf[l]);
        var weights = weight is null ? null : GroupedParts.Keys(train, weight).Select(w => double.Parse(w, CultureInfo.InvariantCulture)).ToArray();
        var partOf = PartOf(label.Length, group is null ? null : GroupedParts.Keys(train, group), seed);

        ITransformer? step = null;
        foreach (var column in columns)
        {
            if (train.Schema.GetColumnOrNull(column) is not { Type: TextDataViewType } found)
                throw new InvalidOperationException($"Column '{column}' is declared type: {TypeName}, but the data has no column of text values by that name.");
            string[] values = [.. train.GetColumn<ReadOnlyMemory<char>>(found).Select(v => v.ToString())];
            var counted = new Counts(values, label, classOf.Count, weights, partOf);

            var map = counted.Map(mlContext, column).Fit(train);
            step = step is null ? map : step.Append(map);
            train = new PositionColumnView<VBuffer<float>>(train, ColumnOf(column), new VectorDataViewType(NumberDataViewType.Single, counted.Width), counted.WithoutOwnPart);
            roles = roles.With(column, ColumnRole.Ignored).With(ColumnOf(column), ColumnRole.Numeric);
        }
        return (roles, step ?? throw new ArgumentException("No column is named.", nameof(columns)), train);
    }

    private static int[] PartOf(int rows, string[]? groups, int seed)
    {
        var random = new Random(unchecked(seed + 104729));
        if (groups is null)
            return [.. Enumerable.Range(0, rows).Select(_ => random.Next(Parts))];
        var of = new Dictionary<string, int>(StringComparer.Ordinal);
        var part = new int[rows];
        for (var i = 0; i < rows; i++)
        {
            if (!of.TryGetValue(groups[i], out part[i]))
                of[groups[i]] = part[i] = random.Next(Parts);
        }
        return part;
    }

    private sealed class Entry
    {
        public uint Number { get; set; }
        public float[] Shares { get; set; } = [];
    }

    // The class counts of each value, whole and by part.
    private sealed class Counts
    {
        private readonly Dictionary<string, int> _index = new(StringComparer.Ordinal);
        private readonly int[] _valueOf, _partOf;
        private readonly int _classes;
        private readonly double[] _prior, _whole;
        private readonly double[][] _byPart;

        public Counts(string[] values, int[] label, int classes, double[]? weights, int[] partOf)
        {
            (_classes, _partOf, _valueOf) = (classes, partOf, new int[values.Length]);
            for (var i = 0; i < values.Length; i++)
            {
                if (!_index.TryGetValue(values[i], out _valueOf[i]))
                    _index[values[i]] = _valueOf[i] = _index.Count;
            }
            _prior = new double[classes];
            _whole = new double[_index.Count * classes];
            _byPart = [.. Enumerable.Range(0, Parts).Select(_ => new double[_whole.Length])];
            for (var i = 0; i < values.Length; i++)
            {
                var (at, by) = (_valueOf[i] * classes + label[i], weights?[i] ?? 1);
                _prior[label[i]] += by;
                _whole[at] += by;
                _byPart[partOf[i]][at] += by;
            }
            var total = _prior.Sum();
            for (var k = 0; k < classes; k++)
                _prior[k] /= total;
        }

        /// <summary>A share for each class - of two classes, for the second alone: the other says the same - and the count.</summary>
        public int Width => _classes - First + 1;

        private int First => _classes == 2 ? 1 : 0;

        public void WithoutOwnPart(int row, ref VBuffer<float> value)
        {
            var editor = VBufferEditor.Create(ref value, Width);
            Write(_valueOf[row], _byPart[_partOf[row]], editor.Values);
            value = editor.Commit();
        }

        private void Write(int value, double[]? without, Span<float> to)
        {
            var from = value * _classes;
            double rows = 0;
            for (var k = 0; k < _classes; k++)
                rows += _whole[from + k] - (without?[from + k] ?? 0);
            rows = Math.Max(rows, 0);
            for (var k = First; k < _classes; k++)
            {
                var held = Math.Max(_whole[from + k] - (without?[from + k] ?? 0), 0);
                to[k - First] = _prior[k] > 0 ? (float)Math.Log((held / _prior[k] + Smoothing) / (rows + Smoothing)) : 0;
            }
            to[^1] = (float)Math.Log(1 + rows);
        }

        // Value to number, number to shares: a lookup of vectors answers a value it does not hold with a vector of no length, which no
        // later step reads, while a lookup of numbers answers 0 - and the shares of number 0 are those of a value never seen.
        public IEstimator<ITransformer> Map(MLContext mlContext, string column)
        {
            var schema = SchemaDefinition.Create(typeof(Entry));
            schema[nameof(Entry.Shares)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, Width);
            var shares = mlContext.Data.LoadFromEnumerable(Enumerable.Range(0, _index.Count + 1).Select(n =>
            {
                var entry = new Entry { Number = (uint)n, Shares = new float[Width] };
                if (n > 0)
                    Write(n - 1, null, entry.Shares);
                return entry;
            }), schema);
            return mlContext.Transforms.Conversion.MapValue(ColumnOf(column), _index.Select(v => KeyValuePair.Create(v.Key, (uint)v.Value + 1)), column)
                .Append(mlContext.Transforms.Conversion.MapValue(ColumnOf(column), shares, shares.Schema[nameof(Entry.Number)], shares.Schema[nameof(Entry.Shares)], ColumnOf(column)));
        }
    }
}
