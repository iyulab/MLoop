using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms;
using MLoop.Search.Candidates;
using MLoop.Search.Trees;

namespace MLoop.Search.Networks;

/// <summary>A model of this library's own: numbers in, one number out.</summary>
internal interface IRowModel
{
    /// <summary>The number of inputs a row must have.</summary>
    int Inputs { get; }

    /// <summary>A reader of rows, with its own room to work in; one per thread.</summary>
    Func<ReadOnlySpan<float>, float> Reader();

    /// <summary>The model as text: base64 of its numbers, the first of which says what kind it is.</summary>
    string Write();
}

/// <summary>What a model of this library's own computes, for a reader that writes it in another form: one of the two is there.</summary>
/// <param name="Steps">How many steps of the ML.NET model it is.</param>
/// <param name="Inputs">The features it reads.</param>
/// <param name="Network">The network.</param>
/// <param name="Forest">The forest.</param>
public sealed record RowModelContents(int Steps, int Inputs, NetworkParameters? Network, ForestNodes? Forest);

/// <summary>The steps a model of this library's own - a small network, a forest of extra trees - is in an ML.NET model: they read <c>Features</c> and leave <c>Score</c>.</summary>
/// <remarks>
/// ML.NET lets no other assembly save a model step of its own kind, so the model travels in steps it does save: a value map that holds it as text, and a
/// custom mapping that reads that text and the features. The text is not copied from row to row, and the model is read from it once. The names in here
/// are written in saved models, those of the first kind there was.
/// </remarks>
public static class RowModelSteps
{
    // How many steps there are.
    private const int Count = 4;

    private const string FeaturesColumn = "Features";
    private const string KeyContract = "MLoop.Network.Key", ScoreContract = "MLoop.Network.Score";

    /// <summary>The steps of <paramref name="model"/>, which reads <paramref name="width"/> features of <paramref name="input"/>.</summary>
    internal static ITransformer Of(MLContext context, IDataView input, int width, IRowModel model) => new RowModelTransformer(context, input, width, model);

    private static SchemaDefinition Reads(Type row, int width)
    {
        var schema = SchemaDefinition.Create(row);
        schema[FeaturesColumn].ColumnType = new VectorDataViewType(NumberDataViewType.Single, width);
        return schema;
    }

    // Writing a large model as text and loading that takes longer than training it, and a trial's model is scored and forgotten: it is written
    // when it is saved.
    private sealed class RowModelTransformer : ITransformer
    {
        private readonly ITransformer _scoring;
        private readonly Lazy<ITransformer> _saved;

        public RowModelTransformer(MLContext context, IDataView input, int width, IRowModel model)
        {
            Model = model;
            var reader = new RowReader(model);
            _scoring = context.Transforms.CustomMapping<Asked, NetScore>((row, answer) => answer.Score = reader.Score(row.Features), contractName: null, Reads(typeof(Asked), width)).Fit(input);
            var first = context.Data.TakeRows(input, 1);
            _saved = new(() => Written(context, first, width, model));
        }

        public IRowModel Model { get; }
        public bool IsRowToRowMapper => _scoring.IsRowToRowMapper;
        public DataViewSchema GetOutputSchema(DataViewSchema inputSchema) => _scoring.GetOutputSchema(inputSchema);
        public IRowToRowMapper GetRowToRowMapper(DataViewSchema inputSchema) => _scoring.GetRowToRowMapper(inputSchema);
        public IDataView Transform(IDataView input) => _scoring.Transform(input);
        public void Save(ModelSaveContext ctx) => _saved.Value.Save(ctx);
    }

    // Rows are scored on several threads through one mapping: the model is shared, the room to work in is a thread's own.
    private sealed class RowReader(IRowModel model)
    {
        private readonly ThreadLocal<(Func<ReadOnlySpan<float>, float> Read, float[] Row)> _reader = new();

        public float Score(in VBuffer<float> features)
        {
            if (features.Length != model.Inputs)
                throw new InvalidOperationException($"The model was trained on {model.Inputs} features and was given {features.Length}.");
            if (_reader.Value.Read is null)
                _reader.Value = (model.Reader(), new float[model.Inputs]);
            var (read, row) = _reader.Value;
            features.CopyTo(row);
            return read(row);
        }
    }

    private static ITransformer Written(MLContext context, IDataView input, int width, IRowModel model)
    {
        var text = context.Data.LoadFromEnumerable([new NetText { Key = true, Text = model.Write() }]);
        return context.Transforms.CustomMapping(new KeyStep().GetMapping(), KeyContract)
            .Append(context.Transforms.Conversion.MapValue(nameof(NetInput.NetworkText), text, text.Schema[nameof(NetText.Key)], text.Schema[nameof(NetText.Text)], nameof(NetKey.NetworkKey)))
            .Append(context.Transforms.CustomMapping(new ScoreStep().GetMapping(), ScoreContract, Reads(typeof(NetInput), width)))
            .Append(context.Transforms.DropColumns(nameof(NetKey.NetworkKey), nameof(NetInput.NetworkText)))
            .Fit(input);
    }

    /// <summary>
    /// What the model computes that is step <paramref name="at"/> of <paramref name="steps"/>, as it was trained, or whose steps start there, as it was read
    /// back; null when none does.
    /// </summary>
    public static RowModelContents? Contents(MLContext context, IReadOnlyList<ITransformer> steps, int at)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(steps);
        return At(context, steps, at) is { } found
            ? new(found.Steps, found.Model.Inputs, (found.Model as DenseNet)?.Parameters(), (found.Model as ExtraTreesForest)?.Nodes())
            : null;
    }

    private static (IRowModel Model, int Steps)? At(MLContext context, IReadOnlyList<ITransformer> steps, int at)
    {
        if (at >= 0 && at < steps.Count && steps[at] is RowModelTransformer trained)
            return (trained.Model, 1);
        if (at < 0 || at + Count > steps.Count || steps[at] is not CustomMappingTransformer<Nothing, NetKey> || steps[at + 2] is not CustomMappingTransformer<NetInput, NetScore>)
            return null;
        // The map answers its one key with the model's text.
        var asked = steps[at + 1].Transform(context.Data.LoadFromEnumerable([new NetKey { NetworkKey = true }]));
        return (Parse(asked.GetColumn<ReadOnlyMemory<char>>(nameof(NetInput.NetworkText)).Single().Span), Count);
    }

    private static IRowModel Parse(ReadOnlySpan<char> text)
    {
        var bytes = new byte[text.Length / 4 * 3];
        if (!Convert.TryFromBase64Chars(text, bytes, out var length) || length < 16)
            throw new InvalidDataException("The network in this model cannot be read.");
        return BitConverter.ToInt32(bytes) is ExtraTreesForest.Form or ExtraTreesForest.LogOddsForm ? ExtraTreesForest.Read(bytes.AsSpan(0, length)) : DenseNet.Read(bytes.AsSpan(0, length));
    }

    /// <summary>The rows a trainer named <paramref name="what"/> learns from, laid end to end: those with a label and a weight.</summary>
    internal static (float[] X, int Width, float[] Y, float[]? Weights) Read(IDataView input, TrainerColumns columns, string what, int mostFeatures)
    {
        if (columns.Features != FeaturesColumn)
            throw new ArgumentException($"A {what} reads its features from a column named {FeaturesColumn}, not {columns.Features}.");
        var width = input.Schema[columns.Features].Type is VectorDataViewType { Size: > 0 } vector ? vector.Size : 0;
        if (width == 0 || width > mostFeatures)
            throw new InvalidOperationException($"A {what} is trained on 1 to {mostFeatures:N0} features; this table gives {width:N0}.");

        var x = new List<float[]>();
        var y = new List<float>();
        var w = columns.Weight is null ? null : new List<float>();
        DataViewSchema.Column[] active = [input.Schema[columns.Features], input.Schema[columns.Label], .. columns.Weight is null ? [] : new[] { input.Schema[columns.Weight] }];
        using var cursor = input.GetRowCursor(active);
        var features = cursor.GetGetter<VBuffer<float>>(active[0]);
        var label = Labels(cursor, active[1]);
        var weight = columns.Weight is null ? null : cursor.GetGetter<float>(active[2]);
        VBuffer<float> row = default;
        while (cursor.MoveNext())
        {
            float answer = 0, share = 1;
            label(ref answer);
            weight?.Invoke(ref share);
            if (!float.IsFinite(answer) || !float.IsFinite(share) || share <= 0)
                continue;
            features(ref row);
            x.Add(row.DenseValues().ToArray());
            y.Add(answer);
            w?.Add(share);
        }
        if (y.Count == 0)
            throw new InvalidOperationException($"A {what} needs at least one row with a label.");
        var flat = new float[x.Count * width];
        for (var i = 0; i < x.Count; i++)
            x[i].CopyTo(flat, i * width);
        return (flat, width, [.. y], w?.ToArray());
    }

    // A label of two classes is 1 for the positive one.
    private static ValueGetter<float> Labels(DataViewRowCursor cursor, DataViewSchema.Column column)
    {
        if (column.Type is not BooleanDataViewType)
            return cursor.GetGetter<float>(column);
        var positive = cursor.GetGetter<bool>(column);
        return (ref float value) =>
        {
            var is1 = false;
            positive(ref is1);
            value = is1 ? 1 : 0;
        };
    }

    internal sealed class NetText
    {
        public bool Key { get; set; }
        public string Text { get; set; } = "";
    }

    internal sealed class Nothing;

    internal sealed class NetKey
    {
        public bool NetworkKey { get; set; }
    }

    internal sealed class Asked
    {
        [ColumnName(FeaturesColumn)]
        public VBuffer<float> Features { get; set; }
    }

    internal sealed class NetInput
    {
        [ColumnName(FeaturesColumn)]
        public VBuffer<float> Features { get; set; }
        public ReadOnlyMemory<char> NetworkText { get; set; }
    }

    internal sealed class NetScore
    {
        public float Score { get; set; }
    }

    [CustomMappingFactoryAttribute(KeyContract)]
    internal sealed class KeyStep : CustomMappingFactory<Nothing, NetKey>
    {
        public override Action<Nothing, NetKey> GetMapping() => static (_, key) => key.NetworkKey = true;
    }

    [CustomMappingFactoryAttribute(ScoreContract)]
    internal sealed class ScoreStep : CustomMappingFactory<NetInput, NetScore>
    {
        private sealed class Loaded(ReadOnlyMemory<char> text)
        {
            public ReadOnlyMemory<char> Text { get; } = text;
            public RowReader Reader { get; } = new(Parse(text.Span));
        }

        public override Action<NetInput, NetScore> GetMapping()
        {
            Loaded? loaded = null;
            return (input, output) =>
            {
                var net = Volatile.Read(ref loaded);
                if (net is null || !net.Text.Equals(input.NetworkText))
                    Volatile.Write(ref loaded, net = new Loaded(input.NetworkText));
                output.Score = net.Reader.Score(input.Features);
            };
        }
    }
}
