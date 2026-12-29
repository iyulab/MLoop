using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms;
using MLoop.Search.Candidates;
using MLoop.Search.Validation;

namespace MLoop.Search.Networks;

/// <summary>Trains a <see cref="DenseNet"/> for a regression, as a step ML.NET can chain, save and load.</summary>
/// <remarks>
/// ML.NET has no network for a table and lets no other assembly save a model step of its own kind, so the net travels in steps it does save: a value
/// map that holds the net as text, and a custom mapping that reads that text and the features. The text is not copied from row to row, and the net is
/// read from it once. The model stays one file. Reading it back takes <see cref="Register"/> first: a custom mapping is found by its name.
/// </remarks>
public sealed class NetworkTrainer(MLContext context, TrainerColumns columns, NetworkOptions options) : IEstimator<ITransformer>
{
    /// <summary>The trainer's name in a search.</summary>
    public const string Name = "NeuralNetwork";

    /// <summary>The most features a net is trained on: past that its first layer alone is larger than what it can learn from in a trial.</summary>
    public const int MostFeatures = 2_000;

    private const string FeaturesColumn = "Features";
    private const string KeyContract = "MLoop.Network.Key", ScoreContract = "MLoop.Network.Score";

    /// <summary>Lets <paramref name="context"/> read back a model with a net in it.</summary>
    public static void Register(MLContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        context.ComponentCatalog.RegisterAssembly(typeof(NetworkTrainer).Assembly);
    }

    /// <summary>
    /// The net that starts at step <paramref name="at"/> of a model's steps, trained here or read back; null when none does. A net is
    /// <see cref="StepCount"/> steps, which read <c>Features</c> and leave <c>Score</c>.
    /// </summary>
    public static NetworkParameters? Read(MLContext context, IReadOnlyList<ITransformer> steps, int at)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(steps);
        if (at < 0 || at + StepCount > steps.Count || steps[at] is not CustomMappingTransformer<Nothing, NetKey> || steps[at + 2] is not CustomMappingTransformer<NetInput, NetScore>)
            return null;
        // The map answers its one key with the net's text.
        var asked = steps[at + 1].Transform(context.Data.LoadFromEnumerable([new NetKey { NetworkKey = true }]));
        return DenseNet.Read(asked.GetColumn<ReadOnlyMemory<char>>(nameof(NetInput.NetworkText)).Single().Span).Parameters();
    }

    /// <summary>How many steps of a model a net is.</summary>
    public const int StepCount = 4;

    /// <inheritdoc/>
    public ITransformer Fit(IDataView input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (columns.Features != FeaturesColumn)
            throw new ArgumentException($"A network reads its features from a column named {FeaturesColumn}, not {columns.Features}.");
        var width = input.Schema[columns.Features].Type is VectorDataViewType { Size: > 0 } vector ? vector.Size : 0;
        if (width is 0 or > MostFeatures)
            throw new InvalidOperationException($"A network is trained on 1 to {MostFeatures:N0} features; this table gives {width:N0}.");

        var (x, y, w) = Read(input, width);
        if (y.Length == 0)
            throw new InvalidOperationException("A network needs at least one row with a label.");
        var stop = FitCancellation.TokenOf(context);
        var net = DenseNet.Train(x, width, y, w, options, stop);

        var text = context.Data.LoadFromEnumerable([new NetText { Key = true, Text = net.Write() }]);
        var schema = SchemaDefinition.Create(typeof(NetInput));
        schema[FeaturesColumn].ColumnType = new VectorDataViewType(NumberDataViewType.Single, width);
        return context.Transforms.CustomMapping(new KeyStep().GetMapping(), KeyContract)
            .Append(context.Transforms.Conversion.MapValue(nameof(NetInput.NetworkText), text, text.Schema[nameof(NetText.Key)], text.Schema[nameof(NetText.Text)], nameof(NetKey.NetworkKey)))
            .Append(context.Transforms.CustomMapping(new ScoreStep().GetMapping(), ScoreContract, schema))
            .Append(context.Transforms.DropColumns(nameof(NetKey.NetworkKey), nameof(NetInput.NetworkText)))
            .Fit(context.Data.TakeRows(input, 1));
    }

    /// <inheritdoc/>
    public SchemaShape GetOutputSchema(SchemaShape inputSchema) => context.Transforms.CopyColumns("Score", columns.Label).GetOutputSchema(inputSchema);

    private (float[] X, float[] Y, float[]? W) Read(IDataView input, int width)
    {
        var x = new List<float[]>();
        var y = new List<float>();
        var w = columns.Weight is null ? null : new List<float>();
        DataViewSchema.Column[] active = [input.Schema[columns.Features], input.Schema[columns.Label], .. columns.Weight is null ? [] : new[] { input.Schema[columns.Weight] }];
        using var cursor = input.GetRowCursor(active);
        var features = cursor.GetGetter<VBuffer<float>>(active[0]);
        var label = cursor.GetGetter<float>(active[1]);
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
        var flat = new float[x.Count * width];
        for (var i = 0; i < x.Count; i++)
            x[i].CopyTo(flat, i * width);
        return (flat, [.. y], w?.ToArray());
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
        // Rows are scored on several threads through one mapping: the net is shared, the room to work in is a thread's own.
        private sealed class Loaded(ReadOnlyMemory<char> text)
        {
            private readonly DenseNet _net = DenseNet.Read(text.Span);
            private readonly ThreadLocal<(Func<ReadOnlySpan<float>, float> Read, float[] Row)> _reader = new();

            public ReadOnlyMemory<char> Text { get; } = text;

            public float Score(in VBuffer<float> features)
            {
                if (features.Length != _net.Inputs)
                    throw new InvalidOperationException($"The network was trained on {_net.Inputs} features and was given {features.Length}.");
                if (_reader.Value.Read is null)
                    _reader.Value = (_net.Reader(), new float[_net.Inputs]);
                var (read, row) = _reader.Value;
                features.CopyTo(row);
                return read(row);
            }
        }

        public override Action<NetInput, NetScore> GetMapping()
        {
            Loaded? loaded = null;
            return (input, output) =>
            {
                var net = Volatile.Read(ref loaded);
                if (net is null || !net.Text.Equals(input.NetworkText))
                    Volatile.Write(ref loaded, net = new Loaded(input.NetworkText));
                output.Score = net.Score(input.Features);
            };
        }
    }
}
