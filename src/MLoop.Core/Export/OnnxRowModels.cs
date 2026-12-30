using System.Buffers.Binary;
using System.Text;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using MLoop.Search.Networks;
using MLoop.Search.Trees;

namespace MLoop.Core.Export;

/// <summary>
/// The small neural networks and forests of extra trees of a model (<see cref="RowModelSteps"/>), for its ONNX graph. ML.NET's converter cannot write one, so it
/// is given the model with a linear regression standing in for each, and <see cref="Write"/> puts its own operators where the stand-in's one node came out.
/// </summary>
internal sealed class OnnxRowModels
{
    private const string FeaturesColumn = "Features";
    private const string StandInOperation = "LinearRegressor";

    private readonly List<(float Mark, RowModelContents Model)> _models = [];

    private OnnxRowModels(ITransformer model) => Model = model;

    /// <summary>The model with those stood in for: the same columns, another answer.</summary>
    public ITransformer Model { get; private set; }

    /// <summary>Takes them out of <paramref name="model"/>; a model without one is left as it is.</summary>
    public static OnnxRowModels TakeOut(MLContext mlContext, ITransformer model)
    {
        var taken = new OnnxRowModels(model);
        var steps = OnnxExport.Flatten(model).Where(step => step is not IEnumerable<ITransformer>).ToList();
        var without = new List<ITransformer>();
        for (var i = 0; i < steps.Count; i++)
        {
            if (RowModelSteps.Contents(mlContext, steps, i) is not { } found)
            {
                without.Add(steps[i]);
                continue;
            }
            without.Add(StandIn(mlContext, found.Inputs, taken._models.Count + 1, out var mark));
            taken._models.Add((mark, found));
            i += found.Steps - 1;
        }
        if (taken._models.Count > 0)
            taken.Model = new TransformerChain<ITransformer>([.. without]);
        return taken;
    }

    // A regression of the same columns whose only number, its constant, tells which model it stands for. No trained model is all zeros but for
    // that constant. ML.NET makes one only by training, and training on nothing but zeros gives it.
    private static ITransformer StandIn(MLContext mlContext, int width, int number, out float mark)
    {
        var definition = SchemaDefinition.Create(typeof(Row));
        definition[nameof(Row.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, width);
        var rows = mlContext.Data.LoadFromEnumerable([new Row { Features = new float[width], Label = number }], definition);
        var step = mlContext.Regression.Trainers.OnlineGradientDescent(nameof(Row.Label), FeaturesColumn).Fit(rows);
        LinearRegressionModelParameters trained = step.Model;
        mark = trained.Bias;
        return trained.Weights.All(w => w == 0) && mark != 0 && float.IsFinite(mark)
            ? step
            : throw new InvalidOperationException("The regression that stands in for a part of the model was not trained as expected.");
    }

    /// <summary><paramref name="model"/> — the converted <see cref="Model"/> — with every one of them in its place.</summary>
    public byte[] Write(ReadOnlySpan<byte> model)
    {
        if (_models.Count == 0)
            return model.ToArray();
        var written = new HashSet<int>();
        var result = OnnxGraph.Rewrite(model, graph =>
        {
            var again = new OnnxProtoWriter();
            foreach (var field in OnnxGraph.Fields(graph))
            {
                if (field.Number == OnnxGraph.GraphNode && StandInOf(graph.AsSpan(field.ValueStart..field.End)) is var (which, input, output))
                {
                    if (_models[which].Model is { Network: { } net })
                        WriteNetwork(again, net, $"network{which}_", input, output);
                    else
                        WriteForest(again, _models[which].Model.Forest!, $"forest{which}", input, output);
                    written.Add(which);
                }
                else
                    again.Raw(graph.AsSpan(field.Start..field.End));
            }
            return again;
        });
        return written.Count == _models.Count
            ? result
            : throw new InvalidOperationException($"{_models.Count - written.Count} of the model's {_models.Count} networks and forests have no place in the converted graph.");
    }

    // Which model a node stands for, and the names of what it reads and writes.
    private (int Which, string Input, string Output)? StandInOf(ReadOnlySpan<byte> node)
    {
        string? operation = null, input = null, output = null;
        var weightless = true;
        float? constant = null;
        foreach (var field in OnnxGraph.Fields(node))
        {
            var value = node[field.ValueStart..field.End];
            switch (field.Number)
            {
                case 1: input = Encoding.UTF8.GetString(value); break;
                case 2: output = Encoding.UTF8.GetString(value); break;
                case 4: operation = Encoding.UTF8.GetString(value); break;
                case 5:
                    var (name, numbers) = Attribute(value);
                    if (name == "coefficients")
                        weightless = numbers.TrueForAll(v => v == 0);
                    else if (name == "intercepts" && numbers.Count == 1)
                        constant = numbers[0];
                    break;
            }
        }
        if (operation != StandInOperation || !weightless || constant is null || input is null || output is null)
            return null;
        var which = _models.FindIndex(n => n.Mark == constant);
        return which < 0 ? null : (which, input, output);
    }

    // An attribute's name and its list of floats, which is written as one field or as one a number.
    private static (string Name, List<float> Numbers) Attribute(ReadOnlySpan<byte> attribute)
    {
        var name = "";
        var numbers = new List<float>();
        foreach (var field in OnnxGraph.Fields(attribute))
        {
            var value = attribute[field.ValueStart..field.End];
            if (field.Number == 1)
                name = Encoding.UTF8.GetString(value);
            else if (field.Number == 7)
            {
                for (; value.Length >= sizeof(float); value = value[sizeof(float)..])
                    numbers.Add(BinaryPrimitives.ReadSingleLittleEndian(value));
            }
        }
        return (name, numbers);
    }

    // The arithmetic of NetworkParameters, operation for operation.
    private static void WriteNetwork(OnnxProtoWriter graph, NetworkParameters net, string prefix, string input, string output)
    {
        var inputs = net.Centre.Length;
        var made = 0;
        string Constant(string name, long[] dimensions, params float[] values)
        {
            graph.Message(OnnxGraph.GraphInitializer, OnnxGraph.Floats(prefix + name, dimensions, values));
            return prefix + name;
        }
        string Node(string operation, params string[] from)
        {
            var name = $"{prefix}{made++}_{operation}";
            graph.Message(OnnxGraph.GraphNode, OnnxGraph.Node(operation, name, from, name));
            return name;
        }
        string Held(string value, string low, string high) => Node("Min", Node("Max", value, low), high);

        var one = Constant("one", [1], 1);
        var z = Node("Mul", Node("Sub", input, Constant("centre", [inputs], net.Centre)), Constant("spread", [inputs], net.Spread));
        // No number first: the runtimes do not agree on what the greater of one and a number is.
        z = Node("Where", Node("IsNaN", z), Constant("missing", [1], 0), z);
        z = Held(z, Constant("wild_low", [1], -NetworkParameters.WildestInput), Constant("wild_high", [1], NetworkParameters.WildestInput));
        var share = Node("Div", z, Constant("bound", [1], NetworkParameters.Bound));
        var x = Node("Mul", Node("Div", z, Node("Sqrt", Node("Add", Node("Mul", share, share), one))), Constant("factors", [inputs], net.Factors));

        var (low, high) = (Constant("exponent_low", [1], -NetworkParameters.WildestExponent), Constant("exponent_high", [1], NetworkParameters.WildestExponent));
        for (var i = 0; i < net.Layers.Count; i++)
        {
            var layer = net.Layers[i];
            x = Node("Add",
                Node("Mul", Node("MatMul", x, Constant($"weights{i}", [layer.From, layer.To], layer.Weights)), Constant($"scale{i}", [1], layer.Scale)),
                Constant($"biases{i}", [layer.To], layer.Biases));
            if (i == net.Layers.Count - 1)
                break;
            // tanh(ln(1 + e)) is ((1 + e)² - 1) / ((1 + e)² + 1).
            var grown = Node("Add", Node("Exp", Held(x, low, high)), one);
            var squared = Node("Mul", grown, grown);
            x = Node("Mul", x, Node("Div", Node("Sub", squared, one), Node("Add", squared, one)));
        }

        x = Node("Add", Node("Mul", x, Constant("label_spread", [1], net.LabelSpread)), Constant("label_mean", [1], net.LabelMean));
        x = Held(x, Constant("lowest", [1], net.Lowest), Constant("highest", [1], net.Highest));
        graph.Message(OnnxGraph.GraphNode, OnnxGraph.Node("Identity", prefix + "answer", [x], output));
    }

    // One node of ONNX's operator for tree ensembles. A missing value is not at most a threshold, so it takes the side of those above, as in ForestNodes.
    private static void WriteForest(OnnxProtoWriter graph, ForestNodes forest, string name, string input, string output)
    {
        const int IntList = 7, FloatList = 6, StringList = 8, String = 3;
        var count = forest.Feature.Length;
        var node = OnnxGraph.Node("TreeEnsembleRegressor", name, [input], output);
        node.String(7, "ai.onnx.ml");
        void Attribute(string attribute, int type, Action<OnnxProtoWriter> values)
        {
            var written = new OnnxProtoWriter();
            written.String(1, attribute);
            values(written);
            written.Int(20, type);
            node.Message(5, written);
        }
        void Integers(string attribute, IEnumerable<int> values) => Attribute(attribute, IntList, w => w.Integers(8, values));
        void Floats(string attribute, IEnumerable<float> values) => Attribute(attribute, FloatList, w => w.Floats(7, values));

        var tree = new int[count];
        for (int n = 0, t = -1; n < count; n++)
            tree[n] = t + 1 < forest.Roots.Length && forest.Roots[t + 1] == n ? ++t : t;
        var all = Enumerable.Range(0, count);
        bool Leaf(int n) => forest.Feature[n] < 0;
        int InTree(int n) => n - forest.Roots[tree[n]];
        var leaves = all.Where(Leaf).ToArray();

        Integers("nodes_treeids", tree);
        Integers("nodes_nodeids", all.Select(InTree));
        Integers("nodes_featureids", forest.Feature.Select(f => Math.Max(f, 0)));
        Floats("nodes_values", all.Select(n => Leaf(n) ? 0 : forest.Value[n]));
        Attribute("nodes_modes", StringList, w =>
        {
            for (var n = 0; n < count; n++)
                w.String(9, Leaf(n) ? "LEAF" : "BRANCH_LEQ");
        });
        Integers("nodes_truenodeids", all.Select(n => Leaf(n) ? 0 : InTree(n) + 1));
        Integers("nodes_falsenodeids", all.Select(n => Leaf(n) ? 0 : InTree(forest.Right[n])));
        Integers("target_treeids", leaves.Select(n => tree[n]));
        Integers("target_nodeids", leaves.Select(InTree));
        Integers("target_ids", leaves.Select(_ => 0));
        Floats("target_weights", leaves.Select(n => forest.Value[n]));
        Attribute("n_targets", 2, w => w.Int(3, 1));
        Attribute("aggregate_function", String, w => w.String(4, "AVERAGE"));
        graph.Message(OnnxGraph.GraphNode, node);
    }

    private sealed class Row
    {
        public float[] Features { get; set; } = [];
        public float Label { get; set; }
    }
}
