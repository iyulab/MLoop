using System.Buffers.Binary;
using System.Reflection;
using System.Text;
using Microsoft.ML;
using Microsoft.ML.Calibrators;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using Microsoft.ML.Trainers.FastTree;
using MLoop.Search.Networks;
using MLoop.Search.Trees;

namespace MLoop.Core.Export;

/// <summary>
/// The parts of a model that ML.NET's converter cannot write, for its ONNX graph: small neural networks and forests of extra trees (<see cref="RowModelSteps"/>),
/// and regression trees that split a category's values into two sets. The converter is given the model with a linear regression standing in for each,
/// and <see cref="Write"/> puts its own operators where the stand-in's one node came out.
/// </summary>
/// <remarks>
/// Trees with such splits it does write, and wrongly: a graph of LightGBM's no runtime loads, and one of FastTree's that answers something else.
/// </remarks>
internal sealed class OnnxRowModels
{
    private const string FeaturesColumn = "Features";
    private const string StandInOperation = "LinearRegressor";

    private readonly List<(float Mark, Action<OnnxProtoWriter, string, string> Write)> _models = [];

    private OnnxRowModels(ITransformer model) => Model = model;

    /// <summary>The model with those stood in for: the same columns, another answer.</summary>
    public ITransformer Model { get; private set; }

    /// <summary>
    /// Whether <see cref="Model"/> is one classifier of two classes without the step that names the class: <see cref="OnnxBlend.OfOne"/> writes it.
    /// A blend that has such a member names the class itself.
    /// </summary>
    public bool NamesNoClass { get; private set; }

    /// <summary>Takes them out of <paramref name="model"/>; a model without one is left as it is.</summary>
    public static OnnxRowModels TakeOut(MLContext mlContext, ITransformer model)
    {
        var taken = new OnnxRowModels(model);
        var steps = OnnxExport.Flatten(model).Where(step => step is not IEnumerable<ITransformer>).ToList();
        var without = new List<ITransformer>();
        for (var i = 0; i < steps.Count; i++)
        {
            var number = taken._models.Count;
            if (RowModelSteps.Contents(mlContext, steps, i) is { } found)
            {
                without.Add(StandIn(mlContext, FeaturesColumn, found.Inputs, number + 1, out var mark));
                taken._models.Add((mark, found.Network is { } net
                    ? (graph, input, output) => WriteNetwork(graph, net, $"network{number}_", input, output)
                    : (graph, input, output) => WriteForest(graph, found.Forest!, $"forest{number}", input, output)));
                i += found.Steps - 1;
                // Two classes: the step after the forest makes a probability of its answer, and the one after that a class of the probability.
                if (found.Forest is { LogOdds: true } && i + 2 < steps.Count && OnnxBlend.IsLambda(steps[i + 2]))
                {
                    without.Add(steps[i + 1]);
                    i += 2;
                    taken.NamesNoClass = true;
                }
            }
            else if (TreesWithSets(steps[i]) is var (trees, features, width, probability))
            {
                without.Add(StandIn(mlContext, features, width, number + 1, out var mark));
                taken._models.Add((mark, (graph, input, output) => WriteTrees(graph, trees, $"trees{number}", input, output)));
                if (probability is not null)
                {
                    without.Add(ProbabilityOf(mlContext, probability));
                    taken.NamesNoClass = true;
                }
            }
            else
                without.Add(steps[i]);
        }
        if (taken._models.Count > 0)
            taken.Model = new TransformerChain<ITransformer>([.. without]);
        taken.NamesNoClass &= !without.Any(OnnxBlend.IsLambda);
        return taken;
    }

    // The trees of a regression or of two classes, when one of them splits a category's values into two sets; and what makes a probability of their answer.
    private static (RegressionTreeEnsemble Trees, string Features, int Width, PlattCalibrator? Probability)? TreesWithSets(ITransformer step)
    {
        if (step is not ISingleFeaturePredictionTransformer<object> { FeatureColumnName: { } features, FeatureColumnType: VectorDataViewType { Size: > 0 and var width } } found)
            return null;
        var (model, probability) = found.Model is CalibratedModelParametersBase calibrated ? Parts(calibrated) : (found.Model, null);
        RegressionTreeEnsemble? trees = model switch
        {
            Microsoft.ML.Trainers.LightGbm.LightGbmRegressionModelParameters m => m.TrainedTreeEnsemble,
            FastTreeRegressionModelParameters m => m.TrainedTreeEnsemble,
            Microsoft.ML.Trainers.LightGbm.LightGbmBinaryModelParameters m when probability is not null => m.TrainedTreeEnsemble,
            FastTreeBinaryModelParameters m when probability is not null => m.TrainedTreeEnsemble,
            _ => null,
        };
        return trees is not null && trees.Trees.Any(t => t.CategoricalSplitFlags.Contains(true)) ? (trees, features, width, probability) : null;
    }

    // The two parts of a calibrated model are properties of its generic type, whose arguments differ between a model just trained and one read back.
    private static (object? Model, PlattCalibrator? Calibrator) Parts(CalibratedModelParametersBase calibrated)
    {
        object? Part(string name)
        {
            for (var type = calibrated.GetType(); type is not null; type = type.BaseType)
            {
                if (type.IsGenericType && type.GetProperty(name, BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly) is { } part)
                    return part.GetValue(calibrated);
            }
            return null;
        }
        return (Part("SubModel"), Part("Calibrator") as PlattCalibrator);
    }

    private static ITransformer ProbabilityOf(MLContext mlContext, PlattCalibrator calibrator)
        => mlContext.BinaryClassification.Calibrators.Platt(calibrator.Slope, calibrator.Offset).Fit(mlContext.Data.LoadFromEnumerable([new Answer()]));

    private sealed class Answer
    {
        public float Score { get; set; }
    }

    // A regression of the same columns whose only number, its constant, tells which model it stands for. No trained model is all zeros but for
    // that constant. ML.NET makes one only by training, and training on nothing but zeros gives it.
    private static ITransformer StandIn(MLContext mlContext, string features, int width, int number, out float mark)
    {
        var definition = SchemaDefinition.Create(typeof(Row));
        definition[nameof(Row.Features)].ColumnName = features;
        definition[nameof(Row.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, width);
        var rows = mlContext.Data.LoadFromEnumerable([new Row { Features = new float[width], Label = number }], definition);
        var step = mlContext.Regression.Trainers.OnlineGradientDescent(nameof(Row.Label), features).Fit(rows);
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
                    _models[which].Write(again, input, output);
                    written.Add(which);
                }
                else
                    again.Raw(graph.AsSpan(field.Start..field.End));
            }
            return again;
        });
        return written.Count == _models.Count
            ? result
            : throw new InvalidOperationException($"{_models.Count - written.Count} of the model's {_models.Count} networks, forests and trees have no place in the converted graph.");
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

    // A missing value is not at most a threshold, so it takes the side of those above, as in ForestNodes.
    private static void WriteForest(OnnxProtoWriter graph, ForestNodes forest, string name, string input, string output)
    {
        var nodes = new List<TreeNode>();
        for (int n = 0, t = -1; n < forest.Feature.Length; n++)
        {
            if (t + 1 < forest.Roots.Length && forest.Roots[t + 1] == n)
                t++;
            var id = n - forest.Roots[t];
            nodes.Add(forest.Feature[n] < 0
                ? TreeNode.Leaf(t, id, forest.Value[n])
                : new TreeNode(t, id, AtMost, forest.Feature[n], forest.Value[n], id + 1, forest.Right[n] - forest.Roots[t]));
        }
        if (!forest.LogOdds)
        {
            WriteTreeNodes(graph, nodes, "AVERAGE", 0, name, input, output);
            return;
        }

        string Constant(string called, float value)
        {
            graph.Message(OnnxGraph.GraphInitializer, OnnxGraph.Floats($"{name}_{called}", [1], [value]));
            return $"{name}_{called}";
        }
        string Node(string operation, string called, params string[] from)
        {
            graph.Message(OnnxGraph.GraphNode, OnnxGraph.Node(operation, $"{name}_{called}", from, $"{name}_{called}"));
            return $"{name}_{called}";
        }
        var share = $"{name}_share";
        WriteTreeNodes(graph, nodes, "AVERAGE", 0, name, input, share);
        var edge = Constant("edge", (float)ForestNodes.Edge);
        var odds = Node("Div", "odds", Node("Max", "held", share, edge), Node("Max", "held_other", Node("Sub", "other", Constant("one", 1), share), edge));
        graph.Message(OnnxGraph.GraphNode, OnnxGraph.Node("Log", $"{name}_log", [odds], output));
    }

    // The trees of LightGBM and FastTree. A category is one slot a value, so a row is in a set when one of the set's slots is not zero: a chain of nodes asks
    // them in turn, and each leads to the same place where it is. Two parents of one node is what ONNX Runtime reads set membership from.
    private static void WriteTrees(OnnxProtoWriter graph, RegressionTreeEnsemble ensemble, string name, string input, string output)
    {
        var nodes = new List<TreeNode>();
        for (var t = 0; t < ensemble.Trees.Count; t++)
        {
            var tree = ensemble.Trees[t];
            var weight = ensemble.TreeWeights[t];
            var splits = tree.LeftChild.Count;
            var next = splits + tree.LeafValues.Count;   // the ids after the tree's own, for the rest of a chain
            int Id(int child) => child >= 0 ? child : splits + ~child;
            for (var n = 0; n < splits; n++)
            {
                var (left, right) = (Id(tree.LeftChild[n]), Id(tree.RightChild[n]));
                if (!tree.CategoricalSplitFlags[n])
                {
                    nodes.Add(new TreeNode(t, n, AtMost, tree.NumericalSplitFeatureIndexes[n], tree.NumericalSplitThresholds[n], left, right));
                    continue;
                }
                var set = tree.GetCategoricalSplitFeaturesAt(n);
                for (var i = 0; i < set.Count; i++)
                    nodes.Add(new TreeNode(t, i == 0 ? n : next++, Above, set[i], 0, right, i == set.Count - 1 ? left : next));
            }
            for (var leaf = 0; leaf < tree.LeafValues.Count; leaf++)
                nodes.Add(TreeNode.Leaf(t, splits + leaf, (float)(tree.LeafValues[leaf] * weight)));
        }
        WriteTreeNodes(graph, nodes, "SUM", (float)ensemble.Bias, name, input, output);
    }

    private const string AtMost = "BRANCH_LEQ", Above = "BRANCH_GT", LeafMode = "LEAF";

    private readonly record struct TreeNode(int Tree, int Id, string Mode, int Feature, float Value, int True, int False)
    {
        public static TreeNode Leaf(int tree, int id, float answer) => new(tree, id, LeafMode, 0, answer, 0, 0);

        public bool IsLeaf => Mode == LeafMode;
    }

    // One node of ONNX's operator for tree ensembles.
    private static void WriteTreeNodes(OnnxProtoWriter graph, List<TreeNode> nodes, string aggregate, float bias, string name, string input, string output)
    {
        const int IntList = 7, FloatList = 6, StringList = 8, String = 3;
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
        var leaves = nodes.Where(n => n.IsLeaf).ToArray();

        Integers("nodes_treeids", nodes.Select(n => n.Tree));
        Integers("nodes_nodeids", nodes.Select(n => n.Id));
        Integers("nodes_featureids", nodes.Select(n => n.Feature));
        Floats("nodes_values", nodes.Select(n => n.IsLeaf ? 0 : n.Value));
        Attribute("nodes_modes", StringList, w =>
        {
            foreach (var n in nodes)
                w.String(9, n.Mode);
        });
        Integers("nodes_truenodeids", nodes.Select(n => n.True));
        Integers("nodes_falsenodeids", nodes.Select(n => n.False));
        Integers("target_treeids", leaves.Select(n => n.Tree));
        Integers("target_nodeids", leaves.Select(n => n.Id));
        Integers("target_ids", leaves.Select(_ => 0));
        Floats("target_weights", leaves.Select(n => n.Value));
        if (bias != 0)
            Floats("base_values", [bias]);
        Attribute("n_targets", 2, w => w.Int(3, 1));
        Attribute("aggregate_function", String, w => w.String(4, aggregate));
        graph.Message(OnnxGraph.GraphNode, node);
    }

    private sealed class Row
    {
        public float[] Features { get; set; } = [];
        public float Label { get; set; }
    }
}
