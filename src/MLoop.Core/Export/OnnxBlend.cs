using System.Buffers.Binary;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using MLoop.Core.Training;
using MLoop.Search.Ensemble;

namespace MLoop.Core.Export;

/// <summary>
/// A blend of models (<see cref="EnsembleChain"/>) taken apart for its ONNX graph: the steps up to the members' answers, which ML.NET's
/// converter writes, and the arithmetic that joins them, which it cannot (it is a lambda) and <see cref="Append"/> adds to the
/// graph as operators of the default set.
/// </summary>
/// <remarks>
/// The weights are read by asking the saved lambda, not out of its text: it is run on rows whose answer tells them. A lambda that does not
/// answer as the blend's would is not taken for one, and the model is refused as before.
/// </remarks>
internal sealed class OnnxBlend
{
    private const string ExpressionTransformerTypeName = "Microsoft.ML.Transforms.ExpressionTransformer";
    private const float ProbeTolerance = 1e-5f;

    private const int FloatType = 1;
    private const int StringType = 8;
    private const int BoolType = 9;
    private const int IntAttribute = 2;

    private readonly EnsembleKind _kind;
    private readonly string[] _members;
    private readonly float[] _weights;
    private readonly ClassHead? _head;

    private OnnxBlend(EnsembleKind kind, ITransformer answers, string[] members, float[] weights, ClassHead? head)
        => (_kind, Answers, _members, _weights, _head) = (kind, answers, members, weights, head);

    /// <summary>The model up to its members' answers: every step of it has an ONNX form, or none of the blend's own lacks one.</summary>
    public ITransformer Answers { get; }

    /// <summary>The columns of <see cref="Answers"/> that hold the members' answers.</summary>
    public string[] MemberColumns => _members;

    // The scores of a multiclass blend: one row of weights per class over the members' shares, and the names of the classes.
    private sealed record ClassHead(int Classes, float[] Weights, float[] Biases, string[]? Names, float[]? Numbers);

    /// <summary>Whether <paramref name="step"/> runs a lambda.</summary>
    public static bool IsLambda(ITransformer step) => step.GetType().FullName == ExpressionTransformerTypeName;

    /// <summary>The blend in <paramref name="model"/>, read over the columns of <paramref name="input"/>; null when the model is none, or one this does not understand.</summary>
    public static OnnxBlend? Read(MLContext mlContext, ITransformer model, DataViewSchema input)
    {
        var steps = Leaves(model).ToList();
        var first = steps.FindIndex(IsLambda);
        if (first < 0)
            return null;

        var schemas = new List<DataViewSchema> { input };
        foreach (var step in steps)
            schemas.Add(step.GetOutputSchema(schemas[^1]));
        var written = Written(schemas[first], schemas[first + 1]);
        return IsMember(written)
            ? ReadClasses(mlContext, steps, schemas)
            : ReadMean(mlContext, steps, schemas, first, written);
    }

    // Binary and regression: the members' answers are columns, the first lambda is their weighted mean, and what follows derives
    // the label and the log-odds from it.
    private static OnnxBlend? ReadMean(MLContext mlContext, List<ITransformer> steps, List<DataViewSchema> schemas, int first, string? written)
    {
        EnsembleKind? kind = written switch
        {
            "Probability" => EnsembleKind.Binary,
            "Score" => EnsembleKind.Regression,
            _ => null,
        };
        var lambdas = steps.Skip(first).Count(IsLambda);
        if (kind is null || lambdas != (kind == EnsembleKind.Binary ? 3 : 1))
            return null;
        // Nothing but the blend's own lambdas and the drop of its working columns may follow: a step this leaves out would change the answer.
        if (steps.Skip(first + lambdas).Any(s => s is not Microsoft.ML.Transforms.ColumnSelectingTransformer))
            return null;

        var members = schemas[first].Where(c => !c.IsHidden && IsMember(c.Name)).Select(c => c.Name).ToArray();
        if (members.Length is 0 or > EnsembleChain.MaxMembers)
            return null;
        var probes = new List<float[]> { new float[EnsembleChain.MaxMembers] };
        for (var m = 0; m < members.Length; m++)
            probes.Add([.. Enumerable.Range(0, EnsembleChain.MaxMembers).Select(i => i == m ? 1f : 0f)]);
        probes.Add([0.25f, 0.5f, 0.125f, 0.75f, 0.375f]);
        var answers = Ask(mlContext, steps[first], members, probes, written!);
        var weights = answers.Skip(1).Take(members.Length).ToArray();
        var mixed = weights.Select((w, i) => w * probes[^1][i]).Sum();
        if (!Near(answers[0], 0) || !Near(answers[^1], mixed) || !Near(weights.Sum(), 1))
            return null;
        return new OnnxBlend(kind.Value, new TransformerChain<ITransformer>([.. steps.Take(first)]), members, weights, null);
    }

    // Multiclass: every member's lambda turns its probabilities into its share of their logarithm, and a linear head joins the shares.
    private static OnnxBlend? ReadClasses(MLContext mlContext, List<ITransformer> steps, List<DataViewSchema> schemas)
    {
        var headAt = steps.FindLastIndex(s => s is ISingleFeaturePredictionTransformer<object> { Model: MaximumEntropyModelParameters, FeatureColumnName: MulticlassHead.Input });
        if (headAt < 1)
            return null;
        if (steps.Skip(headAt + 1).Any(s => s is not (Microsoft.ML.Transforms.KeyToValueMappingTransformer or Microsoft.ML.Transforms.ColumnSelectingTransformer)))
            return null;

        var answers = new List<ITransformer>();
        var members = new List<string>();
        var shares = new List<float>();
        var classes = 0;
        for (var i = 0; i < headAt - 1; i++)   // the step ahead of the head concatenates the shares
        {
            if (!IsLambda(steps[i]))
            {
                answers.Add(steps[i]);
                continue;
            }
            var name = Written(schemas[i], schemas[i + 1]);
            if (!IsMember(name) || schemas[i]["Score"].Type is not VectorDataViewType { Size: > 1 and var width } || (classes != 0 && classes != width))
                return null;
            classes = width;
            // The share is count · log p / total, so a probability of 1/e tells it, and one of 1 is zero.
            var (told, none) = (AskVector(mlContext, steps[i], width, MathF.Exp(-1), name!), AskVector(mlContext, steps[i], width, 1, name!));
            if (told.Any(v => !Near(v, told[0])) || none.Any(v => !Near(v, 0)) || told[0] >= 0)
                return null;
            shares.Add(-told[0]);
            members.Add(name!);
            // The member's probabilities themselves are what the converted part of the graph answers with.
            answers.Add(mlContext.Transforms.CopyColumns(name!, "Score").Fit(Empty(mlContext, width)));
        }
        if (members.Count is 0 or > EnsembleChain.MaxMembers || !Near(shares.Sum(), 1))
            return null;

        var parameters = (MaximumEntropyModelParameters)((ISingleFeaturePredictionTransformer<object>)steps[headAt]).Model;
        VBuffer<float>[] rows = [];
        parameters.GetWeights(ref rows, out var scored);
        var biases = parameters.GetBiases().ToArray();
        if (scored != classes || biases.Length != classes || rows.Any(r => r.Length != members.Count * classes))
            return null;
        var weights = new float[members.Count * classes * classes];
        for (var c = 0; c < classes; c++)
        {
            var row = rows[c].DenseValues().ToArray();
            for (var slot = 0; slot < row.Length; slot++)
                weights[slot * classes + c] = row[slot];
        }

        var (names, numbers) = ClassNames(schemas[headAt + 1]["PredictedLabel"], classes);
        return names is null && numbers is null
            ? null
            : new OnnxBlend(EnsembleKind.Multiclass, new TransformerChain<ITransformer>([.. answers]), [.. members], [.. shares],
                new ClassHead(classes, weights, biases, names, numbers));
    }

    private static (string[]? Names, float[]? Numbers) ClassNames(DataViewSchema.Column label, int classes)
    {
        if (label.Annotations.Schema.GetColumnOrNull("KeyValues") is not { Type: VectorDataViewType { Size: var size } type } || size != classes)
            return (null, null);
        if (type.ItemType is TextDataViewType)
        {
            VBuffer<ReadOnlyMemory<char>> names = default;
            label.Annotations.GetValue("KeyValues", ref names);
            return ([.. names.DenseValues().Select(n => n.ToString())], null);
        }
        if (type.ItemType == NumberDataViewType.Single)
        {
            VBuffer<float> numbers = default;
            label.Annotations.GetValue("KeyValues", ref numbers);
            return (null, [.. numbers.DenseValues()]);
        }
        return (null, null);
    }

    /// <summary>
    /// <paramref name="graph"/> — the converted <see cref="Answers"/>, whose outputs are the members' answers — with the arithmetic that joins
    /// them, and the prediction columns <paramref name="outputs"/> as its outputs.
    /// </summary>
    public byte[] Append(ReadOnlySpan<byte> graph, IReadOnlyList<string> outputs)
    {
        var joined = new OnnxProtoWriter();
        foreach (var field in Fields(graph))
        {
            if (field.Number != 7)   // ModelProto.graph
            {
                joined.Raw(graph[field.Start..field.End]);
                continue;
            }
            var body = graph[field.ValueStart..field.End];
            var inner = new OnnxProtoWriter();
            foreach (var part in Fields(body))
            {
                if (part.Number != 12)   // GraphProto.output: the members' answers are now read inside the graph
                    inner.Raw(body[part.Start..part.End]);
            }
            Join(inner, outputs);
            joined.Message(7, inner);
        }
        return joined.Bytes.ToArray();
    }

    private void Join(OnnxProtoWriter graph, IReadOnlyList<string> outputs)
    {
        const string prefix = "blend_";
        string Named(string name) => prefix + name;
        string Out(string column) => column + OnnxExport.OutputSuffix;
        void Node(string operation, string[] inputs, string output, (string Name, long Value)[]? attributes = null)
            => graph.Message(1, NodeOf(operation, output, inputs, output, attributes));
        string Constant(string name, long[] dimensions, float[] values)
        {
            graph.Message(5, Floats(Named(name), dimensions, values));
            return Named(name);
        }

        string Sum(Func<int, string> term)
        {
            var sum = term(0);
            for (var m = 1; m < _members.Length; m++)
            {
                Node("Add", [sum, term(m)], Named($"sum{m}"));
                sum = Named($"sum{m}");
            }
            return sum;
        }
        string Weighted(int member)
        {
            Node("Mul", [Out(_members[member]), Constant($"weight{member}", [1], [_weights[member]])], Named($"weighted{member}"));
            return Named($"weighted{member}");
        }

        switch (_kind)
        {
            case EnsembleKind.Regression:
                Node("Identity", [Sum(Weighted)], Out("Score"));
                break;

            case EnsembleKind.Binary:
                var p = Out("Probability");
                Node("Identity", [Sum(Weighted)], p);
                Node("Less", [p, Constant("decision_point", [1], [EnsembleChain.DecisionPoint])], Named("negative"));
                Node("Not", [Named("negative")], Out("PredictedLabel"));
                var edge = Constant("edge", [1], [EnsembleChain.ProbabilityEdge]);
                Node("Sub", [Constant("one", [1], [1f]), p], Named("other"));
                Node("Max", [p, edge], Named("held_p"));
                Node("Max", [Named("other"), edge], Named("held_other"));
                Node("Div", [Named("held_p"), Named("held_other")], Named("odds"));
                Node("Log", [Named("odds")], Out("Score"));
                break;

            default:
                var head = _head!;
                var floor = Constant("floor", [1], [(float)EnsembleSelection.SmallestProbability]);
                for (var m = 0; m < _members.Length; m++)
                {
                    Node("Max", [Out(_members[m]), floor], Named($"held{m}"));
                    Node("Log", [Named($"held{m}")], Named($"log{m}"));
                    Node("Mul", [Named($"log{m}"), Constant($"share{m}", [1], [_weights[m]])], Named($"shared{m}"));
                }
                Node("Concat", [.. _members.Select((_, m) => Named($"shared{m}"))], Named("shares"), [("axis", 1)]);
                Node("MatMul", [Named("shares"), Constant("head", [_members.Length * head.Classes, head.Classes], head.Weights)], Named("joined"));
                Node("Add", [Named("joined"), Constant("offsets", [head.Classes], head.Biases)], Named("logits"));
                Node("Softmax", [Named("logits")], Out("Score"), [("axis", 1)]);
                Node("ArgMax", [Named("logits")], Named("class"), [("axis", 1), ("keepdims", 1)]);
                var labels = Named("classes");
                graph.Message(5, head.Names is { } names ? Strings(labels, names) : Floats(labels, [head.Classes], head.Numbers!));
                Node("Gather", [labels, Named("class")], Out("PredictedLabel"), [("axis", 0)]);
                break;
        }

        foreach (var column in outputs)
        {
            var (type, width) = (_kind, column) switch
            {
                (EnsembleKind.Binary, "PredictedLabel") => (BoolType, 1),
                (EnsembleKind.Multiclass, "PredictedLabel") => (_head!.Names is null ? FloatType : StringType, 1),
                (EnsembleKind.Multiclass, _) => (FloatType, _head!.Classes),
                _ => (FloatType, 1),
            };
            graph.Message(12, ValueInfo(Out(column), type, width));
        }
    }

    private static bool Near(float a, float b) => Math.Abs(a - b) <= ProbeTolerance;

    private static bool IsMember(string? name)
        => name is not null && name.StartsWith(EnsembleChain.MemberPrefix, StringComparison.Ordinal)
            && name.Length == EnsembleChain.MemberPrefix.Length + 1 && char.IsAsciiDigit(name[^1]);

    // The one column a step wrote. It may stand anywhere in the schema - beside the columns of its name that it hides, when there are some.
    private static string? Written(DataViewSchema before, DataViewSchema after)
        => after.Count == before.Count + 1
            ? after.GroupBy(c => c.Name).Single(g => g.Count() != before.Count(c => c.Name == g.Key)).Key
            : null;

    private static float[] Ask(MLContext mlContext, ITransformer lambda, string[] members, List<float[]> probes, string answer)
    {
        var definition = SchemaDefinition.Create(typeof(MemberProbe));
        for (var i = 0; i < members.Length; i++)
            definition[$"M{i}"].ColumnName = members[i];
        var rows = probes.Select(p => new MemberProbe { M0 = p[0], M1 = p[1], M2 = p[2], M3 = p[3], M4 = p[4] });
        return [.. lambda.Transform(mlContext.Data.LoadFromEnumerable(rows, definition)).GetColumn<float>(answer)];
    }

    private static float[] AskVector(MLContext mlContext, ITransformer lambda, int width, float value, string answer)
    {
        var rows = mlContext.Data.LoadFromEnumerable([new ScoreProbe { Score = [.. Enumerable.Repeat(value, width)] }], ScoreOf(width));
        return lambda.Transform(rows).GetColumn<float[]>(answer).Single();
    }

    private static IDataView Empty(MLContext mlContext, int width) => mlContext.Data.LoadFromEnumerable<ScoreProbe>([], ScoreOf(width));

    private static SchemaDefinition ScoreOf(int width)
    {
        var definition = SchemaDefinition.Create(typeof(ScoreProbe));
        definition[nameof(ScoreProbe.Score)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, width);
        return definition;
    }

    private sealed class MemberProbe
    {
        public float M0 { get; set; }
        public float M1 { get; set; }
        public float M2 { get; set; }
        public float M3 { get; set; }
        public float M4 { get; set; }
    }

    private sealed class ScoreProbe
    {
        public float[] Score { get; set; } = [];
    }

    private static IEnumerable<ITransformer> Leaves(ITransformer transformer)
        => transformer is IEnumerable<ITransformer> chain ? chain.SelectMany(Leaves) : [transformer];

    private readonly record struct Field(int Number, int Start, int ValueStart, int End);

    // The top-level fields of a protocol-buffer message.
    private static List<Field> Fields(ReadOnlySpan<byte> message)
    {
        var fields = new List<Field>();
        var at = 0;
        while (at < message.Length)
        {
            var start = at;
            var key = Varint(message, ref at);
            var value = at;
            switch (key & 7)
            {
                case 0: Varint(message, ref at); break;
                case 1: at += 8; break;
                case 2:
                    var length = Varint(message, ref at);
                    value = at;
                    at = checked(at + (int)length);
                    break;
                case 5: at += 4; break;
                default: throw new InvalidDataException($"The converted graph has a field of an unknown wire type ({key & 7}).");
            }
            if (at > message.Length)
                throw new InvalidDataException("The converted graph ends inside a field.");
            fields.Add(new Field((int)(key >> 3), start, value, at));
        }
        return fields;
    }

    private static ulong Varint(ReadOnlySpan<byte> message, ref int at)
    {
        ulong value = 0;
        for (var shift = 0; shift < 64; shift += 7)
        {
            var part = message[at++];
            value |= (ulong)(part & 0x7F) << shift;
            if (part < 0x80)
                return value;
        }
        throw new InvalidDataException("The converted graph has a number that does not end.");
    }

    private static OnnxProtoWriter NodeOf(string operation, string name, string[] inputs, string output, (string Name, long Value)[]? attributes)
    {
        var node = new OnnxProtoWriter();
        foreach (var input in inputs)
            node.String(1, input);
        node.String(2, output);
        node.String(3, name);
        node.String(4, operation);
        foreach (var (attribute, value) in attributes ?? [])
        {
            var written = new OnnxProtoWriter();
            written.String(1, attribute);
            written.Int(3, value);
            written.Int(20, IntAttribute);
            node.Message(5, written);
        }
        return node;
    }

    private static OnnxProtoWriter Floats(string name, long[] dimensions, float[] values)
    {
        var tensor = new OnnxProtoWriter();
        foreach (var dimension in dimensions)
            tensor.Int(1, dimension);
        tensor.Int(2, FloatType);
        tensor.String(8, name);
        var raw = new byte[values.Length * sizeof(float)];
        for (var i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * sizeof(float)), values[i]);
        tensor.Bytes_(9, raw);
        return tensor;
    }

    private static OnnxProtoWriter Strings(string name, string[] values)
    {
        var tensor = new OnnxProtoWriter();
        tensor.Int(1, values.Length);
        tensor.Int(2, StringType);
        foreach (var value in values)
            tensor.String(6, value);
        tensor.String(8, name);
        return tensor;
    }

    private static OnnxProtoWriter ValueInfo(string name, int type, int width)
    {
        var rows = new OnnxProtoWriter();
        rows.String(2, "rows");
        var columns = new OnnxProtoWriter();
        columns.Int(1, width);
        var shape = new OnnxProtoWriter();
        shape.Message(1, rows);
        shape.Message(1, columns);
        var tensor = new OnnxProtoWriter();
        tensor.Int(1, type);
        tensor.Message(2, shape);
        var typed = new OnnxProtoWriter();
        typed.Message(1, tensor);
        var info = new OnnxProtoWriter();
        info.String(1, name);
        info.Message(2, typed);
        return info;
    }
}
