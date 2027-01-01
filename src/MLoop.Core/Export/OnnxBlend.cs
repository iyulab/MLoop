using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using MLoop.Core.Training;
using MLoop.Search.Ensemble;
using static MLoop.Core.Export.OnnxGraph;

namespace MLoop.Core.Export;

/// <summary>
/// A blend of models (<see cref="EnsembleChain"/>) taken apart for its ONNX graph: the steps up to the members' answers, which ML.NET's
/// converter writes, and the arithmetic that joins them, which it cannot (it is a lambda) and <see cref="Append"/> adds to the
/// graph as operators of the default set.
/// </summary>
/// <remarks>
/// The weights of a mean, and the range a member's answer is held in, are read out of the saved lambda, which is then asked: it is run on rows
/// that tell whether it answers so. A lambda that is not written as the blend's, or does not answer as it would, is not taken for one, and the
/// model is refused as before.
/// </remarks>
internal sealed class OnnxBlend
{
    private const string ExpressionTransformerTypeName = "Microsoft.ML.Transforms.ExpressionTransformer";
    private const float ProbeTolerance = 1e-5f;

    private readonly EnsembleKind _kind;
    private readonly string[] _members;
    private readonly float[] _weights;
    private readonly ClassHead? _head;
    private readonly string? _logOdds;
    private readonly (float Low, float High)?[] _ranges;

    private OnnxBlend(EnsembleKind kind, ITransformer answers, string[] members, float[] weights, ClassHead? head, (float Low, float High)?[]? ranges = null, string? logOdds = null)
        => (_kind, Answers, _members, _weights, _head, _ranges, _logOdds) = (kind, answers, members, weights, head, ranges ?? new (float, float)?[members.Length], logOdds);

    /// <summary>The model up to its members' answers: every step of it has an ONNX form, or none of the blend's own lacks one.</summary>
    public ITransformer Answers { get; }

    /// <summary>The columns of <see cref="Answers"/> the arithmetic reads: the members' answers, and the log-odds of a model that is one alone.</summary>
    public string[] AnswerColumns => _logOdds is null ? _members : [.. _members, _logOdds];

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

    /// <summary>A classifier of two classes that names no class, as a blend of itself alone: the class of its probability is written as a blend's is.</summary>
    public static OnnxBlend OfOne(MLContext mlContext, ITransformer model, IDataView input)
    {
        const string only = EnsembleChain.MemberPrefix + "0", logOdds = EnsembleChain.MemberPrefix + "1";
        var renamed = mlContext.Transforms.CopyColumns(only, "Probability").Append(mlContext.Transforms.CopyColumns(logOdds, "Score")).Fit(model.Transform(input));
        return new OnnxBlend(EnsembleKind.Binary, new TransformerChain<ITransformer>(model, renamed), [only], [1f], null, logOdds: logOdds);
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
        if (LambdaOf(steps[first], EnsembleChain.WeightedMeanPattern) is not { } lambda || EnsembleChain.ReadWeightedMean(lambda) is not { } terms || terms.Count != members.Length)
            return null;
        var weights = terms.Select(t => t.Weight).ToArray();
        var ranges = terms.Select(t => t.Range).ToArray();

        // Each member alone, all together, and - where an answer is held - each far out on either side.
        var probes = new List<float[]> { new float[EnsembleChain.MaxMembers], new[] { 0.25f, 0.5f, 0.125f, 0.75f, 0.375f } };
        for (var m = 0; m < members.Length; m++)
        {
            float[] levels = ranges[m] is { } r ? [1, r.Low - (r.High - r.Low), r.Low / 2 + r.High / 2, r.High + (r.High - r.Low)] : [1];
            foreach (var level in levels.Where(float.IsFinite))
                probes.Add([.. Enumerable.Range(0, EnsembleChain.MaxMembers).Select(i => i == m ? level : 0f)]);
        }
        var answers = Ask(mlContext, steps[first], members, probes, written!);
        for (var i = 0; i < probes.Count; i++)
        {
            double mixed = 0, size = 1;
            for (var m = 0; m < members.Length; m++)
            {
                var held = ranges[m] is { } r ? Math.Clamp(probes[i][m], r.Low, r.High) : probes[i][m];
                mixed += (double)weights[m] * held;
                size += Math.Abs((double)weights[m] * held);
            }
            if (!(Math.Abs(answers[i] - mixed) <= ProbeTolerance * size))
                return null;
        }
        return new OnnxBlend(kind.Value, new TransformerChain<ITransformer>([.. steps.Take(first)]), members, weights, null, ranges);
    }

    /// <summary>The text of a lambda, as far as <paramref name="pattern"/> matches it; null when it does not. ML.NET keeps the text to itself but writes it into a saved step.</summary>
    public static string? LambdaOf(ITransformer lambda, string pattern)
    {
        using var saved = new MemoryStream();
        new MLContext().Model.Save(lambda, null, saved);
        saved.Position = 0;
        using var zip = new ZipArchive(saved, ZipArchiveMode.Read);
        foreach (var entry in zip.Entries)
        {
            using var stream = entry.Open();
            using var bytes = new MemoryStream();
            stream.CopyTo(bytes);
            foreach (var encoding in new[] { Encoding.UTF8, Encoding.Unicode })
            {
                // A two-byte text may start at an odd place.
                for (var from = 0; from < (encoding == Encoding.Unicode ? 2 : 1) && from < bytes.Length; from++)
                {
                    if (Regex.Match(encoding.GetString(bytes.GetBuffer(), from, (int)bytes.Length - from), pattern) is { Success: true } found)
                        return found.Value;
                }
            }
        }
        return null;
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
        return Rewrite(graph, body =>
        {
            var inner = new OnnxProtoWriter();
            foreach (var part in Fields(body))
            {
                if (part.Number != GraphOutput)   // the members' answers are now read inside the graph
                    inner.Raw(body.AsSpan(part.Start..part.End));
            }
            Join(inner, outputs);
            return inner;
        });
    }

    private void Join(OnnxProtoWriter graph, IReadOnlyList<string> outputs)
    {
        const string prefix = "blend_";
        string Named(string name) => prefix + name;
        string Out(string column) => column + OnnxExport.OutputSuffix;
        void Node(string operation, string[] inputs, string output, (string Name, long Value)[]? attributes = null)
            => graph.Message(GraphNode, OnnxGraph.Node(operation, output, inputs, output, attributes));
        string Constant(string name, long[] dimensions, float[] values)
        {
            graph.Message(GraphInitializer, Floats(Named(name), dimensions, values));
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
            var answer = Out(_members[member]);
            if (_ranges[member] is { } range)
            {
                Node("Max", [answer, Constant($"low{member}", [1], [range.Low])], Named($"above{member}"));
                Node("Min", [Named($"above{member}"), Constant($"high{member}", [1], [range.High])], Named($"within{member}"));
                answer = Named($"within{member}");
            }
            Node("Mul", [answer, Constant($"weight{member}", [1], [_weights[member]])], Named($"weighted{member}"));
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
                if (_logOdds is not null)
                {
                    Node("Identity", [Out(_logOdds)], Out("Score"));
                    break;
                }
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
                graph.Message(GraphInitializer, head.Names is { } names ? Strings(labels, names) : Floats(labels, [head.Classes], head.Numbers!));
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
            graph.Message(GraphOutput, ValueInfo(Out(column), type, width));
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
}
