using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.FastTree;
using Microsoft.ML.Trainers.LightGbm;
using MLoop.Core.Export;
using MLoop.Core.Training;
using MLoop.Search.Candidates;
using MLoop.Search.Networks;
using MLoop.Search.Trees;

namespace MLoop.Core.Tests.Export;

/// <summary>
/// The graph of a blend answers what the blend answers: its members are converted as any model's steps are, and the average that joins them is
/// written beside them. Every model here is saved and read back first, as an export reads it.
/// </summary>
public sealed class OnnxBlendExportTests : IDisposable
{
    private const string Header = "a,b,kind,flag,value,class,code";
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mloop-onnx-blend-" + Guid.NewGuid().ToString("N"));
    private readonly MLContext _ml = new(seed: 7);

    public OnnxBlendExportTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ }
    }

    // The table with one of its label columns: flag (yes/no), value (a number), class (names) or code (numbers for classes).
    private (IDataView Data, TextLoader.Options Loader) Table(string label, DataKind kind, int classes = 3)
    {
        var random = new Random(3);
        var lines = Enumerable.Range(0, 400).Select(_ =>
        {
            double a = random.NextDouble() * 40, b = random.NextDouble();
            var red = random.Next(3) == 0;
            var level = a / 40 + b + (red ? 0.4 : 0) + random.NextDouble() * 0.3;
            var k = Math.Clamp((int)(level / 2.4 * classes), 0, classes - 1);
            return string.Create(CultureInfo.InvariantCulture, $"{a},{b},{(red ? "red" : "blue")},{(level > 1.2 ? "true" : "false")},{level * 10},kind {k},{k + 1}");
        });
        var path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".csv");
        File.WriteAllLines(path, lines.Prepend(Header));
        var loader = new TextLoader.Options
        {
            HasHeader = true,
            Separators = [','],
            Columns =
            [
                new TextLoader.Column("Numbers", DataKind.Single, 0, 1),
                new TextLoader.Column("kind", DataKind.String, 2),
                new TextLoader.Column(label, kind, Array.IndexOf(Header.Split(','), label)),
            ],
        };
        return (_ml.Data.CreateTextLoader(loader).Load(path), loader);
    }

    // Rewrites both inputs under their own names, as training's featurizer does: the next member has to find the raw ones.
    private static IEstimator<ITransformer> Features(MLContext ml)
        => ml.Transforms.NormalizeMinMax("Numbers")
            .Append(ml.Transforms.Categorical.OneHotEncoding("kind"))
            .Append(ml.Transforms.Concatenate("Features", "Numbers", "kind"));

    private OnnxVerificationResult ExportAndCompare(EnsembleKind kind, string label, IDataView data, TextLoader.Options loader, params EnsembleMember[] members)
    {
        return ExportAndCompare(EnsembleChain.Fit(_ml, members, data, kind, label: kind == EnsembleKind.Binary ? null : label), label, data, loader);
    }

    // The model saved, read back and exported; and its answers for the rows of data - or of others - beside the graph's.
    private OnnxVerificationResult ExportAndCompare(ITransformer trained, string label, IDataView data, TextLoader.Options loader, IDataView? others = null)
    {
        var zip = Path.Combine(_dir, "model.zip");
        _ml.Model.Save(trained, data.Schema, zip);
        NetworkTrainer.Register(_ml);
        var model = _ml.Model.Load(zip, out _);
        var onnx = Path.Combine(_dir, "model.onnx");
        OnnxExportResult result;
        using (var stream = File.Create(onnx))
            result = OnnxExport.Write(_ml, model, data, loader, Header.Split(','), label, stream);

        var scored = model.GetOutputSchema(data.Schema);
        Assert.Equal(OnnxExport.PredictionColumns.Where(c => scored.GetColumnOrNull(c) is not null), result.Outputs.Select(o => o.Column));
        using (var session = new Microsoft.ML.OnnxRuntime.InferenceSession(onnx))
        {
            // The members' own answers stay inside the graph, and it asks for nothing the manifest does not name.
            Assert.Equal(result.Outputs.Select(o => o.Name).Order(StringComparer.Ordinal), session.OutputMetadata.Keys.Order(StringComparer.Ordinal));
            Assert.Equal(result.Inputs.Concat(result.UnusedInputs).Select(i => i.Name).Order(StringComparer.Ordinal), session.InputMetadata.Keys.Order(StringComparer.Ordinal));
        }
        return OnnxVerification.Compare(model, others ?? data, result, onnx);
    }

    [Fact]
    public void Binary()
    {
        var (data, loader) = Table("flag", DataKind.Boolean);
        var result = ExportAndCompare(EnsembleKind.Binary, "flag", data, loader,
            new EnsembleMember(ml => Features(ml).Append(ml.BinaryClassification.Trainers.LbfgsLogisticRegression("flag")), 3),
            new EnsembleMember(ml => Features(ml).Append(ml.BinaryClassification.Trainers.FastTree("flag", numberOfTrees: 10)), 2),
            new EnsembleMember(ml => Features(ml).Append(ml.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression("flag")), 1));

        Assert.Equal(400, result.Rows);
        Assert.Equal(["Probability", "Score"], result.MaxAbsDifference.Keys.Order(StringComparer.Ordinal));
        Assert.True(result.Passed, string.Join(", ", result.MaxAbsDifference) + $"; {result.LabelMismatches} labels differ");
    }

    [Fact]
    public void Regression()
    {
        var (data, loader) = Table("value", DataKind.Single);
        var result = ExportAndCompare(EnsembleKind.Regression, "value", data, loader,
            new EnsembleMember(ml => Features(ml).Append(ml.Regression.Trainers.FastTree("value", numberOfTrees: 10)), 1),
            new EnsembleMember(ml => Features(ml).Append(ml.Regression.Trainers.SingleThreadSdca("value")), 4));

        Assert.True(result.Passed, string.Join(", ", result.MaxAbsDifference));
    }

    private static IEstimator<ITransformer> Network(MLContext ml, int seed = 1, int layers = 2)
        => Features(ml).Append(new NetworkTrainer(ml, new TrainerColumns("value", "Features"), new NetworkOptions(24, layers, Steps: 150, Seed: seed)));

    // Rows a table can hold and a training file rarely does: no number, no end, far out, and a category never seen.
    private IDataView StrangeRows(TextLoader.Options loader)
    {
        var path = Path.Combine(_dir, "strange.csv");
        string[] numbers = ["", "NaN", "1e30", "-1e30", "Infinity", "-Infinity", "0", "20", "-55.5"];
        File.WriteAllLines(path, numbers.SelectMany(a => numbers.Select(b => $"{a},{b},{(a == b ? "green" : "red")},true,1,kind 1,1")).Prepend(Header));
        return _ml.Data.CreateTextLoader(loader).Load(path);
    }

    private static IEstimator<ITransformer> Forest(MLContext ml, int seed = 1, int leaves = 400)
        => Features(ml).Append(new ExtraTreesTrainer(ml, new TrainerColumns("value", "Features"), new ExtraTreesOptions(12, leaves, Seed: seed)));

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(null)]
    public void ANetworkOrAForestAlone(int? layers)
    {
        var (data, loader) = Table("value", DataKind.Single);
        var model = (layers is { } hidden ? Network(_ml, layers: hidden) : Forest(_ml)).Fit(data);

        var usual = ExportAndCompare(model, "value", data, loader);
        Assert.Equal(400, usual.Rows);
        Assert.True(usual.Passed, string.Join(", ", usual.MaxAbsDifference));
        var strange = ExportAndCompare(model, "value", data, loader, StrangeRows(loader));
        Assert.Equal(81, strange.Rows);
        Assert.True(strange.Passed, string.Join(", ", strange.MaxAbsDifference));
    }

    private static IEstimator<ITransformer> ForestOfTwoClasses(MLContext ml, int rows)
        => Features(ml).Append(ExtraTreesTrainer.OfTwoClasses(ml, new TrainerColumns("flag", "Features"), new ExtraTreesOptions(12, RowsPerLeaf: rows)));

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AForestOfTwoClasses_AloneAndInABlend(bool alone)
    {
        var (data, loader) = Table("flag", DataKind.Boolean);
        ITransformer model = alone
            ? ForestOfTwoClasses(_ml, 1).Fit(data)
            : EnsembleChain.Fit(_ml,
            [
                new EnsembleMember(ml => ForestOfTwoClasses(ml, 1), 2),
                new EnsembleMember(ml => Features(ml).Append(ml.BinaryClassification.Trainers.FastTree("flag", numberOfTrees: 10)), 1),
                new EnsembleMember(ml => ForestOfTwoClasses(ml, 9), 3),
            ], data, EnsembleKind.Binary);

        foreach (var rows in new[] { data, StrangeRows(loader) })
        {
            var result = ExportAndCompare(model, "flag", data, loader, rows);
            Assert.Equal(["Probability", "Score"], result.MaxAbsDifference.Keys.Order(StringComparer.Ordinal));
            Assert.True(result.Passed, string.Join(", ", result.MaxAbsDifference) + $"; {result.LabelMismatches} labels differ");
        }
    }

    [Fact]
    public void ABlendWithANetworkAndTwoForests_AndMembersHeldNearTheLabels()
    {
        var (data, loader) = Table("value", DataKind.Single);
        var blend = EnsembleChain.Fit(_ml,
        [
            new EnsembleMember(ml => Network(ml), 3),
            new EnsembleMember(ml => Forest(ml, seed: 2, leaves: 9), 2),
            new EnsembleMember(ml => Forest(ml), 1),
            // Its answer is an exponential: held near the labels on the strange rows, or it would be the whole answer.
            new EnsembleMember(ml => Features(ml).Append(ml.Regression.Trainers.LbfgsPoissonRegression("value")), 1, AnswersAnExponential: true),
            // A linear model of the same shape as what stands in for a network or a forest while the rest is converted.
            new EnsembleMember(ml => Features(ml).Append(ml.Regression.Trainers.OnlineGradientDescent("value")), 1),
        ], data, EnsembleKind.Regression, label: "value");

        var usual = ExportAndCompare(blend, "value", data, loader);
        Assert.True(usual.Passed, string.Join(", ", usual.MaxAbsDifference));
        var strange = ExportAndCompare(blend, "value", data, loader, StrangeRows(loader));
        Assert.True(strange.Passed, string.Join(", ", strange.MaxAbsDifference));
    }

    // A category of sixty values with an effect each, in no order.
    private (IDataView Data, TextLoader.Options Loader) ManyValued(string file = "many.csv", string unseen = "", string label = "value")
    {
        var random = new Random(5);
        var effects = Enumerable.Range(0, 60).Select(_ => random.NextDouble() * 10).ToArray();
        var path = Path.Combine(_dir, file);
        File.WriteAllLines(path, Enumerable.Range(0, 4000).Select(i =>
        {
            var (a, b, value) = (random.NextDouble() * 40, random.NextDouble(), random.Next(60));
            var kind = unseen.Length > 0 && i % 5 == 0 ? unseen : $"v{value}";
            var level = effects[value] * (1 + b) + a / 10;
            return string.Create(CultureInfo.InvariantCulture, $"{a},{b},{kind},{(level > 9.5 ? "true" : "false")},{level},kind 1,1");
        }).Prepend(Header));
        var loader = Table(label, label == "flag" ? DataKind.Boolean : DataKind.Single).Loader;
        return (_ml.Data.CreateTextLoader(loader).Load(path), loader);
    }

    private static IEstimator<ITransformer> BySets(MLContext ml, string trainer)
        => Features(ml).Append(trainer == "FastTree"
            ? (IEstimator<ITransformer>)ml.Regression.Trainers.FastTree(new FastTreeRegressionTrainer.Options { LabelColumnName = "value", NumberOfTrees = 30, CategoricalSplit = true })
            : ml.Regression.Trainers.LightGbm(new LightGbmRegressionTrainer.Options { LabelColumnName = "value", NumberOfIterations = 30, UseCategoricalSplit = true }));

    /// <summary>ML.NET's converter writes a split of a category's values into two sets wrongly: the graph did not load, or answered something else.</summary>
    [Theory]
    [InlineData("FastTree")]
    [InlineData("LightGbm")]
    public void TreesThatSplitACategoryIntoSets(string trainer)
    {
        Assert.SkipWhen(trainer == "LightGbm" && OperatingSystem.IsMacOS(), "LightGBM has no native library on this platform.");
        var (data, loader) = ManyValued();
        var alone = BySets(_ml, trainer).Fit(data);
        Assert.True(TreesOf(alone).Trees.Any(t => t.CategoricalSplitFlags.Contains(true)), "no split into sets to write");

        var usual = ExportAndCompare(alone, "value", data, loader);
        Assert.True(usual.Passed, string.Join(", ", usual.MaxAbsDifference));
        var unseen = ExportAndCompare(alone, "value", data, loader, ManyValued("unseen.csv", "never seen").Data);
        Assert.True(unseen.Passed, string.Join(", ", unseen.MaxAbsDifference));

        var blend = EnsembleChain.Fit(_ml, [new EnsembleMember(ml => BySets(ml, trainer), 2), new EnsembleMember(ml => Forest(ml), 1)], data, EnsembleKind.Regression, label: "value");
        var blended = ExportAndCompare(blend, "value", data, loader);
        Assert.True(blended.Passed, string.Join(", ", blended.MaxAbsDifference));
    }

    private static IEstimator<ITransformer> ClassesBySets(MLContext ml, string trainer)
        => Features(ml).Append(trainer == "FastTree"
            ? (IEstimator<ITransformer>)ml.BinaryClassification.Trainers.FastTree(new FastTreeBinaryTrainer.Options { LabelColumnName = "flag", NumberOfTrees = 30, CategoricalSplit = true })
            : ml.BinaryClassification.Trainers.LightGbm(new LightGbmBinaryTrainer.Options { LabelColumnName = "flag", NumberOfIterations = 30, UseCategoricalSplit = true }));

    [Theory]
    [InlineData("FastTree")]
    [InlineData("LightGbm")]
    public void TreesOfTwoClassesThatSplitACategoryIntoSets(string trainer)
    {
        Assert.SkipWhen(trainer == "LightGbm" && OperatingSystem.IsMacOS(), "LightGBM has no native library on this platform.");
        var (data, loader) = ManyValued(label: "flag");
        var others = ManyValued("unseen.csv", "never seen", "flag").Data;
        var blend = EnsembleChain.Fit(_ml,
            [new EnsembleMember(ml => ClassesBySets(ml, trainer), 2), new EnsembleMember(ml => ForestOfTwoClasses(ml, 3), 1)], data, EnsembleKind.Binary);

        foreach (var model in new ITransformer[] { ClassesBySets(_ml, trainer).Fit(data), blend })
        {
            foreach (var rows in new[] { data, others })
            {
                var result = ExportAndCompare(model, "flag", data, loader, rows);
                Assert.Equal(["Probability", "Score"], result.MaxAbsDifference.Keys.Order(StringComparer.Ordinal));
                Assert.True(result.Passed, string.Join(", ", result.MaxAbsDifference) + $"; {result.LabelMismatches} labels differ");
            }
        }
    }

    private static RegressionTreeEnsemble TreesOf(ITransformer model)
        => ((ISingleFeaturePredictionTransformer<object>)((TransformerChain<ITransformer>)model).LastTransformer).Model switch
        {
            LightGbmRegressionModelParameters m => m.TrainedTreeEnsemble,
            FastTreeRegressionModelParameters m => m.TrainedTreeEnsemble,
            var other => throw new InvalidOperationException(other.GetType().Name),
        };

    [Fact]
    public void TheWeightsAndRanges_AreReadOutOfTheLambda()
    {
        Assert.Equal([(0.4f, null), (0.6f, null)], EnsembleChain.ReadWeightedMean(EnsembleChain.WeightedMean([2, 3]))!);
        Assert.Equal([(0.25f, null), (0.75f, (-1.5f, 1234567f))], EnsembleChain.ReadWeightedMean(EnsembleChain.WeightedMean([1, 3], (-1.5f, 1234567f), [false, true]))!);
        Assert.Equal([(0.5f, null), (0.5f, (0f, 1f))], EnsembleChain.ReadWeightedMean("(x0, x1) => (1 * x0 + 1 * min(max(x1, 0.0), 1.0)) / 2")!);
        Assert.Null(EnsembleChain.ReadWeightedMean("(x0, x1) => (1 * x0 + 1 * x1 * x1) / 2"));
    }

    [Theory]
    [InlineData("class", DataKind.String, 3)]
    [InlineData("class", DataKind.String, 11)]
    [InlineData("code", DataKind.Single, 3)]
    public void Multiclass(string label, DataKind kind, int classes)
    {
        var (data, loader) = Table(label, kind, classes);
        Func<MLContext, IEstimator<ITransformer>> Member(Func<MLContext, IEstimator<ITransformer>> trainer) => ml => Features(ml)
            .Append(ml.Transforms.Conversion.MapValueToKey(label)).Append(trainer(ml)).Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"));
        var result = ExportAndCompare(EnsembleKind.Multiclass, label, data, loader,
            new EnsembleMember(Member(ml => ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy(label)), 3),
            new EnsembleMember(Member(ml => ml.MulticlassClassification.Trainers.OneVersusAll(ml.BinaryClassification.Trainers.FastTree(label, numberOfTrees: 10), label)), 2));

        Assert.True(result.Passed, string.Join(", ", result.MaxAbsDifference) + $"; {result.LabelMismatches} labels differ");
    }

    [Fact]
    public void ALambdaThatIsNotABlends_IsRefused_AndNothingIsWritten()
    {
        var (data, loader) = Table("value", DataKind.Single);
        var model = Features(_ml).Append(_ml.Regression.Trainers.SingleThreadSdca("value")).Append(_ml.Transforms.Expression("Score", "(s) => s * s", "Score")).Fit(data);

        using var sink = new MemoryStream();
        var refused = Assert.Throws<OnnxExportException>(() => OnnxExport.Write(_ml, model, data, loader, Header.Split(','), "value", sink));
        Assert.Contains("lambda", refused.Message, StringComparison.Ordinal);
        Assert.Equal(0, sink.Length);
    }
}
