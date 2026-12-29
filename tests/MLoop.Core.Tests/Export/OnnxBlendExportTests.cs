using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Export;
using MLoop.Core.Training;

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
        var zip = Path.Combine(_dir, "model.zip");
        _ml.Model.Save(EnsembleChain.Fit(_ml, members, data, kind, label: kind == EnsembleKind.Multiclass ? label : null), data.Schema, zip);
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
        return OnnxVerification.Compare(model, data, result, onnx);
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
