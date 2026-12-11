using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Export;
using MLoop.Core.Runtime;

namespace MLoop.Core.Tests.Export;

/// <summary>
/// The head of an encoder-trained classifier as a graph: the numbers read out of the saved model are the model's, the graph
/// written from them answers as the model does, and a model that is not that head is refused rather than written in part.
/// </summary>
public class OnnxLinearHeadTests
{
    private const string Vector = "Picture.embedding";

    private sealed class Row
    {
        [VectorType(3)]
        public float[] Vector { get; set; } = [];

        public string Label { get; set; } = "";
    }

    private static (MLContext Ml, IDataView Data) Rows()
    {
        var ml = new MLContext(seed: 0);
        var rng = new Random(3);
        string[] classes = ["a", "b", "c"];
        var rows = Enumerable.Range(0, 90).Select(i =>
        {
            var vector = new float[3];
            for (var d = 0; d < 3; d++)
                vector[d] = (float)(rng.NextDouble() * 0.4 - 0.2) + (d == i % 3 ? 0.7f : 0f);
            return new Row { Vector = vector, Label = classes[i % 3] };
        }).ToList();
        var definition = SchemaDefinition.Create(typeof(Row));
        definition.Single(c => c.MemberName == nameof(Row.Vector)).ColumnName = Vector;
        return (ml, ml.Data.LoadFromEnumerable(rows, definition));
    }

    private static ITransformer Head(MLContext ml, IDataView data, bool shifted = false)
    {
        var scaling = shifted
            // fixZero: false subtracts each slot's minimum before scaling — the offset the head's graph does not carry.
            ? ml.Transforms.NormalizeMinMax("Features", Vector, fixZero: false)
            : ml.Transforms.NormalizeMinMax("Features", Vector);
        return ml.Transforms.Conversion.MapValueToKey("Label", "Label")
            .Append(scaling)
            .Append(ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy("Label", "Features"))
            .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"))
            .Fit(data);
    }

    [Fact]
    public void The_numbers_read_from_the_model_give_the_models_scores()
    {
        var (ml, data) = Rows();
        var model = Head(ml, data);

        var head = OnnxLinearHead.Read(model, Vector);

        Assert.Equal((3, 3), (head.Dimension, head.Classes));
        var vectors = data.GetColumn<float[]>(Vector).ToList();
        var scores = model.Transform(data).GetColumn<VBuffer<float>>("Score").Select(s => s.DenseValues().ToArray()).ToList();
        foreach (var (vector, score) in vectors.Zip(scores))
        {
            // softmax(W · (x ⊙ scale) + b), by hand.
            var logits = Enumerable.Range(0, head.Classes)
                .Select(c => head.Biases[c] + Enumerable.Range(0, head.Dimension).Sum(d => (double)head.Weights[c * head.Dimension + d] * vector[d] * head.Scale[d]))
                .ToArray();
            var total = logits.Sum(Math.Exp);
            for (var c = 0; c < head.Classes; c++)
                Assert.Equal(score[c], Math.Exp(logits[c]) / total, tolerance: 1e-5);
        }
    }

    [Fact]
    public void The_written_graph_answers_as_the_model_does()
    {
        Assert.SkipWhen(OnnxRuntimeNative.Unavailable() is not null, "ONNX Runtime's native library is not on this machine");
        var (ml, data) = Rows();
        var model = Head(ml, data);
        var path = Path.Combine(Path.GetTempPath(), $"mloop-head-{Guid.NewGuid():N}.onnx");
        try
        {
            using (var stream = File.Create(path))
                OnnxLinearHead.Write(OnnxLinearHead.Read(model, Vector), stream);

            var graph = OnnxVerification.RunHead(path, data.GetColumn<float[]>(Vector).ToList());

            var scores = model.Transform(data).GetColumn<VBuffer<float>>("Score").Select(s => s.DenseValues().ToArray()).ToList();
            Assert.Equal(scores.Count, graph.Length);
            foreach (var (expected, actual) in scores.Zip(graph))
                Assert.All(expected.Zip(actual), pair => Assert.Equal(pair.First, pair.Second, tolerance: 1e-5f));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void A_scaling_that_shifts_the_vector_is_refused_rather_than_written_without_the_shift()
    {
        var (ml, data) = Rows();
        var model = Head(ml, data, shifted: true);

        var refusal = Assert.Throws<OnnxExportException>(() => OnnxLinearHead.Read(model, Vector));

        Assert.Contains("shifts the vector", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_head_that_reads_another_column_is_refused()
    {
        var (ml, data) = Rows();
        var model = Head(ml, data);

        var refusal = Assert.Throws<OnnxExportException>(() => OnnxLinearHead.Read(model, "Other.embedding"));

        Assert.Contains("'Other.embedding'", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_model_with_another_kind_of_classifier_is_refused()
    {
        var (ml, data) = Rows();
        var model = ml.Transforms.Conversion.MapValueToKey("Label", "Label")
            .Append(ml.Transforms.NormalizeMinMax("Features", Vector))
            .Append(ml.MulticlassClassification.Trainers.NaiveBayes("Label", "Features"))
            .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"))
            .Fit(data);

        Assert.Throws<OnnxExportException>(() => OnnxLinearHead.Read(model, Vector));
    }
}
