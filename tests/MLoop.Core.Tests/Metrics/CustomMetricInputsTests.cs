using Microsoft.ML;
using MLoop.Core.Metrics;
using MLoop.Core.Tests;

namespace MLoop.Core.Tests.Metrics;

/// <summary>
/// The arrays a metric script receives have the types <c>MetricContext</c> documents, one entry per
/// labeled row, predictions and labels aligned.
/// </summary>
public class CustomMetricInputsTests
{
    private sealed class Row
    {
        public float X { get; set; }
        public bool Flag { get; set; }
        public float Value { get; set; }
        public string Kind { get; set; } = "";
    }

    private static readonly MLContext Ml = new(seed: 1);

    private static IDataView Data()
    {
        var rows = Enumerable.Range(0, 60).Select(i => new Row
        {
            X = i / 60f,
            Flag = i % 2 == 0,
            Value = i * 0.5f,
            Kind = (i % 3) switch { 0 => "a", 1 => "b", _ => "c" },
        });
        return Ml.Data.LoadFromEnumerable(rows);
    }

    [Fact]
    public void Binary_IsBoolPredictionsAndLabels()
    {
        var data = Data();
        var model = Ml.Transforms.Concatenate("Features", "X")
            .Append(Ml.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression("Flag")).Fit(data);

        var (predictions, labels, _, _) = CustomMetricInputs.Of(model.Transform(data), "binary-classification", "Flag")!;

        var p = Assert.IsType<bool[]>(predictions);
        var y = Assert.IsType<bool[]>(labels);
        Assert.Equal(60, p.Length);
        Assert.Equal(30, y.Count(v => v));
    }

    [Fact]
    public void Multiclass_IsClassIndicesOfTheScoreSlots()
    {
        var data = Data();
        var model = Ml.Transforms.Conversion.MapValueToKey("Kind")
            .Append(Ml.Transforms.Concatenate("Features", "X", "Value"))
            .Append(Ml.MulticlassClassification.Trainers.SingleThreadSdcaMaximumEntropy("Kind")).Fit(data);

        var (predictions, labels, _, _) = CustomMetricInputs.Of(model.Transform(data), "multiclass-classification", "Kind")!;

        var p = Assert.IsType<int[]>(predictions);
        var y = Assert.IsType<int[]>(labels);
        Assert.Equal(60, p.Length);
        Assert.Equal([0, 1, 2], y.Distinct().Order());
        Assert.All(p, c => Assert.InRange(c, 0, 2));
    }

    [Fact]
    public void Regression_IsFloatScoresAndLabels()
    {
        var data = Data();
        var model = Ml.Transforms.Concatenate("Features", "X")
            .Append(Ml.Regression.Trainers.SingleThreadSdca("Value")).Fit(data);

        var (predictions, labels, _, _) = CustomMetricInputs.Of(model.Transform(data), "regression", "Value")!;

        Assert.Equal(60, Assert.IsType<float[]>(predictions).Length);
        Assert.Equal(29.5f, Assert.IsType<float[]>(labels).Max());
    }

    private sealed class Partial
    {
        public float X { get; set; }
        public float Label { get; set; }
    }

    private sealed class ScoredPartial
    {
        public float Label { get; set; }
        public float Probability { get; set; }
    }

    [Fact]
    public void Binary_scores_are_the_probabilities_of_the_same_rows_as_the_labels_when_a_row_has_no_label()
    {
        // Labels on 0/1 with gaps (NaN) in the middle: the rows without a label leave every array at once.
        var rows = Enumerable.Range(0, 60).Select(i => new Partial
        {
            X = i / 60f,
            Label = i % 7 == 3 ? float.NaN : (i % 2 == 0 ? 1f : 0f),
        }).ToArray();
        var data = Ml.Data.LoadFromEnumerable(rows);
        var training = Ml.Data.FilterRowsByMissingValues(data, "Label");
        var model = Ml.Transforms.Conversion.ConvertType("Truth", "Label", Microsoft.ML.Data.DataKind.Boolean)
            .Append(Ml.Transforms.Concatenate("Features", "X"))
            .Append(Ml.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression("Truth")).Fit(training);
        var scored = model.Transform(data);

        var inputs = CustomMetricInputs.Of(scored, "binary-classification", "Label")!;

        var expected = Ml.Data.CreateEnumerable<ScoredPartial>(scored, reuseRowObject: false)
            .Where(r => !float.IsNaN(r.Label)).ToArray();
        var scores = Assert.IsType<float[]>(inputs.Scores);
        var labels = Assert.IsType<bool[]>(inputs.Labels);
        Assert.Equal(expected.Length, scores.Length);
        Assert.Equal(expected.Length, labels.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Probability, scores[i]);
            Assert.Equal(expected[i].Label > 0, labels[i]);
        }
    }

    [Fact]
    public void Binary_log_loss_from_the_scores_is_the_log_loss_ml_net_reports()
    {
        var data = Data();
        var model = Ml.Transforms.Concatenate("Features", "X")
            .Append(Ml.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression("Flag")).Fit(data);
        var scored = model.Transform(data);

        var inputs = CustomMetricInputs.Of(scored, "binary-classification", "Flag")!;

        var scores = Assert.IsType<float[]>(inputs.Scores);
        var labels = Assert.IsType<bool[]>(inputs.Labels);
        // ML.NET's binary log loss is in bits.
        var bits = scores.Select((q, i) => -Math.Log2(Math.Max(1e-15, labels[i] ? q : 1 - q))).Average();
        Assert.Equal(Ml.BinaryClassification.Evaluate(scored, "Flag").LogLoss, bits, 1e-4);
    }

    private sealed class NamedAnswer
    {
        public string Answer { get; set; } = "";
    }

    [Fact]
    public void Multiclass_class_names_name_each_answer_as_the_model_writes_it_and_the_scores_give_its_log_loss()
    {
        var data = Data();
        var model = Ml.Transforms.Conversion.MapValueToKey("Kind")
            .Append(Ml.Transforms.Concatenate("Features", "X", "Value"))
            .Append(Ml.MulticlassClassification.Trainers.SingleThreadSdcaMaximumEntropy("Kind"))
            .Append(Ml.Transforms.Conversion.MapKeyToValue("Answer", "PredictedLabel")).Fit(data);
        var scored = model.Transform(data);

        var inputs = CustomMetricInputs.Of(scored, "multiclass-classification", "Kind")!;

        var names = Assert.IsAssignableFrom<IReadOnlyList<string>>(inputs.ClassNames);
        var predictions = Assert.IsType<int[]>(inputs.Predictions);
        var answers = Ml.Data.CreateEnumerable<NamedAnswer>(scored, reuseRowObject: false).Select(r => r.Answer).ToArray();
        Assert.Equal(answers.Length, predictions.Length);
        for (var i = 0; i < answers.Length; i++)
            Assert.Equal(answers[i], names[predictions[i]], StringComparer.Ordinal);

        var scores = Assert.IsType<float[][]>(inputs.Scores);
        var labels = Assert.IsType<int[]>(inputs.Labels);
        var nats = scores.Select((row, i) => -Math.Log(Math.Max(1e-15, row[labels[i]]))).Average();
        Assert.Equal(Ml.MulticlassClassification.Evaluate(scored, "Kind").LogLoss, nats, 1e-4);
    }

    [Fact]
    public void Regression_scores_are_the_predicted_values()
    {
        var data = Data();
        var model = Ml.Transforms.Concatenate("Features", "X")
            .Append(Ml.Regression.Trainers.SingleThreadSdca("Value")).Fit(data);

        var inputs = CustomMetricInputs.Of(model.Transform(data), "regression", "Value")!;

        Assert.Equal(Assert.IsType<float[]>(inputs.Predictions), Assert.IsType<float[]>(inputs.Scores));
        Assert.Null(inputs.ClassNames);
    }

    [Fact]
    public void ATaskTheContractDoesNotCover_IsNull()
        => Assert.Null(CustomMetricInputs.Of(Data(), "clustering", "Value"));

    private sealed class Answer
    {
        public bool Label { get; set; }
        public float Score { get; set; }
        public float Probability { get; set; }
    }

    private static readonly Answer[] Answers =
    [
        new() { Label = true, Score = 2f, Probability = 0.55f },
        new() { Label = false, Score = 0.5f, Probability = 0.52f },
        new() { Label = false, Score = -1f, Probability = 0.3f },
    ];

    private static MLoop.Core.Models.ProbabilityCalibration Shift(double b)
        => new("platt", 1, b, null, null, 3, "test", null, null, null, DateTimeOffset.UnixEpoch);

    [Fact]
    public void OutOfFold_AnswersAsTheServedModelDoes()
    {
        var kept = MLoop.Search.Validation.OutOfFoldScores.Read(Ml.Data.LoadFromEnumerable(Answers), "Label", null)!;

        // Calibrated: the answer follows the calibrated probability, which the raw score's sign no longer tells.
        var calibrated = CustomMetricInputs.OutOfFold(kept, [4, 0, 2], 5, Shift(-0.1), null);
        Assert.Equal([true, false, false], Assert.IsType<bool[]>(calibrated.Predictions));
        var served = Assert.IsType<float[]>(calibrated.Scores);
        Assert.All(served.Zip(Answers), pair => Assert.True(pair.First < pair.Second.Probability));
        Assert.Equal([4, 0, 2], calibrated.Rows);

        // Not calibrated: the trainer's own probability, and the answer it draws from its score.
        var plain = CustomMetricInputs.OutOfFold(kept, [4, 0, 2], 5, null, null);
        Assert.Equal([true, true, false], Assert.IsType<bool[]>(plain.Predictions));
        Assert.Equal(Answers.Select(a => a.Probability), Assert.IsType<float[]>(plain.Scores));
    }

    [Fact]
    public void OutOfFold_OfATrainerWithoutProbabilities_HasThoseOfTheCalibratorInTheModel()
    {
        var kept = MLoop.Search.Validation.OutOfFoldScores.Read(
            Ml.Transforms.DropColumns("Probability").Fit(Ml.Data.LoadFromEnumerable(Answers)).Transform(Ml.Data.LoadFromEnumerable(Answers)), "Label", null)!;

        Assert.Null(CustomMetricInputs.OutOfFold(kept, [0, 1, 2], 3, null, null).Scores);
        Assert.Equal([0.9f, 0.6f, 0.2f], Assert.IsType<float[]>(CustomMetricInputs.OutOfFold(kept, [0, 1, 2], 3, null, [0.9f, 0.6f, 0.2f]).Scores));
    }
}
