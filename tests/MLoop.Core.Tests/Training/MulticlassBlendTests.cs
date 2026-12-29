using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Training;
using MLoop.Search;
using MLoop.Search.Ensemble;
using MLoop.Search.Validation;

namespace MLoop.Core.Tests.Training;

/// <summary>
/// A blend of multiclass models in one chain: the normalized weighted geometric mean of the members' probabilities, under the
/// members' class names, the same after it is saved and read back, and the same as the selection computed.
/// </summary>
public sealed class MulticlassBlendTests
{
    private sealed class Row
    {
        public float A { get; set; }
        public float B { get; set; }
        public string Kind { get; set; } = "";
    }

    private static readonly MLContext Ml = new(seed: 1);

    private static IDataView Rows(int seed, int classes, int count = 600)
    {
        var random = new Random(seed);
        return Ml.Data.LoadFromEnumerable(Enumerable.Range(0, count).Select(_ =>
        {
            var (a, b) = ((float)random.NextDouble(), (float)random.NextDouble());
            return new Row { A = a, B = b, Kind = "kind " + Math.Clamp((int)((a + 0.4 * b * b + random.NextDouble() * 0.3) / 1.7 * classes), 0, classes - 1) };
        }).ToList());
    }

    private static Func<MLContext, IEstimator<ITransformer>> Member(Func<MLContext, IEstimator<ITransformer>> trainer)
        => ml => ml.Transforms.Concatenate("Features", "A", "B")
            .Append(ml.Transforms.Conversion.MapValueToKey("Kind"))
            .Append(trainer(ml))
            .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

    private static readonly Func<MLContext, IEstimator<ITransformer>> Entropy =
        Member(ml => ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy("Kind"));

    private static readonly Func<MLContext, IEstimator<ITransformer>> Trees =
        Member(ml => ml.MulticlassClassification.Trainers.OneVersusAll(
            ml.BinaryClassification.Trainers.FastTree("Kind", numberOfLeaves: 8, numberOfTrees: 10, minimumExampleCountPerLeaf: 5), "Kind"));

    private static float[][] Scores(IDataView view) => [.. view.GetColumn<VBuffer<float>>("Score").Select(v => v.DenseValues().ToArray())];

    private static double[] GeometricMean((float[] P, int Count)[] members)
    {
        var total = members.Sum(m => m.Count);
        var mean = Enumerable.Range(0, members[0].P.Length)
            .Select(k => Math.Exp(members.Sum(m => m.Count * Math.Log(Math.Max(m.P[k], 1e-6))) / total)).ToArray();
        return [.. mean.Select(v => v / mean.Sum())];
    }

    [Theory]
    [InlineData(3)]
    [InlineData(12)]
    public void TheChain_AnswersTheWeightedGeometricMean_UnderTheClassNames_AndTheSameOnceReadBack(int classes)
    {
        var (train, test) = (Rows(1, classes), Rows(2, classes));
        var chain = EnsembleChain.Fit(Ml, [new EnsembleMember(Entropy, 3), new EnsembleMember(Trees, 2)], train, EnsembleKind.Multiclass, label: "Kind");

        var scored = chain.Transform(test);
        // The members as they are inside the chain: a trainer fitted again is another model.
        var fitted = chain.Where(step => step is IEnumerable<ITransformer>).ToArray();
        Assert.Equal(2, fitted.Length);
        var (entropy, trees) = (Scores(fitted[0].Transform(test)), Scores(fitted[1].Transform(test)));
        var answers = Scores(scored);
        var worst = 0.0;
        for (var r = 0; r < answers.Length; r++)
        {
            var expected = GeometricMean([(entropy[r], 3), (trees[r], 2)]);
            for (var k = 0; k < expected.Length; k++)
                worst = Math.Max(worst, Math.Abs(expected[k] - answers[r][k]));
        }
        Assert.True(worst < 1e-3, $"The chain is {worst} away from the mean.");

        VBuffer<ReadOnlyMemory<char>> names = default;
        scored.Schema["Score"].GetSlotNames(ref names);
        VBuffer<ReadOnlyMemory<char>> expectedNames = default;
        fitted[0].Transform(test).Schema["Score"].GetSlotNames(ref expectedNames);
        Assert.Equal(expectedNames.DenseValues().Select(n => n.ToString()), names.DenseValues().Select(n => n.ToString()));
        var predicted = scored.GetColumn<string>("PredictedLabel").ToArray();
        for (var r = 0; r < predicted.Length; r++)
            Assert.Equal(names.GetItemOrDefault(Array.IndexOf(answers[r], answers[r].Max())).ToString(), predicted[r]);
        Assert.True(Ml.MulticlassClassification.Evaluate(scored, "Kind").MicroAccuracy > 1.5 / classes);
        Assert.DoesNotContain(scored.Schema, c => !c.IsHidden && (c.Name.StartsWith("Member", StringComparison.Ordinal) || c.Name.StartsWith("RawColumn", StringComparison.Ordinal)));

        using var file = new MemoryStream();
        Ml.Model.Save(chain, train.Schema, file);
        file.Position = 0;
        var again = new MLContext().Model.Load(file, out _).Transform(test);
        Assert.Equal(answers, Scores(again));
        Assert.Equal(predicted, again.GetColumn<string>("PredictedLabel"));
    }

    [Fact]
    public void TheSelection_SeesTheSameMeanTheChainServes()
    {
        var (train, test) = (Rows(1, 4), Rows(2, 4));
        RetainedTrial Trial(Func<MLContext, IEstimator<ITransformer>> pipeline) => new(new TrialResult { Trainer = "T" },
            OutOfFoldScores.Read(pipeline(Ml).Fit(train).Transform(test), "Kind", null)!, pipeline);
        RetainedTrial[] retained = [Trial(Entropy), Trial(Trees)];
        static double LogLoss(OutOfFoldScores rows, double[] p)
            => Enumerable.Range(0, rows.Count).Average(r => -Math.Log(Math.Max(p[r * rows.Classes + rows.Class[r]], 1e-15)));

        var plan = EnsembleSelection.Choose(retained, LogLoss, higherIsBetter: false)!;

        Assert.NotNull(plan);
        Assert.True(plan.Score < plan.BestSingleScore);
        for (var r = 0; r < plan.Blended.Count; r++)
        {
            var expected = GeometricMean([.. plan.Members.Select((m, i) => (m.OutOfFold.ClassProbabilities[r], plan.Counts[i]))]);
            for (var k = 0; k < expected.Length; k++)
                Assert.Equal(expected[k], plan.Blended.ClassProbabilities[r][k], 4);
        }
    }
}
