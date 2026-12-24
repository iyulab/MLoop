using Microsoft.ML;
using MLoop.Core.Evaluation;

namespace MLoop.Core.Tests.Evaluation;

/// <summary>Two binary models compared by how they order the same rows.</summary>
public class PairedRankingTests
{
    private sealed class Row
    {
        public bool Label { get; set; }
        public float Score { get; set; }
    }

    private static (bool[] Positive, float[] Strong, float[] Weak) Rows(int count, double share, int digits = 6)
    {
        var random = new Random(11);
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var positive = Enumerable.Range(0, count).Select(_ => random.NextDouble() < share).ToArray();
        return (positive,
            [.. positive.Select(p => (float)Math.Round(Normal() + (p ? 2 : 0), digits))],
            [.. positive.Select(p => (float)Math.Round(Normal() + (p ? 0.5 : 0), digits))]);
    }

    [Theory]
    [InlineData(6)]
    [InlineData(0)]   // many rows of one score
    public void ItsAucIsTheEvaluators(int digits)
    {
        var (positive, strong, weak) = Rows(3000, 0.1, digits);
        var ml = new MLContext(seed: 1);
        double Auc(float[] scores) => ml.BinaryClassification.EvaluateNonCalibrated(ml.Data.LoadFromEnumerable(
            positive.Zip(scores, (p, s) => new Row { Label = p, Score = s })), predictedLabelColumnName: "Label").AreaUnderRocCurve;

        var result = PairedComparison.CompareRanking("auc", positive, strong, weak);

        Assert.Equal(1 - Auc(strong), result.Candidate, 6);
        Assert.Equal(1 - Auc(weak), result.Baseline, 6);
        Assert.Equal(PairedVerdict.CandidateBetter, result.Verdict);
        Assert.InRange(result.Difference, result.Low, result.High);
    }

    [Fact]
    public void AveragePrecision_IsThePrecisionAtEachPositive()
    {
        // positives at places 1 and 3: (1/1 + 2/3) / 2
        var result = PairedComparison.CompareRanking("auprc", [true, false, true, false], [4, 3, 2, 1], [1, 2, 3, 4]);
        Assert.Equal(1 - (1 + 2.0 / 3) / 2, result.Candidate, 9);
        Assert.Equal(1 - (1.0 / 2 + 2.0 / 4) / 2, result.Baseline, 9);
    }

    [Fact]
    public void AWeightCountsARowThatManyTimes()
    {
        var (positive, strong, weak) = Rows(200, 0.3);
        var weights = Enumerable.Range(0, 200).Select(i => i % 3 == 0 ? 2.0 : 1.0).ToArray();
        int[] twice = [.. Enumerable.Range(0, 200).SelectMany(i => Enumerable.Repeat(i, (int)weights[i]))];

        var weighted = PairedComparison.CompareRanking("auc", positive, strong, weak, weights);
        var repeated = PairedComparison.CompareRanking("auc", [.. twice.Select(i => positive[i])], [.. twice.Select(i => strong[i])], [.. twice.Select(i => weak[i])]);

        Assert.Equal(repeated.Candidate, weighted.Candidate, 9);
        Assert.Equal(repeated.Baseline, weighted.Baseline, 9);
    }

    [Fact]
    public void ModelsOfOneSkill_AreRarelyToldApart_AndRowsOfOneClassNever()
    {
        var told = 0;
        for (var seed = 0; seed < 40; seed++)
        {
            var random = new Random(seed);
            var positive = Enumerable.Range(0, 300).Select(_ => random.NextDouble() < 0.2).ToArray();
            float[] Scores() => [.. positive.Select(p => (float)(random.NextDouble() + (p ? 0.4 : 0)))];
            if (PairedComparison.CompareRanking("auc", positive, Scores(), Scores()).Verdict != PairedVerdict.Indistinguishable)
                told++;
        }
        Assert.InRange(told, 0, 6);   // one in twenty expected

        var one = PairedComparison.CompareRanking("auc", [true, true], [1, 2], [2, 1]);
        Assert.Equal((0, PairedVerdict.Indistinguishable), (one.Rows, one.Verdict));
        Assert.Throws<ArgumentException>(() => PairedComparison.CompareRanking("f1_score", [true, false], [1, 2], [2, 1]));
    }
}
