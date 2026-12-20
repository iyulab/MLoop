using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers.FastTree;
using MLoop.Core.Training;
using MLoop.Search;
using MLoop.Search.Ensemble;
using MLoop.Search.Validation;

namespace MLoop.Core.Tests.Training;

/// <summary>
/// A trial whose trainer gives a score and no probability (FastForest) is weighed in a blend on the probability the run would save
/// it with, and the blend has to beat it like any other trial.
/// </summary>
public sealed class EnsembleMemberProbabilityTests
{
    private sealed class Row
    {
        public float A { get; set; }
        public float B { get; set; }
        public bool Label { get; set; }
    }

    private static readonly MLContext Ml = new(seed: 1);

    private static IDataView Rows(int seed, int count = 400)
    {
        var random = new Random(seed);
        return Ml.Data.LoadFromEnumerable(Enumerable.Range(0, count).Select(_ =>
        {
            var (a, b) = ((float)random.NextDouble(), (float)random.NextDouble());
            return new Row { A = a, B = b, Label = a * b + random.NextDouble() * 0.4 > 0.45 };
        }).ToList());
    }

    private static IEstimator<ITransformer> Forest(MLContext ml) => ml.Transforms.Concatenate("Features", "A", "B")
        .Append(ml.BinaryClassification.Trainers.FastForest(new FastForestBinaryTrainer.Options
        {
            NumberOfTrees = 20,
            NumberOfLeaves = 8,
            NumberOfThreads = 1,
            Seed = 1,
            LabelColumnName = "Label",
            FeatureColumnName = "Features",
        }));

    private static IEstimator<ITransformer> Logistic(MLContext ml) => ml.Transforms.Concatenate("Features", "A", "B")
        .Append(ml.BinaryClassification.Trainers.LbfgsLogisticRegression(labelColumnName: "Label"));

    private static RetainedTrial Trial(string trainer, Func<MLContext, IEstimator<ITransformer>> pipeline)
        => new(new TrialResult { Trainer = trainer }, OutOfFoldScores.Read(pipeline(Ml).Fit(Rows(1)).Transform(Rows(2)), "Label", null)!, pipeline);

    private static double Auc(OutOfFoldScores rows, double[] answers)
    {
        double wins = 0, pairs = 0;
        for (var i = 0; i < answers.Length; i++)
            for (var j = 0; j < answers.Length; j++)
                if (rows.Label[i] && !rows.Label[j])
                {
                    pairs++;
                    wins += answers[i] > answers[j] ? 1 : answers[i] == answers[j] ? 0.5 : 0;
                }
        return wins / pairs;
    }

    [Fact]
    public void AForest_GetsAProbabilityThatKeepsItsOrder_AndItsMemberServesTheSameOne()
    {
        var bare = Trial("FastForest", Forest);
        Assert.Null(bare.OutOfFold.Probability);

        var trial = TrainingRunner.WithProbability(Ml, bare);

        Assert.NotNull(trial.OutOfFold.Probability);
        Assert.Equal(Auc(bare.OutOfFold, [.. bare.OutOfFold.Score]), Auc(trial.OutOfFold, [.. trial.OutOfFold.Probability]), 3);

        // One member that counts: the saved chain answers with the member's own probability, which is what the selection saw.
        var chain = EnsembleChain.Fit(Ml, [new EnsembleMember(trial.Pipeline, 1)], Rows(1), EnsembleKind.Binary);
        using var file = new MemoryStream();
        Ml.Model.Save(chain, Rows(1).Schema, file);
        file.Position = 0;
        var served = Ml.Model.Load(file, out _).Transform(Rows(2)).GetColumn<float>("Probability").ToArray();
        Assert.Equal(trial.OutOfFold.Probability.Count, served.Length);
        for (var i = 0; i < served.Length; i++)
            Assert.Equal(trial.OutOfFold.Probability[i], served[i], 4);
    }

    [Fact]
    public void ABlend_HasToBeatAForestThatIsTheBestTrial()
    {
        RetainedTrial[] retained = [.. new[] { Trial("FastForest", Forest), Trial("Logistic", Logistic) }.Select(t => TrainingRunner.WithProbability(Ml, t))];

        var plan = EnsembleSelection.Choose(retained, Auc, higherIsBetter: true);

        var best = retained.Max(t => Auc(t.OutOfFold, [.. t.OutOfFold.Probability!]));
        Assert.True(plan is null || (plan.BestSingleScore == best && plan.Score > best), $"{plan?.Score} and {plan?.BestSingleScore} against {best}");
    }

    [Fact]
    public void ATrialWithAProbability_ComesBackAsItIs()
    {
        var trial = Trial("Logistic", Logistic);

        Assert.Same(trial, TrainingRunner.WithProbability(Ml, trial));
    }

    [Fact]
    public void ScoresThatAreNotNumbers_AreLeftOutRatherThanCalibrated()
    {
        var view = Ml.Data.LoadFromEnumerable(new[] { new Scored { Label = true, Score = float.NaN }, new Scored { Label = false, Score = 1 } });
        var trial = new RetainedTrial(new TrialResult { Trainer = "FastForest" }, OutOfFoldScores.Read(view, "Label", null)!, Forest);

        Assert.Same(trial, TrainingRunner.WithProbability(Ml, trial));
    }

    private sealed class Scored
    {
        public bool Label { get; set; }
        public float Score { get; set; }
    }
}
