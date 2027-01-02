using System.Reflection;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;

namespace MLoop.Search.Tests;

/// <summary>
/// On the features text makes, LightGBM's bundling is turned off - through a dictionary ML.NET does not publish, so an ML.NET that moves it fails here
/// instead of quietly going back to a data set nothing can stop.
/// </summary>
public sealed class LightGbmBundlingTests
{
    private static readonly TrainerColumns Columns = new("Label", "Features");

    private static IEstimator<ITransformer> LightGbm(MLContext ml, IReadOnlyList<TrainerCandidate> catalog)
    {
        var candidate = catalog.Single(c => c.Name == "LightGbm");
        return candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), Columns, new SearchSettings());
    }

    [Fact]
    public void EveryLightGbmOfTheCatalog_IsFound_AndToldNotToBundle()
    {
        var ml = new MLContext(1);
        Assert.All(new[] { CandidateCatalog.Binary(), CandidateCatalog.Multiclass(), CandidateCatalog.Regression() }, catalog =>
        {
            var trainer = LightGbm(ml, catalog);
            Assert.Equal(1, LightGbmBundling.TurnOff(trainer));
            Assert.Equal("false", Parameters(trainer)["enable_bundle"]);
        });
    }

    [Fact]
    public void ATrainerThatIsNotLightGbm_IsLeftAlone()
    {
        var ml = new MLContext(1);
        var candidate = CandidateCatalog.Multiclass().Single(c => c.Name == "SdcaMaximumEntropy");
        Assert.Equal(0, LightGbmBundling.TurnOff(candidate.Build(ml, candidate.Space.PointAt(candidate.Space.Default), Columns, new SearchSettings())));
    }

    /// <summary>The dictionary is what LightGBM is given: with LightGBM on this platform the model without bundles is the model with them.</summary>
    [Fact]
    public void TheModelIsTheSameWithoutBundles()
    {
        Assert.SkipUnless(HasLightGbm(), "LightGBM has no native library on this platform.");
        var ml = new MLContext(1);
        var random = new Random(5);
        // Each row has a value in one column of forty: features that are never non-zero together, which is what is bundled.
        var rows = Enumerable.Range(0, 400).Select(i =>
        {
            var features = new float[40];
            features[random.Next(40)] = 1 + random.Next(3);
            return new Row { Label = features.Take(20).Sum() + random.NextDouble() > 1.2 ? 1 : 0, Features = features };
        }).ToArray();
        var data = ml.Data.LoadFromEnumerable(rows);

        float[][] Scores(bool bundled)
        {
            var trainer = LightGbm(ml, CandidateCatalog.Multiclass());
            if (!bundled)
                LightGbmBundling.TurnOff(trainer);
            return [.. trainer.Fit(data).Transform(data).GetColumn<float[]>("Score")];
        }

        Assert.Equal(Scores(bundled: true), Scores(bundled: false));
    }

    /// <summary>Only the multiclass trainer is given a largest step: the others were not measured with one.</summary>
    [Fact]
    public void AMulticlassLightGbm_BoundsTheStepOfALeaf()
    {
        var ml = new MLContext(1);
        var candidate = CandidateCatalog.Multiclass().Single(c => c.Name == "LightGbm");
        string StepAt(double rate)
        {
            var settings = candidate.Space.PointAt(candidate.Space.Default);
            var point = candidate.Space.PointOf(candidate.Space.Dimensions.ToDictionary(d => d.Name, d => d.Name == "LearningRate" ? rate : settings[d.Name]));
            return (string)Parameters(candidate.Build(ml, point, Columns, new SearchSettings()))["max_delta_step"];
        }
        // The bound is on what a tree adds, the learning rate included: a slower learner's steps are its own.
        Assert.Equal(2, double.Parse(StepAt(1), System.Globalization.CultureInfo.InvariantCulture), 2);
        Assert.Equal(20, double.Parse(StepAt(0.1), System.Globalization.CultureInfo.InvariantCulture), 1);
        Assert.All(new[] { CandidateCatalog.Binary(), CandidateCatalog.Regression() }, c => Assert.DoesNotContain("max_delta_step", Parameters(LightGbm(ml, c)).Keys));
    }

    /// <summary>Four trees at a learning rate of 1, where the search starts, on ten classes one column tells and a rare one: without the bound the log-loss is past 10. From 50,000 rows ML.NET fits a softmax.</summary>
    [Fact]
    public void AFewTreesOnATableOfManyClasses_DoNotDiverge()
    {
        Assert.SkipUnless(HasLightGbm(), "LightGBM has no native library on this platform.");
        var ml = new MLContext(1);
        var random = new Random(5);
        var rows = Enumerable.Range(0, 55_000).Select(row =>
        {
            var features = new float[40];
            for (var i = 0; i < 6; i++)
                features[i] = random.Next(50);
            // The first rows are of class 0, 1, 2 and so on: the scores come in the order the classes are met.
            var label = row < 11 ? row : random.NextDouble() switch { < 0.02 => 10, < 0.1 => random.Next(10), _ => (int)features[0] / 5 };
            return new Row { Label = label, Features = features };
        }).ToArray();
        var data = ml.Data.LoadFromEnumerable(rows);

        var scored = LightGbm(ml, CandidateCatalog.Multiclass()).Fit(data).Transform(data);
        var probabilities = scored.GetColumn<float[]>("Score").ToArray();
        var loss = rows.Select((r, i) => -Math.Log(Math.Max(probabilities[i][(int)r.Label], 1e-15))).Average();

        Assert.True(loss < 1, $"log-loss {loss:0.###}; knowing only the classes' shares is 2.35");
    }

    private sealed class Row
    {
        public float Label { get; set; }
        [VectorType(40)]
        public float[] Features { get; set; } = [];
    }

    private static bool HasLightGbm()
        => System.Runtime.InteropServices.NativeLibrary.TryLoad("lib_lightgbm", typeof(Microsoft.ML.Trainers.LightGbm.LightGbmMulticlassTrainer).Assembly, null, out _);

    private static Dictionary<string, object> Parameters(IEstimator<ITransformer> trainer)
    {
        const BindingFlags hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        IEnumerable<object> steps = trainer.GetType().GetField("_estimators", hidden)?.GetValue(trainer) is System.Collections.IEnumerable chain ? chain.Cast<object>() : [trainer];
        var step = steps.Single(s => s.GetType().Namespace == "Microsoft.ML.Trainers.LightGbm");
        for (var type = step.GetType(); type is not null; type = type.BaseType)
        {
            if (type.GetField("GbmOptions", hidden)?.GetValue(step) is Dictionary<string, object> options)
                return options;
        }
        throw new InvalidOperationException("No GbmOptions on ML.NET's LightGBM trainer.");
    }
}
