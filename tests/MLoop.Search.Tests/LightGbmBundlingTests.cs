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
