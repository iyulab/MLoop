using Microsoft.ML;
using MLoop.Core.Training;

namespace MLoop.Core.Tests.Training;

/// <summary>The regression trainers a search is given follow the label: a Poisson regression is of counts, and fails on a value below zero.</summary>
public class RegressionTrainersTests
{
    private sealed class Row
    {
        public float X { get; set; }
        public float Y { get; set; }
    }

    [Theory]
    [InlineData(-0.5f, false)]
    [InlineData(0f, true)]
    public void PoissonRegression_IsLeftOut_WhenALabelIsBelowZero(float lowest, bool offered)
    {
        var data = new MLContext(seed: 1).Data.LoadFromEnumerable([new Row { X = 1, Y = 3 }, new Row { X = 2, Y = float.NaN }, new Row { X = 3, Y = lowest }]);

        var trainers = TrainingRunner.RegressionTrainers(data, "Y");

        Assert.Equal(offered, trainers("LbfgsPoissonRegression"));
        Assert.True(trainers("FastTree"));
        Assert.True(trainers("Sdca"));
    }

    [Theory]
    [InlineData("NeuralNetwork")]
    [InlineData("ExtraTrees")]
    public void TheNetworkAndTheForest_AreOfferedOnlyForABlend(string trainer)
    {
        var data = new MLContext(seed: 1).Data.LoadFromEnumerable([new Row { X = 1, Y = 3 }]);

        Assert.False(TrainingRunner.RegressionTrainers(data, "Y")(trainer));
        Assert.True(TrainingRunner.RegressionTrainers(data, "Y", forABlend: true)(trainer));
    }

    [Fact]
    public void TheRandomForest_IsLeftOutOfABlendsSearch_UnlessItIsNamed()
    {
        var data = new MLContext(seed: 1).Data.LoadFromEnumerable([new Row { X = 1, Y = 3 }]);

        Assert.True(TrainingRunner.RegressionTrainers(data, "Y")("FastForest"));
        Assert.False(TrainingRunner.RegressionTrainers(data, "Y", forABlend: true)("FastForest"));
        Assert.False(TrainingRunner.RegressionTrainers(data, "Y", forABlend: true, ["LightGbm"])("FastForest"));
        Assert.True(TrainingRunner.RegressionTrainers(data, "Y", forABlend: true, ["LightGbm", "fastforest"])("FastForest"));
        Assert.True(TrainingRunner.RegressionTrainers(data, "Y", forABlend: true, withForest: true)("FastForest"));
    }
}
