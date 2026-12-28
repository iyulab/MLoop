using MLoop.Search.Candidates;
using MLoop.Search.Tuning;

namespace MLoop.Search.Tests;

/// <summary>
/// A trainer that fits a model for each class costs the more the more classes there are, so the proposer's first pick on a label
/// of many classes is not one of them (measured: a hundred classes, 4,000 rows — 7.9 s for the forest trainer, 0.9 s for maximum entropy).
/// </summary>
public sealed class ClassAwareCostTests
{
    private static string FirstProposed(int classes, bool lightGbm = false, bool withText = false)
    {
        var schemas = CandidateCatalog.Multiclass(name => lightGbm || name != "LightGbm");
        return new EciSchemaProposer([.. schemas.Select(s => (s.Name, s.CostFor(classes, withText)))], seed: 1).Propose();
    }

    [Fact]
    public void ThePerClassTrainers_AreTheOneVersusAllOnes()
        => Assert.Equal(
            ["FastForestOva", "FastTreeOva", "LbfgsLogisticRegressionOva", "SdcaLogisticRegressionOva"],
            CandidateCatalog.Multiclass().Where(c => c.FitsPerClass).Select(c => c.Name).Order(StringComparer.Ordinal));

    [Fact]
    public void NoBinaryOrRegressionTrainer_FitsPerClass()
        => Assert.DoesNotContain(CandidateCatalog.Binary().Concat(CandidateCatalog.Regression()), c => c.FitsPerClass);

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void OnTwoClassesOrFewer_TheCostIsTheTablesOwn(int classes)
        => Assert.All(CandidateCatalog.Multiclass(), c => Assert.Equal(c.InitialCost, c.CostFor(classes)));

    [Fact]
    public void ThePerClassCostGrowsWithTheClasses_AndTheOthersDoNot()
    {
        var all = CandidateCatalog.Multiclass().ToDictionary(c => c.Name);
        Assert.Equal(all["FastTreeOva"].InitialCost * 50, all["FastTreeOva"].CostFor(100), 6);
        Assert.Equal(all["LbfgsMaximumEntropy"].InitialCost, all["LbfgsMaximumEntropy"].CostFor(100));
    }

    [Fact]
    public void OnTwoClasses_TheSearchOpensAsItAlwaysDid_WithTheForestOfTrees()
        => Assert.Equal("FastTreeOva", FirstProposed(2));

    [Theory]
    [InlineData(5)]
    [InlineData(10)]
    [InlineData(100)]
    public void OnFiveClassesOrMore_TheSearchOpensWithATrainerThatFitsOneModel(int classes)
        => Assert.Equal("LbfgsMaximumEntropy", FirstProposed(classes));

    [Fact]
    public void OnFourClasses_TheTreesStillOpen()
        => Assert.Equal("FastTreeOva", FirstProposed(4));

    /// <summary>
    /// Measured on 260 classes and a text column: one fit of L-BFGS maximum entropy took 119 s where SDCA maximum entropy took 6 s and LightGBM 18 s. The first
    /// trial runs to its end whatever the budget, so what opens the search decides how far a short budget is passed.
    /// </summary>
    [Theory]
    [InlineData(TrainerCandidate.ManyClassesWithLightGbm, true)]
    [InlineData(TrainerCandidate.ManyClasses, false)]
    [InlineData(300, true)]
    [InlineData(300, false)]
    public void OnManyClassesReadFromText_TheSearchOpensWithTheTrainerMeasuredCheapest(int classes, bool lightGbm)
        => Assert.Equal("SdcaMaximumEntropy", FirstProposed(classes, lightGbm, withText: true));

    [Theory]
    [InlineData(300, false)]
    [InlineData(TrainerCandidate.ManyClassesWithLightGbm - 1, true)]
    public void WithoutTextOrWithFewerClasses_TheBoostedTreesStillOpen(int classes, bool withText)
        => Assert.Equal("LightGbm", FirstProposed(classes, lightGbm: true, withText));

    /// <summary>Where LightGBM has no build L-BFGS opens, and on twenty classes and 4,000 documents it was the better model.</summary>
    [Fact]
    public void WithoutLightGbm_LbfgsStillOpensBelowManyClasses()
        => Assert.Equal("LbfgsMaximumEntropy", FirstProposed(TrainerCandidate.ManyClasses - 1, withText: true));

    [Fact]
    public void EveryMulticlassTrainer_HasAMeasuredCostOnManyClassesReadFromText()
        => Assert.All(CandidateCatalog.Multiclass(), c => Assert.True(c.ManyClassTextCost > 0, c.Name));

    /// <summary>LightGBM looks for a cancellation between iterations only; the others stop within a pass.</summary>
    [Fact]
    public void OnlyLightGbm_IsHeldToTheTimeLeftBeforeItsFirstTrial()
        => Assert.Equal(["LightGbm"], CandidateCatalog.Multiclass().Where(c => c.ManyClassTextTrialsOfTheOpener is > 1).Select(c => c.Name));
}
