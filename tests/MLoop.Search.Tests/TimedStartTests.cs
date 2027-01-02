using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;
using MLoop.Search.Tuning;

namespace MLoop.Search.Tests;

public class TimedStartTests
{
    private static readonly SearchSpace Space = CandidateCatalog.LightGbmSpace;
    private static readonly SearchPoint Cheap = Space.PointAt(Space.Default);   // 4 trees of 4 leaves

    private static SearchPoint Start(int trees)
    {
        var defaults = CandidateCatalog.Multiclass().First(c => c.Name == "LightGbm").StartingPoints[^1];
        return Space.PointOf(new Dictionary<string, double>(defaults) { ["NumberOfTrees"] = trees });
    }

    [Fact]
    public void AStartThatFitsTheTimeLeft_IsTriedAsItIs()
    {
        var start = Start(25);
        Assert.Same(start, TimedStart.Within(start, [(Cheap, 0.5)], secondsLeft: 20));
    }

    [Fact]
    public void AStartThatDoesNot_HasTheTreesThatDo_AndARateRaisedToMatch()
    {
        var start = Start(25);
        var held = TimedStart.Within(start, [(Cheap, 2.0)], secondsLeft: 15)!;

        Assert.Equal(12, held.Int("NumberOfTrees"));
        Assert.Equal(0.1 * 25 / 12, held["LearningRate"], 9);
        Assert.Equal(start.Int("NumberOfLeaves"), held.Int("NumberOfLeaves"));
        Assert.True(TimedStart.Work(held) * 2.0 / TimedStart.Work(Cheap) <= 15);
    }

    [Fact]
    public void WithOneTrialTimed_AStartKeepsEightTrees_AndTheRateStaysInBounds()
    {
        var held = TimedStart.Within(Start(25), [(Cheap, 10.0)], secondsLeft: 15)!;

        Assert.Equal(TimedStart.FewestTrees, held.Int("NumberOfTrees"));
        Assert.Equal(TimedStart.HighestRate, held["LearningRate"]);
    }

    [Fact]
    public void TwoTrialsTimed_TellTheTreesTimeFromTheRest()
    {
        // 8 s a trial whatever the trees, and a tenth of a second for each of 25: a hundred take 18 s, where the last trial times four is 42.
        (SearchPoint, double)[] timed = [(Cheap, 8.0 + Seconds(Cheap)), (Start(25), 8.0 + Seconds(Start(25)))];
        var start = Start(100);

        Assert.Same(start, TimedStart.Within(start, timed, secondsLeft: 18.1 * TimedStart.Slack));
        var held = TimedStart.Within(start, timed, secondsLeft: 14.1 * TimedStart.Slack)!;
        Assert.InRange(held.Int("NumberOfTrees"), 59, 61);

        static double Seconds(SearchPoint point) => 0.1 * TimedStart.Work(point)!.Value / Math.Log2(31);
    }

    [Fact]
    public void AStartHeldToHardlyMoreThanTheLastTrial_IsNotTried()
        => Assert.Null(TimedStart.Within(Start(100), [(Cheap, 1.0), (Start(25), 10.0)], secondsLeft: 15));

    [Fact]
    public void ATrainerWithoutTrees_IsNotHeld()
    {
        var network = CandidateCatalog.Regression().First(c => c.Name == NetworkName);
        var start = network.Space.PointOf(network.StartingPoints[^1]);
        Assert.Same(start, TimedStart.Within(start, [(network.Space.PointAt(network.Space.Default), 5.0)], secondsLeft: 1));
    }

    private static string NetworkName => Networks.NetworkTrainer.Name;
}
