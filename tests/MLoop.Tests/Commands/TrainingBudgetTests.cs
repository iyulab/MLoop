using MLoop.CLI.Infrastructure.Configuration;
using MLoop.CLI.Infrastructure.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// Whether a run estimates its time budget from the data — the one rule <c>mloop train</c> and a <c>POST /train</c> job follow
/// (<see cref="TrainingInput.EstimatesTheBudget"/>).
/// </summary>
public class TrainingBudgetTests
{
    private static ModelDefinition Definition(string task = "regression", int? time = null, int? trials = null) => new()
    {
        Task = task,
        Label = "y",
        Training = time is null && trials is null ? null : new TrainingSettings { TimeLimitSeconds = time, MaxTrials = trials },
    };

    [Fact]
    public void ATableWithNoLimit_IsEstimated() => Assert.True(TrainingInput.EstimatesTheBudget(Definition()));

    [Fact]
    public void AGivenTimeLimit_IsSpentAsGiven() => Assert.False(TrainingInput.EstimatesTheBudget(Definition(time: 60)));

    [Fact]
    public void ATrialLimit_BoundsTheWorkItself() => Assert.False(TrainingInput.EstimatesTheBudget(Definition(trials: 5)));

    [Fact]
    public void ADirectoryOfImages_IsNotProbedByRows() => Assert.False(TrainingInput.EstimatesTheBudget(Definition(task: "image-classification")));
}
