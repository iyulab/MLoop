using System.Globalization;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Tests.ML;

/// <summary>A run that is stopped keeps the trials it finished: the experiment says what was tried, and no model is written.</summary>
public class StoppedRunTrialsTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-stopped-run-tests", Guid.NewGuid().ToString("N"));

    public StoppedRunTrialsTests() => Directory.CreateDirectory(Path.Combine(_root, ".mloop"));

    public void Dispose()
    {
        if (Directory.Exists(_root))
            Directory.Delete(_root, true);
    }

    private sealed class OnReport(Action<TrainingProgress> act) : IProgress<TrainingProgress>
    {
        public void Report(TrainingProgress value) => act(value);
    }

    [Fact]
    public async Task ACancelledSearch_RecordsTheTrialsItFinished_AndNoModel()
    {
        var data = Path.Combine(_root, "train.csv");
        var random = new Random(3);
        File.WriteAllLines(data, ["a,b,y", .. Enumerable.Range(0, 300).Select(_ => (A: random.NextDouble(), B: random.NextDouble()))
            .Select(r => string.Create(CultureInfo.InvariantCulture, $"{r.A:F4},{r.B:F4},{3 * r.A + r.B + 0.1 * random.NextDouble():F4}"))]);
        var fileSystem = new FileSystemManager();
        var store = new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem), _root);
        using var stop = new CancellationTokenSource();
        var reported = 0;

        // Stopped by the second finished trial, not by a clock: how long a trial takes is the machine's.
        await Assert.ThrowsAnyAsync<Exception>(() => new TrainingEngine(fileSystem, store).TrainAsync(
            new TrainingConfig
            {
                ModelName = "default",
                DataFile = data,
                LabelColumn = "y",
                Task = "regression",
                Metric = "r_squared",
                TimeLimitSeconds = 300,
                MaxTrials = 50,
            },
            new OnReport(p =>
            {
                if (p.Phase is null && Interlocked.Increment(ref reported) == 2)
                    stop.Cancel();
            }),
            stop.Token));

        var experiment = store.GetExperimentPath("default", "exp-001");
        Assert.False(File.Exists(Path.Combine(experiment, ExperimentLayout.ModelFileName)));
        var trials = File.ReadAllLines(Path.Combine(experiment, ExperimentLayout.TrialsFileName));
        Assert.Equal(reported, trials.Length);
        Assert.True(trials.Length >= 2);
        Assert.DoesNotContain("No trials were recorded", File.ReadAllText(Path.Combine(experiment, ExperimentLayout.ReportFileName)));
        Assert.Equal("failed", (await store.LoadAsync("default", "exp-001", CancellationToken.None)).Status, ignoreCase: true);
    }

    [Fact]
    public void ASecondSearch_ReplacesTheFirstsTrials_OnceItHasOneOfItsOwn()
    {
        var finished = new FinishedTrials(null);
        finished.Report(Trial(1));
        finished.Report(Trial(2));

        finished.NextSearch();
        Assert.Equal([1, 2], finished.Trials.Select(t => t.TrialNumber));

        finished.Report(Trial(1));
        Assert.Equal([1], finished.Trials.Select(t => t.TrialNumber));
        Assert.Equal("r_squared", finished.RankingMetric);
    }

    private static TrainingProgress Trial(int number) => new()
    {
        TrialNumber = number,
        TrainerName = "t",
        Metric = 0.5,
        MetricName = "r_squared",
        ElapsedSeconds = 1,
        Record = new TrialRecord
        {
            TrialNumber = number,
            Trainer = TrainerDescriptor.Of("t"),
            Metrics = new Dictionary<string, double> { ["r_squared"] = 0.5 },
            RuntimeSeconds = 1,
        },
    };
}
