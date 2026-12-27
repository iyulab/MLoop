using System.CommandLine;
using MLoop.CLI;
using MLoop.Core.Models;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>leaderboard.json</c> (a search's ranked trial history) has existed since 0.30.0 with no
/// CLI surface — a consumer had to read the file directly. These exercise <c>mloop list --trials</c>
/// through the real command tree (<see cref="Program.BuildRootCommand"/>), the same path an end-to-end
/// smoke test (`mloop train --task clustering` then `mloop list --trials exp-001`) verified manually.
/// </summary>
[Collection("FileSystem")]
public class ListCommandTrialsTests : IDisposable
{
    private readonly string _testProjectRoot;
    private readonly string _originalDirectory;
    private readonly IFileSystemManager _fileSystem;
    private readonly IProjectDiscovery _projectDiscovery;
    private readonly IExperimentStore _experimentStore;

    public ListCommandTrialsTests()
    {
        _originalDirectory = Directory.GetCurrentDirectory();

        _testProjectRoot = Path.Combine(Path.GetTempPath(), "mloop-list-trials-test-" + Guid.NewGuid());
        Directory.CreateDirectory(_testProjectRoot);
        Directory.CreateDirectory(Path.Combine(_testProjectRoot, ".mloop"));

        _fileSystem = new FileSystemManager();
        _projectDiscovery = new ProjectDiscovery(_fileSystem);

        Directory.SetCurrentDirectory(_testProjectRoot);

        _experimentStore = new ExperimentStore(_fileSystem, _projectDiscovery);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); }
        catch { try { Directory.SetCurrentDirectory(Path.GetTempPath()); } catch { } }

        if (Directory.Exists(_testProjectRoot))
        {
            try { Directory.Delete(_testProjectRoot, recursive: true); } catch { }
        }
    }

    private Task SaveAsync(string experimentId, string status) => _experimentStore.SaveAsync("default", new ExperimentData
    {
        ModelName = "default",
        ExperimentId = experimentId,
        Timestamp = DateTime.UtcNow,
        Status = status,
        Task = "regression",
        Config = new ExperimentConfig { DataFile = "t.csv", LabelColumn = "y", TimeLimitSeconds = 1, Metric = "rmse", TestSplit = 0.2 },
    }, CancellationToken.None);

    /// <summary>What the screen says, whatever colours and line breaks the console it is on puts in.</summary>
    private static string Plain(string screen) => System.Text.RegularExpressions.Regex.Replace(
        System.Text.RegularExpressions.Regex.Replace(screen, "\u001b\\[[0-9;]*m", ""), @"\s+", " ");

    /// <summary>A training that failed or was stopped left an experiment; the list said there was none, and counted "Failed: 0" beside the others.</summary>
    [Fact]
    public async Task ExperimentsThatDidNotComplete_AreCounted_WhenTheyAreNotShown()
    {
        await SaveAsync("exp-001", "Failed");

        var (_, onlyFailed, _) = await CliRunner.RunAsync("list");
        Assert.Contains("No completed experiments: 1 did not complete.", Plain(onlyFailed), StringComparison.Ordinal);
        Assert.Contains("mloop list --all", Plain(onlyFailed), StringComparison.Ordinal);

        await SaveAsync("exp-002", "Completed");
        var (_, both, _) = await CliRunner.RunAsync("list");
        Assert.Contains("Not completed, not shown: 1", Plain(both), StringComparison.Ordinal);
        Assert.DoesNotContain("Failed: 0", Plain(both), StringComparison.Ordinal);

        var (_, all, _) = await CliRunner.RunAsync("list", "--all");
        Assert.Contains("Total: 2 | Completed: 1 | Failed: 1", Plain(all), StringComparison.Ordinal);
    }

    private async Task CreateExperimentWithTrialsAsync(string modelName, string experimentId)
    {
        var trials = new List<TrialRecord>
        {
            new()
            {
                TrialNumber = 1,
                Trainer = new TrainerDescriptor { Name = "KMeans", Parameters = [new("k", "2")] },
                Metrics = new Dictionary<string, double> { ["davies_bouldin_index"] = 0.30 },
                RuntimeSeconds = 0.3
            },
            new()
            {
                TrialNumber = 2,
                Trainer = new TrainerDescriptor { Name = "KMeans", Parameters = [new("k", "3")] },
                Metrics = new Dictionary<string, double> { ["davies_bouldin_index"] = 0.05 },
                RuntimeSeconds = 0.1
            }
        };

        var experiment = new ExperimentData
        {
            ModelName = modelName,
            ExperimentId = experimentId,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "clustering",
            Config = new ExperimentConfig
            {
                DataFile = "test-data.csv",
                LabelColumn = "",
                TimeLimitSeconds = 60,
                Metric = "davies_bouldin_index",
                TestSplit = 0.2
            },
            Metrics = new Dictionary<string, double> { ["davies_bouldin_index"] = 0.05 },
            Trials = trials,
            RankingMetric = "davies_bouldin_index"
        };

        await _experimentStore.SaveAsync(modelName, experiment, CancellationToken.None);
    }

    [Fact]
    public async Task List_Trials_RanksBestFirst()
    {
        // The lower-is-better trial (k=3, 0.05) must rank above k=2 (0.30) — leaderboard.json is
        // already ranked by ExperimentStore.SaveTrialsAsync; this checks the CLI surface preserves
        // that order rather than re-sorting (or not sorting) it.
        await CreateExperimentWithTrialsAsync(ConfigDefaults.DefaultModelName, "exp-001");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("list", "--trials", "exp-001");

        Assert.Equal(0, exitCode);
        var kThreeIndex = stdout.IndexOf("KMeans (k=3)", StringComparison.Ordinal);
        var kTwoIndex = stdout.IndexOf("KMeans (k=2)", StringComparison.Ordinal);
        Assert.True(kThreeIndex >= 0 && kTwoIndex >= 0, $"Expected both trainers in output:\n{stdout}");
        Assert.True(kThreeIndex < kTwoIndex, "Lower davies_bouldin_index (k=3) should rank above k=2");
    }

    [Fact]
    public async Task List_Trials_Json_IsWellFormedAndRanked()
    {
        await CreateExperimentWithTrialsAsync(ConfigDefaults.DefaultModelName, "exp-001");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("list", "--trials", "exp-001", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var trials = doc.RootElement.GetProperty("trials");
        Assert.Equal(2, trials.GetArrayLength());
        Assert.Equal("KMeans (k=3)", trials[0].GetProperty("trainerName").GetString());
    }

    [Fact]
    public async Task List_Trials_UnknownExperiment_ReportsNotFound()
    {
        var (exitCode, _, _) = await CliRunner.RunAsync("list", "--trials", "exp-999");

        Assert.Equal(1, exitCode);
    }
}
