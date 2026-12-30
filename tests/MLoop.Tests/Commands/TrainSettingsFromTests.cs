using System.Text;
using System.Text.Json;
using MLoop.Tests.Documentation;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --settings-from</c> and <c>retrain --no-search</c> — an earlier run's trainer and hyperparameters trained again without a search, and
/// refused in words when they cannot be had.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainSettingsFromTests : IClassFixture<EveryCommandRunsContractTests.TrainedProject>
{
    private readonly EveryCommandRunsContractTests.TrainedProject _project;

    public TrainSettingsFromTests(EveryCommandRunsContractTests.TrainedProject project) => _project = project;

    private JsonElement Winner(string experiment)
    {
        var file = Path.Combine(_project.Root, "models", "default", "staging", experiment, "leaderboard.json");
        var trials = JsonDocument.Parse(File.ReadAllText(file)).RootElement.GetProperty("trials").EnumerateArray().ToList();
        return trials.Where(t => t.TryGetProperty("selected", out var s) && s.GetBoolean()).Concat(trials).First().GetProperty("trainer");
    }

    private List<string> Experiments() => [.. Directory.GetDirectories(Path.Combine(_project.Root, "models", "default", "staging")).Select(d => Path.GetFileName(d)!).Order(StringComparer.Ordinal)];

    private int Trials(string experiment)
        => File.ReadLines(Path.Combine(_project.Root, "models", "default", "staging", experiment, "trials.ndjson")).Count(l => !string.IsNullOrWhiteSpace(l));

    [Fact]
    public async Task TheEarlierRunsSettings_AreTrainedOnce_ByHandAndInATurn()
    {
        var expected = Winner("exp-001").GetRawText();
        var before = Experiments();
        var seen = await _project.RunAsync("train", "datasets/train.csv", "--settings-from", "production", "--no-promote");
        Assert.True(seen.Exit == 0, seen.Out + seen.Err);
        var made = Assert.Single(Experiments().Except(before));
        Assert.Equal(1, Trials(made));
        Assert.Equal(expected, Winner(made).GetRawText());

        // Refused before an experiment is made: nothing recorded under that name, and an option only a search reads.
        before = Experiments();
        foreach (var (args, why) in new (string[], string)[]
        {
            (["--settings-from", "exp-999"], "are not there"),
            (["--settings-from", "../exp-001"], "is not an experiment id"),
            (["--settings-from", "exp-001", "--max-trials", "3"], "--max-trials would do nothing"),
        })
        {
            var refused = await _project.RunAsync(["train", "datasets/train.csv", "--no-promote", .. args]);
            Assert.NotEqual(0, refused.Exit);
            Assert.Contains(why, System.Text.RegularExpressions.Regex.Replace(refused.Out + refused.Err, @"\s+", " "), StringComparison.Ordinal);
        }
        Assert.Equal(before, Experiments());

        // Every logged answer was wrong: the turn trains, and each model it trains is production's settings on the new rows.
        var labels = Directory.EnumerateFiles(Path.Combine(_project.Root, ".mloop", "logs"), "*.jsonl", SearchOption.AllDirectories)
            .SelectMany(File.ReadLines).Select(line => JsonDocument.Parse(line).RootElement)
            .Select(e => $"{e.GetProperty("id").GetString()},{(e.GetProperty("output").GetString() == "yes" ? "no" : "yes")},1");
        var file = Path.Combine(_project.Root, "labels.csv");
        await File.WriteAllTextAsync(file, "id,actual,weight\n" + string.Join('\n', labels) + "\n", new UTF8Encoding(false));
        var told = await _project.RunAsync("feedback", "add", "--from-file", file, "--id-column", "id", "--actual-column", "actual", "--weight-column", "weight", "--json");
        Assert.True(told.Exit == 0, told.Out + told.Err);
        var turn = await _project.RunAsync("retrain", "--no-search", "--json");
        Assert.True(turn.Exit == 0, turn.Out + turn.Err);
        var trained = turn.Json().GetProperty("trained").EnumerateArray().Select(t => t.GetProperty("experimentId").GetString()).ToList();
        Assert.Equal(2, trained.Count);
        Assert.All(trained, id =>
        {
            Assert.NotNull(id);
            Assert.Equal(1, Trials(id));
            Assert.Equal(expected, Winner(id).GetRawText());
        });
    }
}
