using System.Text;
using System.Text.Json;
using MLoop.Tests.Documentation;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>mloop retrain</c> on a project with a promoted model and four hundred logged answers (the command-runs guard's project): what a
/// turn reads as its window, and what its record says about the labels' weights.
/// </summary>
[Collection("FileSystem")]
public sealed class RetrainCommandTests : IClassFixture<EveryCommandRunsContractTests.TrainedProject>
{
    private readonly EveryCommandRunsContractTests.TrainedProject _project;

    public RetrainCommandTests(EveryCommandRunsContractTests.TrainedProject project) => _project = project;

    /// <summary>Logged answers, each with the class production did not answer — labels that say production is wrong.</summary>
    private List<(string Id, string Wrong)> Answers(int skip, int count)
    {
        var logs = Directory.EnumerateFiles(Path.Combine(_project.Root, ".mloop", "logs"), "*.jsonl", SearchOption.AllDirectories);
        return [.. logs.SelectMany(File.ReadLines)
            .Select(line => JsonDocument.Parse(line).RootElement)
            .Select(e => (e.GetProperty("id").GetString()!, e.GetProperty("output").GetString() == "yes" ? "no" : "yes"))
            .Skip(skip).Take(count)];
    }

    private async Task Label(int skip, int count)
    {
        var file = Path.Combine(_project.Root, $"labels-{skip}.csv");
        await File.WriteAllTextAsync(file,
            "id,actual,weight\n" + string.Join('\n', Answers(skip, count).Select(a => $"{a.Id},{a.Wrong},1")) + "\n", new UTF8Encoding(false));
        var seen = await _project.RunAsync("feedback", "add", "--from-file", file, "--id-column", "id", "--actual-column", "actual",
            "--weight-column", "weight", "--json");
        Assert.True(seen.Exit == 0, seen.Out + seen.Err);
    }

    private async Task RefusesAsync(string cause)
    {
        var run = await _project.RunAsync("retrain", "--json");
        Assert.Equal(1, run.Exit);
        var error = run.Json().GetProperty("error");
        Assert.StartsWith(cause, error.GetProperty("message").GetString(), StringComparison.Ordinal);
        Assert.Contains("task: binary-classification", error.GetProperty("hint").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Labels_too_few_to_judge_are_read_again_with_the_next_turns()
    {
        await Label(0, 20);
        var first = await _project.RunAsync("retrain", "--json");
        Assert.True(first.Exit == 0, first.Out + first.Err);
        var evidence = first.Json().GetProperty("evidence");
        Assert.Equal("kept", first.Json().GetProperty("outcome").GetString());
        Assert.True(evidence.GetProperty("tooFewToJudge").GetBoolean());
        Assert.Equal(20, evidence.GetProperty("labeledRows").GetInt32());
        Assert.Equal(20, evidence.GetProperty("weightedRows").GetInt32());
        Assert.Contains("too few to tell", first.Json().GetProperty("reason").GetString(), StringComparison.Ordinal);

        // Twenty more: the window is both sets, and forty wrong answers say production got worse.
        await Label(20, 20);
        var second = (await _project.RunAsync("retrain", "--json")).Json();
        Assert.Equal(40, second.GetProperty("evidence").GetProperty("labeledRows").GetInt32());
        Assert.True(second.GetProperty("evidence").GetProperty("worse").GetBoolean());

        // No label since: nothing new, though the first window was once left open.
        var third = (await _project.RunAsync("retrain", "--json")).Json();
        Assert.Equal("nothing-new", third.GetProperty("outcome").GetString());

        // The history names every turn and says why, in text too.
        var history = await _project.RunAsync("retrain", "--history");
        Assert.True(history.Exit == 0, history.Out + history.Err);
        var text = System.Text.RegularExpressions.Regex.Replace(history.Out, @"\s+", " "); // lines wrap at the console's width
        Assert.Contains("too few to tell", text, StringComparison.Ordinal);
        Assert.Contains("20 of 20 labels carry a recorded weight", text, StringComparison.Ordinal);

        // Without the file that says what the model learns, a turn fails for that reason, even with no label to learn from.
        var yaml = Path.Combine(_project.Root, "mloop.yaml");
        var declared = await File.ReadAllTextAsync(yaml);
        File.Delete(yaml);
        await RefusesAsync("mloop.yaml is missing");
        await File.WriteAllTextAsync(yaml, "");
        await RefusesAsync("mloop.yaml does not declare the model 'default'");
        Assert.Contains("binary-classification", declared, StringComparison.Ordinal);
        await File.WriteAllTextAsync(yaml, declared.Replace("binary-classification", "clustering", StringComparison.Ordinal));
        await RefusesAsync("mloop.yaml declares 'default' as clustering");
        await File.WriteAllTextAsync(yaml, declared);

        // The rest of the labels, and the training file gone: the turn learns from the labels alone and says why not from the file too.
        await Label(40, 360);
        File.Delete(Path.Combine(_project.Root, "datasets", "train.csv"));
        var alone = (await _project.RunAsync("retrain", "--json")).Json();
        Assert.True(alone.GetProperty("outcome").GetString() == "promoted", alone.ToString());
        var trained = alone.GetProperty("trained").EnumerateArray().ToDictionary(t => t.GetProperty("recipe").GetString()!);
        Assert.NotEqual(JsonValueKind.Null, trained["recent"].GetProperty("experimentId").ValueKind);
        Assert.StartsWith("not trained:", trained["original-and-recent"].GetProperty("error").GetString(), StringComparison.Ordinal);
        Assert.Equal(0, trained["original-and-recent"].GetProperty("rows").GetInt32());
    }
}
