using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Tests.Documentation;

namespace MLoop.Tests.Commands;

/// <summary>
/// The whole loop of <c>mloop retrain</c> through the commands a user runs: the answers turn around and a turn learns them, they turn
/// back and a turn brings the first model back, the inputs move with no label and a turn says so.
/// </summary>
[Collection("FileSystem")]
public sealed class RetrainLoopRunTests : IClassFixture<EveryCommandRunsContractTests.TrainedProject>
{
    private readonly EveryCommandRunsContractTests.TrainedProject _project;

    public RetrainLoopRunTests(EveryCommandRunsContractTests.TrainedProject project) => _project = project;

    private string InProject(params string[] parts) => Path.Combine([_project.Root, .. parts]);

    /// <summary>Records, for every logged answer of <paramref name="experiment"/>, the class it did not answer.</summary>
    private async Task SayEveryAnswerWasWrong(string experiment)
    {
        var rows = Directory.EnumerateFiles(InProject(".mloop", "logs"), "*.jsonl", SearchOption.AllDirectories)
            .SelectMany(File.ReadLines)
            .Select(line => JsonDocument.Parse(line).RootElement)
            .Where(e => e.GetProperty("experimentId").GetString() == experiment)
            .Select(e => $"{e.GetProperty("id").GetString()},{(e.GetProperty("output").GetString() == "yes" ? "no" : "yes")},1");
        var file = InProject($"labels-{experiment}.csv");
        await File.WriteAllTextAsync(file, "id,actual,weight\n" + string.Join('\n', rows) + "\n", new UTF8Encoding(false));
        await Run("feedback", "add", "--from-file", file, "--id-column", "id", "--actual-column", "actual", "--weight-column", "weight", "--json");
    }

    private async Task<EveryCommandRunsContractTests.Seen> Run(params string[] args)
    {
        var seen = await _project.RunAsync(args);
        Assert.True(seen.Exit == 0, string.Join(' ', args) + Environment.NewLine + seen.Out + seen.Err);
        return seen;
    }

    [Fact]
    public async Task A_change_is_learned_undone_and_a_move_of_the_inputs_is_reported()
    {
        // The answers turned around: a model of the new rows is clearly better, and production changes to it.
        await SayEveryAnswerWasWrong("exp-001");
        var learned = (await Run("retrain", "--json")).Json();
        Assert.True(learned.GetProperty("outcome").GetString() == "promoted", learned.ToString());
        Assert.True(learned.GetProperty("evidence").GetProperty("worse").GetBoolean());
        Assert.Equal(["recent", "original-and-recent"], learned.GetProperty("trained").EnumerateArray().Select(t => t.GetProperty("recipe").GetString()));
        var promoted = learned.GetProperty("productionAfter").GetString()!;
        Assert.NotEqual("exp-001", promoted);

        // What decided was kept out of what was trained on.
        var files = InProject(".mloop", "retrain", "default", learned.GetProperty("turn").GetString()!);
        var trainedOn = File.ReadLines(Path.Combine(files, "recent.csv")).Skip(1).ToHashSet(StringComparer.Ordinal);
        var decidedOn = File.ReadLines(Path.Combine(files, "kept-out.csv")).Skip(1).ToList();
        Assert.Equal(400, trainedOn.Count + decidedOn.Count);
        Assert.DoesNotContain(decidedOn, trainedOn.Contains);
        // They are the rows the models were tested on too: nothing was set apart from the training rows a second time.
        foreach (var trained in learned.GetProperty("trained").EnumerateArray().Select(t => t.GetProperty("experimentId").GetString()!))
        {
            using var experiment = JsonDocument.Parse(await File.ReadAllTextAsync(InProject("models", "default", "staging", trained, "metadata.json")));
            Assert.Equal(decidedOn.Count, experiment.RootElement.GetProperty("result").GetProperty("testRows").GetInt32());
        }

        // They turned back: the first model returns, with nothing trained.
        await Run("predict", "datasets/predict.csv", "--log");
        await SayEveryAnswerWasWrong(promoted);
        var undone = (await Run("retrain", "--json")).Json();
        Assert.True(undone.GetProperty("outcome").GetString() == "rolled-back", undone.ToString());
        Assert.Equal("exp-001", undone.GetProperty("productionAfter").GetString());
        Assert.Equal(JsonValueKind.Null, undone.GetProperty("trained").ValueKind);
        // What was read says how the model that gave the answers did on them: it gave every one, and every one was wrong.
        var read = undone.GetProperty("evidence");
        Assert.Equal(read.GetProperty("labeledRows").GetInt32(), read.GetProperty("productionRows").GetInt32());
        Assert.Equal(0, read.GetProperty("value").GetDouble());

        // Both changes of production name their turn.
        var history = (await Run("promote", "--history", "--json")).Out;
        Assert.Contains(learned.GetProperty("turn").GetString()!, history, StringComparison.Ordinal);
        Assert.Contains(undone.GetProperty("turn").GetString()!, history, StringComparison.Ordinal);

        // Rows from elsewhere, and nobody says what was right: nothing to learn from, and the turn says what moved.
        var random = new Random(5);
        await File.WriteAllTextAsync(InProject("datasets", "moved.csv"), "x,z,w\n" + string.Concat(Enumerable.Range(0, 400).Select(_ =>
            string.Create(CultureInfo.InvariantCulture, $"{5 + random.NextDouble():F4},{random.NextDouble():F4},{random.NextDouble():F4}\n"))));
        await Run("predict", "datasets/moved.csv", "--log");
        var quiet = (await Run("retrain", "--json")).Json();
        Assert.Equal("nothing-new", quiet.GetProperty("outcome").GetString());
        Assert.True(quiet.GetProperty("evidence").GetProperty("inputsMoved").GetBoolean());
        Assert.Contains("'x'", quiet.GetProperty("reason").GetString(), StringComparison.Ordinal);

        // The text account of the same turns.
        var text = System.Text.RegularExpressions.Regex.Replace((await Run("retrain", "--history")).Out, @"\s+", " ");
        Assert.Contains($"exp-001 → {promoted}", text, StringComparison.Ordinal);
        Assert.Contains($"{promoted} → exp-001", text, StringComparison.Ordinal);
    }
}
