using System.Globalization;
using MLoop.Core.Models;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>event:</c> — a table some rows of which were still being watched: the event and its time are kept from the features, whichever of the two
/// is the label, and training says what learning such rows as finished ones does to the answers.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainEventTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Directory.CreateTempSubdirectory("mloop-event-").FullName;

    public TrainEventTests() => Directory.SetCurrentDirectory(_workspace);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static readonly EventDeclaration Declared = new() { Column = "left", Time = "months" };

    private static ModelDefinition Definition(EventDeclaration? declared, string task = "regression", Dictionary<string, ColumnOverride>? columns = null)
        => new() { Task = task, Label = "months", Event = declared, Columns = columns };

    [Fact]
    public void A_declaration_the_run_can_keep_to_has_no_conflict()
    {
        Assert.Null(ModelTrainingConfig.EventConflict(Definition(null, "clustering")));
        Assert.Null(ModelTrainingConfig.EventConflict(Definition(Declared)));
        // The label's own declared type is no conflict: it is no feature.
        Assert.Null(ModelTrainingConfig.EventConflict(Definition(Declared, columns: new() { ["months"] = new() { Type = "numeric" } })));
    }

    [Theory]
    [InlineData("left", null, "regression", "names two columns")]
    [InlineData("left", "LEFT", "regression", "both the event and its time")]
    [InlineData("left", "months", "clustering", "applies to binary-classification")]
    public void A_declaration_the_run_could_not_keep_to_is_refused_with_the_reason(string? column, string? time, string task, string expected)
        => Assert.Contains(expected, ModelTrainingConfig.EventConflict(Definition(new() { Column = column, Time = time }, task)), StringComparison.Ordinal);

    [Fact]
    public void A_column_of_the_event_declared_a_feature_is_refused()
        => Assert.Contains("never a feature", ModelTrainingConfig.EventConflict(Definition(Declared, columns: new() { ["left"] = new() { Type = "categorical" } })), StringComparison.Ordinal);

    [Theory]
    [InlineData("regression", "months", "left", "times are too short")]
    [InlineData("binary-classification", "left", "months", "chance is too low")]
    public async Task The_other_column_is_no_feature_and_the_run_says_what_it_learned(string task, string label, string other, string consequence)
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", task)).ExitCode);
        Directory.SetCurrentDirectory("p");
        var random = new Random(5);
        File.WriteAllLines("datasets/train.csv", ["plan,use,left,months", .. Enumerable.Range(0, 240).Select(i =>
        {
            var use = random.NextDouble() * 10;
            var (until, watched) = (1 + use * 3 + random.NextDouble() * 5, random.NextDouble() * 36);
            return string.Create(CultureInfo.InvariantCulture, $"{(i % 3 == 0 ? "basic" : "full")},{use:F2},{(until < watched ? "yes" : "no")},{Math.Min(until, watched):F2}");
        })]);
        var yaml = File.ReadAllText("mloop.yaml");
        File.WriteAllText("mloop.yaml", yaml.Insert(yaml.IndexOf($"    task: {task}", StringComparison.Ordinal), "    event:\n      column: left\n      time: months\n"));

        var run = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", label, "--time", "60", "--max-trials", "3");

        var said = string.Join(' ', $"{run.Stdout} {run.Stderr}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        Assert.True(run.ExitCode == 0, said);
        Assert.Contains(consequence, said, StringComparison.Ordinal);
        Assert.DoesNotContain("Unknown", said, StringComparison.Ordinal);
        var fileSystem = new FileSystemManager();
        var schema = (await new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem)).LoadAsync("default", "exp-001", CancellationToken.None)).Config.InputSchema!;
        Assert.Equal(["plan", "use"], schema.Columns.Where(c => c.Purpose == "Feature").Select(c => c.Name).Order(StringComparer.Ordinal));

        // A row to predict has neither.
        File.WriteAllLines("datasets/ask.csv", ["plan,use", "basic,3.5"]);
        var asked = await CliRunner.RunAsync("predict", "datasets/ask.csv", "--experiment", "exp-001");
        Assert.True(asked.ExitCode == 0, asked.Stdout + asked.Stderr);

        File.WriteAllText("mloop.yaml", File.ReadAllText("mloop.yaml").Replace($"{(other == "left" ? "column" : "time")}: {other}", $"{(other == "left" ? "column" : "time")}: missing", StringComparison.Ordinal));
        var refused = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", label, "--time", "60", "--max-trials", "3");
        Assert.Equal(1, refused.ExitCode);
        Assert.Contains("'missing'", refused.Stdout + refused.Stderr, StringComparison.Ordinal);
    }
}
