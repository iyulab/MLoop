using System.Text.Json;

namespace MLoop.Tests.Commands;

/// <summary>
/// What a wrong request is told: the cause in the caller's terms and what to do, never a .NET type, a parser's event or nothing at all.
/// </summary>
[Collection("FileSystem")]
public sealed class FailureWordingTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-wording-" + Guid.NewGuid().ToString("N"));

    public FailureWordingTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private async Task ProjectAsync()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression", "--label", "y")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var rows = Enumerable.Range(0, 60).Select(i => FormattableString.Invariant($"{i % 7},{i % 5},{(i % 7) * 2 + (i % 5)}"));
        await File.WriteAllTextAsync("datasets/train.csv", "x,z,y\n" + string.Join('\n', rows) + "\n");
    }

    private static async Task<string> ErrorOf(params string[] args)
    {
        var (exit, stdout, stderr) = await CliRunner.RunAsync(args);
        Assert.True(exit != 0, stdout);
        var root = JsonDocument.Parse(stdout).RootElement;
        var error = (root.TryGetProperty("error", out var e) ? e : root.GetProperty("message")).GetString()!;
        foreach (var text in new[] { error, stderr })
        {
            Assert.DoesNotContain("System.", text, StringComparison.Ordinal);
            Assert.DoesNotContain("MappingStart", text, StringComparison.Ordinal);
            Assert.DoesNotContain("deserialization", text, StringComparison.Ordinal);
        }
        return error;
    }

    [Theory]
    [InlineData("--time takes a whole number, not 'abc'.", "train", "--time", "abc")]
    [InlineData("--from takes a date (2026-01-31), not 'zzz'.", "logs", "--from", "zzz")]
    [InlineData("--size takes a whole number, not 'abc'.", "sample", "create", "--size", "abc")]
    [InlineData("Did you mean --limit for --limt?", "logs", "--limt", "3")]
    [InlineData("--size takes a whole number of 1 or more, not 0.", "sample", "create", "--size", "0")]
    public async Task AValueOrANameTheCommandLineDoesNotTake(string says, params string[] args) =>
        Assert.Contains(says, await ErrorOf([.. args, "--json"]), StringComparison.Ordinal);

    [Theory]
    [InlineData("99999")]
    [InlineData("-1")]
    public async Task APortOutOfRange(string port)
    {
        var (exit, _, stderr) = await CliRunner.RunAsync("serve", "--port", port);
        Assert.Equal(1, exit);
        Assert.Contains($"--port takes a number from 0 to 65535, not {port}.", stderr, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("models: [a]\n", "line 1, column 9: a group of 'name: value' lines belongs there, and the file has a list")]
    [InlineData("project: p\nmodels:\n  default:\n    task: regression\n    label: y\n    training:\n      time_limit_seconds: abc\n", "line 7, column 27: the value is not of the kind")]
    [InlineData("project: \"p\nmodels: x", "the text is not valid YAML")]
    public async Task AConfigurationThatCannotBeRead_NamesTheLine_AndWhatBelongsThere(string yaml, string says)
    {
        await ProjectAsync();
        await File.WriteAllTextAsync("mloop.yaml", yaml);

        Assert.Contains(says, await ErrorOf("train", "datasets/train.csv", "--json"), StringComparison.Ordinal);
        var (exit, stdout, _) = await CliRunner.RunAsync("validate", "--json");
        Assert.Equal(1, exit);
        Assert.Contains(says, JsonDocument.Parse(stdout).RootElement.GetProperty("errors")[0].GetProperty("message").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task APrepStepThatFails_AndAnUnknownOne_AndNothingToSelect()
    {
        await ProjectAsync();
        Assert.StartsWith("Unknown prep step type 'zzz'", await ErrorOf("prep", "plan", "--set", "zzz", "--json"), StringComparison.Ordinal);
        Assert.DoesNotContain("zzz", await File.ReadAllTextAsync("mloop.yaml"), StringComparison.Ordinal);
        Assert.Contains("--drop", await ErrorOf("features", "select", "--json"), StringComparison.Ordinal);

        Assert.Equal(0, (await CliRunner.RunAsync("prep", "plan", "--set", "extract-date", "--columns", "x", "--json")).ExitCode);
        // `prep plan` writes no step that cannot run; one written by hand can lack its column.
        await File.WriteAllTextAsync("mloop.yaml", (await File.ReadAllTextAsync("mloop.yaml")).Replace("column: x", "columns: [x]", StringComparison.Ordinal));
        Assert.Contains("Preprocessing pipeline failed:", await ErrorOf("train", "datasets/train.csv", "--json"), StringComparison.Ordinal);
    }

    [Fact]
    public async Task AMissingFileOfInfo_HasItsReasonInError_WithTheTip()
    {
        await ProjectAsync();
        Assert.Matches("none.csv.*relative path", await ErrorOf("info", "none.csv", "--json"));
    }

    [Fact]
    public async Task AFile_IsAnsweredAlikeWithAndWithoutJson_InAnotherLetterCase_AndWithNoRows()
    {
        await ProjectAsync();
        var (trained, _, trainError) = await CliRunner.RunAsync("train", "datasets/train.csv", "--time", "60", "--max-trials", "5");
        Assert.True(trained == 0, trainError);
        Assert.Equal(0, (await CliRunner.RunAsync("promote", "exp-001", "--force")).ExitCode);
        await File.WriteAllTextAsync("same.csv", "x,z\n1,2\n6,4\n");
        await File.WriteAllTextAsync("case.csv", "X,Z\n1,2\n6,4\n");
        await File.WriteAllTextAsync("none.csv", "x,z\n");
        // Two columns that differ only in case: the one spelled as trained is read, else the last, by either way of asking.
        await File.WriteAllTextAsync("exact.csv", "x,z,X\n1,2,6\n6,4,0\n");
        await File.WriteAllTextAsync("exact-last.csv", "X,z,x\n6,2,1\n0,4,6\n");

        Assert.Equal(0, (await CliRunner.RunAsync("predict", "same.csv", "--output", "same-out.csv")).ExitCode);
        var (exit, _, stderr) = await CliRunner.RunAsync("predict", "case.csv", "--output", "case-out.csv");
        Assert.True(exit == 0, stderr);
        Assert.Equal(File.ReadAllLines("same-out.csv").Skip(1), File.ReadAllLines("case-out.csv").Skip(1));

        var expected = await ScoresAsync("same.csv");
        Assert.NotEqual(expected[0], expected[1]);
        foreach (var file in new[] { "case.csv", "exact.csv", "exact-last.csv" })
        {
            Assert.Equal(expected, await ScoresAsync(file));
            Assert.Equal(0, (await CliRunner.RunAsync("predict", file, "--output", "out.csv")).ExitCode);
            Assert.Equal(ScoreColumn("same-out.csv"), ScoreColumn("out.csv"));
        }
        // A logged row of that kind is read the same way afterwards.
        Assert.Equal(0, (await CliRunner.RunAsync("predict", "exact.csv", "--json", "--log")).ExitCode);
        foreach (var command in new[] { new[] { "drift", "--json" }, ["trigger", "check", "--json"] })
        {
            var (checkExit, checkOut, checkError) = await CliRunner.RunAsync(command);
            Assert.True(checkExit == 0, checkOut + checkError);
        }

        // An earlier answer in the output's place is not left to be read as this one's.
        Assert.Equal(0, (await CliRunner.RunAsync("predict", "none.csv", "--output", "same-out.csv")).ExitCode);
        Assert.Empty(await File.ReadAllTextAsync("same-out.csv"));
        var (jsonExit, stdout, _) = await CliRunner.RunAsync("predict", "none.csv", "--json");
        Assert.Equal((0, 0), (jsonExit, JsonDocument.Parse(stdout).RootElement.GetProperty("count").GetInt32()));
    }

    private static async Task<double[]> ScoresAsync(string file)
    {
        var (exit, stdout, stderr) = await CliRunner.RunAsync("predict", file, "--json");
        Assert.True(exit == 0, stderr);
        return [.. JsonDocument.Parse(stdout).RootElement.GetProperty("predictions").EnumerateArray().Select(p => p.GetProperty("score").GetDouble())];
    }

    private static string[] ScoreColumn(string file)
    {
        var lines = File.ReadAllLines(file).Select(l => l.TrimStart('\uFEFF').Split(',')).ToList();
        var score = Array.FindIndex(lines[0], name => name is "Score" or "PredictedValue" or "y");
        Assert.True(score >= 0, string.Join(',', lines[0]));
        return [.. lines.Skip(1).Select(l => l[score])];
    }
}
