using System.Globalization;
using System.Text;
using System.Text.Json;

namespace MLoop.Tests.Commands;

/// <summary>
/// A file says one thing to every command: white space around cells and names, and rows with too few or too many cells, do not make
/// <c>predict</c>, <c>predict --json</c>, <c>evaluate</c> and <c>explain</c> read different tables. And a project file that cannot be read
/// is an error where its settings decide the answer.
/// </summary>
[Collection("FileSystem")]
public sealed class OneReadingOfAFileTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Directory.CreateTempSubdirectory("mloop-one-reading-").FullName;

    public OneReadingOfAFileTests() => Directory.SetCurrentDirectory(_workspace);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static string[][] Table(int rows, int seed)
    {
        var rng = new Random(seed);
        return [["x", "plan", "y"], .. Enumerable.Range(0, rows).Select(_ =>
        {
            var x = rng.NextDouble();
            var plan = rng.Next(2) == 0 ? "basic" : "pro";
            return new[] { x.ToString("F4", CultureInfo.InvariantCulture), plan, (10 * x + (plan == "pro" ? 20 : 0)).ToString("F3", CultureInfo.InvariantCulture) };
        })];
    }

    private static void Write(string path, IEnumerable<string[]> rows) => File.WriteAllLines(path, rows.Select(r => string.Join(',', r)), new UTF8Encoding(false));

    private async Task TrainAsync(IEnumerable<string[]> table)
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        Write("datasets/train.csv", table);
        var (exit, stdout, stderr) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "6");
        Assert.True(exit == 0, stdout + stderr);
        await CliRunner.RunAsync("promote", "exp-001");
    }

    private static async Task<JsonElement> JsonAsync(params string[] args)
    {
        var (exit, stdout, stderr) = await CliRunner.RunAsync([.. args, "--json"]);
        Assert.True(exit == 0, stdout + stderr);
        return JsonDocument.Parse(stdout).RootElement.Clone();
    }

    private static double Rmse(JsonElement evaluation) => evaluation.GetProperty("testMetrics").GetProperty("rmse").GetDouble();

    private static async Task<double[]> FileScoresAsync(string file)
    {
        var (exit, stdout, stderr) = await CliRunner.RunAsync("predict", file, "--output", "out.csv");
        Assert.True(exit == 0, stdout + stderr);
        var lines = File.ReadAllLines("out.csv").Where(l => l.Length > 0).Select(l => l.Split(',')).ToArray();
        var score = Array.IndexOf(lines[0], "Score");
        return [.. lines[1..].Select(l => Math.Round(double.Parse(l[score], CultureInfo.InvariantCulture), 2))];
    }

    private static async Task<double[]> JsonScoresAsync(string file)
        => [.. (await JsonAsync("predict", file)).GetProperty("predictions").EnumerateArray().Select(p => Math.Round(p.GetProperty("score").GetDouble(), 2))];

    [Fact]
    public async Task PaddedCellsAndNames_AreReadAsTheCleanFile_ByEveryCommand()
    {
        await TrainAsync(Table(300, 1));
        var clean = Table(60, 2);
        Write("clean.csv", clean);
        Write("padded.csv", clean.Select(r => r.Select(c => $" {c} ").ToArray()));

        Assert.Equal(await FileScoresAsync("clean.csv"), await FileScoresAsync("padded.csv"));
        Assert.Equal(await JsonScoresAsync("clean.csv"), await JsonScoresAsync("padded.csv"));
        Assert.Equal(await FileScoresAsync("padded.csv"), await JsonScoresAsync("padded.csv"));
        Assert.Equal(Rmse(await JsonAsync("evaluate", "exp-001", "clean.csv")), Rmse(await JsonAsync("evaluate", "exp-001", "padded.csv")), 9);
        Assert.Equal(
            (await JsonAsync("explain", "exp-001", "--data", "clean.csv")).GetProperty("baseline").GetDouble(),
            (await JsonAsync("explain", "exp-001", "--data", "padded.csv")).GetProperty("baseline").GetDouble(), 9);
    }

    /// <summary>The same table, as exports write it: notes, and a second column whose name only white space tells from an input's.</summary>
    [Fact]
    public async Task NotesAndANearlyEqualName_DoNotChangeTheTable_ForAnyCommand()
    {
        await TrainAsync(Table(300, 1));
        var clean = Table(60, 2);
        Write("clean.csv", clean);
        Write("units.csv", [["# mm", "name", "EUR"], .. clean]);
        Write("notes.csv", [.. clean[..4], ["// checked by hand"], .. clean[4..], ["//" + clean[5][0], .. clean[5][1..]]]);
        Write("twin.csv", clean.Select((r, i) => new[] { i == 0 ? " x" : "0.5" }.Concat(r).ToArray()));
        Write("twinlast.csv", clean.Select((r, i) => r.Append(i == 0 ? " x" : "0.5").ToArray()));
        var scores = await FileScoresAsync("clean.csv");
        var rmse = Rmse(await JsonAsync("evaluate", "exp-001", "clean.csv"));
        var baseline = (await JsonAsync("explain", "exp-001", "--data", "clean.csv")).GetProperty("baseline").GetDouble();

        foreach (var withPrep in new[] { false, true })
        {
            if (withPrep)
                await File.WriteAllTextAsync("mloop.yaml", (await File.ReadAllTextAsync("mloop.yaml"))
                    .Replace("    task: regression", "    task: regression\n    prep:\n      - type: fill-missing\n        columns: [plan]\n        method: constant\n        value: basic", StringComparison.Ordinal));
            foreach (var file in new[] { "units.csv", "notes.csv", "twin.csv", "twinlast.csv" })
            {
                Assert.Equal(scores, await FileScoresAsync(file));
                Assert.Equal(scores, await JsonScoresAsync(file));
                Assert.Equal(rmse, Rmse(await JsonAsync("evaluate", "exp-001", file)), 9);
                Assert.Equal(baseline, (await JsonAsync("explain", "exp-001", "--data", file)).GetProperty("baseline").GetDouble(), 9);
                var info = await JsonAsync("info", file);
                Assert.Equal(60, info.GetProperty("fileInfo").GetProperty("lineCount").GetInt32());
                Assert.Equal(JsonValueKind.Object, info.GetProperty("profile").ValueKind);
                Assert.Equal(60, (await JsonAsync("sample", "create", "--from", file, "--size", "1000", "--output", "sample.csv")).GetProperty("totalRows").GetInt32());
                if (!withPrep)
                    continue;
                var (exit, stdout, stderr) = await CliRunner.RunAsync("prep", "run", "--input", file, "--output", "prep.csv");
                Assert.True(exit == 0, stdout + stderr);
                Assert.Equal(61, File.ReadLines("prep.csv").Count(line => line.Length > 0));
            }
        }
        Assert.Equal((await JsonAsync("analyze", "profile", "clean.csv")).GetProperty("data").GetRawText(),
            (await JsonAsync("analyze", "profile", "notes.csv")).GetProperty("data").GetRawText());
        Assert.Contains((await JsonAsync("predict", "notes.csv")).GetProperty("warnings").EnumerateArray(),
            w => w.GetString()!.StartsWith("2 line(s) that start with // are read as notes", StringComparison.Ordinal));
    }

    /// <summary>The loader reads NA as a missing number, so the model does: a schema that said "category" left a model nothing could be asked of.</summary>
    [Theory]
    [InlineData("NA")]
    [InlineData("N/A")]
    [InlineData("?")]
    public async Task ANumberColumnWithMissingMarks_IsTrainedOnAndAnsweredAsNumbers(string mark)
    {
        var table = Table(300, 1).Select((r, i) => i % 10 == 3 ? [r[0], r[1], r[2], mark] : new[] { r[0], r[1], r[2], i == 0 ? "z" : (i % 7).ToString(CultureInfo.InvariantCulture) });
        await TrainAsync(table.Select(r => new[] { r[3], r[0], r[1], r[2] }));

        Assert.Equal(await FileScoresAsync("datasets/train.csv"), await JsonScoresAsync("datasets/train.csv"));
        Assert.True(Rmse(await JsonAsync("evaluate", "exp-001", "datasets/train.csv")) < 5);
    }

    [Fact]
    public async Task AModelTrainedOnPaddedCells_KnowsItsCategories()
    {
        await TrainAsync(Table(300, 1).Select(r => r.Select(c => $" {c} ").ToArray()));
        var clean = Table(60, 2);
        Write("clean.csv", clean);

        var scores = await JsonScoresAsync("clean.csv");

        // The run is recorded with the file it was given, not with a copy of it
        Assert.EndsWith("train.csv", JsonDocument.Parse(await File.ReadAllTextAsync("models/default/staging/exp-001/config.json")).RootElement.GetProperty("dataFile").GetString());

        // The plan moves the answer by 20: a model that takes both plans for unseen ones is off by about 10 everywhere.
        Assert.True(scores.Zip(clean[1..], (s, r) => Math.Abs(s - double.Parse(r[2], CultureInfo.InvariantCulture))).Average() < 5);
    }

    [Fact]
    public async Task ARowOfAnotherWidth_IsAnsweredAlike_WithAWarningThatNamesItsLine()
    {
        await TrainAsync(Table(300, 1));
        var table = Table(40, 2);
        table[3] = [table[3][0]];
        table[5] = [.. table[5], "extra"];
        Write("uneven.csv", table);

        Assert.Equal(await FileScoresAsync("uneven.csv"), await JsonScoresAsync("uneven.csv"));
        foreach (var answer in new[] { await JsonAsync("predict", "uneven.csv"), await JsonAsync("evaluate", "exp-001", "uneven.csv") })
            Assert.Contains(answer.GetProperty("warnings").EnumerateArray(),
                w => w.GetString()!.StartsWith("2 row(s) do not have the 3 cells the header names (line 4 has 1)", StringComparison.Ordinal));
    }

    [Fact]
    public async Task AProjectFileThatCannotBeRead_StopsThePrediction_AndAStepDeclaredAfterTrainingIsNotTheModels()
    {
        await TrainAsync(Table(300, 1));
        Write("clean.csv", Table(20, 2));
        var project = await File.ReadAllTextAsync("mloop.yaml");

        await File.WriteAllTextAsync("mloop.yaml", project + "\nintegrity: refuse_changed_model\n");
        foreach (var args in new string[][] { ["predict", "clean.csv", "--json"], ["predict", "clean.csv", "--output", "o.csv"] })
        {
            var (exit, stdout, stderr) = await CliRunner.RunAsync(args);
            Assert.Equal(1, exit);
            Assert.Contains("mloop.yaml cannot be read", stdout + stderr, StringComparison.Ordinal);
        }

        // The experiment records the steps it was trained after: none here, whatever the file declares now.
        await File.WriteAllTextAsync("mloop.yaml", project);
        var before = await JsonAsync("predict", "clean.csv");
        await File.WriteAllTextAsync("mloop.yaml", project.Replace("    task: regression", "    task: regression\n    prep:\n      - type: remove-columns\n        columns: [x]", StringComparison.Ordinal));
        var after = await JsonAsync("predict", "clean.csv");
        Assert.Contains("remove-columns", (await CliRunner.RunAsync("prep", "plan", "--list")).Stdout, StringComparison.Ordinal);
        Assert.Equal(before.GetProperty("predictions").GetRawText(), after.GetProperty("predictions").GetRawText());
    }

    [Fact]
    public async Task ADamagedStateFile_IsSaidWithoutTheReadersOwnWords()
    {
        await TrainAsync(Table(300, 1));
        Write("clean.csv", Table(20, 2));
        await File.WriteAllTextAsync("models/default/production/metadata.json", "{\"a\":");

        var (exit, stdout, _) = await CliRunner.RunAsync("predict", "clean.csv", "--json");

        Assert.Equal(1, exit);
        var error = JsonDocument.Parse(stdout).RootElement.GetProperty("error").GetString()!;
        Assert.Contains("metadata.json exists but cannot be read", error, StringComparison.Ordinal);
        Assert.DoesNotContain("Inner:", error, StringComparison.Ordinal);
    }
}
