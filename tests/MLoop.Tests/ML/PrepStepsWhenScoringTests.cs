using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace MLoop.Tests.ML;

/// <summary>
/// The steps training applies to its file (<c>prep:</c>) reached the rows of <c>mloop predict</c> alone: <c>evaluate</c>, <c>threshold</c>,
/// <c>calibrate</c>, <c>explain</c> and the server read the file as it was. With a fill, that measured the model on missing values where it
/// had learned from filled ones, with no warning; with a rename, it refused a file <c>predict</c> answers.
/// </summary>
[Collection("FileSystem")]
public sealed class PrepStepsWhenScoringTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-prep-scoring-tests", Guid.NewGuid().ToString("N"));
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();

    public PrepStepsWhenScoringTests() => Directory.CreateDirectory(_tempDir);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    // Half the cells of c are empty, and an empty one counts as 0 in the answer: only the filled table explains y.
    private static void WriteTable(string path, int rows, int seed)
    {
        var random = new Random(seed);
        File.WriteAllLines(path, ["raw,c,y", .. Enumerable.Range(0, rows).Select(_ =>
        {
            var x = random.NextDouble() * 10;
            double? c = random.Next(2) == 0 ? null : 50 + random.NextDouble() * 50;
            return string.Create(CultureInfo.InvariantCulture, $"{x:F3},{c:F2},{5 * x + 10 * (c ?? 0):F3}");
        })]);
    }

    private static async Task<JsonElement> JsonAsync(params string[] args)
    {
        var run = await CliRunner.RunAsync([.. args, "--json"]);
        Assert.True(run.ExitCode == 0, run.Stdout + run.Stderr);
        return JsonDocument.Parse(run.Stdout).RootElement.Clone();
    }

    [Fact]
    public async Task A_table_joined_in_training_is_joined_to_the_rows_that_are_scored()
    {
        Directory.SetCurrentDirectory(_tempDir);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_tempDir, "p"));
        var random = new Random(3);
        var orders = Enumerable.Range(0, 60).SelectMany(c => Enumerable.Range(0, 1 + c % 4).Select(_ => (Customer: $"c{c}", Amount: random.Next(1, 100)))).ToList();
        File.WriteAllLines("datasets/orders.csv", ["customer,amount", .. orders.Select(o => $"{o.Customer},{o.Amount}")]);
        var totals = orders.GroupBy(o => o.Customer).ToDictionary(g => g.Key, g => g.Sum(o => o.Amount));
        string[] Rows(int count) => ["customer,x,y", .. Enumerable.Range(0, count).Select(_ =>
        {
            var (customer, x) = ($"c{random.Next(60)}", random.Next(100));
            return $"{customer},{x},{10 * totals[customer] + x}";
        })];
        File.WriteAllLines("datasets/train.csv", Rows(300));
        File.WriteAllLines("datasets/held.csv", Rows(100));
        File.WriteAllText("mloop.yaml", File.ReadAllText("mloop.yaml").Replace("label: Label", "label: y", StringComparison.Ordinal));

        var refused = await CliRunner.RunAsync("prep", "plan", "--set", "join-aggregate", "--file", "datasets/orders.csv", "--on", "customer");
        Assert.Equal(1, refused.ExitCode);
        var plan = await CliRunner.RunAsync("prep", "plan", "--set", "join-aggregate", "--file", "datasets/orders.csv", "--on", "customer", "--aggregates", "amount:sum:total");
        Assert.True(plan.ExitCode == 0, plan.Stdout + plan.Stderr);
        var valid = await CliRunner.RunAsync("validate");
        Assert.True(valid.ExitCode == 0, valid.Stdout + valid.Stderr);

        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "15", "--max-trials", "6");
        Assert.True(train.ExitCode == 0, train.Stdout + train.Stderr);
        var score = (await JsonAsync("evaluate", "exp-001", "datasets/held.csv")).GetProperty("testMetrics").GetProperty("r_squared").GetDouble();
        Assert.True(score > 0.9, $"r_squared {score}");
        Assert.Contains("customer", (await JsonAsync("explain", "exp-001", "--data", "datasets/held.csv", "--repeats", "2"))
            .GetProperty("features").EnumerateArray().Select(f => f.GetProperty("column").GetString()));

        // The table is read as it is now, and that it is another one is said.
        File.AppendAllText("datasets/orders.csv", "c1,1\n");
        var predicted = await CliRunner.RunAsync("predict", "datasets/held.csv", "--experiment", "exp-001");
        Assert.True(predicted.ExitCode == 0, predicted.Stdout + predicted.Stderr);
        Assert.Contains("has changed since", (predicted.Stdout + predicted.Stderr).ReplaceLineEndings(" "), StringComparison.Ordinal);

        File.Move("datasets/orders.csv", "datasets/elsewhere.csv");
        Assert.NotEqual(0, (await CliRunner.RunAsync("evaluate", "exp-001", "datasets/held.csv")).ExitCode);
        Assert.NotEqual(0, (await CliRunner.RunAsync("validate")).ExitCode);
    }

    /// <summary>The label itself may be a column a step renames: the file training took is a file every scoring command takes.</summary>
    [Fact]
    public async Task A_label_renamed_by_a_step_is_found_in_the_file_as_it_was()
    {
        Directory.SetCurrentDirectory(_tempDir);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "binary-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_tempDir, "p"));
        var random = new Random(5);
        string[] Rows(int count, int unlabeled) => ["a,b,target", .. Enumerable.Range(0, count).Select(i =>
        {
            var (a, b) = (random.NextDouble(), random.NextDouble());
            return string.Create(CultureInfo.InvariantCulture, $"{a:F4},{b:F4},{(i < unlabeled ? "" : a + 0.3 * random.NextDouble() > 0.65 ? "1" : "0")}");
        })];
        File.WriteAllLines("datasets/train.csv", Rows(300, 0));
        File.WriteAllLines("datasets/held.csv", Rows(120, 3));
        var yaml = File.ReadAllText("mloop.yaml");
        File.WriteAllText("mloop.yaml", yaml.Insert(yaml.IndexOf("    task: binary-classification", StringComparison.Ordinal),
            "    prep:\n      - type: rename-columns\n        mapping: {target: y}\n").Replace("label: Label", "label: y", StringComparison.Ordinal));
        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "15", "--max-trials", "3");
        Assert.True(train.ExitCode == 0, train.Stdout + train.Stderr);

        var evaluated = await JsonAsync("evaluate", "exp-001", "datasets/held.csv");
        Assert.True(evaluated.GetProperty("testMetrics").GetProperty("auc").GetDouble() > 0.8);
        Assert.Contains(evaluated.GetProperty("warnings").EnumerateArray(), w => w.GetString()!.StartsWith("3 row(s) have no value in the label column", StringComparison.Ordinal));
        // Neither shuffled nor listed as a column that was not: it is the answer.
        var explained = await JsonAsync("explain", "exp-001", "--data", "datasets/held.csv", "--repeats", "2");
        Assert.Equal(["a", "b"], explained.GetProperty("features").EnumerateArray().Select(f => f.GetProperty("column").GetString()).Order(StringComparer.Ordinal));
        Assert.DoesNotContain("target", explained.GetRawText(), StringComparison.Ordinal);
        await JsonAsync("threshold", "exp-001", "--data", "datasets/held.csv", "--precision", "0.7");
        await JsonAsync("threshold", "exp-001", "--clear");
        await JsonAsync("calibrate", "exp-001", "--data", "datasets/held.csv");

        File.WriteAllLines("datasets/bare.csv", ["a,b", "0.1,0.2"]);
        var refused = await CliRunner.RunAsync("evaluate", "exp-001", "datasets/bare.csv");
        Assert.NotEqual(0, refused.ExitCode);
        Assert.Contains("has no column 'y'", string.Join(' ', (refused.Stdout + refused.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Every_command_that_scores_prepares_the_rows_as_training_did()
    {
        Directory.SetCurrentDirectory(_tempDir);
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "regression")).ExitCode);
        var project = Path.Combine(_tempDir, "p");
        Directory.SetCurrentDirectory(project);
        WriteTable(Path.Combine("datasets", "train.csv"), 240, 1);
        WriteTable(Path.Combine("datasets", "held.csv"), 120, 2);
        var yaml = File.ReadAllText("mloop.yaml");
        File.WriteAllText("mloop.yaml", yaml.Insert(yaml.IndexOf("    task: regression", StringComparison.Ordinal),
            "    prep:\n      - type: rename-columns\n        mapping: {raw: x}\n      - type: fill-missing\n        method: constant\n        value: \"0\"\n        columns: [c]\n"));
        var train = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "15", "--max-trials", "6");
        Assert.True(train.ExitCode == 0, train.Stdout + train.Stderr);

        async Task<double> HeldOutAsync() =>
            (await JsonAsync("evaluate", "exp-001", "datasets/held.csv")).GetProperty("testMetrics").GetProperty("r_squared").GetDouble();

        var score = await HeldOutAsync();
        Assert.True(score > 0.9, $"r_squared {score} on rows like the training ones");

        var reliance = await JsonAsync("explain", "exp-001", "--data", "datasets/held.csv", "--repeats", "2");
        Assert.Equal(["c", "raw"], reliance.GetProperty("features").EnumerateArray().Select(f => f.GetProperty("column").GetString()).Order(StringComparer.Ordinal));

        // An experiment made before the steps were recorded goes by what the project declares.
        var record = Directory.GetFiles(Path.Combine("models", "default", "staging", "exp-001"), "config.json").Single();
        var config = JsonNode.Parse(File.ReadAllText(record))!;
        var schema = config["inputSchema"]!.AsObject();
        Assert.Equal(2, schema["prepSteps"]!.AsArray().Count);
        schema.Remove("prepSteps");
        File.WriteAllText(record, config.ToJsonString());
        Assert.Equal(score, await HeldOutAsync(), 6);

        // Named by its file too: the record beside the model is the same record.
        async Task<double[]> ScoresAsync(params string[] model) =>
            [.. (await JsonAsync(["predict", "datasets/held.csv", .. model])).GetProperty("predictions").EnumerateArray().Select(p => p.GetProperty("score").GetDouble())];
        Assert.Equal(await ScoresAsync("--experiment", "exp-001"), await ScoresAsync("--model", "models/default/staging/exp-001/model.zip"));
    }
}
