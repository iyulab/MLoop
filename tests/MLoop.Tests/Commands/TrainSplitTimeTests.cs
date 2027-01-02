using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Data;
using MLoop.Core.Prediction;
using MLoop.Core.Preprocessing;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --split-time</c> / <c>split_time:</c> — the latest rows are held out, by every path that splits rows, the column is never a feature,
/// and a score measured that way is not set against one measured by row.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainSplitTimeTests : IDisposable
{
    private static readonly DateTime Start = new(2021, 1, 1);
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-split-time-" + Guid.NewGuid().ToString("N"));

    public TrainSplitTimeTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static ModelDefinition Definition(string task = "regression", string? time = "day", string? group = null, string? weight = null,
        Dictionary<string, ColumnOverride>? columns = null, List<PrepStep>? prep = null)
        => new() { Task = task, Label = "y", SplitTime = time, SplitGroup = group, Weight = weight, Columns = columns, Prep = prep };

    // Two lines, a reading a day each, whose level wanders from month to month: the level of a month is told by its other days, and not by
    // the months before it. The rows are in no order.
    private static string Drifting(int days = 600, int seed = 11)
    {
        var rng = new Random(seed);
        var level = 50.0;
        var rows = new List<string>();
        for (var d = 0; d < days; d++)
        {
            if (Start.AddDays(d).Day == 1)
                level += 12 * (rng.NextDouble() - .5);
            for (var line = 0; line < 2; line++)
                rows.Add(string.Create(CultureInfo.InvariantCulture, $"{Start.AddDays(d):yyyy-MM-dd},{line},{rng.NextDouble():F4},{level + 3 * line + rng.NextDouble():F3}\n"));
        }
        var all = rows.ToArray();
        rng.Shuffle(all);
        return "day,line,x,y\n" + string.Concat(all);
    }

    // Two rows a day, whose class follows `a` from the first day to the last.
    private static string Classes(int days = 300)
    {
        var rng = new Random(4);
        var csv = new StringBuilder("day,a,b,y\n");
        for (var row = 0; row < 2 * days; row++)
        {
            var a = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{Start.AddDays(row / 2):yyyy-MM-dd},{a:F4},{rng.NextDouble():F4},{(a > .75 ? "bad" : "good")}\n");
        }
        return csv.ToString();
    }

    private async Task ProjectAsync(string csv, string task = "regression", string? prep = null)
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", task);
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", csv);
        if (prep is null)
            return;
        var yaml = (await File.ReadAllTextAsync("mloop.yaml")).ReplaceLineEndings("\n");
        Assert.Contains("    task: " + task + "\n", yaml);
        await File.WriteAllTextAsync("mloop.yaml", yaml.Replace("    task: " + task + "\n", "    task: " + task + "\n" + prep));
    }

    private const string DateParts = "    prep:\n      - type: extract-date\n        column: day\n        features: [year, month, dayofweek]\n";

    // The date itself and its parts: a model whose questions do not say when they are asked.
    private const string WithoutTheDay = "    columns:\n      day:\n        type: ignore\n";

    /// <summary>What the run said, its line wrapping undone.</summary>
    private static async Task<string> TrainAsync(params string[] more)
    {
        var (exit, output, error) = await CliRunner.RunAsync(["train", "datasets/train.csv", "--label", "y", "--time", "60", .. more.Contains("--max-trials") ? more : ["--max-trials", "4", .. more]]);
        Assert.True(exit == 0, error + "\n---\n" + output);
        return string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }

    private static Task<ExperimentData> ExperimentAsync(string id)
    {
        var fileSystem = new FileSystemManager();
        return new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem)).LoadAsync("default", id, CancellationToken.None);
    }

    [Fact]
    public void ADeclarationTheRunCanHonour_HasNoConflict()
    {
        Assert.Null(ModelTrainingConfig.SplitTimeConflict(Definition()));
        Assert.Null(ModelTrainingConfig.SplitTimeConflict(Definition("clustering", time: " ")));
    }

    [Theory]
    [InlineData("forecasting", "day", null, null, "already holds out the end")]
    [InlineData("ranking", "day", null, null, "applies to binary-classification")]
    [InlineData("regression", "day", "lot", null, "are both set")]
    [InlineData("regression", "Y", null, null, "is the label column")]
    [InlineData("regression", "day", null, "DAY", "also the weight column")]
    public void ADeclarationTheRunCouldNotHonour_IsRefusedWithTheReason(string task, string time, string? group, string? weight, string expected)
        => Assert.Contains(expected, ModelTrainingConfig.SplitTimeConflict(Definition(task, time, group, weight)));

    [Fact]
    public void ATimeDeclaredAsAFeature_IsRefused()
        => Assert.Contains("extract-date",
            ModelTrainingConfig.SplitTimeConflict(Definition(columns: new() { ["day"] = new ColumnOverride { Type = "numeric" } })));

    [Fact]
    public void AColumnReadByTheAnswersOfLaterRows_IsRefused()
        => Assert.Contains("'place'",
            ModelTrainingConfig.SplitTimeConflict(Definition("binary-classification", columns: new() { ["place"] = new ColumnOverride { Type = "answer-shares" } })));

    [Fact]
    public async Task AFileThatCannotBeSplitByIt_IsRefusedBeforeAnExperimentExists()
    {
        async Task<string?> RefusalAsync(string csv, ModelDefinition definition)
        {
            await File.WriteAllTextAsync("t.csv", csv);
            return TrainingInput.SplitTimeRefusal("t.csv", definition) is { } refusal ? $"{refusal.Message} {refusal.Hint}" : null;
        }
        Assert.Contains("Available columns: day, y", await RefusalAsync("day,y\n1,1\n2,2\n3,3\n", Definition(time: "when")));
        Assert.Contains("2 different time(s)", await RefusalAsync("day,y\n1,1\n2,2\n2,3\n", Definition()));
        Assert.Contains("row 2 has none", await RefusalAsync("day,y\n1,1\n,2\n2,3\n", Definition()));
        Assert.Contains("row 2 holds 'later'", await RefusalAsync("day,y\n1,1\nlater,2\n2,3\n", Definition()));
        Assert.Contains("removed by a prep step", await RefusalAsync("day_year,y\n1,1\n2,2\n3,3\n",
            Definition(prep: [new PrepStep { Type = "extract-date", Column = "day", RemoveOriginal = true }])));

        // A class that has stopped occurring: no row of the period tested on holds it.
        var ended = "day,y\n" + string.Concat(Enumerable.Range(1, 100).Select(d => $"{d},{(d < 50 && d % 3 == 0 ? "bad" : "good")}\n"));
        Assert.Contains("every row of the period tested on (81 to 100) is 'good'", await RefusalAsync(ended, Definition("binary-classification")));
        var resumed = "day,y\n" + string.Concat(Enumerable.Range(1, 100).Select(d => $"{d},{(d is < 50 or > 90 && d % 3 == 0 ? "bad" : "good")}\n"));
        Assert.Contains("the model is chosen on (65 to 80)", await RefusalAsync(resumed, Definition("binary-classification")));
        Assert.Null(await RefusalAsync(ended, Definition("binary-classification", time: null)));
    }

    [Fact]
    public async Task TheScoreIsThatOfALaterPeriod_AndSaysWhich()
    {
        await ProjectAsync(Drifting(), prep: DateParts);
        var byRowSaid = await TrainAsync("--no-promote");
        Assert.Contains("--split-time day", byRowSaid);      // the date is read, and the split did not look at time

        var said = await TrainAsync("--no-promote", "--split-time", "day");
        Assert.DoesNotContain("--split-time day", said);
        Assert.Contains("Split by the time in 'day': 2021-01-01 to 2022-04-25 to train on (960 rows), 2022-04-26 to 2022-08-23 to test on (240 rows)", said);
        Assert.Contains("split_time: day", await File.ReadAllTextAsync("mloop.yaml"));

        var (byRow, byTime) = (await ExperimentAsync("exp-001"), await ExperimentAsync("exp-002"));
        // How much worse depends on the trainers a platform has; that a later period is the harder question does not.
        Assert.True(byTime.Metrics!["mae"] > 1.2 * byRow.Metrics!["mae"], $"by row {byRow.Metrics["mae"]}, later {byTime.Metrics["mae"]}");
        Assert.Equal("day", byTime.Config.SplitTime);
        Assert.Equal("Exclude", byTime.Config.InputSchema!.Columns.Single(c => c.Name == "day").Purpose);
        Assert.Equal(("2022-04-26", "2022-08-23", 120), (byTime.Result!.TestPeriod!.TestFrom, byTime.Result.TestPeriod.TestTo, byTime.Result.TestPeriod.TestTimes));
        var report = await File.ReadAllTextAsync("models/default/staging/exp-002/report.md");
        Assert.Contains("| Split by | day (the latest rows are held out) |", report);
        Assert.Contains("tested on 2022-04-26 to 2022-08-23", report);

        await File.WriteAllTextAsync("later.csv", "day,line,x\n2023-01-01,0,0.5\n2023-01-02,1,0.5\n");
        var (exit, json, error) = await CliRunner.RunAsync("predict", "later.csv", "--experiment", "exp-002", "--json");
        Assert.True(exit == 0, json + error);
    }

    [Fact]
    public async Task TheSavedModelHasLearnedTheLatestRows_UnlessToldNotTo_AndThenItIsSaid()
    {
        const string unlearned = "The saved model will not have learned the rows it is tested on, which are the latest: nothing after 2022-04-25.";
        await ProjectAsync(Drifting());
        Assert.DoesNotContain(unlearned, await TrainAsync("--no-promote", "--max-trials", "2", "--split-time", "day"), StringComparison.Ordinal);
        var refitted = await ExperimentAsync("exp-001");
        Assert.Equal((true, 1200L, 240), (refitted.Config.RefitFull, refitted.Result!.Refit!.Rows, refitted.Result.TestRows));

        var measured = await TrainAsync("--no-promote", "--max-trials", "2", "--split-time", "day", "--no-refit-full");
        Assert.Contains(unlearned, measured, StringComparison.Ordinal);
        Assert.Contains("--no-refit-full", measured, StringComparison.Ordinal);
        var kept = await ExperimentAsync("exp-002");
        Assert.False(kept.Config.RefitFull);
        Assert.Null(kept.Result!.Refit);
        // One model was measured in both: the final fit changes what is saved, not the score.
        Assert.Equal(kept.Metrics!["rmse"], refitted.Metrics!["rmse"], 6);
    }

    [Fact]
    public async Task ThePartsOfTheTimeItself_AreRead_UnlessItIsLeftOut()
    {
        await ProjectAsync(Drifting());
        Assert.Contains("--split-time day (split_time in mloop.yaml).", await TrainAsync("--no-promote", "--max-trials", "1"));   // nothing is declared about the date, and it is read

        Assert.DoesNotContain("is tested on rows drawn from the same period", await TrainAsync("--no-promote", "--max-trials", "1", "--split-time", "day"));
        string[] Features(ExperimentData experiment) => [.. experiment.Config.InputSchema!.Columns.Where(c => c.Purpose == "Feature").Select(c => c.Name)];
        var byTime = await ExperimentAsync("exp-002");
        Assert.Contains("day_DayOfWeek", Features(byTime));
        Assert.DoesNotContain("day", Features(byTime));
        Assert.Equal("day", byTime.Config.SplitTime);

        // What a file needs is the date, and not what was made of it.
        await File.WriteAllTextAsync("asked.csv", "line,x\n0,0.5\n");
        var (exit, output, error) = await CliRunner.RunAsync("predict", "asked.csv", "--experiment", "exp-002", "--json");
        Assert.Equal(1, exit);
        Assert.Contains("Missing required columns: day. ", output + error, StringComparison.Ordinal);

        var yaml = await File.ReadAllTextAsync("mloop.yaml");
        var at = yaml.IndexOf("    label: y", StringComparison.Ordinal);
        foreach (var left in new[] { WithoutTheDay, "    features:\n      keep: [line, x]\n" })
        {
            await File.WriteAllTextAsync("mloop.yaml", yaml.Insert(at, left));
            await TrainAsync("--no-promote", "--max-trials", "1", "--split-time", "day");
        }
        Assert.Equal(["line", "x"], Features(await ExperimentAsync("exp-003")));
        Assert.Equal(["line", "x"], Features(await ExperimentAsync("exp-004")));
    }

    [Theory]
    [InlineData("lot", "", "Month", false)]
    [InlineData("", "day", "Month", false)]
    [InlineData("", "", "Hour,Minute", false)]
    [InlineData("", "", "Month,Hour", true)]
    public void AScoreOfTheSamePeriod_IsSaidToBeOne_WhereADateIsRead(string group, string time, string parts, bool said)
    {
        var config = new MLoop.Core.Models.TrainingConfig { ModelName = "m", DataFile = "t.csv", LabelColumn = "y", Task = "regression", TimeLimitSeconds = 1, Metric = "auto", SplitGroup = group, SplitTime = time };
        var plan = new DatePartsPlan("sold", [.. parts.Split(',').Select(p => "sold_" + p)], "d/M/yyyy", EitherWay: false, new PrepStep { Type = "extract-date", Column = "sold" });
        var notice = TrainingEngine.TimeNotice(config, [plan], declared: null);
        Assert.Equal(said, notice is not null);
        if (notice is not null)
            Assert.Contains("`type: parse-datetime`, `column: sold`, `format: d/M/yyyy`", notice, StringComparison.Ordinal);
        Assert.Null(TrainingEngine.TimeNotice(config, [plan], [new PrepStep { Type = "extract-date", Column = "other" }]));   // said of the definition already
    }

    [Fact]
    public async Task ADateWithItsDayFirst_IsSplitBy_AfterTheStepTheNoticeNames()
    {
        var rng = new Random(5);
        var csv = "day,line,x,y\n" + string.Concat(Enumerable.Range(0, 400).Select(d =>
            string.Create(CultureInfo.InvariantCulture, $"{Start.AddDays(d):dd'/'MM'/'yyyy},{d % 2},{rng.NextDouble():F4},{rng.NextDouble():F4}\n")));
        await ProjectAsync(csv, prep: "    prep:\n      - type: parse-datetime\n        column: day\n        format: d/M/yyyy\n");
        var said = await TrainAsync("--no-promote", "--max-trials", "1", "--split-time", "day");
        Assert.Contains("Split by the time in 'day': 2021-01-01", said, StringComparison.Ordinal);
        Assert.Contains("Date column 'day' is read by its parts", said, StringComparison.Ordinal);
    }

    [Fact]
    public async Task RowsSetApartByTheCaller_DoNotReplaceTheLaterPeriod()
    {
        // What a retraining turn passes: rows of its own to decide on. Taken as the test rows they would be of any time, and the score would not be of a later one.
        await ProjectAsync(Drifting());
        await File.WriteAllLinesAsync("apart.csv", (await File.ReadAllLinesAsync("datasets/train.csv")).Take(101));
        await TrainAsync("--no-promote", "--split-time", "day", "--held-out", "apart.csv");
        var result = (await ExperimentAsync("exp-001")).Result!;
        Assert.Equal((240, "2022-04-26", "2022-08-23"), (result.TestRows, result.TestPeriod!.TestFrom, result.TestPeriod.TestTo));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ARetrainingTurnTrains_WhetherTheAnswersCarryTheTimeOrNot(bool carried)
    {
        var rng = new Random(2);
        await ProjectAsync("day,line,x,y\n" + string.Concat(Enumerable.Range(0, 1200).Select(i => (Line: i % 2, X: rng.NextDouble(), Day: i / 2)).Select(r =>
            string.Create(CultureInfo.InvariantCulture, $"{Start.AddDays(r.Day):yyyy-MM-dd},{r.Line},{r.X:F4},{50 + 3 * r.Line + 5 * r.X + rng.NextDouble():F3}\n"))), prep: carried ? null : WithoutTheDay);
        await TrainAsync("--split-time", "day", "--max-trials", "2");
        await File.WriteAllTextAsync("mloop.yaml",
            "project: p\nmodels:\n  default:\n    task: regression\n    label: y\n    split_time: day\n" + (carried ? "" : WithoutTheDay) + "    training:\n      max_trials: 2\n");
        async Task Run(params string[] args)
        {
            var (exit, output, error) = await CliRunner.RunAsync(args);
            Assert.True(exit == 0, string.Join(' ', args) + error + output);
        }
        await Run("promote", "exp-001");
        await File.WriteAllTextAsync("asked.csv", (carried ? "day,line,x\n" : "line,x\n") + string.Concat(Enumerable.Range(0, 500).Select(i =>
            (carried ? $"{Start.AddDays(600 + i / 2):yyyy-MM-dd}," : "") + string.Create(CultureInfo.InvariantCulture, $"{i % 2},{rng.NextDouble():F4}\n"))));
        await Run("predict", "asked.csv", "--log");
        // The level fell by twenty, so the turn has something to learn.
        var labels = Directory.EnumerateFiles(Path.Combine(".mloop", "logs"), "*.jsonl", SearchOption.AllDirectories).SelectMany(File.ReadLines)
            .Select(line => JsonDocument.Parse(line).RootElement).Select(e => $"{e.GetProperty("id").GetString()},{(20 + 3 * int.Parse(e.GetProperty("input").GetProperty("line").ToString(), CultureInfo.InvariantCulture)).ToString(CultureInfo.InvariantCulture)},1");
        await File.WriteAllTextAsync("labels.csv", "id,actual,weight\n" + string.Join('\n', labels) + "\n");
        await Run("feedback", "add", "--from-file", "labels.csv", "--id-column", "id", "--actual-column", "actual", "--weight-column", "weight");

        var (turnExit, turnOutput, turnError) = await CliRunner.RunAsync("retrain", "--json");

        Assert.True(turnExit == 0, turnError + turnOutput);
        var trained = JsonDocument.Parse(turnOutput).RootElement.GetProperty("trained").EnumerateArray().ToList();
        Assert.Equal(2, trained.Count);
        foreach (var training in trained)
        {
            Assert.True(training.GetProperty("experimentId").ValueKind == JsonValueKind.String, training.ToString());
            var experiment = await ExperimentAsync(training.GetProperty("experimentId").GetString()!);
            Assert.Equal(carried ? "day" : null, experiment.Config.SplitTime);
            Assert.DoesNotContain(experiment.Config.InputSchema!.Columns, c => c.Name == "day" && c.Purpose == "Feature");
        }
    }

    [Fact]
    public async Task AClassificationIsSplitByTheTimeToo_AndTheJsonSaysThePeriods()
    {
        await ProjectAsync(Classes(), "binary-classification");
        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "3", "--no-promote", "--split-time", "day", "--json");
        Assert.True(exit == 0, error + output);
        var result = output.Split('\n').Where(l => l.StartsWith('{')).Select(l => JsonDocument.Parse(l).RootElement).Single(e => e.GetProperty("event").GetString() == "result");
        var period = result.GetProperty("testPeriod");
        Assert.Equal("2021-08-29", period.GetProperty("testFrom").GetString());
        Assert.Equal("2021-08-28", period.GetProperty("trainTo").GetString());
        Assert.Equal(60, period.GetProperty("testTimes").GetInt32());
    }

    [Fact]
    public async Task ABlendIsChosenOnTheLaterRowsToo_AndAnswersAFileWithoutTheColumn()
    {
        // A slope and a step under noise: neither the linear trials nor the trees have it to themselves, so a blend scores better than either.
        var rng = new Random(8);
        var csv = new StringBuilder("day,a,b,c,y\n");
        for (var i = 0; i < 800; i++)
        {
            var (a, b, c) = (rng.NextDouble(), rng.NextDouble(), rng.NextDouble());
            csv.Append(CultureInfo.InvariantCulture, $"{Start.AddDays(i / 2):yyyy-MM-dd},{a:F4},{b:F4},{c:F4},{4 * a + (b > .5 ? 2 : 0) * c + 2 * (rng.NextDouble() - .5):F4}\n");
        }
        await ProjectAsync(csv.ToString(), prep: WithoutTheDay);
        await TrainAsync("--no-promote", "--split-time", "day", "--ensemble", "--max-trials", "12");
        var experiment = await ExperimentAsync("exp-001");
        Assert.Equal("day", experiment.Config.SplitTime);
        Assert.True(experiment.Result!.Ensemble!.IsBlend, experiment.Result.Ensemble.SkippedBecause);

        await File.WriteAllTextAsync("asked.csv", "a,b,c\n0.9,0.5,0.5\n0.1,0.5,0.5\n");
        var (exit, json, error) = await CliRunner.RunAsync("predict", "asked.csv", "--experiment", "exp-001", "--json");
        Assert.True(exit == 0, json + error);
        await File.WriteAllTextAsync("known.csv", "a,b,c,y\n0.9,0.5,0.5,3.6\n0.1,0.5,0.5,0.4\n0.8,0.1,0.5,3.2\n0.2,0.9,0.5,1.8\n");
        (exit, json, error) = await CliRunner.RunAsync("evaluate", "exp-001", "known.csv", "--json");
        Assert.True(exit == 0, json + error);
    }

    [Fact]
    public async Task NoTestShare_IsRefused_AsWithoutATime()
    {
        await ProjectAsync(Drifting(days: 60));
        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--split-time", "day", "--test-split", "0");
        Assert.Equal(1, exit);
        Assert.Contains("0 is not a share of the rows", output + error);
    }

    [Fact]
    public void BalancingSplitsByTheTimeToo()
    {
        File.WriteAllText("days.csv", Classes());
        var balanced = TrainingInput.Balance(Path.GetFullPath("days.csv"), "y", "1", .2, splitTime: "day");
        string[] Days(string file) => [.. File.ReadLines(file).Skip(1).Select(l => CsvFieldParser.ParseFields(l)[0])];
        Assert.True(string.CompareOrdinal(Days(balanced.TrainFile).Max(), Days(balanced.TestFile!).Min()) < 0);
        Assert.Equal(120, balanced.Split!.TestRows);
    }

    [Fact]
    public async Task AScoreOnLaterRows_IsNotSetAgainstAScoreByRow()
    {
        // The signal holds in both periods, so the quality gate leaves both experiments to choose from.
        await ProjectAsync(Classes(), "binary-classification");
        await TrainAsync();
        await TrainAsync("--split-time", "day");

        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        var registry = new ModelRegistry(fileSystem, discovery, new ExperimentStore(fileSystem, discovery));
        var production = await registry.GetProductionAsync("default");
        Assert.Equal("exp-001", production!.ExperimentId);
        Assert.Contains("on the latest rows by 'day'", await registry.IncomparableWithProductionAsync("default", await ExperimentAsync("exp-002"), production));

        var (exit, json, _) = await CliRunner.RunAsync("compare", "exp-001", "exp-002", "--json");
        Assert.True(exit == 0, json);
        Assert.True(JsonDocument.Parse(json).RootElement.GetProperty("splitsDiffer").GetBoolean());
        var (bestExit, _, bestError) = await CliRunner.RunAsync("promote", "--best");
        Assert.True(bestExit == 1, bestError);
        Assert.Contains("different kinds of test rows", bestError);
    }

    [Theory]
    [InlineData("lot", null, "lot", null, true)]
    [InlineData(null, "day", null, "DAY", true)]
    [InlineData(null, "day", null, null, false)]
    [InlineData("day", null, null, "day", false)]
    public void ASplitIsTheSame_WhenTheRowsWereHeldOutTheSameWay(string? groupA, string? timeA, string? groupB, string? timeB, bool same)
        => Assert.Equal(same, HeldOut.By(groupA, timeA) == HeldOut.By(groupB, timeB));
}
