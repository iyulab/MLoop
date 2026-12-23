using System.Globalization;
using System.Text;
using MLoop.Core.Forecasting;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>task: panel-forecasting</c> — a table of many series is trained on as rows of one series, origin and step, the experiment records
/// how the rows were made, and <c>predict</c> answers a history file with each series' values for the dates after it.
/// </summary>
[Collection("FileSystem")]
public sealed class PanelForecastingTests : IDisposable
{
    private static readonly DateTime Start = new(2023, 1, 2);
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-panel-" + Guid.NewGuid().ToString("N"));

    public PanelForecastingTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static ModelDefinition Definition(string task = "panel-forecasting", int? horizon = 7, PanelDefinition? panel = null)
        => new() { Task = task, Label = "sales", Horizon = horizon, Panel = panel ?? new PanelDefinition { Series = ["shop"], Time = "date" } };

    // Four shops a day, each at its own level, with a weekly pattern: the last `blank` days have no sales yet.
    private static string Shops(int days, int blank = 0, int shops = 4, int from = 0)
    {
        var rng = new Random(3);
        var csv = new StringBuilder("date,shop,sales\n");
        for (var d = from; d < days; d++)
            for (var shop = 0; shop < shops; shop++)
            {
                var sales = 20 * (shop + 1) + 5 * ((d % 7) is 5 or 6 ? 1 : 0) + rng.NextDouble();
                csv.Append(CultureInfo.InvariantCulture, $"{Start.AddDays(d):yyyy-MM-dd},s{shop},{(d >= days - blank ? "" : sales.ToString("F3", CultureInfo.InvariantCulture))}\n");
            }
        return csv.ToString();
    }

    private const string Yaml = """
        project: p
        models:
          default:
            task: panel-forecasting
            label: sales
            horizon: 7
            panel:
              series: [shop]
              time: date
            training:
              metric: mae
              max_trials: 3
              time_limit_seconds: 60
        """;

    [Fact]
    public void ADefinitionTheRunCanHonour_HasNoConflict_AndItsRecipeIsTheDeclaredOne()
    {
        Assert.Null(ModelTrainingConfig.PanelConflict(Definition()));
        Assert.Null(ModelTrainingConfig.PanelConflict(new ModelDefinition { Task = "regression", Label = "y" }));
        var recipe = ModelTrainingConfig.PanelOf(Definition(panel: new PanelDefinition { Series = ["shop"], Time = "date", Season = 12, LabelForm = "Ratio" }));
        Assert.Equal((7, 12, PanelLabelForm.Ratio), (recipe!.Horizon, recipe.Season, recipe.Form));
        Assert.Equal(PanelLabelForm.Scaled, ModelTrainingConfig.PanelOf(Definition())!.Form);
        Assert.Null(ModelTrainingConfig.PanelOf(new ModelDefinition { Task = "regression", Label = "y" }));
    }

    [Theory]
    [InlineData(null, 364, true)]
    [InlineData(null, 0, true)]
    [InlineData(null, 365, false)]      // a Monday would be set against a Sunday
    [InlineData(null, 7, false)]
    [InlineData(null, -7, false)]
    [InlineData(4, 52, true)]
    public void ALongerSeason_IsAWholeNumberOfSeasons_OrNone(int? season, int longSeason, bool allowed)
    {
        var definition = Definition(panel: new PanelDefinition { Series = ["shop"], Time = "date", Season = season, LongSeason = longSeason });
        Assert.Equal(allowed, ModelTrainingConfig.PanelConflict(definition) is null);
        if (allowed)
            Assert.Equal(longSeason, ModelTrainingConfig.PanelOf(definition)!.LongSeason);
    }

    [Fact]
    public async Task AModelFittedAgainOnEveryRow_KeepsTheScoreItWasMeasuredAt_AndAnEvaluationOnDatesItLearnedSaysSo()
    {
        Assert.False(ModelTrainingConfig.PanelOf(Definition())!.Refit);
        var (exit, output, error) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Shops(160));
        await File.WriteAllTextAsync("later.csv", Shops(167));
        var fileSystem = new FileSystemManager();
        var store = new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem));
        var forecasts = new List<string>();
        foreach (var (id, refit) in new[] { ("exp-001", ""), ("exp-002", "\n      refit: true") })
        {
            await File.WriteAllTextAsync("mloop.yaml", Yaml.Replace("time: date", "time: date" + refit, StringComparison.Ordinal));
            (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--no-promote");
            Assert.True(exit == 0, error + "\n---\n" + output);
            (exit, output, error) = await CliRunner.RunAsync("predict", "later.csv", "--experiment", id, "--output", id + ".csv");
            Assert.True(exit == 0, error + "\n---\n" + output);
            forecasts.Add(await File.ReadAllTextAsync(id + ".csv"));
        }
        var (measured, refitted) = (await store.LoadAsync("default", "exp-001", CancellationToken.None), await store.LoadAsync("default", "exp-002", CancellationToken.None));

        // One search and one score; only the model that answers has learned the period tested, up to the table's last date.
        Assert.Equal(measured.Metrics!["mae"], refitted.Metrics!["mae"], 6);
        Assert.Null(measured.Result!.TestPeriod!.RefitThrough);
        Assert.Equal(Start.AddDays(159).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), refitted.Result!.TestPeriod!.RefitThrough);
        Assert.Equal(measured.Result.TestPeriod.TestFrom, refitted.Result.TestPeriod.TestFrom);
        Assert.NotEqual(forecasts[0], forecasts[1]);

        // The table's own last dates were learned; the ones after it were not.
        Assert.Contains("it learned some of these answers", PanelEvaluation.LearnedDatesWarning("exp-002", refitted, "datasets/train.csv"), StringComparison.Ordinal);
        Assert.Null(PanelEvaluation.LearnedDatesWarning("exp-002", refitted, "later.csv"));
        Assert.Null(PanelEvaluation.LearnedDatesWarning("exp-001", measured, "datasets/train.csv"));
        (exit, output, error) = await CliRunner.RunAsync("evaluate", "exp-002", "datasets/train.csv");
        Assert.True(exit == 0, error + "\n---\n" + output);
        Assert.Contains("panel.refit", error + output, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("regression", 7, "shop", "date", null, "applies to panel-forecasting")]
    [InlineData("panel-forecasting", 7, null, "date", null, "names the columns of its series")]
    [InlineData("panel-forecasting", 7, "shop", null, null, "names the column of its dates")]
    [InlineData("panel-forecasting", null, "shop", "date", null, "how many steps ahead")]
    [InlineData("panel-forecasting", 7, "shop", "date", "log", "none of scaled, difference, ratio")]
    public void ADefinitionTheRunCouldNotHonour_IsRefusedWithTheReason(string task, int? horizon, string? series, string? time, string? form, string expected)
        => Assert.Contains(expected, ModelTrainingConfig.PanelConflict(
            Definition(task, horizon, new PanelDefinition { Series = series is null ? null : [series], Time = time, LabelForm = form })));

    [Fact]
    public async Task ATableOfManySeries_IsTrainedOnItsRows_AndAHistoryIsAnsweredWithEachSeriesNextDates_AsATable()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("mloop.yaml", Yaml);
        await File.WriteAllTextAsync("datasets/train.csv", Shops(140));

        (exit, output, var error) = await CliRunner.RunAsync("train", "datasets/train.csv");
        Assert.True(exit == 0, error + "\n---\n" + output);

        var fileSystem = new FileSystemManager();
        var experiment = await new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem)).LoadAsync("default", "exp-001", CancellationToken.None);
        Assert.Equal("panel-forecasting", experiment.Task);
        Assert.Equal(["shop"], experiment.Config!.Panel!.Series);
        Assert.Equal(7, experiment.Config.Panel.Horizon);

        // The history runs 7 days past the training table, and the last 7 of them have no sales yet: those are the dates forecast.
        await File.WriteAllTextAsync("history.csv", Shops(154, blank: 7));
        (exit, output, error) = await CliRunner.RunAsync("predict", "history.csv", "--output", "forecast.csv");
        Assert.True(exit == 0, error + "\n---\n" + output);

        var lines = await File.ReadAllLinesAsync("forecast.csv");
        Assert.Equal("series,date,forecast,lower,upper", lines[0]);
        var rows = lines.Skip(1).Select(l => l.Split(',')).ToArray();
        Assert.Equal(4 * 7, rows.Length);
        Assert.Equal(
            Enumerable.Range(147, 7).Select(d => Start.AddDays(d).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture)),
            rows.Where(r => r[0] == "s0").Select(r => r[1]));
        // Each shop is answered at its own level, not at the level of the shops together.
        foreach (var shop in Enumerable.Range(0, 4))
        {
            var mean = rows.Where(r => r[0] == $"s{shop}").Average(r => double.Parse(r[2], CultureInfo.InvariantCulture));
            Assert.InRange(mean, 20 * (shop + 1) - 3, 20 * (shop + 1) + 6);
        }

        // --json is the same forecasts, by the names every --json answer uses.
        (exit, output, error) = await CliRunner.RunAsync("predict", "history.csv", "--json");
        Assert.True(exit == 0, error + "\n---\n" + output);
        using var json = System.Text.Json.JsonDocument.Parse(output);
        Assert.Equal("panel-forecasting", json.RootElement.GetProperty("task").GetString());
        var answers = json.RootElement.GetProperty("predictions").EnumerateArray().ToList();
        Assert.Equal(rows.Select(r => (r[0], r[1])), answers.Select(a => (a.GetProperty("series").GetString()!, a.GetProperty("date").GetString()!)));
        foreach (var (row, answer) in rows.Zip(answers))
            foreach (var (cell, field) in new[] { (2, "score"), (3, "scoreLowerBound"), (4, "scoreUpperBound") })
                Assert.Equal(double.Parse(row[cell], CultureInfo.InvariantCulture), answer.GetProperty(field).GetDouble(), 3);

        // A forecast has no input row to log beside its answer: refused before anything is written.
        (exit, output, error) = await CliRunner.RunAsync("predict", "history.csv", "--output", "logged.csv", "--log");
        Assert.Equal(1, exit);
        Assert.Contains("--log does not apply", output + error);
        Assert.False(File.Exists("logged.csv"));

        // Evaluated on a history: its last 7 dates are forecast from the day before them and scored as sales.
        await File.WriteAllTextAsync("later.csv", Shops(161));
        (exit, output, error) = await CliRunner.RunAsync("evaluate", "later.csv", "--json");
        Assert.True(exit == 0, error + "\n---\n" + output);
        using var scored = System.Text.Json.JsonDocument.Parse(output);
        var metrics = scored.RootElement.GetProperty("testMetrics");
        Assert.InRange(metrics.GetProperty("mae").GetDouble(), 0, 2);       // sales are 20 to 85, their noise 0 to 1
        Assert.InRange(metrics.GetProperty("wape").GetDouble(), 0, 0.04);
        Assert.InRange(metrics.GetProperty("interval_coverage").GetDouble(), 0, 1);
        Assert.True(metrics.TryGetProperty("mase", out _) && metrics.TryGetProperty("rmse", out _));
        // The training run's metrics are in the unit of the label it learned: not set beside these.
        Assert.Equal(System.Text.Json.JsonValueKind.Null, scored.RootElement.GetProperty("trainingMetrics").ValueKind);

        // Against another experiment, paired by series; a weight or a slice has nothing to count.
        (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--no-promote");
        Assert.True(exit == 0, error + "\n---\n" + output);
        (exit, output, error) = await CliRunner.RunAsync("evaluate", "exp-002", "later.csv", "--against", "production", "--json");
        Assert.True(exit == 0, error + "\n---\n" + output);
        using var compared = System.Text.Json.JsonDocument.Parse(output);
        var paired = compared.RootElement.GetProperty("comparison").GetProperty("paired");
        Assert.Equal(("scaled_error", 4), (paired.GetProperty("measure").GetString(), paired.GetProperty("rows").GetInt32()));
        (exit, output, error) = await CliRunner.RunAsync("evaluate", "later.csv", "--slice-by", "shop");
        Assert.Equal(1, exit);
        Assert.Contains("Slices (shop) are not made", output + error);

        // Errors as shares of the level are not in the unit production recorded: another label form does not take its place by the smaller number.
        await File.WriteAllTextAsync("mloop.yaml", Yaml.Replace("time: date", "time: date\n              label_form: ratio".Replace("              ", "      "), StringComparison.Ordinal));
        (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv");
        Assert.True(exit == 0, error + "\n---\n" + output);
        Assert.Contains("not in one unit", string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
        Assert.Equal("exp-001", (await new ModelRegistry(fileSystem, new ProjectDiscovery(fileSystem), new ExperimentStore(fileSystem, new ProjectDiscovery(fileSystem))).GetProductionAsync("default"))!.ExperimentId);
    }

    [Fact]
    public async Task ALongerSeasonTheTableIsTooShortFor_IsRefusedBeforeTraining()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("mloop.yaml", Yaml.Replace("time: date", "time: date\n      long_season: 364", StringComparison.Ordinal));
        await File.WriteAllTextAsync("datasets/train.csv", Shops(140));

        (exit, output, var error) = await CliRunner.RunAsync("train", "datasets/train.csv");

        Assert.Equal(1, exit);
        Assert.Contains("has 364 dates up to it", string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
    }

    [Fact]
    public async Task ALongerSeasonOnlyThePeriodTestedReaches_IsRefusedBeforeTraining_UnlessThatPeriodIsLearnedToo()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Shops(400));
        await File.WriteAllTextAsync("mloop.yaml", Yaml.Replace("time: date", "time: date\n      long_season: 364", StringComparison.Ordinal));

        (exit, output, var error) = await CliRunner.RunAsync("train", "datasets/train.csv");

        Assert.Equal(1, exit);
        Assert.Contains("panel.refit: true", string.Join(' ', $"{output} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));

        await File.WriteAllTextAsync("mloop.yaml", Yaml.Replace("time: date", "time: date\n      long_season: 364\n      refit: true", StringComparison.Ordinal));
        (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--no-promote");
        Assert.True(exit == 0, error + "\n---\n" + output);
    }

    [Fact]
    public async Task ANewModelOfManySeries_IsSetAgainstProductionOnTheProjectsTestHistory_WhenItsLastDatesAreNewToIt()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("mloop.yaml", Yaml + "\ndata:\n  test: datasets/later.csv\n");
        await File.WriteAllTextAsync("datasets/train.csv", Shops(140, shops: 12));
        await File.WriteAllTextAsync("datasets/later.csv", Shops(161, shops: 12));

        async Task<string> TrainAsync()
        {
            var (code, written, error) = await CliRunner.RunAsync("train", "datasets/train.csv");
            Assert.True(code == 0, error + "\n---\n" + written);
            return string.Join(' ', $"{written} {error}".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        }

        await TrainAsync();
        // Another label form is compared on the history too: there both are scored in the series' own unit.
        await File.WriteAllTextAsync("mloop.yaml", Yaml.Replace("time: date", "time: date\n      label_form: difference", StringComparison.Ordinal) + "\ndata:\n  test: datasets/later.csv\n");
        var compared = await TrainAsync();
        Assert.Contains("on the 7 dates after 2023-06-04 (data.test, datasets/later.csv), over 12 series: scaled_error", compared);

        // Trained up to the history's end: its dates are no test of that model, and the scores recorded in two units do not decide either.
        await File.WriteAllTextAsync("datasets/train.csv", Shops(161, shops: 12, from: 1));
        Assert.Contains("not in one unit", await TrainAsync());
    }
}
