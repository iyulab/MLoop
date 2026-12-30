using System.Globalization;
using MLoop.CLI.Commands;
using MLoop.Core.Data;
using MLoop.Ops.Configuration;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// A time-series model reads the rows as they stand in the file. <c>train</c> and <c>validate</c> say when the dates beside the series
/// tell of another order, and <c>--max-rows</c> keeps the latest rows rather than rows drawn from anywhere.
/// </summary>
[Collection("FileSystem")]
public sealed class TrainSeriesOrderTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-series-order-" + Guid.NewGuid().ToString("N"));

    public TrainSeriesOrderTests() => Directory.CreateDirectory(_workspace);

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static List<string> Rows(int count) => [.. Enumerable.Range(0, count).Select(i => string.Create(CultureInfo.InvariantCulture,
        $"{new DateTime(2024, 1, 1).AddDays(i):yyyy-MM-dd},{50 + 10 * Math.Sin(2 * Math.PI * i / 7) + i * 0.01:0.000}"))];

    private async Task ProjectAsync(string task, IEnumerable<string> rows)
    {
        Directory.CreateDirectory(Path.Combine(_workspace, "datasets"));
        await File.WriteAllLinesAsync(Path.Combine(_workspace, "datasets", "train.csv"), rows.Prepend("date,y"));
        await File.WriteAllTextAsync(Path.Combine(_workspace, "mloop.yaml"),
            $"project: p\nmodels:\n  default:\n    task: {task}\n    label: y\n" + (task == "forecasting" ? "    horizon: 7\n" : "") + "data:\n  train: datasets/train.csv\n");
        Directory.CreateDirectory(Path.Combine(_workspace, ".mloop"));
        Directory.SetCurrentDirectory(_workspace);
    }

    [Theory]
    [InlineData("forecasting")]
    [InlineData("time-series-anomaly")]
    public async Task RowsThatGoBackInTime_AreRefusedBeforeARun_AndByValidate(string task)
    {
        await ProjectAsync(task, Enumerable.Reverse(Rows(120)));

        foreach (var command in new[] { "train", "validate" })
        {
            var (exit, stdout, stderr) = await CliRunner.RunAsync(command);

            Assert.Equal(1, exit);
            var said = string.Join(' ', (stdout + stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
            Assert.Contains("not in the order of time", said);
            Assert.Contains("Sort the rows by 'date'", said);
        }
        Assert.False(Directory.Exists(Path.Combine(_workspace, "models", "default", "staging")) && Directory.GetDirectories(Path.Combine(_workspace, "models", "default", "staging")).Length > 0, "no experiment is made");
    }

    [TimeSeriesNativeFact]
    public async Task DaysLeftOut_AreTrainedOn_AndSaid_AndABackwardTestFileIsNotScored()
    {
        await ProjectAsync("forecasting", Rows(160).Where((_, i) => i % 10 != 5));

        var (exit, stdout, stderr) = await CliRunner.RunAsync("train");

        var said = string.Join(' ', (stdout + stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        Assert.True(exit == 0, said);
        Assert.Contains("not evenly spaced", said);

        // the model is scored on rows in the order of time only
        await File.WriteAllLinesAsync("later.csv", Enumerable.Reverse(Rows(174).Skip(160)).Prepend("date,y"));
        var (evaluated, _, refused) = await CliRunner.RunAsync("evaluate", "later.csv");
        Assert.Equal(1, evaluated);
        Assert.Contains("not in the order of time", refused);
    }

    [Fact]
    public void AnotherTask_IsNotAsked()
    {
        var path = Path.Combine(_workspace, "t.csv");
        File.WriteAllLines(path, Enumerable.Reverse(Rows(30)).Prepend("date,y"));

        var (refusal, doubts) = TrainingInput.SeriesOrderOf(path, new ModelDefinition { Task = "regression", Label = "y" });

        Assert.Null(refusal);
        Assert.Empty(doubts);
    }

    [Fact]
    public void Validate_LeavesAModelWithPrepStepsToTrain()
    {
        var path = Path.Combine(_workspace, "t.csv");
        File.WriteAllLines(path, Enumerable.Reverse(Rows(30)).Prepend("date,y"));
        var model = new ModelDefinition { Task = "forecasting", Label = "y", Horizon = 7 };
        List<ValidateCommand.ValidationError> Errors()
        {
            var errors = new List<ValidateCommand.ValidationError>();
            ValidateCommand.ValidateSeriesOrder(path, new() { ["m"] = model }, errors, []);
            return errors;
        }

        Assert.Single(Errors());
        model.Prep = [new() { Type = "filter-rows" }];
        Assert.Empty(Errors());
    }

    [Fact]
    public async Task MaxRows_KeepsTheLatestRowsOfASeries()
    {
        var path = Path.Combine(_workspace, "t.csv");
        var rows = Rows(100);
        File.WriteAllLines(path, rows.Prepend("date,y"));

        var cut = await TrainingSample.ApplySamplingIfNeededAsync(path, 40, "forecasting", "y", null, 1, _workspace);

        Assert.Equal(rows.TakeLast(40), File.ReadAllLines(cut).Skip(1).Where(l => l.Length > 0));
        Assert.Equal(SeriesOrder.Finding.None.Doubts, SeriesOrder.Read(cut, "y").Doubts);
        await Assert.ThrowsAsync<ArgumentException>(() => TrainingSample.ApplySamplingIfNeededAsync(path, 40, "forecasting", "y", "random", 1, _workspace));
    }
}
