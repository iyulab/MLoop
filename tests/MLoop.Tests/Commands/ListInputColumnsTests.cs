using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Models;
using MLoop.Ops.FileSystem;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>list --json</c> says which columns a file needs (<c>inputColumns</c>), and <c>predict</c> is the judge: it answers a file of those columns and
/// refuses one that is short of any of them.
/// </summary>
[Collection("FileSystem")]
public sealed class ListInputColumnsTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-columns-" + Guid.NewGuid().ToString("N"));

    public ListInputColumnsTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    [Fact]
    public async Task A_file_of_the_listed_columns_is_answered_and_one_short_of_any_is_refused()
    {
        var (initExit, initOutput, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(initExit == 0, initOutput);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("mloop.yaml", """
            project: p
            models:
              default:
                task: regression
                label: y
                prep:
                  - type: rename-columns
                    mapping: { raw: x1 }
                  - type: extract-date
                    column: day
                    features: [Day]
            """);
        var csv = new StringBuilder("raw,x2,same,day,y\n");
        var rng = new Random(5);
        for (var i = 0; i < 200; i++)
        {
            var (x1, x2) = (rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1);
            csv.Append(CultureInfo.InvariantCulture, $"{x1:F4},{x2:F4},k,2026-01-{i % 28 + 1:00},{3 * x1 - x2 + i % 28 * 0.1:F4}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--max-trials", "3", "--time", "30");
        Assert.True(trainExit == 0, trainOutput);

        var (listExit, listOutput, _) = await CliRunner.RunAsync("list", "--json");
        Assert.True(listExit == 0, listOutput);
        using var listed = JsonDocument.Parse(listOutput);
        var columns = listed.RootElement.GetProperty("experiments")[0].GetProperty("inputColumns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!, c => c.GetProperty("type").GetString());

        // As the file has them, not as the model does; the column of one value is not asked for.
        Assert.Equal(new Dictionary<string, string?> { ["raw"] = "Numeric", ["x2"] = "Numeric", ["day"] = null }, columns);
        Assert.Equal(0, await PredictAsync(columns.Keys));
        foreach (var left in columns.Keys)
            Assert.True(await PredictAsync(columns.Keys.Where(c => c != left)) != 0, $"predict answered a file without {left}");
    }

    private static async Task<int> PredictAsync(IEnumerable<string> columns)
    {
        var header = columns.ToList();
        var row = string.Join(',', header.Select(c => c == "day" ? "2026-01-05" : "0.5"));
        await File.WriteAllTextAsync("datasets/asked.csv", $"{string.Join(',', header)}\n{row}\n");
        return (await CliRunner.RunAsync("predict", "datasets/asked.csv", "--json")).ExitCode;
    }

    [Theory]
    [InlineData("forecasting", true)] // asked with a horizon: no file, so no column
    [InlineData("image-classification", null)] // asked with pictures
    [InlineData("object-detection", null)]
    [InlineData("image-anomaly", null)]
    public async Task A_model_that_is_not_asked_with_a_table_lists_no_columns(string task, bool? empty)
    {
        var (initExit, initOutput, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(initExit == 0, initOutput);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        var fileSystem = new FileSystemManager();
        var discovery = new ProjectDiscovery(fileSystem);
        var store = new ExperimentStore(fileSystem, discovery);
        await store.SaveAsync("default", new ExperimentData
        {
            ModelName = "default",
            ExperimentId = "exp-001",
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = task,
            Config = new ExperimentConfig
            {
                DataFile = "train",
                LabelColumn = "y",
                TimeLimitSeconds = 60,
                TestSplit = 0.2,
                Metric = "auto",
                InputSchema = new InputSchemaInfo
                {
                    CapturedAt = default,
                    Columns = [new ColumnSchema { Name = "ImagePath", DataType = "Text", Purpose = "Feature" }],
                },
            },
        }, CancellationToken.None);

        var (rows, _) = await ExperimentListing.ListAsync(store, new ModelRegistry(fileSystem, discovery, store), "default", completedOnly: false);

        Assert.Equal(empty, Assert.Single(rows).InputColumns is { } columns ? columns.Count == 0 : null);
    }
}
