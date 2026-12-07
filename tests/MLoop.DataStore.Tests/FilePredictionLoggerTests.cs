using AwesomeAssertions;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;

namespace MLoop.DataStore.Tests;

public class FilePredictionLoggerTests : IDisposable
{
    private readonly string _testDir;
    private readonly FilePredictionLogger _logger;

    public FilePredictionLoggerTests()
    {
        _testDir = Path.Combine(Path.GetTempPath(), $"mloop-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_testDir);
        _logger = new FilePredictionLogger(_testDir);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_testDir))
            {
                Directory.Delete(_testDir, recursive: true);
            }
        }
        catch
        {
            // Ignore cleanup errors
        }
    }

    /// <summary>
    /// A day file is named by the Gregorian date whatever the machine's culture: under a culture whose calendar
    /// differs (th-TH counts Buddhist years) it was named 2569-…, which the retention pruner — reading names with
    /// the invariant culture — took for a date centuries ahead and never pruned.
    /// </summary>
    [Fact]
    public async Task ADayFile_IsNamedByTheGregorianDate_UnderAnotherCalendar()
    {
        var before = System.Globalization.CultureInfo.CurrentCulture;
        System.Globalization.CultureInfo.CurrentCulture = new System.Globalization.CultureInfo("th-TH");
        try
        {
            await _logger.LogPredictionAsync("m", "exp-001", new Dictionary<string, object> { ["x"] = 1.0 }, "yes", 0.9);

            var file = Directory.EnumerateFiles(_testDir, "*.jsonl", SearchOption.AllDirectories).Single();
            Path.GetFileNameWithoutExtension(file).Should().Be(DateTime.UtcNow.ToString("yyyy-MM-dd", System.Globalization.CultureInfo.InvariantCulture));
            (await _logger.GetLogsAsync("m")).Should().HaveCount(1);
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = before;
        }
    }

    [Fact]
    public async Task LogPredictionAsync_CreatesSingleEntry()
    {
        // Arrange
        var input = new Dictionary<string, object>
        {
            ["feature1"] = 1.0,
            ["feature2"] = "test"
        };

        // Act
        await _logger.LogPredictionAsync(
            "test-model",
            "exp-001",
            input,
            "positive",
            0.95);

        // Assert
        var logs = await _logger.GetLogsAsync("test-model");
        logs.Should().HaveCount(1);
        logs[0].ModelName.Should().Be("test-model");
        logs[0].ExperimentId.Should().Be("exp-001");
        logs[0].Output.ToString().Should().Be("positive");
        logs[0].Confidence.Should().Be(0.95);
    }

    [Fact]
    public async Task LogBatchAsync_CreatesMultipleEntries()
    {
        // Arrange
        var entries = new List<PredictionLogEntry>
        {
            new("model1", "exp1", new Dictionary<string, object> { ["x"] = 1 }, "A", 0.9, DateTimeOffset.UtcNow),
            new("model1", "exp1", new Dictionary<string, object> { ["x"] = 2 }, "B", 0.8, DateTimeOffset.UtcNow),
            new("model1", "exp1", new Dictionary<string, object> { ["x"] = 3 }, "C", 0.7, DateTimeOffset.UtcNow)
        };

        // Act
        await _logger.LogBatchAsync("model1", "exp1", entries);

        // Assert
        var logs = await _logger.GetLogsAsync("model1");
        logs.Should().HaveCount(3);
    }

    [Fact]
    public async Task GetLogsAsync_ReturnsEmptyForNoLogs()
    {
        // Act
        var logs = await _logger.GetLogsAsync("nonexistent-model");

        // Assert
        logs.Should().BeEmpty();
    }

    [Fact]
    public async Task GetLogsAsync_FiltersBy_ModelName()
    {
        // Arrange
        await _logger.LogPredictionAsync("model-a", "exp1", new Dictionary<string, object>(), "out1");
        await _logger.LogPredictionAsync("model-b", "exp1", new Dictionary<string, object>(), "out2");
        await _logger.LogPredictionAsync("model-a", "exp2", new Dictionary<string, object>(), "out3");

        // Act
        var logsA = await _logger.GetLogsAsync("model-a");
        var logsB = await _logger.GetLogsAsync("model-b");

        // Assert
        logsA.Should().HaveCount(2);
        logsB.Should().HaveCount(1);
    }

    [Fact]
    public async Task GetLogsAsync_RespectsLimit()
    {
        // Arrange
        for (int i = 0; i < 10; i++)
        {
            await _logger.LogPredictionAsync("model", "exp", new Dictionary<string, object>(), $"out{i}");
        }

        // Act
        var logs = await _logger.GetLogsAsync("model", limit: 5);

        // Assert
        logs.Should().HaveCount(5);
    }

    [Fact]
    public async Task GetLogsAsync_FiltersBy_DateRange()
    {
        // Arrange
        var now = DateTimeOffset.UtcNow;
        var entry1 = new PredictionLogEntry("model", "exp", new Dictionary<string, object>(), "old", null, now.AddDays(-5));
        var entry2 = new PredictionLogEntry("model", "exp", new Dictionary<string, object>(), "recent", null, now.AddDays(-1));
        var entry3 = new PredictionLogEntry("model", "exp", new Dictionary<string, object>(), "today", null, now);

        await _logger.LogBatchAsync("model", "exp", new[] { entry1, entry2, entry3 });

        // Act
        var logs = await _logger.GetLogsAsync("model", from: now.AddDays(-2), to: now.AddDays(1));

        // Assert
        logs.Should().HaveCount(2);
        logs.Should().Contain(l => l.Output!.ToString() == "recent");
        logs.Should().Contain(l => l.Output!.ToString() == "today");
    }

    [Fact]
    public async Task GetLogsAsync_WithoutModelName_ReturnsAllModels()
    {
        // Arrange
        await _logger.LogPredictionAsync("model-x", "exp", new Dictionary<string, object>(), "x");
        await _logger.LogPredictionAsync("model-y", "exp", new Dictionary<string, object>(), "y");

        // Act
        var logs = await _logger.GetLogsAsync();

        // Assert
        logs.Should().HaveCount(2);
        logs.Select(l => l.ModelName).Should().Contain(new[] { "model-x", "model-y" });
    }

    [Fact]
    public async Task LogPredictionAsync_HandlesSpecialCharactersInModelName()
    {
        // Arrange
        var modelName = "my:model/test";
        var input = new Dictionary<string, object> { ["x"] = 1 };

        // Act
        await _logger.LogPredictionAsync(modelName, "exp", input, "result");

        // Assert - should not throw, and sanitized name should work
        var logs = await _logger.GetLogsAsync(modelName);
        logs.Should().HaveCount(1);
    }

    [Fact]
    public async Task LogBatchAsync_KeepsTheIdTheCallerHandedOut()
    {
        // `mloop serve` returns each row's id before the entry is written; the log must hold that id.
        var dir = Path.Combine(Path.GetTempPath(), $"mloop-test-{Guid.NewGuid():N}");
        try
        {
            var logger = new FilePredictionLogger(dir);
            var id = PredictionIds.New();
            await logger.LogBatchAsync("m", "exp-001",
                [new PredictionLogEntry("m", "exp-001", new Dictionary<string, object> { ["x"] = 1 }, "yes", 0.9, DateTimeOffset.UtcNow, id)]);

            var logs = await logger.GetLogsAsync("m");

            logs.Should().ContainSingle().Which.Id.Should().Be(id);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The newest entries across models. Reading stopped at the first model directory that filled the limit, so
    /// another model's newer entries were left out — which model won depended on the order the directories were
    /// listed in, hence both orders.
    /// </summary>
    [Theory]
    [InlineData("aaa", "zzz")]
    [InlineData("zzz", "aaa")]
    public async Task GetLogsAsync_WithoutModelName_ReturnsTheNewestAcrossModels(string busy, string recent)
    {
        var start = DateTimeOffset.UtcNow.AddHours(-2);
        await _logger.LogBatchAsync(busy, "exp", [.. Enumerable.Range(0, 50).Select(i => Entry(busy, start.AddSeconds(i)))]);
        await _logger.LogBatchAsync(recent, "exp", [.. Enumerable.Range(0, 3).Select(i => Entry(recent, start.AddHours(1).AddSeconds(i)))]);

        var logs = await _logger.GetLogsAsync(limit: 5);

        logs.Select(l => l.ModelName).Should().Equal(recent, recent, recent, busy, busy);
        logs.Select(l => l.Timestamp).Should().BeInDescendingOrder();
    }

    /// <summary>
    /// The limit is filled from the newest day first and carries on into an older day only for what is still
    /// wanted — and the entries come back newest first whichever file they were read from.
    /// </summary>
    [Fact]
    public async Task GetLogsAsync_FillsTheLimitNewestDayFirst()
    {
        var today = new DateTimeOffset(DateTime.UtcNow.Date, TimeSpan.Zero).AddHours(1);
        var yesterday = today.AddDays(-1);
        WriteDay("m", yesterday, Enumerable.Range(0, 4).Select(i => ($"y{i}", yesterday.AddMinutes(i))));
        WriteDay("m", today, Enumerable.Range(0, 3).Select(i => ($"t{i}", today.AddMinutes(i))));

        (await _logger.GetLogsAsync("m", limit: 2)).Select(l => l.Id).Should().Equal("t2", "t1");
        (await _logger.GetLogsAsync("m", limit: 5)).Select(l => l.Id).Should().Equal("t2", "t1", "t0", "y3", "y2");
    }

    private static PredictionLogEntry Entry(string model, DateTimeOffset at) =>
        new(model, "exp", new Dictionary<string, object> { ["x"] = 1 }, "yes", 0.9, at, PredictionIds.New());

    private void WriteDay(string model, DateTimeOffset day, IEnumerable<(string Id, DateTimeOffset At)> entries)
    {
        var dir = Path.Combine(_testDir, ".mloop", "logs", model);
        Directory.CreateDirectory(dir);
        File.WriteAllLines(
            Path.Combine(dir, $"{day.UtcDateTime:yyyy-MM-dd}.jsonl"),
            entries.Select(e => System.Text.Json.JsonSerializer.Serialize(new
            {
                id = e.Id,
                modelName = model,
                input = new Dictionary<string, object> { ["x"] = 1 },
                output = "yes",
                timestamp = e.At,
            })));
    }

    [Fact]
    public async Task LastLoggedAtUtc_IsWhenTheModelsMostRecentPredictionWasLogged_AndNullWhenNothingWas()
    {
        var logger = new FilePredictionLogger(_testDir);
        Assert.Null(logger.LastLoggedAtUtc("never"));

        await logger.LogPredictionAsync("m", "exp-001", new Dictionary<string, object> { ["x"] = 1 }, "a");
        var file = Directory.GetFiles(Path.Combine(_testDir, ".mloop", "logs", "m"), "*.jsonl").Single();
        File.SetLastWriteTimeUtc(file, DateTime.UtcNow.AddHours(-5));
        await logger.LogPredictionAsync("m", "exp-001", new Dictionary<string, object> { ["x"] = 2 }, "b");

        var last = logger.LastLoggedAtUtc("m");

        Assert.NotNull(last);
        Assert.True(DateTime.UtcNow - last.Value < TimeSpan.FromMinutes(1), "the newest append, not the aged earlier one");
        Assert.Null(logger.LastLoggedAtUtc("other"));
    }
}
