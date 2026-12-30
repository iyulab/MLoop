using MLoop.Core.Preprocessing;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Tests.Preprocessing;

public class DataPipelineExecutorTests : IDisposable
{
    private readonly string _tempDirectory;
    private readonly DataPipelineExecutor _executor;

    public DataPipelineExecutorTests()
    {
        _tempDirectory = Path.Combine(Path.GetTempPath(), $"MLoopPrepTests_{Guid.NewGuid()}");
        Directory.CreateDirectory(_tempDirectory);
        _executor = new DataPipelineExecutor(new TestLogger());
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDirectory))
        {
            Directory.Delete(_tempDirectory, recursive: true);
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithRemoveColumns_RemovesSpecifiedColumns()
    {
        // Arrange
        var inputPath = CreateTestCsv(
            "id,name,age,score",
            "1,Alice,30,90.5",
            "2,Bob,25,85.0",
            "3,Carol,35,92.3");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "remove-columns", Columns = ["name"] }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(4, lines.Length); // header + 3 rows
        Assert.DoesNotContain("name", lines[0]);
        Assert.Contains("id", lines[0]);
        Assert.Contains("age", lines[0]);
        Assert.Contains("score", lines[0]);
    }

    [Fact]
    public async Task ExecuteAsync_WithDropDuplicates_RemovesDuplicateRows()
    {
        // Arrange
        var inputPath = CreateTestCsv(
            "id,value",
            "1,A",
            "2,B",
            "1,A",
            "3,C");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "drop-duplicates" }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(4, lines.Length); // header + 3 unique rows
    }

    [Theory]
    [InlineData("a>b,b>a", "b,a,y")]
    [InlineData("a>b,b>c", "b,c,y")]
    [InlineData("b>c,a>b", "b,c,y")]
    [InlineData("a>a,b>c", "a,c,y")]
    public async Task ExecuteAsync_RenameColumns_ChangesTheNamesAtOnce_AndEveryColumnKeepsItsValues(string mapping, string header)
    {
        var input = Path.Combine(_tempDirectory, "in.csv");
        var output = Path.Combine(_tempDirectory, "out.csv");
        await File.WriteAllTextAsync(input, "a,b,y\n1,10,100\n2,20,200\n");

        await _executor.ExecuteAsync(input, [Renaming(mapping)], output);

        Assert.Equal([header, "1,10,100", "2,20,200"], (await File.ReadAllLinesAsync(output)).Select(l => l.TrimStart('\uFEFF')));
    }

    [Theory]
    [InlineData("a>b", "the data has a column 'b'")]
    [InlineData("a>c,b>c", "'a' and 'b'")]
    public async Task ExecuteAsync_RenameColumns_RefusesANameThatIsTaken(string mapping, string said)
    {
        var input = Path.Combine(_tempDirectory, "in.csv");
        await File.WriteAllTextAsync(input, "a,b,y\n1,10,100\n");

        var refused = await Assert.ThrowsAsync<InvalidOperationException>(() => _executor.ExecuteAsync(input, [Renaming(mapping)], Path.Combine(_tempDirectory, "out.csv")));

        Assert.Contains(said, refused.Message, StringComparison.Ordinal);
    }

    private static PrepStep Renaming(string mapping) => new()
    {
        Type = "rename-columns",
        Mapping = mapping.Split(',').Select(m => m.Split('>')).ToDictionary(m => m[0], m => m[1]),
    };

    [Fact]
    public async Task ExecuteAsync_WithRenameColumns_RenamesCorrectly()
    {
        // Arrange
        var inputPath = CreateTestCsv(
            "old_name,value",
            "A,1",
            "B,2");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new()
            {
                Type = "rename-columns",
                Mapping = new Dictionary<string, string> { ["old_name"] = "new_name" }
            }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("new_name", lines[0]);
        Assert.DoesNotContain("old_name", lines[0]);
    }

    [Fact]
    public async Task ExecuteAsync_WithMultipleSteps_ExecutesSequentially()
    {
        // Arrange
        var inputPath = CreateTestCsv(
            "id,name,value",
            "1,Alice,10",
            "2,Bob,20",
            "1,Alice,10",
            "3,Carol,30");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "drop-duplicates" },
            new() { Type = "remove-columns", Columns = ["name"] }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(4, lines.Length); // header + 3 unique rows
        Assert.DoesNotContain("name", lines[0]);
    }

    [Fact]
    public async Task ExecuteAsync_WithFilterRows_FiltersCorrectly()
    {
        // Arrange
        var inputPath = CreateTestCsv(
            "name,score",
            "Alice,90",
            "Bob,60",
            "Carol,85",
            "Dave,45");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new()
            {
                Type = "filter-rows",
                Column = "score",
                Operator = ">=",
                Value = "80"
            }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(3, lines.Length); // header + Alice + Carol
    }

    [Fact]
    public async Task ExecuteAsync_WithUnknownStepType_ThrowsInvalidOperationException()
    {
        // Arrange
        var inputPath = CreateTestCsv("id,value", "1,A");
        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "nonexistent-step" }
        };

        // Act & Assert
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => _executor.ExecuteAsync(inputPath, steps, outputPath));
    }

    [Fact]
    public async Task ExecuteAsync_WithEmptySteps_CopiesDataUnchanged()
    {
        // Arrange
        var inputPath = CreateTestCsv(
            "id,value",
            "1,A",
            "2,B");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>();

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(3, lines.Length); // header + 2 rows
    }

    [Fact]
    public async Task ExecuteAsync_WithAddColumnConstant_AddsColumn()
    {
        var inputPath = CreateTestCsv(
            "id,name",
            "1,Alice",
            "2,Bob");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "add-column", Column = "status", Value = "active" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("status", lines[0]);
        Assert.Contains("active", lines[1]);
        Assert.Contains("active", lines[2]);
    }

    [Fact]
    public async Task ExecuteAsync_WithAddColumnCopyExpression_CopiesColumn()
    {
        var inputPath = CreateTestCsv(
            "id,name",
            "1,Alice",
            "2,Bob");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "add-column", Column = "name_backup", Expression = "copy:name" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("name_backup", lines[0]);
        Assert.Contains("Alice", lines[1]);
    }

    [Fact]
    public async Task ExecuteAsync_WithParseKoreanTime_ParsesCorrectly()
    {
        var inputPath = CreateTestCsv(
            "id,time_str",
            "1,오전 9:01:18",
            "2,오후 2:15:30");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "parse-korean-time", Column = "time_str", OutputColumn = "parsed_time" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("parsed_time", lines[0]);
        Assert.Contains("09:01:18", lines[1]);
        Assert.Contains("14:15:30", lines[2]);
    }

    [Fact]
    public async Task ExecuteAsync_WithParseExcelDate_ParsesNumericDate()
    {
        // Excel date 44927 = 2023-01-01
        var inputPath = CreateTestCsv(
            "id,date_num",
            "1,44927",
            "2,44928");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "parse-excel-date", Column = "date_num", Format = "yyyy-MM-dd" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("2023-01-01", lines[1]);
        Assert.Contains("2023-01-02", lines[2]);
    }

    [Fact]
    public async Task ExecuteAsync_WithRolling_AddsRollingColumns()
    {
        var inputPath = CreateTestCsv(
            "time,value",
            "1,10",
            "2,20",
            "3,30",
            "4,40",
            "5,50");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new()
            {
                Type = "rolling",
                Columns = ["value"],
                WindowSize = 3,
                Method = "mean",
                OutputSuffix = "_avg"
            }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("value_avg", lines[0]);
        Assert.Equal(6, lines.Length); // header + 5 rows
    }

    // The values 10, 20, 35, 40, 100 in a window of three: a window not yet full holds the rows so far, and std/var divide by the
    // window's own n (the window is the population described, not a sample of it). Worked by hand, so a method that quietly
    // computes another thing - or none, as median, var, first and last did under an older FilePrepper - fails here.
    [Theory]
    [InlineData("mean", "10,15,21.666666666666668,31.666666666666668,58.333333333333336")]
    [InlineData("min", "10,10,10,20,35")]
    [InlineData("max", "10,20,35,40,100")]
    [InlineData("sum", "10,30,65,95,175")]
    [InlineData("count", "1,2,3,3,3")]
    [InlineData("std", "0,5,10.274023338281626,8.498365855987975,29.53340857778225")]
    [InlineData("var", "0,25,105.55555555555554,72.22222222222223,872.2222222222222")]
    [InlineData("median", "10,15,20,35,40")]
    [InlineData("first", "10,10,10,20,35")]
    [InlineData("last", "10,20,35,40,100")]
    public async Task ExecuteAsync_WithRolling_ComputesEveryAggregationMethod(string method, string expected)
    {
        var inputPath = CreateTestCsv("time,value", "1,10", "2,20", "3,35", "4,40", "5,100");
        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "rolling", Columns = ["value"], WindowSize = 3, Method = method, OutputSuffix = "_r" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal("time,value,value_r", lines[0].TrimStart('\uFEFF'));
        var got = lines.Skip(1).Select(l => double.Parse(l.Split(',')[2], System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        var want = expected.Split(',').Select(v => double.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        Assert.Equal(want.Length, got.Length);
        for (var i = 0; i < want.Length; i++)
            Assert.Equal(want[i], got[i], 9);
    }

    // Two windows of an hour: 10, 20, 35 and 40, 100.
    [Theory]
    [InlineData("mean", "21.666666666666668,70")]
    [InlineData("min", "10,40")]
    [InlineData("max", "35,100")]
    [InlineData("sum", "65,140")]
    [InlineData("count", "3,2")]
    [InlineData("std", "10.274023338281626,30")]
    [InlineData("var", "105.55555555555554,900")]
    [InlineData("median", "20,70")]
    [InlineData("first", "10,40")]
    [InlineData("last", "35,100")]
    public async Task ExecuteAsync_WithResample_ComputesEveryAggregationMethod(string method, string expected)
    {
        var inputPath = CreateTestCsv(
            "timestamp,v",
            "2024-01-01 00:00:00,10",
            "2024-01-01 00:20:00,20",
            "2024-01-01 00:40:00,35",
            "2024-01-01 01:00:00,40",
            "2024-01-01 01:30:00,100");
        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "resample", TimeColumn = "timestamp", Window = "1H", Columns = ["v"], Method = method }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        var got = lines.Skip(1).Select(l => double.Parse(l.Split(',')[1], System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        var want = expected.Split(',').Select(v => double.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        Assert.Equal(want.Length, got.Length);
        for (var i = 0; i < want.Length; i++)
            Assert.Equal(want[i], got[i], 9);
    }

    [Fact]
    public async Task ExecuteAsync_WithResample_AggregatesTimeWindows()
    {
        var inputPath = CreateTestCsv(
            "timestamp,temperature",
            "2024-01-01 00:00:00,20",
            "2024-01-01 00:05:00,22",
            "2024-01-01 00:10:00,21",
            "2024-01-01 01:00:00,18",
            "2024-01-01 01:05:00,19");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new()
            {
                Type = "resample",
                TimeColumn = "timestamp",
                Window = "1H",
                Columns = ["temperature"],
                Method = "mean"
            }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        // Should aggregate into 2 hourly windows
        Assert.Equal(3, lines.Length); // header + 2 windows
    }

    [Fact]
    public async Task ExecuteAsync_WithAddColumnConcat_ConcatenatesColumns()
    {
        var inputPath = CreateTestCsv(
            "first,last",
            "John,Doe",
            "Jane,Smith");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "add-column", Column = "full_name", Expression = "concat:first,last, " }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Contains("full_name", lines[0]);
        Assert.Contains("John Doe", lines[1]);
        Assert.Contains("Jane Smith", lines[2]);
    }

    [Fact]
    public async Task ExecuteAsync_WithFillMissing_FillsWithMean()
    {
        var inputPath = CreateTestCsv(
            "id,value",
            "1,10",
            "2,",
            "3,30",
            "4,");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "fill-missing", Columns = ["value"], Method = "mean" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(5, lines.Length); // header + 4 rows
        // Mean of 10,30 = 20, filled values should be 20
        Assert.DoesNotContain(",,", string.Join(",", lines));
    }

    [Fact]
    public async Task ExecuteAsync_WithFillMissingConstant_ExecutesWithoutError()
    {
        // FilePrepper FillMissing with constant method - verifies the pipeline step runs
        var inputPath = CreateTestCsv(
            "id,value",
            "1,10",
            "2,",
            "3,30");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "fill-missing", Column = "value", Method = "constant", Value = "0" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(4, lines.Length); // header + 3 rows
    }

    [Fact]
    public async Task ExecuteAsync_WithNormalize_NormalizesValues()
    {
        var inputPath = CreateTestCsv(
            "id,score",
            "1,0",
            "2,50",
            "3,100");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "normalize", Column = "score", Method = "min-max" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(4, lines.Length);
        // Min-max: 0→0, 50→0.5, 100→1
        Assert.Contains("0", lines[1]); // id=1, score=0
        Assert.Contains("1", lines[3]); // id=3, score=1
    }

    [Fact]
    public async Task ExecuteAsync_WithScale_IsNormalizeAlias()
    {
        var inputPath = CreateTestCsv(
            "id,value",
            "1,0",
            "2,100");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "scale", Column = "value", Method = "min-max" }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(3, lines.Length);
    }

    [Fact]
    public async Task ExecuteAsync_WithExtractDate_ExtractsFeatures()
    {
        var inputPath = CreateTestCsv(
            "id,date",
            "1,2024-03-15",
            "2,2024-12-25");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new()
            {
                Type = "extract-date",
                Column = "date",
                Features = ["year", "month", "day"]
            }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        var header = lines[0];
        Assert.Contains("year", header.ToLower());
        Assert.Contains("month", header.ToLower());
        Assert.Contains("day", header.ToLower());
    }

    [Fact]
    public async Task ExecuteAsync_WithParseDatetime_ParsesFormat()
    {
        var inputPath = CreateTestCsv(
            "id,date_str",
            "1,15/03/2024",
            "2,25/12/2024");

        var outputPath = Path.Combine(_tempDirectory, "output.csv");
        var steps = new List<PrepStep>
        {
            new()
            {
                Type = "parse-datetime",
                Column = "date_str",
                Format = "dd/MM/yyyy"
            }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var lines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(3, lines.Length);
        // Parsed dates should be present
        Assert.Contains("2024", lines[1]);
    }

    [Fact]
    public async Task ExecuteAsync_WithSampleRandom_ReducesRows()
    {
        // Arrange: 100 rows
        var lines = new List<string> { "id,value" };
        for (int i = 1; i <= 100; i++)
            lines.Add($"{i},{i * 10}");

        var inputPath = CreateTestCsv(lines.ToArray());
        var outputPath = Path.Combine(_tempDirectory, "sampled.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "sample", Method = "random", Count = 20, Seed = 42 }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var outputLines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(21, outputLines.Length); // header + 20 rows
        Assert.Contains("id", outputLines[0]);
    }

    [Fact]
    public async Task ExecuteAsync_WithSampleStratified_PreservesClassDistribution()
    {
        // Arrange: 80 rows class A, 20 rows class B = 100 total
        var lines = new List<string> { "id,label,value" };
        for (int i = 1; i <= 80; i++)
            lines.Add($"{i},A,{i}");
        for (int i = 81; i <= 100; i++)
            lines.Add($"{i},B,{i}");

        var inputPath = CreateTestCsv(lines.ToArray());
        var outputPath = Path.Combine(_tempDirectory, "stratified.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "sample", Method = "stratified", Count = 20, Seed = 42, Column = "label" }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var outputLines = await File.ReadAllLinesAsync(outputPath);
        var dataRows = outputLines.Skip(1).ToArray();
        Assert.InRange(dataRows.Length, 15, 25); // ~20 rows

        // Both classes should be present
        var classA = dataRows.Count(r => r.Contains(",A,"));
        var classB = dataRows.Count(r => r.Contains(",B,"));
        Assert.True(classA > 0, "Class A should be present");
        Assert.True(classB > 0, "Class B should be present");
        Assert.True(classA > classB, "Class A should have more samples (80% of original)");
    }

    [Fact]
    public async Task ExecuteAsync_WithSample_WhenDataSmallerThanCount_KeepsAllRows()
    {
        // Arrange: 5 rows, sample count = 100
        var inputPath = CreateTestCsv(
            "id,value",
            "1,10",
            "2,20",
            "3,30",
            "4,40",
            "5,50");
        var outputPath = Path.Combine(_tempDirectory, "no_sample.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "sample", Method = "random", Count = 100, Seed = 42 }
        };

        // Act
        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        // Assert
        var outputLines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(6, outputLines.Length); // header + 5 rows (no sampling)
    }

    [Fact]
    public async Task ExecuteAsync_WithSample_MissingCount_ThrowsException()
    {
        var inputPath = CreateTestCsv("id,value", "1,10");
        var outputPath = Path.Combine(_tempDirectory, "err.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "sample", Method = "random", Count = 0 }
        };

        await Assert.ThrowsAsync<InvalidOperationException>(
            () => _executor.ExecuteAsync(inputPath, steps, outputPath));
    }

    [Fact]
    public async Task ExecuteAsync_WithDataSamplingAlias_Works()
    {
        var lines = new List<string> { "id,value" };
        for (int i = 1; i <= 50; i++)
            lines.Add($"{i},{i * 10}");

        var inputPath = CreateTestCsv(lines.ToArray());
        var outputPath = Path.Combine(_tempDirectory, "alias.csv");
        var steps = new List<PrepStep>
        {
            new() { Type = "data-sampling", Method = "random", Count = 10, Seed = 42 }
        };

        await _executor.ExecuteAsync(inputPath, steps, outputPath);

        var outputLines = await File.ReadAllLinesAsync(outputPath);
        Assert.Equal(11, outputLines.Length); // header + 10
    }

    private string CreateTestCsv(params string[] lines)
    {
        var path = Path.Combine(_tempDirectory, $"test_{Guid.NewGuid()}.csv");
        File.WriteAllLines(path, lines);
        return path;
    }

    private class TestLogger : ILogger
    {
        public void Debug(string message) { }
        public void Info(string message) { }
        public void Warning(string message) { }
        public void Error(string message) { }
        public void Error(string message, Exception exception) { }
    }
}
