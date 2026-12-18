using System.Globalization;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// A value may hold a line break: a quoted cell of the training file that spans lines, and the same text in a row of a JSON request.
/// Training reads the cell as one value with a space where the line ended. A served row was written out as it came, so the table it
/// became held one line per line of the value and the row was answered once for each - three answers for one row, each made from a
/// fragment, and every later row's answer at another position than its row.
/// </summary>
[Collection("FileSystem")]
public class ServedRowLineBreakSeamTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-served-line-break-tests", Guid.NewGuid().ToString("N"));

    public ServedRowLineBreakSeamTests() => Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    private static Dictionary<string, object> Row(string kind) => new() { ["kind"] = kind, ["x"] = 5.0 };

    [Fact]
    public async Task A_row_whose_value_holds_line_breaks_gets_one_answer_made_from_the_whole_value()
    {
        var (modelPath, schema) = await TrainAsync(WriteTable());
        var engine = new PredictionEngine();

        double[] Scores(params Dictionary<string, object>[] rows)
        {
            var result = engine.PredictWithService(rows, schema, modelPath, "regression", "y");
            return [.. result.Rows.Select(row => row.Score!.Value)];
        }

        var high = Scores(Row("high load"))[0];
        var low = Scores(Row("low load"))[0];
        Assert.True(high - low > 50, $"the kind must move the answer, or equality below proves nothing ({high} vs {low})");

        // each kind of line break, a row after it, and a break at the end of the value
        foreach (var lineBreak in new[] { "\n", "\r\n", "\r" })
        {
            var answers = Scores(Row($"high{lineBreak}load"), Row("low load"), Row($"low{lineBreak}load{lineBreak}"));
            Assert.Equal(3, answers.Length);
            Assert.Equal(high, answers[0], 3);
            Assert.Equal(low, answers[1], 3);
            Assert.Equal(low, answers[2], 3);
        }
    }

    [Theory]
    [InlineData("one\ntwo", "one two")]
    [InlineData("one\r\ntwo", "one two")]
    [InlineData("one\rtwo", "one two")]
    [InlineData("one\n\ntwo\n", "one  two ")]
    [InlineData("one\n\r\ntwo", "one  two")]
    [InlineData("no break", "no break")]
    [InlineData("", "")]
    public void A_line_break_inside_a_value_is_read_as_one_space(string written, string read) =>
        Assert.Equal(read, LineBreaks.AsOneLine(written));

    [Fact]
    public void A_cell_that_spans_lines_in_a_file_is_read_as_a_served_value_is()
    {
        var path = Path.Combine(_tempDir, "cells.csv");
        File.WriteAllText(path, "kind,x\n\"high\nload\",1\n\"low\r\nload\",2\n");

        var flattened = File.ReadAllLines(CsvDataLoader.FlattenMultiLineQuotedFields(path));

        Assert.Equal($"\"{LineBreaks.AsOneLine("high\nload")}\",1", flattened[1]);
        Assert.Equal($"\"{LineBreaks.AsOneLine("low\r\nload")}\",2", flattened[2]);
    }

    // y = 100 for "high load", 0 for "low load", plus x; the kind is written in a quoted cell that spans two lines
    private string WriteTable()
    {
        var path = Path.Combine(_tempDir, "train.csv");
        var rnd = new Random(7);
        var text = new System.Text.StringBuilder("kind,x,y\n");
        for (var i = 0; i < 300; i++)
        {
            var isHigh = i % 2 == 0;
            var x = rnd.NextDouble() * 10;
            var y = (isHigh ? 100 : 0) + x + (rnd.NextDouble() - 0.5) * 0.3;
            text.Append(string.Create(CultureInfo.InvariantCulture, $"\"{(isHigh ? "high" : "low")}\nload\",{x:F3},{y:F3}\n"));
        }
        File.WriteAllText(path, text.ToString());
        return path;
    }

    private async Task<(string ModelPath, InputSchemaInfo Schema)> TrainAsync(string csv)
    {
        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _tempDir);
        var originalOut = Console.Out;
        Console.SetOut(new StringWriter());
        TrainingResult result;
        try
        {
            result = await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
            {
                ModelName = "linebreak",
                DataFile = csv,
                LabelColumn = "y",
                Task = "regression",
                TimeLimitSeconds = 60,
                MaxTrials = 10,
            }, progress: null, CancellationToken.None);
        }
        finally
        {
            Console.SetOut(originalOut);
        }

        return (Path.Combine(store.GetExperimentPath("linebreak", result.ExperimentId), ExperimentLayout.ModelFileName), result.Schema!);
    }
}
