using Microsoft.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Ops;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// When no row of a file has an answer because of a number the model cannot compute with (beyond a float's range), <c>mloop predict</c>
/// names it from the file's rows, as <c>--json</c> does from the rows it was sent. The scored view cannot: the loader folds the number
/// columns into one vector, and a regression model with a band keeps a copy of its score (<c>PointScore</c>) - the column that was named.
/// </summary>
public sealed class UnusableNumberInAFileTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("unusable-number-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static readonly InputSchemaInfo Schema = new()
    {
        CapturedAt = DateTime.UtcNow,
        Columns =
        [
            new ColumnSchema { Name = "area", DataType = "Numeric", Purpose = "Feature" },
            new ColumnSchema { Name = "rooms", DataType = "Numeric", Purpose = "Feature" },
            new ColumnSchema { Name = "price", DataType = "Numeric", Purpose = "Label" },
        ],
    };

    private string File(string text)
    {
        var path = Path.Combine(_folder, "ask.csv");
        System.IO.File.WriteAllText(path, text);
        return path;
    }

    [Fact]
    public void A_number_beyond_a_floats_range_is_named_by_its_row_and_the_files_column()
    {
        var path = File("area,rooms\n50,2\n60,1e400\n");

        var cause = PredictionService.UnusableNumber(PredictionEngine.ReadCsvRows(path, Schema, "price"), Schema);

        Assert.NotNull(cause);
        Assert.StartsWith("Row 2 holds a number the model cannot compute with in 'rooms'", cause, StringComparison.Ordinal);
    }

    [Fact]
    public void A_file_of_ordinary_numbers_has_no_such_cause()
    {
        var path = File("area,rooms\n50,2\n60,3\n");

        Assert.Null(PredictionService.UnusableNumber(PredictionEngine.ReadCsvRows(path, Schema, "price"), Schema));
    }

    [Fact]
    public async Task A_file_a_tree_model_answers_although_a_number_was_read_as_infinite_is_said_beside_the_answers()
    {
        // A tree sends an infinite value down one of its sides, so the row has a score like any other and nothing in the answers shows it.
        var ml = new MLContext(seed: 1);
        var train = File("area,rooms,price\n" + string.Join('\n', Enumerable.Range(1, 200).Select(i => $"{i},{i % 5},{3 * i}")) + "\n");
        var data = new CsvDataLoader(ml).LoadData(train, "price", "regression");
        var modelPath = Path.Combine(_folder, "model.zip");
        ml.Model.Save(ml.Regression.Trainers.FastTree(labelColumnName: "price", numberOfTrees: 5).Fit(data), data.Schema, modelPath);
        var ask = File("area,rooms\n50,2\n1e400,3\n");
        var output = Path.Combine(_folder, "out.csv");

        using var said = Notices.Collect();
        var count = await new PredictionEngine().PredictAsync(modelPath, ask, output, Schema,
            CategoricalMapper.UnknownValueStrategy.Auto, cancellationToken: default,
            labelColumnOverride: "price", preserveColumns: null, interval: null, taskType: "regression");

        Assert.Equal(2, count);
        Assert.Contains(said.Warnings, w => w.StartsWith("Row 2 holds a number beyond the model's range in 'area'", StringComparison.Ordinal));
    }
}
