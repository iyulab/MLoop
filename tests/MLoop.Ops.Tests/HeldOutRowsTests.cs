using MLoop.Core.Preprocessing;
using MLoop.Ops.ML;

namespace MLoop.Ops.Tests;

/// <summary>Rows set apart by the caller, read as the training file is: its columns in its order, its <c>prep:</c> steps applied.</summary>
public sealed class HeldOutRowsTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("mloop-heldout-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    [Fact]
    public async Task They_take_the_training_files_columns_and_the_steps_it_was_prepared_with()
    {
        // The training file after its steps: `b` filled, `drop` removed, a column the held-out rows never had, a weight.
        var training = Write("train.csv", "a,b,extra,y,w\n1,2,9,yes,1\n");
        var heldOut = Write("kept-out.csv", "y,b,a,drop\nno,,5,z\nyes,3,6,z\n");
        PrepStep[] steps =
        [
            new() { Type = "fill-missing", Column = "b", Method = "constant", Value = "7" },
            new() { Type = "remove-columns", Columns = ["drop"] },
        ];

        var file = await HeldOutRows.ForTrainingAsync(heldOut, training, steps, "y", "w", "binary-classification", TestContext.Current.CancellationToken);

        Assert.Equal(["a,b,extra,y,w", "5,7,,no,1", "6,3,,yes,1"], (await File.ReadAllLinesAsync(file, TestContext.Current.CancellationToken)).Select(l => l.TrimStart('\uFEFF')));
        Assert.Equal("y,b,a,drop\nno,,5,z\nyes,3,6,z\n", await File.ReadAllTextAsync(heldOut, TestContext.Current.CancellationToken));
    }

    private string Write(string name, string text)
    {
        var path = Path.Combine(_root, name);
        File.WriteAllText(path, text);
        return path;
    }
}
