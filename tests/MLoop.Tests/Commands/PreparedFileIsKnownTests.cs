using MLoop.CLI;

namespace MLoop.Tests.Commands;

/// <summary>
/// An output of <c>prep run</c> is not scaled a second time (<see cref="MLoop.Core.Preprocessing.PreparedFiles"/>): neither by training with the same
/// steps, nor by a model that scales the column in its file preparation or inside itself.
/// </summary>
[Collection("FileSystem")]
public sealed class PreparedFileIsKnownTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-prepared-" + Guid.NewGuid());
    private readonly string _before = Directory.GetCurrentDirectory();

    public PreparedFileIsKnownTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
        Directory.CreateDirectory(Path.Combine(_root, "datasets"));
        Directory.SetCurrentDirectory(_root);
        File.WriteAllLines("datasets/train.csv", Enumerable.Range(0, 60).Select(i => $"{100 + i * 7},{i % 9},{3 * i + i % 9}").Prepend("a,b,y"));
    }

    public void Dispose()
    {
        Directory.SetCurrentDirectory(_before);
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    private static void Yaml(string task, string prep) => File.WriteAllText("mloop.yaml",
        $"project: test\nmodels:\n  default:\n    task: {task}\n{(task == "clustering" ? "" : "    label: y\n")}{prep}");

    private const string Normalize = "    prep:\n      - type: normalize\n        columns: [a]\n        method: min-max\n";

    [Theory]
    [InlineData("regression")]   // the scale is fitted inside the model
    [InlineData("clustering")]   // the scale is applied to the file
    public async Task An_output_of_prep_run_is_refused_where_it_would_be_scaled_again(string task)
    {
        Yaml(task, Normalize);
        // Clustering has no trainer search, so it takes no trial count. The time is short because the
        // linear solver can run to its own pass limit on a table this small, which spends whatever it is given.
        string[] budget = task == "clustering" ? ["--time", "5"] : ["--time", "10", "--max-trials", "10"];
        var (made, _, madeError) = await CliRunner.RunAsync("prep", "run", "-i", "datasets/train.csv", "-o", "datasets/prepared.csv");
        Assert.True(made == 0, madeError);

        var (trainedTwice, _, why) = await CliRunner.RunAsync(["train", "datasets/prepared.csv", .. budget]);
        Assert.Equal(1, trainedTwice);
        Assert.Contains("datasets/train.csv", why.ReplaceLineEndings(""), StringComparison.Ordinal);

        var (trained, _, trainError) = await CliRunner.RunAsync(["train", "datasets/train.csv", .. budget]);
        Assert.True(trained == 0, trainError);

        var (scored, _, refusal) = await CliRunner.RunAsync("predict", "datasets/prepared.csv", "--experiment", "exp-001");
        Assert.Equal(1, scored);
        Assert.Contains("datasets/train.csv", refusal.ReplaceLineEndings(""), StringComparison.Ordinal);

        var (raw, _, rawError) = await CliRunner.RunAsync("predict", "datasets/train.csv", "--experiment", "exp-001");
        Assert.True(raw == 0, rawError);
    }

    [Fact]
    public async Task A_model_that_scales_nothing_reads_the_prepared_file_it_was_trained_on()
    {
        Yaml("regression", Normalize);
        var (made, _, madeError) = await CliRunner.RunAsync("prep", "run", "-i", "datasets/train.csv", "-o", "datasets/prepared.csv");
        Assert.True(made == 0, madeError);

        Yaml("regression", "");
        var (trained, _, trainError) = await CliRunner.RunAsync("train", "datasets/prepared.csv", "--time", "10", "--max-trials", "10");
        Assert.True(trained == 0, trainError);
        var (scored, _, scoreError) = await CliRunner.RunAsync("predict", "datasets/prepared.csv", "--experiment", "exp-001");
        Assert.True(scored == 0, scoreError);
    }
}
