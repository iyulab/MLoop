using System.Globalization;
using System.Text;
using System.Text.Json;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>train --input-contract</c> and <c>predict --input-contract</c>: the contract is kept with the experiment, listed with
/// it, and a prediction naming another one is refused — one naming none against a model with one is answered and said.
/// </summary>
[Collection("FileSystem")]
public sealed class InputContractCliTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-contract-" + Guid.NewGuid().ToString("N"));

    public InputContractCliTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private static string Table(int rows, bool label = true)
    {
        var csv = new StringBuilder(label ? "x1,x2,y\n" : "x1,x2\n");
        var rng = new Random(5);
        for (var i = 0; i < rows; i++)
        {
            var (x1, x2) = (rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1);
            csv.Append(CultureInfo.InvariantCulture, $"{x1:F4},{x2:F4}");
            if (label)
                csv.Append(CultureInfo.InvariantCulture, $",{3 * x1 - x2 + (rng.NextDouble() - 0.5) * 0.2:F4}");
            csv.Append('\n');
        }
        return csv.ToString();
    }

    private async Task UseProjectAsync()
    {
        var (initExit, initOutput, _) = await CliRunner.RunAsync("init", "p", "--task", "regression");
        Assert.True(initExit == 0, initOutput);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(200));
        await File.WriteAllTextAsync("datasets/predict.csv", Table(5, label: false));
    }

    [Fact]
    public async Task The_contract_travels_from_training_to_every_prediction()
    {
        await UseProjectAsync();

        var (trainExit, trainOutput, _) = await CliRunner.RunAsync(
            "train", "datasets/train.csv", "--label", "y", "--max-trials", "3", "--time", "30", "--input-contract", " prep-v1 ");
        Assert.True(trainExit == 0, trainOutput);

        // Kept with the experiment, trimmed, and listed with it.
        using (var config = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine("models", "default", "staging", "exp-001", "config.json"))))
            Assert.Equal("prep-v1", config.RootElement.GetProperty("inputContract").GetString());
        var (listExit, listOutput, _) = await CliRunner.RunAsync("list", "--json");
        Assert.True(listExit == 0, listOutput);
        Assert.Contains("\"inputContract\":\"prep-v1\"", listOutput.Replace(" ", ""), StringComparison.Ordinal);

        // The same contract: answered, nothing said.
        var (sameExit, sameOutput, _) = await CliRunner.RunAsync("predict", "datasets/predict.csv", "--json", "--input-contract", "prep-v1");
        Assert.True(sameExit == 0, sameOutput);
        using (var same = JsonDocument.Parse(sameOutput))
        {
            Assert.Equal(5, same.RootElement.GetProperty("count").GetInt32());
            Assert.False(same.RootElement.TryGetProperty("inputContractUnchecked", out _));
        }

        // Another contract: refused, naming both, before a row is scored.
        var (otherExit, otherOutput, otherError) = await CliRunner.RunAsync("predict", "datasets/predict.csv", "--json", "--input-contract", "prep-v2");
        Assert.Equal(1, otherExit);
        Assert.Contains("'prep-v2'", otherOutput + otherError, StringComparison.Ordinal);
        Assert.Contains("'prep-v1'", otherOutput + otherError, StringComparison.Ordinal);

        // None named against a model with one: answered, and the answer says it was not checked.
        var (noneExit, noneOutput, _) = await CliRunner.RunAsync("predict", "datasets/predict.csv", "--json");
        Assert.True(noneExit == 0, noneOutput);
        using var none = JsonDocument.Parse(noneOutput);
        var notChecked = none.RootElement.GetProperty("inputContractUnchecked");
        Assert.Equal("prep-v1", notChecked.GetProperty("trained").GetString());
        Assert.False(notChecked.TryGetProperty("requested", out _));
        Assert.Contains(none.RootElement.GetProperty("warnings").EnumerateArray(),
            w => w.GetString()!.Contains("Input contract not checked", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("train", "datasets/train.csv", "--label", "y", "--time", "5")]
    [InlineData("predict", "datasets/predict.csv")]
    public async Task An_empty_contract_is_refused_before_anything_runs(params string[] command)
    {
        await UseProjectAsync();

        var (exit, output, error) = await CliRunner.RunAsync([.. command, "--input-contract", "   "]);

        Assert.Equal(1, exit);
        Assert.Contains("--input-contract", output + error, StringComparison.Ordinal);
        Assert.False(Directory.Exists(Path.Combine("models", "default", "staging", "exp-001")));
    }
}
