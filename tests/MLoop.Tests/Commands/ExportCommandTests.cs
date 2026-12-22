using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Export;
using MLoop.Core.Storage;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>mloop export onnx</c> — the export reads the model's input view the way prediction does, so
/// the manifest names exactly the columns the model reads (a weight column, for one, is not among
/// them), and a model ONNX cannot express is refused with the way out.
/// </summary>
[Collection("FileSystem")]
public sealed class ExportCommandTests : IDisposable
{
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-export-" + Guid.NewGuid().ToString("N"));

    public ExportCommandTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private async Task InitAsync()
    {
        var (exit, output, _) = await CliRunner.RunAsync("init", "p", "--task", "binary-classification");
        Assert.True(exit == 0, output);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
    }

    [Theory]
    [InlineData("noequals", "is not key=value")]
    [InlineData("=value", "is not key=value")]
    public async Task Export_AnAnnotationThatIsNotKeyValue_IsRefusedBeforeAnythingIsRead(string annotation, string expected)
    {
        await InitAsync();

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "--annotation", annotation);

        Assert.Equal(1, exit);
        Assert.Contains(expected, output + error);
    }

    [Fact]
    public async Task Export_Annotations_AreWrittenIntoTheManifestInKeyOrder_AndTheValueMayHoldAnEquals()
    {
        await InitAsync();
        var csv = new StringBuilder("x,z,y\n");
        var rng = new Random(4);
        for (var i = 0; i < 120; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(x + rng.NextDouble() * 0.4 > 0.7 ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "30", "--max-trials", "6");
        Assert.True(trainExit == 0, trainOutput);

        var (exit, output, error) = await CliRunner.RunAsync(
            "export", "onnx", "--json", "--annotation", "prep=v2", "--annotation", "build=a=b");

        Assert.True(exit == 0, output + error);
        using var doc = JsonDocument.Parse(output);
        var manifestText = await File.ReadAllTextAsync(doc.RootElement.GetProperty("manifestPath").GetString()!);
        var manifest = OnnxManifest.FromJson(manifestText);
        Assert.Equal(new[] { "build", "prep" }, manifest.Annotations!.Keys.ToArray());
        Assert.Equal("a=b", manifest.Annotations["build"]);
        Assert.Contains("\"annotations\"", manifestText);
    }

    [Fact]
    public async Task Export_WritesTheGraphAndAManifestOfTheColumnsTheModelReads()
    {
        await InitAsync();
        var csv = new StringBuilder("x,z,w,y\n");
        var rng = new Random(3);
        for (var i = 0; i < 200; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(x > 0.5 ? 3 : 1)},{(x + rng.NextDouble() * 0.4 > 0.7 ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync(
            "train", "datasets/train.csv", "--label", "y", "--weight", "w", "--time", "60", "--max-trials", "10");
        Assert.True(trainExit == 0, trainOutput);

        // No experiment named: the production model.
        var (exit, output, _) = await CliRunner.RunAsync("export", "onnx", "--json");

        Assert.True(exit == 0, output);
        using var doc = JsonDocument.Parse(output);
        var onnxPath = doc.RootElement.GetProperty("onnxPath").GetString()!;
        var manifestPath = doc.RootElement.GetProperty("manifestPath").GetString()!;
        Assert.Equal(ExperimentLayout.OnnxModelFileName, Path.GetFileName(onnxPath));
        Assert.Equal(ExperimentLayout.OnnxManifestFileName, Path.GetFileName(manifestPath));
        Assert.True(new FileInfo(onnxPath).Length > 0);

        var manifest = OnnxManifest.FromJson(await File.ReadAllTextAsync(manifestPath));
        Assert.Equal("exp-001", manifest.ExperimentId);
        Assert.Equal(OnnxManifest.Sha256Of(onnxPath), manifest.OnnxSha256);
        var input = Assert.Single(manifest.Inputs);
        Assert.Equal(["x", "z"], input.SourceColumns); // the weight is not a feature
        Assert.Empty(manifest.UnusedInputs);           // and a binary model needs no label
        Assert.Equal("w", manifest.WeightColumn);
        Assert.Equal(["no", "yes"], manifest.Label.Classes);
        Assert.Contains(manifest.Outputs, o => o.Column == "Probability");
        Assert.NotNull(manifest.Metrics);
        Assert.Null(manifest.Verification); // not asked for

        // --verify either compares the graph with the model or, without ONNX Runtime, refuses and
        // says how to install it — never exports silently unverified.
        var (vExit, vOutput, vError) = await CliRunner.RunAsync("export", "onnx", "--json", "--verify");
        if (vExit == 0)
        {
            var verified = OnnxManifest.FromJson(await File.ReadAllTextAsync(manifestPath));
            Assert.NotNull(verified.Verification);
            Assert.True(verified.Verification!.Passed);
            Assert.True(verified.Verification.Rows > 0);
        }
        else
        {
            Assert.Contains("mloop runtime install onnxruntime", vOutput + vError);
        }
    }

    [Fact]
    public async Task Export_OfACalibratedModelWithAThreshold_StatesTheRuleAndVerifiesItAgainstPredict()
    {
        await InitAsync();
        var csv = new StringBuilder("x,z,y\n");
        var rng = new Random(5);
        for (var i = 0; i < 300; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(x + rng.NextDouble() * 0.6 > 0.8 ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "10");
        Assert.True(trainExit == 0, trainOutput);
        var (calExit, calOutput, _) = await CliRunner.RunAsync("calibrate", "--data", "datasets/train.csv", "--method", "isotonic");
        Assert.True(calExit == 0, calOutput);
        var (thrExit, thrOutput, _) = await CliRunner.RunAsync("threshold", "--precision", "0.8", "--data", "datasets/train.csv");
        Assert.True(thrExit == 0, thrOutput);

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "--json", "--verify");
        if (exit != 0)
        {
            Assert.Contains("mloop runtime install onnxruntime", output + error);
            Assert.Skip("onnxruntime is not installed: the refusal names the install, the graph was not run.");
        }
        using var doc = JsonDocument.Parse(output);
        var manifest = OnnxManifest.FromJson(await File.ReadAllTextAsync(doc.RootElement.GetProperty("manifestPath").GetString()!));

        // The sentence names both layers, in mloop predict's order.
        var decision = manifest.Label.Decision!;
        Assert.Contains("calibration", decision);
        Assert.Contains("decisionThreshold", decision);
        Assert.True(decision.IndexOf("calibration", StringComparison.Ordinal) < decision.IndexOf("decisionThreshold", StringComparison.Ordinal));
        Assert.DoesNotContain("calibrated chance", decision);

        // And the rule, replayed on the graph's outputs, answers as mloop predict does.
        var verification = manifest.Verification!;
        Assert.True(verification.Passed);
        Assert.NotNull(verification.Layered);
        Assert.Equal(0, verification.Layered!.LabelMismatches);
    }

    [Fact]
    public async Task Export_OfAModelWithACategoryColumn_OneHotsItAndExports()
    {
        await InitAsync();
        var csv = new StringBuilder("x,level,y\n");
        var rng = new Random(5);
        string[] levels = ["INFO", "WARN", "ERROR"];
        for (var i = 0; i < 150; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{levels[i % 3]},{(x > 0.5 ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync(
            "train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "10", "--no-promote");
        Assert.True(trainExit == 0, trainOutput);
        Assert.Contains("Categorical column(s): level", trainOutput);

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001", "--json");

        Assert.True(exit == 0, output + error);
        using var doc = JsonDocument.Parse(output);
        var manifest = OnnxManifest.FromJson(await File.ReadAllTextAsync(doc.RootElement.GetProperty("manifestPath").GetString()!));
        var level = Assert.Single(manifest.Inputs, i => i.Name == "level");
        Assert.Equal("string", level.ElementType);
    }

    [Fact]
    public async Task Export_OfAModelWithAFreeTextColumn_IsRefusedAndNamesTheColumn()
    {
        await InitAsync();
        var csv = new StringBuilder("x,note,y\n");
        var rng = new Random(5);
        string[] notes =
        [
            "the disk on the second volume failed during the nightly backup",
            "a user signed in from a new device and was asked to confirm",
            "the cache was refreshed after the configuration changed",
        ];
        for (var i = 0; i < 150; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},\"{notes[i % 3]} {i}\",{(x > 0.5 ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync(
            "train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "10", "--no-promote");
        Assert.True(trainExit == 0, trainOutput);

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001");

        Assert.Equal(1, exit);
        var said = output + error;
        Assert.Contains("'note'", said);
        Assert.Contains("type: categorical", said);
        Assert.False(File.Exists(Path.Combine("models", "default", "staging", "exp-001", ExperimentLayout.OnnxModelFileName)));
    }

    [Fact]
    public async Task Export_OfAPortableModelWithAFreeTextColumn_TakesTheText_AndTheManifestSaysHowTheModelReadIt()
    {
        await InitAsync();
        var csv = new StringBuilder("x,note,y\n");
        var rng = new Random(7);
        // Words drawn at random and a label that is often wrong: the model's answers spread out instead of settling at two values.
        string[] words = ["disk", "volume", "failed", "backup", "finished", "login", "refused", "user", "device", "nightly", "run", "address"];
        for (var i = 0; i < 300; i++)
        {
            var text = string.Join(" ", Enumerable.Range(0, 3 + rng.Next(5)).Select(_ => words[rng.Next(words.Length)]));
            var isBad = (text.Contains("failed") || text.Contains("refused")) != (rng.NextDouble() < 0.25);
            csv.Append(CultureInfo.InvariantCulture, $"{rng.NextDouble():F4},\"{text}\",{(isBad ? "yes" : "no")}\n");
        }
        await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());
        var (trainExit, trainOutput, _) = await CliRunner.RunAsync(
            "train", "datasets/train.csv", "--label", "y", "--time", "60", "--max-trials", "10", "--no-promote", "--portable");
        Assert.True(trainExit == 0, trainOutput);

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001", "--json");

        Assert.True(exit == 0, output + error);
        using var doc = JsonDocument.Parse(output);
        var manifest = OnnxManifest.FromJson(await File.ReadAllTextAsync(doc.RootElement.GetProperty("manifestPath").GetString()!));
        var note = Assert.Single(manifest.Inputs, i => i.Name == "note");
        Assert.Equal("string", note.ElementType);
        Assert.Contains("\"portable\": true", await File.ReadAllTextAsync(Path.Combine("models", "default", "staging", "exp-001", "config.json")));
        Assert.Equal(OnnxTextReading.Mloop, manifest.TextReading);

        // Text with line breaks and padding, as a host would hold it: the graph answers as mloop predict does only after the manifest's rule.
        string[] written = ["  disk volume\r\nfailed nightly run ", "backup finished\nuser\n\ndevice\t", "\u00a0login refused\raddress user", "run\r\n\r\nbackup disk   "];
        var rows = string.Join(",", written.Select(t => JsonSerializer.Serialize(new Dictionary<string, object> { ["x"] = 0.5, ["note"] = t })));
        await File.WriteAllTextAsync("rows.json", $"[{rows}]");
        var (predictExit, predicted, predictError) = await CliRunner.RunAsync("predict", "rows.json", "--experiment", "exp-001", "--json");
        Assert.True(predictExit == 0, predicted + predictError);
        using var answers = JsonDocument.Parse(predicted);
        var served = answers.RootElement.GetProperty("predictions").EnumerateArray().Select(p => p.GetProperty("score").GetDouble()).ToArray();


        float[] GraphProbabilities(IEnumerable<string> texts)
        {
            using var session = new Microsoft.ML.OnnxRuntime.InferenceSession(Path.Combine(Path.GetDirectoryName(doc.RootElement.GetProperty("manifestPath").GetString()!)!, manifest.OnnxFile));
            var list = texts.ToArray();
            var feeds = manifest.Inputs.Select(i => i.ElementType == "string"
                ? Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(i.Name, new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<string>(list, [list.Length, 1]))
                : Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(i.Name, new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(Enumerable.Repeat(0.5f, list.Length).ToArray(), [list.Length, 1]))).ToList();
            using var results = session.Run(feeds);
            // predict answers a binary model with its probability, which the graph carries as Probability.
            var score = manifest.Outputs.Single(o => o.Column == "Probability").Name;
            // Then the manifest's calibration, as its decision rule says: the graph carries the trained model's own probability.
            return [.. results.Single(r => r.Name == score).AsEnumerable<float>().Select(p => (float)(manifest.Calibration?.Map(p) ?? p))];
        }

        var byRule = GraphProbabilities(written.Select(MLoop.Core.Data.LineBreaks.AsRead));
        Assert.All(served.Zip(byRule), p => Assert.Equal(p.First, p.Second, 3));
        // That the graph itself does not hold the rule, and the file's reading is the same rule: OnnxExportTests, PlainCellsTests.
    }

    [Fact]
    public async Task Portable_OnATaskItDoesNotCover_IsRefusedBeforeTraining()
    {
        var (initExit, initOutput, _) = await CliRunner.RunAsync("init", "c", "--task", "clustering");
        Assert.True(initExit == 0, initOutput);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "c"));
        await File.WriteAllTextAsync("datasets/train.csv", "a,b\n1,2\n3,4\n5,6\n");

        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--portable", "--time", "5");   // no search: clustering

        Assert.Equal(1, exit);
        Assert.Contains("portable", output + error);
        Assert.False(Directory.Exists(Path.Combine("models", "default", "staging", "exp-001")));
    }

    [Fact]
    public async Task Export_WithoutAProductionModel_AsksForAnExperiment()
    {
        await InitAsync();

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx");

        Assert.Equal(1, exit);
        Assert.Contains("no production model", output + error);
    }
}
