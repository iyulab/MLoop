using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using MLoop.Core.Embedding;
using MLoop.Core.ImageAnomaly;
using SkiaSharp;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /evaluate</c> for a picture model takes a folder of pictures inside the project, as <c>mloop evaluate</c> does:
/// an image-anomaly model is scored on its normal and anomalous subfolders, and what a folder cannot answer — a weight
/// or slice column, a row-by-row comparison of anomaly scores, a normal class for a table model — is a 400.
/// </summary>
public class PictureFolderEvaluateApiTests : IClassFixture<TestWebApplicationFactory>
{
    private static readonly string Fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures", "embedding");
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    private static readonly EncoderDefinition Tiny = new(
        "tiny", "1", 4, ImagePreprocessing.ImageNet(8, 6), "pixel_values", "last_hidden_state", EncoderPooling.FirstToken, PatchSize: 3);

    private static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

    public PictureFolderEvaluateApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private static byte[] Picture(int seed, bool anomalous)
    {
        using var bitmap = new SKBitmap(12, 12);
        for (var y = 0; y < 12; y++)
            for (var x = 0; x < 12; x++)
                bitmap.SetPixel(x, y, anomalous && x is >= 2 and < 9 && y is >= 3 and < 10
                    ? new SKColor(255, 0, 0)
                    : new SKColor((byte)(100 + x * 6 + seed % 5), (byte)(110 + y * 5 + seed % 3), (byte)(120 + (x + y) * 2)));
        using var data = SKImage.FromBitmap(bitmap).Encode(SKEncodedImageFormat.Png, 100);
        return data.ToArray();
    }

    private static void WritePictures(string folder, int count, bool anomalous, int seed = 0)
    {
        Directory.CreateDirectory(folder);
        for (var i = 0; i < count; i++)
            File.WriteAllBytes(Path.Combine(folder, $"p{i:00}.png"), Picture(seed + i, anomalous));
    }

    /// <summary>An experiment as `mloop train` leaves it: its record and a model file — for image anomaly, the bank beside it.</summary>
    private string SeedExperiment(string modelName, string task)
    {
        var stagingDir = Path.Combine(_factory.TestProjectRoot, "models", modelName, "staging", "exp-001");
        Directory.CreateDirectory(stagingDir);
        var modelPath = Path.Combine(stagingDir, "model.zip");
        File.WriteAllBytes(modelPath, []);
        if (task == "image-anomaly")
        {
            new EncoderStore(_factory.EncoderRoot).Add(Tiny, Path.Combine(Fixtures, "tiny-patch-encoder.onnx"));
            var normal = Path.Combine(_factory.TestProjectRoot, "train-" + modelName);
            WritePictures(normal, 20, anomalous: false);
            var (artifacts, _) = ImageAnomalyTrainer.Train(normal, "tiny", null, pool: new EmbedderPool(new EncoderStore(_factory.EncoderRoot)));
            artifacts.WriteBeside(modelPath);
        }
        File.WriteAllText(Path.Combine(stagingDir, "config.json"), JsonSerializer.Serialize(new
        {
            dataFile = "datasets/train",
            labelColumn = task == "image-anomaly" ? "" : "Label",
            timeLimitSeconds = 10,
            metric = "auto",
            testSplit = 0.2,
            inputSchema = new { columns = Array.Empty<object>(), capturedAt = DateTime.UtcNow },
        }, Json));
        File.WriteAllText(Path.Combine(stagingDir, "metadata.json"), JsonSerializer.Serialize(new
        {
            modelName,
            experimentId = "exp-001",
            timestamp = DateTime.UtcNow,
            status = "Completed",
            task,
            result = new { bestTrainer = "x", trainingTimeSeconds = 1.0 },
        }, Json));
        File.WriteAllText(Path.Combine(stagingDir, "metrics.json"), "{}");
        return modelName;
    }

    [Fact]
    public async Task AnImageAnomalyModel_IsScoredOnTheFolder_ItsNormalAndAnomalousSubfolders()
    {
        var name = SeedExperiment("anomaly-eval", "image-anomaly");
        var folder = Path.Combine(_factory.TestProjectRoot, "datasets", "anomaly-eval-test");
        WritePictures(Path.Combine(folder, "good"), 6, anomalous: false, seed: 40);
        WritePictures(Path.Combine(folder, "scratch"), 6, anomalous: true, seed: 50);

        var response = await _client.PostAsJsonAsync("/evaluate",
            new { name, experimentId = "exp-001", testDataPath = "datasets/anomaly-eval-test" });

        var body = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        using var doc = JsonDocument.Parse(body);
        var root = doc.RootElement;
        Assert.Equal("image-anomaly", root.GetProperty("task").GetString());
        Assert.Equal(["good"], root.GetProperty("normalClasses").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal(["scratch"], root.GetProperty("anomalyClasses").EnumerateArray().Select(e => e.GetString()));
        Assert.True(root.GetProperty("metrics").GetProperty("auroc").GetDouble() > 0.9, body);
    }

    [Fact]
    public async Task AnImageAnomalyFolder_WithoutANormalSubfolder_IsA400_NamingWhatItHas()
    {
        var name = SeedExperiment("anomaly-shape", "image-anomaly");
        WritePictures(Path.Combine(_factory.TestProjectRoot, "datasets", "anomaly-shape-test", "scratch"), 3, anomalous: true);

        var response = await _client.PostAsJsonAsync("/evaluate",
            new { name, experimentId = "exp-001", testDataPath = "datasets/anomaly-shape-test" });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        Assert.Contains("1 subfolder(s): scratch", text);
    }

    [Fact]
    public async Task TheNormalClass_NamesTheNormalSubfolder()
    {
        var name = SeedExperiment("anomaly-named", "image-anomaly");
        var folder = Path.Combine(_factory.TestProjectRoot, "datasets", "anomaly-named-test");
        WritePictures(Path.Combine(folder, "pass"), 4, anomalous: false, seed: 60);
        WritePictures(Path.Combine(folder, "fail"), 4, anomalous: true, seed: 70);

        var response = await _client.PostAsJsonAsync("/evaluate",
            new { name, experimentId = "exp-001", testDataPath = "datasets/anomaly-named-test", normalClass = "pass" });

        var body = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        using var doc = JsonDocument.Parse(body);
        Assert.Equal(["pass"], doc.RootElement.GetProperty("normalClasses").EnumerateArray().Select(e => e.GetString()));
    }

    [Theory]
    [InlineData("image-classification", "weight", "w", "weight names a column")]
    [InlineData("image-classification", "sliceBy", "s", "sliceBy names a column")]
    [InlineData("object-detection", "weight", "w", "weight names a column")]
    [InlineData("image-anomaly", "against", "production", "scored on the folder as a whole")]
    public async Task WhatAFolderCannotAnswer_IsA400(string task, string field, string value, string expected)
    {
        // Model names are lower case (the server looks for the folder by the lower-case name — on a case-sensitive file system too).
        var name = SeedExperiment($"refuse-{task}-{field.ToLowerInvariant()}", task == "image-anomaly" ? "image-anomaly" : task);
        WritePictures(Path.Combine(_factory.TestProjectRoot, "datasets", $"{name}-test", "a"), 2, anomalous: false);
        var body = new Dictionary<string, string> { ["name"] = name, ["experimentId"] = "exp-001", ["testDataPath"] = $"datasets/{name}-test", [field] = value };

        var response = await _client.PostAsJsonAsync("/evaluate", body);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains(expected, await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task APictureModelsMissingFolder_IsA400_SayingAFolderIsWanted()
    {
        var name = SeedExperiment("folder-missing", "image-classification");

        var response = await _client.PostAsJsonAsync("/evaluate",
            new { name, experimentId = "exp-001", testDataPath = "datasets/no-such-folder" });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        Assert.Contains("Test folder not found: datasets/no-such-folder", text);
        Assert.Contains("POST /datasets", text);
    }

    [Fact]
    public async Task ANormalClass_ForATableModel_IsA400()
    {
        var name = SeedExperiment("table-normal-class", "binary-classification");
        File.WriteAllText(Path.Combine(_factory.TestProjectRoot, "datasets", "table-normal-class.csv"), "a,Label\n1,yes\n");

        var response = await _client.PostAsJsonAsync("/evaluate",
            new { name, experimentId = "exp-001", testDataPath = "datasets/table-normal-class.csv", normalClass = "good" });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("normalClass names the normal subfolder", await response.Content.ReadAsStringAsync());
    }
}
