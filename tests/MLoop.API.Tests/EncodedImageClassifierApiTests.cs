using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Embedding;
using MLoop.Core.Models;
using SkiaSharp;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /predict</c> for an image classifier trained through an image encoder: pictures sent by content are read through the
/// server's own encoders and answered exactly as embedding them by hand and running the head does; an encoder that is gone is a
/// 409 naming it, as for an image-anomaly model.
/// </summary>
public class EncodedImageClassifierApiTests : IClassFixture<TestWebApplicationFactory>
{
    private static readonly string Fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures", "embedding");
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    private static readonly EncoderDefinition Tiny = new(
        "tiny", "1", 4, ImagePreprocessing.ImageNet(8, 6), "pixel_values", "last_hidden_state", EncoderPooling.FirstToken);

    private static readonly string[] Classes = ["blue", "green", "red"];

    public EncodedImageClassifierApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private static byte[] Picture(string colour, int seed)
    {
        var rng = new Random(seed);
        using var bitmap = new SKBitmap(12, 12);
        for (var y = 0; y < 12; y++)
            for (var x = 0; x < 12; x++)
            {
                byte Strong() => (byte)rng.Next(150, 256);
                byte Weak() => (byte)rng.Next(0, 110);
                bitmap.SetPixel(x, y, colour switch
                {
                    "red" => new SKColor(Strong(), Weak(), Weak()),
                    "green" => new SKColor(Weak(), Strong(), Weak()),
                    _ => new SKColor(Weak(), Weak(), Strong()),
                });
            }
        using var data = SKImage.FromBitmap(bitmap).Encode(SKEncodedImageFormat.Png, 100);
        return data.ToArray();
    }

    private EmbedderPool Pool() => new(new EncoderStore(_factory.EncoderRoot));

    private sealed class Row
    {
        public float[] Vector { get; set; } = [];

        public string Label { get; set; } = "";
    }

    private static IDataView Vectors(MLContext ml, IEnumerable<(float[] Vector, string Label)> rows)
    {
        var definition = SchemaDefinition.Create(typeof(Row));
        var vector = definition.Single(c => c.MemberName == nameof(Row.Vector));
        (vector.ColumnName, vector.ColumnType) = (ImageEncoding.VectorColumnOf("ImagePath"), new VectorDataViewType(NumberDataViewType.Single, Tiny.Dimension));
        return ml.Data.LoadFromEnumerable(rows.Select(r => new Row { Vector = r.Vector, Label = r.Label }), definition);
    }

    /// <summary>
    /// A head over the tiny encoder's vectors of coloured pictures, seeded as production with its encoder beside it — what
    /// <c>mloop train --encoder</c> and promotion leave.
    /// </summary>
    private string SeedProductionModel(string modelName)
    {
        new EncoderStore(_factory.EncoderRoot).Add(Tiny, Path.Combine(Fixtures, "tiny-encoder.onnx"));
        using var pool = Pool();
        var training = Classes.SelectMany((colour, c) => Enumerable.Range(0, 10).Select(i => (Picture(colour, c * 100 + i), colour))).ToList();
        var (embedded, refusal) = pool.Embed("tiny", [.. training.Select(t => t.Item1)]);
        Assert.True(embedded is not null, refusal);

        var ml = new MLContext(seed: 0);
        var data = Vectors(ml, training.Select((t, i) => (embedded!.Vectors[i], t.colour)));
        var head = ml.Transforms.Conversion.MapValueToKey("Label", "Label")
            .Append(ml.Transforms.NormalizeMinMax("Features", ImageEncoding.VectorColumnOf("ImagePath")))
            .Append(ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy("Label", "Features"))
            .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"))
            .Fit(data);

        var stagingDir = Path.Combine(_factory.TestProjectRoot, "models", modelName, "staging", "exp-001");
        var productionDir = Path.Combine(_factory.TestProjectRoot, "models", modelName, "production");
        Directory.CreateDirectory(stagingDir);
        Directory.CreateDirectory(productionDir);
        var modelPath = Path.Combine(productionDir, "model.zip");
        ml.Model.Save(head, data.Schema, modelPath);
        new ImageEncoding("ImagePath", EncoderIdentity.Of(new EncoderStore(_factory.EncoderRoot).Find("tiny")!.Definition)).WriteBeside(modelPath);
        // The experiment keeps its model and the record beside it, as training leaves them; production is the promoted copy.
        File.Copy(modelPath, Path.Combine(stagingDir, "model.zip"), overwrite: true);
        File.Copy(ImageEncoding.PathBeside(modelPath), Path.Combine(stagingDir, Path.GetFileName(ImageEncoding.PathBeside(modelPath))), overwrite: true);

        var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
        File.WriteAllText(Path.Combine(stagingDir, "config.json"), JsonSerializer.Serialize(new
        {
            dataFile = "datasets/images",
            labelColumn = "Label",
            timeLimitSeconds = 0,
            metric = "macro_accuracy",
            testSplit = 0.2,
            inputSchema = new
            {
                columns = new[]
                {
                    new { name = "ImagePath", dataType = "Text", purpose = "Feature" },
                    new { name = "Label", dataType = "Categorical", purpose = "Label" },
                },
                capturedAt = DateTime.UtcNow,
            },
        }, json));
        File.WriteAllText(Path.Combine(stagingDir, "metadata.json"), JsonSerializer.Serialize(new
        {
            modelName,
            experimentId = "exp-001",
            timestamp = DateTime.UtcNow,
            status = "Completed",
            task = "image-classification",
            result = new { bestTrainer = "LbfgsMaximumEntropy (image encoder tiny)", trainingTimeSeconds = 1.0 },
        }, json));
        File.WriteAllText(Path.Combine(stagingDir, "metrics.json"), JsonSerializer.Serialize(new Dictionary<string, double> { ["macro_accuracy"] = 1.0 }, json));
        File.WriteAllText(Path.Combine(productionDir, "metadata.json"), JsonSerializer.Serialize(new
        {
            modelName,
            experimentId = "exp-001",
            promotedAt = DateTime.UtcNow,
            metrics = new Dictionary<string, double>(),
            task = "image-classification",
            bestTrainer = "LbfgsMaximumEntropy (image encoder tiny)",
            labelColumn = "Label",
        }, json));
        return modelName;
    }

    [Fact]
    public async Task Pictures_are_answered_as_the_encoder_and_the_head_answer_them_by_hand()
    {
        var name = SeedProductionModel("enc-cls");
        var pictures = Classes.Select((colour, c) => Picture(colour, 5000 + c)).ToList();
        using var pool = Pool();
        var (embedded, _) = pool.Embed("tiny", pictures);
        var ml = new MLContext(seed: 0);
        var head = ml.Model.Load(Path.Combine(_factory.TestProjectRoot, "models", name, "production", "model.zip"), out _);
        var scored = head.Transform(Vectors(ml, embedded!.Vectors.Select(v => (v, ""))));
        var labels = scored.GetColumn<ReadOnlyMemory<char>>("PredictedLabel").Select(l => l.ToString()).ToList();
        var scores = scored.GetColumn<VBuffer<float>>("Score").Select(s => s.DenseValues().ToArray()).ToList();
        var names = MulticlassScoreVocabulary.Of(scored.Schema["Score"], scores[0].Length)!;

        var response = await _client.PostAsJsonAsync($"/predict?name={name}", new { images = pictures.Select(Convert.ToBase64String).ToArray() });

        var body = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        var predictions = JsonDocument.Parse(body).RootElement.GetProperty("predictions").EnumerateArray().ToList();
        Assert.Equal(pictures.Count, predictions.Count);
        for (var i = 0; i < pictures.Count; i++)
        {
            Assert.Equal(labels[i], predictions[i].GetProperty("predictedLabel").GetString());
            Assert.Equal(Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(pictures[i])), predictions[i].GetProperty("imageSha256").GetString());
            for (var k = 0; k < names.Count; k++)
                Assert.Equal(scores[i][k], predictions[i].GetProperty("probabilities").GetProperty(names[k]).GetDouble(), 5);
        }
        Assert.Equal(Classes, labels);
    }

    [Theory]
    [InlineData("&scoreThreshold=0.3", false)]
    [InlineData("", true)]
    public async Task A_box_confidence_is_refused_for_a_model_that_finds_no_boxes(string query, bool inBody)
    {
        var name = SeedProductionModel("enc-cls-threshold");
        var body = new Dictionary<string, object> { ["images"] = new[] { Convert.ToBase64String(Picture("red", 1)) } };
        if (inBody)
            body["scoreThreshold"] = 0.3;

        var response = await _client.PostAsJsonAsync($"/predict?name={name}{query}", body);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("scoreThreshold is for an object-detection model", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
    }

    // A name put beside the pictures was ignored, and the default model answered.
    [Theory]
    [InlineData("name", "'name' belongs in the address, not in the request body: /predict?name=", false)]
    [InlineData("name", "'name' belongs in the address, not in the request body: /predict?name=", true)]
    [InlineData("scoreTreshold", "Unknown field 'scoreTreshold'", false)]
    [InlineData("scoreTreshold", "Unknown field 'scoreTreshold'", true)]
    public async Task A_field_beside_the_pictures_that_is_not_taken_is_refused(string field, string said, bool asForm)
    {
        var name = SeedProductionModel("enc-cls-fields");
        var picture = Picture("red", 1);
        using HttpContent content = asForm
            ? new MultipartFormDataContent { { new ByteArrayContent(picture), "file", "a.png" }, { new StringContent("0.3"), field } }
            : JsonContent.Create(new Dictionary<string, object> { ["images"] = new[] { Convert.ToBase64String(picture) }, [field] = 0.3 });

        var response = await _client.PostAsync($"/predict?name={name}", content);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains(said, JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("error").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task An_encoder_that_is_gone_is_named_rather_than_scored_without()
    {
        var name = SeedProductionModel("enc-cls-gone");
        new EncoderStore(_factory.EncoderRoot).Remove("tiny");

        var response = await _client.PostAsJsonAsync($"/predict?name={name}", new { images = new[] { Convert.ToBase64String(Picture("red", 1)) } });

        Assert.Equal(HttpStatusCode.Conflict, response.StatusCode);
        var text = await response.Content.ReadAsStringAsync();
        Assert.Contains("tiny", text, StringComparison.Ordinal);
        Assert.Contains("not installed", text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task The_head_is_exported_with_the_servers_own_encoder_and_checked_from_pictures()
    {
        var name = SeedProductionModel("enc-cls-export");
        var folder = Path.Combine(_factory.TestProjectRoot, "datasets", "enc-cls-export");
        foreach (var (colour, c) in Classes.Select((colour, c) => (colour, c)))
        {
            Directory.CreateDirectory(Path.Combine(folder, colour));
            for (var i = 0; i < 4; i++)
                File.WriteAllBytes(Path.Combine(folder, colour, $"{colour}{i}.png"), Picture(colour, 7000 + c * 10 + i));
        }

        var response = await _client.PostAsJsonAsync($"/experiments/exp-001/export/onnx?name={name}", new { data = "datasets/enc-cls-export", verify = true });

        var body = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == HttpStatusCode.OK, body);
        var answer = JsonDocument.Parse(body).RootElement;
        Assert.Equal(2, answer.GetProperty("manifestVersion").GetInt32());
        Assert.Equal(12, answer.GetProperty("verification").GetProperty("rows").GetInt32());
        Assert.True(answer.GetProperty("verification").GetProperty("passed").GetBoolean(), body);
        var manifest = MLoop.Core.Export.OnnxManifest.FromJson(await _client.GetStringAsync(answer.GetProperty("manifestUrl").GetString()));
        Assert.Equal("tiny", manifest.Encoder!.Id);
        Assert.Equal(Classes, manifest.Label.Classes!.Order(StringComparer.Ordinal));
        Assert.Equal(2, manifest.Encoder.Conformance!.Count);
    }

    [Fact]
    public async Task An_export_whose_encoder_is_gone_is_a_conflict_naming_it()
    {
        var name = SeedProductionModel("enc-cls-export-gone");
        new EncoderStore(_factory.EncoderRoot).Remove("tiny");

        var response = await _client.PostAsJsonAsync($"/experiments/exp-001/export/onnx?name={name}", new { });

        Assert.Equal(HttpStatusCode.Conflict, response.StatusCode);
        Assert.Contains("tiny", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_picture_folder_outside_the_project_is_refused()
    {
        var name = SeedProductionModel("enc-cls-export-outside");
        var outside = Directory.CreateTempSubdirectory("mloop-outside-").FullName;
        try
        {
            var response = await _client.PostAsJsonAsync($"/experiments/exp-001/export/onnx?name={name}", new { data = outside, verify = true });

            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            Assert.Contains("within the project", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(outside, recursive: true);
        }
    }
}
