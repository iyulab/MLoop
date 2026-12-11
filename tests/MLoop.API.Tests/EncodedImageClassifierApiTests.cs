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
            for (var k = 0; k < names.Count; k++)
                Assert.Equal(scores[i][k], predictions[i].GetProperty("probabilities").GetProperty(names[k]).GetDouble(), 5);
        }
        Assert.Equal(Classes, labels);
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
}
