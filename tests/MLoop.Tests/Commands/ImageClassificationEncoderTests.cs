using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Embedding;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using SkiaSharp;

namespace MLoop.Tests.Commands;

/// <summary>
/// An image classifier trained through an encoder (<c>--encoder</c>), end to end through the command tree, starting from pictures:
/// the model is the encoder's vectors read by a linear head, the encoder's identity lives beside it, and every path that scores
/// pictures — predict, evaluate — answers each picture exactly as embedding it by hand and running the head does. None of it
/// needs the TensorFlow runtime the default image classifier trains with.
/// </summary>
[Collection("FileSystem")]
public sealed class ImageClassificationEncoderTests : IDisposable
{
    private static readonly string Fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures", "embedding");
    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string? _previousRoot = Environment.GetEnvironmentVariable(EncoderStore.RootVariable);
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-imgcls-enc-" + Guid.NewGuid().ToString("N"));

    private static readonly EncoderDefinition Tiny = new(
        "tiny", "1", Dimension: 4, ImagePreprocessing.ImageNet(shortestEdge: 8, cropSize: 6),
        InputName: "pixel_values", OutputName: "last_hidden_state", EncoderPooling.FirstToken);

    private static readonly string[] Classes = ["blue", "green", "red"];

    public ImageClassificationEncoderTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
        Environment.SetEnvironmentVariable(EncoderStore.RootVariable, Path.Combine(_workspace, "encoders"));
        new EncoderStore().Add(Tiny, Path.Combine(Fixtures, "tiny-encoder.onnx"));
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable(EncoderStore.RootVariable, _previousRoot);
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    /// <summary>A 12 × 12 picture mostly of one colour channel, varied by <paramref name="seed"/>.</summary>
    private static void WriteImage(string path, string colour, int seed)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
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
        File.WriteAllBytes(path, data.ToArray());
    }

    private static void WriteFolder(string folder, int perClass, int seed)
    {
        foreach (var (colour, c) in Classes.Select((colour, c) => (colour, c)))
            for (var i = 0; i < perClass; i++)
                WriteImage(Path.Combine(folder, colour, $"{colour}{i:00}.png"), colour, seed + c * 1000 + i);
    }

    private async Task<string> TrainAsync()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "image-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        WriteFolder(Path.Combine("datasets", "images"), perClass: 12, seed: 1);
        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/images", "--task", "image-classification", "--encoder", "tiny");
        Assert.True(exit == 0, output + Environment.NewLine + error);
        return Path.Combine("models", "default", "staging", "exp-001", ExperimentLayout.ModelFileName);
    }

    private static async Task<JsonElement> JsonAsync(params string[] args)
    {
        var (exit, output, error) = await CliRunner.RunAsync([.. args, "--json"]);
        Assert.True(exit == 0, output + Environment.NewLine + error);
        return JsonDocument.Parse(output).RootElement.Clone();
    }

    /// <summary>Each picture's answer as the encoder and the saved head give it by hand: its vector from the pool, then the model file.</summary>
    private static Dictionary<string, (string Label, Dictionary<string, float> Probabilities)> ByHand(string modelPath, IReadOnlyList<string> pictures)
    {
        using var pool = new EmbedderPool(new EncoderStore());
        var vectors = new List<float[]>();
        foreach (var batch in pictures.Chunk(EmbedderPool.MaxImages))
        {
            var (result, refusal) = pool.Embed("tiny", [.. batch.Select(File.ReadAllBytes)]);
            Assert.True(result is not null, refusal);
            vectors.AddRange(result!.Vectors);
        }

        var ml = new MLContext(seed: 0);
        var head = ml.Model.Load(modelPath, out _);
        var definition = SchemaDefinition.Create(typeof(Row));
        var vector = definition.Single(c => c.MemberName == nameof(Row.Vector));
        (vector.ColumnName, vector.ColumnType) = (ImageEncoding.VectorColumnOf("ImagePath"), new VectorDataViewType(NumberDataViewType.Single, Tiny.Dimension));
        var view = ml.Data.LoadFromEnumerable(vectors.Select(v => new Row { Vector = v, Label = "" }), definition);
        var scored = head.Transform(view);

        var scores = scored.GetColumn<VBuffer<float>>("Score").Select(s => s.DenseValues().ToArray()).ToList();
        var names = MulticlassScoreVocabulary.Of(scored.Schema["Score"], scores[0].Length)!;
        var labels = scored.GetColumn<ReadOnlyMemory<char>>("PredictedLabel").Select(l => l.ToString()).ToList();
        return pictures.Select((p, i) => (p, i)).ToDictionary(
            x => Path.GetFullPath(x.p),
            x => (labels[x.i], names.Select((n, k) => (n, k)).ToDictionary(nk => nk.n, nk => scores[x.i][nk.k])));
    }

    private sealed class Row
    {
        public float[] Vector { get; set; } = [];

        public string Label { get; set; } = "";
    }

    [Fact]
    public async Task Training_keeps_the_encoder_beside_the_model_and_promotion_carries_it()
    {
        var modelPath = await TrainAsync();

        var record = ImageEncoding.ReadBeside(modelPath);
        Assert.NotNull(record);
        Assert.Equal(("tiny", Tiny.Dimension), (record!.Encoder.Id, record.Encoder.Dimension));
        Assert.True(File.Exists(Path.Combine("models", "default", "production", ExperimentLayout.ImageEncoderFileName)),
            "the first model is promoted with its encoder record");
    }

    [Fact]
    public async Task Predict_answers_each_picture_as_the_encoder_and_the_head_do_by_hand()
    {
        var modelPath = await TrainAsync();
        WriteFolder("fresh", perClass: 4, seed: 500);
        var pictures = Directory.GetFiles("fresh", "*.png", SearchOption.AllDirectories).Order(StringComparer.Ordinal).ToList();
        var expected = ByHand(modelPath, pictures);

        // A table that lists the pictures, so the answers come back in a known order.
        File.WriteAllText("fresh.csv", "ImagePath\n" + string.Concat(pictures.Select(p => Path.GetFullPath(p) + "\n")));

        var predictions = (await JsonAsync("predict", "fresh.csv")).GetProperty("predictions").EnumerateArray().ToList();

        Assert.Equal(pictures.Count, predictions.Count);
        foreach (var (row, picture) in predictions.Zip(pictures))
        {
            var (label, probabilities) = expected[Path.GetFullPath(picture)];
            Assert.Equal(label, row.GetProperty("predictedLabel").GetString());
            foreach (var (name, p) in probabilities)
                Assert.Equal(p, row.GetProperty("probabilities").GetProperty(name).GetDouble(), 5);
        }
        // the pictures are told apart, not all given one class
        Assert.True(predictions.Select(r => r.GetProperty("predictedLabel").GetString()).Distinct().Count() > 1);
    }

    [Fact]
    public async Task Evaluate_scores_a_folder_by_the_answers_the_encoder_and_the_head_give_by_hand()
    {
        var modelPath = await TrainAsync();
        WriteFolder("fresh", perClass: 5, seed: 700);
        var pictures = Directory.GetFiles("fresh", "*.png", SearchOption.AllDirectories).ToList();
        var expected = ByHand(modelPath, pictures);
        var right = pictures.Count(p => expected[Path.GetFullPath(p)].Label == Path.GetFileName(Path.GetDirectoryName(p)));

        var metrics = (await JsonAsync("evaluate", "exp-001", "fresh")).GetProperty("testMetrics");

        Assert.Equal((double)right / pictures.Count, metrics.GetProperty("micro_accuracy").GetDouble(), 6);
    }

    [Fact]
    public async Task An_encoder_under_the_model_in_mloop_yaml_trains_the_same_way()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "image-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        WriteFolder(Path.Combine("datasets", "images"), perClass: 8, seed: 1);
        var yaml = File.ReadAllText("mloop.yaml");
        Assert.Contains("task: image-classification", yaml, StringComparison.Ordinal);
        var task = yaml.IndexOf("task: image-classification", StringComparison.Ordinal);
        var indent = task - yaml.LastIndexOf('\n', task) - 1;
        File.WriteAllText("mloop.yaml", yaml.Insert(yaml.IndexOf('\n', task) + 1, new string(' ', indent) + "encoder: tiny\n"));

        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/images");

        Assert.True(exit == 0, output + Environment.NewLine + error);
        Assert.Equal("tiny", ImageEncoding.ReadBeside(Path.Combine("models", "default", "staging", "exp-001", ExperimentLayout.ModelFileName))?.Encoder.Id);
    }

    [Fact]
    public async Task Balance_copies_pictures_of_the_smaller_classes_in_the_training_split()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "p", "--task", "image-classification")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        WriteFolder(Path.Combine("datasets", "images"), perClass: 6, seed: 1);
        for (var i = 6; i < 40; i++)
            WriteImage(Path.Combine("datasets", "images", "red", $"red{i:00}.png"), "red", 3000 + i);

        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/images", "--task", "image-classification", "--encoder", "tiny", "--balance", "2");

        Assert.True(exit == 0, output + Environment.NewLine + error);
        Assert.Contains("Balance (training split)", output, StringComparison.Ordinal);
    }

    [Fact]
    public async Task An_encoder_named_for_a_table_model_is_refused_rather_than_ignored()
    {
        Assert.Equal(0, (await CliRunner.RunAsync("init", "t", "--task", "regression")).ExitCode);
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "t"));
        File.WriteAllText(Path.Combine("datasets", "train.csv"), "x,y\n" + string.Concat(Enumerable.Range(0, 40).Select(i => $"{i},{i * 2}\n")));

        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--encoder", "tiny");

        Assert.NotEqual(0, exit);
        Assert.Contains("image-anomaly and image-classification", output + error, StringComparison.Ordinal);
        Assert.False(Directory.Exists(Path.Combine("models", "default", "staging", "exp-001")), "no experiment is made for a run that cannot start");
    }

    [Fact]
    public async Task A_replaced_encoder_is_refused_rather_than_read()
    {
        await TrainAsync();
        WriteFolder("fresh", perClass: 1, seed: 900);
        var store = new EncoderStore();
        store.Remove("tiny");
        var other = Path.Combine(_workspace, "other.onnx");
        File.Copy(Path.Combine(Fixtures, "tiny-patch-encoder.onnx"), other, overwrite: true);
        store.Add(Tiny, other);

        var (exit, output, error) = await CliRunner.RunAsync("predict", "fresh");

        Assert.NotEqual(0, exit);
        Assert.Contains("tiny", output + error, StringComparison.Ordinal);
        Assert.Contains("weights", output + error, StringComparison.Ordinal);
    }
}
