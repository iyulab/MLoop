using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Embedding;
using MLoop.Core.Export;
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
            Assert.Equal(Path.GetFullPath(picture), row.GetProperty("imagePath").GetString());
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

    /// <summary>Trains a second model on pictures of which every class folder but one holds the wrong colour, kept in staging as exp-002.</summary>
    private static async Task TrainWorseAsync()
    {
        foreach (var (colour, c) in Classes.Select((colour, c) => (colour, c)))
            for (var i = 0; i < 12; i++)
                WriteImage(Path.Combine("datasets", "mislabeled", colour, $"{colour}{i:00}.png"), Classes[c == 0 ? 0 : 3 - c], 2000 + c * 1000 + i);
        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/mislabeled", "--task", "image-classification", "--encoder", "tiny", "--no-promote");
        Assert.True(exit == 0, output + Environment.NewLine + error);
    }

    [Fact]
    public async Task Two_models_are_compared_picture_by_picture_on_one_folder()
    {
        var modelPath = await TrainAsync();
        await TrainWorseAsync();
        WriteFolder("fresh", perClass: 15, seed: 700);
        var pictures = Directory.GetFiles("fresh", "*.png", SearchOption.AllDirectories);
        double WrongShare(string model)
        {
            var answers = ByHand(model, pictures);
            return pictures.Count(p => answers[Path.GetFullPath(p)].Label != Path.GetFileName(Path.GetDirectoryName(p))) / (double)pictures.Length;
        }

        var paired = (await JsonAsync("evaluate", "exp-002", "fresh", "--against", "exp-001")).GetProperty("comparison").GetProperty("paired");

        Assert.Equal("error_rate", paired.GetProperty("measure").GetString());
        Assert.Equal(pictures.Length, paired.GetProperty("rows").GetInt32());
        Assert.Equal(WrongShare(modelPath.Replace("exp-001", "exp-002", StringComparison.Ordinal)), paired.GetProperty("candidate").GetDouble(), 9);
        Assert.Equal(WrongShare(modelPath), paired.GetProperty("baseline").GetDouble(), 9);
        Assert.Equal("BaselineBetter", paired.GetProperty("verdict").GetString());
    }

    [Fact]
    public async Task A_picture_of_a_class_a_model_was_never_taught_is_one_it_gets_wrong()
    {
        await TrainAsync();
        WriteFolder(Path.Combine("datasets", "two"), perClass: 12, seed: 1);
        Directory.Delete(Path.Combine("datasets", "two", "red"), recursive: true);
        var (exit, output, error) = await CliRunner.RunAsync("train", "datasets/two", "--task", "image-classification", "--encoder", "tiny", "--no-promote");
        Assert.True(exit == 0, output + Environment.NewLine + error);
        WriteFolder("fresh", perClass: 15, seed: 700);

        var paired = (await JsonAsync("evaluate", "exp-001", "fresh", "--against", "exp-002")).GetProperty("comparison").GetProperty("paired");

        Assert.Equal(45, paired.GetProperty("rows").GetInt32());
        Assert.True(paired.GetProperty("baseline").GetDouble() >= 15 / 45.0, "the fifteen red pictures count against the model without a red class");
        Assert.Equal("CandidateBetter", paired.GetProperty("verdict").GetString());
    }

    [Fact]
    public async Task A_gate_that_asks_for_better_than_production_judges_pictures()
    {
        await TrainAsync();
        await TrainWorseAsync();
        WriteFolder("fresh", perClass: 15, seed: 700);
        var yaml = File.ReadAllText("mloop.yaml");
        var task = yaml.IndexOf("task: image-classification", StringComparison.Ordinal);
        var indent = new string(' ', task - yaml.LastIndexOf('\n', task) - 1);
        File.WriteAllText("mloop.yaml", yaml.Insert(yaml.IndexOf('\n', task) + 1,
            $"{indent}gate:\n{indent}  data: fresh\n{indent}  better_than_production: true\n"));

        var (exit, output, error) = await CliRunner.RunAsync("promote", "exp-002");

        Assert.NotEqual(0, exit);
        Assert.DoesNotContain("cannot be compared", output + error, StringComparison.Ordinal);
        Assert.Contains("error_rate", output + error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Evaluate_says_how_many_pictures_are_of_a_class_the_model_was_never_taught()
    {
        await TrainAsync();
        WriteFolder("fresh", perClass: 5, seed: 700);
        Assert.Equal(JsonValueKind.Null, (await JsonAsync("evaluate", "exp-001", "fresh")).GetProperty("warnings").ValueKind);
        Directory.Move(Path.Combine("fresh", "red"), Path.Combine("fresh", "crimson"));

        var warnings = (await JsonAsync("evaluate", "exp-001", "fresh")).GetProperty("warnings").EnumerateArray().Select(w => w.GetString()!);

        Assert.Contains(warnings, w => w.StartsWith("5 row(s) are of a class the model was not trained on ('crimson' 5).", StringComparison.Ordinal));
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

    private static OnnxManifest Manifest(string experiment = "exp-001") => OnnxManifest.FromJson(
        File.ReadAllText(Path.Combine("models", "default", "staging", experiment, ExperimentLayout.OnnxManifestFileName)));

    private static string Graph(string experiment = "exp-001") =>
        Path.Combine("models", "default", "staging", experiment, ExperimentLayout.OnnxModelFileName);

    [Fact]
    public async Task Export_writes_the_head_and_names_the_encoder_and_the_graph_answers_pictures_as_predict_does()
    {
        await TrainAsync();

        var exported = await JsonAsync("export", "onnx", "exp-001", "--verify");

        // A head, said to be one: a reader that knows only version 1 must not take the graph for the whole model.
        Assert.Equal(2, exported.GetProperty("manifestVersion").GetInt32());
        var manifest = Manifest();
        Assert.Equal(2, manifest.ManifestVersion);
        Assert.Equal(("tiny", Tiny.Dimension, "first-token", "l2"),
            (manifest.Encoder!.Id, manifest.Encoder.Dimension, manifest.Encoder.Pooling, manifest.Encoder.Normalization));
        Assert.Equal(EncoderIdentity.Of(Tiny).Preprocessor, manifest.Encoder.Preprocessing.Revision);
        Assert.Equal((Tiny.Preprocessing!.ShortestEdge, Tiny.Preprocessing.CropSize), (manifest.Encoder.Preprocessing.ShortestEdge, manifest.Encoder.Preprocessing.CropSize));
        Assert.Equal(new EncoderStore().Find("tiny")!.Definition.Sha256, manifest.Encoder.Sha256);
        Assert.Null(manifest.Encoder.Url);   // added from a file: nothing to download it from
        Assert.Equal(Classes, manifest.Label.Classes!.Order(StringComparer.Ordinal));
        var input = Assert.Single(manifest.Inputs);
        Assert.Equal((OnnxLinearHead.InputName, "float32", Tiny.Dimension), (input.Name, input.ElementType, input.Width));
        Assert.Equal(["ImagePath"], input.SourceColumns);

        // Compared from pictures, every one the model trained on.
        Assert.True(manifest.Verification!.Passed, manifest.ToJson());
        Assert.Equal(36, manifest.Verification.Rows);
        Assert.Equal(OnnxVerification.FromPictures, manifest.Verification.Covers);

        // And on pictures it has not seen, the path the manifest describes — encoder, then this graph — gives predict's answer.
        WriteFolder("fresh", perClass: 4, seed: 500);
        var pictures = Directory.GetFiles("fresh", "*.png", SearchOption.AllDirectories).Order(StringComparer.Ordinal).ToList();
        File.WriteAllText("fresh.csv", "ImagePath\n" + string.Concat(pictures.Select(p => Path.GetFullPath(p) + "\n")));
        var predictions = (await JsonAsync("predict", "fresh.csv")).GetProperty("predictions").EnumerateArray().ToList();
        using var pool = new EmbedderPool(new EncoderStore());
        var (embedded, refusal) = pool.Embed("tiny", [.. pictures.Select(File.ReadAllBytes)]);
        Assert.True(embedded is not null, refusal);
        var scores = OnnxVerification.RunHead(Graph(), embedded!.Vectors);
        var classes = manifest.Label.Classes!;
        foreach (var (row, score) in predictions.Zip(scores))
        {
            Assert.Equal(row.GetProperty("predictedLabel").GetString(), classes[Array.IndexOf(score, score.Max())]);
            for (var c = 0; c < classes.Count; c++)
                Assert.Equal(row.GetProperty("probabilities").GetProperty(classes[c]).GetDouble(), score[c], tolerance: 1e-5);
        }
    }

    [Fact]
    public async Task The_exported_graph_uses_the_default_operator_set_and_float_tensors_only()
    {
        await TrainAsync();
        await JsonAsync("export", "onnx", "exp-001");

        var model = ProtoFields.Of(File.ReadAllBytes(Graph()));
        // opset_import (8): one entry, of the default domain (a domain, field 1, is absent or empty).
        var opset = ProtoFields.Of(Assert.Single(model, f => f.Number == 8).Bytes);
        Assert.DoesNotContain(opset, f => f.Number == 1 && f.Bytes.Length > 0);
        Assert.Equal(OnnxLinearHead.OperatorSetVersion, (int)Assert.Single(opset, f => f.Number == 2).Value);

        var graph = ProtoFields.Of(Assert.Single(model, f => f.Number == 7).Bytes);
        var nodes = graph.Where(f => f.Number == 1).Select(f => ProtoFields.Of(f.Bytes)).ToList();
        Assert.Equal(["Mul", "MatMul", "Add", "Softmax"], nodes.Select(n => n.Single(f => f.Number == 4).Text));
        Assert.All(nodes, n => Assert.DoesNotContain(n, f => f.Number == 7 && f.Bytes.Length > 0));   // no operator of another domain
        // Every tensor the graph holds, reads or writes is float32 (1); a string tensor would be 8.
        var initializers = graph.Where(f => f.Number == 5).Select(f => ProtoFields.Of(f.Bytes)).ToList();
        Assert.Equal(3, initializers.Count);
        Assert.All(initializers, t => Assert.Equal(1, (int)t.Single(f => f.Number == 2).Value));
        foreach (var value in graph.Where(f => f.Number is 11 or 12))
        {
            var type = ProtoFields.Of(ProtoFields.Of(value.Bytes).Single(f => f.Number == 2).Bytes);
            var tensor = ProtoFields.Of(type.Single(f => f.Number == 1).Bytes);
            Assert.Equal(1, (int)tensor.Single(f => f.Number == 1).Value);
        }
    }

    [Fact]
    public async Task The_manifest_carries_rule_made_pictures_with_what_each_step_gives_for_them()
    {
        await TrainAsync();
        await JsonAsync("export", "onnx", "exp-001");

        var samples = Manifest().Encoder!.Conformance!;
        Assert.Equal(OnnxConformancePictures.All.Select(p => p.Name), samples.Select(s => s.Name));
        using var pool = new EmbedderPool(new EncoderStore());
        foreach (var (sample, picture) in samples.Zip(OnnxConformancePictures.All))
        {
            // The rule, followed: the bytes the hash is of are the ones a PNG of the picture decodes to.
            var rgb = picture.Rgb();
            Assert.Equal(sample.RgbSha256, Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(rgb)));
            using var decoded = SKBitmap.Decode(picture.Png());
            Assert.Equal((picture.Width, picture.Height), (decoded.Width, decoded.Height));
            for (var i = 0; i < 50; i++)
            {
                var (x, y) = (i * 37 % picture.Width, i * 53 % picture.Height);
                var colour = decoded.GetPixel(x, y);
                Assert.Equal(picture.At(x, y), (colour.Red, colour.Green, colour.Blue));
            }

            // The cropped pixels are the ones the encoder's input is made of: scaled as the manifest says, they are that input.
            var cropped = ImagePreprocessor.CroppedPixels(picture.Png(), Tiny.Preprocessing!);
            Assert.Equal(sample.CroppedRgbSha256, Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(cropped)));
            var tensor = ImagePreprocessor.ToTensor(picture.Png(), Tiny.Preprocessing!);
            var crop = Tiny.Preprocessing!.CropSize;
            for (var c = 0; c < 3; c++)
                for (var at = 0; at < crop * crop; at++)
                    Assert.Equal((cropped[at * 3 + c] / 255f - Tiny.Preprocessing.Mean[c]) / Tiny.Preprocessing.Std[c], tensor[c * crop * crop + at], tolerance: 1e-5f);

            var (embedded, refusal) = pool.Embed("tiny", [picture.Png()]);
            Assert.True(embedded is not null, refusal);
            // Float results of a runtime: the same to the last places, not bit for bit (two runs of one encoder differ by 1e-7).
            Assert.Equal(embedded!.Vectors[0].Length, sample.Embedding.Count);
            Assert.All(embedded.Vectors[0].Zip(sample.Embedding), pair => Assert.Equal(pair.First, pair.Second, tolerance: 1e-5f));
            var score = OnnxVerification.RunHead(Graph(), [embedded.Vectors[0]])[0];
            Assert.Equal(score.Length, sample.Score!.Count);
            Assert.All(score.Zip(sample.Score), pair => Assert.Equal(pair.First, pair.Second, tolerance: 1e-5f));
        }
    }

    [Fact]
    public async Task Export_of_an_image_classifier_without_an_encoder_record_is_refused_with_the_way_that_exports()
    {
        var modelPath = await TrainAsync();
        // What a TensorFlow-trained classifier looks like to the export: no encoder beside the model.
        File.Delete(ImageEncoding.PathBeside(modelPath));

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001");

        Assert.NotEqual(0, exit);
        Assert.Contains("trained through an image encoder exports", output + error, StringComparison.Ordinal);
        Assert.False(File.Exists(Graph()));
    }

    [Fact]
    public async Task Export_with_another_encoder_installed_under_the_id_is_refused_and_writes_nothing()
    {
        await TrainAsync();
        var store = new EncoderStore();
        store.Remove("tiny");
        var other = Path.Combine(_workspace, "other.onnx");
        File.Copy(Path.Combine(Fixtures, "tiny-patch-encoder.onnx"), other, overwrite: true);
        store.Add(Tiny, other);

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001");

        Assert.NotEqual(0, exit);
        Assert.Contains("weights", output + error, StringComparison.Ordinal);
        Assert.False(File.Exists(Graph()));
    }

    [Fact]
    public async Task Verify_names_the_folder_it_needs_when_the_pictures_are_gone()
    {
        await TrainAsync();
        Directory.Delete(Path.Combine("datasets", "images"), recursive: true);

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001", "--verify");

        Assert.NotEqual(0, exit);
        Assert.Contains("--data <folder>", output + error, StringComparison.Ordinal);
        Assert.False(File.Exists(Graph()));
    }

    [Fact]
    public async Task Verify_names_a_file_that_is_not_a_picture_and_leaves_no_graph()
    {
        await TrainAsync();
        File.WriteAllText(Path.Combine("datasets", "images", "red", "broken.png"), "not a picture");

        var (exit, output, error) = await CliRunner.RunAsync("export", "onnx", "exp-001", "--verify");

        Assert.NotEqual(0, exit);
        Assert.Contains("broken.png", output + error, StringComparison.Ordinal);
        Assert.False(File.Exists(Graph()));
    }

    /// <summary>The fields of a protocol-buffer message, read without a schema: enough to see what an ONNX file declares.</summary>
    private sealed record ProtoFields(int Number, ulong Value, byte[] Bytes)
    {
        public string Text => System.Text.Encoding.UTF8.GetString(Bytes);

        public static List<ProtoFields> Of(byte[] message)
        {
            var fields = new List<ProtoFields>();
            var at = 0;
            ulong Varint()
            {
                ulong value = 0;
                for (var shift = 0; ; shift += 7)
                {
                    var b = message[at++];
                    value |= (ulong)(b & 0x7F) << shift;
                    if (b < 0x80)
                        return value;
                }
            }
            while (at < message.Length)
            {
                var key = Varint();
                var (number, wire) = ((int)(key >> 3), (int)(key & 7));
                switch (wire)
                {
                    case 0:
                        fields.Add(new ProtoFields(number, Varint(), []));
                        break;
                    case 2:
                        var length = (int)Varint();
                        fields.Add(new ProtoFields(number, 0, message[at..(at + length)]));
                        at += length;
                        break;
                    default:
                        throw new InvalidDataException($"Wire type {wire} is not one an exported head uses.");
                }
            }
            return fields;
        }
    }
}
