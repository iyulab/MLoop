using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Embedding;
using MLoop.Core.Export;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

// The export of an image classifier trained through an image encoder: the head as a graph of the default operator set,
// and a manifest that names the encoder and writes down every step between a picture and the head's input.
public sealed partial class OnnxExporter
{
    /// <summary>Pictures a head's verification scores at most: each is run through the encoder twice (the model's own path, and the graph's).</summary>
    public const int MaxVerifiedPictures = 256;

    private async Task<OnnxExportOutcome> ExportImageHeadAsync(
        OnnxExportRequest request, ExperimentData experiment, string task, string modelPath, CancellationToken cancellationToken)
    {
        var modelName = request.ModelName;
        var experimentId = request.ExperimentId.Trim();
        if (ImageEncoding.ReadBeside(modelPath) is not { } encoding)
        {
            return Refused(OnnxExportRefusalKind.UnsupportedTask,
                $"'{experimentId}' is an image classifier trained by TensorFlow transfer learning, which has no ONNX form; " +
                "an image classifier trained through an image encoder exports.");
        }

        // The pictures a verification scores: a folder, as the model was trained on one.
        string? pictureFolder = null;
        if (request.Verify)
        {
            var named = request.DataFile is { Length: > 0 };
            var given = named ? request.DataFile! : experiment.Config?.DataFile;
            pictureFolder = given is { Length: > 0 } ? ProjectPaths.Resolve(given, request.ProjectRoot) : null;
            if (pictureFolder is not null && request.DataWithinProject && !ProjectPaths.IsWithinReal(pictureFolder, request.ProjectRoot))
            {
                return named
                    ? Refused(OnnxExportRefusalKind.DataOutsideProject, $"The picture folder must be within the project directory: {request.DataFile}")
                    : Refused(OnnxExportRefusalKind.NoPictures,
                        $"Picture folder not found: {pictureFolder}. It lies outside the project directory, so its pictures are not read.");
            }
            if (pictureFolder is null || !Directory.Exists(pictureFolder))
            {
                return Refused(OnnxExportRefusalKind.NoPictures, pictureFolder is null
                    ? "No folder of pictures to compare the graph with the model on."
                    : $"Picture folder not found: {pictureFolder}.");
            }
        }

        var pool = _encoders ?? EmbedderPool.Shared;
        var mlContext = new MLContext(seed: 42);
        ITransformer model;
        ImageEmbedder embedder;
        try
        {
            // The whole model, as every scoring path loads it: the encoder is checked to be the one the head was trained with.
            model = ScoringModel.Load(mlContext, modelPath, Notices.Warn, task, encoders: pool);
            embedder = pool.Get(encoding.Encoder.Id).Embedder
                ?? throw new EncoderUnavailableException($"Image encoder '{encoding.Encoder.Id}' is not installed.");
        }
        catch (EncoderUnavailableException ex)
        {
            return Refused(OnnxExportRefusalKind.EncoderUnavailable, ex.Message);
        }

        var labelColumn = experiment.Config?.LabelColumn is { Length: > 0 } label ? label : ImageDirectoryLoader.DefaultLabelColumn;
        LinearHead head;
        IReadOnlyList<string>? classes;
        try
        {
            head = OnnxLinearHead.Read(model, encoding.VectorColumn);
            var score = model.GetOutputSchema(PictureRows(mlContext, encoding.Column, labelColumn, []).Schema)["Score"];
            classes = MulticlassScoreVocabulary.Of(score, head.Classes, null);
        }
        catch (OnnxExportException ex)
        {
            return Refused(OnnxExportRefusalKind.NotConvertible, ex.Message);
        }
        if (classes is null)
        {
            // The graph answers with a position; without the names in that order it answers nothing.
            return Refused(OnnxExportRefusalKind.NotConvertible,
                "This model cannot be exported to ONNX: it does not carry its class names in score order.");
        }

        var outputDirectory = request.OutputDirectory is { Length: > 0 }
            ? ProjectPaths.Resolve(request.OutputDirectory, request.ProjectRoot)
            : _experiments.GetExperimentPath(modelName, experimentId);

        var gate = DirectoryLocks.GetOrAdd(Path.GetFullPath(outputDirectory), _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancellationToken);
        try
        {
            Directory.CreateDirectory(outputDirectory);
            var onnxPath = Path.Combine(outputDirectory, ExperimentLayout.OnnxModelFileName);
            var manifestPath = Path.Combine(outputDirectory, ExperimentLayout.OnnxManifestFileName);

            var partial = $"{onnxPath}.{Guid.NewGuid():N}.partial";
            try
            {
                using (var stream = File.Create(partial))
                    OnnxLinearHead.Write(head, stream);
                File.Move(partial, onnxPath, overwrite: true);
            }
            finally
            {
                if (File.Exists(partial))
                    File.Delete(partial);
            }

            var result = new OnnxExportResult(
                [new OnnxTensorSpec(OnnxLinearHead.InputName, "float32", head.Dimension, [encoding.Column])],
                [],
                [new OnnxOutputSpec(OnnxLinearHead.ScoreOutputName, "Score", "float32", head.Classes)]);

            // What the path gives for pictures made from a rule — the graph just written scores their vectors.
            var conformance = OnnxConformancePictures.Samples(embedder, vector => OnnxVerification.RunHead(onnxPath, [vector])[0]);

            OnnxVerificationResult? verification = null;
            if (pictureFolder is not null)
            {
                var pictures = Spread(ImageDirectoryLoader.ListImages(pictureFolder), MaxVerifiedPictures);
                // A graph is not left without its manifest: what stops the comparison takes the graph with it.
                if (pictures.Count == 0)
                {
                    File.Delete(onnxPath);
                    return Refused(OnnxExportRefusalKind.NoPictures, $"No pictures under {pictureFolder} to compare the graph with the model on.");
                }
                if (PictureFiles.Unreadable(pictures) is { } unreadable)
                {
                    File.Delete(onnxPath);
                    return Refused(OnnxExportRefusalKind.NoPictures, $"{unreadable} {PictureFiles.UnreadableHint}");
                }
                cancellationToken.ThrowIfCancellationRequested();
                var scored = model.Transform(PictureRows(mlContext, encoding.Column, labelColumn, pictures));
                var vectors = new List<float[]>(pictures.Count);
                foreach (var batch in pictures.Chunk(EmbedderPool.MaxImages))
                    vectors.AddRange(embedder.Embed([.. batch.Select(File.ReadAllBytes)]).Vectors);
                verification = OnnxVerification.CompareHead(onnxPath, vectors, scored, classes);
                if (!verification.Passed)
                    File.Delete(onnxPath);
            }

            var manifest = new OnnxManifest
            {
                ManifestVersion = 2,
                OnnxFile = Path.GetFileName(onnxPath),
                OnnxSha256 = File.Exists(onnxPath) ? OnnxManifest.Sha256Of(onnxPath) : "",
                SourceModelSha256 = OnnxManifest.Sha256Of(modelPath),
                ModelName = modelName,
                ExperimentId = experimentId,
                Task = task,
                MloopVersion = MLoopVersion.Current,
                ExportedAt = DateTimeOffset.UtcNow,
                Inputs = result.Inputs,
                Outputs = result.Outputs,
                Encoder = OnnxEncoderInfo.Of(encoding.Column, embedder.Encoder, conformance),
                Label = new OnnxLabelInfo
                {
                    Column = labelColumn,
                    Classes = classes,
                    Decision = "Score holds one probability per class, in Classes order; the answer is the class with the highest",
                },
                Metrics = experiment.Metrics,
                Verification = verification,
                Annotations = OnnxAnnotations.Normalize(request.Annotations),
            };
            await File.WriteAllTextAsync(manifestPath, manifest.ToJson(), cancellationToken);

            if (verification is { Passed: false })
            {
                return new OnnxExportOutcome(null, new OnnxExportRefusal(OnnxExportRefusalKind.GraphDisagrees,
                    $"The exported graph disagrees with the model on {verification.Rows} pictures checked ({Describe(verification)}); it was not kept.",
                    manifestPath));
            }

            return new OnnxExportOutcome(
                new OnnxExportOutput(modelName, experimentId, task, onnxPath, manifestPath, manifest, result, verification), null);
        }
        finally
        {
            gate.Release();
        }
    }

    // At most `count` of the pictures, evenly through the list: a folder lists a class at a time, and the first few hundred
    // could all be of one.
    private static List<string> Spread(IReadOnlyList<string> pictures, int count)
    {
        if (pictures.Count <= count)
            return [.. pictures];
        return [.. Enumerable.Range(0, count).Select(i => pictures[(int)((long)i * pictures.Count / count)])];
    }

    // The rows an image model scores: the picture's path, and the label column its pipeline maps (empty — nothing is scored against it).
    private static IDataView PictureRows(MLContext mlContext, string pictureColumn, string labelColumn, IReadOnlyList<string> pictures)
    {
        var definition = SchemaDefinition.Create(typeof(PictureRow));
        definition.Single(c => c.MemberName == nameof(PictureRow.Path)).ColumnName = pictureColumn;
        definition.Single(c => c.MemberName == nameof(PictureRow.Label)).ColumnName = labelColumn;
        return mlContext.Data.LoadFromEnumerable(pictures.Select(p => new PictureRow { Path = p }), definition);
    }

    private sealed class PictureRow
    {
        public string Path { get; set; } = "";

        public string Label { get; set; } = "";
    }
}
