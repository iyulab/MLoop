using System.Diagnostics;
using System.Security.Cryptography;
using Microsoft.ML;
using MLoop.API.Caching;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;
using MLoop.Ops.FileSystem;

namespace MLoop.API;

/// <summary>One object found in an image: its class, the model's score, and its box in pixels (top-left, bottom-right).</summary>
public sealed record DetectedObject(string Label, float Score, float X0, float Y0, float X1, float Y1);

/// <summary>An image's answer from an object-detection model — the image named by its SHA-256, as it is logged.</summary>
public sealed record ImageDetections(string ImageSha256, IReadOnlyList<DetectedObject> Detections, string? PredictionId = null);

/// <summary>
/// <c>POST /predict</c> for an object-detection model: images by content in, a list of boxes per image out
/// (<see cref="ObjectDetectionPredictor.Detect"/>, the same reading <c>mloop predict</c> does). Each image is
/// logged like a row — input its SHA-256, output its detections — so feedback can name it.
/// </summary>
public static class ObjectDetectionPredictions
{
    /// <summary>
    /// The confidence a box needs to be reported, from <c>?scoreThreshold=</c>, or the <c>scoreThreshold</c> field of the JSON
    /// body or the multipart form (the query wins); <see cref="DetectionScoreThreshold.Default"/> when none is given. A value that cannot select a box is refused with
    /// what was wrong, not ignored.
    /// </summary>
    public static (double Threshold, string? Error) ReadScoreThreshold(HttpRequest request, System.Text.Json.JsonElement body)
    {
        // The form was read with the images, so this is what that read kept.
        string? raw = request.Query["scoreThreshold"].FirstOrDefault()
            ?? (request.HasFormContentType ? request.Form["scoreThreshold"].FirstOrDefault() : null);
        if (raw is null && body.ValueKind == System.Text.Json.JsonValueKind.Object && body.TryGetProperty("scoreThreshold", out var field))
            raw = field.ValueKind == System.Text.Json.JsonValueKind.Number ? field.GetRawText() : field.ToString();
        if (raw is null)
            return (DetectionScoreThreshold.Default, null);

        if (!double.TryParse(raw, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var threshold)
            || !DetectionScoreThreshold.IsValid(threshold))
            return (DetectionScoreThreshold.Default, $"scoreThreshold must be a number above 0 and at most 1, got '{raw}'.");

        return (threshold, null);
    }

    /// <summary>
    /// Whether the request asks for a box confidence. In a JSON body only a field beside <c>images</c> does: in a row it is a column's name.
    /// </summary>
    public static bool NamesScoreThreshold(HttpRequest request, System.Text.Json.JsonElement body, bool sentImages) =>
        request.Query.ContainsKey("scoreThreshold")
        || (request.HasFormContentType && request.Form.ContainsKey("scoreThreshold"))
        || (sentImages && body.ValueKind == System.Text.Json.JsonValueKind.Object && body.TryGetProperty("scoreThreshold", out _));

    public static async Task<IResult> RespondAsync(
        IReadOnlyList<byte[]> images,
        List<string> imageFiles,
        string modelName,
        Func<Task<(string Id, MLoop.Core.Models.InputContractCheck Contract)>> answering,
        string modelPath,
        MLContext mlContext,
        IModelCache modelCache,
        IExperimentStore experimentStore,
        IPredictionLogger predictionLogger,
        IConfiguration configuration,
        ILogger logger,
        Stopwatch stopwatch,
        CancellationToken ct,
        double scoreThreshold = DetectionScoreThreshold.Default)
    {
        // The caller's finally releases these, as it does an image-classification request's.
        foreach (var image in images)
        {
            var file = MLoop.Core.Data.ScratchFiles.New("mloop_predict_image_", ".img");
            imageFiles.Add(file);
            await File.WriteAllBytesAsync(file, image, ct);
        }

        MLoop.Core.Runtime.RuntimeManager.EnsureRuntimeForTask("object-detection");
        // Which experiment answers, its model, its label column and its hash are read as one: a promotion between them would answer
        // with one experiment's detector under another's name (ProductionSlot.ReadWholeAsync).
        var (experimentId, inputContract, model, labelColumn, modelSha256) = await ProductionSlot.ReadWholeAsync(modelPath, async () =>
        {
            var (id, contract) = await answering();
            return (id, contract, modelCache.GetOrLoad(modelPath), (await experimentStore.LoadAsync(modelName, id, ct))?.Config?.LabelColumn,
                MLoop.Core.Models.ModelFingerprint.Of(modelPath).Sha256);
        }, ct);

        if (PredictContractNotes.Refused(inputContract, experimentId) is { } contractRefusal)
            return contractRefusal;

        var found = ObjectDetectionPredictor.Detect(mlContext, model, imageFiles, labelColumn, scoreThreshold);
        var predictions = found
            .Select((result, i) => new ImageDetections(
                Convert.ToHexStringLower(SHA256.HashData(images[i])),
                [.. result.Detections.Select(d => new DetectedObject(d.Label, d.Score, d.X0, d.Y0, d.X1, d.Y1))]))
            .ToList();

        logger.LogInformation("Object detection for '{ModelName}': {Images} image(s), {Objects} object(s) in {ElapsedMs}ms",
            modelName, predictions.Count, predictions.Sum(p => p.Detections.Count), stopwatch.ElapsedMilliseconds);

        var warnings = new List<string>();
        if (configuration.GetValue("Serve:LogPredictions", true))
        {
            try
            {
                var loggedAt = DateTimeOffset.UtcNow;
                var ids = predictions.Select(_ => PredictionIds.New()).ToArray();
                await predictionLogger.LogBatchAsync(
                    modelName,
                    experimentId,
                    predictions.Select((p, i) => new PredictionLogEntry(
                        modelName, experimentId,
                        new Dictionary<string, object> { ["imageSha256"] = p.ImageSha256 },
                        p.Detections,
                        p.Detections.Count > 0 ? p.Detections.Max(d => d.Score) : null,
                        loggedAt, ids[i])),
                    ct);
                predictions = [.. predictions.Select((p, i) => p with { PredictionId = ids[i] })];
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                logger.LogWarning(ex, "Detections for '{ModelName}' were served but not logged", modelName);
                warnings.Add("These predictions were not logged, so they carry no predictionId: " + ex.Message);
            }
        }

        return Results.Ok(PredictResponse.Create(
            modelName,
            experimentId,
            modelSha256,
            DateTime.UtcNow,
            "object-detection",
            predictions,
            warnings,
            inputContract));
    }
}
