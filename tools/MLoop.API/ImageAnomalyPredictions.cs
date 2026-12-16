using System.Diagnostics;
using System.Security.Cryptography;
using MLoop.Core.Embedding;
using MLoop.Core.ImageAnomaly;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;

namespace MLoop.API;

/// <summary>
/// <c>POST /predict</c> for an image-anomaly model: images by content in, a score and a grid of patch distances per image
/// out (<see cref="ImageAnomalyScorer"/>, the same reading <c>mloop predict</c> does). The model is its bank, read once and kept
/// while its files stay as they are; an encoder that is gone or has other weights than the bank was built with is a 409, as
/// <c>POST /embed</c> answers an encoder that is not installed — and so is a production bank changed after its promotion when the
/// project refuses that. Each image is logged by its SHA-256 with its score, as an image-classification or object-detection
/// answer is, and answered with the id it was logged under (<c>Serve:LogPredictions</c>; a logging failure never fails the answer).
/// </summary>
public static class ImageAnomalyPredictions
{
    public static async Task<IResult> RespondAsync(
        IReadOnlyList<byte[]> images,
        string modelName,
        Func<Task<(string Id, MLoop.Core.Models.InputContractCheck Contract)>> answering,
        string modelPath,
        EmbedderPool pool,
        IPredictionLogger predictionLogger,
        IConfiguration configuration,
        ILogger logger,
        Stopwatch stopwatch,
        CancellationToken ct)
    {
        // Which experiment answers, its bank and the bank's hash are read as one: a promotion between them would score with one
        // experiment's bank under another's name (ProductionSlot.ReadWholeAsync).
        var (experimentId, inputContract, scorer, refusal, modelSha256) = await ProductionSlot.ReadWholeAsync(modelPath, async () =>
        {
            var (id, contract) = await answering();
            var (opened, refused) = ImageAnomalyScorer.Open(modelPath, changed => logger.LogWarning("{Integrity}", changed), pool);
            return (id, contract, opened, refused, MLoop.Core.Models.ModelFingerprint.Of(modelPath).Sha256);
        }, ct);
        if (PredictContractNotes.Refused(inputContract, experimentId) is { } contractRefusal)
            return contractRefusal;
        if (scorer is null)
            return Results.Conflict(new ErrorResponse(refusal));

        IReadOnlyList<ImageScore> scores;
        try
        {
            scores = await Task.Run(() => scorer.Score(images, ct), ct);
        }
        catch (UnreadableImageException ex)
        {
            return Results.BadRequest(new ImageErrorResponse(ex.Message, ex.Index));
        }

        var model = scorer.Model;
        logger.LogInformation("Image anomaly for '{ModelName}': {Images} image(s) in {ElapsedMs}ms", modelName, scores.Count, stopwatch.ElapsedMilliseconds);

        var answers = scores.Select((s, i) => new ImageScoreView(
            s.Score, new CropView(s.Crop.X0, s.Crop.Y0, s.Crop.X1, s.Crop.Y1), s.Distances,
            Convert.ToHexStringLower(SHA256.HashData(images[i])))).ToList();
        var warnings = new List<string>();
        if (configuration.GetValue("Serve:LogPredictions", true))
        {
            try
            {
                var loggedAt = DateTimeOffset.UtcNow;
                var ids = answers.Select(_ => PredictionIds.New()).ToArray();
                await predictionLogger.LogBatchAsync(
                    modelName,
                    experimentId,
                    answers.Select((a, i) => new PredictionLogEntry(
                        modelName, experimentId,
                        new Dictionary<string, object> { ["imageSha256"] = a.ImageSha256 },
                        a.Score, null, loggedAt, ids[i])),
                    ct);
                answers = [.. answers.Select((a, i) => a with { PredictionId = ids[i] })];
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                logger.LogWarning(ex, "Image anomaly scores for '{ModelName}' were served but not logged", modelName);
                warnings.Add("These predictions were not logged, so they carry no predictionId: " + ex.Message);
            }
        }

        return Results.Ok(new ImageAnomalyResponse(
            modelName,
            experimentId,
            modelSha256,
            "image-anomaly",
            DateTime.UtcNow,
            scores.Count,
            new EncoderRef(model.Encoder.Id, model.Encoder.Sha256, model.Encoder.Preprocessor),
            new GridView(model.Grid.Rows, model.Grid.Columns, model.Grid.PatchSize, model.Grid.CropSize),
            model.Baseline,
            answers,
            PredictContractNotes.Warnings(warnings, inputContract, experimentId) ?? [],
            inputContract.AsUnchecked));
    }
}
