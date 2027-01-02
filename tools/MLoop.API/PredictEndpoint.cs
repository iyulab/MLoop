using System.Diagnostics;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Authentication.JwtBearer;
using Microsoft.AspNetCore.Mvc;
using Microsoft.IdentityModel.Tokens;
using Microsoft.ML;
using MLoop.API.Caching;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Interfaces;
using MLoop.Ops.ML;
using MLoop.Ops.Services;
using Serilog;

namespace MLoop.API;

/// <summary>
/// <c>POST /predict</c> — single and batch predictions, image content for vision models.
/// </summary>
public static class PredictEndpoint
{
    public static void MapPredict(this WebApplication app)
    {
        var saidOfScripts = new System.Collections.Concurrent.ConcurrentDictionary<string, byte>();

        // Prediction endpoint (secured)
        app.MapPost("/predict", async (
            HttpRequest request,
            [FromQuery] string? name,
            [FromQuery] string? experiment,
            [FromQuery] string? inputContract,
            [FromQuery] string? topClasses,
            IModelRegistry registry,
            IExperimentStore experimentStore,
            MLContext mlContext,
            IModelCache modelCache,
            MLoop.Core.Embedding.EmbedderPool embedderPool,
            IPredictionLogger predictionLogger,
            IConfiguration configuration,
            ILogger<Program> logger,
            CancellationToken ct) =>
        {
            var stopwatch = Stopwatch.StartNew();
            var modelName = MLoop.Core.Storage.ModelName.Resolve(name);
            if (MLoop.Core.Models.InputContract.Refusal(inputContract, "inputContract") is { } contractError)
                return Results.BadRequest(new ErrorResponse(contractError));
            var (keepClasses, topClassesError) = TopClasses.Parse(topClasses, "topClasses");
            if (topClassesError is not null)
                return Results.BadRequest(new ErrorResponse(topClassesError));

            // The body: rows as JSON, or — for an image model — images by their contents, as POST /embed takes them
            // (base64 under "images", or files in a multipart form). An empty body is no rows: forecasting needs none.
            JsonElement input = default;
            List<byte[]>? images = null;
            if (request.HasFormContentType)
            {
                images = await ImageInputs.FromFormAsync(await ImageInputs.ReadFormAsync(request, ct), ct);
            }
            else
            {
                using var reader = new StreamReader(request.Body);
                var text = await reader.ReadToEndAsync(ct);
                if (!string.IsNullOrWhiteSpace(text))
                {
                    try
                    {
                        input = JsonDocument.Parse(text).RootElement.Clone();
                    }
                    catch (JsonException ex)
                    {
                        return Results.BadRequest(new ErrorResponse(RequestBodyGuard.Describe(ex)));
                    }
                    if (ImageInputs.TryGetImages(input, out var encoded))
                    {
                        var (decoded, unreadable) = ImageInputs.FromJson(encoded);
                        if (decoded is null)
                            return Results.BadRequest(new ErrorResponse(unreadable));
                        images = decoded;
                    }
                }
            }
            if (images is not null)
            {
                if (ImageInputs.Refusal(images) is { } refused)
                    return refused;
                for (var i = 0; i < images.Count; i++)
                {
                    try
                    {
                        MLoop.Core.Embedding.ImagePreprocessor.EnsureDecodable(images[i], i);
                    }
                    catch (MLoop.Core.Embedding.UnreadableImageException ex)
                    {
                        return Results.BadRequest(new ImageErrorResponse(ex.Message, ex.Index));
                    }
                }
            }

            var predictionCount = images?.Count ?? (input.ValueKind == JsonValueKind.Array ? input.GetArrayLength() : 1);
            var imageFiles = new List<string>();

            try
            {
                logger.LogInformation("Prediction request for '{ModelName}' with {Count} input(s)", modelName, predictionCount);

                // The model that answers: production by default, or ?experiment= — a shadow prediction by a
                // candidate, as `mloop predict --experiment`. Production does not move, and logged rows carry
                // the candidate's id, so drift (production's rows) and feedback keep the two apart.
                string answeringId;
                string modelPath;
                string? taskOfModel;
                if (!string.IsNullOrWhiteSpace(experiment))
                {
                    answeringId = experiment.Trim();
                    var (candidatePath, refusal) = ExperimentModels.Find(experimentStore, modelName, answeringId);
                    if (candidatePath is null)
                        return Results.NotFound(new ErrorResponse($"{refusal} GET /experiments?name={modelName} lists its experiments."));
                    modelPath = candidatePath;
                    taskOfModel = (await experimentStore.LoadAsync(modelName, answeringId, ct))?.Task;
                }
                else
                {
                    var productionModel = await registry.GetProductionAsync(modelName, ct);

                    if (productionModel == null)
                    {
                        logger.LogWarning("Prediction failed: No production model found for '{ModelName}'", modelName);
                        return Results.NotFound(new ErrorResponse($"No production model found for '{modelName}'. Train and promote a model first, or predict with a candidate: ?experiment=<exp-id>."));
                    }

                    answeringId = productionModel.ExperimentId;
                    taskOfModel = productionModel.Task;
                    modelPath = Path.Combine(registry.GetProductionPath(modelName), ExperimentLayout.ModelFileName);
                }

                if (!File.Exists(modelPath))
                {
                    logger.LogError("Model file not found at {ModelPath}", modelPath);
                    return Results.NotFound(new ErrorResponse($"Model file not found: {modelPath}"));
                }

                var taskType = taskOfModel ?? "regression";
                if (keepClasses is not null && !TopClasses.Applies(taskType))
                    return Results.BadRequest(new ErrorResponse($"topClasses applies to a classifier's class probabilities; '{modelName}' answers {taskType}."));

                // Rows prepared under another input contract than the answering experiment's would be answered wrongly
                // without an error: refused. When only one side names a contract, answered, and the answer says so.
                Task<ExperimentData?> RecordOfAsync(string id) => RecordOrNullAsync(experimentStore, modelName, id, ct);
                InputContractCheck ContractOf(ExperimentData? record) => InputContract.Compare(inputContract, record?.Config?.InputContract);
                // Refused here before a model or a runtime is loaded, and again by each branch on what its whole read of the slot found.
                if (PredictContractNotes.Refused(ContractOf(await RecordOfAsync(answeringId)), answeringId) is { } contractRefusal)
                    return contractRefusal;

                // Forecasting is horizon-based (stateful SSA replaying its training series), not
                // row-based — PredictionService.Predict rejects it outright. Body is an optional
                // {"horizon":N}; omitted (or a non-object/no body) uses the model's trained horizon.
                // Bypasses InputSchema/row-parsing entirely — neither applies to a horizon replay.
                // Which experiment answers and how its contract stands against the request's, asked again inside each whole read of the
                // slot below: production's pointer can be replaced between reading it here and loading the model, and the answer must name
                // the experiment whose model gave it and be checked against that one's contract.
                async Task<string> AnsweringIdNowAsync() => string.IsNullOrWhiteSpace(experiment)
                    ? (await registry.GetProductionAsync(modelName, ct))?.ExperimentId ?? answeringId
                    : answeringId;
                async Task<(string Id, InputContractCheck Contract)> AnsweringNowAsync()
                {
                    var id = await AnsweringIdNowAsync();
                    return (id, ContractOf(await RecordOfAsync(id)));
                }

                if (string.Equals(taskType, "forecasting", StringComparison.OrdinalIgnoreCase))
                {
                    int? requestedHorizon = null;
                    if (input.ValueKind == JsonValueKind.Object &&
                        input.TryGetProperty("horizon", out var horizonProp) &&
                        horizonProp.ValueKind == JsonValueKind.Number)
                    {
                        requestedHorizon = horizonProp.GetInt32();
                    }

                    var ((forecastId, forecastContract), (forecast, forecastError), forecastSha256) = await ProductionSlot.ReadWholeAsync(modelPath, async () =>
                    {
                        var now = await AnsweringNowAsync();
                        return (now, await ForecastReplayService.ComputeForecastAsync(
                            mlContext, modelPath, now.Id, changed => logger.LogWarning("{Integrity}", changed), requestedHorizon),
                            ModelFingerprint.Of(modelPath).Sha256);
                    }, ct);

                    if (PredictContractNotes.Refused(forecastContract, forecastId) is { } forecastRefusal)
                        return forecastRefusal;
                    if (forecast is null)
                    {
                        logger.LogWarning("Forecast failed for '{ModelName}': {Error}", modelName, forecastError);
                        return Results.Problem(
                            title: "Forecast failed",
                            detail: forecastError ?? "Forecast failed.",
                            statusCode: StatusCodes.Status400BadRequest
                        );
                    }

                    var forecastRows = ForecastReplayService.BuildForecastRows(forecast);
                    logger.LogInformation("Forecast completed for '{ModelName}': {Count} steps in {ElapsedMs}ms",
                        modelName, forecastRows.Count, stopwatch.ElapsedMilliseconds);

                    return Results.Ok(PredictResponse.Create(
                        modelName,
                        forecastId,
                        forecastSha256,
                        DateTime.UtcNow,
                        "forecasting",
                        forecastRows,
                        ForecastRequestNotes.Of(input),
                        forecastContract));
                }

                // A model that reads pictures answers pictures sent by their contents only. A row would name its input column,
                // and for these models that is a file path: the server would open whatever file the caller names.
                var pictureTask = MLoop.Core.Models.TaskTypes.Canonical(taskType);
                if (images is null && MLoop.Core.Data.DataLoaderFactory.IsDirectoryBased(pictureTask))
                    return Results.BadRequest(new ErrorResponse($"'{modelName}' is an {pictureTask} model: send images by content — {{\"images\": [base64…]}} or a multipart form."));

                if (pictureTask != "object-detection" && ObjectDetectionPredictions.NamesScoreThreshold(request, input, images is not null))
                    return Results.BadRequest(new ErrorResponse($"scoreThreshold is for an object-detection model; '{modelName}' answers {pictureTask}. Leave it out."));
                if (images is not null && MLoop.Core.Data.DataLoaderFactory.IsDirectoryBased(pictureTask)
                    && ImageInputs.UnknownField(request, input,
                        pictureTask == "object-detection" ? [ImageInputs.Property, "scoreThreshold"] : [ImageInputs.Property],
                        ["name", "experiment", "inputContract"]) is { } unknownField)
                    return Results.BadRequest(new ErrorResponse(unknownField));

                // Object detection answers each image with a list of boxes, not one row's value: its own branch,
                // with no input schema or rows.
                if (pictureTask == "object-detection")
                {
                    var (scoreThreshold, thresholdError) = ObjectDetectionPredictions.ReadScoreThreshold(request, input);
                    if (thresholdError is not null)
                        return Results.BadRequest(new ErrorResponse(thresholdError));
                    return await ObjectDetectionPredictions.RespondAsync(
                        images!, imageFiles, modelName, AnsweringNowAsync, modelPath, mlContext, modelCache, experimentStore,
                        predictionLogger, configuration, logger, stopwatch, ct, scoreThreshold);
                }

                // Image anomaly answers each image with a score and a grid of patch distances against the bank beside the model:
                // no input schema or rows either.
                if (pictureTask == "image-anomaly")
                {
                    return await ImageAnomalyPredictions.RespondAsync(
                        images!, modelName, AnsweringNowAsync, modelPath, embedderPool, predictionLogger, configuration, logger, stopwatch, ct);
                }

                // What answers - which experiment production is, that experiment's record (its input schema, its band) and the model
                // in the slot with its hash - is read as one: a promotion between the reads would answer with one experiment's model
                // under another's name and schema (ProductionSlot.ReadWholeAsync). A candidate's folder is not replaced; it is read once.
                var answering = await ProductionSlot.ReadWholeAsync(modelPath, async () =>
                {
                    var id = await AnsweringIdNowAsync();
                    var record = await RecordOfAsync(id);
                    // A DL model needs its native runtime loaded before the cache deserializes it. Which one is the model's own matter
                    // (one trained through an image encoder needs none), so it is asked of the model in the slot now.
                    MLoop.Core.Runtime.RuntimeManager.EnsureRuntimeForModel(taskType, modelPath);
                    var model = modelCache.GetOrLoad(modelPath);
                    // ② regression wave: surface the conformal prediction interval around each Score when the
                    // model stored a band at train time (regression only, primary 90% level). Heteroscedastic
                    // models also carry a sibling σ-model (residual-model.zip) for per-row widths — load it through
                    // the same cache so the band narrows/widens per prediction.
                    var band = RegressionInterval.FromMetrics(record?.Config?.Panel is null ? taskType : "regression", record?.Metrics);
                    ITransformer? residual = null;
                    if (band?.IsHeteroscedastic == true)
                    {
                        var residualPath = MLoop.Core.Models.ScoringModel.ResidualPathBeside(modelPath);
                        if (File.Exists(residualPath))
                            residual = modelCache.GetOrLoad(residualPath);
                    }
                    return (Id: id, Record: record, Model: model, Residual: residual, Band: band, Sha256: ModelFingerprint.Of(modelPath).Sha256,
                        Trained: MLoop.Ops.Services.DriftEvaluator.TrainedProfile(modelPath));
                }, ct);
                answeringId = answering.Id;
                var expData = answering.Record;
                var contract = ContractOf(expData);
                if (PredictContractNotes.Refused(contract, answeringId) is { } answeringRefusal)
                    return answeringRefusal;
                var schema = expData?.Config?.InputSchema;

                if (expData is null)
                {
                    logger.LogError("The record of experiment {ExperimentId} of '{ModelName}' was not found", answeringId, modelName);
                    return Results.Problem(
                        title: "Experiment record not found",
                        detail: $"The record of experiment {answeringId} of model '{modelName}' (its config.json and metadata.json) is neither in the production slot " +
                            "nor in its experiment folder, so the columns the model reads are unknown. Put the folder back, or promote a model again: a promotion keeps the record with the model.",
                        statusCode: StatusCodes.Status500InternalServerError
                    );
                }

                if (schema == null)
                {
                    logger.LogError("InputSchema not available for '{ModelName}' experiment {ExperimentId}. " +
                        "This model was trained before schema capture was implemented. Please retrain.",
                        modelName, answeringId);
                    return Results.Problem(
                        title: "Schema not available",
                        detail: $"InputSchema not found for model '{modelName}' experiment {answeringId}. " +
                            "This model was trained before schema capture was implemented. Please retrain the model.",
                        statusCode: StatusCodes.Status500InternalServerError
                    );
                }

                // The rows: parsed from JSON, or one per image — written to a scratch file the model's image column reads,
                // and logged by the image's SHA-256 rather than a path that is gone once the request ends.
                Dictionary<string, object>[] rows;
                Dictionary<string, object>[] loggedRows;
                if (images is not null)
                {
                    if (MLoop.Core.Models.TaskTypes.Canonical(taskType) != "image-classification")
                        return Results.BadRequest(new ErrorResponse($"Images are predicted by an image-classification or object-detection model; '{modelName}' answers {taskType}. Send its rows as JSON."));
                    foreach (var image in images)
                    {
                        var file = MLoop.Core.Data.ScratchFiles.New("mloop_predict_image_", ".img");
                        imageFiles.Add(file);
                        await File.WriteAllBytesAsync(file, image, ct);
                    }
                    rows = [.. imageFiles.Select(file => new Dictionary<string, object> { [MLoop.Core.Data.ImageDirectoryLoader.ImagePathColumn] = file })];
                    loggedRows = [.. images.Select(image => new Dictionary<string, object> { ["imageSha256"] = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(image)) })];
                }
                else
                {
                    rows = ParseJsonInput(input);
                    loggedRows = rows;
                }

                // The server cannot tell prepared rows from raw ones, so it says it once a model, in its log, and not in every answer.
                if (schema.PreprocessScripts is { Count: > 0 } scripts && saidOfScripts.TryAdd($"{modelName}/{answeringId}", 0))
                    logger.LogWarning("'{ModelName}' ({ExperimentId}) was trained on values that preprocessing scripts changed ({Scripts}); the server does not "
                        + "run them, so send rows with the values the scripts give", modelName, answeringId, string.Join(", ", scripts.Select(s => s.Name)));

                // Many series: the rows sent are their history, and the model answers the rows made from it at its last date with a value,
                // one a series and a step, as the regression it was trained by. Not logged: no row sent has an answer of its own.
                var panel = expData.Config?.Panel;
                IReadOnlyList<string[]> historyRows = [];
                if (panel is not null)
                {
                    try
                    {
                        (_, historyRows) = MLoop.Core.Forecasting.PanelRows.ForecastRows(MLoop.Core.Forecasting.PanelRows.FromRows(rows, panel), panel);
                    }
                    catch (InvalidOperationException ex)
                    {
                        throw new ArgumentException(ex.Message, ex);
                    }
                    rows = MLoop.Core.Forecasting.PanelRows.ByColumn(panel, historyRows);
                    taskType = "regression";
                }

                // Run prediction through shared PredictionService
                var labelColumn = expData?.Config?.LabelColumn;
                var predictionService = new PredictionService(mlContext);

                logger.LogDebug("Running prediction for '{ModelName}' with task '{TaskType}', label '{LabelColumn}'",
                    modelName, taskType, labelColumn);

                var prepNotes = new List<string>();
                var prepared = MLoop.Core.Preprocessing.ScoringPrep.Apply(rows, schema, prepNotes);
                var result = predictionService.Predict(prepared, schema, answering.Model, taskType, labelColumn, answering.Band, answering.Residual);

                logger.LogInformation("Predictions completed for '{ModelName}': {Count} predictions in {ElapsedMs}ms (avg: {AvgMs}ms/prediction)",
                    modelName, result.Rows.Count, stopwatch.ElapsedMilliseconds,
                    stopwatch.ElapsedMilliseconds / Math.Max(1.0, result.Rows.Count));

                // Served predictions are logged like `mloop predict --log`, so logs, feedback and the
                // retraining triggers see the traffic the model actually answers. Each row carries the id it
                // was logged under — the id feedback names. A failure to log never fails the prediction.
                var predictions = panel is null ? result.Rows : MLoop.Core.Forecasting.PanelRows.ReadBack(panel, historyRows, result.Rows);
                var far = ServedRowAudit.DescribeFarPast(prepared, answering.Trained);
                var warnings = prepNotes.Count + far.Count > 0 ? [.. prepNotes, .. result.Warnings ?? [], .. far] : result.Warnings;
                if (panel is null && configuration.GetValue("Serve:LogPredictions", true) && predictions.Count == rows.Length)
                {
                    try
                    {
                        predictions = [.. await ServedPredictionLog.LogAsync(
                            predictionLogger, modelName, answeringId, loggedRows, predictions, ct)];
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        logger.LogWarning(ex, "Predictions for '{ModelName}' were served but not logged", modelName);
                        warnings = [.. warnings ?? [], "These predictions were not logged, so they carry no predictionId: " + ex.Message];
                    }
                }
                // Trimmed after logging: the log keeps the answer as it was given.
                if (keepClasses is { } count)
                    predictions = TopClasses.Keep(predictions, count);

                // Each picture's answer names it, as a detector's and an anomaly model's do.
                if (images is not null && predictions.Count == loggedRows.Length)
                    predictions = [.. predictions.Select((row, i) => row with { ImageSha256 = (string)loggedRows[i]["imageSha256"] })];

                return Results.Ok(PredictResponse.Create(
                    modelName,
                    answeringId,
                    answering.Sha256,
                    DateTime.UtcNow,
                    panel is null ? result.TaskType : MLoop.Core.Forecasting.PanelRows.Task,
                    predictions,
                    warnings,
                    contract));
            }
            catch (MLoop.Core.Models.ChangedModelException ex)
            {
                // Not the caller's fault and not a crash: the project asked for a model that changed after its promotion to be refused.
                logger.LogError(ex, "Prediction refused for '{ModelName}': the production model changed after it was promoted", modelName);
                return Results.Problem(
                    title: "Production model refused",
                    detail: ex.Message,
                    statusCode: StatusCodes.Status409Conflict
                );
            }
            catch (MLoop.Core.Embedding.EncoderUnavailableException ex)
            {
                // The model reads its input through an encoder this server cannot use — its state, as for an image-anomaly bank.
                logger.LogError(ex, "Prediction refused for '{ModelName}': its encoder cannot be used here", modelName);
                return Results.Problem(
                    title: "Encoder unavailable",
                    detail: ex.Message,
                    statusCode: StatusCodes.Status409Conflict
                );
            }
            catch (MLoop.Core.Storage.ProductionKeepsBeingReplacedException ex)
            {
                logger.LogWarning(ex, "Prediction refused for '{ModelName}': production is being replaced", modelName);
                return ProductionBeingReplaced.Answer(request.HttpContext.Response, ex);
            }
            catch (ArgumentException ex)
            {
                // Caller error (e.g. rows share no column with the trained schema — the silent-GIGO guard):
                // 400 with the actionable message, not a 500.
                logger.LogWarning(ex, "Prediction rejected for '{ModelName}': invalid input rows", modelName);
                return Results.Problem(
                    title: "Invalid prediction input",
                    detail: ex.Message,
                    statusCode: StatusCodes.Status400BadRequest
                );
            }
            catch (Exception ex)
            {
                logger.LogError(ex, "Prediction failed for '{ModelName}' with {Count} input(s) after {ElapsedMs}ms",
                    modelName, predictionCount, stopwatch.ElapsedMilliseconds);
                return Results.Problem(
                    title: "Prediction failed",
                    detail: ex.Message,
                    statusCode: StatusCodes.Status500InternalServerError
                );
            }
            finally
            {
                foreach (var file in imageFiles)
                    MLoop.Core.Data.ScratchFiles.Release(file);
            }
        })
        .WithName("Predict")
        .WithTags("Prediction")
        .Accepts<JsonElement>("application/json", "multipart/form-data")
        .Produces<PredictResponse<PredictionRow>>(StatusCodes.Status200OK)
        .Produces<ErrorResponse>(StatusCodes.Status400BadRequest)
        .Produces<ErrorResponse>(StatusCodes.Status404NotFound)
        .Produces<ErrorResponse>(StatusCodes.Status413PayloadTooLarge)
        .Produces<ProblemDetails>(StatusCodes.Status409Conflict)
        .Produces<ProblemDetails>(StatusCodes.Status500InternalServerError)
        .Produces<ProblemDetails>(StatusCodes.Status503ServiceUnavailable)
        .RequireAuthorization();

        app.MapEmbed();
    }

    /// <summary>
    /// The record of the experiment that answers, or null when its folder or a file of it is gone: the production slot answers without it
    /// where the task needs no input schema (a forecast, pictures) - there is then no contract to compare, which the answer says when the
    /// request names one - and rows are refused for want of a schema.
    /// </summary>
    private static async Task<ExperimentData?> RecordOrNullAsync(IExperimentStore store, string modelName, string experimentId, CancellationToken ct)
    {
        try
        {
            return await store.LoadAsync(modelName, experimentId, ct);
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException)
        {
            return null;
        }
    }

    private static string KindOf(JsonValueKind kind) => kind switch
    {
        JsonValueKind.Null => "null",
        JsonValueKind.Array => "an array",
        JsonValueKind.String => "a text",
        JsonValueKind.Number => "a number",
        _ => "true or false"
    };

    // The single value a logged prediction records as its answer — what feedback is compared against.
    static Dictionary<string, object>[] ParseJsonInput(JsonElement input)
    {
        var items = new List<JsonElement>();
        if (input.ValueKind == JsonValueKind.Array)
            foreach (var item in input.EnumerateArray()) items.Add(item);
        else
            items.Add(input);

        return items.Select((item, index) =>
        {
            if (item.ValueKind != JsonValueKind.Object)
            {
                var found = item.ValueKind == JsonValueKind.Undefined
                    ? "The request has no body"
                    : $"{(input.ValueKind == JsonValueKind.Array ? $"Row {index + 1} of the request body" : "The request body")} is {KindOf(item.ValueKind)}, not a row";
                throw new ArgumentException($"{found}. Send a row as a JSON object of column names and values ({{\"col\": 1}}), or an array of such rows.");
            }
            var row = new Dictionary<string, object>();
            foreach (var prop in item.EnumerateObject())
            {
                row[prop.Name] = prop.Value.ValueKind switch
                {
                    JsonValueKind.Number => prop.Value.GetDouble(),
                    JsonValueKind.String => prop.Value.GetString() ?? string.Empty,
                    JsonValueKind.True => true,
                    JsonValueKind.False => false,
                    _ => prop.Value.ToString()
                };
            }
            return row;
        }).ToArray();
    }
}
