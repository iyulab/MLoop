using System.CommandLine;
using System.Globalization;
using System.Text.Json;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.TimeSeries;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;
using static MLoop.Core.Prediction.CategoricalMapper;

namespace MLoop.CLI.Commands;

// The phases of `mloop predict`, in the order ExecuteAsync runs them. Each shows its own error
// and returns null (or an exit code), so ExecuteAsync reads as the sequence.
public static partial class PredictCommand
{
    /// <summary>The model a prediction runs on and what its experiment record says it was trained on.</summary>
    private sealed record PredictModel(
        string ModelPath,
        string? ExperimentId,
        InputSchemaInfo? TrainedSchema,
        string? LabelColumn,
        string? TaskType,
        List<string>? PreserveColumns,
        RegressionInterval? Interval,
        string? InputContract = null)
    {
        /// <summary>How the model's rows are made from a table of many series (<c>panel-forecasting</c>); null for every other model.</summary>
        public MLoop.Core.Forecasting.PanelRecipe? Panel { get; init; }

        /// <summary>The production slot the model was resolved from; null for a model named by experiment or file.</summary>
        public string? ProductionSlot { get; init; }

        /// <summary>The slot's pointer before anything of it was read (<see cref="ProductionMoved"/>).</summary>
        public string? SlotPointer { get; init; }

        /// <summary>The input contract the answer could not check (<see cref="InputContractCheck.AsUnchecked"/>), for the <c>--json</c> answer.</summary>
        public UncheckedInputContract? Unchecked { get; init; }
    }

    /// <summary>The model named by <c>--experiment</c>, <c>--model</c> or production — null after an error was shown.</summary>
    private static async Task<PredictModel?> ResolveModelAsync(
        string? modelPath, string? experiment, string resolvedModelName, string projectRoot,
        FileSystemManager fileSystem, ProjectDiscovery projectDiscovery)
    {
        // Initialize stores
        var experimentStore = new ExperimentStore(fileSystem, projectDiscovery);
        var modelRegistry = new ModelRegistry(fileSystem, projectDiscovery, experimentStore);

        // Resolve model path (Convention: use production model if not specified)
        string resolvedModelPath;
        string? experimentId = null;
        InputSchemaInfo? trainedSchema = null;
        string? configLabelColumn = null;
        string? taskType = null;
        // group/user/item columns must stay individually addressable at predict time so the
        // ranking/recommendation model's key transforms can find them (see ApplyColumnPreservation).
        List<string>? preserveColumns = null;
        // ② regression wave: the stored conformal band, surfaced as [ScoreLowerBound, ScoreUpperBound]
        // in the CSV for regression models (same single source the serve /predict path uses).
        RegressionInterval? interval = null;
        string? productionSlot = null;
        string? slotPointer = null;
        string? inputContract = null;
        MLoop.Core.Forecasting.PanelRecipe? panel = null;

        // What the model was trained on (schema · label · task · band) comes from its experiment
        // record, whichever way the model was named. A record that does not load leaves these
        // null and the predict path continues without categorical preprocessing.
        async Task<bool> ReadRecordAsync(Func<Task<ExperimentData>> load)
        {
            try
            {
                var experimentData = await load();
                trainedSchema = experimentData?.Config?.InputSchema;
                configLabelColumn = string.IsNullOrEmpty(experimentData?.Config?.LabelColumn) ? null : experimentData.Config.LabelColumn;
                taskType = experimentData?.Task;
                preserveColumns = BuildPreserveColumns(experimentData?.Config);
                // A model of many series answers its rows as the regression they were trained by (Config.Panel).
                interval = RegressionInterval.FromMetrics(experimentData?.Config?.Panel is null ? experimentData?.Task : "regression", experimentData?.Metrics);
                inputContract = experimentData?.Config?.InputContract;
                panel = experimentData?.Config?.Panel;
                return true;
            }
            // A damaged record is said: without the training columns the rows would be scored as they read, and may score wrongly.
            catch (Exception ex) when (ex is not System.Text.Json.JsonException)
            {
                return false;
            }
        }

        Task<bool> ReadExperimentAsync(string id) =>
            ReadRecordAsync(() => experimentStore.LoadAsync(resolvedModelName, id, CancellationToken.None));

        if (!string.IsNullOrEmpty(experiment) && !string.IsNullOrEmpty(modelPath))
        {
            ErrorConsole.Error(
                "--experiment and --model both name the model to predict with.",
                "Give one: --experiment <exp-id> for an experiment of this project, --model <path> for a model file.");
            return null;
        }

        if (!string.IsNullOrEmpty(experiment))
        {
            // A shadow prediction: the candidate answers the same rows production would, and
            // production stays where it is. Logged rows carry this experiment's id, so drift
            // (which reads production's rows only) and feedback keep the two apart.
            experimentId = experiment.Trim();
            var (candidatePath, refusal) = ExperimentModels.Find(experimentStore, resolvedModelName, experimentId);
            if (candidatePath is null)
            {
                ErrorConsole.Error(
                    Markup.Escape(refusal!),
                    $"Run [blue]mloop list --name {resolvedModelName}[/] to see all experiments.");
                return null;
            }
            resolvedModelPath = candidatePath;

            var production = await modelRegistry.GetProductionAsync(resolvedModelName, CancellationToken.None);
            var isProduction = string.Equals(production?.ExperimentId, experimentId, StringComparison.OrdinalIgnoreCase);

            AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
            AnsiConsole.MarkupLine(isProduction
                ? $"[green]>[/] Using experiment: [cyan]{Markup.Escape(experimentId)}[/] (the production model)"
                : $"[green]>[/] Using experiment: [cyan]{Markup.Escape(experimentId)}[/] (not production — production is {(production is null ? "not set" : $"[cyan]{production.ExperimentId}[/]")})");

            await ReadExperimentAsync(experimentId);
        }
        else if (string.IsNullOrEmpty(modelPath))
        {
            // The slot's pointer before anything of it is read: the model is loaded only after the rows were read and checked, and a
            // promotion in between would answer with one experiment's model under another's name and schema (ProductionMoved).
            productionSlot = modelRegistry.GetProductionPath(resolvedModelName);
            slotPointer = ProductionSlot.State(productionSlot);

            // Auto-load production model for the specified model name
            var productionModel = await modelRegistry.GetProductionAsync(resolvedModelName, CancellationToken.None);

            if (productionModel == null)
            {
                ErrorConsole.Error(
                    $"No production model found for '[cyan]{resolvedModelName}[/]'.",
                    $"Train and promote a model first: [blue]mloop train --name {resolvedModelName}[/] — or predict with a candidate: [blue]--experiment <exp-id>[/]");
                return null;
            }

            resolvedModelPath = fileSystem.CombinePath(productionModel.ModelPath, ExperimentLayout.ModelFileName);
            experimentId = productionModel.ExperimentId;

            AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
            AnsiConsole.MarkupLine($"[green]>[/] Using production model: [cyan]{productionModel.ExperimentId}[/]");

            if (!await ReadExperimentAsync(experimentId))
            {
                WarningConsole.Warn($"The record of the experiment in production ({ExperimentLayout.ModelsDirectory}/{resolvedModelName}/" +
                    $"{ExperimentLayout.StagingDirectory}/{experimentId}) is not there, so the columns the model was trained on are unknown and the data is scored as it reads: " +
                    "a model trained with some columns left out fails, and a classifier's label names are lost. Put that folder's config.json and metadata.json back, or promote a model again " +
                    "- a promotion now keeps the record with the model.");
            }
        }
        else
        {
            // Use specified model path
            resolvedModelPath = ProjectPaths.Resolve(modelPath, projectRoot);

            if (!File.Exists(resolvedModelPath))
            {
                ErrorConsole.Error($"Model file not found: {resolvedModelPath}");
                return null;
            }

            AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
            ValueLine.Write("[green]>[/] Using model file: ", Path.GetRelativePath(projectRoot, resolvedModelPath));

            // What the model was trained on is in its experiment record, not in the file: beside it when it sits in an experiment
            // folder (this project's or a copy kept elsewhere), or the experiment a production slot points at. Without it the
            // data is scored as it reads - the label names of a classifier are lost (True/False for yes/no) and a categorical
            // column or a changed column type can fail or score wrongly.
            var record = await ExperimentRecordLocation.FindAsync(resolvedModelPath);
            var recordRead = record is not null && await ReadRecordAsync(
                () => experimentStore.LoadFromDirectoryAsync(record.Directory, resolvedModelName, record.ExperimentId));
            if (recordRead)
            {
                // The experiment's id names it for logging, shadow comparison and forecast replay, which look it up in this project:
                // a record that is not this project's experiment gives the columns, label and task, and no id.
                if (record!.ExperimentDirectory is { } own && ProjectPaths.IsSame(own, experimentStore.GetExperimentPath(resolvedModelName, record.ExperimentId)))
                    experimentId = record.ExperimentId;
                else
                    ValueLine.Write("[green]>[/] Training schema: ", Path.GetRelativePath(projectRoot, record.Directory));
            }
            else
            {
                WarningConsole.Warn($"'{Path.GetFileName(resolvedModelPath)}' is not in an experiment folder, and no experiment record is beside it, so the " +
                    "columns it was trained on are unknown and the data is scored as it reads (a classifier's label names are lost, and a categorical column or a changed column type can fail or " +
                    "score wrongly). Predict with --experiment <exp-id>, or keep the model in its experiment folder.");
            }
        }

        return new PredictModel(resolvedModelPath, experimentId, trainedSchema, configLabelColumn, taskType, preserveColumns, interval, inputContract)
        {
            ProductionSlot = productionSlot,
            SlotPointer = slotPointer,
            Panel = panel,
        };
    }

    /// <summary>
    /// Whether production was replaced since <paramref name="model"/> was resolved — said, and then nothing of this run may be given:
    /// its experiment, schema and name were read at the start and its model file later, so they may be of two promotions. Asked after
    /// the model was loaded and before any answer is written or logged. Always false for a model named by experiment or file.
    /// </summary>
    private static bool ProductionMoved(PredictModel model)
    {
        if (model.ProductionSlot is not { } slot || ProductionSlot.Unchanged(slot, model.SlotPointer))
            return false;
        ErrorConsole.Error(
            $"Production changed while this run predicted (it started with {model.ExperimentId ?? "no experiment"}): its answers " +
            "could be one experiment's model under another's name and schema, so none are given.",
            "Run it again, or predict with --experiment <exp-id> to name the model.");
        return true;
    }

    /// <summary>The file to predict over: the argument, or datasets/predict.csv; for a classifier of pictures, a folder of pictures
    /// or one picture becomes its table. Null after an error was shown.</summary>
    internal static string? ResolveDataFile(string? dataFile, string projectRoot, string? taskType, FileSystemManager fileSystem, MLoopConfig? userConfig)
    {
        // Resolve data file path (Convention: datasets/predict.csv)
        string resolvedDataFile;

        if (string.IsNullOrEmpty(dataFile))
        {
            // data.predict of mloop.yaml, else datasets/predict.csv
            var found = ProjectDataFiles.Resolve(DatasetRole.Predict, userConfig, projectRoot, new DatasetDiscovery(fileSystem));

            if (found.Path == null)
            {
                ErrorConsole.Error(
                    Markup.Escape(found.NotFoundMessage(DatasetRole.Predict, "data file")),
                    "Create datasets/predict.csv, set data.predict in mloop.yaml, or specify a file: mloop predict <data-file>");
                return null;
            }

            resolvedDataFile = found.Path;
            ValueLine.Write("[green]>[/] Auto-detected: ", Path.GetRelativePath(projectRoot, resolvedDataFile));
        }
        else
        {
            // Validate explicit data file
            resolvedDataFile = ProjectPaths.Resolve(dataFile, projectRoot);

            var onePicture = File.Exists(resolvedDataFile) && ImageDirectoryLoader.IsSupportedImage(resolvedDataFile);
            if ((onePicture || Directory.Exists(resolvedDataFile))
                && TaskTypes.Canonical(taskType) == "image-classification")
            {
                // Pictures are what an image model is asked about — a folder of them, or one; the table it scores
                // (one ImagePath per row) is built here rather than by the user.
                IReadOnlyList<string> images = onePicture
                    ? [Path.GetFullPath(resolvedDataFile)]
                    : ImageDirectoryLoader.ListImages(resolvedDataFile);
                if (images.Count == 0)
                {
                    ErrorConsole.Error(Markup.Escape($"No images found under {resolvedDataFile} (looked in subfolders too)."),
                        $"Put pictures in it ({ImageDirectoryLoader.SupportedExtensionList}), or name a picture or another folder: mloop predict <image-or-folder>");
                    return null;
                }
                ValueLine.Write("[green]>[/] Images: ", onePicture
                    ? Path.GetFileName(resolvedDataFile)
                    : $"{images.Count:N0} under {Path.GetFileName(Path.TrimEndingDirectorySeparator(resolvedDataFile))}");
                resolvedDataFile = ImageDirectoryLoader.WriteImageTable(images);
            }
            else if (!TabularDataFile.Exists(resolvedDataFile))
            {
                var cause = Markup.Escape(BuildMissingDataFileMessage(resolvedDataFile));
                if (Directory.Exists(resolvedDataFile))
                {
                    // A directory at this path is a wrong-type mismatch, not a wrong-location
                    // one — the path resolution rule below doesn't explain what to do about it.
                    ErrorConsole.Error(cause);
                }
                else
                {
                    ErrorConsole.Error(cause, ErrorConsole.PathNotFoundTip(projectRoot));
                }
                return null;
            }
        }

        return resolvedDataFile;
    }

    /// <summary>Where the predictions are written; the directory is created.</summary>
    private static async Task<string> ResolveOutputPathAsync(
        string? output, string projectRoot, string resolvedModelName, FileSystemManager fileSystem)
    {
        // Resolve output path (Convention: predictions/<model>-predictions-<timestamp>.csv)
        string resolvedOutputPath;

        if (string.IsNullOrEmpty(output))
        {
            var predictionsDir = fileSystem.CombinePath(projectRoot, ProjectLayout.PredictionsDirectory);
            await fileSystem.CreateDirectoryAsync(predictionsDir, CancellationToken.None);

            resolvedOutputPath = ProjectLayout.AvailablePredictionPath(
                predictionsDir, resolvedModelName, ProjectLayout.PredictionKind.Rows, DateTimeOffset.Now);
        }
        else
        {
            resolvedOutputPath = ProjectPaths.Resolve(output, projectRoot);

            // Create output directory if needed
            var outputDir = Path.GetDirectoryName(resolvedOutputPath);
            if (!string.IsNullOrEmpty(outputDir) && !Directory.Exists(outputDir))
            {
                await fileSystem.CreateDirectoryAsync(outputDir, CancellationToken.None);
            }
        }

        return resolvedOutputPath;
    }

    /// <summary>The refusal naming the pictures an image table lists that cannot be read, or <c>null</c> when all can (or the
    /// table has no picture column, which the schema check reports).</summary>
    internal static async Task<string?> UnreadableListedPicturesAsync(string table)
    {
        var rows = await new MLoop.Core.Data.CsvHelperImpl().ReadAsync(table);
        return rows.Count > 0 && rows[0].ContainsKey(ImageDirectoryLoader.ImagePathColumn)
            ? MLoop.Core.Data.PictureFiles.Unreadable(rows.Select(row => row[ImageDirectoryLoader.ImagePathColumn]))
            : null;
    }

    /// <summary>
    /// The rows the model reads: any format as a table, UTF-8, multi-line fields flattened, the schema validated against
    /// the training data, and the project's preprocessing steps applied. Null after an error was shown.
    /// </summary>
    /// <returns>The rows as the model reads them, and as they were sent: those are logged, as the server logs them, because the steps are applied again to
    /// whatever is made of the log (a retraining file, a reading of drift).</returns>
    private static async Task<(string Prepared, string Sent)?> PrepareRowsAsync(
        string resolvedDataFile, string? records, string resolvedModelName, string? experimentId, string? taskType, InputSchemaInfo? trainedSchema,
        FileSystemManager fileSystem, ProjectDiscovery projectDiscovery)
    {
        // A data file in another format (Parquet, Excel, JSON, TSV) is read as a table from here on.
        var shownAs = Path.GetFileName(Path.TrimEndingDirectorySeparator(resolvedDataFile));
        resolvedDataFile = await TabularDataFile.AsCsvAsync(resolvedDataFile, records);

        // Ensure UTF-8 encoding for prediction data (same as training)
        var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(resolvedDataFile);
        if (detection.WasConverted && detection.EncodingName != "UTF-8")
        {
            AnsiConsole.MarkupLineInterpolated($"[green]>[/] Converted {detection.EncodingName} → UTF-8: [cyan]{Path.GetFileName(resolvedDataFile)}[/]");
            resolvedDataFile = convertedPath;
        }

        // Flatten multi-line quoted fields in data rows (RFC 4180 multiline support)
        resolvedDataFile = CsvDataLoader.FlattenMultiLineQuotedFields(resolvedDataFile, CoreNarration.Sink);

        // Flatten multi-line quoted headers (same as training)
        resolvedDataFile = CsvDataLoader.FlattenMultiLineHeaders(resolvedDataFile, CoreNarration.Sink);

        // Cells without the white space around them, and as many in a row as the header names, as every command that scores a file reads it
        resolvedDataFile = PlainCells.Fitted(resolvedDataFile, taskType, out var uneven);
        if (uneven is not null)
            WarningConsole.WarnText(uneven);

        AnsiConsole.WriteLine();

        // Validate schema before prediction
        var validator = new SchemaValidator(fileSystem, projectDiscovery);
        var validationResult = await validator.ValidateAsync(resolvedDataFile, resolvedModelName, experimentId, shownAs);

        if (!validationResult.IsValid)
        {
            SchemaValidationReport.Refuse(validationResult, "prediction data");
            return null;
        }

        // Warnings survive a passing validation, deliberately: a column that changed type is
        // not a missing column, and the failure it causes downstream names a feature vector's
        // width rather than the column. WarningConsole so a --json consumer gets the same
        // finding as a `warning` event, not only the human at the terminal.
        foreach (var warning in validationResult.Warnings)
            WarningConsole.Warn(Markup.Escape(warning));

        AnsiConsole.MarkupLine("[green]>[/] Schema validation passed");
        AnsiConsole.WriteLine();

        var sent = resolvedDataFile;
        // The steps training applied to its file. A file that cannot be read as mloop.yaml is an error: it says whether a production model
        // that changed is refused.
        var config = await new ConfigLoader(fileSystem, projectDiscovery).LoadUserConfigAsync();
        // A model file without its experiment's record: the steps the project declares for the model are what is left to go by.
        var schema = trainedSchema ?? new InputSchemaInfo
        {
            Columns = [],
            CapturedAt = default,
            DeclaredPrepSteps = config.Models.TryGetValue(resolvedModelName, out var modelDef) && modelDef.Prep is { Count: > 0 } prep
                ? PrepRouter.ForScoring(prep, null) : null,
        };
        JoinedTable.Locate(schema.DeclaredPrepSteps, projectDiscovery.FindRoot());
        try
        {
            var notes = new List<string>();
            var prepared = ScoringPrep.Apply(resolvedDataFile, schema, taskType, notes: notes);
            if (prepared != resolvedDataFile)
                AnsiConsole.MarkupLine("[green]>[/] Prepared as the training data was (prep steps)");
            foreach (var note in notes)
                WarningConsole.WarnText(note);
            resolvedDataFile = prepared;
        }
        catch (InvalidDataException ex)
        {
            ErrorConsole.Error(Markup.Escape(ex.Message));
            return null;
        }

        return (resolvedDataFile, sent);
    }

    /// <summary>
    /// <c>--json</c>: structured predictions through the shared PredictionService (the same path as the /predict API),
    /// written to stdout with the conformal band and normalized confidence. Bypasses the CSV output.
    /// </summary>
    private static async Task<int> PredictAsJsonAsync(
        string resolvedDataFile, string sentRows, PredictModel model, bool logPredictions, string projectRoot, string resolvedModelName,
        UnknownValueStrategy unknownStrategy, IReadOnlyList<string[]> forecastRows, int? topClasses = null)
    {
        var (resolvedModelPath, experimentId, trainedSchema, configLabelColumn, taskType, _, interval, _) = model;
        // A model of many series answers the rows made from their history as the regression it was trained by; read back below.
        if (model.Panel is not null)
            taskType = "regression";

        if (trainedSchema is null || string.IsNullOrEmpty(taskType))
        {
            ErrorConsole.Error("--json requires a trained schema/task (train and promote a model first).");
            return 1;
        }

        var jsonRows = PredictionEngine.LoadCsvAsRows(
            resolvedDataFile, trainedSchema, LabelColumnToExcludeFromRows(taskType, configLabelColumn));
        PredictionResult jsonResult;
        try
        {
            jsonResult = new PredictionEngine().PredictWithService(
                jsonRows, trainedSchema, resolvedModelPath, taskType, configLabelColumn, interval, unknownStrategy);
        }
        catch (ArgumentException ex) when (unknownStrategy == UnknownValueStrategy.Error)
        {
            // The caller asked for a refusal on an unseen value (--unknown-strategy error): say it as the file path does.
            ErrorConsole.Error(Markup.Escape(ex.Message));
            return 1;
        }

        var modelSha256 = ModelFingerprint.Of(resolvedModelPath).Sha256;
        if (ProductionMoved(model))
            return 1;

        // --log under --json logs as `POST /predict` does, and each row carries the id it was logged
        // under — the id `mloop feedback add` takes. Before, this branch returned before logging.
        var jsonPredictions = model.Panel is { } panel ? MLoop.Core.Forecasting.PanelRows.ReadBack(panel, forecastRows, jsonResult.Rows) : jsonResult.Rows;
        if (logPredictions && jsonPredictions.Count == jsonRows.Length)
        {
            jsonPredictions = [.. await ServedPredictionLog.LogAsync(
                new FilePredictionLogger(projectRoot), resolvedModelName, experimentId ?? "unknown",
                await RowsSentAsync(sentRows, resolvedDataFile, jsonRows.Length) ?? jsonRows, jsonPredictions)];
        }
        else if (logPredictions)
        {
            WarningConsole.Warn($"These predictions were not logged: {jsonPredictions.Count} answers for {jsonRows.Length} rows.");
        }
        // Trimmed after logging: the log keeps the answer as it was given.
        if (topClasses is { } count)
            jsonPredictions = TopClasses.Keep(jsonPredictions, count);

        // An answer about a picture names it: a folder is read in an order its reader did not choose.
        if (TaskTypes.Canonical(taskType) == "image-classification" && jsonPredictions.Count == jsonRows.Length)
            jsonPredictions = [.. jsonPredictions.Select((row, i) => row with
            {
                ImagePath = jsonRows[i].TryGetValue(ImageDirectoryLoader.ImagePathColumn, out var picture) ? picture?.ToString() : null
            })];

        var payload = new
        {
            model = resolvedModelName,
            // Which model answered: the consumer comparing a candidate with production keys
            // the two documents by it.
            experimentId,
            // The same model beyond this project: an experiment id is unique only inside it.
            modelSha256,
            task = model.Panel is null ? jsonResult.TaskType : MLoop.Core.Forecasting.PanelRows.Task,
            count = jsonPredictions.Count,
            predictions = jsonPredictions,
            warnings = JsonOutputScope.Warnings is { } reported ? [.. reported, .. jsonResult.Warnings ?? []] : jsonResult.Warnings,
            inputContractUnchecked = model.Unchecked,
        };
        StreamedJson.WriteLine(Console.Out, payload, PredictJsonOptions);
        return 0;
    }
}
