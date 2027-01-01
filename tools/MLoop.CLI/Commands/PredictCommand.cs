using System.CommandLine;
using System.Globalization;
using System.Text.Json;
using CsvHelper;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.TimeSeries;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Extensibility.Preprocessing;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;
using static MLoop.Core.Prediction.CategoricalMapper;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop predict - Makes predictions using production model or specified model
/// </summary>
public static partial class PredictCommand
{
    public static Command Create()
    {
        var dataFileArg = new Argument<string?>("data-file")
        {
            Description = "Path to prediction data (defaults to datasets/predict.csv if omitted)",
            Arity = ArgumentArity.ZeroOrOne
        };

        var nameOption = new Option<string?>("--name", "-n")
        {
            Description = $"Model name (default: '{ConfigDefaults.DefaultModelName}')"
        };

        var modelPathOption = new Option<string?>("--model", "-m")
        {
            Description = "Path to model file (overrides production model)"
        };

        var experimentOption = new Option<string?>("--experiment", "-e")
        {
            Description = "Predict with this experiment (e.g. a staging candidate) instead of production — a shadow prediction; production is unchanged"
        };

        var outputOption = new Option<string?>("--output", "-o")
        {
            Description = "Output path for predictions (defaults to a time-stamped CSV named for the model, in predictions/)"
        };

        var unknownStrategyOption = new Option<string>("--unknown-strategy")
        {
            Description = $"Strategy for handling unknown categorical values: {string.Join(", ", UnknownValueStrategies.Names.Select(n => n == "auto" ? "auto (default)" : n))}",
            DefaultValueFactory = _ => "auto"
        };

        var logOption = new Option<bool>("--log")
        {
            Description = "Log predictions to .mloop/logs/ for monitoring and analysis"
        };

        var includeFeaturesOption = new Option<bool>("--include-features")
        {
            Description = "Include original feature columns in prediction output (default: true)",
            DefaultValueFactory = _ => true
        };

        var scoreThresholdOption = new Option<double?>("--score-threshold")
        {
            Description = "Object detection: report only boxes with at least this confidence, 0 to 1 (default 0.5). A detector trained since " +
                          "0.05 keeps every box down to 0.05, so a lower value shows boxes a not-yet-confident detector finds; a model trained before keeps only boxes of 0.5 and over"
        };

        var saveImagesOption = new Option<string?>("--save-images")
        {
            Description = "Object detection and image anomaly: also write a copy of each picture into this folder with what was found drawn " +
                          "on it — the boxes with their labels and scores, or a heat map of how far each part of the picture is from normal, the farthest part outlined"
        };

        var inputContractOption = new Option<string?>("--input-contract")
        {
            Description = "How the rows were prepared, by the name given to 'mloop train --input-contract'. Refused when the model was trained under another one; " +
                          "answered with a warning when only one of the two names a contract"
        };

        var topClassesOption = new Option<int?>("--top-classes")
        {
            Description = "With --json, a classifier answers each row with only its this many most probable classes (the predicted label always " +
                          "among them); 0 leaves the class probabilities out. A label of hundreds of classes otherwise lists them all on every row"
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit structured predictions as JSON to stdout (same schema as the /predict API, incl. normalized confidence) instead of writing a CSV. Progress goes to stderr."
        };

        var command = new Command("predict",
            "Make predictions with a trained model. The default output mixes a human-readable " +
            "summary with the results — for machine/automation consumption use --json (pure JSON " +
            "to stdout, progress on stderr) or --output <file> (CSV).");
        command.Arguments.Add(dataFileArg);
        command.Options.Add(nameOption);
        command.Options.Add(modelPathOption);
        command.Options.Add(experimentOption);
        command.Options.Add(outputOption);
        command.Options.Add(unknownStrategyOption);
        command.Options.Add(logOption);
        command.Options.Add(includeFeaturesOption);
        command.Options.Add(jsonOption);
        command.Options.Add(scoreThresholdOption);
        command.Options.Add(saveImagesOption);
        command.Options.Add(inputContractOption);
        command.Options.Add(topClassesOption);
        var recordsOption = DataFileOptions.Records();
        command.Options.Add(recordsOption);

        command.SetAction((parseResult) =>
        {
            var dataFile = parseResult.GetValue(dataFileArg);
            var name = parseResult.GetValue(nameOption);
            var modelPath = parseResult.GetValue(modelPathOption);
            var output = parseResult.GetValue(outputOption);
            var unknownStrategy = parseResult.GetValue(unknownStrategyOption)!;
            var logPredictions = parseResult.GetValue(logOption);
            var includeFeatures = parseResult.GetValue(includeFeaturesOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteAsync(dataFile, name, modelPath, output, unknownStrategy, logPredictions, includeFeatures, json, parseResult.GetValue(recordsOption), parseResult.GetValue(experimentOption), parseResult.GetValue(scoreThresholdOption), parseResult.GetValue(saveImagesOption), parseResult.GetValue(inputContractOption), parseResult.GetValue(topClassesOption));
        });

        return command;
    }

    // camelCase, null fields omitted — matches the /predict API's field names so the two structured
    // outputs share one schema (the single-source goal); consumers key by name and tolerate absent fields.
    private static readonly JsonSerializerOptions PredictJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
    };

    /// <summary>
    /// <c>--json</c> answers on stdout instead of writing the CSV, so a file named beside it would be left unwritten without a
    /// word - exit 0, the JSON, and nothing at the path. The two are alternatives (the command's description says "<c>--json</c>
    /// or <c>--output</c>"), so the pair is refused where <c>--json</c> bypasses the file. Image anomaly takes both and says what
    /// each does, and is not asked.
    /// </summary>
    /// <summary>
    /// Where a forecast is written: the file the caller named with <c>--output</c> (relative to the project), or else the
    /// conventional name under <c>predictions/</c>. It used to be the conventional name always - a path given was accepted
    /// and ignored, the forecast landing somewhere the caller was not looking.
    /// </summary>
    internal static string ForecastOutputPath(string? output, string projectRoot, string modelName, DateTimeOffset at)
        => !string.IsNullOrEmpty(output)
            ? ProjectPaths.Resolve(output, projectRoot)
            : ProjectLayout.AvailablePredictionPath(
                Path.Combine(projectRoot, ProjectLayout.PredictionsDirectory), modelName, ProjectLayout.PredictionKind.Forecast, at);

    private static bool OutputBesideJsonRefused(string? output)
    {
        if (string.IsNullOrEmpty(output))
            return false;
        ErrorConsole.Error(
            "--output and --json cannot be used together: --json answers on stdout instead of writing a file.",
            "Drop --output to read the predictions as JSON, or drop --json to write them to the file.");
        return true;
    }

    private static async Task<int> ExecuteAsync(
        string? dataFile,
        string? modelName,
        string? modelPath,
        string? output,
        string unknownStrategy,
        bool logPredictions,
        bool includeFeatures,
        bool json = false,
        string? records = null,
        string? experiment = null,
        double? scoreThreshold = null,
        string? saveImages = null,
        string? inputContract = null,
        int? topClasses = null)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = json ? new JsonOutputScope() : null;

        try
        {
            // A strategy name that is none of the four used to be read as `auto`; it is refused before anything is loaded.
            if (UnknownValueStrategies.Refusal(unknownStrategy) is { } unknownStrategyRefusal)
            {
                ErrorConsole.Error(Markup.Escape(unknownStrategyRefusal));
                return 1;
            }
            if (topClasses is not null && (!json || topClasses < 0))
            {
                ErrorConsole.Error(topClasses < 0
                    ? $"--top-classes must be a whole number from 0 (0 leaves the class probabilities out), got {topClasses}."
                    : "--top-classes shapes the rows of --json; the CSV file has a column per class. Add --json, or leave --top-classes out.");
                return 1;
            }
            if (InputContract.Refusal(inputContract, "--input-contract") is { } contractError)
            {
                ErrorConsole.Error(Markup.Escape(contractError));
                return 1;
            }

            // Initialize components
            var fileSystem = new FileSystemManager();
            var projectDiscovery = new ProjectDiscovery(fileSystem);

            // Find project root
            string projectRoot;
            try
            {
                projectRoot = projectDiscovery.FindRoot();
            }
            catch (InvalidOperationException)
            {
                ErrorConsole.Error(
                    ProjectDiscovery.NotInsideProjectCause,
                    ProjectDiscovery.NotInsideProjectGuidance);
                return 1;
            }

            if (OutputFileGuard.Refuses(dataFile is null ? null : ProjectPaths.Resolve(dataFile, projectRoot), output, projectRoot))
                return 1;

            // Resolve model name (defaults to "default")
            var resolvedModelName = MLoop.Core.Storage.ModelName.Resolve(modelName);

            // The model to predict with, and what its experiment record says it was trained on.
            var model = await ResolveModelAsync(modelPath, experiment, resolvedModelName, projectRoot, fileSystem, projectDiscovery);
            if (model is null)
                return 1;

            // Rows prepared under another input contract than the model's would be answered wrongly without an error: refused.
            // When only one side names a contract, answered with a warning — as POST /predict does.
            var contract = InputContract.Compare(inputContract, model.InputContract);
            var answering = model.ExperimentId is { } answeringId ? $"experiment {answeringId}" : $"model '{Path.GetFileName(model.ModelPath)}'";
            if (contract.RefusalFor(answering) is { } contractRefusal)
            {
                ErrorConsole.Error(Markup.Escape(contractRefusal));
                return 1;
            }
            if (contract.WarningFor(answering) is { } contractWarning)
                WarningConsole.WarnText(contractWarning);
            model = model with { Unchecked = contract.AsUnchecked };
            var (resolvedModelPath, experimentId, trainedSchema, configLabelColumn, taskType, preserveColumns, interval, _) = model;
            // Every answer below is given only if production did not move while this run read it (ProductionMoved).
            bool productionMoved() => ProductionMoved(model);
            // A model of many series answers the rows made from a history as the regression it was trained by.
            if (model.Panel is not null)
                taskType = "regression";

            if (topClasses is not null && !TopClasses.Applies(taskType))
            {
                ErrorConsole.Error($"--top-classes applies to a classifier's class probabilities; this model's task is {taskType}.");
                return 1;
            }

            if (saveImages is not null && TaskTypes.Canonical(taskType) is not ("object-detection" or "image-anomaly"))
            {
                ErrorConsole.Error(
                    $"--save-images draws what object detection and image anomaly find on their pictures; this model's task is {taskType ?? "unknown"}.",
                    "Run it again without --save-images.");
                return 1;
            }

            // Forecasting: generate future predictions without input data. The forecast is horizon-based
            // (stateful SSA replaying the training series), so it exits here before the row-oriented
            // paths — including the --json PredictionService route, which would silently no-op.
            if (taskType != null && taskType.Equals("forecasting", StringComparison.OrdinalIgnoreCase))
            {
                if (json)
                    return OutputBesideJsonRefused(output)
                        ? 1
                        : await PredictForecastingJsonAsync(resolvedModelPath, resolvedModelName, experimentId, productionMoved, model.Unchecked);

                var forecastOutputPath = ForecastOutputPath(output, projectRoot, resolvedModelName, DateTimeOffset.Now);
                return await PredictForecastingAsync(resolvedModelPath, forecastOutputPath, experimentId, productionMoved);
            }

            // A deep-learning task needs its native runtime. Whether it is there is asked here; it is loaded later, once the
            // input has been read — some libraries write to the console as they load, and a refusal's screen is the refusal alone.
            if (MLoop.Core.Runtime.RuntimeManager.ObstacleForModel(taskType, resolvedModelPath) is { } obstacle)
            {
                ErrorConsole.Error($"{obstacle.Message} {obstacle.Hint}");
                return 1;
            }

            // Object detection predicts over images (a folder of them, one image, or a COCO/YOLO dataset's
            // pictures) and emits detections (boxes + labels + scores) as JSON, so it bypasses the
            // CSV-oriented resolution, schema validation, preprocessing, and categorical mapping below.
            if (taskType != null && taskType.Equals("object-detection", StringComparison.OrdinalIgnoreCase))
            {
                if (scoreThreshold is { } asked && !DetectionScoreThreshold.IsValid(asked))
                {
                    ErrorConsole.Error($"--score-threshold must be above 0 and at most 1, got {asked.ToString(System.Globalization.CultureInfo.InvariantCulture)}.");
                    return 1;
                }

                if (json && OutputBesideJsonRefused(output))
                    return 1;

                return await PredictObjectDetectionAsync(
                    projectRoot, resolvedModelPath, dataFile, output, resolvedModelName, configLabelColumn, fileSystem,
                    scoreThreshold ?? DetectionScoreThreshold.Default, json, experimentId, saveImages, productionMoved, model.Unchecked);
            }

            if (scoreThreshold is not null)
            {
                ErrorConsole.Error("--score-threshold applies to object detection; this model's task is " + taskType + ".");
                return 1;
            }

            // Image anomaly scores pictures against the bank beside the model: no table, schema or categories.
            if (taskType != null && TaskTypes.Canonical(taskType) == "image-anomaly")
                return await ImageAnomalyCli.PredictAsync(
                    projectRoot, resolvedModelPath, experimentId, dataFile, output, resolvedModelName, json, fileSystem, saveImages, productionMoved);

            // Resolve data file path (Convention: datasets/predict.csv)
            // Read mloop.yaml only when it can matter: no file was named, so data.predict may name one.
            var userConfig = string.IsNullOrEmpty(dataFile)
                ? await new ConfigLoader(fileSystem, projectDiscovery).LoadUserConfigAsync()
                : null;
            var resolvedDataFile = ResolveDataFile(dataFile, projectRoot, taskType, fileSystem, userConfig);
            if (resolvedDataFile is null)
                return 1;

            // Resolve output path (Convention: predictions/<model>-predictions-<timestamp>.csv)
            var resolvedOutputPath = await ResolveOutputPathAsync(output, projectRoot, resolvedModelName, fileSystem);

            // Many series: the file is their history, and the model answers rows made from it at its last date, one a series and a step.
            string? panelRows = null;
            IReadOnlyList<string[]> forecastRows = [];
            if (model.Panel is { } panel)
            {
                // What is logged is a row and its answer, for feedback to name: a forecast's input is its series' whole history.
                if (logPredictions)
                {
                    ErrorConsole.Error("--log does not apply to a forecast of many series: its input is their history, not a row for each answer.", "Run it again without --log.");
                    return 1;
                }
                panelRows = Path.Combine(Path.GetTempPath(), "mloop-panel-" + Guid.NewGuid().ToString("N") + ".csv");
                (var origin, forecastRows) = MLoop.Core.Forecasting.PanelRows.ForecastRows(
                    MLoop.Core.Forecasting.PanelRows.Read(await ScoringTable.OpenAsync(resolvedDataFile, model.TaskType, WarningConsole.WarnText, records), panel), panel);
                MLoop.Core.Forecasting.PanelRows.Write(panelRows, panel, forecastRows);
                AnsiConsole.MarkupLine($"[green]>[/] Forecasting {panel.Horizon} steps after {origin}: {forecastRows.Count:N0} rows of series and steps");
                resolvedDataFile = panelRows;
            }

            // Any format as a table, UTF-8, flattened, validated against the training schema, preprocessed.
            var preparedRows = await PrepareRowsAsync(
                resolvedDataFile, records, resolvedModelName, experimentId, taskType, trainedSchema, fileSystem, projectDiscovery);
            if (preparedRows is null)
                return 1;
            (resolvedDataFile, var sentRows) = preparedRows.Value;

            // A classifier's loader reads a picture it cannot open as nothing and still answers, so the pictures the table
            // names — one the user wrote, or the one built from a folder — are read first.
            if (TaskTypes.Canonical(taskType) == "image-classification"
                && await UnreadableListedPicturesAsync(resolvedDataFile) is { } unreadablePictures)
            {
                ErrorConsole.Error(Markup.Escape(unreadablePictures), MLoop.Core.Data.PictureFiles.UnreadableHint);
                return 1;
            }

            // Every model load from here on deserializes native parameters. No-op for tasks with no native runtime.
            MLoop.Core.Runtime.RuntimeManager.EnsureRuntimeForModel(taskType, resolvedModelPath);

            // pre-predict hooks see the table this run is about to score, and a refusal means nothing is scored.
            if (await BatchCommandHooks.RefusalAsync(MLoop.Extensibility.Hooks.HookType.PrePredict, projectRoot, resolvedModelName,
                    experimentId, taskType, configLabelColumn, resolvedDataFile, resolvedModelPath) is { } hookRefusal)
            {
                ErrorConsole.Error(Markup.Escape($"No predictions were made: a pre-predict hook refused the input — {hookRefusal}"));
                return 1;
            }

            // Parse unknown value strategy
            var strategy = UnknownValueStrategies.Parse(unknownStrategy) ?? UnknownValueStrategy.Auto;

            // Warn for specialized prediction formats
            if (taskType != null && taskType.Equals("time-series-anomaly", StringComparison.OrdinalIgnoreCase))
            {
                AnsiConsole.MarkupLine("[yellow]Note:[/] Time-series anomaly predictions output specialized format.");
                AnsiConsole.WriteLine();
            }

            // --json: route structured predictions through the shared PredictionService (the same path as
            // the /predict API) and emit them to stdout, so mloop-mcp and other consumers get the conformal
            // band and normalized confidence instead of parsing CSV/Spectre text. Bypasses the CSV output.
            if (json)
                return OutputBesideJsonRefused(output)
                    ? 1
                    : await PredictAsJsonAsync(resolvedDataFile, sentRows, model, logPredictions, projectRoot, resolvedModelName, strategy, forecastRows, topClasses);

            // A row with nothing to answer from is refused here as it is for --json and the server, before anything is written.
            if (trainedSchema != null && taskType != null
                && MLoop.Core.Prediction.InputRowCheck.RequireOfFile(
                    PredictionEngine.ReadCsvRows(resolvedDataFile, trainedSchema, LabelColumnToExcludeFromRows(taskType, configLabelColumn)),
                    trainedSchema, taskType) == 0)
            {
                // No rows have no answers, as for --json. The file is written all the same: an earlier one in its place would be read as them.
                await File.WriteAllTextAsync(resolvedOutputPath, "");
                WarningConsole.Warn($"The file has no rows to predict: {Path.GetRelativePath(projectRoot, resolvedOutputPath)} is empty.");
                return 0;
            }

            // Make predictions with progress
            int predictedCount = 0;

            await AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .StartAsync("[yellow]Making predictions...[/]", async ctx =>
                {
                    var predictionEngine = new PredictionEngine();

                    predictedCount = await predictionEngine.PredictAsync(
                        resolvedModelPath,
                        resolvedDataFile,
                        resolvedOutputPath,
                        trainedSchema,
                        strategy,
                        CancellationToken.None,
                        configLabelColumn,
                        preserveColumns,
                        interval,
                        taskType);

                    ctx.Status("[green]Predictions complete![/]");
                });

            // The file was written by a model loaded after production was read; if production moved in between, it is taken back.
            if (ProductionMoved(model))
            {
                File.Delete(resolvedOutputPath);
                return 1;
            }

            // The rows a series detector had no window of earlier points for carry no verdict: say how many, and what to do.
            if (taskType != null && taskType.Equals("time-series-anomaly", StringComparison.OrdinalIgnoreCase)
                && PredictionEngine.CountUnjudgedRows(resolvedOutputPath) is > 0 and var notJudged)
            {
                AnsiConsole.MarkupLine(
                    $"[yellow]![/] The first {notJudged} of {predictedCount} rows were not judged: the detector needs a window of earlier points before it can say whether a point belongs to the series, so their verdict is empty. Send the series with at least {notJudged} earlier rows in front of the ones you ask about.");
            }

            // The regression's answers are written against each series' level: read back as the series' values, by series and date.
            if (model.Panel is { } readBack && panelRows is not null)
            {
                MLoop.Core.Forecasting.PanelRows.ReadBackForecasts(resolvedOutputPath, readBack, forecastRows);
                File.Delete(panelRows);
            }

            // Merge original features with predictions if requested
            if (includeFeatures && model.Panel is null)
            {
                MergeInputWithPredictions(resolvedDataFile, resolvedOutputPath, trainedSchema, taskType);
                AnsiConsole.MarkupLine("[green]>[/] Original features included in output");
            }

            // Log predictions if requested
            if (logPredictions)
            {
                await LogPredictionsAsync(
                    projectRoot,
                    resolvedModelName,
                    experimentId ?? "unknown",
                    resolvedDataFile,
                    resolvedOutputPath,
                    interval?.Confidence,
                    sentRows);

                AnsiConsole.MarkupLine($"[green]>[/] Predictions logged to: [cyan].mloop/logs/{resolvedModelName}/[/]");
            }

            AnsiConsole.WriteLine();
            AnsiConsole.Write(new Rule("[green]Predictions Complete![/]").LeftJustified());
            AnsiConsole.WriteLine();

            AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{resolvedModelName}[/]");
            AnsiConsole.MarkupLine($"[green]>[/] Predicted: [yellow]{predictedCount}[/] rows");
            ValueLine.Write("[green]>[/] Output saved to: ", Path.GetRelativePath(projectRoot, resolvedOutputPath));
            if (logPredictions)
            {
                AnsiConsole.MarkupLine($"[green]>[/] Logged to: [cyan].mloop/logs/{resolvedModelName}/[/]");
            }
            AnsiConsole.WriteLine();

            // Show prediction preview and distribution
            DisplayPredictionPreview(resolvedOutputPath, resolvedDataFile);
            DisplayPredictionDistribution(resolvedOutputPath);

            return 0;
        }
        catch (Exception ex)
        {
            // T8.3: Enhanced error messaging with actionable suggestions
            ErrorSuggestions.DisplayError(ex, "prediction");
            return 1;
        }
    }

    /// <summary>
    /// Columns the predict-time loader must keep individually addressable (not merged into the
    /// Features vector) because the trained model's per-column transforms reference them by name —
    /// the ranking group column and the recommendation user/item columns. Returns null when none
    /// apply.
    /// </summary>
    private static List<string>? BuildPreserveColumns(ExperimentConfig? config)
    {
        if (config == null) return null;
        var cols = new List<string>();
        if (!string.IsNullOrWhiteSpace(config.GroupColumn)) cols.Add(config.GroupColumn);
        if (!string.IsNullOrWhiteSpace(config.UserColumn)) cols.Add(config.UserColumn);
        if (!string.IsNullOrWhiteSpace(config.ItemColumn)) cols.Add(config.ItemColumn);
        return cols.Count > 0 ? cols : null;
    }

    internal static void MergeInputWithPredictions(string inputPath, string outputPath, InputSchemaInfo? schema, string? task = null)
    {
        string? labelColumn = null;
        // A time-series detector's "label" is the series it judges: the value belongs beside its verdict, not out of the file
        // (and with a one-column series, leaving it out left a first column with no name and no cells).
        if (schema != null && !string.Equals(task, "time-series-anomaly", StringComparison.OrdinalIgnoreCase))
        {
            labelColumn = schema.Columns.FirstOrDefault(c => c.Purpose == "Label")?.Name;
        }

        var inputLines = File.ReadAllLines(inputPath, System.Text.Encoding.UTF8);
        var predLines = File.ReadAllLines(outputPath, System.Text.Encoding.UTF8);

        if (inputLines.Length < 2 || predLines.Length < 2) return;

        var inputHeaders = CsvFieldParser.ParseFields(inputLines[0]);
        int labelIdx = labelColumn != null ? Array.IndexOf(inputHeaders, labelColumn) : -1;

        // Column indices to keep (exclude label)
        var keepIndices = Enumerable.Range(0, inputHeaders.Length)
            .Where(i => i != labelIdx)
            .ToList();

        using var writer = new StreamWriter(outputPath, false, new System.Text.UTF8Encoding(true));

        // Header: features + predictions
        var featureHeaders = keepIndices.Select(i => CsvFieldParser.Quote(inputHeaders[i]));
        writer.WriteLine(string.Join(",", featureHeaders.Append(predLines[0])));

        // Data rows, paired with the predictions by position: a blank line of the input is no row and has no prediction,
        // so it is left out or every row after it is written beside the prediction of the one before
        var inputRows = inputLines.Skip(1).Where(line => TableRows.IsRow(line, inputHeaders.Length)).ToList();
        for (int r = 0; r < Math.Min(inputRows.Count, predLines.Length - 1); r++)
        {
            var fields = CsvFieldParser.ParseFields(inputRows[r]);
            var featureValues = keepIndices.Select(i => i < fields.Length ? CsvFieldParser.Quote(fields[i]) : "");
            writer.WriteLine(string.Join(",", featureValues.Append(predLines[r + 1])));
        }
    }


    /// <summary>
    /// Builds an honest diagnosis when the resolved predict data path is not a readable data file.
    /// A bare "Data file not found" is misleading when the path actually exists as a directory.
    /// (An image-classification model predicts over a folder of images and never reaches here;
    /// object detection has its own directory path.)
    /// </summary>
    internal static string BuildMissingDataFileMessage(string resolvedDataFile)
    {
        if (Directory.Exists(resolvedDataFile))
            return $"Expected a data file but got a directory: {resolvedDataFile}";

        return $"Data file not found: {resolvedDataFile}";
    }

    /// <summary>The rows of <paramref name="sentFile"/>, or null where <paramref name="preparedFile"/> is to be logged: no step prepared it, or one made rows of rows.</summary>
    private static async Task<Dictionary<string, object>[]?> RowsSentAsync(string? sentFile, string preparedFile, int prepared)
    {
        if (sentFile is null || sentFile == preparedFile)
            return null;
        var sent = new List<Dictionary<string, object>>();
        await foreach (var record in ReadRecordsAsync(sentFile))
            sent.Add(record);
        return sent.Count == prepared ? [.. sent] : null;
    }

    internal static async Task LogPredictionsAsync(
        string projectRoot,
        string modelName,
        string experimentId,
        string inputFile,
        string outputFile,
        double? intervalLevel,
        string? sentFile = null)
    {
        var logger = new FilePredictionLogger(projectRoot);

        // Read input data
        var inputRecords = new List<Dictionary<string, object>>();
        await foreach (var record in ReadRecordsAsync(inputFile))
        {
            inputRecords.Add(record);
        }
        if (await RowsSentAsync(sentFile, inputFile, inputRecords.Count) is { } sent)
            inputRecords = [.. sent];

        // Read output data (predictions)
        var predictions = new List<object>();
        var confidences = new List<double?>();
        var intervals = new List<PredictionInterval?>();
        await foreach (var dict in ReadRecordsAsync(outputFile))
        {
            predictions.Add(SelectPredictionValue(dict));
            confidences.Add(SelectConfidence(dict));
            intervals.Add(SelectInterval(dict, intervalLevel));
        }

        // Log each prediction
        var entries = new List<PredictionLogEntry>();
        var timestamp = DateTimeOffset.UtcNow;

        for (int i = 0; i < Math.Min(inputRecords.Count, predictions.Count); i++)
        {
            entries.Add(new PredictionLogEntry(
                modelName,
                experimentId,
                inputRecords[i],
                predictions[i],
                confidences[i],
                timestamp,
                Interval: intervals[i]));
        }

        if (entries.Count > 0)
        {
            await logger.LogBatchAsync(modelName, experimentId, entries);
        }
    }

    /// <summary>Columns appended by the CSV predict path that enrich, not replace, the prediction — the
    /// conformal band and the additive <c>Confidence</c> column. None of these may ever be logged as the
    /// prediction.</summary>
    private static readonly HashSet<string> EnrichmentColumns =
        new(StringComparer.OrdinalIgnoreCase) { "Confidence", "ScoreLowerBound", "ScoreUpperBound" };

    /// <summary>
    /// The row's <c>Confidence</c> column as a number, or <see langword="null"/> when the output has none or it is empty — the
    /// confidence the prediction logs hold beside the answer (the log of a served prediction already does; this one logged null
    /// whatever the file said). Read as invariant text: the file is written that way.
    /// </summary>
    /// <summary>
    /// The records of a comma-separated file with a header, each as its cells (text) by column name. This reads the file again only
    /// to log what was predicted, so a malformed quote is recovered, not refused: the prediction has already been made.
    /// </summary>
    private static async IAsyncEnumerable<Dictionary<string, object>> ReadRecordsAsync(string path)
    {
        using var reader = new StreamReader(path);
        using var csv = CsvReader.Create(reader, CsvDialect.Reader());
        await csv.ReadHeaderAsync().ConfigureAwait(false);
        var headers = csv.Headers;
        while (await csv.ReadAsync().ConfigureAwait(false))
        {
            var record = new Dictionary<string, object>(headers.Count);
            for (var i = 0; i < headers.Count; i++)
            {
                record[headers[i]] = csv.GetString(i);
            }
            yield return record;
        }
    }

    /// <summary>
    /// The interval the output row states: its <c>ScoreLowerBound</c> and <c>ScoreUpperBound</c> cells, at the level the model's
    /// band is fitted to (<paramref name="level"/> — the file carries the bounds, not the level). Null when the row has no
    /// bounds or the model states no level.
    /// </summary>
    internal static PredictionInterval? SelectInterval(IDictionary<string, object> row, double? level) =>
        TryReadCell(row, "ScoreLowerBound", out var lower) && TryReadCell(row, "ScoreUpperBound", out var upper)
            ? ServedPredictionLog.StatedInterval(lower, upper, level)
            : null;

    private static bool TryReadCell(IDictionary<string, object> row, string column, out double value)
    {
        value = 0;
        var key = row.Keys.FirstOrDefault(k => string.Equals(k, column, StringComparison.OrdinalIgnoreCase));
        return key is not null
            && double.TryParse(Convert.ToString(row[key], CultureInfo.InvariantCulture), NumberStyles.Float, CultureInfo.InvariantCulture, out value);
    }

    internal static double? SelectConfidence(IDictionary<string, object> row)
        => row.TryGetValue("Confidence", out var value)
           && double.TryParse(Convert.ToString(value, CultureInfo.InvariantCulture), NumberStyles.Float, CultureInfo.InvariantCulture, out var confidence)
           && double.IsFinite(confidence)
            ? confidence
            : null;

    /// <summary>
    /// Selects the canonical point prediction from a prediction CSV row by column NAME, not position.
    /// ML.NET emits <c>PredictedLabel</c> (classification/clustering/anomaly-detection) or a scalar
    /// <c>Score</c> (regression/ranking) as the actual prediction. A positional "last column" heuristic
    /// silently logs whichever column happens to trail — the appended <c>Confidence</c> (or, pre-change,
    /// <c>ScoreUpperBound</c> for banded regression) — corrupting the prediction logs that feed
    /// feedback/trigger/drift. When no named prediction column exists (time-series-anomaly emits a
    /// <c>Prediction</c> vector split into <c>Prediction.0/1/2</c>), fall back to the last column but skip
    /// <see cref="EnrichmentColumns"/> so an appended enrichment is never mistaken for the prediction.
    /// </summary>
    internal static object SelectPredictionValue(IDictionary<string, object> row)
    {
        foreach (var name in new[] { "PredictedLabel", "Score" })
        {
            if (row.TryGetValue(name, out var value) && value != null)
            {
                return value;
            }
        }
        return row.Where(kv => !EnrichmentColumns.Contains(kv.Key))
                  .Select(kv => kv.Value)
                  .LastOrDefault() ?? string.Empty;
    }

    /// <summary>
    /// The narrowest column this preview is willing to render, borders and padding included. Below
    /// it a cell stops being a value and becomes one character per line.
    /// </summary>
    private const int MinimumReadableColumnWidth = 14;

    /// <summary>
    /// Which of an output file's columns the preview shows, in file order, and how many it leaves out.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A prediction file carries the answer in its <i>trailing</i> columns, because the run appends
    /// them to the row it was given. A table that renders every column therefore spends the width on
    /// the user's own input and squeezes the answer to nothing: measured on this repository's churn
    /// example at 80 columns, 24 columns each got one character, every header was elided to an
    /// ellipsis, and the values ran vertically one letter per line. The output was the input, plus
    /// nothing readable.
    /// </para>
    /// <para>
    /// So the answer columns are kept unconditionally and the input columns fill whatever width is
    /// left, from the front — enough to recognize which row is which. What is dropped is what the
    /// user already has in their own file, and the count is stated rather than silently swallowed.
    /// A column is an "answer" when the input did not have it, which is a fact about these two
    /// files rather than a vocabulary this has to keep in step with the trainers.
    /// </para>
    /// </remarks>
    internal static (string[] Shown, int Omitted) SelectPreviewColumns(
        IReadOnlyList<string> outputHeaders,
        IReadOnlyCollection<string> inputHeaders,
        int consoleWidth)
    {
        var fromInput = new HashSet<string>(inputHeaders.Select(NormalizeHeader), StringComparer.OrdinalIgnoreCase);
        var answers = outputHeaders.Where(h => !fromInput.Contains(NormalizeHeader(h))).ToList();

        // Never fewer than the answers themselves: a preview that hides what was predicted has no
        // reason to exist. Beyond them, as many leading input columns as the width can carry.
        var capacity = Math.Max(consoleWidth / MinimumReadableColumnWidth, answers.Count + 1);
        var context = outputHeaders.Where(h => fromInput.Contains(NormalizeHeader(h)))
                                   .Take(Math.Max(0, capacity - answers.Count))
                                   .ToHashSet(StringComparer.Ordinal);

        var shown = outputHeaders.Where(h => context.Contains(h) || !fromInput.Contains(NormalizeHeader(h)))
                                 .ToArray();

        return (shown, outputHeaders.Count - shown.Length);
    }

    /// <summary>
    /// A header as it compares across two files — a byte-order mark written into one of them is not
    /// part of the column's name, and left in place it would make the first input column read as
    /// something the model predicted.
    /// </summary>
    private static string NormalizeHeader(string header) => header.Trim().TrimStart('﻿');

    private static void DisplayPredictionPreview(string outputPath, string inputPath)
    {
        try
        {
            var lines = File.ReadLines(outputPath).Take(6).ToList(); // header + 5 rows
            if (lines.Count < 2) return;

            var headers = CsvFieldParser.ParseFields(lines[0]);
            var inputHeaders = ReadHeaderOf(inputPath);

            var (shown, omitted) = SelectPreviewColumns(headers, inputHeaders, AnsiConsole.Profile.Width);
            var shownIndexes = shown.Select(h => Array.IndexOf(headers, h)).Where(i => i >= 0).ToArray();

            var table = new Table()
                .Border(TableBorder.Rounded)
                .BorderColor(Color.Grey)
                .Title("[bold]Prediction Preview (first 5 rows)[/]");

            foreach (var index in shownIndexes)
            {
                table.AddColumn(new TableColumn($"[bold]{Markup.Escape(NormalizeHeader(headers[index]))}[/]"));
            }

            for (int i = 1; i < lines.Count; i++)
            {
                var fields = CsvFieldParser.ParseFields(lines[i]);
                var cells = shownIndexes.Select(idx =>
                    idx < fields.Length ? Markup.Escape(fields[idx]) : "[grey]-[/]").ToArray();
                table.AddRow(cells);
            }

            AnsiConsole.Write(table);
            if (omitted > 0)
            {
                AnsiConsole.MarkupLine(
                    $"[grey]{omitted} column(s) not shown — they are in the saved file.[/]");
            }
            AnsiConsole.WriteLine();
        }
        catch
        {
            // Non-critical — skip preview on error
        }
    }

    /// <summary>
    /// The column names of a CSV, or none when the file cannot be read — in which case every output
    /// column reads as an answer and the preview shows them all, as it did before.
    /// </summary>
    private static IReadOnlyCollection<string> ReadHeaderOf(string path)
    {
        try
        {
            var header = File.ReadLines(path).FirstOrDefault();
            return header is null ? [] : CsvFieldParser.ParseFields(header);
        }
        catch
        {
            return [];
        }
    }

    /// <summary>
    /// The column whose values the distribution counts: the predicted class, or <c>-1</c> when the
    /// answer is not a class. A score (regression, ranking) has no categories to count — and falling
    /// back to the first column, as this did, counted an input column (a ranking file's query ids)
    /// under the heading "Prediction Distribution".
    /// </summary>
    internal static int DistributionColumn(string[] headers) =>
        Array.FindIndex(headers, h => h.Equals("PredictedLabel", StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// What <see cref="ReadPredictionDistribution"/> counted: the answered classes, and the rows that
    /// carry no answer at all. A time-series detector cannot judge the first rows of a series (it
    /// needs a window of earlier points), so their <c>PredictedLabel</c> is empty — counted as a
    /// class it read as a third answer beside False and True.
    /// </summary>
    internal sealed record PredictionDistribution(
        string Column, IReadOnlyList<KeyValuePair<string, int>> Classes, int Unanswered);

    /// <summary>
    /// Counts the predicted classes in an output file's lines, or <c>null</c> when there is nothing
    /// worth a chart: no class column, a score (more than 50 distinct values), or fewer than two
    /// answered classes. Rows with an empty answer are counted apart, never as a class.
    /// </summary>
    internal static PredictionDistribution? ReadPredictionDistribution(IEnumerable<string> lines)
    {
        var values = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        string[]? headers = null;
        var predIdx = 0;
        var unanswered = 0;

        foreach (var line in lines)
        {
            if (headers == null)
            {
                headers = CsvFieldParser.ParseFields(line);
                predIdx = DistributionColumn(headers);
                if (predIdx < 0) return null;
                continue;
            }

            var fields = CsvFieldParser.ParseFields(line);
            if (predIdx < fields.Length)
            {
                var val = fields[predIdx].Trim();
                if (val.Length == 0) unanswered++;
                else values[val] = values.GetValueOrDefault(val) + 1;
            }

            // Early exit if too many unique values (regression output)
            if (values.Count > 50) return null;
        }

        if (headers == null || values.Count < 2) return null;

        return new PredictionDistribution(
            headers[predIdx], values.OrderByDescending(kv => kv.Value).ToList(), unanswered);
    }

    private static void DisplayPredictionDistribution(string outputPath)
    {
        try
        {
            // Stream file instead of loading entirely into memory
            var distribution = ReadPredictionDistribution(File.ReadLines(outputPath));
            if (distribution is null) return;

            AnsiConsole.Write(new Rule($"[blue]Prediction Distribution ({distribution.Column})[/]").LeftJustified());
            AnsiConsole.WriteLine();

            // Shares are of the rows that were answered: an unjudged row is neither class.
            var total = distribution.Classes.Sum(kv => kv.Value);
            foreach (var (label, count) in distribution.Classes)
            {
                var pct = (double)count / total * 100;
                var barWidth = (int)(pct / 100 * 30);
                var bar = new string('#', Math.Max(barWidth, 1));
                AnsiConsole.MarkupLine($"  [cyan]{Markup.Escape(label),-20}[/] [yellow]{bar}[/] {count} ({pct:F1}%)");
            }

            if (distribution.Unanswered > 0)
                AnsiConsole.MarkupLine(
                    $"  [grey]{distribution.Unanswered} row(s) without an answer are not counted above.[/]");

            AnsiConsole.WriteLine();
        }
        catch
        {
            // Non-critical — skip distribution on error
        }
    }

    /// <summary>
    /// Which column to strip from the structured-predict input rows. For tabular tasks the label is
    /// the unknown-to-predict and any stale values in the input CSV must not leak into the features.
    /// For time-series tasks the "label" IS the monitored series value column — stripping it defaulted
    /// the whole series to zero and the detector silently returned an all-normal fabrication
    /// (isAnomaly=false, rawScore=0 on every row) with exit 0 (the silent-GIGO family).
    /// </summary>
    internal static string? LabelColumnToExcludeFromRows(string? taskType, string? configLabelColumn)
        => TrainingRunner.IsTimeSeriesTask(taskType) ? null : configLabelColumn;

    /// <summary>
    /// --json presenter for forecasting: emits the horizon forecast to stdout in the same payload
    /// shape as the tabular --json path, so structured consumers (mloop-mcp) get the forecast and
    /// its bounds instead of a silently ignored flag — the CLI-side half of that gap.
    /// </summary>
    private static async Task<int> PredictForecastingJsonAsync(
        string modelPath, string modelName, string? experimentId, Func<bool> productionMoved,
        UncheckedInputContract? uncheckedContract = null)
    {
        var (forecast, error) = await ForecastReplayService.ComputeForecastAsync(new MLContext(), modelPath, experimentId, WarningConsole.WarnText);
        if (forecast is null)
        {
            // AnsiConsole is rerouted to stderr in --json mode, keeping stdout pure.
            ErrorConsole.Error($"{error ?? "Forecast failed."}");
            return 1;
        }

        var modelSha256 = ModelFingerprint.Of(modelPath).Sha256;
        if (productionMoved())
            return 1;
        var payload = new
        {
            model = modelName,
            experimentId,
            modelSha256,
            task = "forecasting",
            count = forecast.ForecastedValues.Length,
            predictions = ForecastReplayService.BuildForecastRows(forecast),
            warnings = JsonOutputScope.Warnings ?? [],
            inputContractUnchecked = uncheckedContract,
        };
        StreamedJson.WriteLine(Console.Out, payload, PredictJsonOptions);
        return 0;
    }

    private static async Task<int> PredictForecastingAsync(string modelPath, string outputPath, string? experimentId, Func<bool> productionMoved)
    {
        var exitCode = 1;
        await AnsiConsole.Status()
            .Spinner(Spinner.Known.Dots)
            .StartAsync("[yellow]Generating forecast...[/]", async ctx =>
            {
                var (forecast, error) = await ForecastReplayService.ComputeForecastAsync(new MLContext(), modelPath, experimentId, WarningConsole.WarnText);
                if (forecast is null)
                {
                    var cause = Markup.Escape(error ?? "Forecast failed.");
                    if (error?.Contains("training data", StringComparison.OrdinalIgnoreCase) == true)
                        ErrorConsole.Error(cause, "Keep the original training data file in place for forecasting predict.");
                    else
                        ErrorConsole.Error(cause);
                    return;
                }
                if (productionMoved())
                    return;

                var forecastValues = forecast.ForecastedValues;
                var lowerValues = forecast.LowerBound;
                var upperValues = forecast.UpperBound;

                // Write forecast CSV
                var dir = Path.GetDirectoryName(outputPath);
                if (dir != null) Directory.CreateDirectory(dir);

                await using var writer = new StreamWriter(outputPath, false, new System.Text.UTF8Encoding(true));
                await writer.WriteLineAsync("Step,ForecastedValue,LowerBound,UpperBound").ConfigureAwait(false);
                for (int i = 0; i < forecastValues.Length; i++)
                {
                    var lower = i < lowerValues.Length ? lowerValues[i] : float.NaN;
                    var upper = i < upperValues.Length ? upperValues[i] : float.NaN;
                    await writer.WriteLineAsync($"{i + 1},{forecastValues[i]},{lower},{upper}").ConfigureAwait(false);
                }

                ctx.Status("[green]Forecast complete![/]");

                AnsiConsole.MarkupLine($"[green]>[/] Forecasted: [yellow]{forecastValues.Length}[/] steps ahead");
                ValueLine.Write("[green]>[/] Output saved to: ", outputPath);
                AnsiConsole.WriteLine();

                // Show summary table
                var table = new Table().Border(TableBorder.Rounded).BorderColor(Color.Grey);
                var confidencePct = (int)Math.Round(ForecastOutput.ConfidenceLevel * 100);
                table.AddColumn("Step");
                table.AddColumn("Forecast");
                table.AddColumn($"Lower {confidencePct}%");
                table.AddColumn($"Upper {confidencePct}%");

                var showCount = Math.Min(forecastValues.Length, 10);
                for (int i = 0; i < showCount; i++)
                {
                    var lo = i < lowerValues.Length ? lowerValues[i].ToString("F4") : "-";
                    var up = i < upperValues.Length ? upperValues[i].ToString("F4") : "-";
                    table.AddRow((i + 1).ToString(), forecastValues[i].ToString("F4"), lo, up);
                }
                if (forecastValues.Length > 10)
                    table.AddRow("...", "...", "...", "...");

                AnsiConsole.Write(table);
                exitCode = 0;
            });
        return exitCode;
    }

    /// <summary>
    /// Predicts object detections over images and writes them as JSON — labels, scores, and boxes.
    /// The input is pictures alone: a folder of them (any depth — a COCO or YOLO dataset's images
    /// included, its annotations unread), one image, or a COCO annotations file's folder. The pictures are
    /// read first; loading the model then loads the native runtime.
    /// </summary>
    private static async Task<int> PredictObjectDetectionAsync(
        string projectRoot,
        string modelPath,
        string? dataFile,
        string? output,
        string modelName,
        string? labelColumn,
        FileSystemManager fileSystem,
        double scoreThreshold,
        bool json = false,
        string? experimentId = null,
        string? saveImages = null,
        Func<bool>? productionMoved = null,
        UncheckedInputContract? uncheckedContract = null)
    {
        // Resolve the input dataset directory (or a direct COCO .json).
        string resolvedDataDir;
        if (string.IsNullOrEmpty(dataFile))
        {
            var odDir = DatasetDiscovery.FindDirectoryDataset(projectRoot, "object-detection");
            if (odDir == null)
            {
                ErrorConsole.Error(
                    "No data specified and no object-detection dataset found (datasets/coco, datasets/yolo, or datasets/).",
                    "Pass a directory: mloop predict <dir>");
                return 1;
            }
            resolvedDataDir = odDir;
            ValueLine.Write("[green]>[/] Auto-detected: ", Path.GetRelativePath(projectRoot, resolvedDataDir));
        }
        else
        {
            resolvedDataDir = ProjectPaths.Resolve(dataFile, projectRoot);
            if (!Directory.Exists(resolvedDataDir) && !File.Exists(resolvedDataDir))
            {
                ErrorConsole.Error($"Data not found: {resolvedDataDir}", ErrorConsole.PathNotFoundTip(projectRoot));
                return 1;
            }
        }

        // The pictures: an image file is itself, a COCO annotations file stands for its folder.
        IReadOnlyList<string> images = File.Exists(resolvedDataDir)
            ? (ImageDirectoryLoader.IsSupportedImage(resolvedDataDir)
                ? [Path.GetFullPath(resolvedDataDir)]
                : ImageDirectoryLoader.ListImages(Path.GetDirectoryName(Path.GetFullPath(resolvedDataDir))!))
            : ImageDirectoryLoader.ListImages(resolvedDataDir);
        if (images.Count == 0)
        {
            ErrorConsole.Error(
                $"No images found in {Path.GetRelativePath(projectRoot, resolvedDataDir)}.",
                $"Put pictures in it ({ImageDirectoryLoader.SupportedExtensionList}), or name a picture or another folder: mloop predict <image-or-folder>");
            return 1;
        }

        if (MLoop.Core.Data.PictureFiles.Unreadable(images) is { } unreadable)
        {
            ErrorConsole.Error(Markup.Escape(unreadable), MLoop.Core.Data.PictureFiles.UnreadableHint);
            return 1;
        }

        if (!PictureCopies.TryResolve(saveImages, projectRoot, resolvedDataDir, images, out var copies))
            return 1;

        // Resolve output path — the convention itself lives in ProjectLayout, because `status`
        // reads these names back and used to know only the tabular one. --json writes no file: the detections go to stdout.
        string resolvedOutputPath = string.Empty;
        if (json)
        {
            // nothing to resolve
        }
        else if (string.IsNullOrEmpty(output))
        {
            var predictionsDir = fileSystem.CombinePath(projectRoot, ProjectLayout.PredictionsDirectory);
            await fileSystem.CreateDirectoryAsync(predictionsDir, CancellationToken.None);
            resolvedOutputPath = ProjectLayout.AvailablePredictionPath(
                predictionsDir, modelName, ProjectLayout.PredictionKind.Detections, DateTimeOffset.Now);
        }
        else
        {
            resolvedOutputPath = ProjectPaths.Resolve(output, projectRoot);
            var outputDir = Path.GetDirectoryName(resolvedOutputPath);
            if (!string.IsNullOrEmpty(outputDir) && !Directory.Exists(outputDir))
                await fileSystem.CreateDirectoryAsync(outputDir, CancellationToken.None);
        }

        AnsiConsole.WriteLine();

        IReadOnlyList<ImageDetectionResult> detections = Array.Empty<ImageDetectionResult>();

        await AnsiConsole.Status()
            .Spinner(Spinner.Known.Dots)
            .StartAsync("[yellow]Detecting objects...[/]", async ctx =>
            {
                await Task.Run(() =>
                {
                    var mlContext = new MLContext(seed: 42);
                    var model = ScoringModel.Load(mlContext, modelPath, WarningConsole.WarnText, "object-detection");

                    detections = ObjectDetectionPredictor.Detect(mlContext, model, images, labelColumn, scoreThreshold);
                });

                ctx.Status("[green]Detection complete![/]");
            });

        var modelSha256 = ModelFingerprint.Of(modelPath).Sha256;
        if (productionMoved?.Invoke() == true)
            return 1;

        copies?.Save("boxes", (i, target) => MLoop.Core.Data.PictureOverlay.SaveBoxes(
            images[i],
            [.. detections[i].Detections.Select(d => new MLoop.Core.Data.DrawnBox(d.Label, d.Score, d.X0, d.Y0, d.X1, d.Y1))],
            target));

        if (json)
        {
            var payload = new
            {
                model = modelName,
                experimentId,
                modelSha256,
                task = "object-detection",
                count = detections.Count,
                predictions = detections,
                warnings = JsonOutputScope.Warnings ?? [],
                inputContractUnchecked = uncheckedContract,
            };
            StreamedJson.WriteLine(Console.Out, payload, PredictJsonOptions);
            return 0;
        }

        var detectionsJson = System.Text.Json.JsonSerializer.Serialize(detections, new System.Text.Json.JsonSerializerOptions
        {
            WriteIndented = true
        });
        await File.WriteAllTextAsync(resolvedOutputPath, detectionsJson, new System.Text.UTF8Encoding(false));

        var totalDetections = detections.Sum(d => d.Detections.Count);

        AnsiConsole.WriteLine();
        AnsiConsole.Write(new Rule("[green]Detections Complete![/]").LeftJustified());
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine($"[green]>[/] Model: [cyan]{modelName}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Images: [yellow]{detections.Count}[/]");
        AnsiConsole.MarkupLine($"[green]>[/] Detections: [yellow]{totalDetections}[/]");
        ValueLine.Write("[green]>[/] Output saved to: ", Path.GetRelativePath(projectRoot, resolvedOutputPath));
        AnsiConsole.WriteLine();

        DisplayDetectionSummary(detections);

        return 0;
    }

    /// <summary>Shows a per-class detection count and a small per-image preview.</summary>
    private static void DisplayDetectionSummary(IReadOnlyList<ImageDetectionResult> detections)
    {
        if (detections.Count == 0) return;

        var byClass = detections
            .SelectMany(d => d.Detections)
            .GroupBy(b => b.Label)
            .OrderByDescending(g => g.Count())
            .ToList();

        if (byClass.Count > 0)
        {
            AnsiConsole.Write(new Rule("[blue]Detections by class[/]").LeftJustified());
            AnsiConsole.WriteLine();
            var total = byClass.Sum(g => g.Count());
            foreach (var g in byClass)
            {
                var pct = total > 0 ? (double)g.Count() / total * 100 : 0;
                var barWidth = (int)(pct / 100 * 30);
                var bar = new string('#', Math.Max(barWidth, 1));
                AnsiConsole.MarkupLine($"  [cyan]{Markup.Escape(g.Key),-20}[/] [yellow]{bar}[/] {g.Count()} ({pct:F1}%)");
            }
            AnsiConsole.WriteLine();
        }

        var table = new Table()
            .Border(TableBorder.Rounded)
            .BorderColor(Color.Grey)
            .Title("[bold]Detection Preview (first 5 images)[/]");
        table.AddColumn("[bold]Image[/]");
        table.AddColumn("[bold]Detections[/]");
        table.AddColumn("[bold]Top label (score)[/]");

        foreach (var image in detections.Take(5))
        {
            var top = image.Detections.OrderByDescending(b => b.Score).FirstOrDefault();
            var topText = top != null ? $"{Markup.Escape(top.Label)} ({top.Score:F2})" : "[grey]none[/]";
            table.AddRow(
                Markup.Escape(Path.GetFileName(image.ImagePath)),
                image.Detections.Count.ToString(),
                topText);
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }
}
