using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops;
using MLoop.Ops.FileSystem;
using MLoop.Ops.Services;

namespace MLoop.Ops.ML;

/// <summary>
/// ML.NET-based prediction engine for making predictions with trained models
/// </summary>
public class PredictionEngine
{
    private readonly MLContext _mlContext;
    private readonly CategoricalMapper _categoricalMapper;

    public PredictionEngine()
    {
        _mlContext = new MLContext(seed: 42);
        _categoricalMapper = new CategoricalMapper();
    }

    public async Task<int> PredictAsync(
        string modelPath,
        string inputDataPath,
        string outputPath,
        InputSchemaInfo? trainedSchema,
        CategoricalMapper.UnknownValueStrategy strategy,
        CancellationToken cancellationToken = default,
        string? labelColumnOverride = null,
        IEnumerable<string>? preserveColumns = null,
        RegressionInterval? interval = null,
        string? taskType = null)
    {
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"Model file not found: {modelPath}");
        }

        if (!File.Exists(inputDataPath))
        {
            throw new FileNotFoundException($"Input data file not found: {inputDataPath}");
        }

        // Preprocess categorical values if schema is provided
        string processedDataPath = inputDataPath;
        bool useTempFile = false;

        if (trainedSchema != null)
        {
            var spelled = HeaderSpelling.AsTrained(inputDataPath, trainedSchema);
            var trained = DriftEvaluator.TrainedProfile(modelPath);
            IEnumerable<Dictionary<string, object>> Rows() => ReadCsvRows(spelled, trainedSchema, labelColumnOverride);
            foreach (var warning in MLoop.Core.Prediction.ServedRowAudit.DescribeFile(Rows(), trainedSchema, trained?.MissingShares)
                .Concat(MLoop.Core.Prediction.ServedRowAudit.DescribeFarPast(Rows(), trained)))
                Notices.Warn(warning);
            var mappingResult = _categoricalMapper.PreprocessPredictionData(
                spelled,
                trainedSchema,
                strategy);

            // With nothing to map the mapper hands the same file back, and it is the one to read (and deleted as the mapper's own is).
            if (spelled != inputDataPath && spelled != mappingResult.TempFilePath)
                ScratchFiles.Release(spelled);

            if (!mappingResult.Success)
            {
                throw new InvalidOperationException(
                    $"Categorical preprocessing failed:\n{mappingResult.ErrorMessage}");
            }

            if (AutoStrategyNote(mappingResult) is { } note)
                Notices.Narrate(note);

            if (mappingResult.TempFilePath != null && mappingResult.TempFilePath != inputDataPath)
            {
                processedDataPath = mappingResult.TempFilePath;
                useTempFile = true;
            }
        }

        // mlnetCompatiblePath holds the file fed to ML.NET after preprocessing; tempFiles collects
        // every temp the shared preprocessor (and the dummy-label step below) creates, cleaned up in
        // finally once the lazy IDataView consumption is complete.
        List<string> tempFiles = new();

        try
        {
            var loaded = LoadInferenceInput(modelPath, processedDataPath, trainedSchema, labelColumnOverride, preserveColumns, tempFiles);
            var trainedModel = loaded.Model;
            var inputData = loaded.Data;

            // Keep all columns including label for model.Transform
            // Classification models (e.g. multiclass) include MapValueToKey on the label column
            // in the pipeline, so the label column must be present in the input schema.
            // The label values are ignored during prediction.
            IDataView processedData = inputData;

            // The Features vector is the loader's, rebuilt from the saved schema by CsvDataLoader's
            // reconciliation for every task — nothing is concatenated here, or a column would be counted
            // twice (Vector<Single, 4> against the Vector<Single, 3> the model was fit on).

            // Make predictions
            IDataView predictions;
            try
            {
                predictions = trainedModel.Transform(processedData);
            }
            catch (Exception ex) when (ex.Message.Contains("Schema mismatch") ||
                                       ex.Message.Contains("Vector<Single"))
            {
                throw new InvalidOperationException(
                    $"Feature vector dimension mismatch during prediction. " +
                    (trainedSchema is null
                        ? "The record of the experiment the model was trained in (its config.json and metadata.json) was not found, so every column " +
                          "of the file was given to the model, also ones its training left out; the file itself may be right. Otherwise: "
                        : "") +
                    $"The prediction data's columns don't match the schema the model was trained on " +
                    $"(a feature column may be missing, renamed, or have a different type). The saved model " +
                    $"embeds its fitted featurizers, so this is a column-structure mismatch, not a text/value " +
                    $"distribution issue. Ensure the prediction CSV has the same columns (names and types) as " +
                    $"the training data. Original error: {ex.Message}", ex);
            }

            // IMP-R2-07: Restore original class names for PredictedLabel
            // ML.NET classification models use MapValueToKey on the label column during training,
            // which outputs numeric Key values (0, 1, 2, ...) in PredictedLabel.
            // MapKeyToValue reverses this mapping to show original class names.
            // Only classification keys carry a KeyValues mapping back to the original label strings.
            // Clustering's PredictedLabel is also a key (the cluster id) but has no KeyValues, so
            // MapKeyToValue would throw "Metadata KeyValues does not exist" — which broke
            // `mloop predict` for clustering. Guard via the shared PredictionService.HasKeyValues.
            var predictedLabelCol = predictions.Schema.GetColumnOrNull("PredictedLabel");
            if (predictedLabelCol.HasValue && predictedLabelCol.Value.Type is KeyDataViewType
                && MLoop.Core.Prediction.PredictionService.HasKeyValues(predictedLabelCol.Value))
            {
                var keyToValue = _mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel");
                predictions = keyToValue.Fit(predictions).Transform(predictions);
            }

            // ② regression wave: mirror serve /predict — when the model carries a conformal band, wrap
            // the regression Score into [ScoreLowerBound, ScoreUpperBound] so the CSV output matches the
            // serve JSON (the two predict paths must not drift — the D-series lesson). Heteroscedastic
            // models widen the band per row via the sibling σ-model; others use the constant half-width.
            if (interval != null && predictions.Schema.GetColumnOrNull("Score") != null)
            {
                predictions = ApplyConformalBand(predictions, interval, modelPath);
            }

            // Select only prediction output columns (exclude duplicated input features)
            // ML.NET prediction output columns: PredictedLabel, Score, Probability (for classification)
            // For regression: Score only
            // Note: After MapKeyToValue("PredictedLabel"), the schema contains both the original
            // hidden key-type PredictedLabel and the new visible string PredictedLabel.
            // Must skip hidden columns to avoid duplicate names in SelectColumns.
            // Question answering answers in the trainer's own column, best first; it is rendered to one
            // PredictedLabel below, after the guards have read it.
            var isQuestionAnswering = TaskTypes.Canonical(taskType) == "question-answering";
            // Time-series anomaly answers in the detectors' one vector (alert, raw score, …); it is
            // rendered below into the columns anomaly detection answers in.
            var isTimeSeriesAnomaly = TaskTypes.Canonical(taskType) == "time-series-anomaly";
            var predictionColumns = new List<string>();
            foreach (var col in predictions.Schema)
            {
                if (col.IsHidden) continue; // Skip hidden columns (e.g., key-type PredictedLabel after MapKeyToValue)
                // Include standard prediction output columns
                if (col.Name == "PredictedLabel" || col.Name == "Score" || col.Name == "Probability"
                    || col.Name == "ScoreLowerBound" || col.Name == "ScoreUpperBound"
                    || (isQuestionAnswering && col.Name == AnswerOverlap.PredictedAnswerColumn)
                    || (isTimeSeriesAnomaly && col.Name == TimeSeriesAnomalyOutput.PredictionColumnName))
                {
                    predictionColumns.Add(col.Name);
                }
            }

            // If no prediction columns found, fall back to all columns (shouldn't happen)
            IDataView outputData;
            if (predictionColumns.Count > 0)
            {
                outputData = _mlContext.Transforms.SelectColumns(predictionColumns.ToArray())
                    .Fit(predictions)
                    .Transform(predictions);
            }
            else
            {
                outputData = predictions;
            }

            // Count rows before saving
            long? count = outputData.GetRowCount();
            var rowCount = count.HasValue ? (int)count.Value : 0;

            // If GetRowCount returns null, count manually
            if (!count.HasValue)
            {
                using (var cursor = outputData.GetRowCursor(outputData.Schema))
                {
                    while (cursor.MoveNext())
                    {
                        rowCount++;
                    }
                }
            }

            // ① Confidence column: derive the normalized per-row confidence from the SAME authority the
            // --json/serve path uses (PredictionService.ComputeRowConfidences → ConfidencePolicy), reading
            // the band columns already in `outputData`, so the CSV carries an additive trailing Confidence
            // column without re-implementing the confidence rule in ML.NET column space (the drift
            // ConfidencePolicy exists to prevent). Computed before SaveAsText so a failure degrades to no
            // column, never a broken CSV (MLoop convention: enrichment must not break core prediction).
            // Costs a second scoring pass over `outputData` — acceptable for a one-shot CLI predict, and
            // consistent with the path already re-reading the output for merge/preview/distribution.
            IReadOnlyList<double?>? confidences = null;
            if (!string.IsNullOrEmpty(taskType))
            {
                try
                {
                    confidences = MLoop.Core.Prediction.PredictionService
                        .ComputeRowConfidences(outputData, taskType, interval);
                }
                catch
                {
                    confidences = null; // graceful degradation — the core CSV must not depend on this
                }
            }

            // All-degenerate guard (same authority as the --json/serve path): an all-NaN-scoring model
            // (degenerate, e.g. trained on a handful of rows) previously wrote a CSV of literal '?'
            // values with exit 0 — silent data pollution the consumer can't distinguish from real
            // predictions. Fail fast with the explicit degenerate-model error instead. Partially
            // degenerate results (isolated unparseable rows) still pass through.
            if (!string.IsNullOrEmpty(taskType))
            {
                try
                {
                    foreach (var warning in MLoop.Core.Prediction.PredictionService.RequireNonDegenerateScoredView(outputData, taskType, interval, predictions,
                        trainedSchema is null ? null : () => MLoop.Core.Prediction.InputRowCheck.KeylessRowsOfFile(
                            ReadCsvRows(inputDataPath, trainedSchema, labelColumnOverride), trainedSchema, taskType)))
                        Notices.Warn(warning);
                }
                // No row has an answer and the file says why: a number the model cannot compute with, named as `--json` names it - by the
                // file's column and what was written. The scored view knows neither (the loader folds number columns into one vector).
                catch (MLoop.Core.Prediction.DegeneratePredictionException) when (trainedSchema is not null
                    && MLoop.Core.Prediction.PredictionService.UnusableNumber(ReadCsvRows(inputDataPath, trainedSchema, labelColumnOverride), trainedSchema) is { } cause)
                {
                    throw new MLoop.Core.Prediction.UnusableInputValueException(cause);
                }
                catch (Exception ex) when (ex is MLoop.Core.Prediction.DegeneratePredictionException or MLoop.Core.Prediction.UnusableInputValueException)
                {
                    throw; // the guard's verdict — the '?' CSV must not be written
                }
                catch
                {
                    // Materialization quirk on an exotic schema — the guard must never break a CSV
                    // this path could previously write (same contract as the Confidence enrichment).
                }

                // A model may answer a row whose number was read as infinite (a tree does); said beside the answers, as `--json` says it.
                if (trainedSchema is not null
                    && MLoop.Core.Prediction.PredictionService.NumberReadAsInfinite(ReadCsvRows(inputDataPath, trainedSchema, labelColumnOverride), trainedSchema) is { } readAsInfinite)
                    Notices.Warn(readAsInfinite);
            }

            if (isTimeSeriesAnomaly && outputData.Schema.GetColumnOrNull(TimeSeriesAnomalyOutput.PredictionColumnName) is not null)
            {
                outputData = RenderAnomalyAlert(outputData);
            }

            // A Boolean PredictedLabel is what binary classification produces, and the text writer
            // renders it as 0/1 — digits the user never wrote, and not what the row-based path
            // renders for the same prediction. The label the model was trained on is in the saved
            // schema, so both paths now answer with it; without a recorded vocabulary they still
            // agree, on True/False. Applied last, after the confidence and degeneracy passes: those
            // read the scored view through the same extractor the JSON path uses, which reads a
            // binary result by its Boolean column — rendering earlier cost the CSV its Confidence
            // column.
            if (outputData.Schema.GetColumnOrNull("PredictedLabel") is { Type: BooleanDataViewType })
            {
                outputData = RenderBooleanLabel(outputData, BinaryLabelVocabulary.Of(trainedSchema));
            }

            // A class the model holds as a number is written as the data wrote it, for the same reason and at the same point.
            var classSpellings = NumericClassSpellings.Of(trainedSchema);
            if (classSpellings.Any && outputData.Schema.GetColumnOrNull("PredictedLabel") is { } numbered
                && numbered.Type == NumberDataViewType.Single)
            {
                outputData = RenderNumericLabel(outputData, classSpellings);
            }

            // A binary classifier's trainer score is a raw margin; the structured paths' `score` is the
            // positive-class probability. One name for two values sent callers to the wrong one, so the
            // raw column is named for what it is and `Probability` stays the answer.
            if (TaskTypes.Canonical(taskType) == "binary-classification"
                && outputData.Schema.GetColumnOrNull("Probability") is not null)
            {
                outputData = RenameRawScore(outputData);
            }

            // NER answers one tag per word; written as a vector it spreads over nameless columns.
            if (outputData.Schema.GetColumnOrNull("PredictedLabel") is { Type: VectorDataViewType { ItemType: TextDataViewType } })
            {
                outputData = RenderTagSequence(outputData);
            }

            // Question answering writes its answers and their scores best first; a row answers with the
            // best one, as the structured path does.
            if (isQuestionAnswering && outputData.Schema.GetColumnOrNull(AnswerOverlap.PredictedAnswerColumn) is not null)
            {
                outputData = RenderBestAnswer(outputData);
            }

            // Save predictions to CSV (without schema metadata for cleaner output)
            await using (var fileStream = File.Create(outputPath))
            {
                _mlContext.Data.SaveAsText(outputData, fileStream, separatorChar: ',', headerRow: true, schema: false);
            }

            // Fix empty headers for vector columns (e.g., multiclass Score)
            // SaveAsText outputs empty column names for VBuffer columns
            FixVectorColumnHeaders(outputPath, outputData.Schema, classSpellings);

            // The rows a series detector had no window of earlier points for were not judged: the file says so with empty
            // cells, as the structured paths say it with null (TimeSeriesAnomalyWarmup).
            if (isTimeSeriesAnomaly)
                BlankUnjudgedRows(outputPath);

            // Append the additive Confidence column only when the task exposes a real signal (all rows null
            // for clustering/ranking/recommendation/regression-without-band/time-series-anomaly → omitted).
            if (confidences != null && confidences.Any(c => c.HasValue))
                AppendConfidenceColumn(outputPath, confidences);

            return rowCount;
        }
        finally
        {
            // Categorical preprocessing temp (created before the shared preprocessor ran).
            if (useTempFile && File.Exists(processedDataPath))
            {
                try
                {
                    File.Delete(processedDataPath);
                }
                catch
                {
                    // Ignore cleanup errors
                }
            }

            // Every temp the shared preprocessor and the dummy-label step created.
            foreach (var tempFile in tempFiles)
            {
                if (File.Exists(tempFile))
                {
                    try { File.Delete(tempFile); } catch { }
                }
            }
        }
    }

    /// <summary>
    /// What a trained model reads, loaded from a data file the way prediction loads it: the model,
    /// the rows as the model's input view, the loader that built that view and the header its column
    /// indices refer to. One path for predict and ONNX export, so an exported model is described by
    /// the same input view the model is scored on.
    /// </summary>
    internal sealed record InferenceInput(
        ITransformer Model, IDataView Data, TextLoader.Options LoaderOptions,
        IReadOnlyList<string> Header, string? LabelColumn);

    /// <summary>
    /// Loads <paramref name="modelPath"/> and the rows of <paramref name="processedDataPath"/> as its
    /// input view. Temporary files created on the way are added to <paramref name="tempFiles"/>; the
    /// caller deletes them once the (lazy) view has been consumed.
    /// </summary>
    internal InferenceInput LoadInferenceInput(
        string modelPath,
        string processedDataPath,
        InputSchemaInfo? trainedSchema,
        string? labelColumnOverride,
        IEnumerable<string>? preserveColumns,
        List<string> tempFiles,
        ScoringLayers layers = ScoringLayers.All)
    {
        // Load the trained model — with its decision threshold, unless the caller converts the saved model
        // itself (ONNX export: the graph carries the trained model, the manifest names the threshold).
        var trainedModel = ScoringModel.Load(_mlContext, modelPath, Notices.Warn, out var modelSchema, layers: layers);

        // Find the label column: prefer override, then trained schema
        // Treat empty string as null (unsupervised tasks like anomaly-detection have no label)
        string? labelColumn = string.IsNullOrEmpty(labelColumnOverride) ? null : labelColumnOverride;
        if (labelColumn == null && trainedSchema != null)
        {
            var labelInfo = trainedSchema.Columns.FirstOrDefault(c => c.Purpose == "Label");
            if (labelInfo != null && !string.IsNullOrEmpty(labelInfo.Name))
            {
                labelColumn = labelInfo.Name;
            }
        }

        // Apply the single shared inference preprocessing sequence (encoding → flatten → index →
        // schema-based exclude / data-dependent fallback) — identical to evaluate. This replaces
        // predict's hand-rolled UTF-8 BOM check (which read CP949 as UTF-8) and the
        // per-engine index/exclude reimplementation, and adds the previously-missing flatten and
        // constant-column steps that the divergence had silently dropped.
        var mlnetCompatiblePath = InferenceDataPreprocessor.Prepare(processedDataPath, labelColumn, trainedSchema, out var preparedTemps);
        tempFiles.AddRange(preparedTemps);

        // Read the header to get column names (after preprocessing)
        string firstLine;
        using (var reader = new StreamReader(mlnetCompatiblePath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
        {
            firstLine = reader.ReadLine() ?? string.Empty;
        }

        if (string.IsNullOrEmpty(firstLine))
        {
            throw new InvalidOperationException("Input file is empty");
        }

        var columns = CsvFieldParser.ParseFields(firstLine);

        // If label column is expected but missing from prediction data,
        // add a dummy label column so the ML.NET model schema is satisfied
        var labelExistsInData = labelColumn != null && columns.Contains(labelColumn);

        if (!labelExistsInData && labelColumn != null)
        {
            var tempWithLabel = Path.GetTempFileName();
            var allLines = File.ReadAllLines(mlnetCompatiblePath, System.Text.Encoding.UTF8);
            using (var writer = new StreamWriter(tempWithLabel, false, new System.Text.UTF8Encoding(true)))
            {
                // Add label column to header
                writer.WriteLine(labelColumn + "," + allLines[0]);
                // Add empty label value for each data row - a blank line is no row, and with the comma in front of
                // it it would be one: the line the layout is read from, with the wrong number of fields
                for (int i = 1; i < allLines.Length; i++)
                {
                    if (TableRows.IsRow(allLines[i], columns.Length))
                        writer.WriteLine("," + allLines[i]);
                }
            }

            // The previous path (if a preprocessor temp) is already tracked in tempFiles and gets
            // cleaned up in finally; the original input is never tracked, so it stays untouched.
            mlnetCompatiblePath = tempWithLabel;
            tempFiles.Add(tempWithLabel);

            // Update state: label now exists in the modified data
            firstLine = labelColumn + "," + firstLine;
            columns = CsvFieldParser.ParseFields(firstLine);
            labelExistsInData = true;
        }

        // Without a label in the file nothing is set apart as one: every numeric column is in the Features
        // vector, as training loads it.
        var loaderOptions = ColumnLayoutInference.Infer(_mlContext, mlnetCompatiblePath, labelExistsInData ? labelColumn : null).Options;

        // Shared non-label reconciliation — overrides feature types from the trained
        // schema (including the "String" raw type name), enables RFC 4180 quoting
        // and splits preserved group/user/item columns out of any merged Features range
        // . The label is reconciled separately below because predict and evaluate handle it
        // differently — a legitimate divergence the helper deliberately leaves alone.
        CsvDataLoader.ReconcileInferredSchemaForInference(loaderOptions, trainedSchema, labelColumn, mlnetCompatiblePath, preserveColumns);

        // The label: predict aligns the label column's type to the trained schema too. The
        // label value is ignored at predict time, but its type must satisfy the model's input
        // schema (e.g. MapValueToKey). evaluate deliberately skips this, so the shared
        // helper leaves the label untouched; predict applies it here via the same type table.
        if (trainedSchema != null && labelColumn != null && loaderOptions.Columns != null)
        {
            var labelType = trainedSchema.Columns
                .FirstOrDefault(c => c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))?.DataType;
            if (labelType != null)
            {
                foreach (var col in loaderOptions.Columns)
                {
                    if (col.Name != null && col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                        col.DataKind = CsvDataLoader.MapTrainedTypeToDataKind(labelType, col.DataKind);
                }
            }
        }

        // If the label column is (still) Boolean, convert to String for MapValueToKey
        // compatibility — the same as CsvDataLoader's training-side fix.
        if (labelColumn != null && loaderOptions.Columns != null)
        {
            foreach (var col in loaderOptions.Columns)
            {
                if (col.Name != null &&
                    col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase) &&
                    col.DataKind == DataKind.Boolean)
                {
                    col.DataKind = DataKind.String;
                }
            }
        }

        var textLoader = _mlContext.Data.CreateTextLoader(loaderOptions);
        var inputData = textLoader.Load(mlnetCompatiblePath);
        return new InferenceInput(trainedModel, inputData, loaderOptions, columns, labelColumn);
    }

    /// <summary>
    /// ① Appends a trailing <c>Confidence</c> column to the just-written prediction CSV — additive, so the
    /// existing columns stay byte-identical and downstream consumers (including MergeInputWithPredictions)
    /// see the new column at the end. Values are the normalized confidence ∈ [0,1] from
    /// <see cref="MLoop.Core.Prediction.ConfidencePolicy"/> (via PredictionService); a null row (no signal)
    /// writes an empty cell. Defensive on any header/row-count mismatch — leaves the CSV exactly as written
    /// rather than risk misaligning columns.
    /// </summary>
    private static void AppendConfidenceColumn(string filePath, IReadOnlyList<double?> confidences)
    {
        var lines = File.ReadAllLines(filePath, System.Text.Encoding.UTF8);
        // header (line 0) + one line per data row must line up with the confidence count exactly.
        if (lines.Length == 0 || lines.Length - 1 != confidences.Count) return;

        lines[0] += ",Confidence";
        for (int i = 1; i < lines.Length; i++)
        {
            var c = confidences[i - 1];
            lines[i] += "," + (c.HasValue
                ? c.Value.ToString("0.######", CultureInfo.InvariantCulture)
                : string.Empty);
        }
        File.WriteAllLines(filePath, lines, new System.Text.UTF8Encoding(true));
    }

    /// <summary>
    /// Replaces a Boolean <c>PredictedLabel</c> with the class name it stands for, so the CSV says
    /// what the user's data said rather than what ML.NET's Boolean happens to print as.
    /// </summary>
    private IDataView RenderBooleanLabel(
        IDataView predictions, (string Negative, string Positive)? vocabulary)
    {
        var negative = BinaryLabelVocabulary.Render(false, vocabulary);
        var positive = BinaryLabelVocabulary.Render(true, vocabulary);

        return _mlContext.Transforms.CustomMapping(
            (BooleanLabel input, RenderedLabel output) =>
                output.PredictedLabel = input.PredictedLabel ? positive : negative,
            contractName: null)
            .Fit(predictions)
            .Transform(predictions);
    }

    private IDataView RenderNumericLabel(IDataView predictions, NumericClassSpellings spellings) =>
        _mlContext.Transforms.CustomMapping(
            (NumericLabel input, RenderedLabel output) => output.PredictedLabel = spellings.Render(input.PredictedLabel),
            contractName: null)
            .Fit(predictions)
            .Transform(predictions);

    internal const string RawScoreColumn = "RawScore";

    private IDataView RenameRawScore(IDataView predictions)
    {
        if (predictions.Schema.GetColumnOrNull("Score") is not { Type: NumberDataViewType })
            return predictions;

        var copied = _mlContext.Transforms.CopyColumns(RawScoreColumn, "Score").Fit(predictions).Transform(predictions);
        var order = predictions.Schema.Where(c => !c.IsHidden)
            .Select(c => c.Name == "Score" ? RawScoreColumn : c.Name)
            .ToArray();
        return _mlContext.Transforms.SelectColumns(order).Fit(copied).Transform(copied);
    }

    private IDataView RenderTagSequence(IDataView predictions) =>
        _mlContext.Transforms.CustomMapping(
            (TagVector input, RenderedLabel output) =>
                output.PredictedLabel = TagSequence.Render(input.PredictedLabel ?? []),
            contractName: null)
            .Fit(predictions)
            .Transform(predictions);

    private IDataView RenderBestAnswer(IDataView predictions)
    {
        var rendered = _mlContext.Transforms.CustomMapping(
                (AnswerVector input, BestAnswer output) =>
                {
                    output.PredictedLabel = input.Answer is { Length: > 0 } answers ? answers[0] : "";
                    output.Score = input.Score is { Length: > 0 } scores ? scores[0] : float.NaN;
                },
                contractName: null)
            .Fit(predictions)
            .Transform(predictions);
        return _mlContext.Transforms.SelectColumns("PredictedLabel", "Score").Fit(rendered).Transform(rendered);
    }

    private IDataView RenderAnomalyAlert(IDataView predictions)
    {
        var rendered = _mlContext.Transforms.CustomMapping(
                (DetectorVector input, AnomalyAlert output) =>
                {
                    var slots = input.Prediction ?? [];
                    output.PredictedLabel = slots.Length > TimeSeriesAnomalyOutput.AlertSlot
                        && slots[TimeSeriesAnomalyOutput.AlertSlot] != 0;
                    output.Score = slots.Length > TimeSeriesAnomalyOutput.RawScoreSlot
                        ? slots[TimeSeriesAnomalyOutput.RawScoreSlot]
                        : double.NaN;
                },
                contractName: null)
            .Fit(predictions)
            .Transform(predictions);
        return _mlContext.Transforms.SelectColumns("PredictedLabel", "Score").Fit(rendered).Transform(rendered);
    }

    private sealed class DetectorVector
    {
        public double[]? Prediction { get; set; }
    }

    private sealed class AnomalyAlert
    {
        public bool PredictedLabel { get; set; }
        public double Score { get; set; }
    }

    private sealed class AnswerVector
    {
        public string[]? Answer { get; set; }
        public float[]? Score { get; set; }
    }

    private sealed class BestAnswer
    {
        public string PredictedLabel { get; set; } = "";
        public float Score { get; set; }
    }

    private sealed class TagVector
    {
        public string[]? PredictedLabel { get; set; }
    }

    private sealed class BooleanLabel
    {
        public bool PredictedLabel { get; set; }
    }

    private sealed class NumericLabel
    {
        public float PredictedLabel { get; set; }
    }

    private sealed class RenderedLabel
    {
        public string PredictedLabel { get; set; } = "";
    }

    /// <summary>
    /// The line that says how unseen category values were handled, or <c>null</c> when there were
    /// none — then nothing was replaced, and announcing a strategy for "0.00%" of the values (as it
    /// did for every image path predicted) only says that something happened when nothing did.
    /// </summary>
    internal static string? AutoStrategyNote(CategoricalMapper.MappingResult mapping) =>
        mapping.AppliedStrategy.HasValue && mapping.UnknownValueRatio > 0
            ? $"[Auto] {mapping.StrategyReason}"
            : null;

    /// <summary>
    /// Fixes empty column headers generated by SaveAsText for VBuffer (vector) columns.
    /// ML.NET's SaveAsText outputs empty header cells for each element of a vector column.
    /// This method replaces them with proper names: a multiclass <c>Score</c> slot is named after its
    /// class (<c>Score.cat</c>), any other slot by position (<c>Score.0</c>).
    /// </summary>
    /// <remarks>
    /// The class names come from <see cref="MulticlassScoreVocabulary"/>, the authority <c>--json</c>
    /// already reads. Before, the CSV numbered the slots while <c>--json</c> named them, so the same
    /// prediction was readable in one output and in the other said only that the second class scored
    /// 0.97 — without saying which class that was.
    /// </remarks>
    /// <summary>
    /// Empties the verdict cells (<c>PredictedLabel</c> and <c>Score</c>) of the rows that open a time-series anomaly prediction file
    /// without an alert and with a score of exactly 0 — the rows the detector had no window of earlier points to judge
    /// (<see cref="TimeSeriesAnomalyWarmup"/> reads the structured answer the same way). Returns how many rows it emptied.
    /// </summary>
    internal static int BlankUnjudgedRows(string filePath)
    {
        var lines = File.ReadAllLines(filePath, System.Text.Encoding.UTF8);
        if (lines.Length < 2)
            return 0;
        var header = lines[0].TrimStart('\uFEFF').Split(',');
        var label = Array.IndexOf(header, "PredictedLabel");
        var score = Array.IndexOf(header, "Score");
        if (label < 0 || score < 0)
            return 0;

        var blanked = 0;
        for (var i = 1; i < lines.Length; i++)
        {
            var fields = lines[i].Split(',');
            if (fields.Length != header.Length
                || !string.Equals(fields[label], "False", StringComparison.Ordinal)
                || !double.TryParse(fields[score], NumberStyles.Float, CultureInfo.InvariantCulture, out var raw) || raw != 0)
                break;
            fields[label] = "";
            fields[score] = "";
            lines[i] = string.Join(',', fields);
            blanked++;
        }

        if (blanked > 0)
            File.WriteAllLines(filePath, lines, new System.Text.UTF8Encoding(true));
        return blanked;
    }

    /// <summary>The number of rows that open a prediction file with an empty verdict (see <see cref="BlankUnjudgedRows"/>).</summary>
    public static int CountUnjudgedRows(string filePath)
    {
        if (!File.Exists(filePath))
            return 0;
        var lines = File.ReadAllLines(filePath, System.Text.Encoding.UTF8);
        if (lines.Length < 2)
            return 0;
        var header = lines[0].TrimStart('\uFEFF').Split(',');
        var label = Array.IndexOf(header, "PredictedLabel");
        var score = Array.IndexOf(header, "Score");
        if (label < 0 || score < 0)
            return 0;
        var count = 0;
        foreach (var line in lines.Skip(1))
        {
            var fields = line.Split(',');
            if (fields.Length != header.Length || fields[label].Length != 0 || fields[score].Length != 0)
                break;
            count++;
        }

        return count;
    }

    internal static void FixVectorColumnHeaders(string filePath, DataViewSchema schema, NumericClassSpellings? classSpellings = null)
    {
        // Build expected header names from schema
        var expectedHeaders = new List<string>();
        bool hasVectorColumns = false;

        foreach (var col in schema)
        {
            if (col.IsHidden) continue; // Skip hidden columns (e.g., Key-type PredictedLabel)

            if (col.Type is VectorDataViewType vectorType)
            {
                hasVectorColumns = true;
                var classes = col.Name == "Score" ? MulticlassScoreVocabulary.Of(col, vectorType.Size, classSpellings) : null;
                for (int i = 0; i < vectorType.Size; i++)
                {
                    var slot = classes is null ? i.ToString(CultureInfo.InvariantCulture) : classes[i];
                    expectedHeaders.Add($"{col.Name}.{slot}");
                }
            }
            else
            {
                expectedHeaders.Add(col.Name);
            }
        }

        if (!hasVectorColumns) return;

        // Read file, fix header, rewrite
        var lines = File.ReadAllLines(filePath, System.Text.Encoding.UTF8);
        if (lines.Length > 0)
        {
            // A class name is data and may hold a comma; the header is quoted like any other row.
            lines[0] = CsvFieldParser.FormatLine([.. expectedHeaders]);
            File.WriteAllLines(filePath, lines, new System.Text.UTF8Encoding(true));
        }
    }

    /// <summary>
    /// Prediction using the shared PredictionService (Dict[] → PredictionResult path). The single source
    /// for structured predictions — the API and the CLI <c>--json</c> path both go through here so their
    /// output (rows, conformal band, normalized <c>confidence</c>) never drifts. When <paramref name="interval"/>
    /// carries a heteroscedastic band, the service loads the sibling <c>residual-model.zip</c> itself.
    /// </summary>
    public PredictionResult PredictWithService(
        Dictionary<string, object>[] rows,
        InputSchemaInfo schema,
        string modelPath,
        string taskType,
        string? labelColumn = null,
        RegressionInterval? interval = null,
        CategoricalMapper.UnknownValueStrategy unknownStrategy = CategoricalMapper.UnknownValueStrategy.Auto)
    {
        var service = new PredictionService(_mlContext);
        var result = service.Predict(rows, schema, modelPath, taskType, labelColumn, interval, unknownStrategy);
        var far = MLoop.Core.Prediction.ServedRowAudit.DescribeFarPast(rows, DriftEvaluator.TrainedProfile(modelPath));
        return far.Count == 0 ? result
            : new PredictionResult { TaskType = result.TaskType, Rows = result.Rows, Metadata = result.Metadata, Warnings = [.. result.Warnings ?? [], .. far] };
    }

    /// <summary>
    /// Converts a CSV file to Dictionary rows for PredictionService consumption.
    /// Applies CLI-specific file preprocessing (encoding detection, index column removal,
    /// schema-based excluded column removal).
    /// </summary>
    /// <param name="csvPath">Path to input CSV file</param>
    /// <param name="trainedSchema">Optional trained schema for column exclusion</param>
    /// <param name="labelColumn">Optional label column name to exclude from rows</param>
    /// <returns>Array of dictionaries, one per row, with header names as keys</returns>
    public static Dictionary<string, object>[] LoadCsvAsRows(
        string csvPath,
        InputSchemaInfo? trainedSchema = null,
        string? labelColumn = null)
    {
        if (!File.Exists(csvPath))
        {
            throw new FileNotFoundException($"CSV file not found: {csvPath}");
        }

        return [.. ReadCsvRows(csvPath, trainedSchema, labelColumn)];
    }

    /// <summary>What to say of the numbers of a prepared file that lie far past every one the model at <paramref name="modelPath"/> was trained on; empty where nothing is known of its training rows.</summary>
    public static IReadOnlyList<string> FarPastTraining(string modelPath, string csvPath, InputSchemaInfo? trainedSchema, string? labelColumn)
        => DriftEvaluator.TrainedProfile(modelPath) is { Features.Count: > 0 } trained && File.Exists(csvPath)
            ? MLoop.Core.Prediction.ServedRowAudit.DescribeFarPast(ReadCsvRows(csvPath, trainedSchema, labelColumn), trained)
            : [];

    /// <summary>The rows of <see cref="LoadCsvAsRows"/> one at a time, for a reader that keeps none of them.</summary>
    public static IEnumerable<Dictionary<string, object>> ReadCsvRows(string csvPath, InputSchemaInfo? trainedSchema, string? labelColumn)
    {
        using var lines = File.ReadLines(csvPath, System.Text.Encoding.UTF8).GetEnumerator();
        if (!lines.MoveNext())
            yield break;

        // White space inside quotes tells a name from another (PlainCells): the parser has taken off the rest.
        var headers = CsvFieldParser.ParseFields(lines.Current);

        // Determine which columns to exclude
        var excludedIndices = new HashSet<int>();

        if (trainedSchema != null)
        {
            var excludedNames = new HashSet<string>(
                trainedSchema.Columns
                    .Where(c => c.Purpose == "Exclude")
                    .Select(c => c.Name),
                StringComparer.OrdinalIgnoreCase);

            for (int i = 0; i < headers.Length; i++)
            {
                if (excludedNames.Contains(headers[i]))
                {
                    excludedIndices.Add(i);
                }
            }
        }

        // Exclude label column from feature rows
        if (labelColumn != null)
        {
            for (int i = 0; i < headers.Length; i++)
            {
                if (headers[i].Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                {
                    excludedIndices.Add(i);
                    break;
                }
            }
        }

        // Build active header list (non-excluded)
        var activeHeaders = new List<(int Index, string Name)>();
        for (int i = 0; i < headers.Length; i++)
        {
            if (!excludedIndices.Contains(i))
            {
                activeHeaders.Add((i, headers[i]));
            }
        }

        // Parse data rows
        while (lines.MoveNext())
        {
            var line = lines.Current;
            if (string.IsNullOrWhiteSpace(line)) continue;

            var fields = CsvFieldParser.ParseFields(line);
            var row = new Dictionary<string, object>(activeHeaders.Count);

            foreach (var (colIdx, name) in activeHeaders)
            {
                if (colIdx >= fields.Length)
                {
                    row[name] = "";
                    continue;
                }

                var value = fields[colIdx];

                // Try numeric parsing: float with InvariantCulture, fallback to string
                if (float.TryParse(value, NumberStyles.Float | NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var numericValue))
                {
                    row[name] = numericValue;
                }
                else
                {
                    row[name] = value;
                }
            }

            yield return row;
        }
    }

    /// <summary>
    /// ② regression wave: adds [ScoreLowerBound, ScoreUpperBound] columns to a scored regression view.
    /// Heteroscedastic models (interval carries q + β and a sibling residual-model.zip exists) get a
    /// per-row width q·(max(σ(x),0)+β): the point Score is preserved as PointScore, the σ-model overwrites
    /// Score with its residual estimate, the band is computed from both, then Score is restored to the
    /// point prediction. Any failure (no σ-model, missing Features) falls back to the constant half-width
    /// so the CSV always carries the band — matching serve's behaviour (the two paths must not drift).
    /// </summary>
    private IDataView ApplyConformalBand(IDataView predictions, RegressionInterval interval, string modelPath)
    {
        if (interval.IsHeteroscedastic && File.Exists(ScoringModel.ResidualPathBeside(modelPath)))
        {
            try
            {
                var aux = ScoringModel.LoadResidual(_mlContext, modelPath)!;

                var withPoint = _mlContext.Transforms.CopyColumns("PointScore", "Score").Fit(predictions).Transform(predictions);
                var withSigma = aux.Transform(withPoint); // aux "Score" = σ(x), shadows the point Score (preserved as PointScore)
                if (withSigma.Schema.GetColumnOrNull("Score") is not null)
                {
                    var band = _mlContext.Transforms.CustomMapping<PointSigma, ScoreBand>(
                        (input, output) =>
                        {
                            // Single source for the per-row bounds: q·(max(σ,0)+β) around the score lives only in
                            // RegressionInterval.Around, shared with PredictionService's regression path
                            // so the CSV and the serve JSON can't drift on the band. input.Score
                            // here is the σ-model's raw residual estimate.
                            var (lower, upper) = interval.Around(input.PointScore, input.Score);
                            output.ScoreLowerBound = (float)lower;
                            output.ScoreUpperBound = (float)upper;
                        },
                        contractName: null).Fit(withSigma).Transform(withSigma);
                    // Restore Score to the point prediction (aux had shadowed it with σ).
                    return _mlContext.Transforms.CopyColumns("Score", "PointScore").Fit(band).Transform(band);
                }
            }
            catch
            {
                // fall through to constant-width band below
            }
        }

        var bandTransform = _mlContext.Transforms.CustomMapping<ScoreOnly, ScoreBand>(
            (input, output) =>
            {
                var (lower, upper) = interval.Around(input.Score);
                output.ScoreLowerBound = (float)lower;
                output.ScoreUpperBound = (float)upper;
            },
            contractName: null);
        return bandTransform.Fit(predictions).Transform(predictions);
    }

    // ② regression wave: CustomMapping shapes for wrapping a regression Score in its conformal band.
    private sealed class ScoreOnly
    {
        public float Score { get; set; }
    }

    private sealed class ScoreBand
    {
        public float ScoreLowerBound { get; set; }
        public float ScoreUpperBound { get; set; }
    }

    // Heteroscedastic band input: the preserved point prediction plus the σ-model's residual estimate
    // (which the σ-model emits into "Score").
    private sealed class PointSigma
    {
        public float PointScore { get; set; }
        public float Score { get; set; }
    }
}
