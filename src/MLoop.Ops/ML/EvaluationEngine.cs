using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Core.Training;
using MLoop.Ops;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// Engine for evaluating trained models on test data
/// </summary>
public class EvaluationEngine
{
    private readonly MLContext _mlContext;

    public EvaluationEngine()
    {
        _mlContext = new MLContext(seed: 42);
    }

    /// <summary>What one evaluation measured: the metrics, and for a classifier how its answers fell (<see cref="ConfusionCounts"/>).</summary>
    public sealed record Evaluation(Dictionary<string, double> Metrics, ConfusionCounts? Confusion)
    {
        /// <summary>
        /// How far the metrics move with the rows of this test file (<see cref="MetricBootstrap"/>), when it was asked for
        /// and the task has rows to resample; <c>null</c> otherwise.
        /// </summary>
        public MetricBootstrapResult? Uncertainty { get; init; }

        /// <summary>What the metrics leave out because the model was never taught it (<see cref="UntaughtClasses"/>), or <c>null</c>.</summary>
        public string? UntaughtClassNote { get; init; }
    }

    /// <summary>
    /// Evaluates a trained model on test data — the metrics and, for a classifier, the confusion counts, from one
    /// scoring of the file. They used to be two calls, each preparing the file, inferring its columns, loading
    /// the model and scoring every row again; a sliced evaluation paid that twice per slice.
    /// </summary>
    public async Task<Evaluation> EvaluateAsync(
        string modelPath,
        string testDataPath,
        string labelColumn,
        string taskType,
        CancellationToken cancellationToken = default,
        InputSchemaInfo? trainedSchema = null,
        string? groupColumn = null,
        string? userColumn = null,
        string? itemColumn = null,
        string? weightColumn = null,
        MLoop.Core.Metrics.MetricEngine? metricScripts = null,
        bool withInterval = false)
    {
        if (string.Equals(MLoop.Core.Models.TaskTypes.Canonical(taskType), MLoop.Core.Forecasting.PanelRows.Task, StringComparison.Ordinal))
            throw new NotSupportedException($"A model of many series is scored on a history, not on rows: {nameof(PanelEvaluation)}.{nameof(PanelEvaluation.Evaluate)}.");
        if (!string.IsNullOrEmpty(weightColumn) && !RowWeights.Supports(taskType))
            throw new NotSupportedException(
                $"Weighted evaluation (weight '{weightColumn}') applies to binary-classification, multiclass-classification and regression, not '{taskType}'.");

        return await Task.Run(async () =>
        {
            List<string> tempFiles = new();
            try
            {
                // Runtime ensured, and scored at the model's decision threshold when one was chosen: the
                // answers it gives in production.
                var trainedModel = ScoringModel.Load(_mlContext, modelPath, Notices.Warn, out var modelSchema, taskType);

                // Directory-based tasks (image classification, object detection) consume an image
                // directory, not a CSV — load via the matching directory loader and score before the
                // CSV-oriented LoadTestData path. Object detection is scored by mAP over predicted
                // boxes; image classification is multiclass over the loader's "Label" column (which
                // the training pipeline maps to a key, same as the CSV image-classification branch).
                if (MLoop.Core.Data.DataLoaderFactory.IsDirectoryBased(taskType))
                {
                    var dirData = MLoop.Core.Data.DataLoaderFactory.Create(taskType, _mlContext, Notices.Narrate)
                        .LoadData(testDataPath, labelColumn, taskType);
                    var dirScored = trainedModel.Transform(dirData);

                    if (taskType.Equals("object-detection", StringComparison.OrdinalIgnoreCase))
                        return new Evaluation(MetricSanitizer.SanitizeAndReturn(MLoop.Core.Evaluation.ObjectDetectionEvaluator.Evaluate(_mlContext, dirScored, MLoop.Core.Prediction.DetectionScoreThreshold.Default)), null);

                    // Read twice — metrics, then how the answers fell — so the answers are kept rather than the images scored
                    // again; only the answer columns, not every picture's bytes.
                    var untaught = UntaughtClasses.Count(dirData, "Label", dirScored, "Label");
                    var answers = new[] { "Label", "Score", "PredictedLabel" }.Where(c => dirScored.Schema.GetColumnOrNull(c) is not null).ToArray();
                    dirScored = MLoop.Search.RowCache.Of(_mlContext, _mlContext.Transforms.SelectColumns(answers).Fit(dirScored).Transform(dirScored));
                    return new Evaluation(MetricSanitizer.SanitizeAndReturn(EvaluateMulticlassClassification(dirScored, "Label")),
                        ConfusionCounts.Of(dirScored, taskType, labelColumn))
                    { UntaughtClassNote = UntaughtClasses.Note(untaught) };
                }

                // ranking/recommendation models reference the group/user/item columns
                // individually (MapValueToKey), so they must stay addressable at evaluate time — the
                // same preservation the train and predict paths apply. Without it InferColumns
                // merges them into the Features range and model.Transform crashes outright.
                var preserveColumns = new[] { groupColumn, userColumn, itemColumn, weightColumn }
                    .Where(c => !string.IsNullOrWhiteSpace(c))
                    .Select(c => c!)
                    .ToList();

                // Load test data (no label renaming - model pipeline transforms label column)
                var testData = LoadTestData(testDataPath, labelColumn, taskType, trainedSchema, preserveColumns, out tempFiles,
                    keepColumns: string.IsNullOrEmpty(weightColumn) ? null : [weightColumn]);

                // A series with a gap is not scored: its values would reach the model as NaN, and every metric is NaN with them
                if (MLoop.Core.Training.TrainingRunner.IsTimeSeriesTask(taskType) && !string.IsNullOrEmpty(labelColumn)
                    && testData.Schema.GetColumnOrNull(labelColumn) is not null)
                {
                    MLoop.Core.Data.MissingNumbers.RefuseGapsInSeries(testData, labelColumn);
                    // nor is one whose rows go back in time: it would be scored against points of another order
                    var order = MLoop.Core.Data.SeriesOrder.Read(testDataPath, labelColumn);
                    if (order.Problem is { } problem)
                        throw new MLoop.Core.Data.SeriesGapException($"{problem} {order.Mend}");
                    foreach (var doubt in order.Doubts)
                        Notices.Warn(doubt);
                }

                // Make predictions on test data
                // Model pipeline transforms the label column (e.g. MapValueToKey for classification)
                IDataView predictions;
                try
                {
                    predictions = trainedModel.Transform(testData);
                }
                catch (Exception ex) when (ex.Message.Contains("Schema mismatch") ||
                                           ex.Message.Contains("Vector<Single"))
                {
                    throw new InvalidOperationException(
                        $"Feature vector dimension mismatch during evaluation. " +
                        $"The test data's columns don't match the schema the model was trained on " +
                        $"(a feature column may be missing, renamed, or have a different type). The saved model " +
                        $"embeds its fitted featurizers, so this is a column-structure mismatch, not an unseen-value issue. " +
                        $"Ensure the test data has the same columns (names and types) as the training data. " +
                        $"Original error: {ex.Message}", ex);
                }

                // A classifier's rows are read twice — metrics, then confusion — so the scored rows are kept in
                // memory rather than read from the file and scored a second time.
                var classifier = ConfusionCounts.Applies(taskType);
                if (classifier)
                    predictions = MLoop.Search.RowCache.Of(_mlContext, predictions);

                // Evaluate based on task type using the original label column name
                // After model.Transform, classification labels are in Key type (via MapValueToKey)
                Dictionary<string, double> metrics;

                if (!string.IsNullOrEmpty(weightColumn))
                {
                    // The same weighted scoring training applies to its test partition.
                    metrics = (taskType.ToLowerInvariant() switch
                    {
                        "binary-classification" => WeightedMetrics.Binary(predictions, labelColumn, weightColumn),
                        "multiclass-classification" => WeightedMetrics.Multiclass(predictions, labelColumn, weightColumn),
                        _ => WeightedMetrics.Regression(predictions, labelColumn, weightColumn),
                    }) ?? throw new InvalidOperationException(
                        $"The predictions could not be scored by weight '{weightColumn}' — the columns the {taskType} metrics need are missing.");
                }
                else if (taskType.Equals("regression", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateRegression(predictions, labelColumn);
                }
                else if (taskType.Equals("classification", StringComparison.OrdinalIgnoreCase) ||
                         taskType.Equals("binary-classification", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateBinaryClassification(predictions, labelColumn);
                    // ML.NET's binary evaluator re-derives each answer from the score at its own threshold
                    // and ignores PredictedLabel. A model given a decision threshold or a calibration
                    // answers otherwise, so the metrics that depend on the answer are counted from the
                    // answers it gives.
                    if ((DecisionThreshold.ReadBeside(modelPath) is not null || ProbabilityCalibration.ReadBeside(modelPath) is not null)
                        && BinaryCounts.Metrics(predictions, labelColumn) is { } answered)
                        BinaryCounts.ReplaceAnswerMetrics(metrics, answered);
                }
                else if (taskType.Equals("multiclass-classification", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateMulticlassClassification(predictions, labelColumn);
                }
                else if (taskType.Equals("anomaly-detection", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateAnomalyDetection(predictions, labelColumn);
                }
                else if (taskType.Equals("clustering", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateClustering(predictions, labelColumn);
                }
                else if (taskType.Equals("ranking", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateRanking(predictions, labelColumn, groupColumn);
                }
                else if (taskType.Equals("forecasting", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateForecasting(predictions, labelColumn);
                }
                else if (taskType.Equals("time-series-anomaly", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateTimeSeriesAnomaly(predictions);
                }
                else if (taskType.Equals("recommendation", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateRecommendation(predictions, labelColumn);
                }
                else if (taskType.Equals("image-classification", StringComparison.OrdinalIgnoreCase) ||
                         taskType.Equals("text-classification", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateMulticlassClassification(predictions, "Label");
                }
                else if (taskType.Equals("ner", StringComparison.OrdinalIgnoreCase))
                {
                    // One tag per word: the multiclass evaluator reads one class per row and looked
                    // for a Score column NER does not have. Scored the way training scored it.
                    metrics = NerTagAccuracy.Measure(_mlContext, predictions, labelColumn).Metrics();
                }
                else if (taskType.Equals("question-answering", StringComparison.OrdinalIgnoreCase))
                {
                    // Scored the way training scored it: the best answer against the expected one.
                    var (exact, f1) = AnswerOverlap.Measure(predictions, labelColumn);
                    metrics = new Dictionary<string, double> { [AnswerOverlap.CharF1] = f1, [AnswerOverlap.ExactMatch] = exact };
                }
                else if (taskType.Equals("sentence-similarity", StringComparison.OrdinalIgnoreCase))
                {
                    metrics = EvaluateRegression(predictions, labelColumn);
                }
                else
                {
                    throw new NotSupportedException($"Task type '{taskType}' is not supported for evaluation.");
                }

                var confusion = classifier
                    ? ConfusionCounts.Of(predictions, taskType, labelColumn,
                        string.IsNullOrEmpty(weightColumn) ? null : RowWeights.Read(predictions, weightColumn), trainedSchema)
                    : null;

                // The project's metric scripts over the same scored rows, as training computes them.
                if (metricScripts is not null)
                {
                    // A column a script asks for is read from the file as the rows scored above were taken from it: prepared, and only the labeled ones.
                    var made = tempFiles;
                    var file = new MLoop.Core.Metrics.ScoredFile(() =>
                    {
                        var prepared = ScoringPrep.Apply(testDataPath, trainedSchema, taskType, preserveColumns);
                        if (prepared != testDataPath)
                            made.Add(prepared);
                        return LabeledRows.Only(prepared, labelColumn, taskType, made);
                    });
                    await metricScripts.AddToAsync(metrics, _mlContext, predictions, taskType, labelColumn, file: file).ConfigureAwait(false);
                }

                // Single-authority guard: normalize any non-finite metric (NaN/±∞) to the
                // direction-aware worst before it is returned/persisted (mirrors the training
                // path in TrainingRunner.RunAsync). System.Text.Json cannot serialize non-finite.
                var uncertainty = withInterval ? IntervalsOf(predictions, taskType, labelColumn, weightColumn, metrics) : null;
                return new Evaluation(MetricSanitizer.SanitizeAndReturn(metrics), confusion)
                {
                    Uncertainty = uncertainty,
                    UntaughtClassNote = classifier
                        ? UntaughtClasses.Note(UntaughtClasses.Count(testData, labelColumn, predictions, ConfusionCounts.ScoredLabelColumn(taskType, labelColumn)))
                        : null,
                };
            }
            finally
            {
                // Clean up temp files AFTER all lazy data consumption is complete
                foreach (var tempFile in tempFiles)
                {
                    if (File.Exists(tempFile))
                    {
                        try { File.Delete(tempFile); } catch (IOException) { }
                    }
                }
            }
        }, cancellationToken);
    }

    /// <summary>
    /// The bootstrap intervals of the metrics of a binary, multiclass or regression evaluation, kept only for the
    /// metrics whose value, recomputed by the interval's own arithmetic, is the value being reported — an interval
    /// around a different number would mislead. <c>null</c> for a task without rows to resample.
    /// </summary>
    private static MetricBootstrapResult? IntervalsOf(
        IDataView predictions, string taskType, string labelColumn, string? weightColumn, Dictionary<string, double> reported)
    {
        var rows = MLoop.Core.Models.TaskTypes.Canonical(taskType) switch
        {
            "binary-classification" => WeightedMetrics.ReadBinary(predictions, labelColumn, weightColumn),
            "multiclass-classification" => WeightedMetrics.ReadMulticlass(predictions, labelColumn, weightColumn),
            "regression" => WeightedMetrics.ReadRegression(predictions, labelColumn, weightColumn),
            _ => null,
        };
        if (rows is null)
            return null;

        var result = MetricBootstrap.Measure(rows);
        if (result.Intervals.Count == 0 || rows.Compute() is not { } recomputed)
            return result;

        var agreeing = result.Intervals
            .Where(i => recomputed.TryGetValue(i.Key, out var again) && reported.TryGetValue(i.Key, out var shown)
                && Math.Abs(again - shown) <= 1e-6 * Math.Max(1, Math.Abs(shown)))
            .ToDictionary(i => i.Key, i => i.Value);
        return result with
        {
            Intervals = agreeing,
            Note = agreeing.Count == 0 ? "the resampled metrics do not reproduce the reported values" : result.Note,
        };
    }

    /// <summary>
    /// Each test row's loss under this model, in file order — what a paired comparison of two models
    /// on the same rows reads (<see cref="PairedComparison"/>) — with each row's weight when
    /// <paramref name="weightColumn"/> is given. <c>null</c> when the task has no per-row measure. <paramref name="metric"/>, the metric
    /// the models are for, decides which loss (<see cref="PairedComparison.MeasureOf"/>).
    /// </summary>
    public async Task<(double[] Losses, double[]? Weights)?> RowLossesAsync(
        string modelPath,
        string testDataPath,
        string labelColumn,
        string taskType,
        InputSchemaInfo? trainedSchema,
        string? weightColumn = null,
        string? metric = null,
        CancellationToken cancellationToken = default)
    {
        if (PairedComparison.MeasureOf(taskType, metric) is null)
            return null;
        return await ScoreAsync<(double[] Losses, double[]? Weights)?>(modelPath, testDataPath, labelColumn, taskType, trainedSchema, weightColumn,
            (scored, weights) => PairedComparison.RowLosses(scored, taskType, labelColumn, metric) is { } losses ? (losses, weights) : null,
            cancellationToken);
    }

    /// <summary>
    /// How this classifier's answers fell against the test labels (<see cref="ConfusionCounts"/>), each row
    /// counting by <paramref name="weightColumn"/> when given; <c>null</c> for a task that does not answer with a
    /// class (<see cref="ConfusionCounts.Applies"/>). <paramref name="testDataPath"/> is a picture folder for image
    /// classification. For the metrics too, <see cref="EvaluateAsync"/> gives both from one scoring.
    /// </summary>
    public async Task<ConfusionCounts?> ConfusionAsync(
        string modelPath,
        string testDataPath,
        string labelColumn,
        string taskType,
        InputSchemaInfo? trainedSchema,
        string? weightColumn = null,
        CancellationToken cancellationToken = default)
    {
        if (!ConfusionCounts.Applies(taskType))
            return null;
        return await ScoreAsync(modelPath, testDataPath, labelColumn, taskType, trainedSchema, weightColumn,
            (scored, weights) => ConfusionCounts.Of(scored, taskType, labelColumn, weights, trainedSchema),
            cancellationToken);
    }

    /// <summary>
    /// Each labeled test row's (probability, label, weight) under a binary model — what a decision threshold
    /// is chosen from (<see cref="DecisionThreshold.Choose"/>). <c>null</c> when the model gives no probability.
    /// </summary>
    public Task<IReadOnlyList<(double Probability, bool Positive, double Weight)>?> ThresholdRowsAsync(
        string modelPath,
        string testDataPath,
        string labelColumn,
        InputSchemaInfo? trainedSchema,
        string? weightColumn = null,
        CancellationToken cancellationToken = default,
        ScoringLayers layers = ScoringLayers.All)
        => ScoreAsync(modelPath, testDataPath, labelColumn, "binary-classification", trainedSchema, weightColumn,
            (scored, weights) => DecisionThreshold.RowsOf(scored, labelColumn, weights), cancellationToken, layers);

    /// <summary>
    /// Each labeled row's (class probabilities, true slot, weight) from a multiclass model scored on
    /// <paramref name="testDataPath"/> — what a temperature is fit on. <c>null</c> when the scores are
    /// not the label's class probabilities.
    /// </summary>
    public Task<IReadOnlyList<(float[] Probabilities, int Label, double Weight)>?> MulticlassCalibrationRowsAsync(
        string modelPath,
        string testDataPath,
        string labelColumn,
        InputSchemaInfo? trainedSchema,
        string? weightColumn = null,
        CancellationToken cancellationToken = default,
        ScoringLayers layers = ScoringLayers.All)
        => ScoreAsync(modelPath, testDataPath, labelColumn, "multiclass-classification", trainedSchema, weightColumn,
            (scored, weights) => ProbabilityCalibration.MulticlassRowsOf(scored, labelColumn, weights), cancellationToken, layers);

    /// <summary>Scores the test file the way <see cref="EvaluateAsync"/> does and hands the scored rows (and weights) to <paramref name="read"/>.</summary>
    private Task<T> ScoreAsync<T>(
        string modelPath, string testDataPath, string labelColumn, string taskType, InputSchemaInfo? trainedSchema,
        string? weightColumn, Func<IDataView, double[]?, T> read, CancellationToken cancellationToken,
        ScoringLayers layers = ScoringLayers.All)
        => Task.Run(() =>
        {
            List<string> tempFiles = new();
            try
            {
                var model = ScoringModel.Load(_mlContext, modelPath, Notices.Warn, taskType, layers);
                // A picture folder is read by its task's directory loader, as EvaluateAsync reads it; it has no column to weigh by.
                if (MLoop.Core.Data.DataLoaderFactory.IsDirectoryBased(taskType))
                    return read(model.Transform(MLoop.Core.Data.DataLoaderFactory.Create(taskType, _mlContext, Notices.Narrate)
                        .LoadData(testDataPath, labelColumn, taskType)), null);
                var keep = string.IsNullOrEmpty(weightColumn) ? null : new[] { weightColumn };
                var testData = LoadTestData(testDataPath, labelColumn, taskType, trainedSchema, keep, out tempFiles, keepColumns: keep);
                var scored = model.Transform(testData);
                var weights = string.IsNullOrEmpty(weightColumn) ? null : RowWeights.Read(scored, weightColumn);
                return read(scored, weights);
            }
            finally
            {
                foreach (var tempFile in tempFiles)
                    if (File.Exists(tempFile))
                        try { File.Delete(tempFile); } catch (IOException) { }
            }
        }, cancellationToken);

    private IDataView LoadTestData(string testDataPath, string labelColumn, string taskType, InputSchemaInfo? trainedSchema, IReadOnlyList<string>? preserveColumns, out List<string> tempFiles,
        IReadOnlyCollection<string>? keepColumns = null)
    {
        // Apply the single shared inference preprocessing sequence (encoding → flatten → index →
        // schema-based exclude / data-dependent fallback). This is the same path predict uses, which
        // is what makes the test feature vector reproduce the model's training-time width. Converging
        // here fixed CP949 encoding and index/excluded columns left in place, and closed the
        // flatten/constant gaps that the previous per-engine reimplementation hid.
        // A file with two columns of a name the model reads has no single input of that name; the load below would take the last of
        // them, and explain, threshold, calibrate and evaluate would each answer from a column nobody chose.
        if (trainedSchema is not null && TrainingInput.HeaderRecord(testDataPath) is { } header
            && SchemaValidator.FeatureColumnsNamedTwice(trainedSchema, header) is { Count: > 0 } twice)
            throw new MLoop.Core.Data.ColumnLayoutException(
                "The file has more than one column with the name of a column the model reads: "
                + string.Join("; ", twice.Select(t => $"'{t.Name}' is columns {string.Join(", ", t.Positions)}"))
                + ". Only one of them could be the model's input, and which would be a guess. "
                + TrainingInput.DuplicateColumnGuidance);

        // The steps training applied to its file, on this one: without them the model is measured on columns and values it never saw.
        var notes = new List<string>();
        var prepared = ScoringPrep.Apply(testDataPath, trainedSchema, taskType, keepColumns, notes);
        foreach (var note in notes)
            Notices.Warn(note);
        string loadPath = InferenceDataPreprocessor.Prepare(prepared, labelColumn, trainedSchema, out tempFiles, keepColumns: keepColumns);
        if (prepared != testDataPath)
            tempFiles.Add(prepared);

        // evaluate and predict check the file against the schema before they come here; threshold, calibrate, explain and the gate do not,
        // and the model's own refusal speaks of vectors.
        if (trainedSchema is not null && TrainingRunner.ReadsFeatureColumns(taskType) && SchemaValidator.HeaderOf(loadPath) is { } columns
            && trainedSchema.Columns.Where(c => c.Purpose == "Feature" && !CsvDataLoader.IsLikelyIndexColumn(c.Name))
                .Select(c => c.Name).Except(columns.Select(c => c.Trim()), StringComparer.OrdinalIgnoreCase).ToList() is { Count: > 0 } missing)
            throw new ColumnLayoutException(
                $"The file lacks column(s) the model reads: {string.Join(", ", missing)}. Add them, spelled as in the training data.");

        if (!string.IsNullOrEmpty(labelColumn) && SchemaValidator.HeaderOf(loadPath) is { } named
            && !named.Any(c => c.Trim().Equals(labelColumn, StringComparison.OrdinalIgnoreCase)))
            throw new MissingLabelsException(
                $"The file has no label column '{labelColumn}': there is no answer to score the model against. Columns: {string.Join(", ", named)}. " +
                "Give the rows their known answers in that column.");

        // A model trained before this was refused would still compare its answers with themselves.
        if (LabelNameCheck.Refusal(taskType, labelColumn) is { } nameRefusal)
            throw new InvalidOperationException(nameRefusal);

        // A row without an answer is not scored. The commands say how many (LabeledRows.NoteAsync); one that scores a file many
        // times would say it as often here.
        loadPath = LabeledRows.Only(loadPath, labelColumn, taskType, tempFiles);

        // A label the loader cannot read loads as a missing number, further down the file than it types the column from: every
        // metric below would be computed on what is left of the rows, with nothing said. Every command that scores a labeled
        // file loads it here.
        if (NumericLabelCheck.FileRefusal(loadPath, labelColumn, taskType) is { } labelRefusal)
            throw new UnreadableLabelException(labelRefusal);

        // Infer column types from the data
        // A task without a label (clustering) records an empty one: no column to find, not a column named "".
        var loaderOptions = ColumnLayoutInference.Infer(_mlContext, loadPath, string.IsNullOrEmpty(labelColumn) ? null : labelColumn).Options;

        // Shared non-label reconciliation — overrides feature types from the trained schema
        // (including the "String" raw-type-name case that predict had but evaluate
        // lacked), enables RFC 4180 quoting (likewise predict-only before), and splits
        // preserved group/user/item columns out of any merged Features range (the evaluate twin
        // of predict's). The label is deliberately left to the inferred layout + the task-specific handling
        // below, so the helper does not touch it.
        // A weight column the model itself reads as a feature is not split out of the feature range (the vector would
        // lose a slot and the model refuse it) — it is read a second time under its own name instead.
        var modelReads = (keepColumns ?? [])
            .Where(k => trainedSchema?.Columns.Any(c => c.Purpose == "Feature" && c.Name.Equals(k, StringComparison.OrdinalIgnoreCase)) == true)
            .ToList();
        CsvDataLoader.ReconcileInferredSchemaForInference(loaderOptions, trainedSchema, labelColumn, loadPath,
            preserveColumns?.Where(c => !modelReads.Contains(c, StringComparer.OrdinalIgnoreCase)),
            alsoReadByName: modelReads);

        // The label loads as training loaded it: the saved schema's type through the one rule
        // (LabelKinds) training and predict follow. Inferred from this file instead, a numeric
        // multiclass label read as a number here and as a string in training, or the reverse, and the
        // model's key mapping refused the column. Without a recorded label (an old schema), a yes/no
        // reading is corrected as before: multiclass to a string, regression to a number.
        var recordedLabel = trainedSchema?.Columns.FirstOrDefault(c => c.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase));
        bool isMulticlass = taskType.Equals("multiclass-classification", StringComparison.OrdinalIgnoreCase);
        bool isRegressionEval = taskType.Equals("regression", StringComparison.OrdinalIgnoreCase);
        bool isBinaryEvaluation = taskType.Equals("binary-classification", StringComparison.OrdinalIgnoreCase);
        if (loaderOptions.Columns != null)
        {
            foreach (var col in loaderOptions.Columns)
            {
                if (col.Name == null || !col.Name.Equals(labelColumn, StringComparison.OrdinalIgnoreCase))
                    continue;
                if (recordedLabel != null && LabelKinds.AppliesAtTraining(taskType))
                    col.DataKind = LabelKinds.For(taskType, recordedLabel.DataType);
                else if (col.DataKind == DataKind.Boolean && isMulticlass)
                    col.DataKind = DataKind.String;
                else if (col.DataKind == DataKind.Boolean && (isRegressionEval || TaskTypes.Canonical(taskType) == "recommendation"))
                    col.DataKind = DataKind.Single;
                // A binary label written as other numbers (0.0 / 1.0) is read as its two spellings, as training read it
                // (CsvDataLoader), and converted below with the vocabulary the schema recorded.
                else if (col.DataKind is DataKind.Single or DataKind.Double && isBinaryEvaluation)
                    col.DataKind = DataKind.String;
                // A file whose only class happens to be a yes/no word (t of t / x) is still that model's label, not a Boolean.
                else if (col.DataKind == DataKind.Boolean && isBinaryEvaluation
                    && recordedLabel?.CategoricalValues is { Count: > 0 } trained && !BinaryLabelVocabulary.AreYesNoWords(trained))
                    col.DataKind = DataKind.String;
            }
        }

        // Create text loader with inferred schema
        var textLoader = _mlContext.Data.CreateTextLoader(loaderOptions);

        // Load the data
        var dataView = textLoader.Load(loadPath);

        // Binary classification with string labels (OK/NG, Yes/No, etc.)
        // CsvDataLoader converts string labels to Boolean during training, but
        // EvaluationEngine loads raw CSV where labels are still strings.
        // Apply the same conversion here to match the model's expected input type.
        bool isBinary = taskType.Equals("binary-classification", StringComparison.OrdinalIgnoreCase)
            || taskType.Equals("classification", StringComparison.OrdinalIgnoreCase);

        if (isBinary)
        {
            var labelSchema = dataView.Schema.GetColumnOrNull(labelColumn);
            if (labelSchema.HasValue && labelSchema.Value.Type is TextDataViewType)
            {
                if (UnknownClasses(dataView, labelColumn, recordedLabel?.CategoricalValues) is { } unknown)
                    throw new UnreadableLabelException(unknown, ofClass: true);
                dataView = ConvertStringLabelToBoolean(dataView, labelColumn, recordedLabel?.CategoricalValues);
            }
        }

        return dataView;
    }

    /// <summary>
    /// Converts a String label column to Boolean for binary classification evaluation.
    /// The conversion is training's (<see cref="BinaryLabelConversion"/>), read by the values the model was trained on:
    /// decided from this file alone, a file that holds one class could not be scored.
    /// </summary>
    internal IDataView ConvertStringLabelToBoolean(IDataView dataView, string labelColumn, IReadOnlyCollection<string>? trainedValues = null)
        => BinaryLabelConversion.ToBoolean(_mlContext, dataView, labelColumn, trainedValues).Data;

    /// <summary>Why a text label cannot be read as the model's two classes (<see cref="BinaryLabelVocabulary.ClassOf"/>), or <c>null</c> when it can.</summary>
    private static string? UnknownClasses(IDataView data, string labelColumn, IReadOnlyCollection<string>? trainedValues)
    {
        if (trainedValues is null || BinaryLabelVocabulary.Order(trainedValues) is not { } classes)
            return null;
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        var column = data.Schema[labelColumn];
        using (var cursor = data.GetRowCursor([column]))
        {
            var getter = cursor.GetGetter<ReadOnlyMemory<char>>(column);
            ReadOnlyMemory<char> value = default;
            while (cursor.MoveNext())
            {
                getter(ref value);
                if (value.ToString().Trim() is { Length: > 0 } text)
                    counts[text] = counts.GetValueOrDefault(text) + 1;
            }
        }
        var unknown = counts.Where(c => BinaryLabelVocabulary.ClassOf(c.Key, trainedValues) is null).ToList();
        if (unknown.Count == 0)
            return null;
        var named = string.Join(", ", unknown.Take(3).Select(u => $"'{u.Key}'")) + (unknown.Count > 3 ? ", …" : "");
        return $"The label column '{labelColumn}' has {unknown.Sum(u => u.Value)} row(s) with a value that is neither of the model's classes " +
               $"({classes.Negative}, {classes.Positive}): {named}. Write the class in those rows, or leave the cell empty where the answer is not known.";
    }

    private Dictionary<string, double> EvaluateRegression(IDataView predictions, string labelColumn)
    {
        var metrics = MetricReport.Describe(_mlContext.Regression.Evaluate(predictions, labelColumnName: labelColumn, scoreColumnName: "Score"));
        if (WeightedMetrics.MeanAbsolutePercentageError(predictions, labelColumn) is { } mape)
            metrics["mape"] = mape;

        // A file of no row, one row, or one label value cannot give an r²: the evaluator answers zeros or a number in
        // the millions. Marked undefined here, the sanitizer at the end of EvaluateAsync records the worst value.
        if (RegressionHoldout.MarkUndefined(metrics, RegressionHoldout.Count(predictions, labelColumn), "evaluated file") is { } undefined)
            Notices.Warn(undefined);

        return metrics;
    }

    private Dictionary<string, double> EvaluateBinaryClassification(IDataView predictions, string labelColumn)
    {
        BinaryClassificationMetrics metrics;
        try
        {
            metrics = _mlContext.BinaryClassification.Evaluate(predictions, labelColumnName: labelColumn, scoreColumnName: "Score");
        }
        catch (ArgumentOutOfRangeException) when (BinaryCounts.Metrics(predictions, labelColumn) is { } counts)
        {
            // One class only (AUC undefined, and ML.NET computes it with everything else): the
            // counts still say how many rows the model got wrong, which is the question on a subset.
            if (CalibrationError.Binary(predictions, labelColumn) is { } countsEce)
                counts[CalibrationError.MetricName] = countsEce;
            return counts;
        }

        var result = MetricReport.Describe(metrics);
        if (CalibrationError.Binary(predictions, labelColumn) is { } ece)
            result[CalibrationError.MetricName] = ece;
        return result;
    }

    private Dictionary<string, double> EvaluateMulticlassClassification(IDataView predictions, string labelColumn)
    {
        var metrics = _mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: labelColumn, scoreColumnName: "Score");

        var result = MetricReport.Describe(metrics);
        if (CalibrationError.Multiclass(predictions, labelColumn) is { } ece)
            result[CalibrationError.MetricName] = ece;
        return result;
    }

    private Dictionary<string, double> EvaluateRecommendation(IDataView predictions, string labelColumn)
    {
        var metricsDict = new Dictionary<string, double>();

        try
        {
            // Non-finite values are normalized centrally by MetricSanitizer at EvaluateAsync's
            // return (direction-aware worst) — a local NaN→0 guard would wrongly launder a broken
            // error metric into a perfect-looking 0.
            var metrics = _mlContext.Regression.Evaluate(predictions, labelColumnName: labelColumn);
            metricsDict["rmse"] = metrics.RootMeanSquaredError;
            metricsDict["mae"] = metrics.MeanAbsoluteError;
            metricsDict["r_squared"] = metrics.RSquared;
        }
        catch
        {
            // Evaluation may fail with schema mismatch
        }

        return metricsDict;
    }

    private Dictionary<string, double> EvaluateTimeSeriesAnomaly(IDataView predictions)
    {
        var metricsDict = new Dictionary<string, double>();

        var predCol = predictions.Schema.GetColumnOrNull("Prediction");
        if (predCol.HasValue)
        {
            long anomalyCount = 0;
            long totalCount = 0;

            using var cursor = predictions.GetRowCursor(new[] { predCol.Value });
            var getter = cursor.GetGetter<VBuffer<double>>(predCol.Value);

            while (cursor.MoveNext())
            {
                VBuffer<double> pred = default;
                getter(ref pred);
                var values = pred.DenseValues().ToArray();
                totalCount++;
                if (values.Length > 0 && values[0] != 0)
                    anomalyCount++;
            }

            metricsDict["anomaly_count"] = anomalyCount;
            metricsDict["total_count"] = totalCount;
            metricsDict["detection_rate"] = totalCount > 0 ? (double)anomalyCount / totalCount : 0;
        }

        return metricsDict;
    }

    private Dictionary<string, double> EvaluateForecasting(IDataView predictions, string labelColumn)
    {
        var metricsDict = new Dictionary<string, double>();

        // Forecasting evaluation: extract forecast vs actual from the transformed data
        // The SSA model outputs ForecastedValues as VBuffer<float>
        try
        {
            var forecastCol = predictions.Schema.GetColumnOrNull("ForecastedValues");
            var actualCol = predictions.Schema.GetColumnOrNull(labelColumn);

            if (forecastCol.HasValue && actualCol.HasValue)
            {
                // The last `horizon` rows are the held-out stretch, and the forecast that looks at them is the one made at the
                // row before them: the last row's forecast is of the points beyond the file (see TrainingRunner's holdout).

                using var cursor = predictions.GetRowCursor(new[] { forecastCol.Value, actualCol.Value });
                var forecastGetter = cursor.GetGetter<VBuffer<float>>(forecastCol.Value);
                var actualGetter = cursor.GetGetter<float>(actualCol.Value);

                VBuffer<float> forecastBuffer = default;
                var forecastsByRow = new List<float[]>();
                var actualValues = new List<float>();
                while (cursor.MoveNext())
                {
                    float val = 0;
                    actualGetter(ref val);
                    actualValues.Add(val);
                    forecastGetter(ref forecastBuffer);
                    forecastsByRow.Add(forecastBuffer.DenseValues().ToArray());
                }

                var horizon = forecastsByRow.Count > 0 ? forecastsByRow[^1].Length : 0;
                var forecastedValues = actualValues.Count > horizon && horizon > 0
                    ? forecastsByRow[actualValues.Count - horizon - 1]
                    : [];
                if (forecastedValues.Length > 0 && actualValues.Count > forecastedValues.Length)
                {
                    var holdoutStart = actualValues.Count - horizon;
                    var holdoutActual = actualValues.Skip(holdoutStart).Take(horizon).ToArray();

                    double sumAbsError = 0, sumSqError = 0, sumAbsPercentError = 0;
                    int validMapeCount = 0;

                    for (int i = 0; i < horizon; i++)
                    {
                        var actual = (double)holdoutActual[i];
                        var predicted = (double)forecastedValues[i];
                        var error = actual - predicted;

                        sumAbsError += Math.Abs(error);
                        sumSqError += error * error;

                        if (Math.Abs(actual) > 1e-10)
                        {
                            sumAbsPercentError += Math.Abs(error / actual);
                            validMapeCount++;
                        }
                    }

                    metricsDict["mae"] = sumAbsError / horizon;
                    metricsDict["rmse"] = Math.Sqrt(sumSqError / horizon);
                    metricsDict["mape"] = validMapeCount > 0 ? sumAbsPercentError / validMapeCount : 0;
                    metricsDict["horizon"] = horizon;
                }
            }
        }
        catch
        {
            // Forecasting evaluation may fail with schema mismatch
        }

        return metricsDict;
    }

    private Dictionary<string, double> EvaluateRanking(IDataView predictions, string labelColumn, string? groupColumn)
    {
        var metricsDict = new Dictionary<string, double>();

        // The queries are the test file's own (see RankingQueries): the model's "GroupId" key knows only the queries it trained on.
        var (queryScored, groupIdCol) = MLoop.Core.Evaluation.RankingQueries.Of(_mlContext, predictions, groupColumn);
        predictions = queryScored;
        MLoop.Core.Evaluation.RankingQueries.RefuseRowsWithoutQuery(predictions, groupIdCol, groupColumn);

        try
        {
            var metrics = _mlContext.Ranking.Evaluate(predictions,
                labelColumnName: labelColumn,
                rowGroupColumnName: groupIdCol);

            var ndcg = metrics.NormalizedDiscountedCumulativeGains;
            var dcg = metrics.DiscountedCumulativeGains;

            for (int level = 0; level < ndcg.Count; level++)
                metricsDict[$"ndcg_at_{level + 1}"] = double.IsNaN(ndcg[level]) ? 0 : ndcg[level];
            for (int level = 0; level < dcg.Count; level++)
                metricsDict[$"dcg_at_{level + 1}"] = double.IsNaN(dcg[level]) ? 0 : dcg[level];

            var primaryNdcg = ndcg.Count > 0 ? ndcg[ndcg.Count - 1] : 0;
            metricsDict["ndcg"] = double.IsNaN(primaryNdcg) ? 0 : primaryNdcg;
        }
        catch
        {
            // Evaluation may fail if group column format is incompatible
        }

        return metricsDict;
    }

    private Dictionary<string, double> EvaluateClustering(IDataView predictions, string labelColumn)
    {
        var metricsDict = new Dictionary<string, double>();

        // ML.NET built-in clustering evaluation.
        // featureColumnName is REQUIRED for ML.NET to compute the Davies-Bouldin Index — without
        // it DBI comes back 0 (the evaluate-path twin, fixed identically in TrainingRunner's
        // K-search). The clustering pipeline concatenates features into "Features", same as training.
        try
        {
            var metrics = _mlContext.Clustering.Evaluate(predictions, scoreColumnName: "Score", featureColumnName: "Features");
            foreach (var (name, value) in MetricReport.Describe(metrics))
                metricsDict[name] = value;
        }
        catch
        {
            // Evaluation may fail if label column has incompatible format
        }

        // Cluster distribution from PredictedLabel
        var predictedLabelCol = predictions.Schema.GetColumnOrNull("PredictedLabel");
        if (predictedLabelCol.HasValue)
        {
            var clusterCounts = new Dictionary<uint, long>();

            using (var cursor = predictions.GetRowCursor(new[] { predictedLabelCol.Value }))
            {
                var getter = cursor.GetGetter<uint>(predictedLabelCol.Value);
                while (cursor.MoveNext())
                {
                    uint clusterId = 0;
                    getter(ref clusterId);
                    clusterCounts[clusterId] = clusterCounts.GetValueOrDefault(clusterId) + 1;
                }
            }

            if (clusterCounts.Count > 0)
            {
                var totalCount = clusterCounts.Values.Sum();
                var largestCluster = clusterCounts.Values.Max();
                metricsDict["cluster_count"] = clusterCounts.Count;
                metricsDict["largest_cluster_ratio"] = totalCount > 0 ? (double)largestCluster / totalCount : 0;
            }
        }

        return metricsDict;
    }

    private Dictionary<string, double> EvaluateAnomalyDetection(IDataView predictions, string labelColumn)
    {
        var metricsDict = new Dictionary<string, double>();

        // Try ML.NET built-in anomaly evaluation
        try
        {
            var metrics = _mlContext.AnomalyDetection.Evaluate(predictions, labelColumnName: labelColumn);
            metricsDict["auc"] = double.IsNaN(metrics.AreaUnderRocCurve) ? 0 : metrics.AreaUnderRocCurve;
            metricsDict["detection_rate_at_fp5"] = metrics.DetectionRateAtFalsePositiveCount;
        }
        catch
        {
            // Label format may not match expected type - fall back to manual
        }

        // Manual counting from PredictedLabel
        var predictedLabelCol = predictions.Schema.GetColumnOrNull("PredictedLabel");
        if (predictedLabelCol.HasValue)
        {
            long totalCount = 0;
            long anomalyCount = 0;

            using (var cursor = predictions.GetRowCursor(new[] { predictedLabelCol.Value }))
            {
                var getter = cursor.GetGetter<bool>(predictedLabelCol.Value);
                while (cursor.MoveNext())
                {
                    bool isAnomaly = false;
                    getter(ref isAnomaly);
                    totalCount++;
                    if (isAnomaly) anomalyCount++;
                }
            }

            metricsDict["anomaly_count"] = anomalyCount;
            metricsDict["total_count"] = totalCount;
            metricsDict["detection_rate"] = totalCount > 0 ? (double)anomalyCount / totalCount : 0;
        }

        return metricsDict;
    }
}
