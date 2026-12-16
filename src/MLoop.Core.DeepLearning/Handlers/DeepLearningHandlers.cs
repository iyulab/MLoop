using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.TorchSharp;
using Microsoft.ML.Vision;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Training;

namespace MLoop.Core.DeepLearning;

/// <summary>
/// Deep-learning task handlers (TensorFlow/TorchSharp-backed): image-classification,
/// text-classification, sentence-similarity, ner, object-detection, question-answering.
///
/// Moved out of <c>MLoop.Core.Training.TrainingRunner</c> into this
/// optional <c>MLoop.Core.DeepLearning</c> assembly, so the Microsoft.ML.TorchSharp /
/// Microsoft.ML.Vision usings — and their heavy native runtime dependencies — no longer live in
/// MLoop.Core. Invoked via <see cref="DeepLearningModule"/>, which is registered with
/// <see cref="DeepLearningRegistry"/> by consumers (MLoop.CLI / MLoop.API) that opt into DL support.
/// </summary>
internal static class DeepLearningHandlers
{
    /// <summary>The share of its input <c>ImageClassificationTrainer</c> validates on by default (10%).</summary>
    private const double TrainerValidationFraction = 0.1;

    public static async Task<TrainedModel> RunImageClassificationAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken)
    {
        // Trained through an image encoder (--encoder): a linear head on the encoder's vectors, no TensorFlow.
        if (MLoop.Core.Runtime.RuntimeManager.TrainsThroughImageEncoder(config.Task, config.ImageEncoder))
            return await EncodedImageClassification.RunAsync(mlContext, log, trainSet, testSet, config, progress, cancellationToken).ConfigureAwait(false);

        return await Task.Run(() =>
        {
            log($"Image classification: label='{config.LabelColumn}', TensorFlow transfer learning");

            // --balance oversamples the training partition only — the split has already set the held-out images aside.
            // The trainer validates on a slice of what it is given (10% unless told otherwise) to stop early; that
            // slice is taken here, before balancing, so no copy of an image is both trained and validated on.
            IDataView? validation = null;
            var balancing = ClassBalance.Requested(config.Balance);
            if (balancing)
            {
                (trainSet, validation) = ImageDirectoryLoader.HoldOut(mlContext, trainSet, config.LabelColumn, TrainerValidationFraction);
                var (balanced, outcome) = ImageDirectoryLoader.Balance(mlContext, trainSet, config.LabelColumn, config.Balance!);
                trainSet = balanced;
                log($"Balance (training split): {outcome.Message}");
            }

            // The ImageClassification trainer requires raw image bytes as its feature
            // column. ImageDirectoryLoader produces an "ImagePath" string column, so
            // LoadRawImageBytes reads each file into a VarVector<byte> before fitting.
            var images = trainSet.GetColumn<string>(ImageDirectoryLoader.ImagePathColumn).Count();
            var fitProgress = new ImageClassificationProgress(progress, "Image classification (TensorFlow)", images);
            var inputs = mlContext.Transforms.Conversion.MapValueToKey("Label", config.LabelColumn)
                .Append(mlContext.Transforms.LoadRawImageBytes(
                    outputColumnName: "ImageBytes", imageFolder: null, inputColumnName: "ImagePath"));
            var options = new ImageClassificationTrainer.Options
            {
                FeatureColumnName = "ImageBytes",
                LabelColumnName = "Label",
                Epoch = ImageClassificationProgress.MaxEpochs,
                MetricsCallback = fitProgress.OnMetrics
            };
            if (balancing)
            {
                // The validation slice in the trainer's input schema: the key mapping fitted on the same training rows
                // the pipeline fits on, so the keys agree. No slice (classes too small to spare one) → no fraction of
                // the balanced rows either, which would hold copies.
                if (validation is not null)
                    options.ValidationSet = inputs.Fit(trainSet).Transform(validation);
                else
                    options.ValidationSetFraction = null;
            }
            var pipeline = inputs
                .Append(mlContext.MulticlassClassification.Trainers.ImageClassification(options))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            log($"Image classification featurizes {images:N0} images once, then trains for at most " +
                $"{ImageClassificationProgress.MaxEpochs} epochs (stopping early once accuracy stops improving); " +
                "the time limit does not shorten it.");

            var trialChannel = new TrialProgressChannel(progress);

            var model = pipeline.Fit(trainSet);
            var predictions = model.Transform(testSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "Label");

            var metricsDict = new Dictionary<string, double>
            {
                ["macro_accuracy"] = metrics.MacroAccuracy,
                ["micro_accuracy"] = metrics.MicroAccuracy,
                ["log_loss"] = metrics.LogLoss
            };

            trialChannel.ReportCompleted(
                TrainerDescriptor.Of("ImageClassification (TF)"), "accuracy", metrics.MacroAccuracy, metricsDict);

            return new TrainedModel
            {
                Trainer = TrainerDescriptor.Of("ImageClassification (TensorFlow)"),
                Model = model,
                Metrics = metricsDict,
                RowCount = trainSet.GetRowCount() ?? 0,
                TestRows = TrainingRunner.RowsIn(testSet),
                Trials = trialChannel.Records,
                RankingMetric = trialChannel.RankingMetric
            };
        }, cancellationToken).ConfigureAwait(false);
    }

    public static async Task<TrainedModel> RunTextClassificationAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken)
    {
        return await Task.Run(() =>
        {
            var textCol = TextColumnFinder.FindFirst(trainSet, config.LabelColumn, config.ColumnOverrides, log)
                ?? throw new InvalidOperationException("No text column found for text classification.");

            log($"Text classification: text='{textCol}', label='{config.LabelColumn}'");
            WarnOfUnreadableText(log, "Text classification", trainSet, PretrainedTextAlphabet.ClassifyInstead, textCol);

            var pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label", config.LabelColumn)
                .Append(mlContext.MulticlassClassification.Trainers.TextClassification(
                    labelColumnName: "Label", sentence1ColumnName: textCol, maxEpochs: EpochProgress.Of(config)))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var trialChannel = new TrialProgressChannel(progress);

            ITransformer model;
            using (EpochProgress.Attach(mlContext, progress, "Text classification (NAS-BERT)", EpochProgress.Of(config), log))
                model = TorchFit.Run(() => pipeline.Fit(trainSet), log);
            // Scored as every prediction path scores it: the classifier's logits as probabilities (ClassScores) — the
            // evaluator's log loss reads them as probabilities.
            var predictions = MLoop.Core.Models.ClassScores.AsProbabilities(mlContext, model).Transform(testSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "Label");

            var metricsDict = new Dictionary<string, double>
            {
                ["macro_accuracy"] = metrics.MacroAccuracy,
                ["micro_accuracy"] = metrics.MicroAccuracy,
                ["log_loss"] = metrics.LogLoss
            };

            trialChannel.ReportCompleted(
                TrainerDescriptor.Of("TextClassification (NAS-BERT)"), "accuracy", metrics.MacroAccuracy, metricsDict);

            return new TrainedModel
            {
                Trainer = TrainerDescriptor.Of("TextClassification (NAS-BERT)"),
                Model = model,
                Metrics = metricsDict,
                RowCount = trainSet.GetRowCount() ?? 0,
                TestRows = TrainingRunner.RowsIn(testSet),
                Trials = trialChannel.Records,
                RankingMetric = trialChannel.RankingMetric
            };
        }, cancellationToken).ConfigureAwait(false);
    }

    public static async Task<TrainedModel> RunSentenceSimilarityAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken)
    {
        return await Task.Run(() =>
        {
            var textCols = TextColumnFinder.Find(trainSet, config.LabelColumn, 2, config.ColumnOverrides, log);
            if (textCols.Count < 2)
                throw new InvalidOperationException("Sentence similarity requires at least two text columns.");

            log($"Sentence similarity: s1='{textCols[0]}', s2='{textCols[1]}', label='{config.LabelColumn}'");
            WarnOfUnreadableText(log, "Sentence similarity", trainSet, PretrainedTextAlphabet.CompareInstead, textCols[0], textCols[1]);

            var pipeline = mlContext.Regression.Trainers.SentenceSimilarity(
                labelColumnName: config.LabelColumn,
                sentence1ColumnName: textCols[0],
                sentence2ColumnName: textCols[1],
                maxEpochs: EpochProgress.Of(config));

            var trialChannel = new TrialProgressChannel(progress);

            ITransformer model;
            using (EpochProgress.Attach(mlContext, progress, "Sentence similarity (NAS-BERT)", EpochProgress.Of(config), log))
                model = TorchFit.Run(() => pipeline.Fit(trainSet), log);
            var predictions = model.Transform(testSet);
            var metrics = mlContext.Regression.Evaluate(predictions, labelColumnName: config.LabelColumn);

            var metricsDict = new Dictionary<string, double>
            {
                ["r_squared"] = metrics.RSquared,
                ["rmse"] = metrics.RootMeanSquaredError,
                ["mae"] = metrics.MeanAbsoluteError
            };

            trialChannel.ReportCompleted(
                TrainerDescriptor.Of("SentenceSimilarity (NAS-BERT)"), "r_squared", metrics.RSquared, metricsDict);

            return new TrainedModel
            {
                Trainer = TrainerDescriptor.Of("SentenceSimilarity (NAS-BERT)"),
                Model = model,
                Metrics = metricsDict,
                RowCount = trainSet.GetRowCount() ?? 0,
                Trials = trialChannel.Records,
                RankingMetric = trialChannel.RankingMetric
            };
        }, cancellationToken).ConfigureAwait(false);
    }

    public static async Task<TrainedModel> RunNerAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken)
    {
        return await Task.Run(() =>
        {
            var textCol = TextColumnFinder.FindFirst(trainSet, config.LabelColumn, config.ColumnOverrides, log)
                ?? throw new InvalidOperationException("No text column found for NER.");

            log($"NER: text='{textCol}', label='{config.LabelColumn}' (one tag per word, space-separated)");
            WarnOfUnreadableText(log, "NER", trainSet, instead: null, textCol);

            // The trainer wants a vector of tag keys per sentence; a CSV cell holds the tags as one
            // string. The split is fitted here and applied to the training and test data only — kept
            // out of the saved model, which would otherwise demand a label column at prediction.
            const string tags = "__NerTags";
            const string tagKeys = "__NerTagKeys";
            var labelPrep = mlContext.Transforms.Text.TokenizeIntoWords(tags, config.LabelColumn, [MLoop.Core.Prediction.TagSequence.Separator])
                .Append(mlContext.Transforms.Conversion.MapValueToKey(tagKeys, tags))
                .Fit(trainSet);
            // One tag per token, as the trainer widens them — it widens a short sentence's tags in place and reads
            // back what it wrote (NerTokenTags).
            var preparedTrain = NerTokenTags.Apply(mlContext, labelPrep.Transform(trainSet), textCol, tagKeys);

            var pipeline = mlContext.MulticlassClassification.Trainers.NamedEntityRecognition(
                    labelColumnName: tagKeys, outputColumnName: "PredictedLabel",
                    sentence1ColumnName: textCol, maxEpochs: EpochProgress.Of(config))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var trialChannel = new TrialProgressChannel(progress);

            ITransformer model;
            using (EpochProgress.Attach(mlContext, progress, "NER (NAS-BERT)", EpochProgress.Of(config), log))
                model = TorchFit.Run(() => pipeline.Fit(preparedTrain), log);

            // The transformer's tags are one word to the right of their words (NerAlignment): scored as they come, a model
            // that tagged every word right would read as one that learned nothing.
            var scores = NerTagAccuracy.Measure(mlContext, NerAlignment.Apply(mlContext, model, textCol).Transform(testSet), config.LabelColumn);
            // The tag average is named as multiclass names it, and for the same reason: it is what a model
            // that answers O everywhere cannot fake, and the gate's 1/N floor applies to it as-is.
            var metricsDict = scores.Metrics();

            trialChannel.ReportCompleted(TrainerDescriptor.Of("NER (NAS-BERT)"), NerTagAccuracy.MacroAccuracy, scores.Macro, metricsDict);

            return new TrainedModel
            {
                Trainer = TrainerDescriptor.Of("NER (NAS-BERT)"),
                Model = model,
                Metrics = metricsDict,
                RowCount = trainSet.GetRowCount() ?? 0,
                Trials = trialChannel.Records,
                RankingMetric = trialChannel.RankingMetric
            };
        }, cancellationToken).ConfigureAwait(false);
    }

    public static async Task<TrainedModel> RunObjectDetectionAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken)
    {
        return await Task.Run(() =>
        {
            var labelColumn = string.IsNullOrWhiteSpace(config.LabelColumn)
                ? CocoDataLoader.DefaultLabelColumn
                : config.LabelColumn;

            log($"Object detection: label='{labelColumn}', AutoFormerV2 transfer learning");

            // CocoDataLoader produces three columns: ImagePath (string), the label vector
            // (VBuffer<string>, one class name per object), and BoundingBoxes (VBuffer<float>,
            // four values per object in x0 y0 x1 y1 order). The AutoFormerV2 ObjectDetection
            // trainer requires the image as an MLImage, the label as a vector of keys, and the
            // bounding-box float vector as-is — so LoadImages converts the path and
            // MapValueToKey converts the label vector before fitting.
            var pipeline = mlContext.Transforms.LoadImages(
                    outputColumnName: "Image", imageFolder: string.Empty, inputColumnName: CocoDataLoader.ImagePathColumn)
                .Append(mlContext.Transforms.Conversion.MapValueToKey(
                    outputColumnName: "LabelKey", inputColumnName: labelColumn))
                // The trainer keeps a box only above its score threshold; it keeps every box down to the floor, so mAP can be
                // scored over the whole ranking and predict cuts at the operating threshold afterwards (DetectionScoreThreshold).
                .Append(mlContext.MulticlassClassification.Trainers.ObjectDetection(
                    new Microsoft.ML.TorchSharp.AutoFormerV2.ObjectDetectionTrainer.Options
                    {
                        LabelColumnName = "LabelKey",
                        BoundingBoxColumnName = CocoDataLoader.BoundingBoxColumn,
                        ImageColumnName = "Image",
                        MaxEpoch = EpochProgress.Of(config),
                        ScoreThreshold = MLoop.Core.Prediction.DetectionScoreThreshold.Floor,
                        InitLearningRate = ObjectDetectionDefaults.InitLearningRate,
                        LogEveryNStep = 1,   // the loss of every step, for EpochLoss (50 logs nothing on a small set)
                    }))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: "PredictedLabel", inputColumnName: "PredictedLabel"));

            // real-data OD training intermittently dies with a native access violation
            // (0xC0000005) inside libtorch, crash location varying between runs (Linear_forward,
            // Tensor.backward). Upstream research (dotnet/TorchSharp#1292) traces this class of
            // crash to native heap corruption whose exact failure point shifts with memory/thread
            // pressure — forcing libtorch to a single thread removes that pressure source. This is
            // a defensive mitigation, not a confirmed fix (unverified under this investigation's
            // resource-constrained environment); it carries no downside beyond
            // slower CPU training, so it is applied unconditionally rather than gated on success.
            TorchSharp.torch.set_num_threads(1);

            // No trial is reported: a fixed-epoch fit has one result, scored once below on the test
            // partition, and the progress channel carries a metric value by construction.
            ITransformer model;
            using (EpochProgress.Attach(mlContext, progress, "Object detection (AutoFormerV2)", EpochProgress.Of(config), log))
                model = TorchFit.Run(() => pipeline.Fit(trainSet), log);
            // mAP on the held-out images, as `mloop evaluate` scores them — what the quality gate and
            // promotion judge. A value the evaluator could not define (no test image) is left out.
            var metrics = ObjectDetectionEvaluator.Evaluate(mlContext, model.Transform(testSet), MLoop.Core.Prediction.DetectionScoreThreshold.Default)
                .Where(m => double.IsFinite(m.Value))
                .ToDictionary(m => m.Key, m => m.Value);
            foreach (var (name, value) in metrics)
                log($"Object detection: {name} = {value:F4} on the test images");

            return new TrainedModel
            {
                Trainer = TrainerDescriptor.Of("ObjectDetection (AutoFormerV2)"),
                Model = model,
                Metrics = metrics,
                RowCount = trainSet.GetRowCount() ?? 0
            };
        }, cancellationToken).ConfigureAwait(false);
    }

    public static async Task<TrainedModel> RunQuestionAnsweringAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken)
    {
        return await Task.Run(() =>
        {
            var answerCol = config.LabelColumn;
            var textCols = TextColumnFinder.Find(trainSet, answerCol, 2, config.ColumnOverrides, log);
            if (textCols.Count < 2)
                throw new InvalidOperationException(
                    "Question answering needs two text columns besides the answer — the passage and the question. " +
                    $"Found {textCols.Count}: {string.Join(", ", textCols)}.");

            // The passage is the longer of the two: which column is declared or reads more like language
            // does not say which one holds the answer, and a question used as the passage trains nothing.
            var (contextCol, questionCol) = TextTaskInput.MeanLength(trainSet, textCols[0]) >= TextTaskInput.MeanLength(trainSet, textCols[1])
                ? (textCols[0], textCols[1])
                : (textCols[1], textCols[0]);
            var startCol = AnswerStartColumn.Find(trainSet, contextCol, answerCol, [contextCol, questionCol, answerCol])
                ?? throw new InvalidOperationException(
                    $"Question answering needs the answer's start position in '{contextCol}': a column of whole " +
                    $"numbers where '{contextCol}' read from that position gives '{answerCol}'. No column did.");

            log($"Question answering: context='{contextCol}', question='{questionCol}', answer='{answerCol}', start='{startCol}'");
            WarnOfUnreadableText(log, "Question answering", trainSet, instead: null, contextCol, questionCol);

            // The answer and its start are what the trainer learns from; a prediction needs only the passage
            // and the question. So the training rows are prepared outside the model, as NER prepares its
            // tags: each start is located (past whitespace a trimmed answer no longer has) and made the
            // trainer's Int32, under the passage's and question's own names so the saved model reads them.
            var (prepared, dropped, writable, kept) = PrepareQuestionAnswerRows(mlContext, trainSet, contextCol, questionCol, answerCol, startCol);
            if (dropped > 0)
                log($"Question answering: {dropped} row(s) left out — the answer is not in the passage at the recorded position");
            if (PretrainedTextAlphabet.AnswerWarning(writable, kept) is { } unwritable)
                log(unwritable);
            const string start = QuestionAnswerRow.StartColumn;

            var pipeline = mlContext.MulticlassClassification.Trainers.QuestionAnswer(
                contextColumnName: contextCol,
                questionColumnName: questionCol,
                trainingAnswerColumnName: answerCol,
                answerIndexColumnName: start,
                maxEpochs: EpochProgress.Of(config));

            var trialChannel = new TrialProgressChannel(progress);

            ITransformer model;
            using (EpochProgress.Attach(mlContext, progress, "Question answering", EpochProgress.Of(config), log))
                model = TorchFit.Run(() => pipeline.Fit(prepared), log);

            var (exact, f1) = AnswerOverlap.Measure(AnswerAlignment.Apply(mlContext, model, contextCol).Transform(testSet), answerCol);
            var metricsDict = new Dictionary<string, double>
            {
                [AnswerOverlap.CharF1] = f1,
                [AnswerOverlap.ExactMatch] = exact
            };

            trialChannel.ReportCompleted(TrainerDescriptor.Of("QA (RoBERTa)"), AnswerOverlap.CharF1, f1, metricsDict);

            return new TrainedModel
            {
                Trainer = TrainerDescriptor.Of("QA (RoBERTa)"),
                Model = model,
                Metrics = metricsDict,
                RowCount = trainSet.GetRowCount() ?? 0,
                Trials = trialChannel.Records,
                RankingMetric = trialChannel.RankingMetric,
                TrainingOnlyColumns = [startCol]
            };
        }, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Warns, per column, when the text model cannot read much of what it is given (<see cref="PretrainedTextAlphabet"/>).</summary>
    private static void WarnOfUnreadableText(Action<string> log, string task, IDataView data, string? instead, params string[] columns)
    {
        foreach (var column in columns)
            if (PretrainedTextAlphabet.ReadingWarning(task, column, PretrainedTextAlphabet.DroppedShare(data, column), instead) is { } warning)
                log(warning);
    }

    private sealed class QuestionAnswerRow
    {
        public const string StartColumn = "__AnswerStart";

        public string Context { get; set; } = "";
        public string Question { get; set; } = "";
        public string Answer { get; set; } = "";
        public int Start { get; set; }
    }

    private static (IDataView Rows, int Dropped, int Writable, int Kept) PrepareQuestionAnswerRows(
        MLContext mlContext, IDataView data, string contextCol, string questionCol, string answerCol, string startCol)
    {
        var columns = new[] { data.Schema[contextCol], data.Schema[questionCol], data.Schema[answerCol], data.Schema[startCol] };
        using var cursor = data.GetRowCursor(columns);
        var context = cursor.GetGetter<ReadOnlyMemory<char>>(columns[0]);
        var question = cursor.GetGetter<ReadOnlyMemory<char>>(columns[1]);
        var answer = cursor.GetGetter<ReadOnlyMemory<char>>(columns[2]);
        var position = AnswerStartColumn.Reader(cursor, columns[3]);

        var rows = new List<QuestionAnswerRow>();
        int dropped = 0, writable = 0;
        ReadOnlyMemory<char> c = default, q = default, a = default;
        while (cursor.MoveNext())
        {
            context(ref c);
            question(ref q);
            answer(ref a);
            if (AnswerStartColumn.Locate(c.Span, a.Span, position()) is { } at)
            {
                // The trainer is told the passage with a word after its last one and the answer reaching the next token's first
                // character: its decoder cuts the last token off what was trained (AnswerAlignment).
                var padded = TextPadding.Padded(c.ToString());
                rows.Add(new QuestionAnswerRow
                {
                    Context = padded,
                    Question = q.ToString(),
                    Answer = AnswerAlignment.TrainingAnswer(padded, at, a.Length),
                    Start = at,
                });
                if (PretrainedTextAlphabet.CanWrite(a.Span))
                    writable++;
            }
            else
                dropped++;
        }

        var schema = SchemaDefinition.Create(typeof(QuestionAnswerRow));
        schema[nameof(QuestionAnswerRow.Context)].ColumnName = contextCol;
        schema[nameof(QuestionAnswerRow.Question)].ColumnName = questionCol;
        schema[nameof(QuestionAnswerRow.Answer)].ColumnName = answerCol;
        schema[nameof(QuestionAnswerRow.Start)].ColumnName = QuestionAnswerRow.StartColumn;
        return (mlContext.Data.LoadFromEnumerable(rows, schema), dropped, writable, rows.Count);
    }
}
