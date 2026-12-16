using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Embedding;
using MLoop.Core.Models;
using MLoop.Core.Training;

namespace MLoop.Core.DeepLearning;

/// <summary>
/// An image classifier trained through an image encoder (<c>--encoder</c>): each picture becomes the encoder's vector once, and a
/// linear head — min-max scaling, then a maximum-entropy (softmax) classifier fitted with L-BFGS — is trained on the vectors. The
/// model saved is the head; the encoder's identity is kept beside it (<see cref="ImageEncoding"/>), and every path that loads the
/// model puts the same encoding in front of it, so it takes pictures as the TensorFlow classifier does. No TensorFlow runtime: the
/// encoder runs in ONNX Runtime.
/// </summary>
/// <remarks>
/// Linear on purpose: a linear classifier over a pretrained encoder's vectors is the standard way to use one, and the head is
/// <c>scale → matrix product → softmax</c>, which a device runtime can run from the plain ONNX operator set. With two classes the
/// head is the softmax form of logistic regression. The fit has no time budget and no search; its probabilities are those of a
/// likelihood fit, so no calibration is fitted after it.
/// </remarks>
internal static class EncodedImageClassification
{
    private const string Features = "Features";

    public static Task<TrainedModel> RunAsync(
        MLContext mlContext, Action<string> log,
        IDataView trainSet, IDataView testSet, TrainingConfig config,
        IProgress<TrainingProgress>? progress, CancellationToken cancellationToken, EmbedderPool? pool = null)
    {
        return Task.Run(() =>
        {
            var (embedder, refusal) = (pool ?? EmbedderPool.Shared).Get(config.ImageEncoder);
            if (embedder is null)
                throw new InvalidOperationException(refusal);
            var layer = new ImageEncoding(ImageDirectoryLoader.ImagePathColumn, EncoderIdentity.Of(embedder.Encoder))
                .Open(mlContext, pool ?? EmbedderPool.Shared);
            var encoding = layer.Encoding;
            log($"Image classification: label='{config.LabelColumn}', pictures read through image encoder '{encoding.Encoder.Id}' " +
                $"({encoding.Encoder.Dimension} dimensions), a linear head on their vectors");

            // --balance copies pictures of the smaller classes in the training partition only; the held-out pictures are set aside.
            if (ClassBalance.Requested(config.Balance))
            {
                var (balanced, outcome) = ImageDirectoryLoader.Balance(mlContext, trainSet, config.LabelColumn, config.Balance!);
                trainSet = balanced;
                log($"Balance (training split): {outcome.Message}");
            }

            var heldOutApart = !ReferenceEquals(testSet, trainSet);
            var train = Embedded(mlContext, layer, trainSet, config.LabelColumn, log, cancellationToken);
            var test = heldOutApart ? Embedded(mlContext, layer, testSet, config.LabelColumn, log, cancellationToken) : train;

            var pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label", config.LabelColumn)
                .Append(mlContext.Transforms.NormalizeMinMax(Features, encoding.VectorColumn))
                .Append(mlContext.MulticlassClassification.Trainers.LbfgsMaximumEntropy(labelColumnName: "Label", featureColumnName: Features))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var trialChannel = new TrialProgressChannel(progress);
            cancellationToken.ThrowIfCancellationRequested();
            var model = pipeline.Fit(train);
            var metrics = mlContext.MulticlassClassification.Evaluate(model.Transform(test), labelColumnName: "Label");
            var metricsDict = new Dictionary<string, double>
            {
                ["macro_accuracy"] = metrics.MacroAccuracy,
                ["micro_accuracy"] = metrics.MicroAccuracy,
                ["log_loss"] = metrics.LogLoss
            };

            var trainer = TrainerDescriptor.Of($"LbfgsMaximumEntropy (image encoder {encoding.Encoder.Id})");
            trialChannel.ReportCompleted(trainer, "accuracy", metrics.MacroAccuracy, metricsDict);

            return new TrainedModel
            {
                Trainer = trainer,
                Model = model,
                Metrics = metricsDict,
                RowCount = TrainingRunner.RowsIn(train),
                TestRows = TrainingRunner.RowsIn(test),
                Trials = trialChannel.Records,
                RankingMetric = trialChannel.RankingMetric,
                // What the model is scored on downstream carries the vectors the head reads.
                EvaluationData = test,
                ImageEncoding = encoding,
            };
        }, cancellationToken);
    }

    // The partition's pictures as vectors beside their labels — embedded once, in batches.
    private static IDataView Embedded(
        MLContext mlContext, ImageEncodingLayer layer, IDataView partition, string labelColumn, Action<string> log, CancellationToken cancellationToken)
    {
        var paths = partition.GetColumn<string>(ImageDirectoryLoader.ImagePathColumn).ToList();
        var labels = partition.GetColumn<string>(labelColumn).ToList();
        log($"Embedding {paths.Count:N0} pictures...");
        cancellationToken.ThrowIfCancellationRequested();
        var vectors = layer.Embed(paths);

        var definition = SchemaDefinition.Create(typeof(EncodedPicture));
        SchemaDefinition.Column Member(string name) => definition.Single(c => c.MemberName == name);
        var (path, label, vector) = (Member(nameof(EncodedPicture.Path)), Member(nameof(EncodedPicture.Label)), Member(nameof(EncodedPicture.Vector)));
        path.ColumnName = ImageDirectoryLoader.ImagePathColumn;
        label.ColumnName = labelColumn;
        (vector.ColumnName, vector.ColumnType) = (layer.Encoding.VectorColumn, new VectorDataViewType(NumberDataViewType.Single, layer.Encoding.Encoder.Dimension));
        var rows = paths.Select((p, i) => new EncodedPicture { Path = p, Label = labels[i], Vector = vectors[i] }).ToList();
        // Already in memory: the rows are a list, read as they are.
        return mlContext.Data.LoadFromEnumerable(rows, definition);
    }

    private sealed class EncodedPicture
    {
        public string Path { get; set; } = "";

        public string Label { get; set; } = "";

        public float[] Vector { get; set; } = [];
    }
}
