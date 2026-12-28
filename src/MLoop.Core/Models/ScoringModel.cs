using Microsoft.ML;
using MLoop.Core.Runtime;
using MLoop.Core.Storage;

namespace MLoop.Core.Models;

/// <summary>
/// The one way a model is loaded to score with — predict (CSV and JSON), serve, evaluate and the
/// threshold search all go through it, so none answers differently from another.
/// </summary>
/// <remarks>
/// Loading a model to score is several things, not one: the native runtime a deep-learning task needs
/// has to be present before deserialization; a classifier that scores with logits has them turned into class
/// probabilities (<see cref="ClassScores"/>); the probability calibration and the decision threshold
/// beside the model (<see cref="ProbabilityCalibration"/>, <see cref="DecisionThreshold"/>) have to
/// be applied, in that order; the text columns it reads through a text encoder (<see cref="TextEncodings"/>) and the
/// pictures it reads through an image encoder (<see cref="ImageEncoding"/>) are encoded in front of it; and a regression model may carry a σ-model
/// sibling (<see cref="ExperimentLayout.ResidualModelFileName"/>) that widens its band per row. Each
/// path used to do its own subset — the threshold at five sites, the sibling's path rebuilt at four —
/// and a path that forgot one gave a different answer to the same row.
/// </remarks>
public static class ScoringModel
{
    /// <summary>
    /// The model at <paramref name="modelPath"/>, ready to score: its task's runtime ensured (when
    /// <paramref name="task"/> is given), then the <paramref name="layers"/> beside it applied in their
    /// order — the anomaly scoring of a table anomaly model, the probability calibration, then the decision threshold, which answers from the
    /// calibrated probability — and, always, the text encodings beside it (<see cref="TextEncodings"/>) in front. A caller that converts the saved model itself passes
    /// <see cref="ScoringLayers.None"/> (ONNX export: the graph carries the trained model, the manifest
    /// names the layers); fitting a calibration reads the model's own probabilities the same way.
    /// </summary>
    /// <remarks>
    /// <paramref name="inputSchema"/> is the schema the model was saved with, and training saves
    /// without one — it is <c>null</c> for every trained model. A layer that needs the model's output
    /// shape reads it from the data it is given (see the multiclass calibration), never from this.
    /// <para>
    /// <paramref name="warn"/> receives what the caller must say beside the answers — a production model that is not the file its
    /// promotion recorded (<see cref="ModelIntegrity"/>), when the project does not refuse it. It is required so that no path scores a
    /// changed model in silence: before, the statement was made by two of the callers, and the others scored the changed model without a word.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The task needs a runtime that is not installed.</exception>
    /// <exception cref="ChangedModelException">The production model changed after it was promoted and the project refuses that.</exception>
    public static ITransformer Load(
        MLContext mlContext, string modelPath, Action<string> warn, out DataViewSchema inputSchema, string? task = null,
        ScoringLayers layers = ScoringLayers.All, Embedding.EmbedderPool? encoders = null)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        ArgumentNullException.ThrowIfNull(warn);
        // The model and what lies beside it are read one file after another; a promotion in between would pair two models' files.
        // What the read that counts has to say is said once, also when that read fails.
        var said = new List<string>();
        try
        {
            (var model, inputSchema) = ProductionSlot.ReadWhole(modelPath, () =>
            {
                said.Clear();
                return (LoadOnce(mlContext, modelPath, said.Add, out var schema, task, layers, encoders), schema);
            });
            return model;
        }
        finally
        {
            said.ForEach(warn);
        }
    }

    private static ITransformer LoadOnce(
        MLContext mlContext, string modelPath, Action<string> warn, out DataViewSchema inputSchema, string? task, ScoringLayers layers,
        Embedding.EmbedderPool? encoders)
    {
        // Before anything is read: a production model the project refuses to trust (see ModelIntegrity) answers nothing, and one it
        // does not refuse is said to have changed - once, here, for every path that scores with it.
        ModelIntegrity.Check(modelPath, warn);
        RuntimeManager.EnsureRuntimeForModel(task, modelPath);
        // A classifier that scores with logits answers in probabilities first, whatever the layers: they are what the
        // model means, and a calibration — fitted with no layers — reads them.
        // A NER model's tags are put back on their words (NerAlignment) — the transformer answers one word to the right — and a
        // question-answering model is given a word after its passage (AnswerAlignment) — its decoder cuts the last token off.
        var model = ClassScores.AsProbabilities(mlContext, AnswerAlignment.Apply(mlContext, NerAlignment.Apply(mlContext, LoadArchive(mlContext, modelPath, out inputSchema))));
        if (layers.HasFlag(ScoringLayers.AnomalyScoring))
            model = Models.AnomalyScoring.ApplyBeside(mlContext, model, modelPath);
        if (layers.HasFlag(ScoringLayers.Calibration))
            model = ProbabilityCalibration.ApplyBeside(mlContext, model, modelPath);
        if (layers.HasFlag(ScoringLayers.DecisionThreshold))
            model = DecisionThreshold.ApplyBeside(mlContext, model, modelPath);
        // In front of the model, whatever the layers: the text columns it reads as sentence vectors, and the pictures it reads
        // as an image encoder's vectors, are how it reads its input at all, not a change to its answer.
        return Models.ImageEncoding.ApplyBeside(mlContext, Models.TextEncodings.ApplyBeside(mlContext, model, modelPath, encoders), modelPath, encoders);
    }

    /// <summary>
    /// The saved model, or - when the file is there but is not a whole model archive (cut short, empty) - an
    /// <see cref="UnreadableStateFileException"/> that names the file and the way back. ML.NET's own text ("Failed to open a zip
    /// archive / End of Central Directory record could not be found") names neither.
    /// </summary>
    private static ITransformer LoadArchive(MLContext mlContext, string modelPath, out DataViewSchema inputSchema)
    {
        try
        {
            MLoop.Search.Networks.NetworkTrainer.Register(mlContext);
            return mlContext.Model.Load(modelPath, out inputSchema);
        }
        catch (Exception ex) when (File.Exists(modelPath) && IsBadArchive(ex))
        {
            throw new UnreadableStateFileException(modelPath, "not a complete model archive",
                "If this is the production model, 'mloop promote <experiment-id>' copies a staged model again and 'mloop rollback' returns to the previous one; otherwise train again.", ex);
        }
    }

    private static bool IsBadArchive(Exception ex)
    {
        for (var e = ex; e is not null; e = e.InnerException!)
        {
            if (e is InvalidDataException)
                return true;
            if (e.InnerException is null)
                return false;
        }
        return false;
    }

    /// <inheritdoc cref="Load(MLContext, string, Action{string}, out DataViewSchema, string?, ScoringLayers, MLoop.Core.Embedding.EmbedderPool?)"/>
    public static ITransformer Load(
        MLContext mlContext, string modelPath, Action<string> warn, string? task = null, ScoringLayers layers = ScoringLayers.All,
        Embedding.EmbedderPool? encoders = null)
        => Load(mlContext, modelPath, warn, out _, task, layers, encoders);

    /// <summary>Where the σ-model beside <paramref name="modelPath"/> lives.</summary>
    public static string ResidualPathBeside(string modelPath)
        => Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".", ExperimentLayout.ResidualModelFileName);

    /// <summary>The σ-model beside <paramref name="modelPath"/>, or <c>null</c> when the model has none.</summary>
    public static ITransformer? LoadResidual(MLContext mlContext, string modelPath)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        var path = ResidualPathBeside(modelPath);
        return File.Exists(path) ? mlContext.Model.Load(path, out _) : null;
    }
}

/// <summary>What <see cref="ScoringModel.Load(MLContext, string, Action{string}, string?, ScoringLayers, MLoop.Core.Embedding.EmbedderPool?)"/> applies on top of the saved model.</summary>
[Flags]
public enum ScoringLayers
{
    /// <summary>The saved model as trained.</summary>
    None = 0,
    /// <summary>The probability calibration beside it (<see cref="ProbabilityCalibration"/>).</summary>
    Calibration = 1,
    /// <summary>The decision threshold beside it (<see cref="DecisionThreshold"/>).</summary>
    DecisionThreshold = 2,
    /// <summary>What a table anomaly model's score and answer mean (<see cref="Models.AnomalyScoring"/>).</summary>
    AnomalyScoring = 4,
    /// <summary>Everything a scoring path answers with.</summary>
    All = Calibration | DecisionThreshold | AnomalyScoring,
}
