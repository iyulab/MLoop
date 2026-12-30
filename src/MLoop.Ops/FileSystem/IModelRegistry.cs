namespace MLoop.Ops.FileSystem;

/// <summary>What the automatic promotion decided about a candidate.</summary>
/// <param name="Promote">Whether it goes to production.</param>
/// <param name="KeptReason">Why it stays in staging; <c>null</c> when it does not.</param>
/// <param name="SameRows">The comparison with production on the same rows, when that is what judged it.</param>
/// <param name="PolicyRefusal">The gate policy's refusal, when that is what held it back.</param>
/// <param name="RecordedScores">
/// What the recorded scores said, when there were no rows both models answer and they let it through: each is of its own held-out rows.
/// </param>
public sealed record PromotionDecision(
    bool Promote, string? KeptReason, string? SameRows = null, string? PolicyRefusal = null, string? RecordedScores = null)
{
    /// <summary>What the model was judged against production by, in a sentence; <c>null</c> when nothing was compared.</summary>
    public string? Comparison => SameRows ?? RecordedScores;
}

/// <summary>
/// Manages model promotion to production for multi-model projects.
/// Each model has its own production slot at models/{modelName}/production/.
/// </summary>
public interface IModelRegistry
{
    /// <summary>
    /// Promotes an experiment model to production for a specific model.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experimentId">The experiment ID to promote</param>
    /// <param name="cancellationToken">Cancellation token</param>
    Task PromoteAsync(
        string modelName,
        string experimentId,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Promotes <paramref name="experimentId"/> and records it in the model's promotion history as
    /// <paramref name="action"/> (<see cref="MLoop.Ops.Interfaces.PromotionActions"/>), with what it
    /// replaced and the quality gate's outcome. Every change of the production slot goes through here,
    /// so the history a rollback reads has no gaps.
    /// </summary>
    /// <param name="modelName">The model.</param>
    /// <param name="experimentId">The experiment taking production.</param>
    /// <param name="action">How (<see cref="MLoop.Ops.Interfaces.PromotionActions"/>).</param>
    /// <param name="gatePolicyRefusal">
    /// Why the project's gate policy refused the experiment, when the promotion was forced past it
    /// (<see cref="GatePolicyRefusalAsync"/>) — recorded as a forced gate. The fixed gate is judged here.
    /// </param>
    /// <param name="origin">Who changed the slot and through which door, recorded beside the change; <c>null</c> records neither.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    Task PromoteAsync(
        string modelName,
        string experimentId,
        string action,
        string? gatePolicyRefusal = null,
        MLoop.Ops.Interfaces.PromotionOrigin? origin = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Why the model's gate policy (<c>gate:</c> in <c>mloop.yaml</c>) refuses <paramref name="experimentId"/>,
    /// or <c>null</c> when it passes or the model has no policy. Scores the experiment on the policy's
    /// evaluation set, so it costs an evaluation.
    /// </summary>
    Task<string?> GatePolicyRefusalAsync(
        string modelName,
        string experimentId,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Gets the current production model for a specific model name.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Model info or null if no production model</returns>
    Task<ModelInfo?> GetProductionAsync(
        string modelName,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Lists all production models across all model names.
    /// </summary>
    /// <param name="modelName">Optional model name filter, null for all models</param>
    /// <param name="cancellationToken">Cancellation token</param>
    Task<IEnumerable<ModelInfo>> ListAsync(
        string? modelName = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Gets the production model directory path for a model.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <returns>Absolute path to production directory (models/{modelName}/production/)</returns>
    string GetProductionPath(string modelName);

    /// <summary>
    /// Whether the automatic promotion would put <paramref name="experimentId"/> in production, and why not: the quality gate, then the
    /// comparison with production — on the same rows when there are any (<see cref="MLoop.Ops.ML.PromotionComparison"/>),
    /// else by the recorded scores — then the gate policy. One decision, so what is done and what is said about it cannot differ.
    /// </summary>
    Task<PromotionDecision> DecideAsync(
        string modelName, string experimentId, string primaryMetric, CancellationToken cancellationToken = default);

    /// <summary>
    /// Checks if a new experiment should be promoted to production.
    /// Compares against the current production model for the same model name.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experimentId">The experiment ID to evaluate</param>
    /// <param name="primaryMetric">The metric to compare</param>
    /// <param name="cancellationToken">Cancellation token</param>
    Task<bool> ShouldPromoteAsync(
        string modelName,
        string experimentId,
        string primaryMetric,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Why <see cref="ShouldPromoteAsync"/> keeps <paramref name="experimentId"/> out of production, or
    /// <c>null</c> when it would promote it — the quality gate, a comparison production's metrics cannot
    /// make, the gate policy, or production being as good or better.
    /// </summary>
    Task<string?> KeptInStagingReasonAsync(
        string modelName,
        string experimentId,
        string primaryMetric,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Why the comparison with production alone — on the same rows, or of the recorded scores — would keep
    /// <paramref name="experimentId"/> out of production, or <c>null</c> when it would not (or there is no
    /// production to compare with). Neither the fixed quality gate nor the gate policy is judged here;
    /// <see cref="KeptInStagingReasonAsync"/> adds both.
    /// </summary>
    Task<string?> NotBeatingProductionReasonAsync(
        string modelName,
        string experimentId,
        string primaryMetric,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Automatically promotes experiment to production if it performs better
    /// than the current production model for the same model name.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <param name="experimentId">The experiment ID to potentially promote</param>
    /// <param name="primaryMetric">The metric to compare</param>
    /// <param name="origin">Who ran the training and through which door, recorded when it promotes; <c>null</c> records neither.</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>What was decided, and why: <see cref="PromotionDecision.Promote"/> is whether it is in production now.</returns>
    Task<PromotionDecision> AutoPromoteAsync(
        string modelName,
        string experimentId,
        string primaryMetric,
        MLoop.Ops.Interfaces.PromotionOrigin? origin = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Checks if a production model exists for the given model name.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <returns>True if production model exists</returns>
    bool HasProduction(string modelName);

    /// <summary>
    /// Gets the path to the model.zip file for production.
    /// </summary>
    /// <param name="modelName">The model name</param>
    /// <returns>Absolute path to model.zip in production</returns>
    string GetProductionModelFile(string modelName);
}

/// <summary>
/// Production model information
/// </summary>
public class ModelInfo
{
    /// <summary>
    /// Model name this production model belongs to
    /// </summary>
    public required string ModelName { get; init; }

    /// <summary>
    /// Experiment ID that was promoted
    /// </summary>
    public required string ExperimentId { get; init; }

    /// <summary>
    /// When the model was promoted to production
    /// </summary>
    public required DateTime PromotedAt { get; init; }

    /// <summary>
    /// Metrics at time of promotion
    /// </summary>
    public Dictionary<string, double>? Metrics { get; init; }

    /// <summary>
    /// Absolute path to the production model directory
    /// </summary>
    public required string ModelPath { get; init; }

    /// <summary>
    /// ML task type (binary-classification, regression, etc.)
    /// </summary>
    public string? Task { get; init; }

    /// <summary>
    /// Best trainer algorithm used
    /// </summary>
    public string? BestTrainer { get; init; }
}
