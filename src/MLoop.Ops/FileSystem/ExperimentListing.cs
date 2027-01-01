using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Ops.Configuration;

namespace MLoop.Ops.FileSystem;

/// <summary>
/// One experiment as a machine-readable list shows it: its summary, its own metrics, the quality
/// gate's verdict and whether it is the production model.
/// </summary>
/// <param name="QualityGate"><c>null</c> when the fixed quality gate passes; otherwise why a promotion is refused without force. The project's own <c>gate:</c> policy is judged at promotion — it costs an evaluation — and is not part of the listing.</param>
/// <param name="QualityWarning"><c>null</c> unless the gate passes a model whose predicted labels are still not usable.</param>
/// <param name="InputContract">The input contract the experiment was trained under (<c>--input-contract</c>); <c>null</c> when none.</param>
/// <param name="InputColumns">The columns a file needs for <c>predict</c> to answer its rows (<see cref="ScoringPrep.InputColumns(InputSchemaInfo)"/>). Empty when the
/// model predicts without a file (<c>forecasting</c>); <c>null</c> when it is given pictures, or the experiment recorded no schema.</param>
/// <param name="RefitRows">The rows the saved model was fitted on when it was fitted again on every one (<c>--refit-full</c>) — the metrics are then of the model fitted without the held-out rows, not of the saved one; <c>null</c> otherwise.</param>
public sealed record ExperimentListRow(
    string ModelName,
    string ExperimentId,
    DateTime Timestamp,
    string Status,
    string? BestTrainer,
    string? MetricName,
    double? BestMetric,
    string? LabelColumn,
    double? TrainingTimeSeconds,
    Dictionary<string, double>? Metrics,
    string? QualityGate,
    string? QualityWarning,
    bool IsProduction,
    string? InputContract = null,
    IReadOnlyList<InputColumn>? InputColumns = null,
    long? RefitRows = null);

/// <summary>A column a file needs for a prediction.</summary>
/// <param name="Name">The name as the training file had it, before any prep step.</param>
/// <param name="Type"><c>Numeric</c>, <c>Categorical</c>, <c>Text</c> or <c>Boolean</c>; <c>null</c> for a column a prep step makes the model's columns from.</param>
public sealed record InputColumn(string Name, string? Type);

/// <summary>
/// The rows of <c>mloop list --json</c> and <c>GET /experiments</c> — one construction, so the two
/// surfaces answer the same question the same way. Before it, the HTTP rows carried neither the
/// metrics nor the production flag, and a client gating promotion rebuilt them with a call per row.
/// </summary>
public static class ExperimentListing
{
    /// <summary>The experiments of <paramref name="modelName"/> (all models when <c>null</c>), newest first, and each model's production experiment.</summary>
    public static async Task<(IReadOnlyList<ExperimentListRow> Rows, IReadOnlyDictionary<string, string> Production)> ListAsync(
        IExperimentStore experimentStore,
        IModelRegistry registry,
        string? modelName,
        bool completedOnly,
        CancellationToken cancellationToken = default)
    {
        var production = (await registry.ListAsync(null, cancellationToken))
            .ToDictionary(m => m.ModelName, m => m.ExperimentId);

        var rows = new List<ExperimentListRow>();
        foreach (var e in (await experimentStore.ListAsync(modelName, cancellationToken)).OrderByDescending(e => e.Timestamp))
        {
            if (completedOnly && !e.Status.Equals("Completed", StringComparison.OrdinalIgnoreCase))
                continue;
            var expModelName = e.ModelName ?? ConfigDefaults.DefaultModelName;
            ExperimentData? detail;
            try { detail = await experimentStore.LoadAsync(expModelName, e.ExperimentId, cancellationToken); }
            catch (Exception ex) when (ex is not OperationCanceledException) { detail = null; } // a partial experiment directory lists without them

            rows.Add(new ExperimentListRow(
                expModelName,
                e.ExperimentId,
                e.Timestamp,
                e.Status,
                e.BestTrainer,
                e.MetricName,
                MLoop.Core.Evaluation.MetricSanitizer.Measured(e.MetricName, e.BestMetric),
                e.LabelColumn,
                e.TrainingTimeSeconds,
                detail?.Metrics,
                detail is null ? null : ModelRegistry.QualityGateRefusal(detail, detail.Config?.Metric),
                detail is null ? null : ModelRegistry.QualityGateWarning(detail),
                production.TryGetValue(expModelName, out var productionId) && e.ExperimentId == productionId,
                detail?.Config?.InputContract,
                InputColumnsOf(detail),
                detail?.Result?.Refit?.Rows));
        }
        return (rows, production);
    }

    private static IReadOnlyList<InputColumn>? InputColumnsOf(ExperimentData? experiment)
    {
        if (experiment is null || DataLoaderFactory.IsDirectoryBased(experiment.Task))
            return null;
        // The horizon is all a forecast is asked with: predict reads no file.
        if (TaskTypes.Canonical(experiment.Task) == "forecasting")
            return [];
        return experiment.Config?.InputSchema is { } schema
            ? [.. ScoringPrep.InputColumns(schema).Select(c => new InputColumn(c.Name, c.DataType))]
            : null;
    }
}
