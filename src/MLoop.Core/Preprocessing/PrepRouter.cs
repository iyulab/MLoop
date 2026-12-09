using Microsoft.ML;
using MLoop.Core.Models;
using MLoop.Core.Training;

namespace MLoop.Core.Preprocessing;

public record PrepRouteResult(
    IEstimator<ITransformer>? PreFeaturizer,
    List<PrepStep> CsvSteps,
    List<string> Warnings,
    List<string> PreFeaturizerColumns);

/// <summary>
/// mloop.yaml prep 스텝을 누수 안전 경로로 라우팅한다.
/// 통계 fit 변환은 ML.NET preFeaturizer(fold-내 fit)로, 나머지는 CSV prep 단계로 보낸다.
/// 매핑 불가한 통계 변환(median fill, rolling, resample)은 CSV로 보내되 경고를 수집한다.
/// </summary>
public class PrepRouter
{
    /// <param name="ctx">ML.NET context used to build the preFeaturizer estimator.</param>
    /// <param name="steps">prep steps declared in mloop.yaml.</param>
    /// <param name="supportsPreFeaturizer">
    /// True only for task types whose AutoML Execute site consumes <c>config.PreFeaturizer</c>
    /// (binary/multiclass/regression — see <see cref="Training.TrainingRunner.SupportsPreFeaturizer"/>).
    /// When false, statistical transforms cannot be applied via the (ignored) preFeaturizer, so they
    /// are kept in the CSV stage instead (still applied, but leaky → leakage warning emitted).
    /// This avoids a silent behavioral regression for scale-sensitive tasks like clustering/anomaly.
    /// </param>
    public PrepRouteResult Route(MLContext ctx, IReadOnlyList<PrepStep> steps, bool supportsPreFeaturizer = true)
    {
        var csvSteps = new List<PrepStep>();
        var warnings = new List<string>();

        foreach (var step in steps)
        {
            var category = PrepStepClassifier.Classify(step);

            if (category == PrepCategory.PreFeaturizer)
            {
                if (supportsPreFeaturizer)
                    continue; // preFeaturizer가 흡수 — CSV에서 제외

                // Task ignores preFeaturizer: keep in CSV (applied, but leaky) + task-aware warn.
                // Use UnsupportedTaskLeakageWarning (not LeakageWarning) to avoid telling the user
                // to "replace normalize with normalize" — self-contradictory for PreFeaturizer steps.
                csvSteps.Add(step);
                warnings.Add(PrepStepClassifier.UnsupportedTaskLeakageWarning(step));
                continue;
            }

            csvSteps.Add(step);
            if (category == PrepCategory.UnsupportedLeakageWarn)
                warnings.Add(PrepStepClassifier.LeakageWarning(step));
        }

        // Only build/expose the preFeaturizer for tasks that actually consume it.
        var preFeaturizer = supportsPreFeaturizer ? new PrepFeaturizerBuilder().Build(ctx, steps) : null;
        var preFeaturizerColumns = supportsPreFeaturizer
            ? PrepFeaturizerBuilder.ResolvePreFeaturizerColumns(steps).ToList()
            : new List<string>();

        return new PrepRouteResult(preFeaturizer, csvSteps, warnings, preFeaturizerColumns);
    }

    /// <summary>
    /// The steps of <paramref name="steps"/> to apply to a file a trained model scores: those training applied to its file. A statistical
    /// step whose columns the model reads by name (<see cref="ColumnSchema.ReadByName"/> in <paramref name="trainedSchema"/>) was fitted
    /// inside the model on the training rows, and is left out - applied to the file again, it was fitted on the rows being scored (an
    /// answer changed with the other rows of the file) and then applied once more by the model. A model that baked such a step into its
    /// training file (a task without a pre-featurizer, or a model trained before them) has the step applied, as training did.
    /// </summary>
    public static IReadOnlyList<PrepStep> ForScoring(IReadOnlyList<PrepStep> steps, InputSchemaInfo? trainedSchema)
    {
        ArgumentNullException.ThrowIfNull(steps);
        var readByName = trainedSchema?.Columns.Where(c => c.ReadByName).Select(c => c.Name).ToHashSet(StringComparer.Ordinal) ?? [];
        return [.. steps.Where(step =>
            PrepStepClassifier.Classify(step) != PrepCategory.PreFeaturizer
            || PrepFeaturizerBuilder.ResolvePreFeaturizerColumns([step]) is not { Count: > 0 } columns
            || !columns.All(readByName.Contains))];
    }
}
