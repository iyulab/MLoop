namespace MLoop.Core.Preprocessing;

/// <summary>
/// Categorizes preprocessing steps to manage data leakage during training.
/// </summary>
public enum PrepCategory
{
    /// <summary>
    /// Statistical fit transformations that can be moved to ML.NET preFeaturizer.
    /// Applied within fold boundaries to prevent data leakage.
    /// Examples: normalize (min-max, z-score), fill-missing (mean).
    /// </summary>
    PreFeaturizer,

    /// <summary>
    /// Row-independent or constant transformations with no statistical fit.
    /// Safe to keep in CSV preprocessing stage.
    /// Examples: remove-columns, extract-date, fill-missing (constant).
    /// </summary>
    CsvStage,

    /// <summary>
    /// Statistical transformations that cannot be reliably mapped to ML.NET.
    /// Contains potential data leakage; retained in CSV with warning.
    /// Future work: resolve via fold-aware scheduling or approximation.
    /// Examples: fill-missing (median), rolling, resample.
    /// </summary>
    UnsupportedLeakageWarn
}

/// <summary>
/// Classifies preparation steps by leakage risk for scheduling across CSV and ML.NET pipelines.
/// </summary>
public static class PrepStepClassifier
{
    /// <summary>
    /// Returns a user-facing leakage warning message for a step classified as UnsupportedLeakageWarn
    /// (median fill, rolling, resample). Both PrepRouter and ValidateCommand use this to ensure
    /// consistent wording (DRY). The advice to switch to normalize/fill-mean remains valid here.
    /// </summary>
    public static string LeakageWarning(PrepStep step) =>
        $"prep '{step.Type}'({step.Method}) is applied with statistics of the whole file, before the train/test " +
        "split, so the evaluation keeps a leak. Where possible use normalize (min-max/z-score) or " +
        "fill-missing (mean), which are fitted on the training rows only.";

    /// <summary>
    /// Returns a task-aware leakage warning for a step that IS a PreFeaturizer-category transform
    /// (normalize/scale/fill-mean) but cannot be routed to the preFeaturizer because the current
    /// task type does not support it (e.g. clustering, anomaly, ranking, recommendation).
    /// The transform is kept in the CSV stage (applied globally before train/test split), so
    /// leakage remains — but telling the user to "replace normalize with normalize" would be
    /// self-contradictory. This message explains WHY without giving misleading advice.
    /// </summary>
    public static string UnsupportedTaskLeakageWarning(PrepStep step) =>
        $"prep '{step.Type}'({step.Method}) cannot be fitted inside training for this task, so it is applied to the " +
        "whole file before the train/test split — the evaluation keeps a leak.";

    /// <summary>
    /// Whether step <paramref name="index"/> of <paramref name="steps"/> is fitted inside training rather than applied to the file: a statistical step,
    /// for a task that fits them, whose columns no later step of the file reads. Fitted inside training it would run after that step, not before
    /// it as declared.
    /// </summary>
    public static bool IsFittedInTraining(IReadOnlyList<PrepStep> steps, int index, bool supportsPreFeaturizer) =>
        supportsPreFeaturizer && Classify(steps[index]) == PrepCategory.PreFeaturizer && ReadLaterBy(steps, index) is null;

    /// <summary>The warning for step <paramref name="index"/> of <paramref name="steps"/> when the evaluation keeps a leak of it; null when it does not.</summary>
    public static string? LeakageWarning(IReadOnlyList<PrepStep> steps, int index, bool supportsPreFeaturizer)
    {
        var step = steps[index];
        return Classify(step) switch
        {
            PrepCategory.UnsupportedLeakageWarn => LeakageWarning(step),
            PrepCategory.PreFeaturizer when !supportsPreFeaturizer => UnsupportedTaskLeakageWarning(step),
            PrepCategory.PreFeaturizer when ReadLaterBy(steps, index) is { } reader =>
                $"prep '{step.Type}'({step.Method}) is applied to the whole file before the train/test split, because the later step '{reader.Type}' " +
                "reads its column — the evaluation keeps a leak. Declared after that step it is fitted on the training rows only.",
            _ => null
        };
    }

    /// <summary>The first later step applied to the file that reads or writes a column of step <paramref name="index"/>.</summary>
    private static PrepStep? ReadLaterBy(IReadOnlyList<PrepStep> steps, int index)
    {
        // From the last step back: a statistical step that stays in the file for a later one is itself read after those before it.
        var readers = new PrepStep?[steps.Count];
        for (var i = steps.Count - 1; i >= index; i--)
        {
            var columns = ScoringPrep.ColumnsOf(steps[i]).ToHashSet(StringComparer.OrdinalIgnoreCase);
            readers[i] = Enumerable.Range(i + 1, steps.Count - i - 1)
                .Where(later => (Classify(steps[later]) != PrepCategory.PreFeaturizer || readers[later] is not null)
                    // Which rows are alike, or of one class, is the same before and after the values are scaled or filled.
                    && PrepStepRules.Canonical(steps[later].Type) is not ("sample" or "drop-duplicates")
                    && ScoringPrep.Sources(steps[later]).Concat(ScoringPrep.ColumnsOf(steps[later])).Any(columns.Contains))
                .Select(later => steps[later]).FirstOrDefault();
        }
        return readers[index];
    }

    /// <summary>
    /// Classifies a preparation step into PreFeaturizer, CsvStage, or UnsupportedLeakageWarn category.
    /// </summary>
    public static PrepCategory Classify(PrepStep step)
    {
        var type = step.Type.ToLowerInvariant().Replace('_', '-');

        switch (type)
        {
            case "normalize":
            case "scale":
                // min-max / z-score / robust — all have ML.NET equivalents
                return PrepCategory.PreFeaturizer;

            case "fill-missing":
                // Read as the executor reads it (no method is the mean, `average` is the mean); a word it does not know stays in the
                // CSV stage, where it is refused.
                return PrepStepRules.TryParseFill(step.Method, out var fill)
                    ? fill switch
                    {
                        FilePrepper.Pipeline.FillMethod.Mean => PrepCategory.PreFeaturizer,
                        FilePrepper.Pipeline.FillMethod.Median => PrepCategory.UnsupportedLeakageWarn,
                        // constant/forward/backward/mode: either no statistical fit or ML.NET unsupported → keep in CSV
                        _ => PrepCategory.CsvStage
                    }
                    : PrepCategory.CsvStage;

            case "rolling":
            case "resample":
                return PrepCategory.UnsupportedLeakageWarn;

            default:
                return PrepCategory.CsvStage;
        }
    }
}
