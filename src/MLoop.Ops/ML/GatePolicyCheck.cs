using System.Globalization;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// Judges a model against its project's gate policy (<see cref="GatePolicy"/>): scores it on the
/// policy's evaluation set and returns why it is refused, or <c>null</c> when it passes. Read by every
/// path that promotes — the same decision whether a person, a training run or the REST API asks.
/// </summary>
public static class GatePolicyCheck
{
    /// <summary>Slices with fewer rows than this are not held to the limits: their shares move too much from one sample to the next.</summary>
    public const int MinimumSliceRows = 30;

    /// <summary>
    /// Why <paramref name="experimentId"/> does not pass <paramref name="policy"/>, or <c>null</c> when it
    /// does or the policy has no rule. A rule that cannot be judged — no evaluation set, a missing file, a
    /// class limit on a task without classes or on a class the data has no row of, a production model trained for another question — refuses.
    /// </summary>
    public static async Task<string?> RefusalAsync(
        GatePolicy? policy, string projectRoot, string modelName, string experimentId, ExperimentData candidate,
        IExperimentStore store, IModelRegistry registry, CancellationToken cancellationToken = default)
    {
        if (policy is not { HasRules: true })
            return null;
        try
        {
            return await ReasonsAsync(policy, projectRoot, modelName, experimentId, candidate, store, registry, cancellationToken);
        }
        catch (Exception ex) when (ex is UnreadableLabelException or MissingLabelsException or ColumnLayoutException or UnusableColumnException
            or EmptyTableFileException or InvalidDataException)
        {
            // A rule it cannot judge refuses, and the caller may override that as any other refusal.
            return $"the gate policy's evaluation set ({policy.Data}) cannot be scored: {ex.Message.TrimEnd('.')}";
        }
    }

    private static async Task<string?> ReasonsAsync(
        GatePolicy policy, string projectRoot, string modelName, string experimentId, ExperimentData candidate,
        IExperimentStore store, IModelRegistry registry, CancellationToken cancellationToken)
    {
        if (policy.NoWorseThanProduction is true)
            return GatePolicy.RenamedRule;
        if (string.IsNullOrWhiteSpace(policy.Data))
            return "the gate policy has rules but no evaluation set (gate.data)";
        var data = ProjectPaths.Resolve(policy.Data, projectRoot);
        // An image classifier is judged on a folder laid out like its training data, as `mloop evaluate` reads it.
        var folder = DataLoaderFactory.IsDirectoryBased(candidate.Task);
        if (folder ? !Directory.Exists(data) : !TabularDataFile.Exists(data))
            return folder
                ? $"the gate policy's evaluation set was not found: {policy.Data} (a model for {candidate.Task} is judged on a folder of pictures)"
                : $"the gate policy's evaluation set was not found: {policy.Data}";
        if (!folder)
            data = await ScoringTable.OpenAsync(data, candidate.Task, Notices.Warn);

        var modelPath = Path.Combine(store.GetExperimentPath(modelName, experimentId), Core.Storage.ExperimentLayout.ModelFileName);
        var (weight, _) = folder ? (null, null) : ModelComparison.ResolveWeight(policy.Weight, candidate, data);
        var engine = new EvaluationEngine();
        var reasons = new List<string>();
        // A rule it cannot judge refuses: a folder of pictures has no column to weigh or slice by.
        if (folder && !string.IsNullOrWhiteSpace(policy.Weight))
            reasons.Add($"gate.weight names a column ({policy.Weight}), and a folder of pictures has none");

        if (policy.Limits is { Count: > 0 } limits)
        {
            var overall = await engine.ConfusionAsync(modelPath, data, candidate.Config.LabelColumn, candidate.Task,
                candidate.Config.InputSchema, weight, cancellationToken);
            if (overall is null)
                reasons.Add($"class limits apply to classifiers, and {candidate.Task} has no classes");
            else
            {
                reasons.AddRange(Exceeded(limits, overall, scope: null));
                if (!string.IsNullOrWhiteSpace(policy.SliceBy) && folder)
                    reasons.Add($"gate.slice_by names a column ({policy.SliceBy}), and a folder of pictures has none");
                else if (!string.IsNullOrWhiteSpace(policy.SliceBy))
                    reasons.AddRange(await SliceReasonsAsync(policy.SliceBy.Trim(), limits, data, modelPath, candidate, weight, engine, cancellationToken));
            }
        }

        if (policy.BetterThanProduction)
        {
            var production = await registry.GetProductionOrNoneAsync(modelName, cancellationToken);
            if (production is not null && !production.ExperimentId.Equals(experimentId, StringComparison.OrdinalIgnoreCase))
            {
                var baseline = await ModelComparison.ResolveBaselineAsync("production", modelName, experimentId, candidate, store, registry, cancellationToken);
                if (baseline.Error is { } error)
                    reasons.Add($"it cannot be compared with production: {error}");
                else
                {
                    var comparison = await ModelComparison.CompareAsync(engine, experimentId, modelPath, candidate, baseline, data, weight, cancellationToken);
                    if (comparison.Paired is { } p && p.Verdict != PairedVerdict.CandidateBetter)
                        reasons.Add((p.Verdict == PairedVerdict.BaselineBetter
                            ? $"production ({baseline.ExperimentId}) is better on the gate data"
                            : $"it is not clearly better than production ({baseline.ExperimentId}) on the gate data")
                            + string.Create(CultureInfo.InvariantCulture,
                            $" — {p.Measure} {p.Candidate:0.0000} vs {p.Baseline:0.0000}, difference {p.Difference:+0.0000;-0.0000} (95% interval {p.Low:+0.0000;-0.0000} to {p.High:+0.0000;-0.0000})"));
                    else if (comparison.Paired is null)
                        reasons.Add($"it cannot be compared with production row by row: {comparison.NotPaired}");
                }
            }
        }

        return reasons.Count == 0 ? null : string.Join("; ", reasons);
    }

    internal static IEnumerable<string> Exceeded(IEnumerable<GateLimit> limits, ConfusionCounts confusion, string? scope)
    {
        foreach (var limit in limits)
        {
            var where = scope is null ? "" : $" in {scope}";
            if (limit.Max is not { } max)
            {
                // A rule it cannot judge refuses — a limit with no 'max' left at its default would otherwise read as 0%.
                yield return $"the limit on rows labeled {string.Join("|", limit.Actual)} answered {string.Join("|", limit.Predicted)}{where} has no 'max'";
                continue;
            }
            if (confusion.ShareOf(limit.Actual, limit.Predicted) is not { } share)
            {
                // Nothing to judge it on is not a pass. A slice without such rows is: the whole set is what must have them.
                if (scope is null)
                    yield return $"the limit on rows labeled {string.Join("|", limit.Actual)} cannot be judged: the gate data has no row with that label (a row with an empty label is not counted)";
                continue;
            }
            if (share <= max)
                continue;
            // Shares in the output culture, as every other percentage the CLI prints.
            yield return $"of the rows labeled {string.Join("|", limit.Actual)}{where}, {share:P1} were answered {string.Join("|", limit.Predicted)} (limit {max:P1})";
        }
    }

    private static async Task<IReadOnlyList<string>> SliceReasonsAsync(
        string sliceBy, IReadOnlyList<GateLimit> limits, string data, string modelPath, ExperimentData candidate,
        string? weight, EvaluationEngine engine, CancellationToken cancellationToken)
    {
        var directory = Path.Combine(Path.GetTempPath(), "mloop-gate-" + Guid.NewGuid().ToString("N"));
        try
        {
            var reasons = new List<string>();
            foreach (var part in await CsvPartition.ByColumnAsync(data, sliceBy, directory))
            {
                if (part.Rows < MinimumSliceRows)
                    continue;
                var confusion = await engine.ConfusionAsync(modelPath, part.Path, candidate.Config.LabelColumn, candidate.Task,
                    candidate.Config.InputSchema, weight, cancellationToken);
                if (confusion is not null)
                    reasons.AddRange(Exceeded(limits, confusion, $"{sliceBy}={part.Value}"));
            }
            return reasons;
        }
        finally
        {
            try { Directory.Delete(directory, recursive: true); } catch { /* temp files; the OS reclaims them */ }
        }
    }
}
