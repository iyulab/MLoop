using System.Globalization;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Forecasting;
using MLoop.Core.Preprocessing;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.DataStore.Interfaces;
using MLoop.DataStore.Services;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>What the same-rows comparison says about a candidate: whether it may replace production, and the sentence that says why.</summary>
public sealed record PromotionComparisonResult(bool CandidateBetter, string Sentence);

/// <summary>
/// Two models on rows the caller chose: the paired result, or why there is none. <see cref="PairedResult.Difference"/> is the candidate's
/// loss less the baseline's — negative favours the candidate.
/// </summary>
public sealed record RowsComparison(string CandidateId, string BaselineId, PairedResult? Paired, string? NotCompared)
{
    /// <summary>The candidate is clearly better on these rows (the 95 % interval of the difference is below zero).</summary>
    public bool CandidateBetter => NotCompared is null && Paired?.Verdict == PairedVerdict.CandidateBetter;
}

/// <summary>
/// Sets a newly trained candidate against production on rows both models answer, for the automatic promotion: the candidate goes in only
/// when it is clearly better there. Each model's recorded score is of its own held-out rows; once the data has moved, the two describe
/// different distributions and the model that stopped fitting keeps the better-looking number.
/// </summary>
/// <remarks>
/// The rows, in this order: production's answers whose feedback recorded a weight, then the project's declared <c>data.test</c>. Feedback
/// comes first because a test file declared before the data moved holds the old world, and a candidate that learned the new one loses on
/// it. Then the rows both runs held out, when they are the same ones (<see cref="JudgeHeldOut"/>). Feedback without a recorded weight is
/// never used: a labeled sample that favours some answers leans toward the candidate. Rows the candidate was trained on are left out — a retraining set is made of this very feedback. Fewer than <see cref="MinimumRows"/> effective
/// rows is no comparison.
/// </remarks>
public static class PromotionComparison
{
    /// <summary>The fewest effective rows ((Σw)²/Σw²) a comparison is read from.</summary>
    public const int MinimumRows = 30;

    /// <summary>
    /// The fewest series two models of many series are compared by. The percentile bootstrap of fewer is too narrow: between two equal models it
    /// called the candidate better in 10 % of simulated comparisons of 4 series, and in 5 to 6 % of 10.
    /// </summary>
    public const int MinimumSeries = 10;

    /// <summary>The comparison, or <c>null</c> when the project has no rows to make it on and the recorded scores are what there is.</summary>
    public static async Task<PromotionComparisonResult?> JudgeAsync(
        string projectRoot, string modelName, string candidateId, ExperimentData candidate, string productionId, MLoopConfig config,
        IExperimentStore store, IModelRegistry registry, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(config);
        if (candidate.Config?.Panel is not null)
            return await JudgeManySeriesAsync(projectRoot, modelName, candidateId, candidate, productionId, config, store, registry, cancellationToken);
        // A forecast is of the points after its own model's series: two models trained to different ends do not answer the same rows.
        // Feedback on pictures is not a folder of them, and a folder's pictures cannot be told from the ones the candidate was trained on.
        if (PairedComparison.MeasureOf(candidate.Task) is null || TrainingRunner.IsTimeSeriesTask(candidate.Task)
            || DataLoaderFactory.IsDirectoryBased(candidate.Task)
            || string.IsNullOrEmpty(candidate.Config?.LabelColumn)
            || string.Equals(candidateId, productionId, StringComparison.OrdinalIgnoreCase)
            || !store.ExperimentExists(modelName, productionId))
            return null;

        var baseline = await ModelComparison.ResolveBaselineAsync(productionId, modelName, candidateId, candidate, store, registry, cancellationToken);
        if (baseline.Error is not null)
            return null;

        var directory = Path.Combine(Path.GetTempPath(), "mloop-promotion-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            var source = "its labeled rows";
            string measured;
            try
            {
                var rows = await FeedbackRowsAsync(projectRoot, modelName, productionId, candidate, baseline.Data!, directory, cancellationToken)
                    ?? await TestRowsAsync(projectRoot, candidate, config, directory, cancellationToken);
                if (rows is not { } r)
                    return null;
                source = r.Source;
                var comparison = await ModelComparison.CompareAsync(new EvaluationEngine(), candidateId,
                    Path.Combine(store.GetExperimentPath(modelName, candidateId), ExperimentLayout.ModelFileName), candidate,
                    baseline, r.Path, r.Weight, cancellationToken);
                if (comparison.Paired is { } p)
                    return Verdict(p, productionId, r.Source);
                measured = comparison.NotPaired ?? "the models' answers could not be paired";
            }
            // Asked at the end of a training run whose model is already saved: whatever goes wrong here is a reason, not the run's failure.
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                measured = ex.Message;
            }
            // There were rows to judge by and no judgement was made: production stays, rather than the recorded scores deciding after all.
            return new(false, $"it could not be set against production ({productionId}) on the same rows ({source}): {measured.TrimEnd('.')} — promote it explicitly if it is the one you want");
        }
        finally
        {
            try { Directory.Delete(directory, recursive: true); } catch (IOException) { /* temp files; the OS reclaims them */ }
        }
    }

    private static PromotionComparisonResult Verdict(PairedResult p, string productionId, string source)
    {
        var measured = string.Create(CultureInfo.InvariantCulture,
            $"on the same {p.Rows} rows ({source}): {p.Measure} {p.Candidate:0.0000} vs {p.Baseline:0.0000}, difference {p.Difference:+0.0000;-0.0000} (95% interval {p.Low:+0.0000;-0.0000} to {p.High:+0.0000;-0.0000})");
        return p.Verdict switch
        {
            PairedVerdict.CandidateBetter => new(true, $"it is clearly better than production ({productionId}) {measured}"),
            PairedVerdict.BaselineBetter => new(false, $"production ({productionId}) is better {measured}"),
            _ => new(false, $"it is not clearly better than production ({productionId}) {measured}"),
        };
    }

    /// <summary>
    /// The comparison on the rows both runs held out, when they are the same — the same data split the same way — as each run recorded its
    /// model's losses on them (<see cref="HeldOutLosses"/>); <c>null</c> when they are not, or are too few. Neither model was trained on them.
    /// </summary>
    /// <param name="candidateFolder">The candidate's experiment folder.</param>
    /// <param name="productionFolder">The production slot, whose record is read; an older slot's losses are in its experiment.</param>
    /// <param name="productionExperimentFolder">The experiment production came from.</param>
    /// <param name="productionId">Its id, to name it.</param>
    public static PromotionComparisonResult? JudgeHeldOut(
        string candidateFolder, string productionFolder, string productionExperimentFolder, string productionId)
    {
        if (string.Equals(Path.GetFullPath(candidateFolder), Path.GetFullPath(productionExperimentFolder), StringComparison.Ordinal))
            return null;
        // What production answers now is the slot's to say (a threshold chosen since), whichever folder the losses are read from.
        var serving = Path.Combine(productionFolder, ExperimentLayout.ModelFileName);
        if (HeldOutLosses.Of(candidateFolder, Path.Combine(candidateFolder, ExperimentLayout.ModelFileName)) is not { } candidate
            || (HeldOutLosses.Of(Path.Combine(productionFolder, ExperimentLayout.ProductionRecordDirectory), serving)
                ?? HeldOutLosses.Of(productionExperimentFolder, serving)) is not { } production
            || candidate.EffectiveRows() < MinimumRows
            || HeldOutLosses.Compare(candidate, production) is not { } paired || paired.Rows < MinimumRows)
            return null;
        return Verdict(paired, productionId, "the rows both held out");
    }

    /// <summary>
    /// <paramref name="candidateId"/> against <paramref name="baselineId"/> on the labeled rows of <paramref name="rowsCsv"/> that the
    /// caller chose — the paired comparison <see cref="JudgeAsync"/> makes, on rows that are not production's whole feedback. With
    /// <paramref name="leaveOutTrained"/> the rows the candidate was trained on are taken out first (by their inputs, as
    /// <see cref="JudgeAsync"/> does); a comparison left with fewer than <see cref="MinimumRows"/> effective rows is none.
    /// </summary>
    public static async Task<RowsComparison> CompareOnRowsAsync(
        string projectRoot, string modelName, string candidateId, string baselineId, string rowsCsv, string? weightColumn, bool leaveOutTrained,
        IExperimentStore store, IModelRegistry registry, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(store);
        var candidate = await store.LoadAsync(modelName, candidateId, cancellationToken);
        var baseline = await ModelComparison.ResolveBaselineAsync(baselineId, modelName, candidateId, candidate, store, registry, cancellationToken);
        if (baseline.Error is not null)
            return new RowsComparison(candidateId, baselineId, null, baseline.Error);
        var directory = Path.Combine(Path.GetTempPath(), "mloop-rows-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            var rows = rowsCsv;
            if (leaveOutTrained)
            {
                if (await UnseenAsync(projectRoot, rowsCsv, candidate, weightColumn, Path.Combine(directory, "unseen.csv"), cancellationToken) is not { } unseen)
                    return new RowsComparison(candidateId, baselineId, null,
                        $"fewer than {MinimumRows} effective rows that {candidateId} was not trained on are left to compare on");
                rows = unseen;
            }
            var comparison = await ModelComparison.CompareAsync(new EvaluationEngine(), candidateId,
                Path.Combine(store.GetExperimentPath(modelName, candidateId), ExperimentLayout.ModelFileName), candidate,
                baseline, rows, weightColumn, cancellationToken);
            // The rows are counted here, not their weights: a weighted file is held to MinimumRows effective rows where it is written.
            return comparison.Paired is { } p && p.Rows >= MinimumRows
                ? new RowsComparison(candidateId, baselineId, p, null)
                : new RowsComparison(candidateId, baselineId, comparison.Paired, comparison.NotPaired
                    ?? $"fewer than {MinimumRows} rows to compare on");
        }
        finally
        {
            try { Directory.Delete(directory, recursive: true); } catch (IOException) { /* temp files; the OS reclaims them */ }
        }
    }

    private static async Task<(string Path, string? Weight, string Source)?> FeedbackRowsAsync(
        string projectRoot, string modelName, string productionId, ExperimentData candidate, ExperimentData production,
        string directory, CancellationToken cancellationToken)
    {
        var answered = Path.Combine(directory, "feedback.csv");
        var columns = new RetrainingColumns(candidate.Config.LabelColumn, production.Config.WeightColumn)
        {
            Inputs = [.. InputColumns(production).Concat(InputColumns(candidate)).Distinct(StringComparer.OrdinalIgnoreCase)],
        };
        var (weight, count) = await new FileDataSampler(projectRoot)
            .WriteWeightedFeedbackAsync(modelName, productionId, answered, columns, cancellationToken);
        if (count < MinimumRows)
            return null;
        return await UnseenAsync(projectRoot, answered, candidate, weight, Path.Combine(directory, "feedback-unseen.csv"), cancellationToken) is { } unseen
            ? (unseen, weight, "production's answers with weighted feedback")
            : null;
    }

    // A model of many series against production, on the last horizon dates of the history data.test names, paired by series.
    private static async Task<PromotionComparisonResult?> JudgeManySeriesAsync(
        string projectRoot, string modelName, string candidateId, ExperimentData candidate, string productionId, MLoopConfig config,
        IExperimentStore store, IModelRegistry registry, CancellationToken cancellationToken)
    {
        if (string.Equals(candidateId, productionId, StringComparison.OrdinalIgnoreCase) || !store.ExperimentExists(modelName, productionId))
            return null;
        var baseline = await ModelComparison.ResolveBaselineAsync(productionId, modelName, candidateId, candidate, store, registry, cancellationToken);
        if (baseline.Error is not null || baseline.Data?.Config?.Panel is not { } inProduction)
            return null;

        var panel = candidate.Config.Panel!;
        try
        {
            if (panel.Horizon == inProduction.Horizon && await TestHistoryAsync(projectRoot, candidate, config, cancellationToken) is { } history)
            {
                var score = PanelEvaluation.Evaluate(Path.Combine(store.GetExperimentPath(modelName, candidateId), ExperimentLayout.ModelFileName), candidate, history);
                if (PanelEvaluation.Compare(score, candidate, baseline, history).Paired is { Rows: >= MinimumSeries } p)
                {
                    var measured = string.Create(CultureInfo.InvariantCulture,
                        $"on the {panel.Horizon} dates after {score.Origin} (data.test, {config.Data!.Test}), over {p.Rows} series: {p.Measure} {p.Candidate:0.0000} vs {p.Baseline:0.0000}, difference {p.Difference:+0.0000;-0.0000} (95% interval {p.Low:+0.0000;-0.0000} to {p.High:+0.0000;-0.0000})");
                    return p.Verdict switch
                    {
                        PairedVerdict.CandidateBetter => new(true, $"it is clearly better than production ({productionId}) {measured}"),
                        PairedVerdict.BaselineBetter => new(false, $"production ({productionId}) is better {measured}"),
                        _ => new(false, $"it is not clearly better than production ({productionId}) {measured}"),
                    };
                }
            }
        }
        // As above: the model is already saved, so what goes wrong here is a reason and not the run's failure.
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return new(false, $"it could not be set against production ({productionId}) on data.test ({config.Data?.Test}): {ex.Message.TrimEnd('.')} — promote it explicitly if it is the one you want");
        }

        // Without a history to compare on, the recorded scores decide - unless the two wrote their label differently or look another number of
        // steps ahead: their errors are then in different units, and the smaller number is not the better model.
        if (panel.Form == inProduction.Form && panel.Horizon == inProduction.Horizon)
            return null;
        return new(false, $"its scores and those of production ({productionId}) are not in one unit (labels as {panel.Form.ToString().ToLowerInvariant()}, {panel.Horizon} steps ahead; " +
            $"production: {inProduction.Form.ToString().ToLowerInvariant()}, {inProduction.Horizon}) — " + (panel.Horizon == inProduction.Horizon
                ? $"compare them on a history (mloop evaluate {candidateId} <history.csv> --against {productionId}) and promote it explicitly if it is the one you want"
                : "promote it explicitly if it is the one you want"));
    }

    // The history data.test names, when it is this model's and its last horizon dates come after every date the candidate was trained on.
    private static async Task<string?> TestHistoryAsync(string projectRoot, ExperimentData candidate, MLoopConfig config, CancellationToken cancellationToken)
    {
        var panel = candidate.Config.Panel!;
        if (string.IsNullOrWhiteSpace(config.Data?.Test) || string.IsNullOrEmpty(candidate.Config.DataFile))
            return null;
        var (declared, trainedOn) = (ProjectPaths.Resolve(config.Data.Test, projectRoot), ProjectPaths.Resolve(candidate.Config.DataFile, projectRoot));
        if (!TabularDataFile.Exists(declared) || !TabularDataFile.Exists(trainedOn)
            || DataFingerprint.IsFingerprint(candidate.Config.DataFileHash)
                && await DataFingerprint.ComputeAsync(trainedOn, cancellationToken) != candidate.Config.DataFileHash)
            return null;
        var history = await ScoringTable.OpenAsync(declared, candidate.Task, Notices.Warn);
        // data.test is the project's, not one model's: a file without this model's columns is another model's test set.
        if (TrainingInput.HeaderRecord(history) is not { } header
            || !panel.Series.Append(panel.Time).Append(panel.Label).All(c => header.Contains(c, StringComparer.OrdinalIgnoreCase)))
            return null;
        var trained = PanelRows.Read(await ScoringTable.OpenAsync(trainedOn, candidate.Task, _ => { }), panel).BeforeLast(0);
        return trained is { } last && PanelRows.Read(history, panel).BeforeLast(panel.Horizon) is { } origin && last <= origin ? history : null;
    }

    private static async Task<(string Path, string? Weight, string Source)?> TestRowsAsync(
        string projectRoot, ExperimentData candidate, MLoopConfig config, string directory, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(config.Data?.Test))
            return null;
        var declared = ProjectPaths.Resolve(config.Data.Test, projectRoot);
        if (!TabularDataFile.Exists(declared))
            return null;
        var csv = await ScoringTable.OpenAsync(declared, candidate.Task, Notices.Warn);
        // data.test is the project's, not one model's: a file without this model's label is another model's test set.
        if (TrainingInput.HeaderRecord(csv) is not { } header || !header.Contains(candidate.Config.LabelColumn, StringComparer.OrdinalIgnoreCase))
            return null;
        var (weight, _) = ModelComparison.ResolveWeight(null, candidate, csv);
        return await UnseenAsync(projectRoot, csv, candidate, weight, Path.Combine(directory, "test-unseen.csv"), cancellationToken) is { } unseen
            ? (unseen, weight, $"data.test, {config.Data.Test}")
            : null;
    }

    /// <summary>
    /// The rows of <paramref name="csv"/> that have a label and whose inputs are not those of a row the candidate was trained on, written to
    /// <paramref name="output"/>; <c>null</c> when fewer than <see cref="MinimumRows"/> effective rows are left, or when what the candidate
    /// was trained on can no longer be read. Compared by the inputs alone: leaving rows out by their label too would keep exactly those
    /// whose answer differs from the training data's.
    /// </summary>
    internal static async Task<string?> UnseenAsync(
        string projectRoot, string csv, ExperimentData candidate, string? weightColumn, string output, CancellationToken cancellationToken)
    {
        // Both files a run records: the one it read holds every row of several merged files, and the one the caller named holds the values
        // a logged input is recognised by where preparation changed them. Either one missing leaves rows unaccounted for.
        var trainedOn = new[] { candidate.Config.DataFile, candidate.Config.SourceDataFile }
            .Where(f => !string.IsNullOrEmpty(f)).Select(f => ProjectPaths.Resolve(f!, projectRoot)).Distinct().ToList();
        if (string.IsNullOrEmpty(candidate.Config.DataFile) || !trainedOn.All(TabularDataFile.Exists))
            return null;
        // A path is not its content: the next merged training writes the same merged file again.
        if (DataFingerprint.IsFingerprint(candidate.Config.DataFileHash)
            && await DataFingerprint.ComputeAsync(trainedOn[0], cancellationToken) != candidate.Config.DataFileHash)
            return null;

        var helper = new CsvHelperImpl();
        var header = await helper.ReadHeadersAsync(csv, cancellationToken: cancellationToken);
        var label = IndexOf(header, candidate.Config.LabelColumn);
        var weight = weightColumn is null ? -1 : IndexOf(header, weightColumn);
        if (label < 0)
            return null;

        var rows = new List<string[]>();
        await foreach (var row in helper.ReadRowsAsync(csv, cancellationToken: cancellationToken))
            if (!string.IsNullOrWhiteSpace(row[label]))
                rows.Add(row);
        foreach (var file in trainedOn)
        {
            var trainingCsv = await ScoringTable.OpenAsync(file, candidate.Task, _ => { });
            var trainingHeader = await helper.ReadHeadersAsync(trainingCsv, cancellationToken: cancellationToken);
            var inputs = InputColumns(candidate).Select(c => (Here: IndexOf(header, c), There: IndexOf(trainingHeader, c)))
                .Where(c => c.Here >= 0 && c.There >= 0).ToList();
            if (inputs.Count == 0)
                return null;
            var asked = rows.ToLookup(r => Key(r, inputs.Select(c => c.Here)), StringComparer.Ordinal);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            await foreach (var row in helper.ReadRowsAsync(trainingCsv, cancellationToken: cancellationToken))
                if (Key(row, inputs.Select(c => c.There)) is var key && asked.Contains(key))
                    seen.Add(key);
            rows = [.. asked.Where(g => !seen.Contains(g.Key)).SelectMany(g => g)];
        }

        double sum = 0, squares = 0;
        foreach (var row in rows)
        {
            var w = weight < 0 ? 1.0
                : double.TryParse(row[weight], NumberStyles.Float, CultureInfo.InvariantCulture, out var read) && double.IsFinite(read) && read > 0 ? read : 0;
            sum += w;
            squares += w * w;
        }
        if (squares <= 0 || sum * sum / squares < MinimumRows)
            return null;
        await helper.WriteRowsAsync(output, header, rows.ToAsyncEnumerable(), cancellationToken);
        return output;
    }

    /// <summary>A row's inputs as one text: a number by its value as the model reads it (<c>1</c>, <c>1.0</c>), other text composed and without case.</summary>
    private static string Key(string[] row, IEnumerable<int> columns)
        => string.Join('\u001F', columns.Select(i => i >= row.Length ? "" : row[i].Trim()).Select(v =>
            float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
                ? number.ToString("R", CultureInfo.InvariantCulture)
                : CanonicalText.Nfc(v).ToUpperInvariant()));

    // Of rows as they were sent or stand in the data file: a prep step makes the model's own columns of them.
    private static IEnumerable<string> InputColumns(ExperimentData experiment)
        => experiment.Config.InputSchema is { } schema ? ScoringPrep.InputColumns(schema).Select(c => c.Name) : [];

    private static int IndexOf(IReadOnlyList<string> header, string name)
    {
        for (var i = 0; i < header.Count; i++)
            if (header[i].Equals(name, StringComparison.OrdinalIgnoreCase))
                return i;
        return -1;
    }
}
