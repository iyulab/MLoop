using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;

namespace MLoop.Ops.ML;

/// <summary>
/// The baseline a candidate was compared with on the same rows: its metrics there, and the paired
/// per-row comparison when the task has a per-row measure (<c>null</c> otherwise, or when the two
/// models did not answer the same number of rows, with the reason in <paramref name="NotPaired"/>).
/// </summary>
public sealed record Comparison(string Against, Dictionary<string, double> Metrics, PairedResult? Paired, string? NotPaired)
{
    /// <summary>What the baseline's metrics leave out (<see cref="EvaluationEngine.Evaluation.UntaughtClassNote"/>) — a warning for the caller to give, not part of the answer.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string? Warning { get; init; }
}

/// <summary>A model resolved to compare with, or why none could be.</summary>
/// <param name="NotFound">The error is that the experiment (or a production model) does not exist.</param>
public sealed record ComparisonBaseline(string? ExperimentId, string? ModelPath, ExperimentData? Data, string? Error, bool NotFound = false);

/// <summary>
/// What <c>mloop evaluate</c> and <c>POST /evaluate</c> both decide before and after scoring: which
/// weight the test rows count by, which model a candidate is compared with, and the comparison itself.
/// One place, so the command and the endpoint cannot weigh the same file differently.
/// </summary>
public static class ModelComparison
{
    /// <summary>
    /// The weight the test rows count by: <paramref name="requested"/> when given, else the column
    /// <paramref name="experiment"/> was trained with when <paramref name="testDataFile"/> carries it.
    /// When the experiment was trained with a weight the file lacks, the weight is <c>null</c> and
    /// <c>Warning</c> says the training and test metrics describe different distributions.
    /// </summary>
    public static (string? WeightColumn, string? Warning) ResolveWeight(string? requested, ExperimentData experiment, string testDataFile)
    {
        ArgumentNullException.ThrowIfNull(experiment);
        if (!string.IsNullOrWhiteSpace(requested))
            return (requested.Trim(), null);
        var trained = experiment.Config.WeightColumn;
        if (string.IsNullOrEmpty(trained))
            return (null, null);
        return HeaderHas(testDataFile, trained)
            ? (trained, null)
            : (null, $"The training metrics are weighted by '{trained}' and this file has no such column, so the test " +
                     "metrics are unweighted — the training and test metrics describe different distributions.");
    }

    /// <summary>
    /// The warning owed when <paramref name="testDataFile"/> is the very file <paramref name="experiment"/>
    /// was trained on, or the one its training data was prepared from — the same bytes (<see cref="DataFingerprint"/>), whatever its name: most of its rows
    /// were in the training partition, so the test metrics are not a measurement on unseen data. Taken over
    /// the file as the caller gave it, before any conversion, as training took it. <c>null</c> when the
    /// files differ or the experiment recorded no fingerprint.
    /// </summary>
    public static async Task<string?> TrainingDataWarningAsync(ExperimentData experiment, string testDataFile, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(experiment);
        var (trainedOn, source) = (experiment.Config.DataFileHash, experiment.Config.SourceDataFileHash);
        if (!(DataFingerprint.IsFingerprint(trainedOn) || DataFingerprint.IsFingerprint(source)) || !File.Exists(testDataFile))
            return null;
        var given = await DataFingerprint.ComputeAsync(testDataFile, cancellationToken);
        if (given == source)
            return "This is the file the model's training data was prepared from, so it holds the rows the model was trained on: " +
                   "the test metrics overstate how it does on rows it has not seen. Evaluate on data held out from training.";
        return given == trainedOn
            ? "This is the file the model was trained on (the same content as its training data), so most of these " +
              "rows were in its training partition: the test metrics overstate how it does on rows it has not seen. " +
              "Evaluate on data held out from training."
            : null;
    }

    /// <summary>
    /// <c>production</c> or an experiment id → the model to compare with. Refused when it is the candidate
    /// itself, or when it was trained for another task or label: the same rows would then be asking the
    /// two models different questions.
    /// </summary>
    public static async Task<ComparisonBaseline> ResolveBaselineAsync(
        string against, string modelName, string candidateId, ExperimentData candidate,
        IExperimentStore store, IModelRegistry registry, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        string id;
        if (against.Equals("production", StringComparison.OrdinalIgnoreCase))
        {
            var production = await registry.GetProductionAsync(modelName, cancellationToken);
            if (production is null)
                return new ComparisonBaseline(null, null, null, $"against production: no model is in production for '{modelName}'.", NotFound: true);
            id = production.ExperimentId;
        }
        else
        {
            id = against;
            if (!store.ExperimentExists(modelName, id))
                return new ComparisonBaseline(null, null, null, $"against {id}: model '{modelName}' has no such experiment.", NotFound: true);
        }
        if (string.Equals(id, candidateId, StringComparison.OrdinalIgnoreCase))
            return new ComparisonBaseline(null, null, null, $"against {against}: that is {candidateId}, the experiment being evaluated — name another one.");

        var data = await store.LoadAsync(modelName, id, cancellationToken);
        if (!string.Equals(data.Task, candidate.Task, StringComparison.OrdinalIgnoreCase)
            || !string.Equals(data.Config.LabelColumn, candidate.Config.LabelColumn, StringComparison.OrdinalIgnoreCase))
            return new ComparisonBaseline(null, null, null,
                $"against {id}: it was trained for {data.Task} on '{data.Config.LabelColumn}', {candidateId} for {candidate.Task} on " +
                $"'{candidate.Config.LabelColumn}' — the two cannot be compared on the same rows.");
        var modelPath = Path.Combine(store.GetExperimentPath(modelName, id), ExperimentLayout.ModelFileName);
        return File.Exists(modelPath)
            ? new ComparisonBaseline(id, modelPath, data, null)
            : new ComparisonBaseline(null, null, null, $"against {id}: model file not found: {modelPath}", NotFound: true);
    }

    /// <summary>Scores the baseline on the same rows and weights, and pairs the two per row where the task allows.</summary>
    public static async Task<Comparison> CompareAsync(
        EvaluationEngine engine,
        string candidateId, string candidateModel, ExperimentData candidate,
        ComparisonBaseline baseline, string testDataFile, string? weightColumn, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (baseline.Error is not null || baseline.Data is null || baseline.ModelPath is null || baseline.ExperimentId is null)
            throw new ArgumentException("The baseline was not resolved: " + baseline.Error, nameof(baseline));
        var task = candidate.Task;
        var label = candidate.Config.LabelColumn;
        var b = baseline.Data;
        var evaluated = await engine.EvaluateAsync(baseline.ModelPath, testDataFile, label, task, cancellationToken,
            b.Config.InputSchema, b.Config.GroupColumn, b.Config.UserColumn, b.Config.ItemColumn, weightColumn);
        var metrics = evaluated.Metrics;
        var warning = evaluated.UntaughtClassNote is { } untaught ? $"{baseline.ExperimentId}: {untaught}" : null;

        // The candidate's metric is what the model is asked for now; production may have been optimized for another.
        var metric = candidate.RankingMetric ?? candidate.Config.Metric;
        if (PairedComparison.MeasureOf(task, metric) is not { } measure)
            return new Comparison(baseline.ExperimentId, metrics, null, $"{task} has no per-row measure to pair — compare the metrics.") { Warning = warning };
        var cl = await engine.RowLossesAsync(candidateModel, testDataFile, label, task, candidate.Config.InputSchema, weightColumn, metric, cancellationToken);
        var bl = await engine.RowLossesAsync(baseline.ModelPath, testDataFile, label, task, b.Config.InputSchema, weightColumn, metric, cancellationToken);
        if (cl is not { } c || bl is not { } o)
            return new Comparison(baseline.ExperimentId, metrics, null, "The models' outputs do not carry the columns a per-row comparison reads.") { Warning = warning };
        if (c.Losses.Length != o.Losses.Length)
            return new Comparison(baseline.ExperimentId, metrics, null,
                $"{candidateId} answered {c.Losses.Length} rows and {baseline.ExperimentId} {o.Losses.Length} — they were not read as the same rows.")
            { Warning = warning };
        var paired = PairedComparison.Compare(measure, c.Losses, o.Losses, c.Weights);
        return paired.Rows == 0
            ? new Comparison(baseline.ExperimentId, metrics, null,
                "No row has a label and an answer of both models to compare. A number beyond ±3.4e38 in a column the models read leaves a row without an answer.")
            { Warning = warning }
            : new Comparison(baseline.ExperimentId, metrics, paired, null) { Warning = warning };
    }

    // Whether the CSV header names the column (case-insensitive, as the loaders match names).
    private static bool HeaderHas(string csvPath, string column)
    {
        try
        {
            using var reader = new StreamReader(csvPath, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            var header = reader.ReadLine();
            return header is not null && MLoop.Core.Prediction.CsvFieldParser.ParseFields(header)
                .Any(f => string.Equals(f.Trim(), column, StringComparison.OrdinalIgnoreCase));
        }
        catch (IOException)
        {
            return false;
        }
    }
}
