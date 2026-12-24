using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Models;
using MLoop.Search.Validation;

namespace MLoop.Core.Metrics;

/// <summary>
/// What a project's metric script receives (<c>MetricContext.Predictions</c> / <c>Labels</c> /
/// <c>Scores</c> / <c>ClassNames</c>), read from scored rows in the shapes that contract states: binary
/// <c>bool[]</c>, multiclass <c>int[]</c> class indices (the trainer's score slots), regression
/// <c>float[]</c>. Rows without a label are left out of every array, all read in one pass, so index
/// <c>i</c> of each is the same row.
/// </summary>
public static class CustomMetricInputs
{
    /// <summary>The arrays of one scoring.</summary>
    /// <param name="Predictions">The answers, in the shape of the task (see the class summary).</param>
    /// <param name="Labels">The labels, in the same shape.</param>
    /// <param name="Scores">
    /// Binary <c>float[]</c> — the probability of the positive class, as the model serves it (its calibration
    /// applied); <c>null</c> when the scored rows have no probability. Multiclass <c>float[][]</c> — each row's
    /// class probabilities in score-slot order. Regression <c>float[]</c> — the predicted values.
    /// </param>
    /// <param name="ClassNames">Multiclass: the class of each score slot, when the model names them; otherwise <c>null</c>.</param>
    public sealed record Inputs(Array Predictions, Array Labels, Array? Scores, IReadOnlyList<string>? ClassNames)
    {
        /// <summary>The place of each entry among the scored rows, which also hold the rows without a label.</summary>
        public IReadOnlyList<int> Rows { get; init; } = [];

        /// <summary>How many scored rows there were.</summary>
        public int Scanned { get; init; }
    }

    /// <summary>The arrays, or <c>null</c> for a task the contract does not cover or scored rows it cannot read.</summary>
    public static Inputs? Of(IDataView scored, string? task, string labelColumn)
    {
        ArgumentNullException.ThrowIfNull(scored);
        return TaskTypes.Canonical(task) switch
        {
            "binary-classification" => Binary(scored, labelColumn),
            "multiclass-classification" => Multiclass(scored, labelColumn),
            "regression" => Regression(scored, labelColumn),
            _ => null,
        };
    }

    /// <summary>
    /// The arrays of a search's out-of-fold answers, as the model that is served would give them: <paramref name="calibration"/> applied,
    /// and each answer the one that model draws from its score.
    /// </summary>
    /// <param name="answers">The kept trial's answers (or a blend's).</param>
    /// <param name="rows">The training row each is of, by position.</param>
    /// <param name="partition">How many rows the training partition has.</param>
    /// <param name="calibration">The calibration saved with the model, or null.</param>
    /// <param name="probability">Binary: the probability of each row where the model's trainer gives none and a calibrator inside the model does.</param>
    internal static Inputs OutOfFold(
        OutOfFoldScores answers, IReadOnlyList<int> rows, int partition, ProbabilityCalibration? calibration, IReadOnlyList<float>? probability)
    {
        if (answers.IsRegression)
        {
            float[] values = [.. answers.Score];
            return new Inputs(values, answers.Target.ToArray(), values, null) { Rows = rows, Scanned = partition };
        }
        if (answers.IsMulticlass)
        {
            var scores = answers.ClassProbabilities.Select(p => calibration is null ? p : calibration.Temper(p)).ToArray();
            return new Inputs(Array.ConvertAll(scores, Top), answers.Class.ToArray(), scores, null) { Rows = rows, Scanned = partition };
        }
        var given = probability ?? answers.Probability;
        var served = calibration is null ? given?.ToArray() : given!.Select(p => (float)calibration.Map(p)).ToArray();
        // A calibrated model answers from its probability (ProbabilityCalibration.Apply); one without answers from its raw score.
        bool[] predictions = calibration is null ? [.. answers.Score.Select(s => s > 0)] : Array.ConvertAll(served!, p => p >= 0.5f);
        return new Inputs(predictions, answers.Label.ToArray(), served, null) { Rows = rows, Scanned = partition };
    }

    private static int Top(float[] values)
    {
        var top = 0;
        for (var c = 1; c < values.Length; c++)
            if (values[c] > values[top])
                top = c;
        return top;
    }

    private static Inputs? Binary(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var predicted = scored.Schema.GetColumnOrNull("PredictedLabel");
        if (label is null || predicted is null || predicted.Value.Type != BooleanDataViewType.Instance
            || (label.Value.Type != BooleanDataViewType.Instance && label.Value.Type != NumberDataViewType.Single))
            return null;

        var probability = scored.Schema.GetColumnOrNull("Probability") is { } column && column.Type == NumberDataViewType.Single
            ? column : (DataViewSchema.Column?)null;
        var predictions = new List<bool>();
        var labels = new List<bool>();
        var probabilities = new List<float>();
        using var cursor = scored.GetRowCursor(probability is { } read ? [label.Value, predicted.Value, read] : [label.Value, predicted.Value]);
        var getPredicted = cursor.GetGetter<bool>(predicted.Value);
        var getProbability = probability is { } p1 ? cursor.GetGetter<float>(p1) : null;
        Func<bool?> truth;
        if (label.Value.Type == BooleanDataViewType.Instance)
        {
            var get = cursor.GetGetter<bool>(label.Value);
            truth = () => { bool v = default; get(ref v); return v; };
        }
        else
        {
            var get = cursor.GetGetter<float>(label.Value);
            truth = () => { float v = default; get(ref v); return float.IsNaN(v) ? null : v > 0; };
        }
        bool p = default;
        float q = default;
        var rows = new List<int>();
        var scanned = 0;
        while (cursor.MoveNext())
        {
            scanned++;
            if (truth() is not { } y)
                continue;
            getPredicted(ref p);
            predictions.Add(p);
            labels.Add(y);
            rows.Add(scanned - 1);
            if (getProbability is not null)
            {
                getProbability(ref q);
                probabilities.Add(q);
            }
        }
        return new Inputs(predictions.ToArray(), labels.ToArray(), getProbability is null ? null : probabilities.ToArray(), null) { Rows = rows, Scanned = scanned };
    }

    private static Inputs? Multiclass(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var score = scored.Schema.GetColumnOrNull("Score");
        if (label is null || score is null || label.Value.Type is not KeyDataViewType key
            || score.Value.Type is not VectorDataViewType { ItemType: NumberDataViewType } vector
            || vector.Size != (int)key.Count)
            return null;

        var predictions = new List<int>();
        var labels = new List<int>();
        var probabilities = new List<float[]>();
        using var cursor = scored.GetRowCursor([label.Value, score.Value]);
        var getLabel = cursor.GetGetter<uint>(label.Value);
        var getScore = cursor.GetGetter<VBuffer<float>>(score.Value);
        uint k = default;
        VBuffer<float> scores = default;
        var rows = new List<int>();
        var scanned = 0;
        while (cursor.MoveNext())
        {
            scanned++;
            getLabel(ref k);
            if (k == 0)
                continue;
            getScore(ref scores);
            var values = scores.DenseValues().ToArray();
            predictions.Add(Top(values));
            labels.Add((int)k - 1);
            probabilities.Add(values);
            rows.Add(scanned - 1);
        }
        return new Inputs(predictions.ToArray(), labels.ToArray(), probabilities.ToArray(),
            MulticlassScoreVocabulary.Of(score.Value, vector.Size))
        { Rows = rows, Scanned = scanned };
    }

    private static Inputs? Regression(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var score = scored.Schema.GetColumnOrNull("Score");
        if (label is null || score is null || label.Value.Type != NumberDataViewType.Single || score.Value.Type != NumberDataViewType.Single)
            return null;

        var predictions = new List<float>();
        var labels = new List<float>();
        using var cursor = scored.GetRowCursor([label.Value, score.Value]);
        var getLabel = cursor.GetGetter<float>(label.Value);
        var getScore = cursor.GetGetter<float>(score.Value);
        float y = default, s = default;
        var rows = new List<int>();
        var scanned = 0;
        while (cursor.MoveNext())
        {
            scanned++;
            getLabel(ref y);
            if (float.IsNaN(y))
                continue;
            getScore(ref s);
            predictions.Add(s);
            labels.Add(y);
            rows.Add(scanned - 1);
        }
        var values = predictions.ToArray();
        return new Inputs(values, labels.ToArray(), values, null) { Rows = rows, Scanned = scanned };
    }
}
