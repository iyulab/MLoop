using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Search.Validation;

namespace MLoop.Core.Evaluation;

/// <summary>Scores the answers that read no feature (<see cref="ConstantAnswer"/>) on a run's test rows.</summary>
public static class ConstantAnswers
{
    /// <summary>
    /// The constant answers of a regression or a classification of a table, taken from <paramref name="train"/> and scored on
    /// <paramref name="test"/> by the metrics named in <paramref name="reported"/>; rows count by <paramref name="weightColumn"/> in both when one
    /// is given. A regression split by the time in <paramref name="timeColumn"/> is also answered with its latest level. <c>null</c> for another
    /// task, or when nothing could be scored.
    /// </summary>
    public static IReadOnlyList<ConstantAnswer>? Of(
        IDataView train, IDataView test, string task, string labelColumn, string? weightColumn, IReadOnlyCollection<string> reported,
        string? timeColumn = null)
    {
        ArgumentNullException.ThrowIfNull(train);
        ArgumentNullException.ThrowIfNull(test);
        ArgumentNullException.ThrowIfNull(reported);
        var weight = string.IsNullOrEmpty(weightColumn) ? null : weightColumn;
        var answers = task.ToLowerInvariant() switch
        {
            "regression" => Numbers(Labels(train, labelColumn), Weights(train, weight), Labels(test, labelColumn), Weights(test, weight),
                string.IsNullOrEmpty(timeColumn) ? null : TimedParts.Read(GroupedParts.Keys(train, timeColumn)).Order),
            "binary-classification" => Classes(Keys(train, labelColumn), Weights(train, weight), Keys(test, labelColumn), Weights(test, weight), "accuracy"),
            "multiclass-classification" => Classes(Keys(train, labelColumn), Weights(train, weight), Keys(test, labelColumn), Weights(test, weight), "micro_accuracy"),
            _ => [],
        };
        var kept = answers
            .Select(a => a with { Metrics = a.Metrics.Where(m => reported.Contains(m.Key) && double.IsFinite(m.Value)).ToDictionary(m => m.Key, m => m.Value) })
            .Where(a => a.Metrics.Count > 0)
            .ToList();
        return kept.Count == 0 ? null : kept;
    }

    /// <summary>The answer that scores best by <paramref name="metric"/>, with that score, or <c>null</c> when none was scored by it.</summary>
    public static (ConstantAnswer Answer, double Score)? Best(IReadOnlyList<ConstantAnswer>? answers, string? metric)
    {
        if (answers is null || metric is null)
            return null;
        var scored = answers.Where(a => a.Metrics.ContainsKey(metric)).Select(a => (Answer: a, Score: a.Metrics[metric])).ToList();
        return scored.Count == 0 ? null : MetricDirection.IsLowerBetter(metric) ? scored.MinBy(a => a.Score) : scored.MaxBy(a => a.Score);
    }

    internal static IReadOnlyList<ConstantAnswer> Numbers(
        double[] train, double[]? trainWeights, double[] test, double[]? testWeights, int[]? times = null)
    {
        var known = Counted(train, trainWeights, double.IsFinite).OrderBy(r => r.Item).ToList();
        var asked = Counted(test, testWeights, double.IsFinite).ToList();
        if (known.Count == 0 || asked.Count == 0)
            return [];

        var total = known.Sum(r => r.Weight);
        List<ConstantAnswer> answers = [Scored(ConstantAnswer.Mean, known.Sum(r => r.Item * r.Weight) / total), Scored(ConstantAnswer.Median, Middle())];
        if (times is not null && Latest() is { } level)
            answers.Add(Scored(ConstantAnswer.Latest, level));
        return answers;

        // The latest time that has a label: the last rows of a table may wait for theirs.
        double? Latest()
        {
            var counted = Enumerable.Range(0, train.Length).Where(i => double.IsFinite(train[i]) && (trainWeights?[i] ?? 1) > 0).ToList();
            var last = counted.Max(i => times[i]);
            var rows = counted.Where(i => times[i] == last).Select(i => (Item: train[i], Weight: trainWeights?[i] ?? 1)).ToList();
            return rows.Sum(r => r.Item * r.Weight) / rows.Sum(r => r.Weight);
        }

        // The middle of the two middle rows when the weight divides evenly between them, as a median of an even count is.
        double Middle()
        {
            double below = 0;
            for (var i = 0; i < known.Count; i++)
            {
                below += known[i].Weight;
                if (below == total / 2 && i + 1 < known.Count)
                    return (known[i].Item + known[i + 1].Item) / 2;
                if (below > total / 2)
                    return known[i].Item;
            }
            return known[^1].Item;
        }

        ConstantAnswer Scored(string answer, double value)
        {
            var weight = asked.Sum(r => r.Weight);
            var mean = asked.Sum(r => r.Item * r.Weight) / weight;
            var squares = asked.Sum(r => r.Weight * (r.Item - value) * (r.Item - value));
            var spread = asked.Sum(r => r.Weight * (r.Item - mean) * (r.Item - mean));
            var metrics = new Dictionary<string, double>
            {
                ["mse"] = squares / weight,
                ["rmse"] = Math.Sqrt(squares / weight),
                ["mae"] = asked.Sum(r => r.Weight * Math.Abs(r.Item - value)) / weight,
            };
            if (spread > 0)
                metrics["r_squared"] = 1 - squares / spread;
            return new ConstantAnswer(answer, value, metrics);
        }
    }

    internal static IReadOnlyList<ConstantAnswer> Classes(string[] train, double[]? trainWeights, string[] test, double[]? testWeights, string accuracy)
    {
        var known = Shares(train, trainWeights);
        var asked = Shares(test, testWeights);
        if (known.Count == 0 || asked.Count == 0)
            return [];

        // Classes brought to the same count (--balance) are all the most common: the one right for most test rows is what a model has to beat.
        var most = known.Values.Max();
        var common = known.Where(c => c.Value >= most - 1e-9).Select(c => c.Key)
            .OrderByDescending(c => asked.GetValueOrDefault(c)).ThenBy(c => c, StringComparer.Ordinal).First();
        var answers = new List<ConstantAnswer>
        {
            new(ConstantAnswer.MostCommonClass, null, new Dictionary<string, double>
            {
                [accuracy] = asked.GetValueOrDefault(common),
                ["macro_accuracy"] = asked.ContainsKey(common) ? 1.0 / asked.Count : 0,
            }),
        };
        // A class no training row has would be given probability 0: its loss is infinite, and there is nothing to say.
        if (asked.Keys.All(known.ContainsKey))
            answers.Add(new(ConstantAnswer.ClassShares, null, new Dictionary<string, double> { ["log_loss"] = -asked.Sum(c => c.Value * Math.Log(known[c.Key])) }));
        return answers;

        static Dictionary<string, double> Shares(string[] keys, double[]? weights)
        {
            var rows = Counted(keys, weights, k => k.Length > 0).ToList();
            var total = rows.Sum(r => r.Weight);
            return rows.GroupBy(r => r.Item, StringComparer.Ordinal).ToDictionary(g => g.Key, g => g.Sum(r => r.Weight) / total, StringComparer.Ordinal);
        }
    }

    private static IEnumerable<(T Item, double Weight)> Counted<T>(T[] items, double[]? weights, Func<T, bool> labelled)
        => items.Select((item, i) => (Item: item, Weight: weights?[i] ?? 1)).Where(r => r.Weight > 0 && labelled(r.Item));

    private static double[]? Weights(IDataView data, string? column) => column is null ? null : RowWeights.Read(data, column);

    private static double[] Labels(IDataView data, string label)
        => data.Schema.GetColumnOrNull(label) is not { } column ? []
            : column.Type == NumberDataViewType.Single ? [.. data.GetColumn<float>(column).Select(v => (double)v)]
            : column.Type == NumberDataViewType.Double ? [.. data.GetColumn<double>(column)]
            : [];

    // Classes by a key's number are left alone: the number means a class only within the view that made it.
    private static string[] Keys(IDataView data, string label)
        => data.Schema.GetColumnOrNull(label) is not { } column || column.Type is KeyDataViewType ? []
            : [.. FoldPlan.LabelKeys(data, label).Select(k => k == "NaN" && column.Type is NumberDataViewType ? "" : k)];
}
