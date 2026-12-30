using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Core.Evaluation;

/// <summary>What a paired comparison concluded about the candidate. Serialized by name.</summary>
[System.Text.Json.Serialization.JsonConverter(typeof(System.Text.Json.Serialization.JsonStringEnumConverter<PairedVerdict>))]
public enum PairedVerdict
{
    /// <summary>The interval holds zero: on these rows the two models cannot be told apart.</summary>
    Indistinguishable = 0,

    /// <summary>The candidate's loss is lower, and the interval excludes zero.</summary>
    CandidateBetter = 1,

    /// <summary>The baseline's loss is lower, and the interval excludes zero.</summary>
    BaselineBetter = 2,
}

/// <summary>
/// Two models scored on the same rows, compared row by row: the weighted mean of each one's per-row
/// loss, their difference (candidate − baseline, so negative favors the candidate), and a 95% paired
/// bootstrap interval for it.
/// </summary>
/// <param name="Measure">What a row's loss is — <see cref="PairedComparison.ErrorRate"/>, <see cref="PairedComparison.SquaredError"/>, <see cref="PairedComparison.AbsoluteError"/>, or <see cref="Forecasting.PanelScores.ScaledError"/> of a series.</param>
/// <param name="Rows">Rows both models answered with a usable label and a positive weight; for forecasts of many series, the series.</param>
/// <param name="Candidate">The candidate's weighted mean loss.</param>
/// <param name="Baseline">The baseline's weighted mean loss.</param>
/// <param name="Difference">Candidate − baseline; negative favors the candidate.</param>
/// <param name="Low">Lower end of the 95% paired bootstrap interval for <paramref name="Difference"/>.</param>
/// <param name="High">Upper end of that interval.</param>
/// <param name="Verdict">Which side the interval falls on, if either.</param>
public sealed record PairedResult(
    string Measure,
    int Rows,
    double Candidate,
    double Baseline,
    double Difference,
    double Low,
    double High,
    PairedVerdict Verdict);

/// <summary>
/// Compares a candidate model with a baseline on one labeled, optionally weighted set of rows. Each
/// model's aggregate metrics say how good it is; they do not say whether the gap between two of them
/// is more than which rows happened to be drawn. Pairing does: both models answer the same row, so the
/// row-to-row variation they share cancels, and a resample of rows moves both together.
/// </summary>
/// <remarks>
/// The bootstrap resamples rows uniformly and recomputes the weighted mean difference, so a weight
/// (a recheck sample's 1/π) changes what each row counts for but not how likely it is to be drawn —
/// the rows are the sample, the weights are how the sample stands for the population. Fixed seed:
/// the same rows give the same interval.
/// </remarks>
public static class PairedComparison
{
    /// <summary>A classifier's per-row loss: 1 for a wrong class, 0 for the right one.</summary>
    public const string ErrorRate = "error_rate";

    /// <summary>A regressor's per-row loss: the squared difference from the label.</summary>
    public const string SquaredError = "squared_error";

    /// <summary>The per-row loss of a regressor optimized for <c>mae</c>: the distance from the label.</summary>
    public const string AbsoluteError = "absolute_error";

    /// <summary>Bootstrap resamples drawn.</summary>
    public const int Resamples = 2_000;

    /// <summary>
    /// The per-row loss <paramref name="task"/> is compared by, or <c>null</c> when it has none. A regression optimized for <c>mae</c>
    /// (<paramref name="metric"/>) is compared by the absolute error: by the squared one, a few rows with large errors would decide against the
    /// model that does better at what it was asked for.
    /// </summary>
    public static string? MeasureOf(string? task, string? metric = null)
        => Models.TaskTypes.Canonical(task) switch
        {
            "regression" when string.Equals(metric, "mae", StringComparison.OrdinalIgnoreCase) => AbsoluteError,
            "binary-classification" or "multiclass-classification" or "text-classification" or "image-classification" => ErrorRate,
            "regression" or "forecasting" or "recommendation" => SquaredError,
            _ => null,
        };

    /// <summary>
    /// The per-row loss of <paramref name="scored"/> (a model's output over the test rows), in row order;
    /// <see cref="double.NaN"/> for a row without a usable label. <c>null</c> when the task has no
    /// measure or the columns it needs are missing.
    /// </summary>
    public static double[]? RowLosses(IDataView scored, string task, string labelColumn, string? metric = null)
    {
        ArgumentNullException.ThrowIfNull(scored);
        return MeasureOf(task, metric) switch
        {
            ErrorRate when Models.TaskTypes.Canonical(task) == "binary-classification" => BinaryMisses(scored, labelColumn),
            ErrorRate when Models.TaskTypes.Canonical(task) == "text-classification" => NamedClassMisses(scored, labelColumn),
            ErrorRate => MulticlassMisses(scored, ConfusionCounts.ScoredLabelColumn(task, labelColumn)),
            SquaredError when Models.TaskTypes.Canonical(task) == "forecasting" => ForecastSquaredErrors(scored, labelColumn),
            SquaredError => ValueErrors(scored, labelColumn, error => error * error),
            AbsoluteError => ValueErrors(scored, labelColumn, Math.Abs),
            _ => null,
        };
    }

    /// <summary>Compares the paired losses; rows where either is NaN, or the weight is not positive, are left out of both.</summary>
    public static PairedResult Compare(
        string measure, IReadOnlyList<double> candidate, IReadOnlyList<double> baseline, IReadOnlyList<double>? weights = null)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(baseline);
        if (candidate.Count != baseline.Count || (weights is not null && weights.Count != candidate.Count))
            throw new ArgumentException("Both models' losses (and the weights) must be over the same rows.");

        var rows = new List<(double C, double B, double W)>(candidate.Count);
        for (var i = 0; i < candidate.Count; i++)
        {
            var w = weights?[i] ?? 1.0;
            if (double.IsFinite(candidate[i]) && double.IsFinite(baseline[i]) && w > 0 && double.IsFinite(w))
                rows.Add((candidate[i], baseline[i], w));
        }
        if (rows.Count == 0)
            return new PairedResult(measure, 0, double.NaN, double.NaN, double.NaN, double.NaN, double.NaN, PairedVerdict.Indistinguishable);

        static double Mean(IEnumerable<(double C, double B, double W)> r, Func<(double C, double B, double W), double> f)
        {
            double num = 0, den = 0;
            foreach (var x in r) { num += x.W * f(x); den += x.W; }
            return num / den;
        }

        var c = Mean(rows, x => x.C);
        var b = Mean(rows, x => x.B);
        var differences = new double[Resamples];
        var random = new Random(20261021);
        for (var k = 0; k < Resamples; k++)
        {
            double num = 0, den = 0;
            for (var j = 0; j < rows.Count; j++)
            {
                var x = rows[random.Next(rows.Count)];
                num += x.W * (x.C - x.B);
                den += x.W;
            }
            differences[k] = num / den;
        }
        Array.Sort(differences);
        var low = differences[(int)Math.Floor(0.025 * (Resamples - 1))];
        var high = differences[(int)Math.Ceiling(0.975 * (Resamples - 1))];
        var verdict = high < 0 ? PairedVerdict.CandidateBetter
            : low > 0 ? PairedVerdict.BaselineBetter
            : PairedVerdict.Indistinguishable;
        return new PairedResult(measure, rows.Count, c, b, c - b, low, high, verdict);
    }

    /// <summary>Whether <see cref="CompareRanking"/> can judge by <paramref name="metric"/> — a metric of how a binary model orders the rows.</summary>
    public static bool IsRanking(string? metric) => metric is "auc" or "auprc";

    /// <summary>
    /// Compares two binary models by how they order the same rows: 1 − <paramref name="metric"/> of each (a loss, as every measure here), with the
    /// interval of the difference over the same kind of row resamples as <see cref="Compare"/>. Where one class is rare the models answer
    /// almost every row alike, and the error rate says nothing of a model that ranks the rare rows far higher.
    /// </summary>
    /// <param name="metric"><c>auc</c> or <c>auprc</c> (average precision).</param>
    /// <param name="positive">Whether each row is positive.</param>
    /// <param name="candidate">The candidate's score of each row; a row either model left without one is out of both.</param>
    /// <param name="baseline">The baseline's.</param>
    /// <param name="weights">What each row counts for.</param>
    public static PairedResult CompareRanking(
        string metric, IReadOnlyList<bool> positive, IReadOnlyList<float> candidate, IReadOnlyList<float> baseline, IReadOnlyList<double>? weights = null)
    {
        if (!IsRanking(metric))
            throw new ArgumentException($"'{metric}' is not a metric of the rows' order.", nameof(metric));
        if (candidate.Count != positive.Count || baseline.Count != positive.Count || (weights is not null && weights.Count != positive.Count))
            throw new ArgumentException("Both models' scores, the labels (and the weights) must be over the same rows.");

        var measure = $"1 - {metric}";
        int[] rows = [.. Enumerable.Range(0, positive.Count).Where(i =>
            float.IsFinite(candidate[i]) && float.IsFinite(baseline[i]) && (weights is null || (weights[i] > 0 && double.IsFinite(weights[i]))))];
        var c = new Ranked(rows, positive, candidate);
        var b = new Ranked(rows, positive, baseline);
        var weight = Array.ConvertAll(rows, i => weights?[i] ?? 1.0);
        var (cl, bl) = (1 - c.Score(metric, weight), 1 - b.Score(metric, weight));
        if (!double.IsFinite(cl) || !double.IsFinite(bl))   // one class only
            return new PairedResult(measure, 0, double.NaN, double.NaN, double.NaN, double.NaN, double.NaN, PairedVerdict.Indistinguishable);

        // Each resample is how often each row was drawn; the rows were sorted once.
        var differences = new List<double>(Resamples);
        var random = new Random(20261021);
        var drawn = new double[rows.Length];
        for (var k = 0; k < Resamples; k++)
        {
            Array.Clear(drawn);
            for (var j = 0; j < rows.Length; j++)
            {
                var row = random.Next(rows.Length);
                drawn[row] += weight[row];
            }
            if (b.Score(metric, drawn) - c.Score(metric, drawn) is var difference && double.IsFinite(difference))
                differences.Add(difference);
        }
        differences.Sort();
        var low = differences[(int)Math.Floor(0.025 * (differences.Count - 1))];
        var high = differences[(int)Math.Ceiling(0.975 * (differences.Count - 1))];
        var verdict = high < 0 ? PairedVerdict.CandidateBetter
            : low > 0 ? PairedVerdict.BaselineBetter
            : PairedVerdict.Indistinguishable;
        return new PairedResult(measure, rows.Length, cl, bl, cl - bl, low, high, verdict);
    }

    // Rows in one model's order, highest score first; rows of one score are one step.
    private sealed class Ranked
    {
        private readonly int[] _order;
        private readonly bool[] _positive;
        private readonly bool[] _endsStep;

        public Ranked(int[] rows, IReadOnlyList<bool> positive, IReadOnlyList<float> scores)
        {
            var keys = Array.ConvertAll(rows, i => -scores[i]);
            _order = [.. Enumerable.Range(0, rows.Length)];
            Array.Sort(keys, _order);
            _positive = Array.ConvertAll(_order, p => positive[rows[p]]);
            _endsStep = [.. Enumerable.Range(0, keys.Length).Select(i => i == keys.Length - 1 || keys[i] != keys[i + 1])];
        }

        // NaN when the drawn rows are of one class.
        public double Score(string metric, double[] weight)
        {
            double positives = 0, negatives = 0, stepPositives = 0, stepNegatives = 0, area = 0, precision = 0;
            for (var i = 0; i < _order.Length; i++)
            {
                if (_positive[i])
                    stepPositives += weight[_order[i]];
                else
                    stepNegatives += weight[_order[i]];
                if (!_endsStep[i])
                    continue;
                area += stepNegatives * (positives + 0.5 * stepPositives);
                positives += stepPositives;
                negatives += stepNegatives;
                if (stepPositives > 0)
                    precision += stepPositives * positives / (positives + negatives);
                (stepPositives, stepNegatives) = (0, 0);
            }
            return !(positives > 0) || !(negatives > 0) ? double.NaN : metric == "auc" ? area / (positives * negatives) : precision / positives;
        }
    }

    private static double[]? BinaryMisses(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var predicted = scored.Schema.GetColumnOrNull("PredictedLabel");
        if (label is null || predicted is null || predicted.Value.Type != BooleanDataViewType.Instance)
            return null;
        var losses = new List<double>();
        using var cursor = scored.GetRowCursor([label.Value, predicted.Value]);
        var getPredicted = cursor.GetGetter<bool>(predicted.Value);
        Func<bool?> truth = label.Value.Type switch
        {
            BooleanDataViewType => Getter<bool, bool?>(cursor, label.Value, v => v),
            NumberDataViewType n when n == NumberDataViewType.Single => Getter<float, bool?>(cursor, label.Value, v => float.IsNaN(v) ? null : v > 0),
            _ => () => null,
        };
        bool p = default;
        while (cursor.MoveNext())
        {
            getPredicted(ref p);
            losses.Add(truth() is { } y ? (y == p ? 0 : 1) : double.NaN);
        }
        return [.. losses];
    }

    // A label the model has no key for is a class it was never taught — every answer it gives is wrong — unless the row has none:
    // the column the key was made from, which the model's own replaced, still says which.
    private static double[]? MulticlassMisses(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var score = scored.Schema.GetColumnOrNull("Score");
        if (label is null || score is null || label.Value.Type is not KeyDataViewType
            || score.Value.Type is not VectorDataViewType { ItemType: NumberDataViewType })
            return null;
        var losses = new List<double>();
        var written = scored.Schema.Where(c => c.IsHidden && c.Name == labelColumn && c.Type is not KeyDataViewType).ToList();
        using var cursor = scored.GetRowCursor([label.Value, score.Value, .. written]);
        var name = written.Count == 0 ? null : UntaughtClasses.NameOf(cursor, written[^1]);
        var getLabel = cursor.GetGetter<uint>(label.Value);
        var getScore = cursor.GetGetter<VBuffer<float>>(score.Value);
        uint key = default;
        VBuffer<float> scores = default;
        while (cursor.MoveNext())
        {
            getLabel(ref key);
            getScore(ref scores);
            if (key == 0)
            {
                losses.Add(name?.Invoke() is { Length: > 0 } ? 1 : double.NaN);
                continue;
            }
            var values = scores.DenseValues().ToArray();
            var top = 0;
            for (var c = 1; c < values.Length; c++)
                if (values[c] > values[top])
                    top = c;
            losses.Add(top == (int)key - 1 ? 0 : 1);
        }
        return [.. losses];
    }

    private static double[]? ValueErrors(IDataView scored, string labelColumn, Func<double, double> loss)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var score = scored.Schema.GetColumnOrNull("Score");
        if (label is null || score is null || label.Value.Type != NumberDataViewType.Single || score.Value.Type != NumberDataViewType.Single)
            return null;
        var losses = new List<double>();
        using var cursor = scored.GetRowCursor([label.Value, score.Value]);
        var getLabel = cursor.GetGetter<float>(label.Value);
        var getScore = cursor.GetGetter<float>(score.Value);
        float y = default, s = default;
        while (cursor.MoveNext())
        {
            getLabel(ref y);
            getScore(ref s);
            losses.Add(float.IsFinite(y) && float.IsFinite(s) ? loss(y - s) : double.NaN);
        }
        return [.. losses];
    }

    /// <summary>
    /// The squared errors of a forecaster over its held-out stretch — the last <c>horizon</c> rows of the file, scored against the
    /// forecast made at the row before them (what <c>evaluate</c> scores a forecaster by); every earlier row is NaN, so two
    /// models are compared on the same steps. <c>null</c> when the file is no longer than the horizon or the columns are missing.
    /// </summary>
    private static double[]? ForecastSquaredErrors(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var forecast = scored.Schema.GetColumnOrNull("ForecastedValues");
        if (label is null || forecast is null || label.Value.Type != NumberDataViewType.Single)
            return null;
        var actual = new List<float>();
        var forecasts = new List<float[]>();
        using (var cursor = scored.GetRowCursor([label.Value, forecast.Value]))
        {
            var getLabel = cursor.GetGetter<float>(label.Value);
            var getForecast = cursor.GetGetter<VBuffer<float>>(forecast.Value);
            float y = default;
            VBuffer<float> f = default;
            while (cursor.MoveNext())
            {
                getLabel(ref y);
                getForecast(ref f);
                actual.Add(y);
                forecasts.Add(f.DenseValues().ToArray());
            }
        }

        var horizon = forecasts.Count > 0 ? forecasts[^1].Length : 0;
        if (horizon == 0 || actual.Count <= horizon)
            return null;
        var losses = Enumerable.Repeat(double.NaN, actual.Count).ToArray();
        var made = forecasts[actual.Count - horizon - 1];
        for (var step = 0; step < horizon; step++)
        {
            var y = actual[actual.Count - horizon + step];
            losses[actual.Count - horizon + step] = float.IsFinite(y) && float.IsFinite(made[step]) ? (double)(y - made[step]) * (y - made[step]) : double.NaN;
        }

        return losses;
    }

    /// <summary>
    /// The misses of a classifier whose label and answer are read as class names — a text classifier keeps its label column as the
    /// file's text and answers <c>PredictedLabel</c> as text or as a key over the class names. A row without a label is NaN.
    /// </summary>
    private static double[]? NamedClassMisses(IDataView scored, string labelColumn)
    {
        var label = scored.Schema.GetColumnOrNull(labelColumn);
        var predicted = scored.Schema.GetColumnOrNull("PredictedLabel");
        if (label is null || predicted is null)
            return null;
        using var cursor = scored.GetRowCursor([label.Value, predicted.Value]);
        var read = (NamesOf(cursor, label.Value), NamesOf(cursor, predicted.Value));
        if (read.Item1 is null || read.Item2 is null)
            return null;
        var losses = new List<double>();
        while (cursor.MoveNext())
        {
            var truth = read.Item1();
            losses.Add(string.IsNullOrWhiteSpace(truth) ? double.NaN : string.Equals(truth, read.Item2(), StringComparison.Ordinal) ? 0 : 1);
        }
        return [.. losses];
    }

    // A text column as it is; a key column as the class name its key stands for (the column's key values); null for anything else.
    private static Func<string?>? NamesOf(DataViewRowCursor cursor, DataViewSchema.Column column)
    {
        if (column.Type is TextDataViewType)
            return Getter<ReadOnlyMemory<char>, string?>(cursor, column, v => v.ToString().Trim());
        if (column.Type is KeyDataViewType key && key.RawType == typeof(uint) && column.HasKeyValues())
        {
            VBuffer<ReadOnlyMemory<char>> names = default;
            column.GetKeyValues(ref names);
            var classes = names.DenseValues().Select(v => v.ToString().Trim()).ToArray();
            return Getter<uint, string?>(cursor, column, k => k >= 1 && k <= classes.Length ? classes[k - 1] : null);
        }
        return null;
    }

    private static Func<TOut> Getter<TIn, TOut>(DataViewRowCursor cursor, DataViewSchema.Column column, Func<TIn, TOut> map)
    {
        var get = cursor.GetGetter<TIn>(column);
        TIn value = default!;
        return () => { get(ref value); return map(value); };
    }
}
