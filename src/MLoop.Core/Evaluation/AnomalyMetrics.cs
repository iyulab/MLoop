using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Evaluation;

/// <summary>
/// What a table anomaly model's scored rows measure, for training and <c>evaluate</c> alike: how many rows it calls anomalous, and — where the rows
/// say which of them are — how well its score ranks those above the others (<c>auc</c>).
/// </summary>
public static class AnomalyMetrics
{
    /// <summary>False positives at which <c>detection_rate_at_fp5</c> reads the detection rate.</summary>
    private const int FalsePositives = 5;

    private sealed class Row
    {
        public float Label { get; set; }
        public float Score { get; set; }
        public bool PredictedLabel { get; set; }
    }

    /// <summary>
    /// The metrics of <paramref name="scored"/>, and why <c>auc</c> is not among them when <paramref name="labelColumn"/> is there and could not be read as
    /// anomalous or not, or marks no two kinds of rows. A label that is true, yes or 1 is an anomaly; rows without a label are left out of <c>auc</c>.
    /// </summary>
    public static (Dictionary<string, double> Metrics, string? NoAuc) Of(MLContext mlContext, IDataView scored, string? labelColumn)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        ArgumentNullException.ThrowIfNull(scored);
        var metrics = new Dictionary<string, double>();
        if (scored.Schema.GetColumnOrNull("PredictedLabel") is not { } answered || scored.Schema.GetColumnOrNull("Score") is not { } score)
            return (metrics, null);

        var label = string.IsNullOrEmpty(labelColumn) ? null : scored.Schema.GetColumnOrNull(labelColumn);
        var rows = new List<Row>();
        string? unread = null;
        long total = 0, anomalies = 0;
        using (var cursor = scored.GetRowCursor(label is { } l ? [answered, score, l] : [answered, score]))
        {
            var getAnswer = cursor.GetGetter<bool>(answered);
            var getScore = cursor.GetGetter<float>(score);
            var getLabel = label is { } column ? Cells(cursor, column) : null;
            bool answer = default;
            float value = default;
            while (cursor.MoveNext())
            {
                getAnswer(ref answer);
                getScore(ref value);
                total++;
                if (answer) anomalies++;
                if (getLabel is null || unread is not null || getLabel() is not { Length: > 0 } cell)
                    continue;
                if (BinaryLabelVocabulary.YesNo(cell) is { } isAnomaly)
                    rows.Add(new Row { Label = isAnomaly ? 1 : 0, Score = value, PredictedLabel = answer });
                else
                    unread = cell;
            }
        }

        string? why = null;
        if (label is not null)
        {
            var marked = rows.Count(r => r.Label > 0);
            if (unread is not null)
                why = $"The label '{labelColumn}' holds '{unread}', which does not say whether the row is an anomaly: auc was not measured. Write 1 for an anomaly and 0 for a normal row.";
            else if (marked == 0 || marked == rows.Count)
                why = $"{(marked == 0 ? "None" : "All")} of the {rows.Count} labeled rows measured on {(marked == 0 ? "is" : "are")} marked as an anomaly in '{labelColumn}': auc compares the two kinds and was not measured.";
            else
            {
                var measured = mlContext.AnomalyDetection.Evaluate(mlContext.Data.LoadFromEnumerable(rows), nameof(Row.Label), nameof(Row.Score), nameof(Row.PredictedLabel), FalsePositives);
                metrics["auc"] = measured.AreaUnderRocCurve;
                metrics["detection_rate_at_fp5"] = measured.DetectionRateAtFalsePositiveCount;
            }
        }
        metrics["anomaly_count"] = anomalies;
        metrics["total_count"] = total;
        metrics["detection_rate"] = total > 0 ? (double)anomalies / total : 0;
        return (metrics, why);
    }

    // The cells of a label as they would be written: the loader reads it as a yes/no value, a number or a text.
    private static Func<string> Cells(DataViewRowCursor cursor, DataViewSchema.Column column)
    {
        if (column.Type is BooleanDataViewType)
        {
            var get = cursor.GetGetter<bool>(column);
            bool value = default;
            return () => { get(ref value); return value ? "1" : "0"; };
        }
        if (column.Type is NumberDataViewType { RawType: var raw } && raw == typeof(float))
        {
            var get = cursor.GetGetter<float>(column);
            float value = default;
            return () => { get(ref value); return float.IsNaN(value) ? "" : value.ToString("R", System.Globalization.CultureInfo.InvariantCulture); };
        }
        if (column.Type is TextDataViewType)
        {
            var get = cursor.GetGetter<ReadOnlyMemory<char>>(column);
            ReadOnlyMemory<char> value = default;
            return () => { get(ref value); return value.ToString().Trim(); };
        }
        return () => column.Type.ToString() ?? "";
    }
}
