using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;

namespace MLoop.Core.Evaluation;

/// <summary>
/// The queries a ranking is scored over: the scored file's own. A model maps its group column to a key when it is fitted,
/// and that map knows the queries training saw; a query it never saw maps to the missing key. A held-out query is exactly
/// that, so scoring by the model's key put every held-out query into one group - one list of all the rows, whose NDCG and
/// DCG are those of a single list, not of queries. Training's own test partition and a file given to <c>evaluate</c>
/// are both made of held-out queries, so both map the group column afresh here.
/// </summary>
public static class RankingQueries
{
    /// <summary>The key column <see cref="Of"/> adds.</summary>
    public const string Column = "EvaluatedQuery";

    /// <summary>
    /// The scored rows with a key column that is one value per query of these rows, and its name. Where the rows have no
    /// <paramref name="groupColumn"/>, the model's own <paramref name="fallback"/> key (or the group column itself).
    /// </summary>
    public static (IDataView Scored, string KeyColumn) Of(MLContext ml, IDataView scored, string? groupColumn, string fallback = "GroupId")
    {
        if (!string.IsNullOrEmpty(groupColumn) && scored.Schema.GetColumnOrNull(groupColumn) is not null)
            return (ml.Transforms.Conversion.MapValueToKey(Column, groupColumn).Fit(scored).Transform(scored), Column);

        if (scored.Schema.GetColumnOrNull(fallback) is null && !string.IsNullOrEmpty(groupColumn))
            return (scored, groupColumn);
        return (scored, fallback);
    }

    /// <summary>
    /// Refuses rows whose query cannot be told. They all carry the missing key, so an evaluation reads them as one more query - or, when
    /// no id reads (the model's ids are numbers and the file writes <c>1,001</c> or <c>q7</c>), the whole file as a single one, whose
    /// NDCG at ten is near 1 for any model.
    /// </summary>
    /// <exception cref="UnusableColumnException">Some row has no query.</exception>
    public static void RefuseRowsWithoutQuery(IDataView scored, string keyColumn, string? groupColumn)
    {
        if (scored.Schema.GetColumnOrNull(keyColumn) is not { Type: KeyDataViewType { RawType: var raw } } key || raw != typeof(uint))
            return;

        long rows = 0, without = 0;
        using (var cursor = scored.GetRowCursor([key]))
        {
            var read = cursor.GetGetter<uint>(key);
            uint query = 0;
            while (cursor.MoveNext())
            {
                read(ref query);
                rows++;
                if (query == 0)
                    without++;
            }
        }
        if (without == 0)
            return;

        var name = groupColumn ?? keyColumn;
        var numbers = scored.Schema.GetColumnOrNull(name) is { Type: NumberDataViewType };
        throw new UnusableColumnException(
            $"{without} of {rows} rows have no query id in '{name}' that can be read, so which rows are ranked against each other is not known. "
            + (numbers
                ? "The model was trained on ids that are plain numbers: write them so (1001, not \"1,001\" or q1001), and leave out the rows that have none."
                : "Give each row its query's id, or leave out the rows without one."));
    }
}
