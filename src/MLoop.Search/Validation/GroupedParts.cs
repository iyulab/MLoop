using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Search.Validation;

/// <summary>
/// The split of rows that come in groups — the rows of one lot, machine or person: a group goes to one part whole. A split
/// by row leaves rows of one group on both sides, and a model that has learned a group's own fingerprint is scored on more rows of
/// the same group: the score is for a case that does not occur where the model meets new groups. The one rule every grouped split
/// follows — the held-out test rows, the folds of the search, the slices of a holdout — so that they cannot disagree.
/// </summary>
public static class GroupedParts
{
    /// <summary>The part of each row (an index into <paramref name="shares"/>); every part gets at least one group.</summary>
    /// <param name="labels">The rows' label keys; null when the label is not a class.</param>
    /// <param name="groups">The rows' group keys. An empty key belongs to no group: that row is one of its own.</param>
    /// <param name="shares">The share of the rows each part should have; they sum to 1.</param>
    /// <param name="seed">The order groups of one size are dealt in.</param>
    /// <remarks>
    /// Groups are dealt largest first, each to the part it leaves closest to its share of every class — classes count alike, so a
    /// rare one is spread as carefully as a common one. A hash of the group's value (ML.NET's sampling key) keeps groups whole too, but with a few
    /// dozen groups its parts are far from the shares asked for and a rare class may be missing from one.
    /// </remarks>
    public static int[] Assign(IReadOnlyList<string>? labels, IReadOnlyList<string> groups, IReadOnlyList<double> shares, int seed)
    {
        ArgumentNullException.ThrowIfNull(groups);
        ArgumentNullException.ThrowIfNull(shares);
        if (labels is not null && labels.Count != groups.Count)
            throw new ArgumentException("Every row needs a label key and a group key.", nameof(labels));
        if (shares.Any(s => !(s > 0)))
            throw new ArgumentException("Every part needs a share above 0.", nameof(shares));

        var groupOf = Index(groups, out var count);
        if (count < shares.Count)
            throw new ArgumentException($"{count} group(s) cannot fill {shares.Count} parts: a group goes to one part whole.", nameof(groups));

        // How many rows of each class each group has, sparsely: a group rarely holds every class.
        var classOf = labels is null ? new int[groups.Count] : Index(labels, out _, emptyIsOwn: false);
        var classTotals = new double[classOf.Length == 0 ? 0 : classOf.Max() + 1];
        var counts = Enumerable.Range(0, count).Select(_ => new Dictionary<int, int>()).ToArray();
        var sizes = new int[count];
        for (var row = 0; row < groupOf.Length; row++)
        {
            var group = groupOf[row];
            counts[group][classOf[row]] = counts[group].GetValueOrDefault(classOf[row]) + 1;
            classTotals[classOf[row]]++;
            sizes[group]++;
        }

        var order = Enumerable.Range(0, count).ToArray();
        new Random(seed).Shuffle(order);
        order = [.. order.OrderByDescending(g => sizes[g])];    // stable: groups of one size stay shuffled

        var partOfGroup = new int[count];
        var held = shares.Select(_ => new double[classTotals.Length]).ToArray();
        var groupsIn = new int[shares.Count];
        for (var i = 0; i < order.Length; i++)
        {
            var group = order[i];
            // The last groups fill the parts that have none.
            var empty = groupsIn.Count(n => n == 0);
            var part = Enumerable.Range(0, shares.Count)
                .Where(p => empty < order.Length - i || groupsIn[p] == 0)
                .MinBy(p => Cost(held[p], counts[group], classTotals, shares[p]));
            partOfGroup[group] = part;
            groupsIn[part]++;
            foreach (var (c, n) in counts[group])
                held[part][c] += n;
        }
        return [.. groupOf.Select(g => partOfGroup[g])];
    }

    /// <summary>How many groups <paramref name="groups"/> holds, each row without a key being one.</summary>
    public static int Count(IReadOnlyList<string> groups)
    {
        ArgumentNullException.ThrowIfNull(groups);
        Index(groups, out var count);
        return count;
    }

    /// <summary>The rows of <paramref name="data"/> whose part is <paramref name="part"/>, in their order.</summary>
    public static IDataView Rows(MLContext mlContext, IDataView data, IReadOnlyList<int> partOf, int part)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        var kept = mlContext.Data.FilterRowsByColumn(new HoldoutView(data, partOf, part), HoldoutView.ColumnName, 0.5, 1.5);
        return mlContext.Transforms.DropColumns(HoldoutView.ColumnName).Fit(kept).Transform(kept);
    }

    /// <summary>The group key of every row: the value of <paramref name="column"/> as text, empty when it is missing.</summary>
    public static string[] Keys(IDataView data, string column)
    {
        ArgumentNullException.ThrowIfNull(data);
        var found = data.Schema.GetColumnOrNull(column)
            ?? throw new ArgumentException($"The data has no column '{column}' to split by.", nameof(column));
        return found.Type switch
        {
            TextDataViewType => [.. data.GetColumn<ReadOnlyMemory<char>>(found).Select(v => v.ToString().Trim())],
            NumberDataViewType n when n == NumberDataViewType.Single => [.. data.GetColumn<float>(found).Select(v => float.IsNaN(v) ? "" : v.ToString("R", CultureInfo.InvariantCulture))],
            NumberDataViewType n when n == NumberDataViewType.Double => [.. data.GetColumn<double>(found).Select(v => double.IsNaN(v) ? "" : v.ToString("R", CultureInfo.InvariantCulture))],
            _ => FoldPlan.LabelKeys(data, column),
        };
    }

    // What putting the group in the part adds to Σ over classes of (share of the class held − share asked)² / share asked; the term that
    // is the same for every part is left out.
    private static double Cost(double[] held, Dictionary<int, int> group, double[] totals, double share)
        => group.Sum(g => g.Value * (2 * held[g.Key] + g.Value) / (totals[g.Key] * totals[g.Key])) / share;

    private static int[] Index(IReadOnlyList<string> keys, out int count, bool emptyIsOwn = true)
    {
        var seen = new Dictionary<string, int>(StringComparer.Ordinal);
        var next = 0;
        var index = new int[keys.Count];
        for (var i = 0; i < keys.Count; i++)
        {
            if (emptyIsOwn && keys[i].Length == 0)
                index[i] = next++;
            else if (seen.TryGetValue(keys[i], out var known))
                index[i] = known;
            else
                seen[keys[i]] = index[i] = next++;
        }
        count = next;
        return index;
    }
}
