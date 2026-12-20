using Microsoft.ML;
using MLoop.Search.Validation;

namespace MLoop.Core.Data;

/// <summary>
/// The train/test split of a task whose rows belong to a group that is judged whole: a ranking's query. Rows of one
/// query go to one side, as the ranking benchmarks' folds do — a split by row puts some documents of a query in training
/// and the rest in the test, and a model that has seen a query's other documents (its query-level features, how its
/// labels run) is scored better on the held-out ones than on a query it has never met. The ranking metric the run
/// reports is then a score for a case that does not occur: ranking new queries. A table whose rows come in lots, machines or people
/// (<see cref="Models.TrainingConfig.SplitGroup"/>) is split the same way, by <see cref="Dealt"/>.
/// </summary>
public static class GroupedSplit
{
    /// <summary>The seed every split of this product uses, so a project trains on the same partitions each time.</summary>
    public const int Seed = 42;

    /// <summary>Whether a single-file run of <paramref name="task"/> is split by <paramref name="groupColumn"/> in <paramref name="data"/>.</summary>
    public static bool Applies(string? task, string? groupColumn, IDataView data) =>
        Models.TaskTypes.Canonical(task ?? "") == "ranking"
        && !string.IsNullOrWhiteSpace(groupColumn)
        && data.Schema.GetColumnOrNull(groupColumn) is not null;

    /// <summary>
    /// Splits <paramref name="data"/> so that no value of <paramref name="groupColumn"/> is on both sides.
    /// A fraction of 0 gives the whole data to both sides, as <c>IDataProvider.SplitData</c> does. The group is placed by a
    /// hash of its value and <paramref name="seed"/>: a second split of one of the sides must use another seed, or it hashes
    /// the same values to the same places and gives all of them to the side they were already on.
    /// </summary>
    public static (IDataView Train, IDataView Test) Of(MLContext ml, IDataView data, string groupColumn, double testFraction, int seed = Seed)
    {
        if (testFraction <= 0)
            return (data, data);
        if (testFraction >= 1)
            throw new ArgumentException("testFraction must be between 0 and 1 (exclusive).", nameof(testFraction));

        var split = ml.Data.TrainTestSplit(data, testFraction: testFraction, samplingKeyColumnName: groupColumn, seed: seed);
        return (split.TrainSet, split.TestSet);
    }

    /// <summary>The fewest groups a table can be split by: one held out, and two for the search to validate one on the other.</summary>
    public const int FewestGroups = 3;

    /// <summary>Held out, fewer groups than this make a score that another draw of groups could move a lot: the run says so.</summary>
    public const int FewTestGroups = 10;

    /// <summary>
    /// Splits <paramref name="data"/> so that no value of <paramref name="groupColumn"/> is on both sides, each side with its share of the
    /// rows — and, with a <paramref name="classColumn"/>, of every class (<see cref="GroupedParts.Assign"/>). A row with no group is one of its own.
    /// </summary>
    public static (IDataView Train, IDataView Test) Dealt(
        MLContext ml, IDataView data, string groupColumn, string? classColumn, double testFraction, int seed = Seed)
    {
        ArgumentNullException.ThrowIfNull(ml);
        if (testFraction <= 0)
            return (data, data);
        var parts = GroupedParts.Assign(
            classColumn is null ? null : FoldPlan.LabelKeys(data, classColumn), GroupedParts.Keys(data, groupColumn), [1 - testFraction, testFraction], seed);
        return (GroupedParts.Rows(ml, data, parts, 0), GroupedParts.Rows(ml, data, parts, 1));
    }

    /// <summary>
    /// Why rows of these <paramref name="groups"/> cannot be split by <paramref name="groupColumn"/>, or <c>null</c>: too few groups, or a
    /// class of a two-class label found in too few of them — one side would hold no row of it, and no score that needs both classes could be taken.
    /// </summary>
    public static string? Refusal(string groupColumn, IReadOnlyList<string> groups, IReadOnlyList<string>? classes)
    {
        var count = GroupedParts.Count(groups);
        if (count < FewestGroups)
            return $"The rows cannot be split by '{groupColumn}': it has {count} value(s), and at least {FewestGroups} are needed — one to test on and two to train and validate on.";
        if (classes is null || classes.Distinct(StringComparer.Ordinal).Take(3).Count() != 2)
            return null;
        foreach (var rows in classes.Select((value, row) => (value, row)).GroupBy(x => x.value, StringComparer.Ordinal))
        {
            var holding = GroupedParts.Count([.. rows.Select(x => groups[x.row])]);
            if (holding < FewestGroups)
                return $"The rows cannot be split by '{groupColumn}': every '{rows.Key}' row is in {holding} of its {count} values, and at least {FewestGroups} are needed for both the training and the test rows to hold that class.";
        }
        return null;
    }
}
