using Microsoft.ML;
using MLoop.Search.Validation;

namespace MLoop.Core.Data;

/// <summary>
/// The train/test split of a table whose rows have a time (<see cref="Models.TrainingConfig.SplitTime"/>): the latest times are tested on, so
/// the reported score is for a period after the ones trained on. The search validates its trials the same way (<see cref="TimedParts"/>).
/// </summary>
public static class TimedSplit
{
    /// <summary>The fewest different times a table can be split by: one tested on, one the search validates on and one it trains on.</summary>
    public const int FewestTimes = 3;

    /// <summary>Tested on fewer different times than this, the score is of those moments: the run says so.</summary>
    public const int FewTestTimes = 3;

    /// <summary>Splits <paramref name="data"/> at a time. A fraction of 0 gives the whole data to both sides, as <c>IDataProvider.SplitData</c> does.</summary>
    /// <param name="ml">The context the parts are filtered in.</param>
    /// <param name="data">The rows.</param>
    /// <param name="timeColumn">When each row is from.</param>
    /// <param name="testFraction">The share of the rows, the latest, tested on.</param>
    /// <param name="labelTimeColumn">When each row's label is known (<see cref="Models.TrainingConfig.LabelTime"/>): a row before the cut whose label is known after it is in neither part.</param>
    public static (IDataView Train, IDataView Test) Of(MLContext ml, IDataView data, string timeColumn, double testFraction, string? labelTimeColumn = null)
    {
        ArgumentNullException.ThrowIfNull(ml);
        if (testFraction <= 0)
            return (data, data);
        var parts = Parts(GroupedParts.Keys(data, timeColumn), testFraction, labelTimeColumn is null ? null : GroupedParts.Keys(data, labelTimeColumn));
        return (GroupedParts.Rows(ml, data, parts, 0), GroupedParts.Rows(ml, data, parts, 1));
    }

    /// <summary>The side of each row: 0 trained on, 1 tested on, -1 neither — before the cut, with its label known after it (<paramref name="labelTimes"/>).</summary>
    /// <exception cref="InvalidOperationException">A cell is no time (<see cref="Refusal"/> says it before a run).</exception>
    public static int[] Parts(IReadOnlyList<string> times, double testFraction, IReadOnlyList<string>? labelTimes = null)
    {
        if (labelTimes is null)
        {
            var order = TimedParts.Read(times).Order ?? throw new InvalidOperationException("The split time column holds a cell that is no time.");
            return [.. TimedParts.Latest(order, testFraction, earlier: FewestTimes - 1).Select(test => test ? 1 : 0)];
        }
        var (rowTimes, known, problem) = TimedParts.Read(times, labelTimes);
        if (problem is not null)
            throw new InvalidOperationException($"Row {problem.Value.Row} holds '{problem.Value.Cell}' as a time or a label time, which is no time like the others.");
        var tested = TimedParts.Latest(rowTimes!, testFraction, earlier: FewestTimes - 1);
        var overlapping = TimedParts.Overlapping(rowTimes!, known!, tested);
        return [.. tested.Select((test, i) => test ? 1 : overlapping[i] ? -1 : 0)];
    }

    /// <summary>
    /// Why rows of these <paramref name="times"/> cannot be split by <paramref name="timeColumn"/>, or <c>null</c>: a cell that is no time, too
    /// few times, or a two-class label with a period — trained on, validated on or tested on — that holds one class, where no score that
    /// needs both could be taken.
    /// </summary>
    public static string? Refusal(string timeColumn, IReadOnlyList<string> times, IReadOnlyList<string>? classes, double testFraction)
    {
        var read = TimedParts.Read(times);
        if (read.Problem is { } problem)
            return $"The rows cannot be split by the time in '{timeColumn}': row {problem.Row} "
                + (problem.Cell.Length == 0 ? "has none" : $"holds '{problem.Cell}', which is neither a number nor a date like the others")
                + ". Every row needs a time: all numbers (a year, a step), or all dates (2024-01-15, 2024-01-15 09:30).";
        if (read.Distinct < FewestTimes)
            return $"The rows cannot be split by the time in '{timeColumn}': it has {read.Distinct} different time(s), and at least {FewestTimes} are needed — one to test on, one to choose the model on and one to train on.";
        if (classes is null || classes.Distinct(StringComparer.Ordinal).Take(3).Count() != 2)
            return null;

        var order = read.Order!;
        int[] trained = [.. Enumerable.Range(0, order.Length)];
        if (testFraction > 0)
        {
            var test = TimedParts.Latest(order, testFraction, earlier: FewestTimes - 1);
            if (OneClass(trained.Where(i => test[i])) is { } only)
                return Lacks("tested on", trained.Where(i => test[i]), only);
            trained = [.. trained.Where(i => !test[i])];
        }
        var held = TimedParts.Latest([.. trained.Select(i => order[i])], 1.0 / TimedParts.ValidationParts);
        foreach (var (rows, use) in new[] { (trained.Where((_, at) => held[at]), "the model is chosen on"), (trained.Where((_, at) => !held[at]), "trained on") })
            if (OneClass(rows) is { } only)
                return Lacks(use, rows, only);
        return null;

        string? OneClass(IEnumerable<int> rows) => rows.Select(i => classes[i]).Distinct(StringComparer.Ordinal).Take(2).ToArray() is [var one] ? one : null;

        string Lacks(string use, IEnumerable<int> rows, string only)
        {
            var (from, to) = Span(times, order, rows);
            return $"The rows cannot be split by the time in '{timeColumn}': every row of the period {use} ({from} to {to}) is '{only}', and a score needs both classes. Give it rows of a longer period, or change the share tested on (--test-split).";
        }
    }

    /// <summary>The first and the last time of <paramref name="rows"/>, as their cells are written.</summary>
    internal static (string From, string To) Span(IReadOnlyList<string> times, IReadOnlyList<int> order, IEnumerable<int> rows)
    {
        var all = rows.ToList();
        return (times[all.MinBy(i => order[i])], times[all.MaxBy(i => order[i])]);
    }

    /// <summary>The last of <paramref name="times"/>, as its cell is written.</summary>
    internal static string Latest(IReadOnlyList<string> times)
        => Span(times, TimedParts.Read(times).Order ?? throw new ArgumentException("A cell is no time.", nameof(times)), Enumerable.Range(0, times.Count)).To;

    /// <summary>The periods two sides cover.</summary>
    public static Models.TestPeriod Describe(string timeColumn, IReadOnlyList<string> train, IReadOnlyList<string> test)
    {
        string[] all = [.. train, .. test];
        var order = TimedParts.Read(all).Order ?? throw new InvalidOperationException($"The split time column '{timeColumn}' holds a cell that is no time.");
        var (trainFrom, trainTo) = Span(all, order, Enumerable.Range(0, train.Count));
        var (testFrom, testTo) = Span(all, order, Enumerable.Range(train.Count, test.Count));
        return new Models.TestPeriod(timeColumn, trainFrom, trainTo, testFrom, testTo,
            Enumerable.Range(train.Count, test.Count).Select(i => order[i]).Distinct().Count());
    }
}
