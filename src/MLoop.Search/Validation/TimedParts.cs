using System.Globalization;

namespace MLoop.Search.Validation;

/// <summary>
/// The split of rows that have a time: the latest are held out, and every row of one time goes to the same side. A split by row leaves the
/// rows just before and just after a held-out one in training, and a model that has seen both sides of a moment is scored on filling it in
/// — not on a period it has not seen, which is what it will be asked about. The one rule the held-out test rows and the search's
/// validation follow, so that they cannot disagree.
/// </summary>
public static class TimedParts
{
    /// <summary>The share of the training rows, the latest of them, the search validates its trials on: one in this many.</summary>
    public const int ValidationParts = 5;

    /// <summary>The times of the rows as their place in the order (0 the earliest, equal times alike), or why a cell has none.</summary>
    /// <param name="Order">Each row's place; null when <paramref name="Problem"/> is given.</param>
    /// <param name="Distinct">How many different times there are.</param>
    /// <param name="Problem">The row (from 1) and the cell that is no time, or an empty cell.</param>
    public readonly record struct Times(int[]? Order, int Distinct, (int Row, string Cell)? Problem);

    /// <summary>
    /// Reads a column as times: as numbers when every cell is a number (a year, a step, a Unix time), as dates when every one is a date.
    /// Text of any other kind has an order too, the alphabet's, which puts "10/2024" before "9/2024" — so it is a problem, not an order.
    /// </summary>
    /// <summary>
    /// The places of the rows' times and of the times their labels are known (<see cref="SearchRequest.LabelTime"/>) in one order, or why a cell
    /// has none: a row's label time is compared with other rows' times, so the two columns are read as one.
    /// </summary>
    public static (int[]? Times, int[]? LabelTimes, (int Row, string Cell)? Problem) Read(IReadOnlyList<string> times, IReadOnlyList<string> labelTimes)
    {
        ArgumentNullException.ThrowIfNull(times);
        ArgumentNullException.ThrowIfNull(labelTimes);
        if (labelTimes.Count != times.Count)
            throw new ArgumentException("A label time for every row.", nameof(labelTimes));
        var read = Read([.. times, .. labelTimes]);
        if (read.Problem is { } problem)
            return (null, null, problem.Row > times.Count ? (problem.Row - times.Count, problem.Cell) : problem);
        return (read.Order![..times.Count], read.Order![times.Count..], null);
    }

    /// <summary>
    /// The rows before the cut whose label is only known at or after it — the first time of the <paramref name="held"/> rows. Fitted on, they
    /// would learn what happens in the held-out period: a row that forecasts fourteen days ahead from a day before the cut answers with a day after it.
    /// </summary>
    public static bool[] Overlapping(IReadOnlyList<int> times, IReadOnlyList<int> labelTimes, IReadOnlyList<bool> held)
    {
        ArgumentNullException.ThrowIfNull(times);
        ArgumentNullException.ThrowIfNull(labelTimes);
        ArgumentNullException.ThrowIfNull(held);
        var cut = Enumerable.Range(0, times.Count).Where(i => held[i]).Select(i => times[i]).DefaultIfEmpty(int.MaxValue).Min();
        return [.. Enumerable.Range(0, times.Count).Select(i => !held[i] && labelTimes[i] >= cut)];
    }

    public static Times Read(IReadOnlyList<string> cells)
    {
        ArgumentNullException.ThrowIfNull(cells);
        var numbers = new double[cells.Count];
        var dates = new long[cells.Count];
        var (asNumbers, asDates) = (true, true);
        for (var i = 0; i < cells.Count && (asNumbers || asDates); i++)
        {
            asNumbers = asNumbers && double.TryParse(cells[i], NumberStyles.Float, CultureInfo.InvariantCulture, out numbers[i]) && double.IsFinite(numbers[i]);
            var date = default(DateTime);
            asDates = asDates && DateTime.TryParse(cells[i], CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out date);
            dates[i] = date.Ticks;
            if (!asNumbers && !asDates)
                return new Times(null, 0, (i + 1, cells[i]));
        }
        return asNumbers ? Ranked(numbers) : Ranked(dates);
    }

    /// <summary>
    /// Whether each row is held out: the latest times, as many of them as bring the rows closest to <paramref name="share"/>, and at least
    /// one. At least <paramref name="earlier"/> times are left before them.
    /// </summary>
    public static bool[] Latest(IReadOnlyList<int> order, double share, int earlier = 1)
    {
        ArgumentNullException.ThrowIfNull(order);
        if (!(share > 0 && share < 1))
            throw new ArgumentOutOfRangeException(nameof(share), "A share between 0 and 1 (exclusive).");
        var rowsAt = new int[order.Count == 0 ? 0 : order.Max() + 1];
        foreach (var at in order)
            rowsAt[at]++;
        var times = Enumerable.Range(0, rowsAt.Length).Where(t => rowsAt[t] > 0).ToArray();    // a sample of the rows may miss some
        if (times.Length <= earlier)
            throw new ArgumentException($"{times.Length} different time(s) cannot be split with {earlier} left before the cut.", nameof(order));
        var asked = share * order.Count;
        var (cut, held, off) = (times[^1], 0, double.PositiveInfinity);
        for (var i = times.Length - 1; i >= earlier; i--)
        {
            held += rowsAt[times[i]];
            if (Math.Abs(held - asked) >= off)
                break;
            (cut, off) = (times[i], Math.Abs(held - asked));
        }
        return [.. order.Select(at => at >= cut)];
    }

    private static Times Ranked<T>(T[] values) where T : notnull
    {
        var place = values.Distinct().Order().Select((v, i) => (v, i)).ToDictionary(x => x.v, x => x.i);
        return new Times([.. values.Select(v => place[v])], place.Count, null);
    }
}

/// <summary>
/// What keeps rows of one training partition together or apart when they are split: their groups, their times, or neither. Carried with the
/// rows when a search runs on a sample of them, so that the folds follow one rule wherever they are made.
/// </summary>
internal sealed record RowTies(IReadOnlyList<string>? Groups, IReadOnlyList<int>? Times, IReadOnlyList<int>? LabelTimes = null)
{
    /// <summary>Only these rows' ties.</summary>
    public RowTies Kept(IReadOnlyList<bool> keep) => new(
        Groups is null ? null : [.. Groups.Where((_, i) => keep[i])],
        Times is null ? null : [.. Times.Where((_, i) => keep[i])],
        LabelTimes is null ? null : [.. LabelTimes.Where((_, i) => keep[i])]);

    /// <summary>The folds of the rows whose label keys are <paramref name="keys"/>.</summary>
    public FoldPlan Plan(IReadOnlyList<string> keys, bool stratify, int seed) => FoldPlan.ForKeys(keys, stratify, seed, groups: Groups, times: Times, labelTimes: LabelTimes);

    /// <summary>
    /// Whether a trial fits the same share of the rows however many there are — averaged folds of few groups, or the one cut in time —
    /// so that its cost on all the rows is the sample's in proportion (<see cref="SearchSample.RowsToSearch"/>).
    /// </summary>
    public bool SameShapeAtAnySize(IReadOnlyList<string> keys, bool stratify, int seed)
        => Times is not null || (Groups is not null && !Plan(keys, stratify, seed).IsHoldout);
}
