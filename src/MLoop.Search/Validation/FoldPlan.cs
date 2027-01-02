using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLoop.Search.Validation;

/// <summary>
/// Which rows of a training partition validate which fold: <see cref="Folds"/> folds averaged when the
/// partition is small, one holdout fold when it is large. A classification label is spread
/// over the folds in proportion — every fold sees every class it can — and the assignment depends on the
/// seed alone. Rows that come in groups are dealt by the group (<see cref="GroupedParts"/>): a fold is then scored on groups its model
/// has not seen. Rows that have a time are validated period by period, each by a model of the rows before it (<see cref="Forward"/>).
/// </summary>
public sealed class FoldPlan
{
    /// <summary>Rows from which a single holdout replaces the averaged folds.</summary>
    public const int HoldoutThreshold = 15_000;

    /// <summary>
    /// Folds averaged below <see cref="HoldoutThreshold"/>. Three, not the usual five: on sixteen public tables, ten split seeds
    /// and a 60 s budget, three folds ran about 1.5 times the trials and scored better on six tables and worse on none
    /// (five folds in a fold of 80 % of the rows, three in 67 %, so a trial costs about two thirds as much).
    /// </summary>
    public const int DefaultFolds = 3;

    /// <summary>The holdout's share at and above the threshold: one in ten rows.</summary>
    public const int HoldoutParts = 10;

    /// <summary>The fold of a row that is neither fitted on nor validated on in any part (<see cref="TimedParts.Overlapping"/>).</summary>
    public const int Unused = -1;

    /// <summary>The equal shares the rows are cut into by time; the latest <see cref="ForwardPeriods"/> of them are validated.</summary>
    private const int ForwardShares = 6;

    /// <summary>
    /// The periods a search in time order averages over. One cut is one draw: on 22 public tables with dates, answering rows later than all the search saw, three
    /// periods chose a better model than one cut on nine tables and a worse one on one, at two and a half times the rows fitted per trial.
    /// </summary>
    public const int ForwardPeriods = 3;

    private FoldPlan(int[] foldOf, int parts, IReadOnlyList<int> validated, int[]? holdoutSliceOf)
    {
        FoldOf = foldOf;
        Parts = parts;
        Validated = validated;
        HoldoutSliceOf = holdoutSliceOf;
    }

    /// <summary>
    /// For a holdout, the slice (0 to <see cref="Validator.HoldoutSlices"/> − 1) of each holdout row, the rows taken
    /// in their order in the partition — what the holdout's standard error is measured over. Dealt with the holdout
    /// itself, so a slice is a stratified random share of it whatever order the file is in. Null for k-fold.
    /// </summary>
    public IReadOnlyList<int>? HoldoutSliceOf { get; }

    /// <summary>The part each row (by position) belongs to.</summary>
    public IReadOnlyList<int> FoldOf { get; }

    /// <summary>How many parts the rows are split into.</summary>
    public int Parts { get; }

    /// <summary>The parts that are validated on — every part for k-fold, the first for a holdout.</summary>
    public IReadOnlyList<int> Validated { get; }

    /// <summary>The rows (by position) that are validated, in the order they are scored: each validated part's rows, part after part.</summary>
    public IReadOnlyList<int> ValidatedRows()
        => [.. Validated.SelectMany(part => Enumerable.Range(0, FoldOf.Count).Where(row => FoldOf[row] == part))];

    /// <summary>How many folds are averaged.</summary>
    public int Folds => Validated.Count;

    /// <summary>Whether this is a single holdout rather than averaged folds.</summary>
    public bool IsHoldout => !Forward && Parts != Validated.Count;

    /// <summary>
    /// Whether the parts are periods, part 0 the latest: a part is validated by a model fitted on the parts before it in time (the higher ones), and the rows after
    /// it are in neither.
    /// </summary>
    public bool Forward { get; private init; }

    /// <summary>What a fit on all the rows is expected to take, as a multiple of the average fit of a validated part: the rows there are over the rows such a fit learns.</summary>
    public double WholeFit => Forward
        ? (double)ForwardPeriods * FoldOf.Count / Validated.Sum(part => FoldOf.Count(fold => fold > part))
        : Parts / (double)Math.Max(Parts - 1, 1);

    /// <summary>
    /// The plan for <paramref name="data"/>: stratified by <paramref name="labelColumn"/> when
    /// <paramref name="stratify"/> (classification), shuffled otherwise (regression).
    /// </summary>
    public static FoldPlan For(IDataView data, string labelColumn, bool stratify, int seed, int folds = DefaultFolds)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (folds < 2)
            throw new ArgumentOutOfRangeException(nameof(folds), "At least two folds.");
        return ForKeys(LabelKeys(data, labelColumn), stratify, seed, folds);
    }

    /// <summary>The plan for rows whose label keys (<see cref="LabelKeys"/>) are already read — the same plan <see cref="For"/> makes from the data.</summary>
    /// <param name="keys">The rows' label keys.</param>
    /// <param name="stratify">Whether the keys are classes to spread over the folds.</param>
    /// <param name="seed">The seed of the assignment.</param>
    /// <param name="folds">The folds averaged below the holdout's threshold.</param>
    /// <param name="groups">The rows' group keys (<see cref="GroupedParts.Keys"/>), when no group may be on both sides of a fold.</param>
    /// <param name="times">The rows' places in time (<see cref="TimedParts.Read(IReadOnlyList{string})"/>), when the latest rows are to validate what the earlier ones trained.</param>
    /// <param name="labelTimes">With <paramref name="times"/>, in the same order: when each row's label is known; a row known in the validated period is fitted on in no part.</param>
    internal static FoldPlan ForKeys(IReadOnlyList<string> keys, bool stratify, int seed, int folds = DefaultFolds, IReadOnlyList<string>? groups = null,
        IReadOnlyList<int>? times = null, IReadOnlyList<int>? labelTimes = null)
    {
        if (folds < 2)
            throw new ArgumentOutOfRangeException(nameof(folds), "At least two folds.");
        if (times is not null)
            return ForTimes(keys, stratify, times, labelTimes, seed);
        if (groups is not null)
            return ForGroups(stratify ? keys : null, groups, seed, folds);
        var holdout = keys.Count >= HoldoutThreshold;
        var parts = holdout ? HoldoutParts : folds;
        var (foldOf, dealt) = Deal(keys, stratify, parts, seed);
        return new FoldPlan(foldOf, parts, holdout ? [0] : [.. Enumerable.Range(0, parts)], holdout ? Slices(foldOf, dealt) : null);
    }

    // Fewer folds than asked when there are fewer groups. A holdout's standard error is the spread over its slices, and a slice is groups
    // as well: a tenth of the groups must fill the slices, or the folds are averaged however many rows there are — forty lots
    // hold four in a tenth, and a score on four says little whatever number of rows they have.
    private static FoldPlan ForGroups(IReadOnlyList<string>? keys, IReadOnlyList<string> groups, int seed, int folds)
    {
        var count = GroupedParts.Count(groups);
        if (groups.Count >= HoldoutThreshold && count >= HoldoutParts * Validator.HoldoutSlices)
        {
            var holdoutOf = GroupedParts.Assign(keys, groups, Even(HoldoutParts), seed);
            var held = Enumerable.Range(0, groups.Count).Where(i => holdoutOf[i] == 0).ToArray();
            string[] heldGroups = [.. held.Select(i => groups[i])];
            if (GroupedParts.Count(heldGroups) >= Validator.HoldoutSlices)
                return new FoldPlan(holdoutOf, HoldoutParts, [0],
                    GroupedParts.Assign(keys is null ? null : [.. held.Select(i => keys[i])], heldGroups, Even(Validator.HoldoutSlices), seed));
        }
        if (count < 2)
            throw new ArgumentException("The training rows are of one group: there is no other to validate on.", nameof(groups));
        var parts = Math.Min(folds, count);
        return new FoldPlan(GroupedParts.Assign(keys, groups, Even(parts), seed), parts, [.. Enumerable.Range(0, parts)], null);
    }

    // Periods, each answered by a model of the rows before it, whatever the size of the table: folds dealt at random would train on rows after the ones they
    // are scored on. One cut where the times or the classes do not fill the periods, and where a row's label is known later than its time. The slices its
    // standard error is measured over are random shares of the held-out rows, as a holdout's are.
    // A row whose label is only known in the validated period is fitted on in neither part (Unused).
    private static FoldPlan ForTimes(IReadOnlyList<string> keys, bool stratify, IReadOnlyList<int> times, IReadOnlyList<int>? labelTimes, int seed)
    {
        if (labelTimes is null && Periods(keys, stratify, times) is { } periods)
            return new FoldPlan(periods, ForwardPeriods + 1, [.. Enumerable.Range(0, ForwardPeriods)], null) { Forward = true };
        var held = TimedParts.Latest(times, 1.0 / TimedParts.ValidationParts);
        var overlapping = labelTimes is null ? null : TimedParts.Overlapping(times, labelTimes, held);
        if (overlapping is not null && Enumerable.Range(0, held.Length).All(i => held[i] || overlapping[i]))
            throw new ArgumentException("Every row before the validated period has its label known within it: there is nothing to fit on.", nameof(labelTimes));
        var (sliceOf, _) = Deal([.. keys.Where((_, i) => held[i])], stratify, Validator.HoldoutSlices, seed);
        return new FoldPlan([.. held.Select((h, i) => h ? 0 : overlapping?[i] == true ? Unused : 1)], TimedParts.ValidationParts, [0], sliceOf);
    }

    // The period of each row: the latest sixths of the rows are 0, 1 and 2, and every row before them is 3. Null when a period would hold no time of its own or, of
    // classes, only one (no score that needs two could be taken), or when a few busy times leave the first model less than half the rows it should have.
    private static int[]? Periods(IReadOnlyList<string> keys, bool stratify, IReadOnlyList<int> times)
    {
        var periodOf = Enumerable.Repeat(ForwardPeriods, times.Count).ToArray();
        int[] left = [.. Enumerable.Range(0, times.Count)];
        for (var period = 0; period < ForwardPeriods; period++)
        {
            int[] order = [.. left.Select(i => times[i])];
            if (order.Distinct().Take(2).Count() < 2)
                return null;
            var held = TimedParts.Latest(order, 1.0 / (ForwardShares - period));
            int[] rows = [.. left.Where((_, at) => held[at])];
            if (OneClass(rows))
                return null;
            foreach (var row in rows)
                periodOf[row] = period;
            left = [.. left.Where((_, at) => !held[at])];
        }
        return OneClass(left) || 2 * ForwardShares * left.Length < (ForwardShares - ForwardPeriods) * times.Count ? null : periodOf;

        bool OneClass(int[] rows) => stratify && rows.Select(i => keys[i]).Distinct(StringComparer.Ordinal).Take(2).Count() < 2;
    }

    private static double[] Even(int parts) => [.. Enumerable.Repeat(1.0 / parts, parts)];

    // The holdout's rows in the order they were dealt — shuffled within each class, the classes one after another —
    // dealt round the slices as the rows were dealt round the parts, then read back in the partition's order. Cut
    // in the partition's order instead, a file sorted by its label gave slices of one class: the AUC of a slice was
    // undefined and the others' spread measured the sort (accuracy's standard error 0.02 on 17,000 rows, where the
    // binomial one is 0.0005).
    private static int[] Slices(int[] foldOf, int[] dealt)
    {
        var sliceOfRow = new Dictionary<int, int>();
        var next = 0;
        foreach (var row in dealt)
            if (foldOf[row] == 0)
                sliceOfRow[row] = next++ % Validator.HoldoutSlices;
        return [.. Enumerable.Range(0, foldOf.Length).Where(row => foldOf[row] == 0).Select(row => sliceOfRow[row])];
    }

    /// <summary>
    /// The assignment itself: each class's rows shuffled by <paramref name="seed"/> and dealt round
    /// the parts, the deal carried on from one class to the next so the parts stay even.
    /// </summary>
    internal static int[] Assign(IReadOnlyList<string> keys, bool stratify, int parts, int seed)
        => Deal(keys, stratify, parts, seed).FoldOf;

    // The assignment and the order the rows were dealt in.
    private static (int[] FoldOf, int[] Dealt) Deal(IReadOnlyList<string> keys, bool stratify, int parts, int seed)
    {
        var random = new Random(seed);
        var foldOf = new int[keys.Count];
        var order = new List<int>(keys.Count);
        var groups = stratify
            ? keys.Select((k, i) => (k, i)).GroupBy(x => x.k, StringComparer.Ordinal).OrderBy(g => g.Key, StringComparer.Ordinal)
                .Select(g => g.Select(x => x.i).ToArray())
            : [Enumerable.Range(0, keys.Count).ToArray()];
        var dealt = 0;
        foreach (var rows in groups)
        {
            for (var i = rows.Length - 1; i > 0; i--)
            {
                var j = random.Next(i + 1);
                (rows[i], rows[j]) = (rows[j], rows[i]);
            }
            foreach (var row in rows)
            {
                foldOf[row] = dealt++ % parts;
                order.Add(row);
            }
        }
        return (foldOf, [.. order]);
    }

    /// <summary>The label of every row as the text its class is told apart by.</summary>
    public static string[] LabelKeys(IDataView data, string labelColumn)
    {
        var column = data.Schema.GetColumnOrNull(labelColumn)
            ?? throw new ArgumentException($"The data has no label column '{labelColumn}'.", nameof(labelColumn));
        return column.Type switch
        {
            BooleanDataViewType => [.. data.GetColumn<bool>(column).Select(v => v ? "1" : "0")],
            TextDataViewType => [.. data.GetColumn<ReadOnlyMemory<char>>(column).Select(v => v.ToString())],
            KeyDataViewType => [.. data.GetColumn<uint>(column).Select(v => v.ToString(System.Globalization.CultureInfo.InvariantCulture))],
            NumberDataViewType n when n == NumberDataViewType.Single
                => [.. data.GetColumn<float>(column).Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture))],
            NumberDataViewType n when n == NumberDataViewType.Double
                => [.. data.GetColumn<double>(column).Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture))],
            _ => throw new NotSupportedException($"Label column '{labelColumn}' of type {column.Type} cannot be split into folds."),
        };
    }
}
