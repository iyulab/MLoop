namespace MLoop.Core.Monitoring;

/// <summary>
/// How far a window's answers are from those of a period taken as usual, next to how far that period's own windows are from each other
/// (<see cref="UsualSwing"/>).
/// </summary>
/// <param name="Windows">How many windows of the current one's size the period was cut in.</param>
/// <param name="Rows">Answers of the period that were read.</param>
/// <param name="Distance">The PSI of the current window against the whole period.</param>
/// <param name="UsualMedian">The median PSI of the period's windows, each against the rest of the period.</param>
/// <param name="UsualLargest">The largest of them.</param>
/// <param name="Outside">
/// <paramref name="Distance"/> is over <paramref name="UsualLargest"/>. A window like the period's own reads so about one time in
/// <paramref name="Windows"/> + 1, whatever the distribution.
/// </param>
/// <param name="MostChangedBin">The class or range whose share moved most from the period to the window.</param>
/// <param name="UsualShare">Its share of the period's answers.</param>
/// <param name="CurrentShare">Its share of the window's.</param>
public sealed record UsualReading(
    int Windows, int Rows, double Distance, double UsualMedian, double UsualLargest, bool Outside,
    string MostChangedBin, double UsualShare, double CurrentShare);

/// <summary>
/// Reads a window of answers against a period the user calls usual. The PSI against the training rows says how far the answers have moved since
/// training, on a fixed scale; where a common class comes and goes from month to month it is large in every month, and says nothing about this one.
/// Here the period is the reference and its own month-to-month swing is the scale.
/// </summary>
/// <remarks>
/// Classes are compared by name, all of them, not the training profile's twenty: with hundreds of classes most of what changes is outside those
/// twenty. A class of which the window would hold fewer than <see cref="SmallestExpected"/> answers is counted with the other rare ones, and with
/// the classes the period never saw, in one bin — the PSI of a bin that expects one row or none is chance.
/// </remarks>
public static class UsualSwing
{
    /// <summary>The fewest windows a period has to hold: with four, one unchanged window in five still reads outside.</summary>
    public const int MinimumWindows = 4;

    /// <summary>A class expected fewer times than this in a window is counted with the other rare ones.</summary>
    public const double SmallestExpected = 5;

    /// <summary>The bin of the rare and the unseen classes.</summary>
    public const string RareBin = "(rare or new)";

    /// <summary>
    /// The reading of <paramref name="current"/> against <paramref name="usual"/>, the answers of the period as they were logged, oldest first, or
    /// <c>null</c> when the period holds fewer than <see cref="MinimumWindows"/> windows of its size. Answers over a whole number of windows are left
    /// out from the period's start.
    /// </summary>
    public static UsualReading? Read(IReadOnlyList<object?> usual, IReadOnlyList<object?> current, bool numeric)
    {
        ArgumentNullException.ThrowIfNull(usual);
        ArgumentNullException.ThrowIfNull(current);
        var size = current.Count;
        var windows = size == 0 ? 0 : usual.Count / size;
        if (windows < MinimumWindows)
            return null;
        var kept = usual.Skip(usual.Count - windows * size).Select(DriftMeasure.Text).ToList();

        var (names, binOf) = numeric ? Ranges(kept) : Classes(kept);
        double[] Count(IEnumerable<string?> values)
        {
            var counts = new double[names.Count];
            foreach (var value in values)
                counts[binOf(value)]++;
            return counts;
        }
        var perWindow = Enumerable.Range(0, windows).Select(w => Count(kept.Skip(w * size).Take(size))).ToList();
        var whole = new double[names.Count];
        foreach (var counts in perWindow)
            for (var i = 0; i < whole.Length; i++)
                whole[i] += counts[i];
        var now = Count(current.Select(DriftMeasure.Text));

        var swings = perWindow.Select(counts => Distance([.. whole.Zip(counts, (a, b) => a - b)], counts)).Order().ToList();
        var distance = Distance(whole, now);
        var median = (swings[(windows - 1) / 2] + swings[windows / 2]) / 2;
        var moved = Enumerable.Range(0, whole.Length).MaxBy(i => Math.Abs(now[i] / size - whole[i] / kept.Count));
        return new UsualReading(windows, kept.Count, distance, median, swings[^1], distance > swings[^1],
            names[moved], whole[moved] / kept.Count, now[moved] / size);
    }

    // PSI of a window's counts against the reference's, the bins the window would hold too few of pooled, half a row more in every bin.
    private static double Distance(double[] reference, double[] window)
    {
        double total = reference.Sum(), rows = window.Sum(), rareReference = 0, rareWindow = 0;
        var pairs = new List<(double Reference, double Window)>();
        for (var i = 0; i < reference.Length; i++)
        {
            if (reference[i] / total * rows >= SmallestExpected)
                pairs.Add((reference[i], window[i]));
            else
                (rareReference, rareWindow) = (rareReference + reference[i], rareWindow + window[i]);
        }
        pairs.Add((rareReference, rareWindow));
        var added = 0.5 * pairs.Count;
        return pairs.Sum(p =>
        {
            double e = (p.Reference + 0.5) / (total + added), a = (p.Window + 0.5) / (rows + added);
            return (a - e) * Math.Log(a / e);
        });
    }

    private static (IReadOnlyList<string> Names, Func<string?, int> BinOf) Classes(IReadOnlyList<string?> values)
    {
        static string Name(string? value) => string.IsNullOrWhiteSpace(value) ? "(missing)" : value.Trim();
        var names = values.Select(Name).Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.Ordinal).ToList();
        var index = names.Select((name, i) => (name, i)).ToDictionary(p => p.name, p => p.i, StringComparer.OrdinalIgnoreCase);
        names.Add(RareBin);
        return (names, value => index.GetValueOrDefault(Name(value), names.Count - 1));
    }

    private static (IReadOnlyList<string> Names, Func<string?, int> BinOf) Ranges(IReadOnlyList<string?> values)
    {
        var profile = FeatureProfile.Numeric(DriftProfile.PredictionColumn, values);
        return ([.. Enumerable.Range(0, profile.BinCount).Select(bin => DriftMeasure.BinName(profile, bin))], profile.BinOf);
    }
}
