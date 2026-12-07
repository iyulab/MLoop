namespace MLoop.Ops.Services;

/// <summary>Which way the mean of a stream moved at a change: the newer stretch above the older, or below it.</summary>
public enum ChangeDirection
{
    Up,
    Down,
}

/// <summary>
/// ADWIN2 (Bifet and Gavaldà, «Learning from Time-Changing Data with Adaptive Windowing», SDM 2007, §3.2 and §4) over weighted elements:
/// a window of the most recent elements that drops its oldest part whenever two stretches of it differ by more than chance allows.
/// </summary>
/// <remarks>
/// <para>
/// An element is a value in [0, 1] with a weight above zero — a row reviewed with probability π counts 1/π. The mean of a stretch is its
/// <em>weighted</em> mean (Σw·x ÷ Σw, so it stays in [0, 1] and the paper's bound applies unchanged), its size for the bound is Kish's
/// effective size (Σw)² ÷ Σw², and the variance is the window's weighted variance. With every weight 1 this is the paper's ADWIN2: the
/// effective size is the row count and the means are the plain means. Scaling every weight by one constant changes nothing.
/// </para>
/// <para>
/// The window is an exponential histogram of buckets whose capacity (in rows) is a power of two; whenever there are more than
/// <see cref="BucketsPerCapacity"/> buckets of one capacity, the two oldest merge. After each element every bucket border is a candidate
/// cut, from the oldest; a border is tested when both sides hold at least <see cref="MinimumSide"/> rows and an effective size of at least as
/// much. With n rows in the window, δ′ = δ ÷ ln n and m = 1 ÷ (1/n₀ + 1/n₁), the two sides differ when their means are further apart than
/// ε = √((2/m)·σ²·ln(2/δ′)) + (2/(3m))·ln(2/δ′). While some border does, the oldest bucket is dropped and the test repeats.
/// </para>
/// </remarks>
public sealed class WeightedAdwin
{
    /// <summary>The paper's M: how many buckets of one capacity the window keeps before merging the two oldest (the paper's experiments use 5).</summary>
    public const int BucketsPerCapacity = 5;

    /// <summary>The fewest rows — and the smallest effective size — either side of a cut may have to be tested.</summary>
    public const int MinimumSide = 5;

    private readonly double _delta;
    private readonly List<Bucket> _buckets = []; // oldest first
    private long _rows;
    private double _weight, _sum, _squares, _weightSquares;

    /// <param name="delta">The confidence δ of the bound (the paper's experiments use 0.002).</param>
    public WeightedAdwin(double delta)
    {
        if (!(delta > 0 && delta < 1))
            throw new ArgumentOutOfRangeException(nameof(delta), delta, "δ is a probability between 0 and 1.");
        _delta = delta;
    }

    /// <summary>How many rows the window holds now.</summary>
    public long WindowRows => _rows;

    /// <summary>
    /// Reads one element and returns the direction of the first change found while reading it — the newer stretch's mean above the older
    /// one (<see cref="ChangeDirection.Up"/>) or below it — or null when the window did not shrink.
    /// </summary>
    /// <param name="value">The element, in [0, 1].</param>
    /// <param name="weight">Its weight, above zero and finite (a row of weight zero carries nothing and is not an element).</param>
    public ChangeDirection? Add(double value, double weight = 1.0)
    {
        if (!(value >= 0 && value <= 1))
            throw new ArgumentOutOfRangeException(nameof(value), value, "An element is a value in [0, 1].");
        if (!(weight > 0) || double.IsInfinity(weight))
            throw new ArgumentOutOfRangeException(nameof(weight), weight, "An element's weight is a finite number above zero.");

        _buckets.Add(new Bucket(1, weight, weight * value, weight * value * value, weight * weight));
        _rows++;
        _weight += weight;
        _sum += weight * value;
        _squares += weight * value * value;
        _weightSquares += weight * weight;
        Compress();

        ChangeDirection? first = null;
        while (FirstCut() is { } direction)
        {
            first ??= direction;
            DropOldest();
        }

        return first;
    }

    private void Compress()
    {
        for (long capacity = 1; ; capacity *= 2)
        {
            int first = -1, second = -1, count = 0;
            for (var i = 0; i < _buckets.Count; i++)
            {
                if (_buckets[i].Rows != capacity)
                    continue;
                count++;
                if (first < 0)
                    first = i;
                else if (second < 0)
                    second = i;
            }

            if (count <= BucketsPerCapacity)
                return;
            _buckets[first] = _buckets[first].Merge(_buckets[second]);
            _buckets.RemoveAt(second);
        }
    }

    private ChangeDirection? FirstCut()
    {
        var n = _rows;
        if (n < 2 * MinimumSide || _weight <= 0)
            return null;

        var mean = _sum / _weight;
        var variance = Math.Max(0.0, _squares / _weight - mean * mean);
        var logTerm = Math.Log(2 * Math.Log(n) / _delta);
        long rowsOlder = 0;
        double weightOlder = 0, sumOlder = 0, weightSquaresOlder = 0;
        for (var i = 0; i < _buckets.Count - 1; i++)
        {
            var bucket = _buckets[i];
            rowsOlder += bucket.Rows;
            weightOlder += bucket.Weight;
            sumOlder += bucket.Sum;
            weightSquaresOlder += bucket.WeightSquares;

            var weightNewer = _weight - weightOlder;
            var weightSquaresNewer = _weightSquares - weightSquaresOlder;
            if (rowsOlder < MinimumSide || n - rowsOlder < MinimumSide
                || weightOlder <= 0 || weightNewer <= 0 || weightSquaresOlder <= 0 || weightSquaresNewer <= 0)
                continue;

            var effectiveOlder = weightOlder * weightOlder / weightSquaresOlder;
            var effectiveNewer = weightNewer * weightNewer / weightSquaresNewer;
            if (effectiveOlder < MinimumSide || effectiveNewer < MinimumSide)
                continue;

            var older = sumOlder / weightOlder;
            var newer = (_sum - sumOlder) / weightNewer;
            var m = 1.0 / (1.0 / effectiveOlder + 1.0 / effectiveNewer);
            var epsilon = Math.Sqrt(2.0 / m * variance * logTerm) + 2.0 / (3.0 * m) * logTerm;
            if (Math.Abs(older - newer) > epsilon)
                return newer > older ? ChangeDirection.Up : ChangeDirection.Down;
        }

        return null;
    }

    private void DropOldest()
    {
        var oldest = _buckets[0];
        _buckets.RemoveAt(0);
        _rows -= oldest.Rows;
        _weight -= oldest.Weight;
        _sum -= oldest.Sum;
        _squares -= oldest.Squares;
        _weightSquares -= oldest.WeightSquares;
    }

    private readonly record struct Bucket(long Rows, double Weight, double Sum, double Squares, double WeightSquares)
    {
        public Bucket Merge(Bucket other) =>
            new(Rows + other.Rows, Weight + other.Weight, Sum + other.Sum, Squares + other.Squares, WeightSquares + other.WeightSquares);
    }
}
