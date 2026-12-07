using MLoop.Ops.Services;

namespace MLoop.Ops.Tests;

/// <summary>
/// The weighted ADWIN2 against signals computed by an independent statement of the same algorithm (written for its measurement, which
/// keeps raw elements and recomputes every border's sums from them). The streams are drawn here with splitmix64 and built from
/// multiplications only, so both sides read the same bits; only the expected signals are written down.
/// </summary>
public class WeightedAdwinTests
{
    private const double Delta = 0.002;
    private const int Rows = 1800, Change = 900;

    // Stream index -> the (row, direction) of every element that signalled, as "row" + U or D.
    private static readonly Dictionary<int, string> Expected = new()
    {
        [0] = "948U,949U,954U,956U,959U,1003U,1080U", // 1800 elements
        [1] = "938U,939U,941U,955U,957U,960U,965U,1001U,1027U,1052U,1370U", // 1800 elements
        [2] = "945D,946D,949D,950D,966D,1010D", // 1800 elements
        [3] = "961D,962D,963D,966D,967D,979D,984D,1016D,1039D,1253D", // 1800 elements
        [4] = "950U,952U,954U,955U,956U,957U,961U,967U,992U,998U,1017U,1069U", // 1800 elements
        [5] = "957U,960U,961U,965U,969U,974U,978U,998U,1018U,1032U,1128U", // 1800 elements
        [6] = "982D,987D,991D,998D,1003D,1005D,1015D,1019D,1023D,1030D,1120D", // 1800 elements
        [7] = "968D,969D,972D,974D,976D,978D,985D,997D,1077D", // 1800 elements
        [8] = "966U,967U,974U,986U,1008U,1079U", // 1800 elements
        [9] = "953U,954U,956U,963U,980U,1273U", // 1800 elements
        [10] = "940D,941D,946D,955D,963D,972D,975D,995D,1076D", // 1800 elements
        [11] = "979D,982D,1000D,1039D,1048D,1121D", // 1800 elements
        [12] = "968U,969U,970U,971U,977U,985U,991U,1011U,1077U", // 1800 elements
        [13] = "948U,950U,952U,967U,974U,977U,979U,981U,1028U,1183U", // 1800 elements
        [14] = "1018D,1032D,1041D,1044D,1054D,1066D,1086D,1171D,1293D", // 1800 elements
        [15] = "979D,980D,982D,983D,1001D,1032D", // 1800 elements
        [16] = "981U,982U,987U,994U,1004U,1005U,1006U,1016U,1027U,1072U,1086U", // 1800 elements
        [17] = "959U,960U,973U,978U,1007U,1029U", // 1800 elements
        [18] = "982D,993D,994D,995D,999D,1028D,1066D,1255D", // 1800 elements
        [19] = "979D,980D,983D,989D,1009D,1058D,1436D", // 1800 elements
        [20] = "969U,970U,971U,972U,991U,998U,1033U,1141U,1540U", // 1800 elements
        [21] = "992U,993U,997U,1003U,1006U,1010U,1039U,1069U,1216U", // 1800 elements
        [22] = "986D,988D,1001D,1009D,1022D,1060D,1268D", // 1800 elements
        [23] = "990D,993D,999D,1022D,1036D,1056D,1368D", // 1800 elements
        [24] = "", // 2529 elements
        [25] = "1408U,1410U,1412U,1416U,1483U,2200U", // 3159 elements
    };

    public static TheoryData<int> Streams => [.. Enumerable.Range(0, Expected.Count)];

    [Theory]
    [MemberData(nameof(Streams))]
    public void Signals_on_the_rows_the_independent_statement_does(int index) =>
        Assert.Equal(Expected[index], Signals(Stream(index)));

    [Theory]
    [MemberData(nameof(Streams))]
    public void Scaling_every_weight_by_one_constant_changes_no_signal(int index)
    {
        var elements = Stream(index);
        foreach (var factor in new[] { 4.0, 0.25 })
            Assert.Equal(Expected[index], Signals([.. elements.Select(e => (e.X, e.W * factor))]));
    }

    [Fact]
    public void The_golden_streams_hold_both_directions_and_a_quiet_one()
    {
        // Two statements agreeing on silence prove nothing: the table must carry upward and downward signals, and a stream with none.
        var all = string.Join(",", Expected.Values);
        Assert.Contains("U", all, StringComparison.Ordinal);
        Assert.Contains("D", all, StringComparison.Ordinal);
        Assert.Contains(Expected.Values, v => v.Length == 0);
    }

    [Fact]
    public void Refuses_what_is_not_an_element()
    {
        var detector = new WeightedAdwin(Delta);
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Add(1.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Add(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Add(0.5, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.Add(0.5, double.PositiveInfinity));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WeightedAdwin(0));
    }

    private static string Signals(IReadOnlyList<(double X, double W)> elements)
    {
        var detector = new WeightedAdwin(Delta);
        var signals = new List<string>();
        for (var row = 0; row < elements.Count; row++)
        {
            if (detector.Add(elements[row].X, elements[row].W) is { } direction)
                signals.Add($"{row}{(direction == ChangeDirection.Up ? 'U' : 'D')}");
        }
        return string.Join(",", signals);
    }

    /// <summary>The index-th stream: weights (unit · two-level 1/4 · continuous 1..10) × values (0/1 · real) × direction (up · down) ×
    /// two seeds, then two informatively sampled 0/1 streams (weight 1 for a 1 and 4 for a 0, kept with probability 1/w), flat and stepping
    /// up at a third of the way.</summary>
    private static List<(double X, double W)> Stream(int index)
    {
        var rng = new SplitMix64((ulong)(1000 + index));
        var output = new List<(double X, double W)>();
        if (index < 24)
        {
            var weights = index / 8;
            var binary = index / 4 % 2 == 0;
            var up = index / 2 % 2 == 0;
            var (lo, hi) = binary ? (0.3, 0.7) : (0.4, 0.8);
            var (before, after) = up ? (lo, hi) : (hi, lo);
            for (var r = 0; r < Rows; r++)
            {
                var level = r < Change ? before : after;
                var u = rng.Uniform();
                var x = binary ? (u < level ? 1.0 : 0.0) : rng.Uniform() * level;
                var w = weights switch
                {
                    0 => 1.0,
                    1 => rng.Uniform() < 0.5 ? 1.0 : 4.0,
                    _ => 1.0 + 9.0 * rng.Uniform(),
                };
                output.Add((x, w));
            }
            return output;
        }

        var step = index == 25;
        for (var r = 0; r < 3 * Rows; r++)
        {
            var p = step && r >= 3 * Change ? 0.6 : 0.3;
            var x = rng.Uniform() < p ? 1.0 : 0.0;
            var w = x == 1.0 ? 1.0 : 4.0;
            if (rng.Uniform() * w < 1.0)
                output.Add((x, w));
        }
        return output;
    }

    private sealed class SplitMix64(ulong seed)
    {
        private ulong _state = seed;

        private ulong Next()
        {
            _state += 0x9E3779B97F4A7C15UL;
            var z = _state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        public double Uniform() => (Next() >> 11) * (1.0 / (1UL << 53));
    }
}
