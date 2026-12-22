using MLoop.Core.Monitoring;

namespace MLoop.Core.Tests.Monitoring;

/// <summary>
/// <see cref="UsualSwing"/> — a window of answers against a period taken as usual: a class that comes and goes from window to window is within the
/// period's swing though its PSI against training is large; classes that gave way to others are outside it.
/// </summary>
public sealed class UsualSwingTests
{
    private const int Classes = 200, Rows = 2_000;

    // Two hundred classes, of which class 7 takes a share that differs from window to window; `replaced` of the others answer as another class.
    private static List<string> Window(Random random, int replaced = 0)
    {
        var common = 0.09 + 0.07 * random.NextDouble();
        return [.. Enumerable.Range(0, Rows).Select(_ =>
        {
            var c = random.NextDouble() < common ? 7 : random.Next(Classes);
            return $"C{(c >= 10 && c < 10 + replaced ? c + 100 : c):000}";
        })];
    }

    [Fact]
    public void AClassThatComesAndGoes_IsWithinTheSwing_AndReplacedClassesAreOutsideIt()
    {
        var random = new Random(4);
        var usual = Enumerable.Range(0, 12).SelectMany(_ => Window(random)).ToList();

        var ordinary = Enumerable.Range(0, 40).Count(_ => UsualSwing.Read(usual, Window(random), numeric: false)!.Outside);
        var replaced = Enumerable.Range(0, 40).Count(_ => UsualSwing.Read(usual, Window(random, replaced: 20), numeric: false)!.Outside);

        Assert.InRange(ordinary, 0, 12);   // about one in thirteen; the forty share one period, so the count is wider than a binomial's
        Assert.Equal(40, replaced);
        var reading = UsualSwing.Read(usual, Window(random), numeric: false)!;
        Assert.Equal((12, 12 * Rows), (reading.Windows, reading.Rows));
        Assert.True(reading.UsualMedian <= reading.UsualLargest);
    }

    [Fact]
    public void ClassesThePeriodNeverSaw_AreCountedTogether()
    {
        var random = new Random(4);
        var usual = Enumerable.Range(0, 5).SelectMany(_ => Window(random)).ToList();
        var reading = UsualSwing.Read(usual, [.. Enumerable.Range(0, Rows).Select(i => i % 2 == 0 ? $"new-{i}" : "C007")], numeric: false)!;
        Assert.True(reading.Outside);
        Assert.Equal(UsualSwing.RareBin, reading.MostChangedBin);
        Assert.Equal(0.5, reading.CurrentShare, 6);
    }

    [Fact]
    public void ValuesAreReadByRange_AndAPeriodOfFewerThanFourWindowsIsNot()
    {
        var random = new Random(4);
        List<string> Values(double shift) => [.. Enumerable.Range(0, 500).Select(_ => (random.NextDouble() + shift).ToString("R", System.Globalization.CultureInfo.InvariantCulture))];
        var usual = Enumerable.Range(0, 8).SelectMany(_ => Values(0)).ToList();
        Assert.True(UsualSwing.Read(usual, Values(0.5), numeric: true)!.Outside);
        Assert.Null(UsualSwing.Read([.. usual.Take(1_999)], Values(0), numeric: true));
        Assert.Null(UsualSwing.Read(usual, [], numeric: true));
    }
}
