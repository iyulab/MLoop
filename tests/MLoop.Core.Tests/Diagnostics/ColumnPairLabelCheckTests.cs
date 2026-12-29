using System.Globalization;
using MLoop.Core.Diagnostics;

namespace MLoop.Core.Tests.Diagnostics;

public sealed class ColumnPairLabelCheckTests : IDisposable
{
    private readonly string _file = Path.Combine(Path.GetTempPath(), "mloop-pair-" + Guid.NewGuid().ToString("N") + ".csv");

    public void Dispose() => File.Delete(_file);

    private ColumnPairFinding? Find(string task, Func<double, double, double, string> label, int rows = 1500, params string[] skip)
    {
        var rng = new Random(3);
        double Noise() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
        var lines = new List<string> { "a,first,second,kind,y" };
        for (int i = 0; i < rows; i++)
        {
            double a = Noise(), first = 50 + (15 * Noise()), second = 50 + (15 * Noise());
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{a:F4},{first:F4},{second:F4},{"pqr"[i % 3]},{label(a, first, second)}"));
        }
        File.WriteAllLines(_file, lines);
        return ColumnPairLabelCheck.Find(_file, "y", task, skip);
    }

    private static string N(double v) => v.ToString("F4", CultureInfo.InvariantCulture);

    [Fact]
    public void AClassThatIsTheSignOfADifference_NamesThePair()
    {
        var found = Find("binary-classification", (_, f, s) => f > s ? "yes" : "no")!;

        Assert.Equal(("first", "second"), (found.First, found.Second));
        Assert.True(found.Score > 0.9, $"{found.Score}");
        Assert.True(found.Alone < 0.85, $"{found.Alone}");
    }

    [Theory]
    [InlineData('*')]
    [InlineData('+')]
    [InlineData('-')]
    [InlineData('/')]
    public void ANumberComputedFromTwoColumns_NamesThePairAndTheOperation(char operation)
    {
        var found = Find("regression", (_, f, s) => N(operation switch { '*' => f * s, '+' => f + s, '-' => f - s, _ => f / s }))!;

        Assert.Equal(("first", "second", operation), (found.First, found.Second, found.Operation));
        Assert.True(found.Score > 0.99, $"{found.Score}");
    }

    [Fact]
    public void AStrongColumnBesideAnyOther_IsNotAPair()
        => Assert.Null(Find("binary-classification", (a, _, _) => a > 0 ? "yes" : "no"));

    [Fact]
    public void AnUnrelatedLabel_IsNotReported()
    {
        var rng = new Random(9);
        Assert.Null(Find("binary-classification", (_, _, _) => rng.Next(2) == 0 ? "yes" : "no"));
        Assert.Null(Find("regression", (_, _, _) => N(rng.NextDouble())));
    }

    [Fact]
    public void AColumnThatIsNotAFeature_IsNotPaired()
        => Assert.Null(Find("binary-classification", (_, f, s) => f > s ? "yes" : "no", 1500, "second"));

    [Fact]
    public void AFileSortedByItsLabel_IsReadTheSame()
    {
        Assert.NotNull(Find("binary-classification", (_, f, s) => f > s ? "yes" : "no", 4000));
        var lines = File.ReadAllLines(_file);
        File.WriteAllLines(_file, [lines[0], .. lines.Skip(1).OrderBy(l => l.Split(',')[4], StringComparer.Ordinal)]);
        Assert.NotNull(ColumnPairLabelCheck.Find(_file, "y", "binary-classification"));
    }

    [Fact]
    public void TooFewRows_OrNoFile_IsNothingToSay()
    {
        Assert.Null(Find("binary-classification", (_, f, s) => f > s ? "yes" : "no", 60));
        Assert.Null(ColumnPairLabelCheck.Find(_file + ".none", "y", "binary-classification"));
    }
}
