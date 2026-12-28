using System.Globalization;
using MLoop.Core.Diagnostics;

namespace MLoop.Core.Tests.Diagnostics;

public sealed class NearRowsCheckTests : IDisposable
{
    private readonly string _file = Path.Combine(Path.GetTempPath(), "mloop-near-" + Guid.NewGuid().ToString("N") + ".csv");
    private readonly Random _rng = new(4);

    public void Dispose() => File.Delete(_file);

    private double Noise() => Math.Sqrt(-2 * Math.Log(1 - _rng.NextDouble())) * Math.Cos(2 * Math.PI * _rng.NextDouble());

    /// <summary>Things of four measurements each read several times; the label is one per thing, or drawn again for every reading.</summary>
    private void Write(int things, int readings, double spread, bool labelPerThing = true, bool number = false, string? extra = null)
    {
        var lines = new List<string>();
        string Label() => number ? (100 * _rng.NextDouble()).ToString("F3", CultureInfo.InvariantCulture) : _rng.Next(2) == 0 ? "yes" : "no";
        for (int t = 0; t < things; t++)
        {
            double[] center = [Noise(), Noise(), Noise(), Noise()];
            var label = Label();
            for (int r = 0; r < readings; r++)
                lines.Add(string.Join(',', center.Select(v => (v + (spread * Noise())).ToString("F5", CultureInfo.InvariantCulture)))
                    + $",note{(extra is null ? 0 : lines.Count)},{(labelPerThing ? label : Label())}");
        }
        File.WriteAllLines(_file, ["a,b,c,d,note,y", .. lines.OrderBy(_ => _rng.Next())]);
    }

    private NearRowsFinding? Find(string task = "binary-classification", params string[] skip) => NearRowsCheck.Find(_file, "y", task, skip);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReadingsOfThingsThatShareALabel_AreReported_WithTheirNumber(bool number)
    {
        Write(100, 6, 0.01, number: number);
        var found = Find(number ? "regression" : "binary-classification")!;

        Assert.Equal((6, 600L), (found.GroupSize, found.Rows));
        Assert.True(found.Share > 0.6, $"{found.Share}");
    }

    [Fact]
    public void TextThatDiffersOnEveryRow_DoesNotHideThem()
    {
        Write(100, 6, 0.01, extra: "row");
        Assert.NotNull(Find());
    }

    [Fact]
    public void ReadingsWithLabelsOfTheirOwn_AreNotReported()
    {
        Write(100, 6, 0.01, labelPerThing: false);
        Assert.Null(Find());
    }

    [Fact]
    public void OrdinaryRows_AreNotReported()
    {
        Write(600, 1, 0);
        Assert.Null(Find());
    }

    [Fact]
    public void EqualRows_AreNotNearOnes()
    {
        Write(100, 6, 0);
        Assert.Null(Find());
    }

    [Fact]
    public void ColumnsTheModelDoesNotRead_AreNotCompared()
    {
        Write(100, 6, 0.01);
        Assert.Null(Find("binary-classification", "a", "b", "c", "d"));
    }

    [Fact]
    public void TooFewRows_OrNoFile_IsNothingToSay()
    {
        Write(10, 6, 0.01);
        Assert.Null(Find());
        Assert.Null(NearRowsCheck.Find(_file + ".none", "y", "regression"));
    }
}
