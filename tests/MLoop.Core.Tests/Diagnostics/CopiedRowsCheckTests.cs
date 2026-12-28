using System.Globalization;
using System.Text;
using MLoop.Core.Diagnostics;

namespace MLoop.Core.Tests.Diagnostics;

/// <summary>
/// Rows that are copies of other rows: named when they are too many to be chance, and not when the table's few categories repeat by themselves.
/// </summary>
public sealed class CopiedRowsCheckTests : IDisposable
{
    private const string Binary = "binary-classification";
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mloop-copied-" + Guid.NewGuid().ToString("N"));

    public CopiedRowsCheckTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private string Write(string header, IEnumerable<string> rows)
    {
        var path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".csv");
        File.WriteAllText(path, header + "\n" + string.Join("\n", rows) + "\n", new UTF8Encoding(false));
        return path;
    }

    /// <summary>Rows of two measured features and a random label, the first <paramref name="copied"/> of them written <paramref name="times"/> times.</summary>
    private static List<string> Rows(int distinct, int copied, int times, int seed = 7)
    {
        var rng = new Random(seed);
        var rows = new List<string>();
        for (var i = 0; i < distinct; i++)
        {
            var row = string.Create(CultureInfo.InvariantCulture, $"{rng.NextDouble():F6},{rng.NextDouble():F6},{(rng.Next(2) == 0 ? "no" : "yes")}");
            for (var t = 0; t < (i < copied ? times : 1); t++) rows.Add(row);
        }
        return [.. rows.OrderBy(_ => rng.Next())];
    }

    [Fact]
    public void RowsWrittenFourTimes_AreAllCounted()
    {
        var found = CopiedRowsCheck.Find(Write("a,b,label", Rows(300, 300, 4)), "label", Binary);

        Assert.NotNull(found);
        Assert.Equal(1200, found.Copied);
        Assert.Equal(1200, found.Rows);
        Assert.True(found.ByChance < 0.001);
    }

    [Theory]
    [InlineData(20, false)]   // 40 of 420 rows: under a tenth
    [InlineData(60, true)]    // 120 of 460
    public void ATenthOfTheRows_IsWhereItIsSaid(int copied, bool said) =>
        Assert.Equal(said, CopiedRowsCheck.Find(Write("a,b,label", Rows(400, copied, 2)), "label", Binary) is not null);

    [Fact]
    public void ATableOfFewCategories_RepeatsByItself_AndIsNotReported()
    {
        var rng = new Random(3);
        var rows = Enumerable.Range(0, 2000).Select(_ => $"c{rng.Next(4)},d{rng.Next(3)},{(rng.Next(2) == 0 ? "no" : "yes")}");

        Assert.Null(CopiedRowsCheck.Find(Write("a,b,label", rows), "label", Binary));
    }

    [Fact]
    public void TheSameFeaturesWithAnotherLabel_AreNotCopies()
    {
        var rng = new Random(5);
        var rows = Enumerable.Range(0, 300).SelectMany(_ =>
        {
            var features = string.Create(CultureInfo.InvariantCulture, $"{rng.NextDouble():F6},{rng.NextDouble():F6}");
            return new[] { features + ",no", features + ",yes" };
        });

        Assert.Null(CopiedRowsCheck.Find(Write("a,b,label", rows), "label", Binary));
    }

    [Fact]
    public void AColumnTheModelDoesNotRead_DoesNotTellCopiesApart()
    {
        var path = Write("a,b,label,ticket", Rows(300, 300, 2).Select((r, i) => $"{r},t{i}"));

        Assert.Null(CopiedRowsCheck.Find(path, "label", Binary));
        Assert.Equal(600, CopiedRowsCheck.Find(path, "label", Binary, ["ticket"])!.Copied);
    }

    [Fact]
    public void CellsThatJoinToTheSameText_AreDifferentRows()
    {
        var rows = Enumerable.Range(0, 400).Select(i => i % 2 == 0 ? $"{i / 2 + 100}1,2,yes" : $"{i / 2 + 100},12,yes");

        Assert.Null(CopiedRowsCheck.Find(Write("a,b,label", rows), "label", Binary));
    }

    [Fact]
    public void ALongTableIsJudgedOnPartOfItsRows_AndTheShareStaysTrue()
    {
        // a quarter of 20,000 different rows written twice: 10,000 of 25,000 rows are copies
        var path = Write("a,b,label", Rows(20_000, 5_000, 2));

        var found = CopiedRowsCheck.Find(path, "label", Binary, skip: null, maxKeys: 5_000);

        Assert.NotNull(found);
        Assert.Equal(25_000, found.Rows);
        Assert.InRange(found.Share, 0.37, 0.43);
    }

    [Fact]
    public void NothingIsSaid_OfAShortTable_AnotherTask_OrAFileThatIsNotThere()
    {
        Assert.Null(CopiedRowsCheck.Find(Write("a,b,label", Rows(40, 40, 2)), "label", Binary));
        Assert.Null(CopiedRowsCheck.Find(Write("a,b,label", Rows(300, 300, 2)), "label", "clustering"));
        Assert.Null(CopiedRowsCheck.Find(Path.Combine(_dir, "none.csv"), "label", Binary));
    }
}
