using MLoop.Core.Data;
using MLoop.Core.Preprocessing;

namespace MLoop.Core.Tests.Preprocessing;

public sealed class DatePartsTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"mloop_dateparts_{Guid.NewGuid():N}.csv");

    public void Dispose() => File.Delete(_path);

    private IReadOnlyList<DatePartsPlan> Find(string csv, params string[] skip)
    {
        File.WriteAllText(_path, csv);
        return DateParts.Find(_path, skip);
    }

    private string[] Applied(IReadOnlyList<DatePartsPlan> plans)
    {
        var made = DateParts.Apply(_path, plans);
        try { return File.ReadAllLines(made); } finally { ScratchFiles.Release(made); }
    }

    [Fact]
    public void ThePartsOfADateThatDiffer_AreAddedToTheTable()
    {
        var plans = Find("x,sold,y\n1,2024-01-15,a\n2,2024-02-20,b\n3,,c\n");

        Assert.Equal(["sold_Month", "sold_Day", "sold_DayOfWeek", "sold_DayOfYear"], Assert.Single(plans).Parts);
        Assert.Equal(["x,sold,y,sold_Month,sold_Day,sold_DayOfWeek,sold_DayOfYear", "1,2024-01-15,a,1,15,1,15", "2,2024-02-20,b,2,20,2,51", "3,,c,,,,"], Applied(plans));
    }

    [Theory]
    [InlineData("2024-01-15 08:30:00", "2025-03-16 17:45:00", "Year,Month,Day,Hour,Minute,DayOfWeek,DayOfYear", null)]
    [InlineData("08:30:00", "17:45:00", "Hour,Minute", null)]
    [InlineData("25/07/2015", "26/07/2016", "Year,Day,DayOfWeek,DayOfYear", "d/M/yyyy")]
    [InlineData("25.07.2015 08:30", "26.07.2016 08:30", "Year,Day,DayOfWeek,DayOfYear", "d.M.yyyy H:m")]
    [InlineData("20150725T083000", "20160726T083000", "Year,Day,DayOfWeek,DayOfYear", "yyyyMMddTHHmmss")]
    public void ADate_IsReadAsItIsWritten(string first, string second, string parts, string? format)
    {
        var plan = Assert.Single(Find($"x,at\n1,{first}\n2,{second}\n"));

        Assert.Equal(parts.Split(',').Select(p => "at_" + p), plan.Parts);
        Assert.Equal(format, plan.Format);
        Assert.False(plan.EitherWay);
    }

    [Fact]
    public void ADateWithTheDayFirst_StaysAsItIsWritten()
    {
        var plans = Find("x,at\n1,25/07/2015\n2,26/08/2015\n");
        Assert.Equal(["x,at,at_Month,at_Day,at_DayOfWeek,at_DayOfYear", "1,25/07/2015,7,25,6,206", "2,26/08/2015,8,26,3,238"], Applied(plans));
    }

    [Fact]
    public void TheWholeColumnSaysWhetherTheDayIsFirst()
    {
        var early = string.Concat(Enumerable.Range(1, 12).Select(d => $"{d},{d:00}/02/2024\n"));

        Assert.True(Assert.Single(Find("x,at\n" + early)).EitherWay);
        var plan = Assert.Single(Find("x,at\n" + early + "13,13/02/2024\n"));
        Assert.Equal("d/M/yyyy", plan.Format);
        Assert.False(plan.EitherWay);
        Assert.DoesNotContain("at_Month", plan.Parts);
    }

    [Theory]
    [InlineData("x,at\n1,2024-01-15\n2,2024-01-15\n")]                       // one date: nothing to tell rows apart by
    [InlineData("x,timestamp\n1,1474765819\n2,1474765820\n")]                // a date by its name only
    [InlineData("x,at,at_Month\n1,2024-01-15,1\n2,2024-02-15,2\n")]          // its parts are there
    [InlineData("x,size\n1,6.3\n2,7.8\n")]
    public void AColumnThatIsNoDate_OrHasNothingToAdd_IsLeft(string csv) => Assert.Empty(Find(csv));

    [Fact]
    public void AColumnWithAnotherRole_IsLeft() => Assert.Empty(Find("x,at\n1,2024-01-15\n2,2024-02-15\n", "AT"));

    [Fact]
    public void RowsWrittenInChunks_AreAllThere()
    {
        var start = new DateTime(2020, 1, 1);
        var plans = Find("n,at\n" + string.Concat(Enumerable.Range(0, 45_000).Select(i => $"{i},{start.AddHours(i):yyyy-MM-dd HH:mm}\n")));
        var lines = Applied(plans);

        Assert.Equal(45_001, lines.Length);
        foreach (var i in new[] { 0, 19_998, 19_999, 20_000, 44_999 })
        {
            var at = start.AddHours(i);
            Assert.Equal($"{i},{at:yyyy-MM-dd HH:mm},{at.Year},{at.Month},{at.Day},{at.Hour},{(int)at.DayOfWeek},{at.DayOfYear}", lines[i + 1]);
        }
    }
}
