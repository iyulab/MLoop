using System.Globalization;
using MLoop.Core.Data;

namespace MLoop.Core.Tests.Data;

/// <summary>What the dates beside a series say about the order of its rows, and when they say nothing.</summary>
public sealed class SeriesOrderTests
{
    private static readonly DateTime Start = new(2024, 1, 1);   // a Monday

    private static string[] Days(int count, string format = "yyyy-MM-dd", double step = 1)
        => [.. Enumerable.Range(0, count).Select(i => Start.AddDays(i * step).ToString(format, CultureInfo.InvariantCulture))];

    private static void Fine(params string[] times)
    {
        var found = SeriesOrder.Of("day", times);
        Assert.Null(found.Problem);
        Assert.Empty(found.Doubts);
    }

    [Fact]
    public void RowsFromTheLatestToTheEarliest_AreRefused()
    {
        var found = SeriesOrder.Of("day", [.. Days(30).Reverse()]);

        Assert.Contains("from the latest to the earliest ('2024-01-30' to '2024-01-01' in 'day')", found.Problem);
        Assert.Contains("Sort the rows by 'day'", found.Mend);
    }

    [Fact]
    public void ARowThatGoesBack_IsNamed()
    {
        var days = Days(10);
        (days[3], days[4]) = (days[4], days[3]);

        Assert.Contains("data row 5 ('2024-01-04') is earlier than the row before it ('2024-01-05')", SeriesOrder.Of("day", days).Problem);
    }

    [Fact]
    public void SeveralSeriesOneAfterAnother_AreRefused()
        => Assert.Contains("keep one of them", SeriesOrder.Of("day", [.. Days(10), .. Days(10)]).Mend);

    [Fact]
    public void TimesThatRepeat_AreADoubt_AsAnotherColumnMayHoldTheHour()
    {
        var found = SeriesOrder.Of("day", [.. Days(5).SelectMany(d => Enumerable.Repeat(d, 24))]);

        Assert.Null(found.Problem);
        Assert.Contains("115 of 120 rows have the same 'day' as the row before (the first is data row 2, '2024-01-01')", Assert.Single(found.Doubts));
    }

    [Fact]
    public void DaysLeftOut_AreADoubt_ThatNamesTheFirst()
    {
        var found = SeriesOrder.Of("day", [.. Days(40).Where((_, i) => i % 10 != 5)]);

        Assert.Null(found.Problem);
        Assert.Contains("4 of 35 steps are longer than the usual 1 day (the first is from '2024-01-05' to '2024-01-07')", Assert.Single(found.Doubts));
    }

    [Fact]
    public void BusinessDaysMonthsAndYears_AreEvenlySpaced()
    {
        Fine([.. Days(60).Where(d => DateTime.Parse(d, CultureInfo.InvariantCulture).DayOfWeek is not (DayOfWeek.Saturday or DayOfWeek.Sunday))]);
        Fine([.. Days(60).Where(d => DateTime.Parse(d, CultureInfo.InvariantCulture).DayOfWeek is not DayOfWeek.Sunday)]);
        Fine([.. Enumerable.Range(0, 36).Select(i => Start.AddMonths(i).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture))]);
        Fine([.. Enumerable.Range(0, 12).Select(i => Start.AddYears(i).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture))]);
    }

    [Fact]
    public void AMonthLeftOut_IsADoubt()
        => Assert.Single(SeriesOrder.Of("day", [.. Enumerable.Range(0, 36).Where(i => i != 7).Select(i => Start.AddMonths(i).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture))]).Doubts);

    [Theory]
    [InlineData("dd/MM/yyyy", 1)]
    [InlineData("MM/dd/yyyy", 1)]
    [InlineData("dd.MM.yyyy HH:mm", 1)]
    [InlineData("dd/MM/yyyy", 31)]   // every day of the month could be a month at some rows
    public void DatesWithTheDayOrTheMonthFirst_AreReadTheWayThatIsInOrder(string format, double step)
        => Fine(Days(40, format, step));

    [Fact]
    public void ALocalClockSetBackAnHourOnceAYear_IsInOrder()
    {
        string[] times = ["2024-10-27 01:30", "2024-10-27 02:00", "2024-10-27 02:30", "2024-10-27 02:00", "2024-10-27 02:30", "2024-10-27 03:00"];
        Assert.Null(SeriesOrder.Of("day", times).Problem);
        Assert.NotNull(SeriesOrder.Of("day", [.. times, "2024-10-27 02:30"]).Problem);
    }

    [Fact]
    public void ATimeOfDayAloneOrACellThatIsNoDate_SaysNothing()
    {
        Fine("22:00:00", "23:00:00", "00:00:00", "01:00:00");
        Fine("2024-01-03", "2024-01-02", "unknown");
        Fine("2024-01-03", "", "2024-01-01");
    }

    [Fact]
    public void NumbersAreReadForTheirOrderOnly()
    {
        Fine("20240130", "20240131", "20240201");
        Assert.NotNull(SeriesOrder.Of("timestamp", ["1700000060", "1700000000"]).Problem);
    }

    [Fact]
    public void SeveralDateColumns_AreRefusedOnlyWhenTheRowsGoBackInEach()
    {
        var forward = Days(30);
        string[] backward = [.. Days(30).Reverse()];

        var refused = SeriesOrder.OfSeveral([("made", backward), ("due", backward)]);
        Assert.Contains("in 'made'", refused.Problem);
        Assert.Contains("('made' or 'due': the rows go back in each)", refused.Mend);

        var doubted = SeriesOrder.OfSeveral([("made", forward), ("due", backward)]);
        Assert.Null(doubted.Problem);
        Assert.Contains("go back in time in 'due', but not in 'made'", Assert.Single(doubted.Doubts));

        Assert.Equal(SeriesOrder.Finding.None, SeriesOrder.OfSeveral([("start", forward), ("end", forward)]));
        Assert.Equal(SeriesOrder.Finding.None, SeriesOrder.OfSeveral([("a", Days(1)), ("b", Days(1))]));
    }

    [Fact]
    public void AmongSeveralDateColumns_OneWithCellsThatAreNoDate_KeepsTheRowsFromBeingRefused()
    {
        string[] unread = [.. Days(29), "unknown"];
        var found = SeriesOrder.OfSeveral([("made", unread), ("due", [.. Days(30).Reverse()])]);

        Assert.Null(found.Problem);
        Assert.Contains("go back in time in 'due', and 'made' has cells that are no date", Assert.Single(found.Doubts));
    }

    [Fact]
    public void TheOneColumnInOrderAmongSeveral_IsReadForWhatIsLeftOut()
    {
        string[] times = [.. Days(40).Where((_, i) => i % 10 != 5)];
        var found = SeriesOrder.OfSeveral([("made", times), ("due", [.. times.Reverse()])]);

        Assert.Equal(2, found.Doubts.Count);
        Assert.Contains("steps are longer than the usual 1 day", found.Doubts[1]);
    }

    [Fact]
    public void AFile_IsReadByItsDateColumns()
    {
        var path = Path.Combine(Path.GetTempPath(), $"mloop-order-{Guid.NewGuid():N}.csv");
        try
        {
            void Write(string header, Func<string, int, string> row) => File.WriteAllLines(path, [header, .. Days(30).Reverse().Select(row)]);

            Write("day,y,note", (d, i) => $"{d},{i},a");
            Assert.NotNull(SeriesOrder.Read(path, "y").Problem);

            // a date that never changes tells no order: the other column is the one there is
            Write("day,y,exported", (d, i) => $"{d},{i},2024-02-01");
            Assert.Contains("Sort the rows by 'day'", SeriesOrder.Read(path, "y").Mend);

            Write("day,y,shipped", (d, i) => $"{d},{i},{DateTime.Parse(d, CultureInfo.InvariantCulture).AddDays(3):yyyy-MM-dd}");
            Assert.Contains("from the latest to the earliest", SeriesOrder.Read(path, "y").Problem);

            Write("y", (_, i) => $"{i}");
            Assert.Equal(SeriesOrder.Finding.None, SeriesOrder.Read(path, "y"));
        }
        finally { File.Delete(path); }
    }
}
