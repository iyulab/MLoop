using MLoop.Core.Data;

namespace MLoop.Core.Tests.Data;

/// <summary>
/// <see cref="TimedSplit.Parts"/> with label times: a row before the cut whose label is only known after it is neither trained nor tested on.
/// </summary>
public sealed class TimedSplitLabelTimeTests
{
    private static string Day(int d) => new DateTime(2024, 1, 1).AddDays(d).ToString("yyyy-MM-dd");

    [Fact]
    public void RowsAnsweringInsideTheTestedPeriod_AreInNeitherPart()
    {
        // A row of day t answers for day t + 3: the last fifth (days 40 to 49) is tested on, and days 37 to 39 answer within it.
        string[] times = [.. Enumerable.Range(0, 50).Select(Day)];
        string[] labelTimes = [.. Enumerable.Range(0, 50).Select(d => Day(d + 3))];

        var parts = TimedSplit.Parts(times, 0.2, labelTimes);

        Assert.Equal(Enumerable.Range(40, 10), Enumerable.Range(0, 50).Where(d => parts[d] == 1));
        Assert.Equal(Enumerable.Range(37, 3), Enumerable.Range(0, 50).Where(d => parts[d] == -1));
        Assert.Equal(Enumerable.Range(0, 37), Enumerable.Range(0, 50).Where(d => parts[d] == 0));
    }

    [Fact]
    public void LabelTimesAtTheRowsTimes_SplitAsWithout()
    {
        string[] times = [.. Enumerable.Range(0, 50).Select(Day)];

        Assert.Equal(TimedSplit.Parts(times, 0.2), TimedSplit.Parts(times, 0.2, times));
    }

    [Fact]
    public void ALabelTimeThatIsNoTime_IsRefusedWithItsRow()
    {
        string[] times = [.. Enumerable.Range(0, 5).Select(Day)];
        string[] labelTimes = [Day(1), Day(2), "soon", Day(4), Day(5)];

        var refused = Assert.Throws<InvalidOperationException>(() => TimedSplit.Parts(times, 0.2, labelTimes));
        Assert.Contains("Row 3", refused.Message, StringComparison.Ordinal);
    }
}
