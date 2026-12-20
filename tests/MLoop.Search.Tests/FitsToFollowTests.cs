namespace MLoop.Search.Tests;

/// <summary><see cref="FitsToFollow"/> — the time a search leaves for the models fitted after it.</summary>
public sealed class FitsToFollowTests
{
    private static readonly FitsToFollow Two = new(2, 0.3, 0.05);

    [Fact]
    public void QuickFitsLeaveTheLeastShare_ForTheWorkAfterTheSearch() =>
        Assert.Equal(3, Two.Seconds([0.01, 0.02, 0.01], 60), 9);

    [Fact]
    public void TheSlowestOfTheKeptTrialsAreCounted_AsManyAsWillBeFitted()
    {
        // 3 + 2 and some slack; the quick one is not among the two.
        Assert.InRange(Two.Seconds([2, 0.5, 3], 60), 5, 7);
        Assert.Equal(Two.Seconds([2, 3], 60), Two.Seconds([0.5, 3, 2, 1], 60), 9);
    }

    [Fact]
    public void SlowFitsLeaveNoMoreThanTheShare() => Assert.Equal(18, Two.Seconds([40, 50], 60), 9);

    [Fact]
    public void NothingKeptLeavesNothing() => Assert.Equal(0, Two.Seconds([], 60), 9);
}
