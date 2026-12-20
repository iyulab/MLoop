using MLoop.Search.Validation;

namespace MLoop.Search.Tests;

/// <summary><see cref="TimedParts"/> and the folds made from it: the latest rows are held out, and one time is never on both sides.</summary>
public sealed class TimedPartsTests
{
    [Theory]
    [InlineData(new[] { "10", "9", "100", "9" }, new[] { 1, 0, 2, 0 })]                                   // not the alphabet's order
    [InlineData(new[] { "1/15/2024", "12/1/2023", "2/1/2024" }, new[] { 1, 0, 2 })]
    [InlineData(new[] { "2024-01-15 09:30", "2024-01-15", "2024-01-15T10:00:00" }, new[] { 1, 0, 2 })]
    [InlineData(new[] { "1704067201", "1704067200" }, new[] { 1, 0 })]                                     // one Single would hold both
    public void Times_are_read_as_numbers_or_as_dates(string[] cells, int[] order)
    {
        var times = TimedParts.Read(cells);
        Assert.Null(times.Problem);
        Assert.Equal(order, times.Order);
        Assert.Equal(order.Distinct().Count(), times.Distinct);
    }

    [Theory]
    [InlineData(new[] { "2024-01-15", "", "2024-01-16" }, 2, "")]
    [InlineData(new[] { "2024-01-15", "soon" }, 2, "soon")]
    [InlineData(new[] { "week 1", "week 2" }, 1, "week 1")]
    [InlineData(new[] { "1", "2", "NaN" }, 3, "NaN")]
    [InlineData(new[] { "31/12/2023", "01/01/2024" }, 1, "31/12/2023")]                                    // the day first: not guessed at
    public void A_cell_that_is_no_time_is_named_and_no_order_is_given(string[] cells, int row, string cell)
    {
        var times = TimedParts.Read(cells);
        Assert.Null(times.Order);
        Assert.Equal((row, cell), times.Problem);
    }

    [Fact]
    public void The_latest_times_are_held_out_whole_whatever_the_order_of_the_rows()
    {
        int[] order = [.. Enumerable.Range(0, 100).SelectMany(t => Enumerable.Repeat(t, 7))];
        new Random(3).Shuffle(order);
        var held = TimedParts.Latest(order, .2);

        Assert.Equal(140, held.Count(h => h));
        Assert.Equal(80, order.Where((_, i) => held[i]).Min());
        Assert.Equal(79, order.Where((_, i) => !held[i]).Max());
    }

    [Theory]
    [InlineData(new[] { 0, 1, 2, 2, 2, 2, 2, 2 }, .2, 1, 6)]      // the last time alone is more than was asked for
    [InlineData(new[] { 0, 0, 0, 0, 0, 0, 1, 2 }, .9, 2, 1)]      // two times are left before the cut
    public void At_least_one_time_is_held_out_and_the_asked_number_left(int[] order, double share, int earlier, int held)
        => Assert.Equal(held, TimedParts.Latest(order, share, earlier).Count(h => h));

    [Theory]
    [InlineData(600)]
    [InlineData(20_000)]
    public void The_search_validates_on_the_latest_rows_alone_whatever_the_size_of_the_table(int rows)
    {
        int[] times = [.. Enumerable.Range(0, rows).Select(i => i / 4)];
        string[] keys = [.. Enumerable.Range(0, rows).Select(i => i % 10 == 0 ? "1" : "0")];
        var plan = FoldPlan.ForKeys(keys, stratify: true, seed: 42, times: times);

        Assert.True(plan.IsHoldout);
        Assert.Equal([0], plan.Validated);
        var validated = Enumerable.Range(0, rows).Where(i => plan.FoldOf[i] == 0).ToList();
        Assert.Equal(rows / 5, validated.Count);
        Assert.Equal(rows - rows / 5, validated.Min());
        Assert.Equal(validated.Count, plan.HoldoutSliceOf!.Count);
        // Every slice its standard error is measured over holds the rare class.
        Assert.Equal(Validator.HoldoutSlices, validated.Select((row, at) => (keys[row], plan.HoldoutSliceOf[at])).Where(x => x.Item1 == "1").Select(x => x.Item2).Distinct().Count());
    }
}
