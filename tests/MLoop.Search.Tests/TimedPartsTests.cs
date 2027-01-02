using Microsoft.ML.Data;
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
    public void Rows_whose_label_has_a_time_are_validated_on_the_latest_alone_whatever_the_size_of_the_table(int rows)
    {
        int[] times = [.. Enumerable.Range(0, rows).Select(i => i / 4)];
        string[] keys = [.. Enumerable.Range(0, rows).Select(i => i % 10 == 0 ? "1" : "0")];
        var plan = FoldPlan.ForKeys(keys, stratify: true, seed: 42, times: times, labelTimes: times);

        Assert.True(plan.IsHoldout);
        Assert.Equal([0], plan.Validated);
        var validated = Enumerable.Range(0, rows).Where(i => plan.FoldOf[i] == 0).ToList();
        Assert.Equal(rows / 5, validated.Count);
        Assert.Equal(rows - rows / 5, validated.Min());
        Assert.Equal(validated.Count, plan.HoldoutSliceOf!.Count);
        // Every slice its standard error is measured over holds the rare class.
        Assert.Equal(Validator.HoldoutSlices, validated.Select((row, at) => (keys[row], plan.HoldoutSliceOf[at])).Where(x => x.Item1 == "1").Select(x => x.Item2).Distinct().Count());
    }

    [Theory]
    [InlineData(600)]
    [InlineData(24_000)]
    public void The_search_validates_three_periods_each_by_a_model_of_the_rows_before_it(int rows)
    {
        int[] times = [.. Enumerable.Range(0, rows).Select(i => i / 4)];
        new Random(5).Shuffle(times);
        string[] keys = [.. Enumerable.Range(0, rows).Select(i => i % 10 == 0 ? "1" : "0")];
        var plan = FoldPlan.ForKeys(keys, stratify: true, seed: 42, times: times);

        Assert.True(plan.Forward);
        Assert.False(plan.IsHoldout);
        Assert.Equal([0, 1, 2], plan.Validated);
        Assert.Equal(1.5, plan.WholeFit, 6);     // half, two thirds and five sixths of the rows: two thirds on average
        var ml = new Microsoft.ML.MLContext(1);
        var data = ml.Data.LoadFromEnumerable(times.Select(t => new Day { Time = t }));
        foreach (var part in plan.Validated)
        {
            var side = new HoldoutView(data, plan.FoldOf, part, plan.Forward).GetColumn<float>(HoldoutView.ColumnName).ToArray();
            int[] Of(float value) => [.. Enumerable.Range(0, rows).Where(i => side[i] == value).Select(i => times[i])];
            Assert.Equal(rows / 6, Of(1).Length);
            Assert.Equal(rows / 6 * part, Of(2).Length);
            Assert.True(Of(0).Max() < Of(1).Min());
            if (part > 0)
                Assert.True(Of(1).Max() < Of(2).Min());
        }
    }

    [Theory]
    [InlineData(new[] { 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2 }, "0101010101010101")]     // three times: no fourth to train the first model on
    [InlineData(new[] { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }, "010101010011")]       // a period of one class
    [InlineData(new[] { 0, 1, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4 }, "010101010101")]         // a busy time leaves two rows to train the first model on
    public void One_cut_stands_in_where_the_times_or_the_classes_do_not_fill_the_periods(int[] times, string classes)
    {
        var plan = FoldPlan.ForKeys([.. times.Select((_, i) => classes[i].ToString())], stratify: true, seed: 42, times: times);

        Assert.False(plan.Forward);
        Assert.True(plan.IsHoldout);
        Assert.Equal([0], plan.Validated);
    }

    [Fact]
    public void Label_times_are_read_in_one_order_with_the_rows_times()
    {
        var (times, labelTimes, problem) = TimedParts.Read(["2024-01-01", "2024-01-02"], ["2024-01-03", "2024-01-02"]);

        Assert.Null(problem);
        Assert.Equal([0, 1], times!);
        Assert.Equal([2, 1], labelTimes!);
    }

    [Fact]
    public void A_label_time_that_is_no_time_is_reported_at_its_own_row()
    {
        var (times, _, problem) = TimedParts.Read(["1", "2", "3"], ["4", "x", "6"]);

        Assert.Null(times);
        Assert.Equal((2, "x"), problem);
    }

    [Fact]
    public void Rows_whose_label_is_known_in_the_validated_period_are_fitted_on_in_no_part()
    {
        // A row at day t answers for day t + 7: the latest fifth (days 80 to 99) is validated, and days 73 to 79 answer inside it.
        int[] times = [.. Enumerable.Range(0, 100)];
        int[] labelTimes = [.. times.Select(t => t + 7)];
        var plan = FoldPlan.ForKeys([.. times.Select(_ => "0")], stratify: false, seed: 42, times: times, labelTimes: labelTimes);

        Assert.Equal(Enumerable.Range(80, 20), times.Where(t => plan.FoldOf[t] == 0));
        Assert.Equal(Enumerable.Range(73, 7), times.Where(t => plan.FoldOf[t] == FoldPlan.Unused));
        Assert.Equal(Enumerable.Range(0, 73), times.Where(t => plan.FoldOf[t] == 1));
    }

    [Fact]
    public void Label_times_no_later_than_the_rows_leave_the_folds_as_they_were()
    {
        int[] times = [.. Enumerable.Range(0, 100)];
        string[] keys = [.. times.Select(_ => "0")];

        Assert.Equal(TimedParts.Latest(times, .2).Select(latest => latest ? 0 : 1), FoldPlan.ForKeys(keys, false, 42, times: times, labelTimes: times).FoldOf);
    }

    [Fact]
    public void Nothing_left_to_fit_on_is_refused()
    {
        int[] times = [.. Enumerable.Range(0, 10)];
        Assert.Throws<ArgumentException>(() => FoldPlan.ForKeys([.. times.Select(_ => "0")], false, 42, times: times, labelTimes: [.. times.Select(_ => 100)]));
    }

    [Fact]
    public void A_row_of_no_part_is_in_neither_the_fitted_nor_the_validated_rows()
    {
        var ml = new Microsoft.ML.MLContext(seed: 1);
        var data = ml.Data.LoadFromEnumerable(new[] { new Row { X = 1 }, new Row { X = 2 }, new Row { X = 3 } });
        var view = new HoldoutView(data, [0, 1, FoldPlan.Unused], 1);

        float[] fitted = [.. ml.Data.CreateEnumerable<Row>(ml.Data.FilterRowsByColumn(view, HoldoutView.ColumnName, 0, 0.5), reuseRowObject: false).Select(r => r.X)];
        float[] validated = [.. ml.Data.CreateEnumerable<Row>(ml.Data.FilterRowsByColumn(view, HoldoutView.ColumnName, 0.5, 1.5), reuseRowObject: false).Select(r => r.X)];

        Assert.Equal([1f], fitted);
        Assert.Equal([2f], validated);
    }

    private sealed class Row
    {
        public float X { get; set; }
    }

    private sealed class Day
    {
        public float Time { get; set; }
    }
}
