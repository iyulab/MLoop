using MLoop.Core.Prediction;

namespace MLoop.Core.Tests.Prediction;

public class TopClassesTests
{
    private static PredictionRow Row(string label, params (string Class, double P)[] probabilities) => new()
    {
        PredictedLabel = label,
        Probabilities = probabilities.ToDictionary(p => p.Class, p => p.P),
        Confidence = probabilities.Max(p => p.P),
    };

    [Fact]
    public void Keeps_the_most_probable_classes_with_their_own_probabilities()
    {
        var row = Row("b", ("a", 0.2), ("b", 0.5), ("c", 0.05), ("d", 0.25));

        var kept = Assert.Single(TopClasses.Keep([row], 2));

        Assert.Equal(new Dictionary<string, double> { ["b"] = 0.5, ["d"] = 0.25 }, kept.Probabilities);
        Assert.Equal("b", kept.PredictedLabel);
        Assert.Equal(0.5, kept.Confidence);
    }

    [Fact]
    public void Zero_leaves_the_probabilities_out_and_keeps_the_answer()
    {
        var row = Row("b", ("a", 0.2), ("b", 0.8));

        var kept = Assert.Single(TopClasses.Keep([row], 0));

        Assert.Null(kept.Probabilities);
        Assert.Equal("b", kept.PredictedLabel);
        Assert.Equal(0.8, kept.Confidence);
    }

    [Fact]
    public void A_tie_at_the_cut_keeps_the_predicted_label()
    {
        // The label the model answered is listed after an equal class: the cut must not drop it.
        var row = Row("z", ("a", 0.4), ("z", 0.4), ("c", 0.2));

        var kept = Assert.Single(TopClasses.Keep([row], 1));

        Assert.Equal(["z"], kept.Probabilities!.Keys);
    }

    [Fact]
    public void A_count_at_or_above_the_classes_changes_nothing()
    {
        var row = Row("a", ("a", 0.6), ("b", 0.4));

        Assert.Same(row.Probabilities, Assert.Single(TopClasses.Keep([row], 2)).Probabilities);
        Assert.Same(row.Probabilities, Assert.Single(TopClasses.Keep([row], 9)).Probabilities);
    }

    [Fact]
    public void A_row_without_probabilities_is_left_as_it_is()
    {
        var row = new PredictionRow { Score = 1.5 };

        Assert.Equal(row, Assert.Single(TopClasses.Keep([row], 0)));
    }

    [Theory]
    [InlineData("3", 3)]
    [InlineData(" 0 ", 0)]
    public void Reads_a_whole_number_from_zero(string raw, int expected)
    {
        var (count, error) = TopClasses.Parse(raw, "topClasses");

        Assert.Null(error);
        Assert.Equal(expected, count);
    }

    [Theory]
    [InlineData("-1")]
    [InlineData("2.5")]
    [InlineData("all")]
    [InlineData("")]
    public void Refuses_anything_else_naming_the_option(string raw)
    {
        var (count, error) = TopClasses.Parse(raw, "topClasses");

        Assert.Null(count);
        Assert.StartsWith("topClasses must be a whole number from 0", error);
    }

    [Theory]
    [InlineData("multiclass-classification", true)]
    [InlineData("binary-classification", true)]
    [InlineData("text-classification", true)]
    [InlineData("image-classification", true)]
    [InlineData("regression", false)]
    [InlineData("clustering", false)]
    [InlineData(null, false)]
    public void Applies_to_the_tasks_whose_rows_carry_probabilities(string? task, bool applies)
        => Assert.Equal(applies, TopClasses.Applies(task));
}
