using Microsoft.ML;
using Microsoft.ML.Trainers;
using MLoop.Core.Models;
using MLoop.Core.Prediction;

namespace MLoop.Core.Tests.Prediction;

/// <summary>
/// A request whose rows have no answer because of what the caller sent is told so, as the caller's to change - not as a broken model.
/// A recommendation model asked only about a user it was not trained on was answered "every defining output field came back null … a
/// degenerate model … verify the model was trained for task 'recommendation'", none of which was true, and the user was not named.
/// </summary>
public sealed class NoAnswerCauseTests
{
    private sealed class Rating
    {
        public string User { get; set; } = "";
        public string Item { get; set; } = "";
        public float Label { get; set; }
    }

    private static readonly InputSchemaInfo Schema = new()
    {
        CapturedAt = DateTime.UtcNow,
        Columns =
        [
            new ColumnSchema { Name = "User", DataType = "Categorical", Purpose = "Feature" },
            new ColumnSchema { Name = "Item", DataType = "Categorical", Purpose = "Feature" },
            new ColumnSchema { Name = "Label", DataType = "Numeric", Purpose = "Label" },
        ],
    };

    private static (MLContext Ml, ITransformer Model) Recommender()
    {
        var ml = new MLContext(seed: 1);
        var rows = Enumerable.Range(0, 120).Select(i => new Rating { User = $"u{i % 12}", Item = $"i{i % 7}", Label = (i % 5) + 1 });
        var data = ml.Data.LoadFromEnumerable(rows);
        var model = ml.Transforms.Conversion.MapValueToKey("UserKey", "User")
            .Append(ml.Transforms.Conversion.MapValueToKey("ItemKey", "Item"))
            .Append(ml.Recommendation().Trainers.MatrixFactorization(new MatrixFactorizationTrainer.Options
            {
                MatrixColumnIndexColumnName = "UserKey",
                MatrixRowIndexColumnName = "ItemKey",
                LabelColumnName = "Label",
                NumberOfIterations = 5,
                NumberOfThreads = 1,
            }))
            .Fit(data);
        return (ml, model);
    }

    private static Dictionary<string, object> Row(string user, string item) => new() { ["User"] = user, ["Item"] = item };

    [Fact]
    public void A_recommendation_model_asked_only_about_an_unseen_user_names_the_user_as_the_cause()
    {
        var (ml, model) = Recommender();

        var error = Assert.Throws<UnusableInputValueException>(() =>
            new PredictionService(ml).Predict([Row("nobody", "i2")], Schema, model, "recommendation"));

        Assert.Contains("row 1", error.Message, StringComparison.Ordinal);
        Assert.Contains("its user is not in the data the model was trained on", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("degenerate", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_row_about_an_unseen_item_beside_answered_rows_is_said_to_have_no_answer()
    {
        var (ml, model) = Recommender();

        var result = new PredictionService(ml).Predict([Row("u1", "i2"), Row("u1", "never")], Schema, model, "recommendation");

        Assert.NotNull(result.Rows[0].Score);
        Assert.Null(result.Rows[1].Score);
        var warning = Assert.Single(result.Warnings ?? []);
        Assert.StartsWith("Row 2 has no answer: its item is not", warning, StringComparison.Ordinal);
    }

    private sealed class Point
    {
        public float X { get; set; }
        public float Y { get; set; }
    }

    /// <summary>
    /// The file path of <c>mloop predict</c> scores a view, not rows as written: a number beyond a float's range (<c>1e400</c>) in every row
    /// was reported as a degenerate model there, while <c>--json</c> named the row and the column.
    /// </summary>
    [Fact]
    public void A_scored_file_whose_every_row_holds_an_infinite_number_names_the_row_and_the_column()
    {
        var ml = new MLContext(seed: 1);
        var model = ml.Transforms.Concatenate("Features", "X")
            .Append(ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y"))
            .Fit(ml.Data.LoadFromEnumerable(Enumerable.Range(0, 20).Select(i => new Point { X = i, Y = 2 * i })));
        var scored = model.Transform(ml.Data.LoadFromEnumerable([new Point { X = float.PositiveInfinity }, new Point { X = float.PositiveInfinity }]));

        var error = Assert.Throws<UnusableInputValueException>(() => PredictionService.RequireNonDegenerateScoredView(scored, "regression"));

        Assert.StartsWith("Row 1 holds a number the model cannot compute with in 'X'", error.Message, StringComparison.Ordinal);
    }
}
