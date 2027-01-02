using MLoop.Core.Models;
using MLoop.Core.Monitoring;
using MLoop.Core.Prediction;

namespace MLoop.Core.Tests.Prediction;

public class ServedRowAuditTests
{
    private static readonly InputSchemaInfo Schema = new()
    {
        CapturedAt = DateTime.UtcNow,
        Columns =
        [
            new() { Name = "a", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
            new() { Name = "b", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
            new() { Name = "kind", DataType = SchemaDataTypes.Categorical, Purpose = "Feature", CategoricalValues = ["x", "y", "z"] },
            new() { Name = "id", DataType = SchemaDataTypes.Numeric, Purpose = "Exclude" },
            new() { Name = "y", DataType = SchemaDataTypes.Categorical, Purpose = "Label", CategoricalValues = ["yes", "no"] },
        ],
    };

    private static Dictionary<string, object> Row(params (string Key, object Value)[] fields) =>
        fields.ToDictionary(f => f.Key, f => f.Value, StringComparer.OrdinalIgnoreCase);

    [Fact]
    public void ACompleteRow_HasNothingToSay()
    {
        var warnings = ServedRowAudit.Describe([Row(("a", 1.5), ("b", 2L), ("kind", "x"))], Schema);

        Assert.Empty(warnings);
    }

    [Fact]
    public void AFeatureTheRowLeavesOut_IsNamedOnce_WithHowManyRowsMissIt()
    {
        var warnings = ServedRowAudit.Describe(
            [Row(("a", 1.0), ("kind", "x")), Row(("a", 2.0), ("b", 3.0), ("kind", "y")), Row(("a", 3.0), ("kind", "z"))], Schema);

        var warning = Assert.Single(warnings);
        Assert.Contains("'b'", warning);
        Assert.Contains("2 of 3 row(s)", warning);
        Assert.Contains("missing", warning);
    }

    [Fact]
    public void ANullOrEmptyValue_CountsAsLeftOut()
    {
        var warnings = ServedRowAudit.Describe([Row(("a", ""), ("b", 1.0), ("kind", "x")), Row(("a", 2.0), ("b", 1.0), ("kind", "x"))], Schema);

        Assert.Contains("Column 'a' is missing from 1 of 2 row(s)", Assert.Single(warnings));
    }

    // A boolean has no missing value: the loader reads an empty cell as false, and the model answers as for a "no".
    [Theory]
    [InlineData(SchemaDataTypes.Boolean, null, "no")]
    [InlineData(SchemaDataTypes.Categorical, new[] { "No", "Yes" }, "No")]
    [InlineData(SchemaDataTypes.Categorical, new[] { "False", "True" }, "False")]
    public void AYesNoColumnLeftOut_IsSaidToBeReadAsItsNo_OfRowsServedAndOfAFile(string dataType, string[]? values, string no)
    {
        var schema = new InputSchemaInfo
        {
            CapturedAt = DateTime.UtcNow,
            Columns = [new() { Name = "flag", DataType = dataType, Purpose = "Feature", CategoricalValues = values?.ToList() }],
        };
        Dictionary<string, object>[] rows = [Row(("flag", "")), Row(), Row(("flag", "yes"))];

        var expected = $"Column 'flag' is missing from 2 of 3 row(s); it is read as \"{no}\".";
        Assert.Equal(expected, Assert.Single(ServedRowAudit.Describe(rows, schema)));
        Assert.Equal(expected, Assert.Single(ServedRowAudit.DescribeFile(rows, schema)));

        if (values is null)
            return;
        // A word training never saw is emptied, and so read the same.
        var warnings = new List<string>();
        PredictionService.MapCategoricalValues([Row(("flag", "maybe"))], schema, warnings);
        Assert.EndsWith($"read as \"{no}\"", Assert.Single(warnings));
    }

    // Trained with an empty cell, the column is text to the model, which has a place for a missing value.
    [Fact]
    public void AYesNoColumnReadAsText_HasAMissingValue()
    {
        var schema = new InputSchemaInfo
        {
            CapturedAt = DateTime.UtcNow,
            Columns = [new() { Name = "flag", DataType = SchemaDataTypes.Categorical, Purpose = "Feature", CategoricalValues = ["no", "yes"], ReadAsText = true }],
        };

        Assert.EndsWith("it is read as a missing value.", Assert.Single(ServedRowAudit.Describe([Row(("flag", ""))], schema)));
        Assert.EndsWith("it is read as a missing value.", Assert.Single(ServedRowAudit.DescribeFile([Row(("flag", ""))], schema)));
        Assert.Empty(ServedRowAudit.DescribeFile([Row(("flag", "")), Row(("flag", "yes"))], schema));
    }

    [Fact]
    public void AValueInANumericColumnThatIsNotANumber_IsNamedWithAnExample()
    {
        var warnings = ServedRowAudit.Describe([Row(("a", "abc"), ("b", 1.0), ("kind", "x"))], Schema);

        var warning = Assert.Single(warnings);
        Assert.Contains("'a'", warning);
        Assert.Contains("not a number", warning);
        Assert.Contains("'abc'", warning);
    }

    [Fact]
    public void ANumberWrittenAsText_IsReadFine_AndTextInACategoricalColumnIsNotAnumberProblem()
    {
        var warnings = ServedRowAudit.Describe([Row(("a", "3.5"), ("b", "1e3"), ("kind", "something new"))], Schema);

        Assert.Empty(warnings);          // an unseen category is the categorical mapper's to report
    }

    [Fact]
    public void TheLabelAndTheColumnsTheModelDoesNotRead_AreNeverAsked()
    {
        var warnings = ServedRowAudit.Describe([Row(("a", 1.0), ("b", 1.0), ("kind", "x"))], Schema);

        Assert.DoesNotContain(warnings, w => w.Contains("'id'") || w.Contains("'y'"));
    }

    private static IEnumerable<Dictionary<string, object>> File(int rows, int empty, string cell = "") =>
        Enumerable.Range(0, rows).Select(i => Row(("a", i < empty ? cell : "1.5"), ("b", "2"), ("kind", "x")));

    private static Dictionary<string, double> Trained(double a) => new() { ["a"] = a, ["b"] = 0, ["kind"] = 0 };

    // A sensor that stopped: the header is there and no row has a value. The file was answered with nothing said.
    [Theory]
    [InlineData("")]
    [InlineData("NA")]
    [InlineData("NaN")]
    public void AColumnOfAFileWithNoValueAtAll_IsNamed_WithWhatTrainingHad(string cell)
    {
        Assert.Equal("Column 'a' is missing from 40 of 40 row(s); it is read as a missing value.",
            Assert.Single(ServedRowAudit.DescribeFile(File(40, 40, cell), Schema)));
        Assert.Equal("Column 'a' is missing from 40 of 40 row(s); it is read as a missing value. In training it was missing from 3% of the rows.",
            Assert.Single(ServedRowAudit.DescribeFile(File(40, 40, cell), Schema, Trained(0.03))));
    }

    [Theory]
    [InlineData(100, 25, 0.0, true)]    // far more than in training
    [InlineData(100, 25, 0.1, false)]   // a file has gaps, and so had the training table
    [InlineData(100, 5, 0.0, false)]
    [InlineData(4, 2, 0.0, false)]      // half of four rows is two
    [InlineData(1, 1, 0.4, false)]      // one row without a value, where four in ten had none
    [InlineData(10, 10, 0.4, true)]     // ten in a row
    public void AColumnOfAFileWithSomeValues_IsNamed_WhenItIsFarFromTraining(int rows, int empty, double trained, bool said)
        => Assert.Equal(said ? 1 : 0, ServedRowAudit.DescribeFile(File(rows, empty), Schema, Trained(trained)).Count);

    [Fact]
    public void AFileWithGaps_AndNothingKnownOfTraining_HasNothingToSay()
        => Assert.Empty(ServedRowAudit.DescribeFile(File(100, 90), Schema));

    [Fact]
    public void ManyEmptyColumns_AreCountedAfterTheFirstFew()
    {
        var schema = new InputSchemaInfo
        {
            CapturedAt = DateTime.UtcNow,
            Columns = [.. Enumerable.Range(0, 12).Select(i => new ColumnSchema { Name = $"c{i}", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" })],
        };

        var warnings = ServedRowAudit.DescribeFile([Row(("c0", "1"))], schema);

        Assert.Equal(6, warnings.Count);
        Assert.StartsWith("6 more column(s)", warnings[^1]);
    }

    private static DriftProfile Ranges(params FeatureProfile[] columns) => new() { Rows = 100, Features = columns };

    private static FeatureProfile Range(string column, double min, double max)
        => new() { Column = column, IsNumeric = true, Edges = [], Min = min, Max = max, Shares = [1, 0] };

    [Theory]
    [InlineData("20", false)]       // as far past the largest as the smallest is from it
    [InlineData("20.5", true)]
    [InlineData("-10.5", true)]
    [InlineData("3600", true)]
    [InlineData("", false)]
    [InlineData("n/a", false)]
    public void ANumberFarPastEveryOneOfTraining_IsNamed(string value, bool said)
        => Assert.Equal(said ? 1 : 0, ServedRowAudit.DescribeFarPast([Row(("a", value)), Row(("a", "5"))], Ranges(Range("a", 0, 10))).Count);

    [Fact]
    public void ANumberFarPast_IsSaidWithItsRows_TheFurthestAndWhatTrainingHad()
        => Assert.Equal(
            "Column 'a' is far past every value the model was trained on in 2 of 3 row(s): 3600, where training had 0 to 10. Nothing in training says what the answer is there.",
            Assert.Single(ServedRowAudit.DescribeFarPast([Row(("A", 40)), Row(("a", "3600")), Row(("a", 5.5))], Ranges(Range("a", 0, 10)))));

    [Fact]
    public void AColumnThatOnlyCountsUp_OrHadOneValue_OrATrainingNothingIsKnownOf_HasNothingToSay()
    {
        Dictionary<string, object>[] rows = [Row(("a", 1000))];
        Assert.Empty(ServedRowAudit.DescribeFarPast(rows, Ranges(Range("a", 0, 10) with { Trend = true })));
        Assert.Empty(ServedRowAudit.DescribeFarPast(rows, Ranges(Range("a", 3, 3))));
        Assert.Empty(ServedRowAudit.DescribeFarPast(rows, Ranges(Range("a", 0, 10) with { Min = null, Max = null })));
        Assert.Empty(ServedRowAudit.DescribeFarPast(rows, null));
    }

    [Fact]
    public async Task ALargeFilesProfile_KnowsTheEndsItsSampleMissed()
    {
        var path = Path.GetTempFileName();
        try
        {
            await System.IO.File.WriteAllLinesAsync(path, ["a", .. Enumerable.Range(0, 2000).Select(i => i == 1000 ? "900" : (i % 10).ToString(System.Globalization.CultureInfo.InvariantCulture))]);
            var sampled = await DriftProfile.FromCsvAsync(path, [("a", true)], sampleSize: 50);
            Assert.Equal((9, 900), (sampled.Features[0].Max, sampled.Features[0].FileMax));
            Assert.Empty(ServedRowAudit.DescribeFarPast([Row(("a", 1000))], sampled));
            Assert.Null((await DriftProfile.FromCsvAsync(path, [("a", true)])).Features[0].FileMax);
        }
        finally
        {
            System.IO.File.Delete(path);
        }
    }

    [Fact]
    public void ManyColumnsFarPast_AreCountedAfterTheFurthestFew()
    {
        var warnings = ServedRowAudit.DescribeFarPast(
            [Row([.. Enumerable.Range(0, 8).Select(i => ($"c{i}", (object)(100 + i)))])], Ranges([.. Enumerable.Range(0, 8).Select(i => Range($"c{i}", 0, 10))]));

        Assert.Equal(6, warnings.Count);
        Assert.StartsWith("Column 'c7'", warnings[0]);
        Assert.StartsWith("3 more column(s)", warnings[^1]);
    }
}
