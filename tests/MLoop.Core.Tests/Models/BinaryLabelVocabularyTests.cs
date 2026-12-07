using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Models;

/// <summary>
/// Which original value <c>false</c> stands for is one decision, made in one place. Training reads
/// it to convert the label; prediction reads it to say what it predicted.
/// </summary>
public class BinaryLabelVocabularyTests
{
    [Fact]
    public void TheNegativeClassIsTheFirstValueCaseInsensitively()
    {
        Assert.Equal(("NG", "OK"), BinaryLabelVocabulary.Order(["OK", "NG"]));
        Assert.Equal(("Fail", "Pass"), BinaryLabelVocabulary.Order(["Pass", "Fail"]));
        Assert.Equal(("0", "1"), BinaryLabelVocabulary.Order(["1", "0"]));
    }

    /// <summary>
    /// The reason this is a shared function rather than a rule each caller restates: the two
    /// orderings genuinely disagree. The schema's own <c>CategoricalValues</c> list is sorted
    /// ordinally, where an upper-case letter precedes every lower-case one — so reading position 0
    /// out of that list would name the wrong class for a vocabulary like this one, silently
    /// inverting every prediction the user reads.
    /// </summary>
    [Fact]
    public void ItDisagreesWithAnOrdinalSortAndThatIsTheWholePoint()
    {
        string[] values = ["a", "B"];

        Assert.Equal(("a", "B"), BinaryLabelVocabulary.Order(values));
        Assert.Equal(["B", "a"], values.OrderBy(v => v, StringComparer.Ordinal));
    }

    private static readonly string[] YesNoWords =
        ["0", "1", "-1", "+1", "-", "+", "f", "t", "F", "T", "n", "y", "N", "Y", "no", "yes", "NO", "YES", "No", "Yes", "false", "true", "False", "True"];

    /// <summary>
    /// A label of yes/no words reaches the trainer as the Boolean the text loader reads, so the loader is what each
    /// pair is checked against — every pair, because where the alphabet agrees with it (no/yes) proves nothing about +1/-1.
    /// </summary>
    [Fact]
    public void YesNoWordsAreNamedByWhatTheLoaderReadsThemAs()
    {
        var reads = YesNoWords.Zip(LoadedAsBoolean(YesNoWords)).ToDictionary(p => p.First, p => p.Second);
        Assert.Contains(true, reads.Values);
        Assert.Contains(false, reads.Values);

        foreach (var a in YesNoWords)
            foreach (var b in YesNoWords)
            {
                if (reads[a] == reads[b])
                    continue;
                var expected = reads[a] ? (b, a) : (a, b);
                Assert.True(expected == BinaryLabelVocabulary.Order([a, b]), $"{a} / {b}: the loader reads '{expected.Item2}' as true");
            }
    }

    private static bool[] LoadedAsBoolean(string[] values)
    {
        var path = Path.Combine(Path.GetTempPath(), $"mloop-yesno-{Guid.NewGuid():N}.csv");
        try
        {
            File.WriteAllLines(path, values.Select(v => $"{v},x"));
            var ml = new MLContext(1);
            var view = ml.Data.LoadFromTextFile(path, [new TextLoader.Column("v", DataKind.Boolean, 0)], separatorChar: ',');
            return [.. view.GetColumn<bool>("v")];
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void AClassWrittenSeveralWaysIsNamedByItsUsualSpelling()
    {
        var counts = new Dictionary<string, int> { ["YES"] = 1, ["no"] = 157, ["yes"] = 142 };

        Assert.Equal(["no", "yes"], BinaryLabelVocabulary.MostCommon(counts));
        Assert.Equal(("no", "yes"), BinaryLabelVocabulary.Of(Label(["YES", "no", "yes"], usual: ["no", "yes"])));
        // A schema written before the usual spelling was recorded still answers with a value of the data
        Assert.Equal(("no", "YES"), BinaryLabelVocabulary.Of(Label(["YES", "no", "yes"], usual: null)));
        Assert.Null(BinaryLabelVocabulary.MostCommon(new Dictionary<string, int> { ["low"] = 1, ["mid"] = 1, ["high"] = 1 }));
    }

    [Fact]
    public void ALabeledFileIsReadByTheModelsOwnValues()
    {
        // One class only: read from the file alone it is not two classes
        Assert.Null(BinaryLabelVocabulary.Meanings(["OK"]));
        Assert.True(BinaryLabelVocabulary.Meanings(["OK"], ["NG", "OK"])!["OK"]);
        // 't' is the first of t / x to this model, whatever it reads as on its own
        Assert.False(BinaryLabelVocabulary.Meanings(["t"], ["t", "x"])!["t"]);
        Assert.True(BinaryLabelVocabulary.Meanings(["+1"], ["+1", "-1"])!["+1"]);
        // Values the model never saw are read by the rule itself, as before
        Assert.True(BinaryLabelVocabulary.Meanings(["ng", "ok"], ["NG", "OK"])!["ok"]);
    }

    private static InputSchemaInfo Label(List<string> values, List<string>? usual) => new()
    {
        CapturedAt = DateTime.UtcNow,
        Columns = [new ColumnSchema { Name = "y", DataType = SchemaDataTypes.Categorical, Purpose = "Label", CategoricalValues = values, ClassSpellings = usual }],
    };

    public static TheoryData<string[]> NonBinaryVocabularies => new()
    {
        { new[] { "OK" } },
        { new[] { "low", "mid", "high" } },
        { Array.Empty<string>() },
    };

    [Theory]
    [MemberData(nameof(NonBinaryVocabularies))]
    public void ANonBinaryVocabularyResolvesToNothing(string[] values)
    {
        Assert.Null(BinaryLabelVocabulary.Order(values));
    }

    [Fact]
    public void BlankValuesAndDuplicatesDoNotCountAsClasses()
    {
        Assert.Equal(("NG", "OK"), BinaryLabelVocabulary.Order(["OK", " ", "NG", "OK", ""]));
    }

    /// <summary>
    /// Without a recorded vocabulary — an older experiment, or a label already Boolean in the data
    /// — both prediction paths still have to render the same string as each other. They fall back
    /// to the Boolean's own names rather than to whatever each writer happens to print.
    /// </summary>
    [Fact]
    public void WithoutAVocabularyBothSidesStillGetOneAnswer()
    {
        Assert.Equal("True", BinaryLabelVocabulary.Render(true, null));
        Assert.Equal("False", BinaryLabelVocabulary.Render(false, null));
    }

    [Fact]
    public void TheLabelColumnIsWhereTheVocabularyIsRead()
    {
        var schema = new InputSchemaInfo
        {
            CapturedAt = DateTime.UtcNow,
            Columns =
            [
                new ColumnSchema
                {
                    Name = "grade", DataType = SchemaDataTypes.Categorical, Purpose = "Feature",
                    CategoricalValues = ["x", "y"],
                },
                new ColumnSchema
                {
                    Name = "result", DataType = SchemaDataTypes.Categorical, Purpose = "Label",
                    CategoricalValues = ["NG", "OK"],
                },
            ],
        };

        Assert.Equal(("NG", "OK"), BinaryLabelVocabulary.Of(schema));
        Assert.Equal("OK", BinaryLabelVocabulary.Render(true, BinaryLabelVocabulary.Of(schema)));
    }

    /// <summary>A label value is the class it is written as, in another case, form or as the same number — never by the order of the values.</summary>
    [Theory]
    [InlineData("0,1", "1.0", true)]
    [InlineData("0,1", "0.00", false)]
    [InlineData("0,1", "1e0", true)]
    [InlineData("0,1", "yes", true)]
    [InlineData("0,1", "2", null)]
    [InlineData("1,2", "2.0", true)]
    [InlineData("1,2", "1.0", false)]
    [InlineData("1.0,2.0", "1", false)]
    [InlineData("0.0,1.0", "1", true)]
    [InlineData("1,2", "yes", null)]
    [InlineData("no,yes", "1.0", true)]
    [InlineData("no,yes", "0.0", false)]
    [InlineData("0.0,1.0", "yes", true)]
    [InlineData("0.0,1.0", "F", false)]
    [InlineData("+1,-1", "-1.0", false)]
    [InlineData("no,yes", "NA", null)]
    [InlineData("bad,good", "GOOD", true)]
    [InlineData("bad,good", " good ", true)]
    [InlineData("bad,good", "active", null)]
    public void ClassOf_ReadsTheSameClass_AndGuessesNothing(string trained, string value, bool? expected)
    {
        Assert.Equal(expected, BinaryLabelVocabulary.ClassOf(value, trained.Split(',')));
    }

    /// <summary>Classes that differ only in case are told apart by how they are written.</summary>
    [Fact]
    public void ClassOf_PrefersTheClassWrittenTheSame() =>
        Assert.NotEqual(BinaryLabelVocabulary.ClassOf("a", ["a", "A"]), BinaryLabelVocabulary.ClassOf("A", ["a", "A"]));
}
