using System.Globalization;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Models;

/// <summary>A class the model holds as a number is written the way the training data wrote it.</summary>
public class NumericClassSpellingsTests
{
    [Fact]
    public void EachClassKeepsItsMostCommonSpellingAndAllItsRows()
    {
        var counts = new Dictionary<string, int> { ["1"] = 3, ["1.0"] = 9, ["2.0"] = 5, ["10"] = 4, ["NA"] = 2 };

        Assert.Equal([("1.0", 12), ("2.0", 5), ("10", 4)], NumericClassSpellings.Classes(counts));
    }

    [Fact]
    public void AClassIsFoundByItsValueNotItsPosition()
    {
        var spellings = NumericClassSpellings.Of(Schema(["3.0", "01", "2.50"]));

        Assert.Equal("01", spellings.Render(1f));
        Assert.Equal("2.50", spellings.Render(2.5f));
        Assert.Equal("3.0", spellings.Render(3f));
    }

    [Fact]
    public void WithoutARecordedSpellingTheNumberIsWrittenInvariant()
    {
        var culture = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
        try
        {
            Assert.False(NumericClassSpellings.Of(Schema(null)).Any);
            Assert.Equal("2.5", NumericClassSpellings.Of(Schema(null)).Render(2.5f));
            Assert.Equal("4", NumericClassSpellings.Of(Schema(["1.0"])).Render(4f));
        }
        finally
        {
            CultureInfo.CurrentCulture = culture;
        }
    }

    private static InputSchemaInfo Schema(List<string>? spellings) => new()
    {
        CapturedAt = DateTime.UtcNow,
        Columns = [new ColumnSchema { Name = "y", DataType = SchemaDataTypes.Numeric, Purpose = "Label", ClassSpellings = spellings }],
    };
}
