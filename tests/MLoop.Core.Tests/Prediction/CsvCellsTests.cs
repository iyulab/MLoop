using MLoop.Core.Prediction;
using MLoop.Core.Training;

namespace MLoop.Core.Tests.Prediction;

/// <summary>A cell read where it stands in the line is the value every other reader gets, on lines of any shape and after any other line.</summary>
public class CsvCellsTests
{
    [Fact]
    public void OneInstanceReadsLineAfterLineAsParsedFields()
    {
        // Every short line over the characters that decide how a line is split, one instance for all of them.
        const string alphabet = "a,\" ";
        var cells = new CsvCells();
        var lines = 0;
        for (var length = 0; length <= 7; length++)
        {
            for (var code = 0; code < (int)Math.Pow(alphabet.Length, length); code++)
            {
                var line = new string([.. Enumerable.Range(0, length).Select(at => alphabet[code / (int)Math.Pow(alphabet.Length, at) % alphabet.Length])]);
                cells.Read(line);
                Assert.Equal(Reference(line), Enumerable.Range(0, cells.Count).Select(i => cells[i].ToString()));
                lines++;
            }
        }
        Assert.Equal(21845, lines);
    }

    [Fact]
    public void ALineOfManyCellsIsReadWhole()
    {
        var names = Enumerable.Range(0, 1000).Select(i => $"c{i}").ToArray();
        Assert.Equal(names, CsvFieldParser.ParseFields(string.Join(',', names)));
    }

    [Fact]
    public void ACellThatIsNotThereIsRefused()
    {
        // The line before had more cells: theirs are not this line's.
        var cells = new CsvCells().Read("a,b,c").Read("d");
        Assert.Equal(1, cells.Count);
        Assert.Throws<ArgumentOutOfRangeException>(() => cells[1].Length);
    }

    [Theory]
    [InlineData("12", true)]
    [InlineData("-0.5", true)]
    [InlineData("+3.", true)]
    [InlineData(".5", true)]
    [InlineData("1.2.3", false)]
    [InlineData("-", false)]
    [InlineData(".", false)]
    [InlineData("", false)]
    [InlineData("1,234", false)]
    [InlineData("1e5", false)]   // a number, which the parser says
    [InlineData("１２", false)]
    public void APlainNumberIsOneTheParserReads(string text, bool plain)
    {
        Assert.Equal(plain, NumericLabelCheck.IsPlainNumber(text));
        if (plain)
            Assert.True(double.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _));
    }

    // The rule written the slow way: fields cut at the commas that are not in quotes, a quote opening only at the start of a field.
    private static List<string> Reference(string line)
    {
        var fields = new List<string>();
        var field = "";
        var quoted = false;
        for (var i = 0; i < line.Length; i++)
        {
            if (quoted && line[i] == '"' && i + 1 < line.Length && line[i + 1] == '"')
            {
                field += "\"\"";
                i++;
                continue;
            }
            if (line[i] == ',' && !quoted)
            {
                fields.Add(field);
                field = "";
                continue;
            }
            if (line[i] == '"')
                quoted = !quoted && field.Trim().Length == 0;
            field += line[i];
        }
        fields.Add(field);
        return [.. fields.Select(f => f.Trim()).Select(f => f.Length >= 2 && f[0] == '"' && f[^1] == '"' ? f[1..^1].Replace("\"\"", "\"") : f)];
    }
}
