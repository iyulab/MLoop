using System.Text;
using MLoop.Core.Data;

namespace MLoop.Core.Tests.Data;

/// <summary>The one reading of a table's cells that training and every scoring command share.</summary>
public sealed class PlainCellsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("mloop-plain-cells-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(string text, Encoding? encoding = null)
    {
        var path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".csv");
        File.WriteAllText(path, text, encoding ?? new UTF8Encoding(false));
        return path;
    }

    [Theory]
    [InlineData("a,b\n1,x\n")]
    [InlineData("a,b\n1,\"x, y\"\n\n")]
    [InlineData("a,b\n1,in side\n")]
    [InlineData("text\n padded \na, b\n")]   // one column is no table
    [InlineData("")]
    public void ATableWithNothingToChange_IsTheFileItself(string text)
    {
        var path = Write(text);

        Assert.Equal(path, PlainCells.Fitted(path, null, out var uneven));
        Assert.Null(uneven);
    }

    [Theory]
    [InlineData("a , b\n1,x\n", "a,b\n1,x\n")]
    [InlineData("a,b\n1, x \n", "a,b\n1,x\n")]
    [InlineData("a,b\n1,\" x \"\n", "a,b\n1,x\n")]
    [InlineData("a,b\n1, \"x, \"\"y\"\"\" \n", "a,b\n1,\"x, \"\"y\"\"\"\n")]
    [InlineData("a,b\n1,x\t\n\n2,y\n", "a,b\n1,x\n2,y\n")]
    [InlineData("#,b\n#1,x\n", "\"#\",b\n\"#1\",x\n")]   // a line ML.NET's loader would take for a note
    [InlineData("a,b\n1,x\n   \n2,y\n", "a,b\n1,x\n2,y\n")]
    public void WhiteSpaceAroundACellOrAName_IsNoPartOfIt(string text, string expected)
    {
        var read = PlainCells.Fitted(Write(text), null, out _);

        Assert.Equal(expected, File.ReadAllText(read).ReplaceLineEndings("\n"));
    }

    [Theory]
    [InlineData("a,b,c\n1\n1,2,3\n", "a,b,c\n1,,\n1,2,3\n", "line 2 has 1")]
    [InlineData("a,b\n1,2\n\n1,2,3\n4,5\n", "a,b\n1,2\n1,2\n4,5\n", "line 4 has 3")]
    [InlineData("a,b\n1,2,\n3,4, \n", "a,b\n1,2\n3,4\n", null)]   // nothing stands in the cells after the last column
    public void ARowHasTheCellsTheHeaderNames(string text, string expected, string? says)
    {
        var read = PlainCells.Fitted(Write(text), "regression", out var uneven);

        Assert.Equal(expected, File.ReadAllText(read).ReplaceLineEndings("\n"));
        if (says is null)
            Assert.Null(uneven);
        else
            Assert.Contains(says, uneven, StringComparison.Ordinal);
    }

    [Fact]
    public void WhenMostRowsHaveMoreValuesThanTheHeaderHasNames_TheFileIsRefused()
    {
        var refusal = Assert.Throws<InvalidDataException>(() => PlainCells.Fitted(Write("a,b\n0,1,2\n1,3,4\n"), null, out _));

        Assert.Contains("line 2 has 3, the header 2", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AHeaderThatEndsInSeparators_MissesNoValue()
    {
        PlainCells.Fitted(Write("a,b,\n1,2\n3,4\n"), null, out var uneven);

        Assert.Null(uneven);
    }

    [Fact]
    public void AQuestionAnsweringTable_IsLeftAsItIs_ItsAnswersArePositionsInTheText()
    {
        var path = Write("context,answer_index\n  a text,2\n");

        Assert.Equal(path, PlainCells.Fitted(path, "question-answering", out _));
    }

    [Fact]
    public void AFileInAnotherEncoding_IsReadInIt()
    {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        var path = Write("도시,값\n 서울 ,1\n부산,2\n서울,3\n대구,4\n", Encoding.GetEncoding(949));

        Assert.Contains("\n서울,1", File.ReadAllText(PlainCells.Fitted(path, null, out _)).ReplaceLineEndings("\n"), StringComparison.Ordinal);
    }
}
