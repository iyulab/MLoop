using System.Text;
using MLoop.Core.Data;

namespace MLoop.Core.Tests.Data;

/// <summary>Lines above a header are no part of the table, whichever command reads the file.</summary>
public sealed class TableStartTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("mloop-table-start-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(string text, Encoding? encoding = null, string extension = ".csv")
    {
        var path = Path.Combine(_dir, Guid.NewGuid().ToString("N") + extension);
        File.WriteAllText(path, text, encoding ?? new UTF8Encoding(false));
        return path;
    }

    private static string[] Lines(string path) => File.ReadAllLines(path);

    [Theory]
    [InlineData("# made by x\na,b\n1,2\n")]
    [InlineData("# made by x, version 2, today\n# again\na,b\n1,2\n")]
    [InlineData("// note\na,b\n1,2\n")]
    [InlineData("# mm,EUR\na,b\n1,2\n")]          // as wide as the table
    [InlineData("# made by x\n# mm,EUR\na,b\n1,2\n")]
    [InlineData("#a,b\na,b\n1,2\n")]
    [InlineData("sep=,\na,b\n1,2\n")]
    [InlineData("\"sep=,\"\na,b\n1,2\n")]
    [InlineData("SEP=,\r\na,b\r\n1,2\r\n")]
    [InlineData("\uFEFFsep=,\na,b\n1,2\n")]
    [InlineData("\n  \na,b\n1,2\n")]
    [InlineData("sep=;\na;b\n1;2\n")]
    [InlineData("# made by x\na;b\n1;2\n")]
    [InlineData("sep=|\na|b\n1|2\n")]
    public async Task LinesAboveTheHeader_AreNoPartOfTheTable(string text)
        => Assert.Equal(["a,b", "1,2"], Lines(await TabularDataFile.AsCsvAsync(Write(text))));

    [Theory]
    [InlineData("a,b\n1,2\n")]
    [InlineData("#,b\n1,2\n")]             // a header whose first name is a number sign
    [InlineData("#id,b\n#1,2\n#2,3\n")]
    [InlineData("#,b,c\n1,NA,x\n2,5,y\n")]      // a missing number in the first row
    [InlineData("a,b\n# in the table\n1,2\n")]
    [InlineData("# note\nvalue\n1\n2\n")]    // one column: a line is a value
    [InlineData("\n1\n2\n")]
    [InlineData("")]
    public async Task AFileThatStartsWithItsTable_IsTheFileItself(string text)
    {
        var path = Write(text);

        Assert.Equal(path, await TabularDataFile.AsCsvAsync(path));
    }

    [Fact]
    public void AHeaderThatStartsWithANumberSign_IsKeptUnderANote()
        => Assert.Equal(["#,b", "1,2"], Lines(TableStart.FromHeader(Write("# note\n#,b\n1,2\n"))));

    [Fact]
    public void AFileInAnotherEncoding_IsReadInIt()
    {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        var path = Write("# 만든 곳\n도시,값\n서울,1\n부산,2\n대구,3\n", Encoding.GetEncoding(949));

        Assert.Equal("도시,값", Lines(TableStart.FromHeader(path))[0]);
    }
}
