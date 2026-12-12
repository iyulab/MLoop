using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Data;

/// <summary>Of columns whose names differ only in letter case or in the white space around them, the one spelled as in training is the model's.</summary>
public sealed class HeaderSpellingTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("mloop-header-spelling-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Theory]
    [InlineData("fee,plan", "fee,plan")]
    [InlineData("FEE,plan", "fee,plan")]
    [InlineData("FEE,fee", "\"FEE (not read, column 1)\"", "fee")]
    [InlineData("\" fee\",fee", "\"fee (not read, column 1)\"", "fee")]
    [InlineData("fee,\"fee \"", "fee", "\"fee (not read, column 2)\"")]
    [InlineData("note,\" note\",fee", "note", "\" note\"", "fee")]
    public void TheColumnSpelledAsTrained_IsTheModels(string header, params string[] expected)
    {
        var path = Path.Combine(_dir, "t.csv");
        File.WriteAllText(path, header + "\n1,2,3\n");
        var schema = new InputSchemaInfo
        {
            Columns = [new ColumnSchema { Name = "fee", DataType = "Numeric", Purpose = "Feature" }, new ColumnSchema { Name = "plan", DataType = "Categorical", Purpose = "Feature" }],
            CapturedAt = DateTime.UtcNow,
        };

        Assert.Equal(Names(string.Join(',', expected)), Names(File.ReadLines(HeaderSpelling.AsTrained(path, schema)).First()));
    }

    private static string[] Names(string header) => MLoop.Core.Prediction.CsvFieldParser.ParseFields(header);
}
