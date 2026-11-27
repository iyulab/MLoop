using MLoop.CLI.Commands;
using MLoop.CLI.Infrastructure.FileSystem;
using MLoop.Core.Data;

namespace MLoop.Tests.Commands;

/// <summary>
/// What <c>mloop predict &lt;path&gt;</c> scores for a classifier of pictures. A folder of pictures became the table the model
/// reads, but one picture file was taken for the table itself: it was re-encoded as text and refused for a missing
/// <c>ImagePath</c> column in a temporary file the user never made.
/// </summary>
public sealed class PredictOnePictureTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("mloop-one-picture-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string File_(string name, string content = "bytes")
    {
        var path = Path.Combine(_root, name);
        File.WriteAllText(path, content);
        return path;
    }

    private string? Resolve(string dataFile, string task) =>
        PredictCommand.ResolveDataFile(dataFile, _root, task, new FileSystemManager(), userConfig: null);

    [Theory]
    [InlineData("one.png")]
    [InlineData("a, b.JPG")] // a comma, quoted in the table
    public async Task One_picture_becomes_the_table_that_lists_it(string name)
    {
        var picture = File_(name);

        var table = Resolve(picture, "image-classification");

        Assert.NotNull(table);
        var row = Assert.Single(await new CsvHelperImpl().ReadAsync(table));
        Assert.Equal(Path.GetFullPath(picture), row[ImageDirectoryLoader.ImagePathColumn]);
    }

    [Fact]
    public void A_table_given_to_a_picture_model_is_still_read_as_a_table()
    {
        var table = File_("list.csv", "ImagePath\nsomewhere.png\n");

        Assert.Equal(Path.GetFullPath(table), Resolve(table, "image-classification"));
    }

    [Fact]
    public void A_picture_named_to_a_model_of_tables_is_not_turned_into_a_picture_list()
    {
        var picture = File_("chart.png");

        Assert.Equal(Path.GetFullPath(picture), Resolve(picture, "regression"));
    }
}
