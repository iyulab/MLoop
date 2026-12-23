using MLoop.Core.Preprocessing;

namespace MLoop.Core.Tests.Preprocessing;

public sealed class PreprocessScriptsTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("mloop-scripts-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string Write(string name, params string[] lines)
    {
        var path = Path.Combine(_root, name);
        File.WriteAllLines(path, lines);
        return path;
    }

    [Theory]
    [InlineData(false, "a,b", "1,x", "3,z")]        // a row left out
    [InlineData(false, "a,b", "3,z", "1,x", "2,y")] // another order
    [InlineData(false, "b", "x", "z")]              // a column left out
    [InlineData(false, "b,a", "x,1.0", "y,2")]      // columns moved, a number written another way
    [InlineData(true, "a,b", "10,x", "2,y")]        // a value converted
    [InlineData(true, "a,b,c", "1,x,1")]            // a column made
    [InlineData(true, "a,b", "1,y")]                // values of two rows in one
    public void Only_what_the_input_does_not_hold_is_a_change(bool changed, params string[] output)
        => Assert.Equal(changed, PreprocessScripts.ChangedValues(Write("in.csv", "a,b", "1,x", "2,y", "3,z"), Write("out.csv", output)));
}
