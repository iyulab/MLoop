using MLoop.Core.Diagnostics;

namespace MLoop.Core.Tests.Diagnostics;

public sealed class ClassSpellingCheckTests : IDisposable
{
    private readonly string _file = Path.Combine(Path.GetTempPath(), "mloop-spell-" + Guid.NewGuid().ToString("N") + ".csv");

    public void Dispose() => File.Delete(_file);

    private ClassSpellingFinding? Find(params string[] labels)
    {
        File.WriteAllLines(_file, ["x,level", .. labels.Select((l, i) => $"{i},{l}")]);
        return ClassSpellingCheck.Find(_file, "level");
    }

    [Fact]
    public void ClassesThatDifferOnlyInCase_AreGrouped_MostRowsFirst()
    {
        var found = Find("low", "Low", "low", "high", "HIGH", "HIGH", "high", "High", "mid")!;

        Assert.Equal((6, 3), (found.Written, found.Folded));
        Assert.Equal(2, found.Groups.Count);
        Assert.Equal(5, found.Groups[0].Sum(s => s.Rows));
        Assert.Equal([("low", 2L), ("Low", 1L)], found.Groups[1]);
    }

    [Fact]
    public void ClassesThatDifferOtherwise_AreNotReported() => Assert.Null(Find("low", "low", "lower", "high", "1", "1.0", ""));

    [Fact]
    public void SpacesAroundAValue_AreNotAnotherClass() => Assert.Null(Find("low", " low", "low ", "high"));

    [Fact]
    public void AMissingFileOrColumn_IsNothingToSay()
    {
        Assert.Null(ClassSpellingCheck.Find(_file + ".none", "level"));
        File.WriteAllLines(_file, ["x,y", "1,a", "2,A"]);
        Assert.Null(ClassSpellingCheck.Find(_file, "level"));
    }
}
