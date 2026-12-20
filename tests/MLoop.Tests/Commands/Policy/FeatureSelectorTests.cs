using MLoop.CLI.Commands.Policy;
using MLoop.Ops.Configuration;

namespace MLoop.Tests.Commands.Policy;

public class FeatureSelectorTests
{
    [Fact]
    public void Reset_RemovesOnlyIgnoreOverrides()
    {
        var cols = new Dictionary<string, ColumnOverride>
        {
            ["a"] = new() { Type = "ignore" },
            ["b"] = new() { Type = "categorical" }
        };
        var removed = FeatureSelector.Reset(cols);
        Assert.Equal(1, removed);
        Assert.False(cols.ContainsKey("a"));
        Assert.True(cols.ContainsKey("b")); // 타입 힌트 보존
    }
}
