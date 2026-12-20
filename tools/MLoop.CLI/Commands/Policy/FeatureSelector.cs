using MLoop.Ops.Configuration;

namespace MLoop.CLI.Commands.Policy;

/// <summary>
/// The columns declared <c>type: ignore</c> under a model's <c>columns:</c>. <c>features select</c> declares its selection under
/// <c>features:</c>; these are read beside it, and removed by <c>--reset</c>.
/// </summary>
public static class FeatureSelector
{
    public static int Reset(Dictionary<string, ColumnOverride> columns)
    {
        var ignored = columns
            .Where(kv => string.Equals(kv.Value.Type, "ignore", StringComparison.OrdinalIgnoreCase))
            .Select(kv => kv.Key)
            .ToList();
        foreach (var k in ignored) columns.Remove(k);
        return ignored.Count;
    }
}
