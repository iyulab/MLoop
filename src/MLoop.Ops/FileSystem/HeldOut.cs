namespace MLoop.Ops.FileSystem;

/// <summary>
/// What an experiment's test rows are to its model: more rows of the same table, or rows of groups it has not seen
/// (<see cref="ExperimentConfig.SplitGroup"/>). The companion of <see cref="Weighting"/>, asked in the same places — ranking,
/// <c>compare</c>, automatic promotion: a score by row is the higher of the two wherever a model can learn a group's fingerprint, so compared with
/// each other, the model of the split that leaks would stay in production however much better its successor is.
/// </summary>
public sealed record HeldOut
{
    private HeldOut(string? group) => Group = group;

    /// <summary>The column whose values were held out whole; <c>null</c> when the rows were split one by one.</summary>
    public string? Group { get; }

    /// <summary>The split of an experiment that recorded <paramref name="splitGroup"/> (empty means by row).</summary>
    public static HeldOut By(string? splitGroup) => new(string.IsNullOrWhiteSpace(splitGroup) ? null : splitGroup.Trim());

    /// <summary>Same split: both by row, or both by one column — compared without case, as <see cref="Weighting"/> does.</summary>
    public bool Equals(HeldOut? other)
        => other is not null && string.Equals(Group, other.Group, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc />
    public override int GetHashCode() => StringComparer.OrdinalIgnoreCase.GetHashCode(Group ?? string.Empty);

    /// <summary>"on rows held out one by one" or "on values of 'lot' held out whole".</summary>
    public override string ToString() => Group is null ? "on rows held out one by one" : $"on values of '{Group}' held out whole";

    /// <summary>True when <paramref name="splits"/> are not all the same.</summary>
    public static bool Differ(IEnumerable<HeldOut> splits) => splits.Distinct().Skip(1).Any();
}
