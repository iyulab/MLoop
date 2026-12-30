namespace MLoop.Ops.FileSystem;

/// <summary>
/// What an experiment's test rows are to its model: more rows of the same table, rows of groups it has not seen
/// (<see cref="ExperimentConfig.SplitGroup"/>), or rows of a later time (<see cref="ExperimentConfig.SplitTime"/>). The companion of
/// <see cref="Weighting"/>, asked in the same places — ranking, <c>compare</c>, automatic promotion: a score by row is the higher one wherever a
/// model can learn a group's fingerprint or fill in a moment from those around it, so compared with each other, the model of the split that
/// leaks would stay in production however much better its successor is.
/// </summary>
public sealed record HeldOut
{
    private HeldOut(string? group, string? time) => (Group, Time) = (group, time);

    /// <summary>The column whose values were held out whole; <c>null</c> when they were not.</summary>
    public string? Group { get; }

    /// <summary>The column by whose time the latest rows were held out; <c>null</c> when the split did not look at time.</summary>
    public string? Time { get; }

    /// <summary>Whether the rows were held out one by one.</summary>
    public bool IsByRow => Group is null && Time is null;

    /// <summary>The split of an experiment that recorded <paramref name="splitGroup"/> or <paramref name="splitTime"/> (neither means by row).</summary>
    public static HeldOut By(string? splitGroup, string? splitTime = null) => new(Named(splitGroup), Named(splitTime));

    private static string? Named(string? column) => string.IsNullOrWhiteSpace(column) ? null : column.Trim();

    /// <summary>Same split: both by row, or both by one column in one way — compared without case, as <see cref="Weighting"/> does.</summary>
    public bool Equals(HeldOut? other)
        => other is not null && string.Equals(Group, other.Group, StringComparison.OrdinalIgnoreCase) && string.Equals(Time, other.Time, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc />
    public override int GetHashCode()
        => HashCode.Combine(StringComparer.OrdinalIgnoreCase.GetHashCode(Group ?? string.Empty), StringComparer.OrdinalIgnoreCase.GetHashCode(Time ?? string.Empty));

    /// <summary>"on rows held out one by one", "on values of 'lot' held out whole" or "on the latest rows by 'day'".</summary>
    public override string ToString() => Group is not null ? $"on values of '{Group}' held out whole"
        : Time is not null ? $"on the latest rows by '{Time}'"
        : "on rows held out one by one";

    /// <summary>True when <paramref name="splits"/> are not all the same.</summary>
    public static bool Differ(IEnumerable<HeldOut> splits) => splits.Distinct().Skip(1).Any();
}
