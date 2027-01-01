namespace MLoop.Search.Trees;

/// <summary>What a trained forest computes, for a reader that writes it in another form.</summary>
/// <remarks>
/// From each of <see cref="Roots"/> a row goes to the next node when the feature the node asks of is at most its <see cref="Value"/>, else (a missing value too) to
/// its <see cref="Right"/>, until a node whose <see cref="Feature"/> is -1. The answer is the mean of those nodes' values.
/// </remarks>
public sealed record ForestNodes
{
    /// <summary>The node each tree starts at.</summary>
    public required int[] Roots { get; init; }

    /// <summary>The feature a node asks of; -1 for a leaf.</summary>
    public required int[] Feature { get; init; }

    /// <summary>The node after a node for a row that does not go to the next.</summary>
    public required int[] Right { get; init; }

    /// <summary>A node's threshold; a leaf's answer.</summary>
    public required float[] Value { get; init; }

    /// <summary>How far a share is held off 0 and 1 for its log-odds.</summary>
    public const double Edge = 1e-6;

    /// <summary>Whether the answer is the log-odds of the mean, held a millionth off 0 and 1, instead of the mean.</summary>
    public bool LogOdds { get; init; }
}
