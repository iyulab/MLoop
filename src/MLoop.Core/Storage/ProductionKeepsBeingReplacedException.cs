namespace MLoop.Core.Storage;

/// <summary>
/// The production model was replaced under every read of it for several seconds, so no read was of one model. Nothing is wrong with the
/// project or the request: the same question can be answered a moment later.
/// </summary>
public sealed class ProductionKeepsBeingReplacedException(string message) : IOException(message)
{
    /// <summary>How long to wait before asking again.</summary>
    public static readonly TimeSpan RetryAfter = TimeSpan.FromSeconds(1);
}
