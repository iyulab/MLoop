using System.Text.Json;
using MLoop.Core.Storage;

namespace MLoop.API;

/// <summary>
/// The claim this server holds on its project for as long as it runs: a project has one server. The job store cannot tell a job the
/// previous server left running from one another server is running now (it marks the job interrupted), and every server's runner takes the
/// queued jobs — so a second server on the same project would fail the first's running job and train its queued ones again.
/// </summary>
/// <remarks>
/// The claim is an operating-system file lock (<see cref="ExclusiveFileLock"/>, <c>.mloop/temp/locks/serve.lock</c>), so a server that
/// dies releases it with its process; <c>serve.json</c> beside it says which process holds it, for the refusal to name.
/// </remarks>
public sealed class ServeInstance : IDisposable
{
    /// <summary>The name of the project's server lock (<see cref="ExclusiveFileLock.PathFor"/>).</summary>
    public const string LockName = "serve";

    private ExclusiveFileLock? _lock;

    private ServeInstance(ExclusiveFileLock? held) => _lock = held;

    /// <summary>Where the holder of the claim is described: <c>.mloop/temp/locks/serve.json</c>.</summary>
    public static string HolderPath(string projectRoot) =>
        Path.Combine(Path.GetDirectoryName(ExclusiveFileLock.PathFor(projectRoot, LockName))!, LockName + ".json");

    /// <summary>Claims <paramref name="projectRoot"/> for this process; refused when another server holds it.</summary>
    /// <param name="projectRoot">The project this server serves.</param>
    /// <param name="urls">Where this server listens, as it was told (<c>--urls</c>); null when it was not.</param>
    /// <exception cref="InvalidOperationException">Another server holds the project; the message names it when it can.</exception>
    public static ServeInstance Claim(string projectRoot, string? urls)
    {
        var held = ExclusiveFileLock.TryAcquire(ExclusiveFileLock.PathFor(projectRoot, LockName))
            ?? throw new InvalidOperationException(
                $"Another mloop serve already serves this project{Describe(HolderPath(projectRoot))}. A project has one server — it runs the " +
                "project's training jobs and recovers them after a restart. Send requests to that server, or stop it first.");
        var holder = new Holder(Environment.ProcessId, urls, DateTimeOffset.UtcNow);
        AtomicFile.WriteAllText(HolderPath(projectRoot), JsonSerializer.Serialize(holder, JsonOptions));
        return new ServeInstance(held);
    }

    /// <summary>
    /// A server that does not claim its project — for a host that runs several servers over one project on purpose, as tests do to vary
    /// one setting. A deployment never uses it.
    /// </summary>
    public static ServeInstance WithoutClaim() => new(held: null);

    /// <summary>Lets go of the project.</summary>
    public void Dispose()
    {
        _lock?.Dispose();
        _lock = null;
    }

    private static string Describe(string holderPath)
    {
        try
        {
            if (JsonSerializer.Deserialize<Holder>(File.ReadAllText(holderPath), JsonOptions) is { } h)
                return $" (process {h.ProcessId}{(h.Urls is null ? "" : $", {h.Urls}")}, since {h.Since:yyyy-MM-dd HH:mm:ss}Z)";
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            // The holder may be writing it this moment, or an older server never did: the refusal stands without the name.
        }
        return "";
    }

    private static readonly JsonSerializerOptions JsonOptions = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, WriteIndented = true };

    private sealed record Holder(int ProcessId, string? Urls, DateTimeOffset Since);
}
