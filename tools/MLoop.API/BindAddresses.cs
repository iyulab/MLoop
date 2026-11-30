using Microsoft.Extensions.Configuration;
using MLoop.Core.Security;

namespace MLoop.API;

/// <summary>The addresses the server's configuration asks it to listen on, read before it listens.</summary>
public static class BindAddresses
{
    /// <summary>
    /// The configured addresses another machine can reach (<see cref="DefaultKeyExposure.ReachableFromElsewhere"/>).
    /// With no address configured the server listens on localhost, and the list is empty.
    /// </summary>
    public static IReadOnlyList<string> ReachableFromElsewhere(IConfiguration configuration)
    {
        var reachable = new List<string>();
        var urls = configuration["urls"];
        reachable.AddRange(DefaultKeyExposure.ReachableFromElsewhere(urls));

        // ASPNETCORE_HTTP_PORTS / ASPNETCORE_HTTPS_PORTS name ports only, and a port alone is bound on every address.
        // The server reads them only when no address is given.
        if (string.IsNullOrWhiteSpace(urls))
        {
            foreach (var (key, scheme) in new[] { ("http_ports", "http"), ("https_ports", "https") })
            {
                foreach (var port in (configuration[key] ?? "").Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                    reachable.Add($"{scheme}://*:{port}");
            }
        }

        foreach (var endpoint in configuration.GetSection("Kestrel:Endpoints").GetChildren())
            reachable.AddRange(DefaultKeyExposure.ReachableFromElsewhere(endpoint["Url"]));

        return reachable;
    }
}
