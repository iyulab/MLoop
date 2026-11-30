using System.Net;

namespace MLoop.Core.Security;

/// <summary>
/// Whether a server signing with <see cref="DevJwtDefaults.Key"/> would be reachable from another machine.
/// The default key is public — <c>mloop token</c> signs with it on any machine — so it is only an identity for callers
/// on the machine itself. The API (which knows its key and its addresses) refuses with <see cref="Refusal"/>;
/// <c>mloop serve</c> says the same sentence before it starts a server it knows will refuse.
/// </summary>
public static class DefaultKeyExposure
{
    /// <summary>
    /// Whether <paramref name="host"/> — the host part of a bind address — is reachable from this machine only:
    /// <c>localhost</c> or a loopback address. A wildcard (<c>*</c>, <c>+</c>, <c>0.0.0.0</c>, <c>::</c>) is not, and neither is
    /// any other name: a server binds a name it does not know to every address.
    /// </summary>
    public static bool IsLoopbackHost(string host)
    {
        var name = host.Trim().Trim('[', ']');
        if (name.Equals("localhost", StringComparison.OrdinalIgnoreCase))
            return true;
        return IPAddress.TryParse(name, out var address) && IPAddress.IsLoopback(address);
    }

    /// <summary>
    /// The addresses in <paramref name="urls"/> (separated by <c>;</c>, as <c>--urls</c> and <c>ASPNETCORE_URLS</c> take them)
    /// that another machine can reach. A Unix socket is local. An address that cannot be read counts as reachable.
    /// </summary>
    public static IReadOnlyList<string> ReachableFromElsewhere(string? urls)
    {
        var reachable = new List<string>();
        foreach (var url in (urls ?? "").Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var host = HostOf(url);
            if (host is null || !IsLoopbackHost(host))
                reachable.Add(url);
        }
        return reachable;
    }

    /// <summary>What the server says instead of starting. <paramref name="address"/> is the address as it was given.</summary>
    public static string Refusal(string address) =>
        $"Cannot serve on {address} with the default JWT key: the key is public, so anyone who can reach that address can "
        + "sign an admin token. Set Jwt:Key (for example the environment variable Jwt__Key, at least 32 characters) and "
        + "issue tokens with mloop token --key, or bind to localhost.";

    /// <summary>The host of a bind address such as <c>http://+:5000</c> or <c>http://[::1]:5000/</c>; <c>localhost</c> for a Unix socket; <c>null</c> when there is none to read.</summary>
    private static string? HostOf(string url)
    {
        var scheme = url.IndexOf("://", StringComparison.Ordinal);
        if (scheme < 0)
            return null;
        var rest = url[(scheme + 3)..];
        if (rest.StartsWith("unix:", StringComparison.OrdinalIgnoreCase))
            return "localhost";
        var end = rest.IndexOfAny(['/', '?', '#']);
        var authority = end < 0 ? rest : rest[..end];
        if (authority.StartsWith('['))
        {
            var close = authority.IndexOf(']');
            return close < 0 ? null : authority[..(close + 1)];
        }
        var port = authority.LastIndexOf(':');
        var host = port < 0 ? authority : authority[..port];
        return host.Length == 0 ? null : host;
    }
}
