using Microsoft.Extensions.Configuration;
using MLoop.API;

namespace MLoop.API.Tests;

/// <summary>
/// The server accepts the public default signing key only when no other machine can reach it. An address reaches the
/// server by several settings; each is read, so starting the API directly is held to the rule <c>mloop serve</c> is.
/// </summary>
public class BindAddressesTests
{
    private static IReadOnlyList<string> Reachable(params (string Key, string Value)[] settings) =>
        BindAddresses.ReachableFromElsewhere(new ConfigurationBuilder()
            .AddInMemoryCollection(settings.ToDictionary(s => s.Key, s => (string?)s.Value))
            .Build());

    [Fact]
    public void No_address_configured_is_localhost() => Assert.Empty(Reachable());

    [Fact]
    public void A_loopback_address_exposes_nothing() => Assert.Empty(Reachable(("urls", "http://localhost:5000;http://127.0.0.1:5001")));

    [Theory]
    [InlineData("http://0.0.0.0:5000")]
    [InlineData("http://+:80")]
    [InlineData("http://*:5000")]
    public void A_wildcard_address_is_reachable(string url) => Assert.Equal([url], Reachable(("urls", url)));

    [Fact]
    public void A_port_alone_is_bound_on_every_address() =>
        Assert.Equal(["http://*:8080", "https://*:8443"], Reachable(("http_ports", "8080"), ("https_ports", "8443")));

    /// <summary>The server ignores the port-only settings when an address is given, so they do not refuse a loopback bind.</summary>
    [Fact]
    public void A_port_setting_is_not_read_beside_an_address() =>
        Assert.Empty(Reachable(("urls", "http://localhost:5000"), ("http_ports", "8080")));

    [Fact]
    public void A_Kestrel_endpoint_is_read() =>
        Assert.Equal(
            ["http://0.0.0.0:7000"],
            Reachable(("Kestrel:Endpoints:Local:Url", "http://localhost:6000"), ("Kestrel:Endpoints:Lan:Url", "http://0.0.0.0:7000")));
}
