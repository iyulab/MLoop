using MLoop.Core.Security;

namespace MLoop.Core.Tests.Security;

/// <summary>
/// The default signing key is public, so it is an identity only for callers on the machine itself. These pin which
/// bind addresses count as "this machine only" — the question the server asks before it accepts that key.
/// </summary>
public class DefaultKeyExposureTests
{
    [Theory]
    [InlineData("localhost")]
    [InlineData("LOCALHOST")]
    [InlineData("127.0.0.1")]
    [InlineData("127.8.9.10")]
    [InlineData("::1")]
    [InlineData("[::1]")]
    public void A_loopback_host_is_this_machine_only(string host) => Assert.True(DefaultKeyExposure.IsLoopbackHost(host));

    [Theory]
    [InlineData("0.0.0.0")]
    [InlineData("::")]
    [InlineData("[::]")]
    [InlineData("*")]
    [InlineData("+")]
    [InlineData("192.168.0.12")]
    [InlineData("api.example.com")]
    [InlineData("localhost.example.com")]
    [InlineData("")]
    public void Any_other_host_can_be_reached_from_elsewhere(string host) => Assert.False(DefaultKeyExposure.IsLoopbackHost(host));

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("http://localhost:5000")]
    [InlineData("http://127.0.0.1:5000;https://[::1]:5001/")]
    [InlineData("http://unix:/tmp/mloop.sock")]
    public void Addresses_on_this_machine_expose_nothing(string? urls) => Assert.Empty(DefaultKeyExposure.ReachableFromElsewhere(urls));

    [Theory]
    [InlineData("http://0.0.0.0:5000", "http://0.0.0.0:5000")]
    [InlineData("http://+:80", "http://+:80")]
    [InlineData("http://*:8080", "http://*:8080")]
    [InlineData("http://[::]:5000", "http://[::]:5000")]
    [InlineData("http://localhost:5000;http://10.0.0.4:5000", "http://10.0.0.4:5000")]
    [InlineData("not an address", "not an address")]
    [InlineData("http://:5000", "http://:5000")]
    public void A_reachable_address_is_named_as_it_was_given(string urls, string expected) =>
        Assert.Equal([expected], DefaultKeyExposure.ReachableFromElsewhere(urls));

    [Fact]
    public void The_refusal_names_the_address_and_both_ways_out()
    {
        var refusal = DefaultKeyExposure.Refusal("http://0.0.0.0:8080");

        Assert.Contains("http://0.0.0.0:8080", refusal, StringComparison.Ordinal);
        Assert.Contains("Jwt__Key", refusal, StringComparison.Ordinal);
        Assert.Contains("localhost", refusal, StringComparison.Ordinal);
    }
}
