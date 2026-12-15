using System.Text.Json;

namespace MLoop.API.Tests;

/// <summary>
/// The tool and the server it starts say, where the .NET host reads it, that a newer major runtime will do. The setting was once
/// there and nested one level too deep, which the host passes over without a word.
/// </summary>
public sealed class RuntimeRollForwardTests
{
    [Theory]
    [InlineData("mloop")]
    [InlineData("MLoop.API")]
    public void The_built_program_starts_on_a_newer_major_runtime_when_its_own_is_absent(string program)
    {
        var path = Path.Combine(AppContext.BaseDirectory, program + ".runtimeconfig.json");
        using var config = JsonDocument.Parse(File.ReadAllText(path));

        var options = config.RootElement.GetProperty("runtimeOptions");

        Assert.Equal("Major", options.GetProperty("rollForward").GetString());
        Assert.False(options.TryGetProperty("runtimeOptions", out _), "nested runtimeOptions is not read by the host");
    }
}
