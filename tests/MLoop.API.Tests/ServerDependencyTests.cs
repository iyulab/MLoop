using System.Reflection;

namespace MLoop.API.Tests;

/// <summary>
/// The server and the command line are two hosts of the same libraries: what both do — train, evaluate, promote, export — lives in
/// MLoop.Ops and below, and neither host is a library of the other. The server referenced the CLI once, so it carried the CLI's
/// console and command classes. Read from the compiled assemblies, not from source text.
/// </summary>
public class ServerDependencyTests
{
    private static readonly string[] CommandLineOnly = ["mloop", "Spectre.Console", "System.CommandLine"];

    private static List<string> Violations(IEnumerable<string> references) => [.. references.Where(CommandLineOnly.Contains)];

    private static IEnumerable<string> References(Assembly assembly) => assembly.GetReferencedAssemblies().Select(r => r.Name!);

    [Fact]
    public void The_server_does_not_reference_the_command_line() =>
        Assert.Empty(Violations(References(typeof(CallerRateLimit).Assembly)));

    [Fact]
    public void The_lifecycle_library_references_neither_host()
    {
        var references = References(typeof(MLoop.Ops.Notices).Assembly).ToList();
        Assert.Empty(Violations(references));
        Assert.DoesNotContain("MLoop.API", references);
    }

    [Fact]
    public void The_check_sees_what_it_forbids()
    {
        var commandLine = References(typeof(MLoop.CLI.Commands.TokenCommand).Assembly).ToList();
        Assert.Contains("Spectre.Console", Violations(commandLine));
        Assert.Equal(["mloop"], Violations(["MLoop.Core", "mloop"]));
    }
}
