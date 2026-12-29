using Spectre.Console;

namespace MLoop.CLI.Infrastructure.Diagnostics;

/// <summary>
/// Gives a console a width when its terminal has none to state. With <c>TERM=linux</c> and no terminal attached - a container, a service, an
/// agent's shell - .NET answers a width of -1, for which Spectre has no fallback (it has one for 0): every line was cut to nothing or to <c>…</c>, and
/// <c>mloop train</c> showed neither its warnings nor its metrics.
/// </summary>
internal static class ConsoleWidth
{
    /// <summary>What Spectre and .NET take a stream that is not a terminal to be.</summary>
    internal const int Default = 80;

    /// <summary>The same console, with <see cref="Default"/> columns where it had no usable number; a width a terminal states is kept.</summary>
    public static IAnsiConsole OrDefault(IAnsiConsole console)
    {
        if (console.Profile.Width <= 0)
            console.Profile.Width = Default;
        return console;
    }
}
