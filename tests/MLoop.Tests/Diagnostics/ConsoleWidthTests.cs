using System.Text;
using MLoop.CLI.Infrastructure.Diagnostics;
using Spectre.Console;

namespace MLoop.Tests.Diagnostics;

/// <summary>A console whose terminal states no width still writes its lines whole; one that states a width keeps it.</summary>
public sealed class ConsoleWidthTests
{
    private sealed class Output(StringWriter writer, int width) : IAnsiConsoleOutput
    {
        public TextWriter Writer => writer;
        public bool IsTerminal => false;
        public int Width => width;
        public int Height => 24;
        public void SetEncoding(Encoding encoding) { }
    }

    private static (IAnsiConsole Console, StringWriter Written) Of(int width)
    {
        var written = new StringWriter();
        return (AnsiConsole.Create(new AnsiConsoleSettings { Ansi = AnsiSupport.No, Out = new Output(written, width) }), written);
    }

    [Theory]
    [InlineData(-1)]   // TERM=linux with no terminal attached
    [InlineData(0)]
    public void WithoutAWidth_ALineIsWrittenWhole(int width)
    {
        var (console, written) = Of(width);

        ConsoleWidth.OrDefault(console).MarkupLine("a warning that says what is wrong with the data");

        Assert.Equal(ConsoleWidth.Default, console.Profile.Width);
        Assert.Equal("a warning that says what is wrong with the data", written.ToString().TrimEnd());
    }

    [Theory]
    [InlineData(30)]
    [InlineData(200)]
    public void AWidthTheTerminalStates_IsKept(int width) =>
        Assert.Equal(width, ConsoleWidth.OrDefault(Of(width).Console).Profile.Width);
}
