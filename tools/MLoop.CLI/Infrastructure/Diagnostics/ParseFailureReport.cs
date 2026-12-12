using System.CommandLine;
using System.CommandLine.Parsing;

namespace MLoop.CLI.Infrastructure.Diagnostics;

/// <summary>
/// The failure report for a command line that never reached a command — an unknown option, an
/// unknown command, a value the parser rejected.
/// </summary>
/// <remarks>
/// <para>
/// Every other structured-output guarantee in this assembly lives inside a command's action:
/// <see cref="JsonOutputScope"/> owns stdout for the scope's lifetime, and
/// <see cref="FailureReport"/> fans a reported failure out to whichever machine streams are open.
/// A parse failure happens <b>before</b> any of that exists — the action is never entered, so no
/// scope is ever constructed — which left it as the one <b>failure</b> exit where a consumer asking
/// for structured output got prose instead. Help and version requests are deliberately not that:
/// they clear the parse errors and never reach here, because output a caller asked for by name is
/// the answer rather than a diagnostic about a failure.
/// </para>
/// <para>
/// Two things were wrong at that exit, and they are separable. The usage text was written to
/// <b>stdout</b>, where a caller redirecting stdout collects it as if it were the command's answer;
/// usage is diagnostic output and belongs on stderr, while stdout stays reserved for what was asked
/// for. And a caller that asked for structured output got an empty stdout once that was corrected,
/// which fails a parser exactly as prose does — the same reasoning <see cref="JsonError"/> records
/// for action-level exits, applied one layer out.
/// </para>
/// <para>
/// The payload is the single-document envelope, never a command's own stream dialect, and that is
/// deliberate: this layer frequently does not know which command was meant (an unknown command name
/// is itself one of the failures it reports), so keying the shape on a command would mean guessing.
/// One envelope at one layer cannot drift; a per-command dialect here would reintroduce exactly the
/// call-site coupling the scopes were built to remove.
/// </para>
/// </remarks>
public static class ParseFailureReport
{
    /// <summary>
    /// Renders the parse failure: usage and the parser's own messages to stderr, and — when the
    /// caller asked for structured output — one JSON document to stdout.
    /// </summary>
    public static int Report(ParseResult parseResult, IReadOnlyList<string> args)
    {
        // The library's own rendering, redirected wholesale. Reusing it keeps the human-facing text
        // (usage, the suggestion list, localization) identical to every other help path instead of
        // reimplementing a second, poorer renderer that would drift from it.
        var rendered = new StringWriter();
        var exitCode = parseResult.Invoke(new InvocationConfiguration
        {
            Output = rendered,
            Error = rendered
        });
        Console.Error.Write(parseResult.Errors.Aggregate(rendered.ToString(), (text, error) => text.Replace(error.Message, MessageOf(error), StringComparison.Ordinal)));

        if (SeveralDataFilesHint(parseResult) is { } hint)
            Console.Error.WriteLine(hint);

        if (JsonError.WasRequested(args))
            JsonError.Emit(Describe(parseResult));

        // A parse failure is a failure even if the renderer reports otherwise.
        return exitCode == 0 ? 1 : exitCode;
    }

    /// <summary>
    /// Every parser message joined into one sentence. A single command line can fail several ways at
    /// once — an unknown command plus each of the options that command would have owned — and
    /// reporting only the first would name a cause the caller cannot act on alone.
    /// </summary>
    internal static string Describe(ParseResult parseResult) =>
        string.Join(" ", [.. parseResult.Errors.Select(MessageOf), .. NearestOptions(parseResult),
            .. SeveralDataFilesHint(parseResult) is { } hint ? [hint] : Array.Empty<string>()]);

    /// <summary>The parser's message, except where it names a .NET type: a value of the wrong kind is told by what the option takes.</summary>
    private static string MessageOf(ParseError error)
    {
        var (name, type, tokens) = error.SymbolResult switch
        {
            OptionResult option => (option.IdentifierToken?.Value ?? option.Option.Name, option.Option.ValueType, option.Tokens),
            ArgumentResult { Parent: OptionResult option } => (option.IdentifierToken?.Value ?? option.Option.Name, option.Option.ValueType, option.Tokens),
            ArgumentResult argument => ($"<{argument.Argument.Name}>", argument.Argument.ValueType, argument.Tokens),
            _ => ("", typeof(string), [])
        };
        if (name.Length == 0 || tokens.Count == 0 || type.FullName is not { } typeName || !error.Message.Contains(typeName.Split('`')[0], StringComparison.Ordinal))
            return error.Message;

        var kind = Nullable.GetUnderlyingType(type) ?? type;
        var takes = kind == typeof(int) || kind == typeof(long) ? "a whole number"
            : kind == typeof(double) || kind == typeof(float) || kind == typeof(decimal) ? "a number"
            : kind == typeof(DateTime) || kind == typeof(DateTimeOffset) || kind == typeof(DateOnly) ? "a date (2026-01-31)"
            : kind == typeof(bool) ? "true or false"
            : kind.IsEnum ? $"one of: {string.Join(", ", Enum.GetNames(kind))}"
            : "a value of another kind";
        return $"{name} takes {takes}, not '{string.Join(" ", tokens.Select(t => t.Value))}'.";
    }

    /// <summary>For each option the command does not have, the one of its options that is a slip of the finger away.</summary>
    private static IEnumerable<string> NearestOptions(ParseResult parseResult)
    {
        var names = parseResult.CommandResult.Command.Options.Where(o => !o.Hidden).Select(o => o.Name).ToList();
        foreach (var token in parseResult.UnmatchedTokens.Where(t => t.StartsWith("--", StringComparison.Ordinal)))
        {
            var nearest = names.Select(name => (name, distance: Distance(token, name))).OrderBy(n => n.distance).FirstOrDefault();
            if (nearest is { name: not null, distance: > 0 and <= 2 })
                yield return $"Did you mean {nearest.name} for {token}?";
        }
    }

    /// <summary>Edits (one letter added, dropped or changed) between two words.</summary>
    private static int Distance(string a, string b)
    {
        var row = Enumerable.Range(0, b.Length + 1).ToArray();
        for (var i = 1; i <= a.Length; i++)
        {
            var diagonal = row[0];
            row[0] = i;
            for (var j = 1; j <= b.Length; j++)
                (diagonal, row[j]) = (row[j], Math.Min(Math.Min(row[j], row[j - 1]) + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1)));
        }
        return row[b.Length];
    }

    /// <summary>
    /// <c>mloop train a.csv b.csv</c> — a second file given as an argument. The parser only says the second is
    /// unrecognized; training on several files is what <c>--data</c> is for, and a retraining set is exactly that case.
    /// </summary>
    internal static string? SeveralDataFilesHint(ParseResult parseResult)
    {
        if (parseResult.CommandResult.Command.Name != "train")
            return null;
        var extra = parseResult.UnmatchedTokens.Where(token => !token.StartsWith('-')).ToList();
        if (extra.Count == 0)
            return null;
        // The file the parser did take, so the line can be run as printed.
        var first = parseResult.CommandResult.Children.OfType<System.CommandLine.Parsing.ArgumentResult>()
            .SelectMany(argument => argument.Tokens).Select(token => token.Value).FirstOrDefault() ?? "<file>";
        return "mloop train takes one data file as an argument. To train on several files together, name them all "
            + $"with --data: mloop train --data {first} " + string.Join(" ", extra);
    }
}
