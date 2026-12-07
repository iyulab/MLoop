using System.CommandLine;
using System.CommandLine.Parsing;
using System.Globalization;

namespace MLoop.CLI.Infrastructure;

/// <summary>An option that counts something.</summary>
internal static class CountOption
{
    /// <summary>Refuses a number below 1 while the command line is read; what is no number is the parser's to report.</summary>
    public static Option<int> AtLeastOne(this Option<int> option)
    {
        option.Validators.Add(result =>
        {
            if (result.Tokens is [var token] && int.TryParse(token.Value, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var count) && count < 1)
                result.AddError($"{result.IdentifierToken?.Value ?? option.Name} takes a whole number of 1 or more, not {token.Value}.");
        });
        return option;
    }
}
