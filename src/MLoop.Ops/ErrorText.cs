using System.Text.RegularExpressions;

namespace MLoop.Ops;

/// <summary>An exception's message as it is told to a caller.</summary>
public static partial class ErrorText
{
    /// <summary><paramref name="message"/> without the name of a method's parameter, which .NET appends and no caller ever wrote.</summary>
    public static string Plain(string message) => ParameterSuffix().Replace(message, "");

    [GeneratedRegex(@" \(Parameter '[^']*'\)")]
    private static partial Regex ParameterSuffix();
}
