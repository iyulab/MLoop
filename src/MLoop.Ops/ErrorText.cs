using System.Text.RegularExpressions;

namespace MLoop.Ops;

/// <summary>An exception's message as it is told to a caller.</summary>
public static partial class ErrorText
{
    /// <summary><paramref name="message"/> without the name of a method's parameter, which .NET appends and no caller ever wrote.</summary>
    public static string Plain(string message) => ParameterSuffix().Replace(message, "");

    /// <summary>
    /// Whether <paramref name="ex"/> is a failure MLoop wrote the words for (its type is MLoop's): the message says the cause and what to do,
    /// and the library's exception under it adds only its own terms. A failure of a user's script is not: there the cause is the script's.
    /// </summary>
    public static bool IsOwn(Exception ex)
    {
        var assembly = ex.GetType().Assembly.GetName().Name;
        return assembly?.StartsWith("MLoop.", StringComparison.Ordinal) == true && assembly != "MLoop.Extensibility";
    }

    [GeneratedRegex(@" \(Parameter '[^']*'\)")]
    private static partial Regex ParameterSuffix();
}
