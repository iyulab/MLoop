using System.Text.RegularExpressions;
using YamlDotNet.Core;

namespace MLoop.Ops.Configuration;

/// <summary>An <c>mloop.yaml</c> that cannot be read. The message says where and what is wrong there, in the file's terms.</summary>
public sealed partial class UnreadableConfigException(YamlException cause) : InvalidOperationException(Describe(cause))
{
    private static string Describe(YamlException ex)
    {
        // The parser wraps the error of a value in one for each key above it; the innermost stands at the value itself.
        var at = ex;
        while (at.InnerException is YamlException inner)
            at = inner;
        var problem = Mismatch().Match(at.Message) is { Success: true } kinds
            ? $"{Form(kinds.Groups["expected"].Value)} belongs there, and the file has {Form(kinds.Groups["got"].Value)}"
            : at.InnerException is not null
                ? "the value is not of the kind its key takes (a number, true or false, a word)"
                : "the text is not valid YAML from there on (look at the indentation, the colons and the quotes)";
        return $"mloop.yaml cannot be read: line {at.Start.Line}, column {at.Start.Column}: {problem}.";
    }

    private static string Form(string parserEvent) => parserEvent switch
    {
        "MappingStart" => "a group of 'name: value' lines",
        "SequenceStart" => "a list",
        "Scalar" => "a single value",
        _ => "something else"
    };

    [GeneratedRegex("Expected '(?<expected>\\w+)', got '(?<got>\\w+)'")]
    private static partial Regex Mismatch();
}
