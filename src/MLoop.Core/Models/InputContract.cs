namespace MLoop.Core.Models;

/// <summary>
/// The input contract of a model: an opaque string the caller attaches when it trains (which version of its own input
/// preparation the rows were made with) and again when it asks for predictions. MLoop knows no meaning in it — only
/// whether two are the same. A model fed rows prepared another way answers without error and answers wrongly, so a
/// prediction that names a contract the model was not trained on is refused, and one that cannot be compared is
/// answered with a warning rather than silently.
/// </summary>
/// <remarks>
/// The one place the comparison is made: <c>mloop predict</c> and <c>POST /predict</c> both read it. Comparison is
/// ordinal on the trimmed value — the string is the caller's, and a spelling MLoop folded together would be a match the
/// caller never declared.
/// </remarks>
public static class InputContract
{
    /// <summary>The longest contract accepted, in characters: a version name, not a document.</summary>
    public const int MaxLength = 200;

    /// <summary>The contract as stored and compared: trimmed, and <c>null</c> when nothing was given.</summary>
    public static string? Normalize(string? contract)
        => string.IsNullOrWhiteSpace(contract) ? null : contract.Trim();

    /// <summary>Why <paramref name="contract"/> cannot be recorded, or <c>null</c>. <paramref name="source"/> names where it came from (an option or a field).</summary>
    public static string? Refusal(string? contract, string source)
    {
        var value = Normalize(contract);
        if (value is null)
            return contract is null ? null : $"{source}: the input contract is empty; give a version name, or leave it out.";
        if (value.Length > MaxLength)
            return $"{source}: the input contract is {value.Length} characters long; at most {MaxLength} are kept.";
        return value.Any(char.IsControl)
            ? $"{source}: the input contract contains a control character; use a plain version name."
            : null;
    }

    /// <summary>How a prediction's contract stands against the contract of the model that answers it.</summary>
    public static InputContractCheck Compare(string? requested, string? trained)
    {
        var asked = Normalize(requested);
        var model = Normalize(trained);
        if (asked is null && model is null)
            return new InputContractCheck(InputContractOutcome.NotUsed, null, null);
        if (asked is null || model is null)
            return new InputContractCheck(InputContractOutcome.Unchecked, asked, model);
        return string.Equals(asked, model, StringComparison.Ordinal)
            ? new InputContractCheck(InputContractOutcome.Same, asked, model)
            : new InputContractCheck(InputContractOutcome.Different, asked, model);
    }
}

/// <summary>The outcome of <see cref="InputContract.Compare"/>.</summary>
public enum InputContractOutcome
{
    /// <summary>Neither the prediction nor the model names a contract: nothing to compare, as before contracts existed.</summary>
    NotUsed,

    /// <summary>Both name the same contract.</summary>
    Same,

    /// <summary>Both name one, and they differ: the rows were prepared for another model. The prediction is refused.</summary>
    Different,

    /// <summary>Only one side names a contract: the prediction is answered, and the answer says it could not be checked.</summary>
    Unchecked,
}

/// <summary>A prediction's contract against the answering model's (<see cref="InputContract.Compare"/>).</summary>
/// <param name="Outcome">Whether the two can be compared, and how they compare.</param>
/// <param name="Requested">The contract the prediction named; <c>null</c> when it named none.</param>
/// <param name="Trained">The contract the model was trained with; <c>null</c> when it was trained without one.</param>
public sealed record InputContractCheck(InputContractOutcome Outcome, string? Requested, string? Trained)
{
    /// <summary>Why the prediction is refused, or <c>null</c> when it is answered. <paramref name="model"/> names the model that would have answered ("experiment exp-003").</summary>
    public string? RefusalFor(string model)
        => Outcome == InputContractOutcome.Different
            ? $"The rows were prepared under input contract '{Requested}', but {model} was trained under '{Trained}': " +
              "its answers to them would be wrong without an error. Prepare the rows under its contract, or predict with an experiment trained under yours."
            : null;

    /// <summary>
    /// What an answer reports as <c>inputContractUnchecked</c> (<c>POST /predict</c>, <c>mloop predict --json</c>): the two
    /// contracts when only one side named one, otherwise <c>null</c> — absent from the answer.
    /// </summary>
    public UncheckedInputContract? AsUnchecked
        => Outcome == InputContractOutcome.Unchecked ? new UncheckedInputContract(Requested, Trained) : null;

    /// <summary>The warning an answered prediction carries when the contract could not be checked, or <c>null</c>.</summary>
    public string? WarningFor(string model)
        => Outcome != InputContractOutcome.Unchecked
            ? null
            : Requested is not null
                ? $"Input contract not checked: the rows name '{Requested}', but {model} was trained without one, so whether they were prepared as it expects is unknown."
                : $"Input contract not checked: {model} was trained under '{Trained}', but the request names no contract, so whether the rows were prepared that way is unknown.";
}

/// <summary>
/// An answer whose input contract could not be checked: only one of the prediction and the answering experiment names one.
/// </summary>
/// <param name="Requested">The contract the prediction named; absent when it named none.</param>
/// <param name="Trained">The contract the answering experiment was trained under; absent when it was trained without one.</param>
public sealed record UncheckedInputContract(
    [property: System.Text.Json.Serialization.JsonPropertyName("requested")] string? Requested,
    [property: System.Text.Json.Serialization.JsonPropertyName("trained")] string? Trained);
