using MLoop.Core.Models;

namespace MLoop.Core.Tests.Models;

/// <summary>
/// The input contract: an opaque string MLoop compares and never reads. Same → answered; different → refused; only one
/// side → answered and said; neither → as before contracts existed.
/// </summary>
public class InputContractTests
{
    [Fact]
    public void Neither_side_naming_one_is_not_a_check()
    {
        var check = InputContract.Compare(null, null);

        Assert.Equal(InputContractOutcome.NotUsed, check.Outcome);
        Assert.Null(check.RefusalFor("experiment exp-001"));
        Assert.Null(check.WarningFor("experiment exp-001"));
        Assert.Null(check.AsUnchecked);
    }

    [Fact]
    public void The_same_contract_is_answered_without_a_word()
    {
        var check = InputContract.Compare(" prep-v2 ", "prep-v2");

        Assert.Equal(InputContractOutcome.Same, check.Outcome);
        Assert.Null(check.RefusalFor("experiment exp-001"));
        Assert.Null(check.WarningFor("experiment exp-001"));
        Assert.Null(check.AsUnchecked);
    }

    [Theory]
    [InlineData("prep-v2", "prep-v1")]
    [InlineData("Prep-V1", "prep-v1")]   // the caller's string: a spelling MLoop folded together would be a match nobody declared
    public void A_different_contract_is_refused_naming_both(string requested, string trained)
    {
        var check = InputContract.Compare(requested, trained);

        Assert.Equal(InputContractOutcome.Different, check.Outcome);
        var refusal = check.RefusalFor("experiment exp-003");
        Assert.NotNull(refusal);
        Assert.Contains($"'{requested}'", refusal, StringComparison.Ordinal);
        Assert.Contains($"'{trained}'", refusal, StringComparison.Ordinal);
        Assert.Contains("experiment exp-003", refusal, StringComparison.Ordinal);
        Assert.Null(check.AsUnchecked);
    }

    [Fact]
    public void Rows_naming_a_contract_for_a_model_trained_without_one_are_answered_and_said()
    {
        // The reported accident: a model trained before contracts, fed rows of a new preparation. Refusing would cost every
        // prediction until a retrain; answering silently is the accident itself.
        var check = InputContract.Compare("prep-v2", null);

        Assert.Equal(InputContractOutcome.Unchecked, check.Outcome);
        Assert.Null(check.RefusalFor("experiment exp-001"));
        Assert.Contains("'prep-v2'", check.WarningFor("experiment exp-001"), StringComparison.Ordinal);
        Assert.Equal(new UncheckedInputContract("prep-v2", null), check.AsUnchecked);
    }

    [Fact]
    public void A_model_with_a_contract_asked_without_one_is_answered_and_said()
    {
        var check = InputContract.Compare("  ", "prep-v1");

        Assert.Equal(InputContractOutcome.Unchecked, check.Outcome);
        Assert.Contains("'prep-v1'", check.WarningFor("experiment exp-001"), StringComparison.Ordinal);
        Assert.Equal(new UncheckedInputContract(null, "prep-v1"), check.AsUnchecked);
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData("prep-v1", false)]
    [InlineData("", true)]
    [InlineData("   ", true)]
    [InlineData("a\tb", true)]
    public void Only_a_plain_name_is_recorded(string? contract, bool refused)
        => Assert.Equal(refused, InputContract.Refusal(contract, "--input-contract") is not null);

    [Fact]
    public void A_contract_longer_than_a_version_name_is_refused()
    {
        Assert.Null(InputContract.Refusal(new string('v', InputContract.MaxLength), "inputContract"));
        Assert.Contains("inputContract", InputContract.Refusal(new string('v', InputContract.MaxLength + 1), "inputContract"), StringComparison.Ordinal);
    }
}
