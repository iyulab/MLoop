using MLoop.CLI;
using MLoop.CLI.Commands;
using MLoop.CLI.Infrastructure.Diagnostics;

namespace MLoop.Tests.Commands;

/// <summary>
/// The retraining loop is several commands, and each used to end without naming the next: <c>sample create</c> wrote
/// a file and said it was "ready for retraining", while plain <c>mloop train</c> reads only the original file again and
/// reports the same model. These pin the lines that carry a user from one command to the next.
/// </summary>
public class RetrainingLoopSeamTests
{
    private static readonly string Root = Path.Combine(Path.GetTempPath(), "mloop-seam-project");

    [Fact]
    public void The_retrain_line_reads_the_training_file_and_the_sample_together() =>
        Assert.Equal(
            "mloop train --data datasets/train.csv .mloop/samples/default-sample.csv",
            SampleCommand.RetrainCommandLine(
                Root, Path.Combine(Root, "datasets", "train.csv"), Path.Combine(Root, ".mloop", "samples", "default-sample.csv"), null, "default"));

    [Fact]
    public void A_weighted_sample_is_trained_with_its_weight_column() =>
        Assert.EndsWith(
            " --weight sample_weight",
            SampleCommand.RetrainCommandLine(Root, Path.Combine(Root, "datasets", "train.csv"), Path.Combine(Root, "s.csv"), "sample_weight", "default"),
            StringComparison.Ordinal);

    [Fact]
    public void A_named_model_is_retrained_under_its_name() =>
        Assert.EndsWith(
            " --name churn",
            SampleCommand.RetrainCommandLine(Root, Path.Combine(Root, "datasets", "train.csv"), Path.Combine(Root, "s.csv"), null, "churn"),
            StringComparison.Ordinal);

    [Fact]
    public void A_project_with_no_training_file_gets_a_placeholder_not_a_guess() =>
        Assert.StartsWith(
            "mloop train --data <training-file> ",
            SampleCommand.RetrainCommandLine(Root, null, Path.Combine(Root, "s.csv"), null, "default"),
            StringComparison.Ordinal);

    [Fact]
    public void A_path_with_a_space_is_quoted() =>
        Assert.Contains(
            "\"datasets/my train.csv\"",
            SampleCommand.RetrainCommandLine(Root, Path.Combine(Root, "datasets", "my train.csv"), Path.Combine(Root, "s.csv"), null, "default"),
            StringComparison.Ordinal);

    [Fact]
    public void A_second_file_given_to_train_as_an_argument_is_pointed_at_the_data_option()
    {
        var parsed = Program.BuildRootCommand().Parse(["train", "datasets/train.csv", ".mloop/samples/s.csv"]);

        Assert.NotEmpty(parsed.Errors);
        var hint = ParseFailureReport.SeveralDataFilesHint(parsed);
        Assert.NotNull(hint);
        Assert.Contains("--data", hint, StringComparison.Ordinal);
        Assert.Contains("mloop train --data datasets/train.csv .mloop/samples/s.csv", hint, StringComparison.Ordinal);
        Assert.Contains(hint, ParseFailureReport.Describe(parsed), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("train", "--no-such-option")]
    [InlineData("predict", "a.csv", "b.csv")]
    public void Other_parse_failures_carry_no_such_hint(params string[] args) =>
        Assert.Null(ParseFailureReport.SeveralDataFilesHint(Program.BuildRootCommand().Parse(args)));

    [Fact]
    public void A_better_candidate_is_pointed_at_promote_and_a_worse_production_at_rollback()
    {
        Assert.Contains("mloop promote exp-002", EvaluateCommand.NextAfterComparison(MLoop.Core.Evaluation.PairedVerdict.CandidateBetter, "exp-002", "exp-001", "default", isProduction: false));
        Assert.Contains("mloop promote exp-002 --name churn", EvaluateCommand.NextAfterComparison(MLoop.Core.Evaluation.PairedVerdict.CandidateBetter, "exp-002", "exp-001", "churn", isProduction: false));
        Assert.Contains("keep exp-001", EvaluateCommand.NextAfterComparison(MLoop.Core.Evaluation.PairedVerdict.BaselineBetter, "exp-002", "exp-001", "default", isProduction: false));
        Assert.Contains("mloop rollback --to exp-001", EvaluateCommand.NextAfterComparison(MLoop.Core.Evaluation.PairedVerdict.BaselineBetter, "exp-002", "exp-001", "default", isProduction: true));
        Assert.Null(EvaluateCommand.NextAfterComparison(MLoop.Core.Evaluation.PairedVerdict.CandidateBetter, "exp-002", "exp-001", "default", isProduction: true));
        Assert.Contains("more labelled rows", EvaluateCommand.NextAfterComparison(MLoop.Core.Evaluation.PairedVerdict.Indistinguishable, "exp-002", "exp-001", "default", isProduction: false));
    }

    [Fact]
    public void The_same_rows_line_names_the_new_experiment_against_production()
    {
        Assert.Equal("mloop evaluate exp-004 --against production", TrainPresenter.EvaluateAgainstProductionLine("exp-004", hasTestFile: true, "default"));
        Assert.Equal(
            "mloop evaluate exp-004 <labeled-file> --against production --name churn",
            TrainPresenter.EvaluateAgainstProductionLine("exp-004", hasTestFile: false, "churn"));
    }
}
