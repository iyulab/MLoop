using MLoop.Ops.Configuration;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>A weight or a label no trainer can take is refused before the search, in the words of the table.</summary>
public sealed class TrainingInputRefusalTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("mloop-input-refusal-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string? WeightRefusal(string text, string weight = "w")
    {
        var path = Path.Combine(_dir, "t.csv");
        File.WriteAllText(path, text);
        return TrainingInput.WeightColumnRefusal(path, new ModelDefinition { Task = "regression", Label = "y", Weight = weight })?.Message;
    }

    [Theory]
    [InlineData("pro", "row 2 holds 'pro'")]
    [InlineData("-1", "row 2 holds '-1'")]
    [InlineData("NA", "row 2 holds 'NA'")]
    [InlineData("", "row 2 has none")]
    public void AWeightThatIsNoNumberOfZeroOrMore_IsNamedWithItsRow(string value, string says)
        => Assert.Contains(says, WeightRefusal($"x,w,y\n1,2,3\n1,{value},3\n"), StringComparison.Ordinal);

    [Fact]
    public void AWeightTheFileDoesNotHave_IsAnsweredWithItsColumns()
        => Assert.Contains("Available columns: x, w, y", WeightRefusal("x,w,y\n1,2,3\n", "weight"), StringComparison.Ordinal);

    [Fact]
    public void AWeightOfZeroInEveryRow_IsRefused()
        => Assert.Contains("zero in every row", WeightRefusal("x,w,y\n1,0,3\n1,0.0,3\n"), StringComparison.Ordinal);

    [Fact]
    public void NumbersAreTaken_AndARowWithoutALabelIsNotTrainedOn()
        => Assert.Null(WeightRefusal("x,w,y\n1,0,3\n1,1e-3,3\n1,,\n"));

    [Theory]
    [InlineData("'1', '1.0'", "0", "1", "1.0")]
    [InlineData("'good', 'Good'", "bad", "good", "Good")]
    [InlineData("'yes', '1'", "no", "yes", "1")]
    [InlineData("'no', '-'", "no", "yes", "-")]
    public void AClassWrittenInTwoWays_IsNamed(string says, params string[] values)
        => Assert.Contains($"in more than one way: {says}.", TrainingInput.BinaryLabelRefusal("binary-classification", "y", values)!.Message, StringComparison.Ordinal);

    [Fact]
    public void ZeroBesideMinusOne_IsAThirdValue()
        => Assert.NotNull(TrainingInput.BinaryLabelRefusal("binary-classification", "y", ["1", "0", "-1"]));

    [Fact]
    public void YesNoWordsWrittenSeveralWays_AreTwoClasses()
        => Assert.Null(TrainingInput.BinaryLabelRefusal("binary-classification", "y", ["yes", "Yes", "no"]));
}
