using MLoop.Core.Evaluation;

namespace MLoop.Core.Tests.Evaluation;

/// <summary>The way an answer is decided today, read from a line and scored row by row.</summary>
public class PresentRuleTests
{
    private static PresentRule Read(string text, string task = "binary-classification")
    {
        Assert.True(PresentRule.TryParse(text, task, out var rule, out var problem), problem);
        return rule;
    }

    private static double[] Losses(PresentRule rule, string header, params string[] rows)
    {
        var names = header.Split(',');
        Assert.Null(rule.Problem(names[..^1]));
        var cells = rows.Select(r => r.Split(',')).ToList();
        return rule.Losses([.. cells.Select(c => rule.Reads(names).ToDictionary(n => n, n => c[Array.IndexOf(names, n)]))], [.. cells.Select(c => c[^1])]);
    }

    [Fact]
    public void ACondition_GivesItsClassWhereItHolds_AndTheOtherElsewhere()
    {
        var rule = Read("ng if press / heat > 0.5");

        Assert.Equal("ng", rule.Says);
        Assert.Equal(["press", "heat"], rule.Reads(["press", "heat", "y"]));
        Assert.Equal([0, 1, 0, 1], Losses(rule, "press,heat,y", "6,10,ng", "6,10,ok", "4,10,ok", "4,10,ng"));
    }

    [Theory]
    [InlineData("ng if a >= 2 and b < 1", new double[] { 0, 1, 1, 1 })]
    [InlineData("ng if a >= 2 or b < 1", new double[] { 0, 0, 0, 1 })]
    [InlineData("ng if a > 9 or a >= 2 and b < 1", new double[] { 0, 1, 1, 1 })]
    [InlineData("ng if (a + b) * 2 > 6", new double[] { 1, 0, 1, 1 })]
    public void Comparisons_AreJoinedByAndAndOr_AndBindsTighter(string text, double[] expected)
        => Assert.Equal(expected, Losses(Read(text), "a,b,y", "2,0,ng", "2,3,ng", "1,0,ng", "1,1,ng"));

    [Fact]
    public void AColumnOfWords_IsComparedAsText_AndANumberWithoutRegardToItsSpelling()
    {
        Assert.Equal([0, 0], Losses(Read("ng if machine == M3"), "machine,y", "m3,ng", "M1,ok"));
        Assert.Equal([0, 0], Losses(Read("1 if shift != 2"), "shift,y", "2.0,0", "1,1.0"));
    }

    [Fact]
    public void ARowTheRuleCannotAnswer_HasNoLoss()
    {
        var losses = Losses(Read("ng if a / b > 1"), "a,b,y", ",2,ng", "x,2,ng", "3,0,ng", "3,1,", "3,1,ng");
        Assert.Equal([double.NaN, double.NaN, double.NaN, double.NaN, 0], losses);
        // The missing cell cannot change what the other half decides.
        Assert.Equal([0, double.NaN], Losses(Read("ng if a > 1 or b > 1"), "a,b,y", ",2,ng", ",0,ng"));
    }

    [Fact]
    public void ARegressionsRule_IsTheExpressionThatGivesTheNumber()
        => Assert.Equal([0, 4], Losses(Read("1.5 * width + 1", "regression"), "width,y", "2,4", "2,6"));

    [Theory]
    [InlineData("a > 3", "binary-classification", "does not say which answer")]
    [InlineData("ng if a", "binary-classification", "is not one comparison")]
    [InlineData("ng if 1 < a < 3", "binary-classification", "is not one comparison")]
    [InlineData("ng if a > 3", "regression", "is a condition")]
    [InlineData("ng if a > 3", "multiclass-classification", "applies to binary-classification and regression")]
    public void ALineThatIsNoRule_IsRefusedWithWhatOneLooksLike(string text, string task, string expected)
    {
        Assert.False(PresentRule.TryParse(text, task, out _, out var problem));
        Assert.Contains(expected, problem, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("ng if presure > 3", "'presure'")]
    [InlineData("ng if 2 > 1", "reads no column")]
    [InlineData("ng if machine > M3", "'M3'")]
    public void ANameThatIsNoColumn_IsNamed(string text, string expected)
    {
        var problem = Read(text).Problem(["pressure", "machine"]);
        Assert.Contains(expected, problem, StringComparison.Ordinal);
        Assert.Contains("Columns: pressure, machine", problem, StringComparison.Ordinal);
    }
}
