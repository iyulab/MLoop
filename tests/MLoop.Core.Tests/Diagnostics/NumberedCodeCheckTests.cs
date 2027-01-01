using System.Globalization;
using MLoop.Core.Diagnostics;

namespace MLoop.Core.Tests.Diagnostics;

public sealed class NumberedCodeCheckTests : IDisposable
{
    private readonly string _file = Path.Combine(Path.GetTempPath(), "mloop-code-" + Guid.NewGuid().ToString("N") + ".csv");

    public void Dispose() => File.Delete(_file);

    // A shop of two hundred, numbered in no order of what it sells; an amount whose size tells the label; and noise.
    private IReadOnlyList<NumberedCodeFinding> Find(string task, Func<double, double, double, string> label, int rows = 3000, params string[] skip)
    {
        var rng = new Random(3);
        var effects = Enumerable.Range(0, 200).Select(_ => rng.NextDouble()).ToArray();
        var lines = new List<string> { "shop,amount,noise,y" };
        for (int i = 0; i < rows; i++)
        {
            var (shop, amount) = (rng.Next(200), rng.Next(200));
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{1000 + (shop * 7)},{amount},{rng.Next(200)},{label(effects[shop], amount / 200.0, rng.NextDouble())}"));
        }
        File.WriteAllLines(_file, lines);
        return NumberedCodeCheck.Find(_file, "y", task, skip);
    }

    public static TheoryData<string> Tasks => ["binary-classification", "multiclass-classification", "regression"];

    private static string Label(string task, double level) => task switch
    {
        "regression" => level.ToString("F4", CultureInfo.InvariantCulture),
        "binary-classification" => level > 0.5 ? "yes" : "no",
        _ => level > 0.66 ? "high" : level > 0.33 ? "middle" : "low",
    };

    [Theory]
    [MemberData(nameof(Tasks))]
    public void AShopWrittenAsANumber_IsNamed_AndAnAmountIsNot(string task)
    {
        var found = Assert.Single(Find(task, (shop, amount, noise) => Label(task, (0.45 * shop) + (0.45 * amount) + (0.1 * noise))));

        Assert.Equal(("shop", 200), (found.Column, found.Distinct));
        Assert.True(found.ByValue > found.BySize + 0.03, $"{found.ByValue} by value, {found.BySize} by size");
    }

    [Theory]
    [MemberData(nameof(Tasks))]
    public void NumbersThatTellNothing_AreNotNamed(string task)
        => Assert.Empty(Find(task, (_, _, noise) => Label(task, noise)));

    [Fact]
    public void AColumnThatIsSkipped_OrHasTooFewRowsAValue_IsNotNamed()
    {
        Assert.Empty(Find("binary-classification", (shop, _, _) => Label("binary-classification", shop), skip: "SHOP"));
        Assert.Empty(Find("binary-classification", (shop, _, _) => Label("binary-classification", shop), rows: 400));
    }

    /// <summary>Twenty rows of each of a hundred problems: the size of a problem names it, and so does every other measure of it. None of them is a code.</summary>
    [Fact]
    public void MeasuresThatRepeatTogether_AreNotNamed()
    {
        var rng = new Random(5);
        var problems = Enumerable.Range(0, 100).Select(_ => (Sizes: Enumerable.Range(0, 5).Select(_ => rng.Next(100_000)).ToArray(), Hard: rng.NextDouble())).ToArray();
        File.WriteAllLines(_file, Enumerable.Range(0, 2000).Select(i => problems[i % 100])
            .Select(p => string.Create(CultureInfo.InvariantCulture, $"{string.Join(',', p.Sizes)},{p.Hard + (0.1 * rng.NextDouble()):F4}")).Prepend("a,b,c,d,e,y"));

        Assert.Empty(NumberedCodeCheck.Find(_file, "y", "regression"));
    }

    [Fact]
    public void AFileItCannotRead_SaysNothing()
    {
        Assert.Empty(NumberedCodeCheck.Find(_file, "y", "regression"));
        Assert.Empty(Find("clustering", (shop, _, _) => Label("regression", shop)));
    }
}
