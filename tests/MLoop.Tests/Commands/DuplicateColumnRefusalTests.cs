using System.Globalization;
using System.Text;
using MLoop.Ops.ML;

namespace MLoop.Tests.Commands;

/// <summary>
/// A table with two columns of one name is refused before the search, naming the columns and their positions. Before, the search
/// ran to its end and the run was lost at the last step with "An item with the same key has already been added".
/// </summary>
public class DuplicateColumnRefusalTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mloop-dup-" + Guid.NewGuid().ToString("N"));

    public DuplicateColumnRefusalTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private string Write(string name, string text, Encoding? encoding = null)
    {
        var path = Path.Combine(_dir, name);
        File.WriteAllText(path, text, encoding ?? new UTF8Encoding(false));
        return path;
    }

    [Fact]
    public void TwoColumnsOfOneName_AreRefused_WithTheirPositions()
    {
        var path = Write("t.csv", "a,v,v,y\n1,2,3,yes\n");

        var refusal = TrainingInput.DuplicateColumnRefusal(path, "binary-classification");

        Assert.NotNull(refusal);
        Assert.Contains("'v' is columns 2, 3", refusal, StringComparison.Ordinal);
        Assert.Contains("t.csv", refusal, StringComparison.Ordinal);
    }

    [Fact]
    public void ThreeColumnsOfTwoNames_NameBoth()
    {
        var path = Write("t.csv", "a,v,v,w,w,y\n1,2,3,4,5,yes\n");

        var refusal = TrainingInput.DuplicateColumnRefusal(path, "regression")!;

        Assert.Contains("'v' is columns 2, 3", refusal, StringComparison.Ordinal);
        Assert.Contains("'w' is columns 4, 5", refusal, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("a,v,w,y\n1,2,3,yes\n")]                   // distinct
    [InlineData(",a,,y\n0,1,2,yes\n")]                     // an index column has no name, and may be there twice
    public void DistinctNames_AreNotRefused(string text) =>
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Write("ok.csv", text), "binary-classification"));

    /// <summary>A prediction finds its columns in either letter case, so a model trained on both cannot be given both.</summary>
    [Fact]
    public void NamesThatDifferOnlyInCase_AreOneName() =>
        Assert.Contains("'a' and 'A' are columns 1, 2", TrainingInput.DuplicateColumnRefusal(Write("t.csv", "a,A,y\n1,2,yes\n"), "binary-classification"), StringComparison.Ordinal);

    [Fact]
    public void KoreanNamesInCp949_AreComparedAsKorean_NotAsReplacementCharacters()
    {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        var cp949 = Encoding.GetEncoding(949);

        // two different names are not a pair, whatever their bytes look like when read as the wrong encoding
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Write("ko.csv", "엑스,제트,결과\n1,2,예\n", cp949), "binary-classification"));
        var refusal = TrainingInput.DuplicateColumnRefusal(Write("ko2.csv", "엑스,제트,엑스,결과\n1,2,3,예\n", cp949), "binary-classification");
        Assert.NotNull(refusal);
        Assert.Contains("'엑스' is columns 1, 3", refusal, StringComparison.Ordinal);
    }

    [Fact]
    public void ANameBrokenOverTwoLines_IsOneName_AndTheSameWordInTwoCompositionsIsOne()
    {
        var composed = "한글";
        var decomposed = composed.Normalize(NormalizationForm.FormD);

        Assert.NotNull(TrainingInput.DuplicateColumnRefusal(Write("b.csv", "\"더블\n유\",x,\"더블 유\"\n1,2,3\n"), "regression"));
        Assert.NotNull(TrainingInput.DuplicateColumnRefusal(Write("c.csv", $"{composed},x,{decomposed}\n1,2,3\n"), "regression"));
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Write("d.csv", "\"더블\n유\",x,\"더블 무\"\n1,2,3\n"), "regression"));
    }

    [Fact]
    public void ATabSeparatedFile_IsReadByTabs()
    {
        Assert.NotNull(TrainingInput.DuplicateColumnRefusal(Write("t.tsv", "a\tv\tv\ty\n1\t2\t3\tyes\n"), "regression"));
        // a comma inside a tab-separated name is not a separator
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Write("u.tsv", "a,b\ta\ty\n1\t2\tyes\n"), "regression"));
    }

    [Fact]
    public void ADirectoryTask_AnotherFormat_OrAMissingFile_IsNotThisCheck()
    {
        Assert.Null(TrainingInput.DuplicateColumnRefusal(_dir, "image-classification"));
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Write("t.json", "[]"), "regression"));
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Path.Combine(_dir, "nope.csv"), "regression"));
        Assert.Null(TrainingInput.DuplicateColumnRefusal(Write("empty.csv", ""), "regression"));
    }

    [Fact]
    public async Task TheTrainCommand_RefusesBeforeAnyTrial()
    {
        var original = Directory.GetCurrentDirectory();
        try
        {
            Directory.SetCurrentDirectory(_dir);
            var init = await CliRunner.RunAsync("init", "p", "--task", "binary-classification");
            Assert.True(init.ExitCode == 0, init.Stdout + init.Stderr);
            Directory.SetCurrentDirectory(Path.Combine(_dir, "p"));

            var csv = new StringBuilder("a,v,v,y\n");
            var rng = new Random(4);
            for (var i = 0; i < 100; i++)
                csv.Append(CultureInfo.InvariantCulture, $"{rng.NextDouble():F3},{rng.NextDouble():F3},{rng.NextDouble():F3},{(i % 2 == 0 ? "yes" : "no")}\n");
            await File.WriteAllTextAsync("datasets/train.csv", csv.ToString());

            var (exit, stdout, stderr) = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "10", "--max-trials", "3");

            Assert.Equal(1, exit);
            var all = string.Join(' ', (stdout + " " + stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
            Assert.Contains("'v' is columns 2, 3", all, StringComparison.Ordinal);
            Assert.Contains("Rename one of them", all, StringComparison.Ordinal);
            Assert.DoesNotContain("same key", all, StringComparison.Ordinal);
            Assert.False(Directory.Exists(Path.Combine("models", "default", "staging", "exp-001")), "no experiment was started");
        }
        finally
        {
            Directory.SetCurrentDirectory(original);
        }
    }

    [Fact]
    public async Task APredictionFile_WithTwoColumnsOfAFeatureName_IsRefused_NotAnsweredFromTheLastOfThem()
    {
        var original = Directory.GetCurrentDirectory();
        try
        {
            Directory.SetCurrentDirectory(_dir);
            Assert.Equal(0, (await CliRunner.RunAsync("init", "q", "--task", "binary-classification")).ExitCode);
            Directory.SetCurrentDirectory(Path.Combine(_dir, "q"));

            var rng = new Random(6);
            var train = new StringBuilder("a,v,y\n");
            for (var i = 0; i < 200; i++)
            {
                var v = rng.NextDouble();
                train.Append(CultureInfo.InvariantCulture, $"{rng.NextDouble():F3},{v:F3},{(v > 0.5 ? "yes" : "no")}\n");
            }
            await File.WriteAllTextAsync("datasets/train.csv", train.ToString());
            var trained = await CliRunner.RunAsync("train", "datasets/train.csv", "--label", "y", "--time", "10", "--max-trials", "3");
            Assert.True(trained.ExitCode == 0, trained.Stdout + trained.Stderr);

            await File.WriteAllTextAsync("datasets/new.csv", "a,v,v\n0.1,0.1,0.9\n0.2,0.9,0.1\n");
            var (exit, stdout, stderr) = await CliRunner.RunAsync("predict", "datasets/new.csv");

            Assert.Equal(1, exit);
            var all = string.Join(' ', (stdout + " " + stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
            Assert.Contains("'v' is columns 2, 3", all, StringComparison.Ordinal);
            Assert.Contains("Rename one of them", all, StringComparison.Ordinal);

            // the commands that score a labeled file load it in one place: each is refused the same way
            await File.WriteAllTextAsync("datasets/labeled.csv", "a,v,v,y\n0.1,0.9,0.1,yes\n0.2,0.1,0.9,no\n0.3,0.8,0.2,yes\n0.4,0.2,0.7,no\n");
            foreach (var args in new[]
            {
                new[] { "explain", "exp-001", "--data", "datasets/labeled.csv" },
                new[] { "threshold", "exp-001", "--precision", "0.9", "--data", "datasets/labeled.csv" },
                new[] { "calibrate", "exp-001", "--data", "datasets/labeled.csv", "--method", "platt" },
            })
            {
                var seen = await CliRunner.RunAsync(args);
                var text = string.Join(' ', (seen.Stdout + " " + seen.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
                Assert.True(seen.ExitCode == 1 && text.Contains("'v' is columns 2, 3", StringComparison.Ordinal), $"{args[0]}: {seen.ExitCode} {text}");
            }
        }
        finally
        {
            Directory.SetCurrentDirectory(original);
        }
    }
}
