using System.Text.RegularExpressions;
using MLoop.CLI.Commands;
using MLoop.Core.Models;
using MLoop.Ops.Configuration;
using Spectre.Console;

namespace MLoop.Tests.Commands;

/// <summary>
/// The data summary <c>train</c> prints before it starts. Its row count was the number of lines after the header, so a file that
/// ended in blank lines said more rows than the label check beside it, which skips them, and than the loader reads.
/// </summary>
[Collection("FileSystem")]
public class TrainPresenterTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("mloop-train-presenter-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Summary(string csv)
    {
        var path = Path.Combine(_dir, "data.csv");
        File.WriteAllText(path, csv);
        return Shown(() => TrainPresenter.DisplayDataSummary(path, "y"));
    }

    private static string Shown(Action display)
    {
        var original = AnsiConsole.Console;
        var buffer = new StringWriter();
        try
        {
            AnsiConsole.Console = AnsiConsole.Create(new AnsiConsoleSettings { Out = new AnsiConsoleOutput(buffer), Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors });
            display();
            return buffer.ToString();
        }
        finally
        {
            AnsiConsole.Console = original;
        }
    }

    /// <summary>A result nothing grades is stated; the sign is for one that is low, or that a warning is about.</summary>
    [Theory]
    [InlineData("question-answering", "char_f1", 0.9867, false)]
    [InlineData("regression", "r_squared", 0.05, true)]
    [InlineData("regression", "r_squared", 0.95, null)]
    public void OnlyAResultThatIsLow_CarriesAWarningSign(string task, string metric, double value, bool? sign)
    {
        var shown = Shown(() => TrainPresenter.DisplayDiagnostics(
            new MLoop.Core.Diagnostics.PerformanceDiagnostics().Analyze(task, new Dictionary<string, double> { [metric] = value }, featureCount: 3, rowCount: 1000)));

        Assert.Equal(sign == true, shown.Contains("Performance Diagnostics", StringComparison.Ordinal));
        Assert.Equal(sign is null, shown.Length == 0);
        if (sign == false)
            Assert.Contains("0.9867", shown, StringComparison.Ordinal);
    }

    private static string Rows(string summary) => Regex.Match(summary, @"Rows\s*│\s*([\d,]+)").Groups[1].Value;

    [Fact]
    public void TheRowCount_SkipsTheBlankLinesOfATable()
    {
        Assert.Equal("3", Rows(Summary("x,y\n1,a\n2,b\n3,a\n")));
        Assert.Equal("3", Rows(Summary("x,y\n1,a\n2,b\n3,a\n\n\n")));
        Assert.Equal("3", Rows(Summary("x,y\n1,a\n\n2,b\n3,a\n")));
    }

    [Fact]
    public void TheFeatureCount_IsCalledWhatItIs_TheColumnsBesideTheLabelBeforeAnyExclusion()
    {
        var summary = Summary("x,z,y\n1,2,a\n3,4,b\n");

        Assert.Matches(@"Candidate features\s*│\s*2", summary);
        Assert.DoesNotMatch(@"│\s*Features\s*│", summary);
    }

    [Fact]
    public void TheValidatedLine_GivesTheScoreAndItsStandardError_BesideTheRowsOfTheTestTable()
    {
        var line = TrainPresenter.ValidatedLine(new ValidatedScore("r_squared", 0.4316, 0.1021, 5), 88);

        Assert.Contains("R SQUARED 0.4316 ± 0.102 (standard error over 5 folds)", line, StringComparison.Ordinal);
        Assert.Contains("one split of 88 rows", line, StringComparison.Ordinal);
    }

    [Fact]
    public void TheValidatedLine_NamesTheSpreadOfSlices_ForAHoldout_AndLeavesOutRowsItDoesNotKnow()
    {
        var line = TrainPresenter.ValidatedLine(new ValidatedScore("auc", 0.9, 0.01, 1), null);

        Assert.Contains("spread of the validation slices", line, StringComparison.Ordinal);
        Assert.DoesNotContain("one split of", line, StringComparison.Ordinal);
    }

    private static string Settings(ModelDefinition definition)
    {
        var original = AnsiConsole.Console;
        var buffer = new StringWriter();
        try
        {
            AnsiConsole.Console = AnsiConsole.Create(new AnsiConsoleSettings { Out = new AnsiConsoleOutput(buffer), Ansi = AnsiSupport.No, ColorSystem = ColorSystemSupport.NoColors, Interactive = InteractionSupport.No });
            AnsiConsole.Profile.Width = 240;
            TrainPresenter.DisplayTrainingConfig("pictures", "default", definition);
            return buffer.ToString();
        }
        finally
        {
            AnsiConsole.Console = original;
        }
    }

    [Theory]
    [InlineData("visits_*,id", null, @"Features\s*│\s*all but visits_\*, id\s")]
    [InlineData(null, "size", @"Features\s*│\s*only size\s")]
    [InlineData("id", "@few.txt", @"Features\s*│\s*only @few.txt but id\s")]
    public void TheSelectionOfFeatures_IsOneOfTheSettings(string? drop, string? keep, string line)
    {
        var selection = new MLoop.Core.Models.FeatureSelection { Drop = drop?.Split(',').ToList(), Keep = keep?.Split(',').ToList() };

        Assert.Matches(line, Settings(new ModelDefinition { Task = "regression", Label = "y", Features = selection }));
        Assert.DoesNotContain("Features", Settings(new ModelDefinition { Task = "regression", Label = "y" }), StringComparison.Ordinal);
    }

    [Fact]
    public void AnImageAnomalyRun_SaysWhatItHoldsOut_AndThatItHasNoLabelOrMetric()
    {
        var settings = Settings(new ModelDefinition { Task = "image-anomaly", Label = "", Training = new TrainingSettings { Metric = "auto" } });

        Assert.Matches(@"Test Split\s*│\s*10% of the pictures, held out of the bank", settings);
        Assert.Contains("none under 10 pictures", settings, StringComparison.Ordinal);
        Assert.Matches(@"Label Column\s*│\s*none — image-anomaly learns without one", settings);
        Assert.Matches(@"Metric\s*│\s*none — nothing is searched for", settings);
    }

    [Fact]
    public void ATableRun_KeepsItsLabel_SplitAndMetric()
    {
        var settings = Settings(new ModelDefinition { Task = "regression", Label = "price", Training = new TrainingSettings { Metric = "r_squared", TestSplit = 0.2 } });

        Assert.Matches(@"Label Column\s*│\s*price", settings);
        Assert.Matches(@"Test Split\s*│\s*20%", settings);
        Assert.Matches(@"Metric\s*│\s*r_squared", settings);
    }
}
