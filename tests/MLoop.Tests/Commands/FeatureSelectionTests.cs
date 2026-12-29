using System.Globalization;
using System.Text;
using System.Text.Json;
using MLoop.Core.Models;
using MLoop.Ops.Configuration;

namespace MLoop.Tests.Commands;

/// <summary>
/// A feature selection is kept as it was written — names, patterns, list files — and read against the columns of the file a training is
/// given. One line says what a table of many like-named columns would otherwise need a line each for, and a column that joins the group
/// later is under the same policy.
/// </summary>
[Collection("FileSystem")]
public sealed class FeatureSelectionTests : IDisposable
{
    private static readonly string[] Columns = ["id", "visits_2023", "visits_2024", "Visits_total", "size", "y"];

    private readonly string _originalDirectory = Directory.GetCurrentDirectory();
    private readonly string _workspace = Path.Combine(Path.GetTempPath(), "mloop-fsel-" + Guid.NewGuid().ToString("N"));

    public FeatureSelectionTests()
    {
        Directory.CreateDirectory(_workspace);
        Directory.SetCurrentDirectory(_workspace);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); } catch { Directory.SetCurrentDirectory(Path.GetTempPath()); }
        try { Directory.Delete(_workspace, recursive: true); } catch { /* a locked temp dir is not a test failure */ }
    }

    private FeatureSelection.Reading Read(string[]? drop, string[]? keep) =>
        new FeatureSelection { Drop = drop?.ToList(), Keep = keep?.ToList() }.Read(Columns, _workspace, ["y", null]);

    [Theory]
    [InlineData("visits_*", null, "visits_2023,visits_2024", "")]
    [InlineData("*", null, "id,visits_2023,visits_2024,Visits_total,size", "")]
    [InlineData(null, "size", "id,visits_2023,visits_2024,Visits_total", "")]
    [InlineData("visits_2023", "size,visits_*", "id,visits_2023,Visits_total", "")]
    [InlineData("ID,size,z*", null, "size", "ID,z*")]
    public void A_selection_reads_names_and_patterns_and_never_takes_the_label(string? drop, string? keep, string excluded, string unmatched)
    {
        var reading = Read(drop?.Split(','), keep?.Split(','));

        Assert.Equal(excluded, string.Join(',', reading.Excluded));
        Assert.Equal(unmatched, string.Join(',', reading.Unmatched));
    }

    [Fact]
    public void A_list_file_holds_names_and_patterns_one_a_line()
    {
        File.WriteAllText("cols.txt", "# what came from the visits\nvisits_*\n\n  id  \n");

        Assert.Equal(["id", "visits_2023", "visits_2024"], Read(["@cols.txt"], null).Excluded);
        Assert.Contains("missing.txt", Assert.Throws<InvalidOperationException>(() => Read(["@missing.txt"], null)).Message);
        Assert.Equal(["@handle"], new FeatureSelection { Drop = [@"\@handle"] }.Read(["@handle", "b"], _workspace, []).Excluded);
    }

    [Fact]
    public void Names_are_compared_as_text_whatever_the_file_that_lists_them_is_written_in()
    {
        Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
        string[] columns = ["무게", "높이".Normalize(NormalizationForm.FormD), "방문_1", "y"];
        File.WriteAllText("cp949.txt", "무게\n방문_*\n", Encoding.GetEncoding(949));
        File.WriteAllText("jamo.txt", "무게\n방문_*\n".Normalize(NormalizationForm.FormD));

        foreach (var list in new[] { "@cp949.txt", "@jamo.txt" })
        {
            var reading = new FeatureSelection { Drop = [list] }.Read(columns, _workspace, []);
            Assert.Equal(["무게", "방문_1"], reading.Excluded);
            Assert.Empty(reading.Unmatched);
        }

        // The column is named as the file has it.
        Assert.Equal([columns[1]], new FeatureSelection { Drop = ["높이"] }.Read(columns, _workspace, []).Excluded);
    }

    [Fact]
    public async Task The_selection_of_the_project_needs_no_model_of_the_default_name()
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y", "--name", "churn");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        Assert.DoesNotContain("default:", await File.ReadAllTextAsync("mloop.yaml"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(1, "visits_a"));

        var run = await CliRunner.RunAsync("features", "select", "--drop", "*_a", "--all-models", "--json");

        Assert.True(run.ExitCode == 0, run.Stdout + run.Stderr);
        using var answer = JsonDocument.Parse(run.Stdout);
        Assert.Equal("visits_a", Assert.Single(answer.RootElement.GetProperty("ignored").EnumerateArray()).GetString());
        Assert.Equal(1, (await CliRunner.RunAsync("features", "select", "--drop", "*_a")).ExitCode);
    }

    [Theory]
    [InlineData(",", true, "names no column")]
    [InlineData(",", false, "names no column")]
    [InlineData("@none.txt", true, "names no feature")]
    [InlineData("y", true, "names no feature")]
    [InlineData("visits_*", true, "also dropped (visits_*)")]
    public async Task A_selection_that_would_leave_no_feature_is_refused(string keep, bool withData, string why)
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        foreach (var file in Directory.GetFiles("datasets")) File.Delete(file);
        if (withData) await File.WriteAllTextAsync("datasets/train.csv", Table(1, "visits_a"));
        await File.WriteAllTextAsync("none.txt", "gone\n");
        await RunAsync("features", "select", "--drop", "visits_*");
        var before = await File.ReadAllTextAsync("mloop.yaml");

        var run = await CliRunner.RunAsync("features", "select", "--keep", keep);

        Assert.Equal(1, run.ExitCode);
        Assert.Contains(why, string.Join(' ', (run.Stdout + run.Stderr).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
        Assert.Equal(before, await File.ReadAllTextAsync("mloop.yaml"));
    }

    [Fact]
    public void A_models_own_selection_stands_in_place_of_the_projects()
    {
        var config = new MLoopConfig
        {
            Features = new() { Drop = ["visits_*"] },
            Models = new()
            {
                ["shared"] = new() { Task = "regression", Label = "y" },
                ["own"] = new() { Task = "regression", Label = "y", Features = new() { Drop = ["id"] } },
                ["none"] = new() { Task = "regression", Label = "y", Features = new() },
            },
        };

        FeatureSelection? Of(string model) =>
            ModelTrainingConfig.From(new ConfigMerger().GetEffectiveModelDefinition(config, model), model, "train.csv", 60, 0.2).Features;

        Assert.Equal(["visits_*"], Of("shared")!.Drop);
        Assert.Equal(["id"], Of("own")!.Drop);
        Assert.Null(Of("none")!.Drop);
    }

    [Theory]
    [InlineData("# top\nproject: p\nmodels:\n  default:\n    task: regression\n    label: y\n\n# the data\ndata:\n  train: t.csv\n")]
    [InlineData("# top\nproject: p\nfeatures:\n  drop:\n  - old\n\n# the data\ndata:\n  train: t.csv")]
    public void The_projects_selection_is_written_on_its_own_lines(string yaml)
    {
        var edited = MLoopYamlEdit.SetTopLevelBlock(yaml, "features", "features:\n  drop:\n  - visits_*\n");

        Assert.Contains("features:\n  drop:\n  - visits_*\n", edited);
        Assert.DoesNotContain("old", edited);
        Assert.Contains("# top\n", edited);
        Assert.Contains("# the data\ndata:\n  train: t.csv\n", edited + "\n");
        Assert.DoesNotContain("features", MLoopYamlEdit.SetTopLevelBlock(edited, "features", null));
    }

    private static string Table(int seed, params string[] visits)
    {
        var rng = new Random(seed);
        var text = new StringBuilder($"size,rooms,{string.Join(',', visits)},y\n");
        for (var i = 0; i < 200; i++)
        {
            var (size, rooms) = (rng.NextDouble() * 10, rng.Next(1, 6));
            var more = string.Join(',', visits.Select(_ => rng.NextDouble().ToString("F4", CultureInfo.InvariantCulture)));
            text.Append(CultureInfo.InvariantCulture, $"{size:F4},{rooms},{more},{2 * size - rooms + rng.NextDouble():F4}\n");
        }

        return text.ToString();
    }

    private static async Task<string> RunAsync(params string[] arguments)
    {
        var run = await CliRunner.RunAsync(arguments);
        Assert.True(run.ExitCode == 0, run.Stdout + run.Stderr);
        return run.Stdout + run.Stderr;
    }

    private static string[] ExcludedIn(string experiment)
    {
        using var record = JsonDocument.Parse(File.ReadAllText($"models/default/staging/{experiment}/config.json"));
        return [.. record.RootElement.GetProperty("inputSchema").GetProperty("columns").EnumerateArray()
            .Where(c => c.GetProperty("purpose").GetString() == "Exclude").Select(c => c.GetProperty("name").GetString()!)];
    }

    /// <summary><c>info</c> reads the selection as training does: a dropped column is shown as ignored, not judged as a feature.</summary>
    [Fact]
    public async Task Info_shows_a_column_the_selection_leaves_out_as_ignored_and_no_column_of_another_role()
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("t.csv", "visits_2023,visits_2024,size,y\n" + string.Concat(Enumerable.Range(1, 30).Select(i => $"{i},{i * 2},{i % 7},{i * 3}\n")));
        await File.WriteAllTextAsync("mloop.yaml", (await File.ReadAllTextAsync("mloop.yaml")).Replace("label: y", "label: y\n    weight: size", StringComparison.Ordinal));
        await RunAsync("features", "select", "--drop", "visits_*,size");

        var (exit, stdout, _) = await CliRunner.RunAsync("info", "t.csv", "--json");

        Assert.Equal(0, exit);
        using var json = JsonDocument.Parse(stdout);
        var overrides = json.RootElement.GetProperty("columns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!, c => c.TryGetProperty("override", out var o) ? o.GetString() : null, StringComparer.Ordinal);
        Assert.Equal("ignore", overrides["visits_2023"]);
        Assert.Equal("ignore", overrides["visits_2024"]);
        Assert.Null(overrides["size"]);
        Assert.Null(overrides["y"]);
    }

    [Fact]
    public async Task A_list_file_that_is_not_there_is_an_error_of_the_file_that_names_it()
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.AppendAllTextAsync("mloop.yaml", "\nfeatures:\n  drop:\n  - '@gone.txt'\n  - ''\n");

        var (exit, output, error) = await CliRunner.RunAsync("validate");

        Assert.Equal(1, exit);
        Assert.Contains("@gone.txt", output + error);
        Assert.Contains("features.drop", output + error);

        await File.WriteAllTextAsync("gone.txt", "id\n");
        Assert.DoesNotContain("@gone.txt", (await CliRunner.RunAsync("validate")).Stdout);
    }

    [Fact]
    public async Task What_is_declared_before_there_is_data_holds_for_the_columns_each_training_finds()
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        foreach (var file in Directory.GetFiles("datasets")) File.Delete(file);

        await RunAsync("features", "select", "--keep", "size,rooms,visits_*");
        await RunAsync("features", "select", "--drop", "visits_*,gone_*");
        Assert.Contains("- visits_*", await File.ReadAllTextAsync("mloop.yaml"));

        await File.WriteAllTextAsync("datasets/train.csv", Table(1, "visits_a", "visits_b"));
        var said = await RunAsync("train", "--time", "10", "--max-trials", "2");
        Assert.Contains("gone_*", said);
        Assert.Equal(["visits_a", "visits_b"], ExcludedIn("exp-001"));

        await File.WriteAllTextAsync("datasets/train.csv", Table(2, "visits_a", "visits_b", "visits_c", "other"));
        await RunAsync("train", "--time", "10", "--max-trials", "2");
        Assert.Equal(["visits_a", "visits_b", "visits_c", "other"], ExcludedIn("exp-002"));

        // Scoring reads the record of the experiment, not the policy.
        await RunAsync("features", "select", "--reset");
        await RunAsync("predict", "datasets/train.csv", "-o", "out.csv");
    }

    [Fact]
    public async Task Dropping_one_more_column_for_a_model_keeps_what_the_project_drops()
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(1, "visits_a", "visits_b"));
        await File.AppendAllTextAsync("mloop.yaml", "\n# a note of mine\n");

        await RunAsync("features", "select", "--drop", "visits_*", "--all-models");
        var run = await CliRunner.RunAsync("features", "select", "--drop", "rooms,no_such", "--json");

        Assert.Equal(0, run.ExitCode);
        using var answer = JsonDocument.Parse(run.Stdout);
        Assert.Equal(["visits_*", "rooms"], answer.RootElement.GetProperty("features").GetProperty("drop").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal(["rooms", "visits_a", "visits_b"], answer.RootElement.GetProperty("ignored").EnumerateArray().Select(e => e.GetString()));
        Assert.Contains("no_such", answer.RootElement.GetProperty("warnings")[0].GetString());
        Assert.Contains("# a note of mine", await File.ReadAllTextAsync("mloop.yaml"));
        var missing = await CliRunner.RunAsync("features", "select", "--drop", "@none.txt");
        Assert.Equal(1, missing.ExitCode);
        Assert.Contains("none.txt", missing.Stderr);
        Assert.DoesNotContain("Response file", missing.Stdout + missing.Stderr);   // the parser's word for a file of its own
    }

    /// <summary>The parser took an argument starting with @ for a file of arguments: a list file given alone never reached the command.</summary>
    [Theory]
    [InlineData("--drop", new[] { "visits_a", "visits_b" })]
    [InlineData("--keep", new[] { "size", "rooms" })]
    public async Task A_list_file_alone_names_the_columns(string option, string[] ignored)
    {
        await RunAsync("init", "p", "--task", "regression", "--label", "y");
        Directory.SetCurrentDirectory(Path.Combine(_workspace, "p"));
        await File.WriteAllTextAsync("datasets/train.csv", Table(1, "visits_a", "visits_b"));
        await File.WriteAllTextAsync("list.txt", "visits_a\nvisits_b\n");

        var run = await CliRunner.RunAsync("features", "select", option, "@list.txt", "--json");

        Assert.Equal(0, run.ExitCode);
        using var answer = JsonDocument.Parse(run.Stdout);
        Assert.Equal(["@list.txt"], answer.RootElement.GetProperty("features").GetProperty(option[2..]).EnumerateArray().Select(e => e.GetString()));
        Assert.Equal(ignored, answer.RootElement.GetProperty("ignored").EnumerateArray().Select(e => e.GetString()));
    }
}
