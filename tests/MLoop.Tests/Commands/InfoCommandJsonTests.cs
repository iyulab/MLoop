using System.CommandLine;
using System.Text.Json;
using MLoop.CLI;
using MLoop.CLI.Commands;
using Spectre.Console;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>info --json</c> reports the same profiling data <c>info</c>'s human report shows —
/// column classification, the DataLens profile, and (when <c>--analyze</c> is passed) the deep
/// analysis result serialized as-is. Exercises the real command tree
/// (<see cref="Program.BuildRootCommand"/>), same approach as the other <c>--json</c> command tests.
/// Also the first test in this repo to run <c>info</c> through the real Spectre-rendering path with
/// <c>--analyze</c> — that run is what surfaced two serialization gaps in this new code (NaN/Infinity
/// doubles, and DataLens's 2D-array report fields) that a string-level unit test never would have.
/// </summary>
[Collection("FileSystem")]
public class InfoCommandJsonTests : IDisposable
{
    private readonly string _testDir;
    private readonly string _originalDirectory;

    public InfoCommandJsonTests()
    {
        _originalDirectory = Directory.GetCurrentDirectory();
        _testDir = Path.Combine(Path.GetTempPath(), "mloop-info-json-test-" + Guid.NewGuid());
        Directory.CreateDirectory(_testDir);
        Directory.SetCurrentDirectory(_testDir);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); }
        catch { try { Directory.SetCurrentDirectory(Path.GetTempPath()); } catch { } }

        if (Directory.Exists(_testDir))
        {
            try { Directory.Delete(_testDir, recursive: true); } catch { }
        }
    }

    private string WriteDataCsv() =>
        WriteCsv("data.csv", "a,b,Label\n1,2.5,yes\n2,,no\n3,4.5,yes\n4,5.5,no\n5,,yes\n");

    private string WriteCsv(string name, string content)
    {
        var path = Path.Combine(_testDir, name);
        File.WriteAllText(path, content);
        return path;
    }

    // A price written with its thousands separator is words to the loader: info says so before a train run finds out the hard way.
    private string WriteFormattedPrices(Func<int, string> price) => WriteCsv("prices.csv",
        "id,price,y\n" + string.Concat(Enumerable.Range(1, 30).Select(i => $"{i},{price(i)},{i * 3}\n")));

    private static List<string> Warnings(string stdout)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        return doc.RootElement.TryGetProperty("warnings", out var w) && w.ValueKind == System.Text.Json.JsonValueKind.Array
            ? w.EnumerateArray().Select(e => e.GetString()!).ToList()
            : [];
    }

    private static Dictionary<string, string> DataTypes(string stdout)
    {
        using var json = JsonDocument.Parse(stdout);
        return json.RootElement.GetProperty("columns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!, c => c.GetProperty("dataType").GetString()!, StringComparer.Ordinal);
    }

    /// <summary>A yes/no column that is the only one of its kind is loaded by its own name; the table called it «Numeric».</summary>
    [Fact]
    public async Task Info_Json_TheOnlyYesNoFeature_IsBoolean()
    {
        var path = WriteCsv("one-flag.csv", "x,flag,y\n" + string.Concat(Enumerable.Range(1, 30).Select(i => $"{i},{(i % 3 == 0 ? "yes" : "no")},{i * 2}\n")));

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "y", "--json");

        Assert.Equal(0, exitCode);
        Assert.Equal("Boolean", DataTypes(stdout)["flag"]);
    }

    /// <summary>Two yes/no columns whose names differ only in the white space before one: each keeps its own type, whichever is the label.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("done")]
    public async Task Info_Json_TwoYesNoColumnsNamedAlikeButForWhiteSpace_AreBothBoolean(string? label)
    {
        var path = WriteCsv("two-flags.csv", "x,done, done\n" + string.Concat(Enumerable.Range(1, 30).Select(i => $"{i},{(i % 3 == 0 ? "yes" : "no")},{(i % 2 == 0 ? "yes" : "no")}\n")));

        var (exitCode, stdout, _) = await CliRunner.RunAsync(label is null ? ["info", path, "--json"] : ["info", path, "--label", label, "--json"]);

        Assert.Equal(0, exitCode);
        var types = DataTypes(stdout);
        Assert.Equal("Boolean", types["done"]);
        Assert.Equal("Boolean", types[" done"]);
    }

    [Fact]
    public async Task Info_Json_ANumberColumnWrittenWithSeparators_IsWarnedAbout()
    {
        var path = WriteFormattedPrices(i => $"\"{i * 1000:N0}\"");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(0, exitCode);
        Assert.Contains(Warnings(stdout), w => w.Contains("'price'") && w.Contains("1,000") && w.Contains("read as text"));
    }

    [Fact]
    public async Task Info_Json_PlainNumbers_AreNotWarnedAbout()
    {
        var path = WriteFormattedPrices(i => (i * 1000).ToString());

        var (_, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.DoesNotContain(Warnings(stdout), w => w.Contains("read as text"));
    }

    [Fact]
    public async Task Info_Json_TheLabelColumn_IsNotWarnedAbout()
    {
        var path = WriteCsv("label.csv", "id,y\n" + string.Concat(Enumerable.Range(1, 30).Select(i => $"{i},\"{i * 1000:N0}\"\n")));

        var (_, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "y", "--json");

        Assert.DoesNotContain(Warnings(stdout), w => w.Contains("'y'") && w.Contains("read as text"));
    }

    // The loader types a column from the first 10,000 lines; strings below them load as missing values and the report used to say nothing.
    private string WriteReadingsWithStrayText(int strayRows) => WriteCsv("readings.csv",
        "reading,other,y\n" + string.Concat(Enumerable.Range(1, 10_500).Select(i =>
            $"{(i > 10_500 - strayRows ? "--" : (i % 97 + 0.5).ToString(System.Globalization.CultureInfo.InvariantCulture))},{i % 13},{i * 0.25 + i % 97}\n")));

    [Fact]
    public async Task Info_Json_StrayTextFarBelowTheTypingSample_IsCountedWithItsFirstLine()
    {
        var path = WriteReadingsWithStrayText(20);

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "y", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var columns = doc.RootElement.GetProperty("columns").EnumerateArray().ToList();
        var reading = columns.Single(c => c.GetProperty("name").GetString() == "reading");
        Assert.Equal("Numeric", reading.GetProperty("dataType").GetString());
        Assert.Equal(20, reading.GetProperty("nonNumericCount").GetInt64());
        Assert.Equal(10_482, reading.GetProperty("firstNonNumericLine").GetInt64());
        Assert.Equal("--", reading.GetProperty("nonNumericExample").GetString());
        // ...and only the column that has them says so.
        Assert.False(columns.Single(c => c.GetProperty("name").GetString() == "other").TryGetProperty("nonNumericCount", out _));
        Assert.Contains(Warnings(stdout), w => w.Contains("'reading'") && w.Contains("20 of 10,500") && w.Contains("missing"));
    }

    [Fact]
    public async Task Info_Json_ANumericColumnOfNumbers_HasNoNonNumericCount()
    {
        var path = WriteReadingsWithStrayText(0);

        var (_, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "y", "--json");

        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.All(doc.RootElement.GetProperty("columns").EnumerateArray(), c => Assert.False(c.TryGetProperty("nonNumericCount", out _)));
        Assert.DoesNotContain(Warnings(stdout), w => w.Contains("missing values"));
    }

    [Fact]
    public async Task Info_Json_FileNotFound_ReportsError()
    {
        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", "nope.csv", "--json");

        Assert.Equal(1, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var errors = doc.RootElement.GetProperty("errors").EnumerateArray().ToList();
        Assert.Contains(errors, e => e.GetString()!.Contains("not found"));
    }

    [Fact]
    public async Task Info_Json_EmptyFile_ReportsErrorAndNonZeroExit()
    {
        var path = WriteCsv("empty.csv", "");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(1, exitCode); // sibling to the file-not-found case above, not a silent success
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var errors = doc.RootElement.GetProperty("errors").EnumerateArray().ToList();
        Assert.Contains(errors, e => e.GetString()!.Contains("empty"));
    }

    [Fact]
    public async Task Info_Json_WithoutALabel_DoesNotCallAnyColumnTheLabel()
    {
        // Outside a project and without --label, nothing names the label. The column guessed for
        // ML.NET's type inference (the last one, here a start position) was reported as "Label" —
        // a role the user never gave it.
        var path = WriteCsv("qa.csv", "context,question,answer,answer_start\nseoul is big,what,big,9\nbusan is far,where,far,7\n");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var purposes = doc.RootElement.GetProperty("columns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!, c => c.GetProperty("purpose").GetString());
        Assert.DoesNotContain("Label", purposes.Values);
        Assert.Equal("Numeric Feature", purposes["answer_start"]);
    }

    [Fact]
    public async Task Info_Json_TwoValueStringColumnGuessedAsLabel_IsReadAsTrainingReadsIt()
    {
        // Without --label the last column goes to ML.NET's inference as the label, which leaves it out of the type
        // inference, so the report called a two-value string column "Text | Text Feature". Training one-hot encodes such
        // a column (CategoryColumns), and the report says what training will do. The two-value column is last on purpose.
        var rows = new System.Text.StringBuilder("region,plan,fee,churned\n");
        var regions = new[] { "seoul", "busan", "daegu", "incheon" };
        var plans = new[] { "basic", "premium", "family" };
        for (var i = 0; i < 120; i++)
            rows.Append($"{regions[i % 4]},{plans[i % 3]},{10000 + i * 7},{(i % 2 == 0 ? "left" : "stayed")}\n");
        var path = WriteCsv("churn.csv", rows.ToString());

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var columns = doc.RootElement.GetProperty("columns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!);
        Assert.Equal("Categorical Feature", columns["churned"].GetProperty("purpose").GetString());
        Assert.Equal("Text/Categorical", columns["churned"].GetProperty("dataType").GetString());
        Assert.Equal("Categorical Feature", columns["region"].GetProperty("purpose").GetString());
    }

    [Fact]
    public async Task Info_Json_FreeTextColumn_StaysTextBesideACategory()
    {
        // The control: the same decision keeps language as text.
        var rows = new System.Text.StringBuilder("memo,region\n");
        var words = new[] { "fast", "slow", "cheap", "good", "bad", "network", "billing", "support", "price", "renew" };
        for (var i = 0; i < 120; i++)
            rows.Append($"{words[i % 10]} {words[(i + 3) % 10]} {words[(i + 7) % 10]} {words[(i + 1) % 10]} case {i},{(i % 2 == 0 ? "seoul" : "busan")}\n");
        var path = WriteCsv("memo.csv", rows.ToString());

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "region", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var purposes = doc.RootElement.GetProperty("columns").EnumerateArray()
            .ToDictionary(c => c.GetProperty("name").GetString()!, c => c.GetProperty("purpose").GetString());
        Assert.Equal("Text Feature", purposes["memo"]);
        Assert.Equal("Label", purposes["region"]);
    }

    [Fact]
    public async Task Info_Json_Profile_ReportsColumnsAndLabelDistribution()
    {
        var path = WriteDataCsv();

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "Label", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.False(doc.RootElement.GetProperty("analyze").GetBoolean());
        Assert.False(doc.RootElement.TryGetProperty("analysis", out _)); // null omitted, --analyze not passed

        var columns = doc.RootElement.GetProperty("columns").EnumerateArray().ToList();
        Assert.Equal(3, columns.Count);
        var labelColumn = columns.Single(c => c.GetProperty("name").GetString() == "Label");
        Assert.Equal("Label", labelColumn.GetProperty("purpose").GetString());

        var labelDistribution = doc.RootElement.GetProperty("labelDistribution");
        Assert.Equal(3, labelDistribution.GetProperty("yes").GetInt32());
        Assert.Equal(2, labelDistribution.GetProperty("no").GetInt32());
    }

    [Fact]
    public async Task Info_Json_Analyze_ReportsDeepAnalysisResult()
    {
        var path = WriteDataCsv();

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "Label", "--analyze", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.True(doc.RootElement.GetProperty("analyze").GetBoolean());

        var analysis = doc.RootElement.GetProperty("analysis");
        // Regression guard: DataLens's CorrelationReport.Matrix is a double[,], which
        // System.Text.Json has no built-in support for — this is what verifies the custom
        // converter actually runs end-to-end rather than only in isolation.
        var matrix = analysis.GetProperty("correlation").GetProperty("matrix");
        Assert.Equal(2, matrix.GetArrayLength());
        Assert.Equal(2, matrix[0].GetArrayLength());
    }

    [Fact]
    public async Task Info_Human_Unaffected_ByJsonChanges()
    {
        var path = WriteDataCsv();

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "Label");

        Assert.Equal(0, exitCode);
        Assert.Contains("Column Information", stdout);
        Assert.Contains("Label", stdout);
        Assert.DoesNotContain("{", stdout); // no JSON leaked into the human report
    }

    private string WriteImageFolder(params (string Class, int Images)[] classes)
    {
        var root = Path.Combine(_testDir, "images");
        foreach (var (cls, images) in classes)
        {
            Directory.CreateDirectory(Path.Combine(root, cls));
            for (int i = 0; i < images; i++)
                File.WriteAllBytes(Path.Combine(root, cls, $"img{i}.png"), [0x89, 0x50, 0x4E, 0x47]);
        }
        return root;
    }

    // A label that is a quantity is described by its statistics: a distribution with one entry per distinct value is as long as the file
    // and says nothing a histogram would not (14,620 entries for a 36,584-row table, about 210,000 characters).
    [Fact]
    public async Task Info_Json_DescribesAContinuousLabelInsteadOfListingItsValues()
    {
        var rows = string.Concat(Enumerable.Range(1, 60).Select(i => $"{i},{(i * 1.37).ToString("F2", System.Globalization.CultureInfo.InvariantCulture)}\n"));
        var path = WriteCsv("price.csv", "id,y\n" + rows);

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "y", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.False(doc.RootElement.TryGetProperty("labelDistribution", out _), "a continuous label has no per-value distribution");
        var stats = doc.RootElement.GetProperty("labelStatistics");
        Assert.Equal(60, stats.GetProperty("count").GetInt32());
        Assert.Equal(60, stats.GetProperty("uniqueValues").GetInt32());
        Assert.Equal(1.37, stats.GetProperty("min").GetDouble(), 2);
        Assert.Equal(60 * 1.37, stats.GetProperty("max").GetDouble(), 2);
    }

    [Fact]
    public async Task Info_Json_KeepsTheDistributionOfAClassLabelWrittenAsNumbers()
    {
        // Three classes written as 0/1/2: few values, so a list of classes, as the table of the same report calls it.
        var rows = string.Concat(Enumerable.Range(0, 30).Select(i => $"{i},{i % 3}\n"));
        var path = WriteCsv("classes.csv", "id,y\n" + rows);

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "y", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal(10, doc.RootElement.GetProperty("labelDistribution").GetProperty("0").GetInt32());
        Assert.False(doc.RootElement.TryGetProperty("labelStatistics", out _));
    }

    [Fact]
    public async Task Info_ImageFolder_ReportsImagesPerClass()
    {
        // An existing absolute folder was reported as "File not found", with a tip blaming a
        // relative path — the one thing it wasn't.
        var root = WriteImageFolder(("ripe", 3), ("unripe", 2));

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", root, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var dist = doc.RootElement.GetProperty("labelDistribution");
        Assert.Equal(3, dist.GetProperty("ripe").GetInt32());
        Assert.Equal(2, dist.GetProperty("unripe").GetInt32());
        Assert.False(doc.RootElement.TryGetProperty("errors", out _));
    }

    [Fact]
    public async Task Info_ImageFolder_HumanReport_NamesTheFolderLayout()
    {
        var root = WriteImageFolder(("ripe", 3), ("unripe", 2));

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", root);

        Assert.Equal(0, exitCode);
        Assert.Contains("unripe", stdout);
        Assert.Contains("5 images", stdout);
        Assert.DoesNotContain("not found", stdout, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("--balance", stdout); // a tabular-training remedy
    }

    [Fact]
    public async Task Info_FolderWithNeitherDataNorImages_SaysItIsAFolder()
    {
        // A folder holding CSV files used to get this answer too; it is now one table (below).
        var dir = Path.Combine(_testDir, "notes");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "README.md"), "# about");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", dir, "--json");

        Assert.Equal(1, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var errors = doc.RootElement.GetProperty("errors").EnumerateArray().Select(e => e.GetString()!).ToList();
        Assert.Contains(errors, e => e.Contains("is a folder"));
        Assert.DoesNotContain(errors, e => e.Contains("not found"));
    }

    [Fact]
    public async Task Info_FolderOfDataFiles_IsProfiledAsOneTable()
    {
        // An export that writes one JSON object per measurement: hundreds of files could not be listed
        // on a command line, and the folder was refused.
        var dir = Path.Combine(_testDir, "readings");
        Directory.CreateDirectory(dir);
        for (int i = 0; i < 12; i++)
            File.WriteAllText(Path.Combine(dir, $"reading_{i:D5}.json"), $"{{\"t\": {i}, \"temp\": {20 + i % 3}.5}}");
        File.WriteAllText(Path.Combine(dir, ".done"), "");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", dir, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal(12, doc.RootElement.GetProperty("fileInfo").GetProperty("lineCount").GetInt32());
        Assert.Equal("readings", doc.RootElement.GetProperty("fileInfo").GetProperty("fileName").GetString());
        var names = doc.RootElement.GetProperty("columns").EnumerateArray().Select(c => c.GetProperty("name").GetString());
        Assert.Equal(["t", "temp"], names);
    }

    [Fact]
    public async Task Info_Json_ReportsAColumnTrainingDrops_AsExcluded_WithTheReason()
    {
        // A list column (how a Parquet list arrives) was reported as a "Text Feature"; training drops
        // it, and info now says so, from the same decision training uses.
        var rows = Enumerable.Range(0, 30).Select(i => $"{i},\"[{i},{i + 1}]\",{(i % 2 == 0 ? "yes" : "no")}");
        var path = WriteCsv("lists.csv", string.Join(Environment.NewLine, rows.Prepend("x,scores,Label")) + Environment.NewLine);

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--label", "Label", "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var scores = doc.RootElement.GetProperty("columns").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == "scores");
        Assert.Equal("Excluded (Structured)", scores.GetProperty("purpose").GetString());
    }

    [Fact]
    public async Task Info_Json_ReadsAFileOfOneColumn_FromTheSample()
    {
        // A series is one column; the layout training splits a file by refuses it ("multiple columns"), and info said that
        // instead of describing the file.
        var path = WriteCsv("series.csv", "x\n1\n2.5\n3\n4\n");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var column = Assert.Single(doc.RootElement.GetProperty("columns").EnumerateArray());
        Assert.Equal("x", column.GetProperty("name").GetString());
        Assert.Equal("Numeric", column.GetProperty("dataType").GetString());
        Assert.Equal(4, doc.RootElement.GetProperty("fileInfo").GetProperty("lineCount").GetInt32());
    }

    [Fact]
    public async Task Info_Json_DoesNotCountTheBlankLinesOfATable_AsRows()
    {
        // Two blank lines after the data (an editor's habit) were two rows with every value missing: 5 rows, x 40% missing,
        // for a file with 3 - while training and sampling skip them.
        var path = WriteCsv("trailing.csv", "x,y\n1,2\n3,4\n5,6\n\n\n");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal(3, doc.RootElement.GetProperty("fileInfo").GetProperty("lineCount").GetInt32());
        Assert.All(doc.RootElement.GetProperty("columns").EnumerateArray(),
            c => Assert.Equal(0, c.GetProperty("missingCount").GetInt64()));
    }

    [Fact]
    public async Task Info_Json_KeepsABlankLineOfOneColumn_AsAMissingValue()
    {
        // In a table a blank line is no record; in a file of one column it is one with an empty value - a gap in the series,
        // which is how the series commands read it (and refuse it).
        var path = WriteCsv("gap.csv", "x\n1\n\n3\n4\n");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("info", path, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal(4, doc.RootElement.GetProperty("fileInfo").GetProperty("lineCount").GetInt32());
        var column = Assert.Single(doc.RootElement.GetProperty("columns").EnumerateArray());
        Assert.Equal(1, column.GetProperty("missingCount").GetInt64());
    }

    [Fact]
    public async Task AnalyzeProfile_Json_ReadsABlankLineOfATableAsNoRow_AsInfoDoes()
    {
        // The two commands each counted rows and missing values on their own, and agreed on nothing but the file: 40% of x
        // missing for a file whose three rows have an x each.
        var path = WriteCsv("trailing-profile.csv", "x,y\n1,2\n3,4\n5,6\n\n\n");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("analyze", "profile", path, "--json");

        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var columns = doc.RootElement.GetProperty("data").GetProperty("columns").EnumerateArray().ToList();
        Assert.Equal(2, columns.Count);
        Assert.All(columns, c => Assert.Equal(0, c.GetProperty("missingCount").GetInt64()));
    }

    private async Task<List<string>> ProfileFlags(string path)
    {
        var (exitCode, stdout, _) = await CliRunner.RunAsync("analyze", "profile", path, "--json");
        Assert.Equal(0, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        return doc.RootElement.GetProperty("flags").EnumerateArray().Select(f => f.GetString()!).ToList();
    }

    [Fact]
    public async Task AnalyzeProfile_Json_ANumberColumnThatTheProfileDoesNotReadAsNumbers_SaysWhyAndWhere()
    {
        // 14,000 values and 166 of them "--" below the first 12,000: the profile does not call the column numbers and gives it no
        // statistics, and used to say nothing of the cells that made it so.
        var path = WriteCsv("stray-profile.csv", "reading,other\n" + string.Concat(Enumerable.Range(1, 14_000).Select(i =>
            $"{(i > 12_000 && i % 12 == 0 ? "--" : (i % 97 + 0.5).ToString(System.Globalization.CultureInfo.InvariantCulture))},{i % 13}\n")));

        var flags = await ProfileFlags(path);

        var flag = Assert.Single(flags, f => f.StartsWith("numbers-read-as-text: reading", StringComparison.Ordinal));
        Assert.Contains("166 of 14,000", flag, StringComparison.Ordinal);
        Assert.Contains("first '--' on line 12,013", flag, StringComparison.Ordinal);
        Assert.DoesNotContain(flags, f => f.Contains("other", StringComparison.Ordinal));
    }

    [Fact]
    public async Task AnalyzeProfile_Json_ANumberColumnWrittenWithSeparators_IsFlaggedAsInfoAndTrainWarnIt()
    {
        var path = WriteFormattedPrices(i => $"\"{i * 1000:N0}\"");

        var flags = await ProfileFlags(path);

        Assert.Contains(flags, f => f.StartsWith("formatted-numbers: price", StringComparison.Ordinal) && f.Contains("1,000", StringComparison.Ordinal));
    }

    [Fact]
    public async Task AnalyzeProfile_Json_PlainNumbers_AreNotFlaggedAsText()
    {
        var path = WriteFormattedPrices(i => (i * 1000).ToString());

        var flags = await ProfileFlags(path);

        Assert.DoesNotContain(flags, f => f.StartsWith("formatted-numbers", StringComparison.Ordinal) || f.StartsWith("numbers-read-as-text", StringComparison.Ordinal));
    }

    private string WriteWorkbook(string name, string[] header, IEnumerable<double[]> rows)
        => WorkbookFile.Write(Path.Combine(_testDir, name), header, rows);

    private async Task<(int ExitCode, System.Text.Json.JsonElement Root, string Output)> SampleFrom(string source, string output, params string[] more)
    {
        var (exitCode, stdout, _) = await CliRunner.RunAsync(["sample", "create", "--from", source, "--rows", "5", "--strategy", "head", "-o", output, "--json", .. more]);
        var root = System.Text.Json.JsonDocument.Parse(stdout).RootElement.Clone();
        return (exitCode, root, output);
    }

    [Fact]
    public async Task SampleCreate_FromAnExcelWorkbook_SamplesItsRowsNotItsBytes()
    {
        // The command read every input as lines of text: a workbook (a zip) became "rows" of binary, 57 of them, and a sample of those.
        var workbook = WriteWorkbook("rows.xlsx", ["a", "b"], Enumerable.Range(1, 40).Select(i => new[] { i * 1.5, i * 2.0 }));
        var output = Path.Combine(_testDir, "sample.csv");

        var (exitCode, root, _) = await SampleFrom(workbook, output);

        Assert.Equal(0, exitCode);
        Assert.Equal(40, root.GetProperty("totalRows").GetInt32());
        Assert.Equal(5, root.GetProperty("sampled").GetInt32());
        var lines = File.ReadAllLines(output);
        Assert.Equal("a,b", lines[0].TrimStart('\uFEFF'));
        Assert.Equal("1.5,2", lines[1]);
        Assert.Equal(6, lines.Length);
    }

    [Fact]
    public async Task SampleCreate_FromAJsonTable_SamplesItsRows()
    {
        var json = WriteCsv("rows.json", "[" + string.Join(",", Enumerable.Range(1, 30).Select(i => $"{{\"a\":{i},\"b\":{i * 2}}}")) + "]");
        var output = Path.Combine(_testDir, "sample-json.csv");

        var (exitCode, root, _) = await SampleFrom(json, output);

        Assert.Equal(0, exitCode);
        Assert.Equal(30, root.GetProperty("totalRows").GetInt32());
        Assert.Equal("1,2", File.ReadAllLines(output)[1]);
    }

    [Fact]
    public async Task SampleCreate_FromANonCsvFileWithNoOutput_WritesACsvBesideIt()
    {
        var workbook = WriteWorkbook("rows.xlsx", ["a", "b"], Enumerable.Range(1, 10).Select(i => new[] { i * 1.0, i * 2.0 }));

        var (exitCode, stdout, _) = await CliRunner.RunAsync("sample", "create", "--from", workbook, "--rows", "3", "--json");

        Assert.Equal(0, exitCode);
        var written = System.Text.Json.JsonDocument.Parse(stdout).RootElement.GetProperty("outputPath").GetString()!;
        Assert.Equal("rows_sampled.csv", Path.GetFileName(written)); // the extension of what it holds, not of what it was read from
    }
}
