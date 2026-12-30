using System.Text.Json;
using FilePrepper.Pipeline;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Tests.Preprocessing;

/// <summary>
/// The rows a model scores are prepared as its training rows were (<see cref="ScoringPrep"/>): with the values training learned, on the columns that
/// are there, one answer for each row asked about.
/// </summary>
public class ScoringPrepTests
{
    private static InputSchemaInfo Schema(params PrepStep[] steps) => new()
    {
        CapturedAt = default,
        PrepSteps = [.. steps],
        Columns = [Column("x", "Feature"), Column("c", "Feature"), Column("y", "Label")],
    };

    private static ColumnSchema Column(string name, string purpose) => new() { Name = name, DataType = "Numeric", Purpose = purpose };

    private static string[] Prepared(string csv, InputSchemaInfo schema, params string[] keep)
    {
        var path = ScratchFiles.New("mloop_test_", ".csv");
        File.WriteAllText(path, csv);
        var prepared = ScoringPrep.Apply(path, schema, "regression", keep);
        try
        {
            return File.ReadAllText(prepared).TrimStart('\uFEFF').ReplaceLineEndings("\n").TrimEnd('\n').Split('\n');
        }
        finally
        {
            if (prepared != path) ScratchFiles.Release(prepared);
            ScratchFiles.Release(path);
        }
    }

    [Theory]
    [InlineData("median", "20")]
    [InlineData("mode", "10")]
    public async Task A_fill_by_a_statistic_is_recorded_as_the_value_the_training_file_had(string method, string value)
    {
        var input = ScratchFiles.New("mloop_test_", ".csv");
        var output = ScratchFiles.New("mloop_test_", ".csv");
        File.WriteAllText(input, "x,c,y\n1,10,1\n2,10,1\n3,20,1\n4,30,1\n5,40,1\n6,,1\n");
        var learned = new List<PrepStep>();

        await new DataPipelineExecutor(new TestLogger()).ExecuteAsync(
            input, [new PrepStep { Type = "fill-missing", Method = method, Columns = ["c"] }], output, learned);

        var step = Assert.Single(learned);
        Assert.Equal(("constant", value), (step.Method, step.Value));
        // The other rows of the file do not move it.
        Assert.Equal($"2,{value},1", Prepared("x,c,y\n1,900,1\n2,,1\n", Schema(step))[2]);
    }

    [Theory]
    [InlineData("min-max")]
    [InlineData("z-score")]
    [InlineData("robust")]
    public async Task A_row_is_scaled_as_it_was_in_the_training_file_whatever_the_other_rows(string method)
    {
        var (file, learned) = await Trained("x,c,y\n1,10,1\n2,10,1\n3,20,1\n4,,1\n5,n/a,1\n", new PrepStep { Type = "normalize", Method = method, Columns = ["x", "c"] });

        Assert.All(learned, s => Assert.NotNull(s.Scale));
        // As the experiment's record gives them back.
        var schema = Schema([.. JsonSerializer.Deserialize<List<PrepStep>>(JsonSerializer.Serialize(learned))!]);
        Assert.Equal(Cells(file[2]), Cells(Prepared("x,c,y\n2,10,1\n", schema)[1]));
        Assert.Equal(Cells(file[5]), Cells(Prepared("x,c,y\n900,7,1\n5,n/a,1\n", schema)[2]));

        var warnings = new List<string>();
        var row = Assert.Single(ScoringPrep.Apply([new() { ["x"] = 2, ["c"] = 10 }], schema, warnings));
        Assert.Equal(Cells(file[2])[..2], Cells($"{row["x"]},{row["c"]}"));
        Assert.Empty(warnings);
    }

    [Fact]
    public async Task A_column_of_one_number_and_one_without_numbers_are_scaled_as_they_were()
    {
        var (file, learned) = await Trained("x,c,y\n3,a,1\n3,b,1\n", new PrepStep { Type = "normalize", Method = "min-max", Columns = ["x", "c"] });

        Assert.Equal("0,a,1", file[1]);
        Assert.Equal("0,5,1", Prepared("x,c,y\n8,5,1\n", Schema([.. learned]))[1]);
    }

    [Fact]
    public void A_file_is_not_scaled_by_its_own_rows_when_the_scale_of_training_is_not_known()
    {
        var schema = Schema(new PrepStep { Type = "normalize", Method = "min-max", Columns = ["x"] });

        Assert.Contains("Train it again", Assert.Throws<InvalidDataException>(() => Prepared("x,c,y\n1,5,1\n2,5,1\n", schema)).Message, StringComparison.Ordinal);
    }

    private static async Task<(string[] File, List<PrepStep> Learned)> Trained(string csv, params PrepStep[] steps)
    {
        var input = ScratchFiles.New("mloop_test_", ".csv");
        var output = ScratchFiles.New("mloop_test_", ".csv");
        File.WriteAllText(input, csv);
        var learned = new List<PrepStep>();
        await new DataPipelineExecutor(new TestLogger()).ExecuteAsync(input, [.. steps], output, learned);
        return (File.ReadAllLines(output), learned);
    }

    private static object[] Cells(string line) =>
        [.. line.Split(',').Select(c => double.TryParse(c, System.Globalization.CultureInfo.InvariantCulture, out var v) ? Math.Round(v, 12) + 0.0 : (object)c)];

    [Fact]
    public void A_step_that_chooses_rows_is_not_applied_every_row_is_answered()
    {
        var schema = Schema(
            new PrepStep { Type = "filter-rows", Column = "x", Operator = "gt", Value = "1" },
            new PrepStep { Type = "drop-duplicates", KeyColumns = ["x"] },
            new PrepStep { Type = "sample", Count = 1 });

        Assert.Equal(["x,c,y", "1,5,1", "1,5,1", "2,5,1"], Prepared("x,c,y\n1,5,1\n1,5,1\n2,5,1\n", schema));
    }

    [Theory]
    [InlineData("utf-8")]
    [InlineData("ks_c_5601-1987")]
    public void A_step_finds_its_column_whatever_the_encoding_and_however_many_lines_its_name_takes(string encoding)
    {
        var schema = Schema(new PrepStep { Type = "rename-columns", Mapping = new() { ["온도 평균"] = "x" } });
        var path = ScratchFiles.New("mloop_test_", ".csv");
        File.WriteAllText(path, "\"온도\n평균\",c,y,비고\n1,5,1,가나다라마바사\n", System.Text.CodePagesEncodingProvider.Instance.GetEncoding(encoding) ?? System.Text.Encoding.UTF8);

        var prepared = ScoringPrep.Apply(path, schema, "regression");

        Assert.Equal(["x,c,y,비고", "1,5,1,가나다라마바사"], File.ReadAllLines(prepared));
        ScratchFiles.Release(prepared);
        ScratchFiles.Release(path);
    }

    [Fact]
    public void A_column_a_step_already_made_is_read_as_it_is()
    {
        // The prepared file keeps the column the new one is made from.
        var schema = Schema(
            new PrepStep { Type = "extract-date", Column = "d", Features = ["year", "month"] },
            new PrepStep { Type = "rolling", Columns = ["x"], WindowSize = 2, Method = "sum" });

        string[] prepared = ["d,x,d_Year,d_Month,x_rolling", "2024-02-03,1,2024,2,1", "2024-03-03,2,2024,3,3"];

        Assert.Equal(prepared, Prepared("d,x\n2024-02-03,1\n2024-03-03,2\n", schema));
        // Its last row alone: the window is the one it had, not one over the rows that are here.
        Assert.Equal([prepared[0], prepared[2]], Prepared($"{prepared[0]}\n{prepared[2]}\n", schema));
    }

    [Fact]
    public void A_window_that_reaches_back_past_the_first_row_of_the_file_is_said_once_and_the_rows_are_still_answered()
    {
        var schema = Schema(new PrepStep { Type = "rolling", Columns = ["x"], WindowSize = 3, Method = "mean" });
        var path = ScratchFiles.New("mloop_test_", ".csv");
        File.WriteAllText(path, "x,c,y\n1,5,1\n2,5,1\n3,5,1\n4,5,1\n");
        var notes = new List<string>();

        var prepared = ScoringPrep.Apply(path, schema, "regression", notes: notes);

        Assert.Equal(5, File.ReadAllLines(prepared).Length);
        var note = Assert.Single(notes);
        Assert.Contains("first 2 rows", note, StringComparison.Ordinal);
        Assert.Contains("x_rolling", note, StringComparison.Ordinal);
        Assert.Contains("fewer than 3", note, StringComparison.Ordinal);
        ScratchFiles.Release(prepared);

        // A window of one row reads nothing before it, and rows already prepared are read as they are: nothing to say.
        notes.Clear();
        ScratchFiles.Release(ScoringPrep.Apply(path, Schema(new PrepStep { Type = "rolling", Columns = ["x"], WindowSize = 1 }), "regression", notes: notes));
        File.WriteAllText(path, "x,c,y,x_rolling\n1,5,1,1\n");
        ScratchFiles.Release(ScoringPrep.Apply(path, schema, "regression", notes: notes));
        Assert.Empty(notes);
        ScratchFiles.Release(path);
    }

    [Fact]
    public void A_part_of_a_date_that_was_made_and_removed_again_does_not_make_the_others_anew()
    {
        var schema = Schema(
            new PrepStep { Type = "extract-date", Column = "d", Features = ["year", "month"] },
            new PrepStep { Type = "remove-columns", Columns = ["d_Month"] });

        string[] prepared = ["d,x,d_Year", "2024-02-03,1,2024"];

        Assert.Equal(prepared, Prepared("d,x\n2024-02-03,1\n", schema));
        Assert.Equal(prepared, Prepared("d,x,d_Year\n2024-02-03,1,2024\n", schema));
    }

    [Fact]
    public void A_part_of_a_date_that_was_made_and_renamed_is_not_renamed_onto_itself()
    {
        var schema = Schema(
            new PrepStep { Type = "extract-date", Column = "d", Features = ["year"] },
            new PrepStep { Type = "rename-columns", Mapping = new() { ["d_Year"] = "year" } });

        Assert.Equal(["d,x,year", "2024-02-03,1,2024"], Prepared("d,x\n2024-02-03,1\n", schema));
        // The part is made again beside the renamed one, which keeps its values.
        Assert.Equal(["d,x,year,d_Year", "2024-02-03,1,kept,2024"], Prepared("d,x,year\n2024-02-03,1,kept\n", schema));
    }

    [Fact]
    public void Names_given_on_in_one_step_are_still_given_on()
    {
        var schema = Schema(new PrepStep { Type = "rename-columns", Mapping = new() { ["b"] = "c", ["a"] = "b" } });

        Assert.Equal(["b,c", "1,2"], Prepared("a,b\n1,2\n", schema));
    }

    [Fact]
    public void Rows_already_prepared_are_read_as_they_are()
    {
        var rename = Schema(new PrepStep { Type = "rename-columns", Mapping = new() { ["raw"] = "x" } });

        Assert.Equal("x,c,y", Prepared("raw,c,y\n1,5,1\n", rename)[0]);
        Assert.Equal("x,c,y", Prepared("x,c,y\n1,5,1\n", rename)[0]);
    }

    [Fact]
    public void A_missing_answer_is_not_filled_and_a_kept_column_is_not_removed()
    {
        var schema = Schema(
            new PrepStep { Type = "fill-missing", Method = "constant", Value = "0", Columns = ["c", "y"] },
            new PrepStep { Type = "remove-columns", Columns = ["w", "z"] });

        var rows = Prepared("x,c,y,w,z\n1,,,3,4\n", schema, "w");

        Assert.Equal(["x,c,y,w", "1,0,,3"], rows);
    }

    [Fact]
    public void Replaced_cells_are_replaced_again_in_a_file_and_in_served_rows_but_not_in_the_answers()
    {
        var schema = Schema(
            new PrepStep { Type = "replace-values", Values = ["98", "99"], Columns = ["c", "y"] },
            new PrepStep { Type = "replace_values", Values = ["1"], To = "one", Column = "x" });
        var warnings = new List<string>();

        Assert.Equal(["x,c,y", "one,,99", "10,,98"], Prepared("x,c,y\n1,99,99\n10,99.0,98\n", schema));
        var rows = ScoringPrep.Apply([new() { ["x"] = 1, ["c"] = 98 }, new() { ["x"] = 2, ["c"] = 3.5 }], schema, warnings);
        Assert.Equal([("one", ""), ("2", "3.5")], rows.Select(r => ((string)r["x"], (string)r["c"])));
        Assert.Empty(warnings);
    }

    [Fact]
    public void Replacing_values_needs_the_values_and_leaves_the_label_alone()
    {
        Assert.Contains("requires 'values'", Assert.Single(PrepStepRules.Problems(new PrepStep { Type = "replace-values", Column = "c" })), StringComparison.Ordinal);
        Assert.Contains("quote", Assert.Single(PrepStepRules.Problems(new PrepStep { Type = "replace-values", Column = "c", Values = [null!] })), StringComparison.Ordinal);
        Assert.Contains("requires 'columns'", Assert.Single(PrepStepRules.Problems(new PrepStep { Type = "replace-values", Values = ["99"] })), StringComparison.Ordinal);
        var step = new PrepStep { Type = "replace-values", Columns = ["c", "Y"], Values = ["99"] };
        Assert.Empty(PrepStepRules.Problems(step));
        Assert.Contains("filter-rows", PrepStepRules.LabelProblem(step, "y")!, StringComparison.Ordinal);
        Assert.Null(PrepStepRules.LabelProblem(step, "z"));
        Assert.Equal(PrepCategory.CsvStage, PrepStepClassifier.Classify(step));
    }

    [Fact]
    public void A_step_that_cannot_be_applied_says_so()
    {
        var schema = Schema(new PrepStep { Type = "rename-columns", Mapping = new() { ["raw"] = "x" } }, new PrepStep { Type = "no-such-step", Columns = ["x"] });

        var error = Assert.Throws<InvalidDataException>(() => Prepared("raw,c,y\n1,5,1\n", schema));

        Assert.Contains("no-such-step", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_served_row_is_prepared_and_a_column_it_leaves_out_is_filled()
    {
        var schema = Schema(
            new PrepStep { Type = "rename-columns", Mapping = new() { ["raw"] = "x" } },
            new PrepStep { Type = "fill-missing", Method = "constant", Value = "7", Columns = ["c"] });
        var warnings = new List<string>();

        var rows = ScoringPrep.Apply([new() { ["RAW"] = 1.5 }, new() { ["raw"] = 2, ["c"] = 3 }], schema, warnings);

        Assert.Equal([("1.5", "7"), ("2", "3")], rows.Select(r => ((string)r["x"], (string)r["c"])));
        Assert.Empty(warnings);
    }

    [Fact]
    public void A_step_that_reads_the_other_rows_is_not_applied_to_served_rows_and_is_named()
    {
        var schema = Schema(new PrepStep { Type = "normalize", Method = "min-max", Columns = ["x"] });
        var warnings = new List<string>();

        var row = Assert.Single(ScoringPrep.Apply([new() { ["x"] = 5, ["c"] = 1 }], schema, warnings));

        Assert.Equal("5", row["x"]);
        Assert.Contains("normalize", Assert.Single(warnings), StringComparison.Ordinal);
    }

    [Fact]
    public void A_served_row_that_names_no_column_stays_empty()
    {
        var schema = Schema(new PrepStep { Type = "fill-missing", Method = "constant", Value = "7", Columns = ["c"] });

        var rows = ScoringPrep.Apply([new() { ["x"] = 1 }, new() { ["other"] = 1 }], schema, []);

        Assert.Equal("7", rows[0]["c"]);
        Assert.Equal(["other"], rows[1].Keys);
    }

    private sealed class TestLogger : ILogger
    {
        public void Debug(string message) { }
        public void Info(string message) { }
        public void Warning(string message) { }
        public void Error(string message) { }
        public void Error(string message, Exception exception) { }
    }

    public static TheoryData<string, PrepStep[], string, string> StepsAndTheFilesTheyNeed() => new()
    {
        // what · steps · the model's features · the columns the file needs
        { "none", [], "a,b", "a,b" },
        { "in place", [new() { Type = "fill-missing", Method = "constant", Value = "0", Columns = ["a"] }, new() { Type = "remove-columns", Columns = ["z"] }], "a,b", "a,b" },
        { "renamed", [new() { Type = "rename-columns", Mapping = new() { ["raw"] = "a" } }], "a,b", "raw,b" },
        { "renamed twice", [new() { Type = "rename-columns", Mapping = new() { ["raw"] = "mid" } }, new() { Type = "rename-columns", Mapping = new() { ["mid"] = "a" } }], "a", "raw" },
        { "names exchanged", [new() { Type = "rename-columns", Mapping = new() { ["a"] = "b", ["b"] = "c" } }], "b,c", "a,b" },
        { "parts of a date", [new() { Type = "extract-date", Column = "day", Features = ["Year", "Month"] }], "day_Year,day_Month,b", "day,b" },
        { "rolling", [new() { Type = "rolling", Columns = ["a"], WindowSize = 2, Method = "mean", OutputSuffix = "_r" }], "a,a_r", "a" },
        { "a copy", [new() { Type = "add-column", Column = "made", Expression = "copy:a" }], "made,b", "a,b" },
        { "a constant", [new() { Type = "add-column", Column = "made", Value = "1" }], "made,b", "b" },
        { "a list split", [new() { Type = "split-list", Columns = ["v"] }], "v.0,v.1", "v" },
        { "renamed, then its parts", [new() { Type = "rename-columns", Mapping = new() { ["raw"] = "day" } }, new() { Type = "extract-date", Column = "day", Features = ["Month"] }], "day_Month", "raw" },
    };

    [Theory]
    [MemberData(nameof(StepsAndTheFilesTheyNeed))]
    public void The_columns_a_file_needs_are_the_ones_that_prepare_into_the_models_features(string what, PrepStep[] steps, string features, string needed)
    {
        var schema = new InputSchemaInfo
        {
            CapturedAt = default,
            PrepSteps = [.. steps],
            Columns = [.. features.Split(',').Select(f => Column(f, "Feature")), Column("y", "Label"), Column("z", "Exclude")],
        };

        var columns = ScoringPrep.InputColumns(schema).Select(c => c.Name).ToArray();

        Assert.Equal(needed.Split(','), columns);
        // The steps themselves are the judge: a file of those columns has every feature once prepared, and one short of any of them does not.
        Assert.True(HasEveryFeature(columns), what);
        Assert.All(columns, left => Assert.False(HasEveryFeature([.. columns.Where(c => c != left)]), $"{what}: without {left}"));

        bool HasEveryFeature(string[] header)
        {
            if (header.Length == 0) return false;
            string Cell(string column) => column switch { "day" or "raw" => "2026-01-02", "v" => "\"[1,2]\"", _ => "1" };
            var row = string.Join(',', header.Select(Cell));
            var prepared = Prepared($"{string.Join(',', header)}\n{row}\n{row}\n", schema)[0].Split(',');
            return features.Split(',').All(prepared.Contains);
        }
    }

    [Fact]
    public void A_column_the_model_reads_itself_has_its_type_and_one_it_is_made_from_does_not()
    {
        var schema = Schema(
            new PrepStep { Type = "rename-columns", Mapping = new() { ["raw"] = "x" } },
            new PrepStep { Type = "add-column", Column = "c", Expression = "copy:source" });

        Assert.Equal([("raw", "Numeric"), ("source", null)], ScoringPrep.InputColumns(schema));
    }
}
