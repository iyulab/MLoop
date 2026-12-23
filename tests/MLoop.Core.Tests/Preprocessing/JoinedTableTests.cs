using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Preprocessing;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Tests.Preprocessing;

/// <summary>The <c>join-aggregate</c> step: another table's rows aggregated by a key, the same for the rows training reads and for those a model scores.</summary>
public sealed class JoinedTableTests : IDisposable
{
    private readonly string _project = Directory.CreateTempSubdirectory("mloop-join-").FullName;

    public void Dispose() => Directory.Delete(_project, true);

    private PrepStep Step(params string[] aggregates)
    {
        var step = new PrepStep { Type = "join-aggregate", File = "orders.csv", On = "customer", Aggregates = [.. aggregates] };
        JoinedTable.Locate([step], _project);
        return step;
    }

    private void Orders(string text) => File.WriteAllText(Path.Combine(_project, "orders.csv"), text);

    private async Task<(string[] Lines, List<PrepStep> Learned)> TrainAsync(string csv, PrepStep step)
    {
        var (input, output) = (Path.Combine(_project, "in.csv"), Path.Combine(_project, "out.csv"));
        await File.WriteAllTextAsync(input, csv);
        var learned = new List<PrepStep>();
        await new DataPipelineExecutor(new TestLogger()).ExecuteAsync(input, [step], output, learned);
        return (File.ReadAllText(output).TrimStart('\uFEFF').ReplaceLineEndings("\n").TrimEnd('\n').Split('\n'), learned);
    }

    private static InputSchemaInfo Schema(PrepStep step) => new()
    {
        CapturedAt = default,
        PrepSteps = [step],
        Columns = [new ColumnSchema { Name = "total", DataType = "Numeric", Purpose = "Feature" }],
    };

    [Fact]
    public async Task Rows_get_the_aggregates_of_their_key_and_none_of_a_key_the_table_lacks()
    {
        Orders("customer,amount,code\na,1,x\na,3,\nb,10,y\n,99,z\n");

        var (lines, learned) = await TrainAsync("customer,y\nb,1\na,2\nc,3\n", Step("amount:sum:total", "amount:mean", "code:count:codes"));

        Assert.Equal(["customer,y,total,amount_mean,codes", "b,1,10,10,1", "a,2,4,2,1", "c,3,,,0"], lines);
        Assert.Equal(64, Assert.Single(learned).FileSha256!.Length);
    }

    [Fact]
    public async Task Rows_that_are_scored_get_the_same_values_and_a_changed_table_is_said()
    {
        Orders("customer,amount\n가,1\n가,3\n7,10\n");
        var (_, learned) = await TrainAsync("customer,y\n가,1\n7,2\n", Step("amount:sum:total"));
        var warnings = new List<string>();
        Dictionary<string, object>[] rows =
        [
            new() { ["Customer"] = 7 },
            new() { ["customer"] = "가".Normalize(System.Text.NormalizationForm.FormD) },
            new() { ["customer"] = "nobody" },
        ];

        Assert.Equal(["10", "4", ""], ScoringPrep.Apply(rows, Schema(learned[0]), warnings).Select(r => r["total"]));
        Assert.Empty(warnings);

        Orders("customer,amount\n가,1\n가,3\n7,10\n7,50\n");
        Assert.Equal("60", ScoringPrep.Apply(rows, Schema(learned[0]), warnings)[0]["total"]);
        Assert.Contains("orders.csv", Assert.Single(warnings), StringComparison.Ordinal);

        // Rows that hold the columns already were prepared.
        Dictionary<string, object>[] prepared = [new() { ["customer"] = "7", ["total"] = "5" }];
        Assert.Equal("5", ScoringPrep.Apply(prepared, Schema(learned[0]), [])[0]["total"]);

        File.Delete(Path.Combine(_project, "orders.csv"));
        Assert.Contains("not there", Assert.Throws<InvalidDataException>(() => ScoringPrep.Apply(rows, Schema(learned[0]), [])).Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Training_stops_where_the_step_would_teach_nothing_or_write_over_a_column()
    {
        Orders("customer,amount\n1,5\n");

        Task<Exception> Refused(string csv, PrepStep step) => Assert.ThrowsAnyAsync<Exception>(() => TrainAsync(csv, step))
            .ContinueWith(t => (Exception)t.Result.GetBaseException(), TaskScheduler.Default);

        Assert.Contains("7 is not 7.0", (await Refused("customer,y\n1.0,1\n", Step("amount:sum:total"))).Message, StringComparison.Ordinal);
        Assert.Contains("'y'", (await Refused("customer,y\n1,1\n", Step("amount:sum:y"))).Message, StringComparison.Ordinal);
        Assert.Contains("'nothing'", (await Refused("customer,y\n1,1\n", Step("nothing:sum"))).Message, StringComparison.Ordinal);
        Assert.Contains("'customer'", (await Refused("id,y\n1,1\n", Step("amount:sum"))).Message, StringComparison.Ordinal);

        var outside = new PrepStep { Type = "join-aggregate", File = "../orders.csv", On = "customer", Aggregates = ["amount:sum"] };
        JoinedTable.Locate([outside], _project);
        Assert.Contains("not in the project", (await Refused("customer,y\n1,1\n", outside)).Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("amount:sum:total", "amount", "total")]
    [InlineData("amount:mean", "amount", "amount_mean")]
    [InlineData("ns:amount:max:top", "ns:amount", "top")]
    [InlineData("ns:amount:max", "ns:amount", "ns:amount_max")]
    [InlineData("amount", null, null)]
    [InlineData("amount:nothing", null, null)]
    [InlineData(":sum:total", null, null)]
    public void An_aggregate_is_a_column_a_function_and_maybe_a_name(string text, string? column, string? output)
    {
        var parsed = JoinedTable.Parse(text);
        Assert.Equal((column, output), (parsed?.Column, parsed?.Output));
    }

    [Fact]
    public void The_step_says_what_it_lacks_and_does_not_touch_the_label()
    {
        Assert.Equal(3, PrepStepRules.Problems(new PrepStep { Type = "join_aggregate" }).Count());
        Assert.Contains("twice", Assert.Single(PrepStepRules.Problems(Step("amount:sum:t", "amount:mean:t"))), StringComparison.Ordinal);
        Assert.NotNull(PrepStepRules.LabelProblem(Step("amount:sum:y"), "y"));
        Assert.NotNull(PrepStepRules.LabelProblem(Step("amount:sum"), "customer"));
        Assert.Null(PrepStepRules.LabelProblem(Step("amount:sum"), "y"));
    }

    private sealed class TestLogger : ILogger
    {
        public void Debug(string message) { }
        public void Info(string message) { }
        public void Warning(string message) { }
        public void Error(string message) { }
        public void Error(string message, Exception exception) { }
    }
}
