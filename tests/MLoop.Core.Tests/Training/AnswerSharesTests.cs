using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Contracts;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Training;
using MLoop.Search;
using MLoop.Tests.Common;

namespace MLoop.Core.Tests.Training;

/// <summary>A column read by the answers its values had (<see cref="AnswerShares"/>).</summary>
[Trait(TestCategories.Category, TestCategories.Unit)]
public class AnswerSharesTests
{
    private sealed class Row
    {
        public string Place { get; set; } = "";
        public string Lot { get; set; } = "";
        public float Size { get; set; }
        public float Times { get; set; } = 1;
        public string Kind { get; set; } = "";
    }

    private static readonly ColumnRoles Roles = new("Kind", [new("Place", ColumnRole.Ignored), new("Size", ColumnRole.Numeric)]);

    private static float[][] Shares(IDataView data) => [.. data.GetColumn<float[]>(AnswerShares.ColumnOf("Place"))];

    private static (ITransformer Step, IDataView Train, ColumnRoles Roles) Fit(MLContext ml, IEnumerable<Row> rows, string? group = null, string? weight = null)
    {
        var (roles, step, train) = AnswerShares.FitAndApply(ml, Roles, ml.Data.LoadFromEnumerable(rows), ["Place"], group, weight);
        return (step, train, roles);
    }

    [Fact]
    public void AValueIsReadAsTheSharesOfItsRows_AndOneNeverSeenAsNothingKnown()
    {
        var ml = new MLContext(1);
        // 30 rows of "a": all x. 10 of "b": all y. 20 empty: half and half.
        var rows = Enumerable.Range(0, 60).Select(i => new Row { Place = i < 30 ? "a" : i < 40 ? "b" : "", Kind = i < 30 ? "x" : i < 40 ? "y" : i % 2 == 0 ? "x" : "z" }).ToList();
        var (step, _, roles) = Fit(ml, rows);

        var read = Shares(step.Transform(ml.Data.LoadFromEnumerable(new[] { "a", "b", "", "new" }.Select(p => new Row { Place = p }))));

        // x is 40 of 60 rows, y 10, z 10; each count starts from 10 rows of those shares.
        Assert.Equal(Math.Log((30 + 10 * 40 / 60.0) / 40 / (40 / 60.0)), read[0][0], 4);
        Assert.Equal(Math.Log((0 + 10 * 10 / 60.0) / 40 / (10 / 60.0)), read[0][1], 4);
        Assert.Equal(Math.Log(31), read[0][3], 4);
        Assert.Equal(Math.Log((10 + 10 * 10 / 60.0) / 20 / (10 / 60.0)), read[1][1], 4);
        Assert.Equal(Math.Log(21), read[2][3], 4);
        Assert.Equal([0f, 0f, 0f, 0f], read[3]);
        Assert.Equal(ColumnRole.Numeric, roles.RoleOf(AnswerShares.ColumnOf("Place")));
        Assert.Equal(ColumnRole.Ignored, roles.RoleOf("Place"));
    }

    [Fact]
    public void ATrainingRowDoesNotReadItsOwnAnswer()
    {
        var ml = new MLContext(1);
        var (step, train, _) = Fit(ml, Enumerable.Range(0, 200).Select(i => new Row { Place = $"only {i}", Kind = i % 3 == 0 ? "x" : "y" }));

        Assert.All(Shares(train), s => Assert.Equal([0f, 0f], s));
        Assert.All(Shares(step.Transform(train)), s => Assert.NotEqual(0f, s[0]));
    }

    [Fact]
    public void ARowDoesNotReadTheAnswersOfItsGroup()
    {
        var ml = new MLContext(1);
        // Each place is one lot's: another row of the lot would tell.
        var (_, train, _) = Fit(ml, Enumerable.Range(0, 200).Select(i => new Row { Place = $"p{i / 10}", Lot = $"l{i / 10}", Kind = i / 10 % 2 == 0 ? "x" : "y" }), group: "Lot");

        Assert.All(Shares(train), s => Assert.Equal([0f, 0f], s));
    }

    [Fact]
    public void AWeightedRowCountsAsItsWeight()
    {
        var ml = new MLContext(1);
        Row[] once = [new() { Place = "a", Kind = "x", Times = 3 }, new() { Place = "a", Kind = "y" }, new() { Place = "b", Kind = "y", Times = 2 }];
        var repeated = once.SelectMany(r => Enumerable.Repeat(new Row { Place = r.Place, Kind = r.Kind }, (int)r.Times));
        var ask = ml.Data.LoadFromEnumerable(new[] { new Row { Place = "a" }, new Row { Place = "b" } });

        var weighted = Shares(Fit(ml, once, weight: "Times").Step.Transform(ask));
        var plain = Shares(Fit(ml, repeated).Step.Transform(ask));

        for (var i = 0; i < 2; i++)
            Assert.Equal(plain[i].Select(v => Math.Round(v, 4)), weighted[i].Select(v => Math.Round(v, 4)));
    }

    private sealed class Provider(MLContext ctx, IDataView data) : IDataProvider
    {
        public IDataView LoadData(string filePath, string? labelColumn = null, string? taskType = null,
            IEnumerable<string>? preserveColumns = null, IReadOnlyCollection<string>? featureExclusions = null, DataKind? labelKind = null) => data;
        public bool ValidateLabelColumn(IDataView d, string labelColumn) => d.Schema.GetColumnOrNull(labelColumn).HasValue;
        public DataSchema GetSchema(IDataView d) => new() { Columns = [], RowCount = 0 };
        public (IDataView trainSet, IDataView testSet) SplitData(IDataView d, double testFraction = 0.2)
        {
            var split = ctx.Data.TrainTestSplit(d, testFraction: testFraction, seed: 42);
            return (split.TrainSet, split.TestSet);
        }
    }

    private static List<Row> Places(bool told)
    {
        var random = new Random(3);
        var usual = Enumerable.Range(0, 150).Select(_ => random.Next(3)).ToArray();
        return [.. Enumerable.Range(0, 1500).Select(_ =>
        {
            var place = random.Next(150);
            var kind = told && random.NextDouble() < 0.85 ? usual[place] : random.Next(3);
            return new Row { Place = $"{place * 7919 % 1000}", Size = random.Next(10), Kind = new[] { "x", "y", "z" }[kind] };
        })];
    }

    private static async Task<(TrainedModel Trained, MLContext Ml, IDataView Data)> Train(List<Row> rows, string task = "multiclass-classification", bool refit = false, bool blend = false, string? splitTime = null)
    {
        var ml = new MLContext(42);
        var all = ml.Data.LoadFromEnumerable(rows);
        var data = ml.Transforms.DropColumns("Lot", "Times").Fit(all).Transform(all);
        var trained = await new TrainingRunner(ml, new Provider(ml, data)).RunAsync(new TrainingConfig
        {
            ModelName = "p",
            DataFile = "synthetic",
            LabelColumn = "Kind",
            Task = task,
            TimeLimitSeconds = 120,
            MaxTrials = blend ? 8 : 4,
            Metric = "auto",
            ColumnOverrides = new() { ["place"] = AnswerShares.TypeName },
            RefitFull = refit,
            Ensemble = blend,
            SplitTime = splitTime,
        });
        return (trained, ml, data);
    }

    [Theory]
    [Trait(TestCategories.Category, TestCategories.Integration)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task AModelAnswersFromTheColumnAsItIs_AfterItIsSavedAndReadAgain(bool refit, bool blend)
    {
        var (trained, ml, data) = await Train(Places(told: true), refit: refit, blend: blend);
        Assert.True(trained.Metrics["micro_accuracy"] > 0.75, $"{trained.Metrics["micro_accuracy"]}");

        foreach (var model in new[] { trained.Model, trained.RefittedModel }.OfType<ITransformer>())
        {
            using var file = new MemoryStream();
            ml.Model.Save(model, data.Schema, file);
            file.Position = 0;
            var before = model.Transform(data).GetColumn<float[]>("Score").ToArray();
            var after = new MLContext(1).Model.Load(file, out _).Transform(data).GetColumn<float[]>("Score").ToArray();
            Assert.Equal(before, after);
        }
        Assert.Equal(refit, trained.RefittedModel is not null);
    }

    [Fact]
    [Trait(TestCategories.Category, TestCategories.Integration)]
    public async Task AColumnThatTellsNothingScoresAsNothing()
    {
        var (trained, _, _) = await Train(Places(told: false));

        // Three even classes at random: the log-loss of knowing nothing is ln 3, in the search's own estimate as on the held-out rows.
        Assert.InRange(trained.Metrics["log_loss"], 1.05, 1.25);
        Assert.InRange(trained.ValidationScore!.Value, 1.05, 1.25);
    }

    [Theory]
    [Trait(TestCategories.Category, TestCategories.Integration)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnExportToOnnxIsRefused_NamingTheColumn(bool blend)
    {
        var (trained, ml, data) = await Train(Places(told: true), blend: blend);

        using var sink = new MemoryStream();
        var refusal = Assert.Throws<MLoop.Core.Export.OnnxExportException>(() => MLoop.Core.Export.OnnxExport.Write(
            ml, trained.Model, data, new TextLoader.Options { Columns = [] }, [.. data.Schema.Select(c => c.Name)], "Kind", sink));

        Assert.Contains("'Place'", refusal.Message);
        Assert.Contains(AnswerShares.TypeName, refusal.Message);
        Assert.Equal(0, sink.Length);
    }

    /// <summary>The shares a row reads count the answers of rows after it, which a search in time order is not to know.</summary>
    [Fact]
    public async Task ARunSplitByTimeRefusesIt()
    {
        var refusal = await Assert.ThrowsAsync<InvalidOperationException>(() => Train(Places(told: true), splitTime: "Size"));
        Assert.Contains("'place'", refusal.Message);
        Assert.Contains("split time 'Size'", refusal.Message);
    }

    [Fact]
    public async Task ATaskWithoutClassesRefusesIt()
    {
        var refusal = await Assert.ThrowsAsync<InvalidOperationException>(() => Train(Places(told: true), task: "clustering"));
        Assert.Contains(AnswerShares.TypeName, refusal.Message);
    }
}
