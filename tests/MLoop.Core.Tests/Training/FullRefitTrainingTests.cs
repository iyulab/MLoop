using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Contracts;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Training;
using MLoop.Tests.Common;

namespace MLoop.Core.Tests.Training;

/// <summary>
/// A run asked for a final fit on every row (<see cref="TrainingConfig.RefitFull"/>) reports what the run without it reports, and hands back,
/// beside the measured model, one that has learned from the held-out rows.
/// </summary>
[Collection("FileSystem")]
[Trait(TestCategories.Category, TestCategories.Integration)]
public class FullRefitTrainingTests
{
    private const int Rows = 300;

    private sealed class Row
    {
        public float X1 { get; set; }
        public float X2 { get; set; }
        public string Note { get; set; } = "";
        public bool Hit { get; set; }
        public string Kind { get; set; } = "";
        public float Amount { get; set; }
        public float Price { get; set; }
    }

    private static readonly string[] Kinds = ["low", "mid", "high"];

    private static List<Row> Table()
    {
        var random = new Random(5);
        return [.. Enumerable.Range(0, Rows).Select(_ =>
        {
            var (x1, x2) = ((float)(random.NextDouble() * 2 - 1), (float)(random.NextDouble() * 2 - 1));
            var signal = 1.5 * x1 - x2 + (random.NextDouble() - 0.5);
            return new Row
            {
                X1 = x1, X2 = x2, Hit = signal > 0, Kind = Kinds[signal < -0.6 ? 0 : signal < 0.6 ? 1 : 2], Amount = (float)(10 * signal), Price = (float)Math.Exp(signal),
                Note = $"{(signal > 0 ? "good fast fine" : "late bad worn")} item {random.Next(1000)}",
            };
        })];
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

    private static async Task<(TrainedModel Trained, IDataView Data, MLContext Context)> TrainAsync(
        string task, string label, bool refit, bool ensemble = false, bool portable = false, string? learns = null)
    {
        var ctx = new MLContext(seed: 42);
        // The other labels and, unless the text is what is tried, the text are left out: each tells the label.
        string[] dropped = [.. new[] { "Hit", "Kind", "Amount", "Price" }.Where(c => c != label), .. portable ? Array.Empty<string>() : ["Note"]];
        var rows = ctx.Data.LoadFromEnumerable(Table());
        var data = ctx.Transforms.DropColumns(dropped).Fit(rows).Transform(rows);
        var trained = await new TrainingRunner(ctx, new Provider(ctx, data)).RunAsync(new TrainingConfig
        {
            ModelName = "r",
            DataFile = "synthetic",
            LabelColumn = label,
            Task = task,
            TimeLimitSeconds = 120,
            MaxTrials = ensemble ? 12 : 4,
            Metric = "auto",
            RefitFull = refit,
            Ensemble = ensemble,
            Portable = portable,
            LabelTransform = learns,
        });
        return (trained, data, ctx);
    }

    private static float[] Answers(MLContext ctx, ITransformer model, IDataView data)
    {
        var scored = model.Transform(data);
        return scored.Schema["Score"].Type is VectorDataViewType
            ? [.. scored.GetColumn<float[]>("Score").SelectMany(s => s)]
            : [.. scored.GetColumn<float>("Score")];
    }

    [Theory]
    [InlineData("binary-classification", "Hit")]
    [InlineData("multiclass-classification", "Kind")]
    [InlineData("regression", "Amount")]
    public async Task TheMetricsStay_AndTheOtherModelLearnedEveryRow(string task, string label)
    {
        var (plain, _, _) = await TrainAsync(task, label, refit: false);
        var (trained, data, ctx) = await TrainAsync(task, label, refit: true);

        Assert.Null(plain.RefittedModel);
        Assert.Null(plain.Refit);
        Assert.Equal(Rows, trained.Refit!.Rows);
        Assert.Null(trained.Refit.SkippedBecause);
        Assert.NotNull(trained.RefittedModel);
        Assert.Equal(plain.BestTrainer, trained.BestTrainer);
        Assert.Equal(plain.Metrics.OrderBy(m => m.Key), trained.Metrics.OrderBy(m => m.Key));
        Assert.Equal(plain.Calibration?.Method, trained.Calibration?.Method);
        // Another model than the measured one, over the same columns.
        Assert.NotEqual(Answers(ctx, trained.Model, data), Answers(ctx, trained.RefittedModel!, data));
    }

    [Theory]
    [InlineData("regression", "Amount")]
    [InlineData("multiclass-classification", "Kind")]
    public async Task ABlend_IsFittedAgainMemberByMember(string task, string label)
    {
        var (trained, data, ctx) = await TrainAsync(task, label, refit: true, ensemble: true);

        Assert.Null(trained.Refit!.SkippedBecause);
        Assert.Equal(Rows, trained.Refit!.Rows);
        Assert.NotEqual(Answers(ctx, trained.Model, data), Answers(ctx, trained.RefittedModel!, data));
    }

    [Fact]
    public async Task AModelOfTheLogarithm_AnswersInTheLabelsUnitAfterTheFitToo()
    {
        var (trained, data, ctx) = await TrainAsync("regression", "Price", refit: true, learns: "log");

        Assert.Null(trained.Refit!.SkippedBecause);
        Assert.Equal(Rows, trained.Refit.Rows);
        var answers = Answers(ctx, trained.RefittedModel!, data);
        Assert.All(answers, a => Assert.True(a > 0));
        Assert.True(ctx.Regression.Evaluate(trained.RefittedModel!.Transform(data), "Price").RSquared > .5);
    }

    [Fact]
    public async Task APortableModel_LearnsTheCharactersOfTheHeldOutRowsToo()
    {
        var (trained, data, ctx) = await TrainAsync("binary-classification", "Hit", refit: true, portable: true);

        Assert.Equal(Rows, trained.Refit!.Rows);
        Assert.Equal(Rows, trained.RefittedModel!.Transform(data).GetColumn<float>("Score").Count());
    }

    [Theory]
    [InlineData("clustering")]
    [InlineData("ranking")]
    [InlineData("forecasting")]
    public async Task ATaskWithoutATrainerSearch_IsRefused(string task)
    {
        var refused = await Assert.ThrowsAsync<InvalidOperationException>(() => TrainAsync(task, "Amount", refit: true));

        Assert.Contains("final fit on all rows", refused.Message);
    }

    [Fact]
    public void TheNote_SaysWhoseTheMetricsAre()
    {
        Assert.Contains("1,234 rows", new FullRefit { Rows = 1234 }.Note());
        Assert.Contains("not of the saved one", new FullRefit { Rows = 1234 }.Note());
        Assert.Contains("the fit failed", new FullRefit { SkippedBecause = "the fit failed" }.Note());
    }
}
