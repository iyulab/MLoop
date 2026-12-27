using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Search.Candidates;

namespace MLoop.Search.Tests;

/// <summary>
/// Text is made into features once a fit, not once for every pass a trainer makes over the rows - and the model is the one the plain chain gives.
/// </summary>
public sealed class FeaturesInMemoryTests
{
    private sealed class Row
    {
        public string Body { get; set; } = "";
        public bool Label { get; set; }
    }

    private sealed class Read
    {
        public string Words { get; set; } = "";
    }

    private static readonly TrainerColumns Columns = new("Label", "Features");

    private static IDataView Rows(MLContext ml)
    {
        string[] good = ["fine", "calm", "bright", "kind"], bad = ["late", "broken", "loud", "sour"], both = ["the", "room", "was", "today", "again"];
        var random = new Random(3);
        return ml.Data.LoadFromEnumerable(Enumerable.Range(0, 60).Select(i =>
        {
            var words = i % 2 == 0 ? good : bad;
            return new Row
            {
                Label = i % 2 == 0,
                Body = string.Join(' ', Enumerable.Range(0, 6).Select(_ => random.Next(3) == 0 ? words[random.Next(4)] : both[random.Next(5)])),
            };
        }).ToArray());
    }

    // The featurization reads the text through a step that counts the rows; the trainer passes over the rows at each of its iterations.
    private static (IEstimator<ITransformer> Featurizer, IEstimator<ITransformer> Trainer, Func<int> RowsRead) Steps(MLContext ml)
    {
        var read = 0;
        var featurizer = new EstimatorChain<ITransformer>()
            .Append<ITransformer>(ml.Transforms.CustomMapping<Row, Read>((row, to) => { Interlocked.Increment(ref read); to.Words = row.Body; }, contractName: null))
            .Append<ITransformer>(ml.Transforms.Text.FeaturizeText("Features", "Words"));
        var trainer = ml.Transforms.NormalizeMinMax("Features")
            .Append(ml.BinaryClassification.Trainers.LbfgsLogisticRegression(new() { NumberOfThreads = 1, LabelColumnName = "Label", FeatureColumnName = "Features" }));
        return (featurizer, new EstimatorChain<ITransformer>().Append<ITransformer>(trainer), () => read);
    }

    private static float[] Scores(MLContext ml, ITransformer model)
        => [.. model.Transform(Rows(ml)).GetColumn<float>("Score")];

    [Fact]
    public void TheModelIsTheOneThePlainChainGives()
    {
        var ml = new MLContext(1);
        var (featurizer, trainer, _) = Steps(ml);
        var plain = featurizer.Append(trainer).Fit(Rows(ml));
        var kept = new FeaturesInMemory(ml, featurizer, trainer, Columns, rows: 60).Fit(Rows(ml));

        Assert.Equal(Scores(ml, plain), Scores(ml, kept));
        Assert.Equal(plain.GetOutputSchema(Rows(ml).Schema).Select(c => c.Name), kept.GetOutputSchema(Rows(ml).Schema).Select(c => c.Name));
    }

    [Fact]
    public void TheTextIsNotReadAgainAtEveryPassOfTheTrainer()
    {
        var ml = new MLContext(1);
        var (featurizer, trainer, rowsRead) = Steps(ml);
        featurizer.Append(trainer).Fit(Rows(ml));
        var plain = rowsRead();
        new FeaturesInMemory(ml, featurizer, trainer, Columns, rows: 60).Fit(Rows(ml));
        var kept = rowsRead() - plain;

        Assert.True(kept <= 6 * 60, $"{kept / 60.0:F1} passes over the text");
        Assert.True(plain > 3 * kept, $"the plain chain made {plain / 60.0:F1} passes, the kept one {kept / 60.0:F1}");
    }

    [Fact]
    public void ATableTooLargeToKeep_GivesTheSameModel()
    {
        var ml = new MLContext(1);
        var (featurizer, trainer, _) = Steps(ml);
        var kept = new FeaturesInMemory(ml, featurizer, trainer, Columns, rows: 60).Fit(Rows(ml));
        var streamed = new FeaturesInMemory(ml, featurizer, trainer, Columns, rows: int.MaxValue).Fit(Rows(ml));

        Assert.Equal(Scores(ml, kept), Scores(ml, streamed));
    }

    [Fact]
    public void ASavedModelReadsBackAndAnswersTheSame()
    {
        var ml = new MLContext(1);
        var schema = Rows(ml).Schema;
        var roles = new ColumnRoles("Label", [KeyValuePair.Create("Body", ColumnRole.Text)]);
        var candidate = CandidateCatalog.Binary().First(c => c.Name == "LbfgsLogisticRegression");
        var point = candidate.Space.PointOf(new Dictionary<string, double> { ["L1Regularization"] = 0.1, ["L2Regularization"] = 0.1 });
        var model = new FeaturesInMemory(ml, Featurizer.Build(ml, schema, roles)!, candidate.Build(ml, point, Columns, new SearchSettings()), Columns, rows: 60).Fit(Rows(ml));

        using var file = new MemoryStream();
        ml.Model.Save(model, schema, file);
        file.Position = 0;
        Assert.Equal(Scores(ml, model), Scores(ml, ml.Model.Load(file, out _)));
    }
}
