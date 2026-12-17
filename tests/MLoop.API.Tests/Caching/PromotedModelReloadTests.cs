using System.Net.Http.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.ML;
using MLoop.API.Caching;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;

namespace MLoop.API.Tests.Caching;

/// <summary>
/// The server answers with the model in production after a promotion and a rollback, also in a project whose files share one write time
/// (checked out, or copied as a whole): the copy in the slot keeps the time of the staged model, so its own time does not tell it from
/// the one it replaced.
/// </summary>
public class PromotedModelReloadTests(TestWebApplicationFactory factory) : IClassFixture<TestWebApplicationFactory>
{
    private const string Model = "onetime";
    private static readonly DateTime OneTime = new(2026, 1, 2, 3, 4, 5, DateTimeKind.Utc);

    private sealed class Row
    {
        public float X { get; set; }
        public float Y { get; set; }
    }

    private sealed class Answer
    {
        public float Score { get; set; }
    }

    private async Task SeedAsync(string experimentId, float slope)
    {
        var store = factory.Services.GetRequiredService<IExperimentStore>();
        var path = store.GetExperimentPath(Model, experimentId);
        Directory.CreateDirectory(path);
        var ml = new MLContext(seed: 42);
        var data = ml.Data.LoadFromEnumerable(Enumerable.Range(1, 20).Select(i => new Row { X = i, Y = slope * i }));
        var model = ml.Transforms.Concatenate("Features", "X")
            .Append(ml.Regression.Trainers.SingleThreadSdca(labelColumnName: "Y")).Fit(data);
        ml.Model.Save(model, data.Schema, Path.Combine(path, ExperimentLayout.ModelFileName));
        await store.SaveAsync(Model, new ExperimentData
        {
            ModelName = Model,
            ExperimentId = experimentId,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "regression",
            Config = new ExperimentConfig { DataFile = "train.csv", LabelColumn = "Y", Metric = "r_squared", TimeLimitSeconds = 60, TestSplit = 0.2 },
            Metrics = new Dictionary<string, double> { ["r_squared"] = 0.8, ["rmse"] = 1.0 },
        }, CancellationToken.None);
        foreach (var file in Directory.GetFiles(path))
            File.SetLastWriteTimeUtc(file, OneTime);
    }

    private float ServedAnswerForTen()
    {
        var staged = factory.Services.GetRequiredService<IExperimentStore>().GetExperimentPath(Model, "exp-001");
        var slot = Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(staged)!)!, ExperimentLayout.ProductionDirectory, ExperimentLayout.ModelFileName);
        Assert.Equal(OneTime, File.GetLastWriteTimeUtc(slot));   // the case this test is about
        var ml = new MLContext(seed: 42);
        var scored = factory.Services.GetRequiredService<IModelCache>().GetOrLoad(slot).Transform(ml.Data.LoadFromEnumerable([new Row { X = 10 }]));
        return ml.Data.CreateEnumerable<Answer>(scored, reuseRowObject: false, ignoreMissingColumns: true).Single().Score;
    }

    [Fact]
    public async Task The_model_in_production_answers_after_a_promotion_and_after_a_rollback_when_every_file_has_one_write_time()
    {
        using var client = factory.CreateClient();
        await SeedAsync("exp-001", slope: 2);
        await SeedAsync("exp-002", slope: 5);

        (await client.PostAsJsonAsync("/promote", new { name = Model, experimentId = "exp-001", force = true })).EnsureSuccessStatusCode();
        var first = ServedAnswerForTen();
        (await client.PostAsJsonAsync("/promote", new { name = Model, experimentId = "exp-002", force = true })).EnsureSuccessStatusCode();
        var second = ServedAnswerForTen();
        (await client.PostAsJsonAsync("/rollback", new { name = Model })).EnsureSuccessStatusCode();
        var back = ServedAnswerForTen();

        Assert.True(second > first + 15, $"the promoted model was not the one that answered: {first} -> {second}");
        Assert.Equal(first, back);
    }
}
