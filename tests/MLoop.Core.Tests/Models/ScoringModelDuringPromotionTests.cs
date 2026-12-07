using System.Collections.Concurrent;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Core.Tests.Models;

/// <summary>
/// A model is several files — the archive, its calibration, its decision threshold. Loaded while a promotion replaces the production slot,
/// they are the files of one promotion, never the model of one with the threshold of another.
/// </summary>
public sealed class ScoringModelDuringPromotionTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mloop-load-during-promotion-" + Guid.NewGuid());
    private readonly string _production;

    public ScoringModelDuringPromotionTests()
    {
        _production = Path.Combine(_root, ExperimentLayout.ModelsDirectory, "default", ExperimentLayout.ProductionDirectory);
        Directory.CreateDirectory(Path.Combine(_root, ".mloop"));
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private sealed class Row
    {
        public bool Label { get; set; }
        [VectorType(1)] public float[] Features { get; set; } = [];
    }

    [Fact]
    public async Task EveryLoad_ReadsTheFilesOfOnePromotion()
    {
        // "up" answers x = 1 with a high probability and has a threshold nothing reaches; "down" the opposite of both.
        var up = Prepared("up", rising: true, threshold: 0.9999);
        var down = Prepared("down", rising: false, threshold: 0.0001);
        var model = Path.Combine(_production, ExperimentLayout.ModelFileName);
        // Each slot alone reads as whole, so what reads as mixed below is.
        foreach (var slot in new[] { down, up })
        {
            Promote(slot);
            Assert.Equal("whole", Answer(new MLContext(1), model));
        }
        var answers = new ConcurrentDictionary<string, int>();
        using var stop = new CancellationTokenSource();

        var promoted = 0;
        var promoting = Task.Run(() =>
        {
            try
            {
                for (var i = 0; i < 100; i++)
                {
                    try
                    {
                        Promote(i % 2 == 0 ? down : up);
                        promoted++;
                    }
                    // Windows does not rename a folder a reader has a file of open; a promotion that met readers for its whole
                    // wait is refused and leaves the slot as it was.
                    catch (Exception ex) when (OperatingSystem.IsWindows() && ex is (IOException or UnauthorizedAccessException))
                    {
                    }
                }
            }
            finally
            {
                stop.Cancel();
            }
        }, TestContext.Current.CancellationToken);
        var loading = Enumerable.Range(0, 3).Select(_ => Task.Run(() =>
        {
            var ml = new MLContext(1);
            while (!stop.IsCancellationRequested)
            {
                string answer;
                try
                {
                    answer = Answer(ml, model);
                }
                catch (Exception ex)
                {
                    answer = "failed: " + ex.GetType().Name;
                }
                answers.AddOrUpdate(answer, 1, (_, n) => n + 1);
                Thread.Sleep(2);
            }
        }, TestContext.Current.CancellationToken)).ToList();
        await Task.WhenAll([promoting, .. loading]);

        Assert.True(promoted >= 10, $"{promoted} promotions went through: the loads met too few to say anything");
        Assert.True(answers.Keys.All(k => k == "whole"), string.Join(" · ", answers.Select(a => $"{a.Key} {a.Value}")));
    }

    private static string Answer(MLContext ml, string model)
    {
        var scored = ScoringModel.Load(ml, model, _ => { }).Transform(ml.Data.LoadFromEnumerable([new Row { Features = [1f] }]));
        var high = scored.GetColumn<float>("Probability").Single() > 0.5f;
        var yes = scored.GetColumn<bool>("PredictedLabel").Single();
        return high == yes ? "mixed" : "whole";
    }

    private string Prepared(string name, bool rising, double threshold)
    {
        var directory = Path.Combine(_root, name);
        Directory.CreateDirectory(directory);
        var ml = new MLContext(1);
        var rows = Enumerable.Range(0, 40).Select(i => new Row { Features = [i % 2], Label = (i % 2 == 1) == rising });
        var model = ml.BinaryClassification.Trainers.SingleThreadSdcaLogisticRegression().Fit(ml.Data.LoadFromEnumerable(rows));
        var path = Path.Combine(directory, ExperimentLayout.ModelFileName);
        ml.Model.Save(model, null, path);
        new DecisionThreshold(threshold, 0.9, 0.9, 0.5, 40, "t.csv", null, DateTimeOffset.UnixEpoch).WriteBeside(path);
        return directory;
    }

    private void Promote(string from)
    {
        // Under the model's lock, as every promotion is.
        using var held = ProductionSlotLock.AcquireAsync(_root, "default").GetAwaiter().GetResult();
        var incoming = ProductionSlot.BeginIncoming(_production);
        foreach (var file in Directory.GetFiles(from))
            File.Copy(file, Path.Combine(incoming, Path.GetFileName(file)));
        // The pointer last, as a promotion writes it; each promotion has its own time.
        File.WriteAllText(Path.Combine(incoming, ExperimentLayout.MetadataFileName),
            $"{{\"experimentId\":\"{Path.GetFileName(from)}\",\"promotedAt\":\"{DateTime.UtcNow:O}\",\"modelSha256\":\"{ModelFingerprint.Sha256(Path.Combine(incoming, ExperimentLayout.ModelFileName))}\"}}");
        ProductionSlot.Commit(_production);
    }
}
