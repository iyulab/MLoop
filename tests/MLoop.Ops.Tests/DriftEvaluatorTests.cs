using System.Globalization;
using System.Text.Json;
using AwesomeAssertions;
using MLoop.Core.Monitoring;
using MLoop.Core.Storage;
using MLoop.DataStore.Services;
using MLoop.Ops.Interfaces;
using MLoop.Ops.Services;

namespace MLoop.Ops.Tests;

public class DriftEvaluatorTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"mloop-drift-{Guid.NewGuid():N}");
    private readonly FilePredictionLogger _logs;

    public DriftEvaluatorTests()
    {
        Directory.CreateDirectory(_root);
        _logs = new FilePredictionLogger(_root);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    private string Production => Path.Combine(_root, ExperimentLayout.ModelsDirectory, "m", ExperimentLayout.ProductionDirectory);

    private void Promote(string experimentId, bool withProfile = true, double? yesShareAtTraining = null, int profileRows = 1000, string? task = null)
    {
        Directory.CreateDirectory(Production);
        File.WriteAllText(Path.Combine(Production, ExperimentLayout.MetadataFileName),
            JsonSerializer.Serialize(new { experimentId, task }, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase }));
        if (!withProfile)
            return;
        var rows = Enumerable.Range(0, profileRows).Select(i => new[] { (i % 100).ToString(CultureInfo.InvariantCulture) }).ToArray();
        var profile = DriftProfile.Build(rows, [("x", true)]);
        if (yesShareAtTraining is { } share)
            profile = profile with
            {
                Prediction = DriftProfile.PredictionProfileOf("binary-classification",
                    Enumerable.Range(0, 1000).Select(i => (object?)(i < share * 1000 ? "yes" : "no")).ToList()),
            };
        File.WriteAllText(Path.Combine(Production, ExperimentLayout.DriftProfileFileName),
            JsonSerializer.Serialize(profile, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase }));
    }

    private async Task Log(string experimentId, int count, Func<int, double> x, Func<int, string>? site = null, Func<int, string>? answer = null)
    {
        for (var i = 0; i < count; i++)
        {
            var input = new Dictionary<string, object> { ["x"] = x(i) };
            if (site is not null)
                input["site"] = site(i);
            await _logs.LogPredictionAsync("m", experimentId, input, answer?.Invoke(i) ?? "1");
        }
    }

    [Fact]
    public async Task ATextModelsProfileThatListsANumericColumnOfItsTrainingTable_DoesNotReadTheTrafficsAbsenceOfItAsDrift()
    {
        // A question-answering table's answer position, profiled before text tasks left such columns out: the traffic never carries it.
        Promote("exp-001", task: "question-answering");
        for (var i = 0; i < DriftEvaluator.MinimumRows; i++)
            await _logs.LogPredictionAsync("m", "exp-001", new Dictionary<string, object> { ["context"] = "Bob works at Acme.", ["question"] = "Who?" }, "Bob");

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.Measured);
        check.Report!.Judged.Should().BeEmpty("the only profiled column is not an input of a text model");
        check.Message.Should().Contain("No profiled feature to compare");
    }

    [Fact]
    public async Task TheAnswersAreReadAgainstAUsualPeriod_WithoutTheWindowItself()
    {
        Promote("exp-001", yesShareAtTraining: 0.1, task: "binary-classification");
        const int Rows = DriftEvaluator.MinimumRows;
        var logged = 0;
        // A window's answers, a second apart from the last one's.
        Task Answer(int yes) => _logs.LogBatchAsync("m", "exp-001", [.. Enumerable.Range(0, Rows).Select(i => new MLoop.DataStore.Interfaces.PredictionLogEntry(
            "m", "exp-001", new Dictionary<string, object> { ["x"] = i % 100 }, i % 100 < yes ? "yes" : "no", null,
            DateTimeOffset.UtcNow.AddHours(-1).AddSeconds(logged++ / Rows)))]);
        var usual = new UsualPeriod(DateTimeOffset.Now.AddDays(-1), null);
        // Far from training's one in ten in every window, and no two windows alike.
        foreach (var share in new[] { 40, 50, 45, 55 })
            await Answer(share);
        var few = await DriftEvaluator.CheckAsync(_root, _logs, "m", Rows, usual: usual);
        few.Usual.Should().BeNull("three windows are left besides the one compared");
        few.Message.Should().Contain("at least 4 windows of 300 are needed");

        await Answer(48);
        var ordinary = await DriftEvaluator.CheckAsync(_root, _logs, "m", Rows, usual: usual);
        ordinary.Report!.Prediction!.Level.Should().Be(DriftLevel.Significant);
        ordinary.Usual!.Windows.Should().Be(4);
        ordinary.Usual.Outside.Should().BeFalse();
        ordinary.Message.Should().Contain("within its own swing");

        await Answer(95);
        var moved = await DriftEvaluator.CheckAsync(_root, _logs, "m", Rows, usual: usual);
        moved.Usual!.Outside.Should().BeTrue();
        (await DriftEvaluator.CheckAsync(_root, _logs, "m", Rows)).Usual.Should().BeNull("no period was named");
    }

    [Fact]
    public async Task RowsLoggedAsTheyWereSent_AreReadAsTrainingPreparedThem()
    {
        // The model was trained after a step that renames raw to x: the server logs raw.
        Promote("exp-001", task: "regression");
        var experiment = Path.Combine(Production, "..", ExperimentLayout.StagingDirectory, "exp-001");
        Directory.CreateDirectory(experiment);
        File.WriteAllText(Path.Combine(experiment, ExperimentLayout.MetadataFileName), "{}");
        File.WriteAllText(Path.Combine(experiment, ExperimentLayout.ConfigFileName),
            """{"inputSchema":{"capturedAt":"2026-01-01T00:00:00Z","columns":[{"name":"x","dataType":"Numeric","purpose":"Feature"}],"prepSteps":[{"type":"rename-columns","mapping":{"raw":"x"}}]}}""");
        for (var i = 0; i < DriftEvaluator.MinimumRows; i++)
            await _logs.LogPredictionAsync("m", "exp-001", new Dictionary<string, object> { ["raw"] = (double)(i % 100), ["site"] = "a" }, "1");

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m", sliceColumn: "site");

        check.Report!.Judged.Should().ContainSingle(f => f.Column == "x");
        check.Report.Level.Should().Be(DriftLevel.None);
        check.Slices.Should().ContainSingle(s => s.Value == "a");
    }

    [Fact]
    public async Task ATableModelsMissingColumnInTheTraffic_StillReadsAsTheLargestDrift()
    {
        // The same profile and the same traffic for a model that does read feature columns: the column vanished, and that is drift.
        Promote("exp-001", task: "binary-classification");
        for (var i = 0; i < DriftEvaluator.MinimumRows; i++)
            await _logs.LogPredictionAsync("m", "exp-001", new Dictionary<string, object> { ["context"] = "Bob works at Acme." }, "yes");

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.Measured);
        check.Report!.Judged.Should().NotBeEmpty();
        check.Report.Level.Should().Be(DriftLevel.Significant);
    }

    [Theory]
    [InlineData(100, true)]
    [InlineData(150, false)]
    [InlineData(1000, false)]
    public async Task ASmallTrainingProfile_IsReadButTheAnswerSaysHowMuchItWeighs(int profileRows, bool cautions)
    {
        Promote("exp-001", profileRows: profileRows);
        await Log("exp-001", DriftEvaluator.MinimumRows, i => i % 100);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.Measured);
        (check.Message?.Contains($"training profile holds only {profileRows} rows") ?? false).Should().Be(cautions);
    }

    [Fact]
    public async Task WithoutProduction_ItSaysSo()
        => (await DriftEvaluator.CheckAsync(_root, _logs, "m")).Status.Should().Be(DriftCheckStatus.NoProduction);

    [Fact]
    public async Task AModelWithoutAProfile_IsNotMeasured_AndTheMessageSaysHowToStart()
    {
        Promote("exp-001", withProfile: false);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.NoProfile);
        check.Message.Should().Contain("Retrain and promote");
    }

    [Theory]
    [InlineData("recommendation", "a")]
    [InlineData("forecasting", "a")]
    [InlineData("image-anomaly", "an")]
    public async Task ATaskThatReadsNoFeatureColumns_IsToldItHasNothingToProfile_NotToRetrain(string task, string article)
    {
        Promote("exp-001", withProfile: false, task: task);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.NoProfile);
        check.Message.Should().Contain("reads no feature columns").And.Contain($"is {article} {task} model").And.NotContain("Retrain");
    }

    [Theory]
    [InlineData("text-classification")]
    [InlineData("binary-classification")]
    public async Task ATaskThatRecordsAProfile_ButHasNone_IsStillToldToRetrain(string task)
    {
        Promote("exp-001", withProfile: false, task: task);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.NoProfile);
        check.Message.Should().Contain("Retrain and promote").And.NotContain("reads no feature columns");
    }

    [Fact]
    public async Task TooFewPredictions_AreNotCompared()
    {
        Promote("exp-001");
        await Log("exp-001", 50, i => i);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.TooFewRows);
        check.Rows.Should().Be(50);
    }

    [Fact]
    public async Task OnlyTheProductionModelsOwnPredictions_AreCompared()
    {
        Promote("exp-002");
        await Log("exp-001", 300, _ => 1000);      // an earlier model's traffic, far off
        await Log("exp-002", 300, i => i % 100);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Status.Should().Be(DriftCheckStatus.Measured);
        check.Rows.Should().Be(300);
        check.Report!.Level.Should().Be(DriftLevel.None);
    }

    [Fact]
    public async Task ASlice_ShowsWhereTheInputsMoved()
    {
        Promote("exp-001");
        await Log("exp-001", 800, i => i % 2 == 0 ? i % 100 : 95 + i % 5, i => i % 2 == 0 ? "steady" : "moved");

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m", sliceColumn: "site");

        check.Slices!.Select(s => s.Value).Should().Equal("moved", "steady");
        check.Slices![0].Report.Level.Should().Be(DriftLevel.Significant);
        check.Slices![1].Report.Level.Should().Be(DriftLevel.None);
    }

    [Fact]
    public async Task TheModelsAnswers_AreComparedWithItsAnswersAtTraining()
    {
        Promote("exp-001", yesShareAtTraining: 0.2);
        await Log("exp-001", 400, i => i % 100, answer: i => i % 2 == 0 ? "yes" : "no");

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Report!.Level.Should().Be(DriftLevel.None);            // the inputs held
        check.Report.Prediction!.Level.Should().Be(DriftLevel.Significant);
        check.Report.Prediction.MostChangedBin.Should().Be("no");   // 0.8 → 0.5 (yes moves as much the other way)
        check.Message.Should().Contain("Answers: significant drift");
        var signal = JsonSerializer.SerializeToElement(DriftEvaluator.Signal(check.Report));
        signal.GetProperty("prediction").GetProperty("column").GetString().Should().Be(DriftProfile.PredictionColumn);
        signal.GetProperty("level").GetString().Should().Be("None");
    }

    [Fact]
    public async Task WithoutAnAnswerProfile_TheSignalSaysSo()
    {
        Promote("exp-001");
        await Log("exp-001", 300, i => i % 100);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Report!.Prediction.Should().BeNull();
        JsonSerializer.SerializeToElement(DriftEvaluator.Signal(check.Report)).GetProperty("prediction").ValueKind
            .Should().Be(JsonValueKind.Null);
    }

    // Values past the training range are read apart from the PSI: named in the message and the signal, and never a reason for the level to move.
    [Fact]
    public async Task ValuesPastTheTrainingRange_AreNamedInTheMessageAndTheSignal()
    {
        Promote("exp-001", profileRows: 5000);
        await Log("exp-001", 300, i => i < 12 ? 1000 + i : i % 100);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        var x = check.Report!.Features.Single(f => f.Column == "x");
        x.Range!.Above.Should().Be(12);
        x.Range.Notable.Should().BeTrue();
        check.Message.Should().Contain("Values past the training range, counted apart from the PSI: 'x' (12 of 300 above the training maximum).");
        var signal = JsonSerializer.SerializeToElement(DriftEvaluator.Signal(check.Report));
        signal.GetProperty("rangeNotable").EnumerateArray().Select(e => e.GetString()).Should().Equal("x");
        var range = signal.GetProperty("features")[0].GetProperty("range");
        range.GetProperty("above").GetInt32().Should().Be(12);
        range.GetProperty("below").GetInt32().Should().Be(0);
        range.GetProperty("windowValues").GetInt32().Should().Be(300);
        range.GetProperty("notable").GetBoolean().Should().BeTrue();
    }

    [Fact]
    public async Task AWindowInsideTheTrainingRange_SaysNothingAboutTheRange()
    {
        Promote("exp-001", profileRows: 5000);
        await Log("exp-001", 300, i => i % 100);

        var check = await DriftEvaluator.CheckAsync(_root, _logs, "m");

        check.Message.Should().NotContain("training range");
        var signal = JsonSerializer.SerializeToElement(DriftEvaluator.Signal(check.Report!));
        signal.GetProperty("rangeNotable").GetArrayLength().Should().Be(0);
        signal.GetProperty("features")[0].GetProperty("range").GetProperty("notable").GetBoolean().Should().BeFalse();
    }

    [Fact]
    public async Task TheTrigger_MeetsTheDriftCondition_OnSignificantDrift()
    {
        Promote("exp-001");
        await Log("exp-001", 300, _ => 99);
        var trigger = new CompositeRetrainingTrigger(_root, new FileFeedbackCollector(_root), _logs);

        var result = (await trigger.EvaluateAsync("m", [RetrainingDefaults.Drift()])).ConditionResults.Single();

        result.IsMet.Should().BeTrue();
        result.Drift!.Features.Single().Column.Should().Be("x");
        result.CurrentValue.Should().BeGreaterThanOrEqualTo(RetrainingDefaults.DriftThreshold);
    }
}
