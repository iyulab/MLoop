using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.Extensions.DependencyInjection;

namespace MLoop.API.Tests;

/// <summary>
/// <c>POST /train</c> trains under the project's model definition, as <c>mloop train</c> does — the
/// columns, the weight — and refuses up front what the definition asks for and the API cannot honour.
/// Its own fixture: it writes mloop.yaml, which the other suites do not expect.
/// </summary>
public class TrainDefinitionApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;
    private readonly HttpClient _client;

    public TrainDefinitionApiTests(TestWebApplicationFactory factory)
    {
        _factory = factory;
        _client = factory.CreateClient();
    }

    private string WriteData()
    {
        var csv = new StringBuilder("x,z,w,y\n");
        var rng = new Random(5);
        for (var i = 0; i < 200; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(x > 0.5 ? 3 : 1)},{(x + rng.NextDouble() * 0.4 > 0.7 ? "true" : "false")}\n");
        }
        var path = Path.Combine(_factory.TestProjectRoot, "datasets", "weighted.csv");
        File.WriteAllText(path, csv.ToString());
        return path;
    }

    private void WriteYaml(string model, string body)
        => File.WriteAllText(Path.Combine(_factory.TestProjectRoot, "mloop.yaml"),
            $"project: t\nmodels:\n  {model}:\n{body}");

    /// <summary>`mloop status` says an unset training budget is "auto"; `GET /status` used to say 300.</summary>
    [Fact]
    public async Task StatusLeavesAnUnsetTimeBudgetOut_AndReportsASetOneAsIs()
    {
        WriteYaml("sauto", "    task: binary-classification\n    label: y\n");
        File.AppendAllText(Path.Combine(_factory.TestProjectRoot, "mloop.yaml"),
            "  sset:\n    task: binary-classification\n    label: y\n    training:\n      time_limit_seconds: 42\n");

        var response = await _client.GetAsync("/status");

        response.StatusCode.Should().Be(HttpStatusCode.OK);
        var config = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("config");
        var byName = config.EnumerateArray().ToDictionary(e => e.GetProperty("name").GetString()!);
        byName["sauto"].TryGetProperty("timeLimitSeconds", out _).Should().BeFalse("an unset budget is auto, and the API leaves a null field out");
        byName["sset"].GetProperty("timeLimitSeconds").GetInt32().Should().Be(42);
    }

    [Fact]
    public async Task AWeightOnATaskItWouldNotReach_IsRefusedBeforeAJobExists()
    {
        var data = WriteData();
        WriteYaml("wclust", "    task: clustering\n    label: ''\n    weight: w\n");

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "", task = "clustering", name = "wclust" });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("weighted training applies to");
    }

    [Fact]
    public async Task ASplitGroupOnATaskItWouldNotReach_IsRefusedBeforeAJobExists_AndOneItReachesIsRecorded()
    {
        var data = WriteData();
        var refused = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "", task = "clustering", name = "gclust", splitGroup = "w" });
        refused.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await refused.Content.ReadAsStringAsync()).Should().Contain("splitting by group applies to");

        // Forty lots of five rows; the lot is a column the request names.
        var rng = new Random(5);
        var lots = Path.Combine(_factory.TestProjectRoot, "datasets", "lots.csv");
        File.WriteAllText(lots, "lot,x,z,y\n" + string.Concat(Enumerable.Range(0, 200).Select(i => (Lot: i / 5, X: rng.NextDouble()))
            .Select(r => string.Create(CultureInfo.InvariantCulture, $"L{r.Lot},{r.X:F4},{rng.NextDouble():F4},{(r.X > .5 ? "true" : "false")}\n"))));
        var response = await _client.PostAsJsonAsync("/train", new { dataFile = lots, labelColumn = "y", task = "binary-classification", name = "glots", splitGroup = "lot", timeLimitSeconds = 60, maxTrials = 2 });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString()!;
        var job = await JobWait.UntilDoneAsync(_client, jobId);
        job.GetProperty("splitGroup").GetString().Should().Be("lot");
        var experiment = await _client.GetFromJsonAsync<JsonElement>($"/experiments/{job.GetProperty("experimentId").GetString()}?name=glots");
        experiment.GetProperty("config").GetProperty("splitGroup").GetString().Should().Be("lot");
    }

    [Fact]
    public async Task APresentRule_IsRefusedWhenItCannotBeRead_AndKeepsAModelNoBetterThanItInStaging()
    {
        var rng = new Random(5);
        var pieces = Path.Combine(_factory.TestProjectRoot, "datasets", "pieces.csv");
        File.WriteAllText(pieces, "x,z,y\n" + string.Concat(Enumerable.Range(0, 200).Select(_ => rng.NextDouble())
            .Select(x => string.Create(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{(x > .5 ? "ng" : "ok")}\n"))));
        object Body(string rule) => new { dataFile = pieces, labelColumn = "y", task = "binary-classification", name = "ruled", presentRule = rule, timeLimitSeconds = 60, maxTrials = 2 };
        var refused = await _client.PostAsJsonAsync("/train", Body("ng when x is high"));
        refused.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await refused.Content.ReadAsStringAsync()).Should().Contain("present rule:");

        // The rule is how the answer was made, so no model is clearly better than it.
        var response = await _client.PostAsJsonAsync("/train", Body("ng if x > 0.5"));
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var job = await JobWait.UntilDoneAsync(_client, JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString()!);
        job.GetProperty("presentRule").GetProperty("rule").GetString().Should().Be("ng if x > 0.5");
        job.GetProperty("presentRule").GetProperty("present").GetDouble().Should().Be(0);
        job.GetProperty("promoted").GetBoolean().Should().BeFalse();
        job.GetProperty("keptInStagingReason").GetString().Should().Contain("present rule");
        var experiment = await _client.GetFromJsonAsync<JsonElement>($"/experiments/{job.GetProperty("experimentId").GetString()}?name=ruled");
        experiment.GetProperty("presentRule").GetProperty("verdict").GetString().Should().Be(job.GetProperty("presentRule").GetProperty("verdict").GetString());
    }

    [Fact]
    public async Task ASplitTime_IsRefusedBesideASplitGroup_AndTheExperimentSaysThePeriods()
    {
        var rng = new Random(5);
        var days = Path.Combine(_factory.TestProjectRoot, "datasets", "days.csv");
        File.WriteAllText(days, "day,shift,x,y\n" + string.Concat(Enumerable.Range(0, 200).Select(i => (Day: new DateTime(2024, 1, 1).AddDays(i / 2), X: rng.NextDouble()))
            .Select(r => string.Create(CultureInfo.InvariantCulture, $"{r.Day:yyyy-MM-dd},S{rng.Next(5)},{r.X:F4},{2 * r.X + .1 * rng.NextDouble():F4}\n"))));
        var refused = await _client.PostAsJsonAsync("/train", new { dataFile = days, labelColumn = "y", task = "regression", name = "gdays", splitGroup = "shift", splitTime = "day" });
        refused.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await refused.Content.ReadAsStringAsync()).Should().Contain("are both set");

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = days, labelColumn = "y", task = "regression", name = "gdays", splitTime = "day", timeLimitSeconds = 60, maxTrials = 2 });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString()!;
        var job = await JobWait.UntilDoneAsync(_client, jobId);
        job.GetProperty("splitTime").GetString().Should().Be("day");
        var experiment = await _client.GetFromJsonAsync<JsonElement>($"/experiments/{job.GetProperty("experimentId").GetString()}?name=gdays");
        experiment.GetProperty("config").GetProperty("splitTime").GetString().Should().Be("day");
        var period = experiment.GetProperty("testPeriod");
        period.GetProperty("trainTo").GetString().Should().Be("2024-03-20");
        period.GetProperty("testFrom").GetString().Should().Be("2024-03-21");
        period.GetProperty("testTimes").GetInt32().Should().Be(20);
    }

    [Fact]
    public async Task ALabelTransform_IsRefusedOffRegression_AndRecordedOnIt()
    {
        var rng = new Random(6);
        var sizes = Path.Combine(_factory.TestProjectRoot, "datasets", "sizes.csv");
        File.WriteAllText(sizes, "x,z,y\n" + string.Concat(Enumerable.Range(0, 200).Select(_ => rng.NextDouble())
            .Select(x => string.Create(CultureInfo.InvariantCulture, $"{x:F4},{rng.NextDouble():F4},{Math.Exp(7 * x):F3}\n"))));
        var refused = await _client.PostAsJsonAsync("/train", new { dataFile = sizes, labelColumn = "y", task = "multiclass-classification", name = "gsizes", labelTransform = "log" });
        refused.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await refused.Content.ReadAsStringAsync()).Should().Contain("applies to regression");

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = sizes, labelColumn = "y", task = "regression", name = "gsizes", labelTransform = "log", timeLimitSeconds = 60, maxTrials = 2 });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString()!;
        var job = await JobWait.UntilDoneAsync(_client, jobId);
        job.GetProperty("labelTransform").GetString().Should().Be("log");
        var experiment = await _client.GetFromJsonAsync<JsonElement>($"/experiments/{job.GetProperty("experimentId").GetString()}?name=gsizes");
        experiment.GetProperty("config").GetProperty("labelTransform").GetString().Should().Be("log");
        experiment.GetProperty("metrics").GetProperty("mape").GetDouble().Should().BeInRange(0, 1);
    }

    [Fact]
    public async Task ANewModelWithNoTask_IsRefusedInTheWordsOfTheRequest_NotOfTheCommandLine()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", name = "notask" });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        var error = await response.Content.ReadAsStringAsync();
        error.Should().Contain("Task not specified for model 'notask'");
        error.Should().Contain("`task` in a POST /train body", "a client of the HTTP surface has no --task");
    }

    [Fact]
    public async Task ATabularModelWithNoLabel_IsRefusedInTheWordsOfTheRequest_NotOfTheCommandLine()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, task = "binary-classification", name = "nolabel" });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        var error = await response.Content.ReadAsStringAsync();
        error.Should().Contain("Label not specified for model 'nolabel'");
        error.Should().Contain("`labelColumn` in a POST /train body", "a client of the HTTP surface has no <label> argument");
    }

    [Fact]
    public async Task AMaxTrialsOnATaskThatRunsNoSearch_IsRefusedBeforeAJobExists()
    {
        var data = WriteData();
        WriteYaml("tclust", "    task: clustering\n    label: ''\n");

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "", task = "clustering", name = "tclust", maxTrials = 3 });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("no trials to count");
    }

    [Fact]
    public async Task AMaxTrialsBelowOne_IsRefusedBeforeAJobExists()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "tzero", maxTrials = 0 });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("not a number of trials");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-0.2)]
    [InlineData(1)]
    public async Task ATestSplitOutsideZeroAndOne_IsRefusedBeforeAJobExists(double testSplit)
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "tsplit", testSplit });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("between 0 and 1");
    }

    [Fact]
    public async Task EpochsOnATaskThatDoesNotCountEpochs_AreRefusedBeforeAJobExists()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "tepochs", epochs = 3 });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("no epoch count to set");
    }

    [Fact]
    public async Task EnsembleOnATaskThatHasNoBlend_IsRefusedBeforeAJobExists()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "clustering", name = "tens", ensemble = true });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("a blend is made for binary-classification, multiclass-classification or regression");
    }

    [Fact]
    public async Task AJobAskedForABlend_RecordsItOnTheExperiment_AndEchoesItBack()
    {
        var data = WriteData();
        WriteYaml("wens", "    task: binary-classification\n    label: y\n    weight: w\n    columns:\n      z:\n        type: ignore\n");

        var response = await _client.PostAsJsonAsync("/train",
            new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "wens", timeLimitSeconds = 60, maxTrials = 10, ensemble = true });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        var job = await JobWait.UntilCompletedAsync(_client, jobId);
        job.GetProperty("ensemble").GetBoolean().Should().BeTrue("the job states what it was asked for");

        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        var experiment = await store.LoadAsync("wens", "exp-001", CancellationToken.None);
        experiment.Config.Ensemble.Should().BeTrue("the request asked for a blend, as --ensemble does");
    }

    [Fact]
    public async Task AJobToldNotToBlend_KeepsTheSingleBest_WhateverTheYamlSays()
    {
        WriteYaml("nens", "    task: binary-classification\n    label: y\n    ensemble: true\n");

        var response = await _client.PostAsJsonAsync("/train",
            new { dataFile = WriteData(), labelColumn = "y", task = "binary-classification", name = "nens", timeLimitSeconds = 60, maxTrials = 3, ensemble = false });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();
        await JobWait.UntilCompletedAsync(_client, jobId);

        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        (await store.LoadAsync("nens", "exp-001", CancellationToken.None)).Config.Ensemble.Should().BeFalse("false is --no-ensemble, not a field left out");
    }

    [Fact]
    public async Task ARequestThatRefusesAFinalFit_HasNone_WhateverTheYamlSays_AndOneThatSaysNothingLeavesItToTheYaml()
    {
        WriteYaml("nref", "    task: binary-classification\n    label: y\n    refit_full: true\n");
        var configs = _factory.Services.GetRequiredService<MLoop.Ops.Configuration.ConfigLoader>();

        foreach (var (asked, expected) in new (bool?, bool)[] { (false, false), (null, true) })
        {
            var (definition, error) = await TrainingDefinition.ResolveAsync(configs, new TrainingDefinition.Request("nref", "binary-classification", "y", 60, "auto", 0.2, RefitFull: asked));
            error.Should().BeNull();
            definition!.RefitFull.Should().Be(expected);
        }
    }

    [Fact]
    public async Task AFinalFitOnATaskWithNoTrainerSearch_IsRefusedBeforeAJobExists()
    {
        var response = await _client.PostAsJsonAsync("/train", new { dataFile = WriteData(), labelColumn = "y", task = "clustering", name = "refc", refitFull = true });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("a final fit on all rows is made for");
    }

    [Fact]
    public async Task AJobAskedForAFinalFitOnEveryRow_SaysHowManyRowsTheSavedModelLearned()
    {
        var response = await _client.PostAsJsonAsync("/train",
            new { dataFile = WriteData(), labelColumn = "y", task = "binary-classification", name = "refb", timeLimitSeconds = 60, maxTrials = 3, refitFull = true });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        var job = await JobWait.UntilCompletedAsync(_client, jobId);

        job.GetProperty("refitFull").GetBoolean().Should().BeTrue();
        var rows = job.GetProperty("refit").GetProperty("rows").GetInt64();
        rows.Should().BeGreaterThan(0);
        var experiment = JsonDocument.Parse(await _client.GetStringAsync("/experiments/exp-001?name=refb")).RootElement;
        experiment.GetProperty("refit").GetProperty("rows").GetInt64().Should().Be(rows);
    }

    /// <summary>
    /// A job with no time limit — none in the request, none in mloop.yaml — estimates its budget from the data, as <c>mloop train</c>
    /// does and as <c>GET /status</c> reports ("auto"). It spent the fixed default of 300 seconds: a 300-row table the CLI trained in
    /// 13 seconds kept its client waiting five minutes.
    /// </summary>
    [Fact]
    public async Task AJobWithNoTimeLimit_EstimatesItsBudget_AsMloopTrainDoes()
    {
        var data = WriteData();
        WriteYaml("tauto", "    task: binary-classification\n    label: y\n");

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "tauto" });
        Assert.Equal(HttpStatusCode.Accepted, response.StatusCode);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        await JobWait.UntilCompletedAsync(_client, jobId);

        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        var experiment = await store.LoadAsync("tauto", "exp-001", CancellationToken.None);
        Assert.True(experiment.Config.AutoTime, "no time limit was given, so the budget is estimated");
        Assert.True(experiment.Config.TimeLimitSeconds < 300, $"granted {experiment.Config.TimeLimitSeconds}s, the fixed default");
    }

    [Fact]
    public async Task PortableOnATaskWithNoOnnxForm_IsRefusedBeforeAJobExists()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "clustering", name = "tport", portable = true });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("a portable model is trained for binary-classification");
    }

    [Fact]
    public async Task AJobAskedForAPortableModel_RecordsItOnTheExperiment_AndEchoesItBack()
    {
        var data = WriteData();

        var response = await _client.PostAsJsonAsync("/train",
            new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "wport", timeLimitSeconds = 60, maxTrials = 10, portable = true });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        var job = await JobWait.UntilCompletedAsync(_client, jobId);
        job.GetProperty("portable").GetBoolean().Should().BeTrue("the job states what it was asked for");

        // The runner resolves the definition again from the job: a request field that stops there trains an
        // ordinary model and still answers 202.
        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        var experiment = await store.LoadAsync("wport", "exp-001", CancellationToken.None);
        experiment.Config.Portable.Should().BeTrue("the request asked for ONNX-expressible steps, as --portable does");
    }

    [Fact]
    public async Task PrepTheApiDoesNotRun_IsRefused_NotSkipped()
    {
        var data = WriteData();
        WriteYaml("wprep", "    task: binary-classification\n    label: y\n    prep:\n      - type: normalize\n        columns: [x]\n");

        var response = await _client.PostAsJsonAsync("/train", new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "wprep" });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain("prep");
    }

    [Fact]
    public async Task AJob_TrainsWithTheDefinitionsWeightAndColumns()
    {
        var data = WriteData();
        WriteYaml("wbin", "    task: binary-classification\n    label: y\n    weight: w\n    columns:\n      z:\n        type: ignore\n");

        var response = await _client.PostAsJsonAsync("/train",
            new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "wbin", timeLimitSeconds = 60, maxTrials = 10 });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted);
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        await JobWait.UntilCompletedAsync(_client, jobId);

        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        var experiment = await store.LoadAsync("wbin", "exp-001", CancellationToken.None);
        experiment.Config.WeightColumn.Should().Be("w");
        experiment.Config.InputSchema!.Columns.Single(c => c.Name == "z").Purpose.Should().Be("Exclude");
        experiment.Config.InputSchema.Columns.Single(c => c.Name == "w").Purpose.Should().Be("Exclude");
    }

    [Fact]
    public async Task AJob_MergesAdditionalFiles_UnweightedRowsCountOne_UnlabeledRowsDropped_BudgetFromTheYaml()
    {
        // The original training data and a retraining set from feedback: the second has no weight column
        // (its rows count 1) and rows nobody gave feedback on (empty label — dropped, not a class).
        var data = WriteData();
        var extra = Path.Combine(_factory.TestProjectRoot, "datasets", "feedback.csv");
        File.WriteAllText(extra, "x,z,y\n0.9,0.1,true\n0.1,0.2,false\n0.5,0.3,\n");
        WriteYaml("wmerge", "    task: binary-classification\n    label: y\n    weight: w\n    training:\n      time_limit_seconds: 60\n      max_trials: 10\n");

        // No timeLimitSeconds in the request: mloop.yaml's 60 s decides, as an absent --time does.
        var response = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            name = "wmerge",
            additionalDataFiles = new[] { Path.Combine("datasets", "feedback.csv") },   // the project's relative path, as POST /samples answers
        });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted, await response.Content.ReadAsStringAsync());
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        var job = await JobWait.UntilCompletedAsync(_client, jobId);
        job.TryGetProperty("timeLimitSeconds", out var limit).Should().Be(false, "an absent budget is left to mloop.yaml");
        job.GetProperty("additionalDataFiles").EnumerateArray().Select(f => f.GetString())
            .Select(f => f!.Replace('\\', '/')).Should().Equal(["datasets/feedback.csv"]);   // the job answers in the project's paths; the file was found there, not under the server's working directory

        var merged = File.ReadAllLines(Path.Combine(_factory.TestProjectRoot, ".mloop", "merged", $"{jobId}.csv"));
        merged.Should().HaveCount(1 + 200 + 3);
        merged.TakeLast(3).Should().AllSatisfy(line => line.Split(',')[2].Should().Be("1"));

        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        var experiment = await store.LoadAsync("wmerge", "exp-001", CancellationToken.None);
        experiment.Config.WeightColumn.Should().Be("w");
        experiment.Config.InputSchema!.Columns.Single(c => c.Name == "y").CategoricalValues
            .Should().BeEquivalentTo(["true", "false"], "an empty label is not a class");
    }

    [Fact]
    public async Task TheRequestsWeight_TrainsWeighted_WhenTheYamlDeclaresNone()
    {
        // A retraining set answered weightColumn = "w"; mloop.yaml says nothing about weights.
        var data = WriteData();
        WriteYaml("wreq", "    task: binary-classification\n    label: y\n");

        var response = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            name = "wreq",
            timeLimitSeconds = 60,
            maxTrials = 10,
            weight = "w",
        });
        response.StatusCode.Should().Be(HttpStatusCode.Accepted, await response.Content.ReadAsStringAsync());
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();

        await JobWait.UntilCompletedAsync(_client, jobId);

        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        (await store.LoadAsync("wreq", "exp-001", CancellationToken.None)).Config.WeightColumn.Should().Be("w");
    }

    [Fact]
    public async Task AnAdditionalFileOutsideTheProjectOrMissing_IsRefusedBeforeAJobExists()
    {
        var data = WriteData();
        var missing = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            additionalDataFiles = new[] { Path.Combine(_factory.TestProjectRoot, "datasets", "nope.csv") },
        });
        missing.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await missing.Content.ReadAsStringAsync()).Should().Contain("nope.csv");

        var outside = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            additionalDataFiles = new[] { Path.Combine(Path.GetTempPath(), "elsewhere.csv") },
        });
        outside.StatusCode.Should().Be(HttpStatusCode.BadRequest);
    }

    private string WriteImbalanced(string name, int positives)
    {
        var csv = new StringBuilder("x,z,y\n");
        var rng = new Random(9);
        for (var i = 0; i < 200; i++)
        {
            var positive = i < positives;
            csv.Append(CultureInfo.InvariantCulture, $"{(positive ? 0.7 : 0.3) + rng.NextDouble() * 0.3:F4},{rng.NextDouble():F4},{(positive ? "yes" : "no")}\n");
        }
        var path = Path.Combine(_factory.TestProjectRoot, "datasets", name);
        File.WriteAllText(path, csv.ToString());
        return path;
    }

    /// <summary>
    /// A job reports the warnings training raised about its data, as <c>mloop train</c> prints them — not only
    /// the performance diagnostics': before, a row-number column was advised against at the terminal and the job
    /// said nothing.
    /// </summary>
    [Fact]
    public async Task AJob_ReportsTheWarningsTrainingRaised()
    {
        var csv = new StringBuilder("row,x,y\n");
        var rng = new Random(3);
        for (var i = 0; i < 200; i++)
        {
            var x = rng.NextDouble();
            csv.Append(CultureInfo.InvariantCulture, $"{i + 1},{x:F4},{(x + rng.NextDouble() * 0.4 > 0.7 ? "yes" : "no")}\n");
        }
        var data = Path.Combine(_factory.TestProjectRoot, "datasets", "numbered.csv");
        File.WriteAllText(data, csv.ToString());
        WriteYaml("wwarn", "    task: binary-classification\n    label: y\n");

        var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train",
            new { dataFile = data, labelColumn = "y", task = "binary-classification", name = "wwarn", timeLimitSeconds = 60, maxTrials = 10 }));

        job.GetProperty("status").GetString().Should().Be("Completed", job.ToString());
        job.GetProperty("warnings").EnumerateArray().Select(w => w.GetString()).Should()
            .Contain(w => w!.Contains("strictly increasing integers") && w.Contains("row"));

        // And the experiment keeps them, for whoever reviews it later.
        var metadata = Path.Combine(_factory.TestProjectRoot, MLoop.Core.Storage.ExperimentLayout.ModelsDirectory, "wwarn",
            MLoop.Core.Storage.ExperimentLayout.StagingDirectory, job.GetProperty("experimentId").GetString()!,
            MLoop.Core.Storage.ExperimentLayout.MetadataFileName);
        JsonDocument.Parse(File.ReadAllText(metadata)).RootElement.GetProperty("warnings").EnumerateArray()
            .Select(w => w.GetString()).Should().Contain(w => w!.Contains("strictly increasing integers"));
    }

    private async Task<JsonElement> AwaitJobAsync(HttpResponseMessage response)
    {
        response.StatusCode.Should().Be(HttpStatusCode.Accepted, await response.Content.ReadAsStringAsync());
        var jobId = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("jobId").GetString();
        return await JobWait.UntilDoneAsync(_client, jobId);
    }

    [Theory]
    [InlineData("binary-classification", "lots", null, "Invalid balance option")]
    [InlineData("regression", "auto", null, "classification")]
    [InlineData("binary-classification", "auto", "z", "both change how often rows count")]
    public async Task ABalanceTheRunCouldNotHonour_IsRefusedBeforeAJobExists(string task, string balance, string? weight, string message)
    {
        var data = WriteImbalanced("refused.csv", 20);
        WriteYaml("bref", $"    task: {task}\n    label: {(task == "regression" ? "x" : "y")}\n");

        var response = await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = task == "regression" ? "x" : "y",
            task,
            name = "bref",
            balance,
            weight,
        });

        response.StatusCode.Should().Be(HttpStatusCode.BadRequest);
        (await response.Content.ReadAsStringAsync()).Should().Contain(message);
    }

    [Fact]
    public async Task ABalancedJob_BalancesTheTrainPartOnly_AsMloopTrainDoes()
    {
        var data = WriteImbalanced("imbalanced.csv", 20);   // 9:1
        WriteYaml("bal", "    task: binary-classification\n    label: y\n");

        var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            name = "bal",
            timeLimitSeconds = 60,
            maxTrials = 10,
            balance = "2",
        }));

        job.GetProperty("status").GetString().Should().Be("Completed", job.GetRawText());
        job.GetProperty("balance").GetString().Should().Be("2");
        var store = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IExperimentStore>();
        var config = (await store.LoadAsync("bal", "exp-001", CancellationToken.None)).Config;
        config.DataFile.Should().EndWith("_balanced.csv");
        config.TestSplit.Should().Be(0, "the test part was split off before balancing, not split again from balanced rows");
    }

    [Fact]
    public async Task AJobAskedNotToPromote_KeepsItsExperimentInStaging_AndSaysSo()
    {
        var data = WriteImbalanced("nopromote.csv", 60);
        WriteYaml("nopro", "    task: binary-classification\n    label: y\n");

        var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            name = "nopro",
            timeLimitSeconds = 60,
            maxTrials = 10,
            promote = false,
        }));

        job.GetProperty("status").GetString().Should().Be("Completed", job.GetRawText());
        job.GetProperty("promote").GetBoolean().Should().BeFalse();
        job.GetProperty("promoted").GetBoolean().Should().BeFalse();
        job.GetProperty("keptInStagingReason").GetString().Should().Contain("\"promote\": false");
        job.GetProperty("statusMessage").GetString().Should().Contain("kept in staging");
        var registry = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IModelRegistry>();
        (await registry.GetProductionAsync("nopro")).Should().BeNull("the first model of a model name would otherwise have gone in");
    }

    [Fact]
    public async Task AJobWithANearPerfectScore_CarriesTheDiagnosticsWarning()
    {
        // The label is the feature crossing a line, on enough rows to mean something. The classes sit
        // apart (no x in [0.4, 0.6)), so every split of the gap holds them out perfectly: the score does
        // not depend on how many trials the 5-second budget bought. Without the gap a slow runner's
        // FastTree left a boundary leaf mixed — AUC 0.9989, under the 0.999 line, no warning.
        var path = Path.Combine(_factory.TestProjectRoot, "datasets", "leak.csv");
        var random = new Random(5);
        var lines = new List<string> { "x,noise,y" };
        for (var i = 0; i < 800; i++)
        {
            var x = random.NextDouble() * 0.4 + (random.Next(2) == 1 ? 0.6 : 0.0);
            lines.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{x:F4},{random.NextDouble():F4},{(x > 0.5 ? 1 : 0)}"));
        }
        File.WriteAllLines(path, lines);
        WriteYaml("leak", "    task: binary-classification\n    label: y\n");

        var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train", new
        {
            dataFile = path,
            labelColumn = "y",
            task = "binary-classification",
            name = "leak",
            timeLimitSeconds = 60,
            maxTrials = 10,
            promote = false,
        }));

        job.GetProperty("status").GetString().Should().Be("Completed", job.GetRawText());
        job.GetProperty("warnings").EnumerateArray().Select(w => w.GetString())
            .Should().Contain(w => w!.Contains("Near-perfect on held-out rows"), job.GetRawText());
    }

    [Fact]
    public async Task AJob_PromotesByDefault_AndTheCompletedJobSaysItWas()
    {
        var data = WriteImbalanced("promote.csv", 60);
        WriteYaml("pro", "    task: binary-classification\n    label: y\n");

        var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            name = "pro",
            timeLimitSeconds = 60,
            maxTrials = 10,
        }));

        job.GetProperty("status").GetString().Should().Be("Completed", job.GetRawText());
        job.GetProperty("promote").GetBoolean().Should().BeTrue();
        job.GetProperty("promoted").GetBoolean().Should().BeTrue(job.GetRawText());
        (job.TryGetProperty("keptInStagingReason", out var reason) ? reason.ValueKind : JsonValueKind.Null).Should().Be(JsonValueKind.Null);
        // Completed is written after the decision, so production is already in place when a poller reads it.
        var registry = _factory.Services.GetRequiredService<MLoop.Ops.FileSystem.IModelRegistry>();
        (await registry.GetProductionAsync("pro"))!.ExperimentId.Should().Be(job.GetProperty("experimentId").GetString());
    }

    [Fact]
    public async Task ExperimentRows_CarryTheirMetricsAndTheProductionFlag_AsMloopListJsonDoes()
    {
        var data = WriteImbalanced("listed.csv", 60);
        WriteYaml("lst", "    task: binary-classification\n    label: y\n");
        foreach (var promote in new[] { true, false })
        {
            var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train", new
            {
                dataFile = data,
                labelColumn = "y",
                task = "binary-classification",
                name = "lst",
                timeLimitSeconds = 60,
                maxTrials = 10,
                promote,
            }));
            job.GetProperty("status").GetString().Should().Be("Completed", job.GetRawText());
        }

        var listed = JsonDocument.Parse(await _client.GetStringAsync("/experiments?name=lst")).RootElement;

        var rows = listed.GetProperty("experiments").EnumerateArray().ToList();
        rows.Select(r => r.GetProperty("experimentId").GetString()).Should().Equal("exp-002", "exp-001"); // newest first
        rows.Select(r => r.GetProperty("isProduction").GetBoolean()).Should().Equal(false, true);
        rows.Should().AllSatisfy(r => r.GetProperty("metrics").TryGetProperty("auc", out _).Should().BeTrue(r.GetRawText()));
        listed.GetProperty("production").GetProperty("lst").GetString().Should().Be("exp-001");
    }

    [Fact]
    public async Task AJobOnOneClass_FailsWithTheReason()
    {
        var data = WriteImbalanced("oneclass.csv", 0);
        WriteYaml("one", "    task: binary-classification\n    label: y\n");

        var job = await AwaitJobAsync(await _client.PostAsJsonAsync("/train", new
        {
            dataFile = data,
            labelColumn = "y",
            task = "binary-classification",
            name = "one",
            timeLimitSeconds = 60,
            maxTrials = 10,
        }));

        job.GetProperty("status").GetString().Should().Be("Failed");
        job.GetProperty("statusMessage").GetString().Should().Contain("only one class");
    }
}
