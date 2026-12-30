using System.CommandLine;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.CLI;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.Tests.Commands;

/// <summary>
/// <c>evaluate --json</c> has had no automated coverage since it shipped — every existing test in
/// this file's sibling (<c>EvaluateCommandTests</c>) is a string-level unit test of a pure helper,
/// never exercised through the real command tree. Unlike <c>status</c>/<c>runtime list</c>/
/// <c>prep run</c>, <c>evaluate</c> actually loads and scores a trained ML.NET model against test
/// data, so the fixture here trains a tiny real regression model (no AutoML search — a direct SDCA
/// fit is fast and deterministic) rather than faking metadata alone.
/// </summary>
[Collection("FileSystem")]
public class EvaluateCommandJsonTests : IDisposable
{
    private readonly string _testProjectRoot;
    private readonly string _originalDirectory;
    private readonly IFileSystemManager _fileSystem;
    private readonly IProjectDiscovery _projectDiscovery;
    private readonly IExperimentStore _experimentStore;

    public EvaluateCommandJsonTests()
    {
        _originalDirectory = Directory.GetCurrentDirectory();

        _testProjectRoot = Path.Combine(Path.GetTempPath(), "mloop-evaluate-json-test-" + Guid.NewGuid());
        Directory.CreateDirectory(_testProjectRoot);
        Directory.CreateDirectory(Path.Combine(_testProjectRoot, ".mloop"));

        _fileSystem = new FileSystemManager();
        _projectDiscovery = new ProjectDiscovery(_fileSystem);

        Directory.SetCurrentDirectory(_testProjectRoot);

        _experimentStore = new ExperimentStore(_fileSystem, _projectDiscovery);
    }

    public void Dispose()
    {
        try { Directory.SetCurrentDirectory(_originalDirectory); }
        catch { try { Directory.SetCurrentDirectory(Path.GetTempPath()); } catch { } }

        if (Directory.Exists(_testProjectRoot))
        {
            try { Directory.Delete(_testProjectRoot, recursive: true); } catch { }
        }
    }

    private const string LabelColumn = "Y";

    /// <summary>Deterministic Y = 2*X1 + 3*X2 + 1, so a fitted model scores near-perfectly.</summary>
    private static void WriteLinearCsv(string path, int rowCount, int seed)
    {
        var random = new Random(seed);
        var lines = new List<string> { $"X1,X2,{LabelColumn}" };
        for (int i = 0; i < rowCount; i++)
        {
            var x1 = random.NextDouble() * 10;
            var x2 = random.NextDouble() * 10;
            var y = 2 * x1 + 3 * x2 + 1;
            lines.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{x1:F4},{x2:F4},{y:F4}"));
        }
        File.WriteAllLines(path, lines);
    }

    /// <summary>
    /// Trains a tiny real SDCA regression model (deterministic linear relationship, no AutoML
    /// search) and writes it as the experiment's model.zip, alongside metadata via
    /// <see cref="ExperimentStore"/> so <c>ExperimentExists</c>/<c>LoadAsync</c> resolve it exactly
    /// as a real trained experiment would. Returns the test CSV path to evaluate against.
    /// </summary>
    private async Task<string> CreateRegressionFixtureAsync(string modelName, string experimentId, bool scrambled = false, string metric = "r_squared")
    {
        // Train from a CSV loaded exactly the way the product loads it: AutoML column inference
        // folds the non-label numerics into a single "Features" vector, and the fitted pipeline
        // consumes that vector. Training from a POCO with individually-named columns instead would
        // produce a model no MLoop command could feed, so the fixture would prove nothing.
        var trainCsvPath = Path.Combine(_testProjectRoot, "train.csv");
        WriteLinearCsv(trainCsvPath, rowCount: 50, seed: 42);
        if (scrambled)
        {
            // The same rows with the labels shuffled: a model fitted on them has learned nothing.
            var lines = File.ReadAllLines(trainCsvPath);
            var labels = lines.Skip(1).Select(l => l[(l.LastIndexOf(',') + 1)..]).ToList();
            var random = new Random(5);
            labels = labels.OrderBy(_ => random.Next()).ToList();
            File.WriteAllLines(trainCsvPath, lines.Take(1).Concat(lines.Skip(1).Select((l, i) => l[..(l.LastIndexOf(',') + 1)] + labels[i])));
        }

        var mlContext = new MLContext(seed: 42);
        var inference = ColumnLayoutInference.Infer(mlContext, trainCsvPath, LabelColumn).Options;
        var trainData = mlContext.Data.CreateTextLoader(inference).Load(trainCsvPath);

        var model = mlContext.Regression.Trainers
            .SingleThreadSdca(labelColumnName: LabelColumn, featureColumnName: "Features")
            .Fit(trainData);

        var experimentPath = _experimentStore.GetExperimentPath(modelName, experimentId);
        Directory.CreateDirectory(experimentPath);
        var modelPath = Path.Combine(experimentPath, ExperimentLayout.ModelFileName);
        // Training saves with a null schema, so the fixture does too — a schema-carrying
        // save would put the model on a code path no MLoop-produced model takes.
        mlContext.Model.Save(model, null, modelPath);

        var experiment = new ExperimentData
        {
            ModelName = modelName,
            ExperimentId = experimentId,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "regression",
            Config = new ExperimentConfig
            {
                DataFile = trainCsvPath,
                DataFileHash = await DataFingerprint.ComputeAsync(trainCsvPath),
                LabelColumn = LabelColumn,
                TimeLimitSeconds = 10,
                Metric = metric,
                TestSplit = 0.2,
                // Real training always captures this; without it every consumer falls back to
                // AutoML column inference, which is not the path a trained experiment takes.
                InputSchema = new InputSchemaInfo
                {
                    CapturedAt = DateTime.UtcNow,
                    Columns =
                    [
                        // The SchemaDataTypes vocabulary, not .NET type names: real capture writes
                        // "Numeric" here, and a consumer that selects columns by this value (the
                        // predict path's feature-vector build) matches nothing on "Single".
                        new ColumnSchema { Name = "X1", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new ColumnSchema { Name = "X2", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new ColumnSchema { Name = LabelColumn, DataType = SchemaDataTypes.Numeric, Purpose = "Label" }
                    ]
                }
            },
            Metrics = new Dictionary<string, double> { ["r_squared"] = 0.95 }
        };
        await _experimentStore.SaveAsync(modelName, experiment, CancellationToken.None);

        var testCsvPath = Path.Combine(_testProjectRoot, "test.csv");
        WriteLinearCsv(testCsvPath, rowCount: 10, seed: 7);

        return testCsvPath;
    }

    [Fact]
    public async Task Evaluate_Json_RealModel_ReportsTestMetrics()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", "exp-001", testCsvPath, "--json");

        Assert.True(exitCode == 0, stdout + stderr);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal("default", doc.RootElement.GetProperty("model").GetString());
        Assert.Equal("exp-001", doc.RootElement.GetProperty("experimentId").GetString());
        var testMetrics = doc.RootElement.GetProperty("testMetrics");
        Assert.True(testMetrics.GetProperty("r_squared").GetDouble() > 0.9); // near-perfect linear fit
        Assert.True(doc.RootElement.GetProperty("trainingMetrics").GetProperty("r_squared").GetDouble() > 0);
        Assert.Equal(System.Text.Json.JsonValueKind.Null, doc.RootElement.GetProperty("confusion").ValueKind); // a regressor has none
    }

    /// <summary>
    /// The first positional is the experiment, the second the test data. A lone argument that is not an experiment but names a file is the
    /// test data of the production model — not "experiment not found: test.csv".
    /// </summary>
    [Fact]
    public async Task Evaluate_ALoneFileArgument_IsTheTestDataOfProduction()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");
        var (promoted, promoteOut, promoteErr) = await CliRunner.RunAsync("promote", "exp-001", "--force");
        Assert.True(promoted == 0, promoteOut + promoteErr);

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", testCsvPath, "--json");

        Assert.True(exitCode == 0, stdout + stderr);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal("exp-001", doc.RootElement.GetProperty("experimentId").GetString());
        Assert.True(doc.RootElement.GetProperty("testMetrics").GetProperty("r_squared").GetDouble() > 0.9);
    }

    /// <summary>
    /// A file without the label column has nothing to score the answers against. It was refused with a generic "label column not
    /// found" and advice to change the label in mloop.yaml or pass <c>mloop train --label</c> — advice for training, which would
    /// change what the model answers, not what the file holds.
    /// </summary>
    [Fact]
    public async Task Evaluate_AFileWithoutTheLabel_SaysTheFileNeedsTheColumnTheModelAnswers()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");
        Directory.CreateDirectory(Path.Combine(_testProjectRoot, "datasets"));
        var unlabeled = Path.Combine(_testProjectRoot, "datasets", "unlabeled.csv");
        File.WriteAllLines(unlabeled, File.ReadAllLines(testCsvPath).Select(line => line[..line.LastIndexOf(',')]));

        var (exitCode, stdout, _) = await CliRunner.RunAsync("evaluate", "exp-001", unlabeled, "--json");

        Assert.Equal(1, exitCode);
        var error = System.Text.Json.JsonDocument.Parse(stdout).RootElement.GetProperty("error").GetString()!;
        var shown = Path.Combine("datasets", "unlabeled.csv");
        Assert.Contains($"{shown} has no column 'Y'", error, StringComparison.Ordinal);
        // The suggested command names the file as it is found from the project root, so it runs as printed.
        Assert.Contains($"run mloop predict {shown}", error, StringComparison.Ordinal);
        Assert.DoesNotContain("mloop train --label", error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Evaluate_ALoneArgumentThatIsNeitherAnExperimentNorAFile_StillSaysExperimentNotFound()
    {
        await CreateRegressionFixtureAsync("default", "exp-001");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("evaluate", "exp-999", "--json");

        Assert.Equal(1, exitCode);
        Assert.Contains("Experiment not found: exp-999", System.Text.Json.JsonDocument.Parse(stdout).RootElement.GetProperty("error").GetString(), StringComparison.Ordinal);
    }

    /// <summary>
    /// Evaluating on the training file — recognised by content, not name — is warned about in the
    /// document as well as on the console; a held-out file carries no warnings.
    /// </summary>
    [Fact]
    public async Task Evaluate_Json_OnTheFileTheModelWasTrainedOn_WarnsInTheDocument()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");
        var renamed = Path.Combine(_testProjectRoot, "renamed.csv");
        File.Copy(Path.Combine(_testProjectRoot, "train.csv"), renamed);

        foreach (var path in new[] { "train.csv", renamed })
        {
            var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", "exp-001", path, "--json");

            Assert.True(exitCode == 0, stdout + stderr);
            using var doc = System.Text.Json.JsonDocument.Parse(stdout);
            var warning = Assert.Single(doc.RootElement.GetProperty("warnings").EnumerateArray());
            Assert.Contains("the file the model was trained on", warning.GetString());
        }

        var (heldOutExit, heldOut, _) = await CliRunner.RunAsync("evaluate", "exp-001", testCsvPath, "--json");
        Assert.Equal(0, heldOutExit);
        using var heldOutDoc = System.Text.Json.JsonDocument.Parse(heldOut);
        Assert.Equal(System.Text.Json.JsonValueKind.Null, heldOutDoc.RootElement.GetProperty("warnings").ValueKind);
    }

    /// <summary>
    /// The same seam for <c>predict</c>: a column that no longer reads as its trained type is warned
    /// about, and under <c>--json</c> the warning is in the document beside the predictions (it went
    /// only to stderr before). Shares this file's trained fixture.
    /// </summary>
    [Fact]
    public async Task Predict_Json_ASchemaWarning_IsInTheDocument()
    {
        await CreateRegressionFixtureAsync("default", "exp-001");
        var typed = Path.Combine(_testProjectRoot, "typed.csv");
        File.WriteAllLines(typed, ["X1,X2", "low,1.5", "2.0,2.5", "3.0,3.5"]);

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("predict", typed, "--experiment", "exp-001", "--json");

        Assert.True(exitCode == 0, stdout + stderr);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Equal(3, doc.RootElement.GetProperty("count").GetInt32());
        Assert.Contains(doc.RootElement.GetProperty("warnings").EnumerateArray(), w => w.GetString()!.Contains("'X1' was trained as"));
    }

    [Fact]
    public async Task Evaluate_Json_UnknownExperiment_EmitsErrorPayload()
    {
        Directory.CreateDirectory(Path.Combine(_testProjectRoot, "models", "default", "staging"));

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", "exp-999", "nope.csv", "--json");

        Assert.Equal(1, exitCode);

        // This assertion used to read `Assert.Equal("", stdout)`, on the reasoning that an error exit
        // has nothing valid to say and so keeps stdout pure. That was the defect, not the contract: an
        // empty stdout fails JSON.parse exactly as prose does, and a consumer cannot tell it apart from
        // a crash. An error exit owes the same thing every other exit owes — a document.
        var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.False(string.IsNullOrWhiteSpace(doc.RootElement.GetProperty("error").GetString()));
        Assert.NotEqual("", stderr);
    }

    [Fact]
    public async Task Evaluate_Human_Unaffected_ByJsonChanges()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", "exp-001", testCsvPath);

        Assert.True(exitCode == 0, stdout + stderr);
        Assert.Contains("Evaluation Results", stdout);
        Assert.DoesNotContain("{", stdout); // no JSON leaked into the human report
    }

    [Fact]
    public async Task Evaluate_Against_ComparesBothModelsOnTheSameRows_AndPairsThem()
    {
        await CreateRegressionFixtureAsync("default", "exp-001");
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-002", scrambled: true);

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", "exp-002", testCsvPath, "--against", "exp-001", "--json");

        Assert.True(exitCode == 0, stdout + stderr);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var comparison = doc.RootElement.GetProperty("comparison");
        Assert.Equal("exp-001", comparison.GetProperty("against").GetString());
        Assert.True(comparison.GetProperty("metrics").GetProperty("r_squared").GetDouble() > 0.9);
        var paired = comparison.GetProperty("paired");
        Assert.Equal("squared_error", paired.GetProperty("measure").GetString());
        Assert.Equal(10, paired.GetProperty("rows").GetInt32());
        Assert.True(paired.GetProperty("difference").GetDouble() > 0); // the scrambled candidate errs more
        Assert.Equal("BaselineBetter", paired.GetProperty("verdict").GetString());
        Assert.True(paired.GetProperty("low").GetDouble() > 0);
    }

    /// <summary>A multiclass experiment on X1, X2 whose classes are the corners <paramref name="classes"/> names, written as its file writes them.</summary>
    private async Task CreateClassifierAsync(string experimentId, string[] classes)
    {
        var trainCsvPath = Path.Combine(_testProjectRoot, $"train-{experimentId}.csv");
        WriteCorners(trainCsvPath, classes, seed: 1);
        var ml = new MLContext(seed: 1);
        var data = ml.Data.CreateTextLoader(ColumnLayoutInference.Infer(ml, trainCsvPath, LabelColumn).Options).Load(trainCsvPath);
        var model = ml.Transforms.Conversion.MapValueToKey(LabelColumn)
            .Append(ml.MulticlassClassification.Trainers.SingleThreadSdcaMaximumEntropy(LabelColumn, "Features"))
            .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"))
            .Fit(data);
        var modelPath = Path.Combine(_experimentStore.GetExperimentPath("default", experimentId), ExperimentLayout.ModelFileName);
        Directory.CreateDirectory(Path.GetDirectoryName(modelPath)!);
        ml.Model.Save(model, null, modelPath);
        await _experimentStore.SaveAsync("default", new ExperimentData
        {
            ModelName = "default",
            ExperimentId = experimentId,
            Timestamp = DateTime.UtcNow,
            Status = "Completed",
            Task = "multiclass-classification",
            Config = new ExperimentConfig
            {
                DataFile = trainCsvPath,
                DataFileHash = await DataFingerprint.ComputeAsync(trainCsvPath),
                LabelColumn = LabelColumn,
                TimeLimitSeconds = 10,
                Metric = "macro_accuracy",
                TestSplit = 0.2,
                InputSchema = new InputSchemaInfo
                {
                    CapturedAt = DateTime.UtcNow,
                    Columns =
                    [
                        new ColumnSchema { Name = "X1", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new ColumnSchema { Name = "X2", DataType = SchemaDataTypes.Numeric, Purpose = "Feature" },
                        new ColumnSchema { Name = LabelColumn, DataType = char.IsDigit(classes[0][0]) ? SchemaDataTypes.Numeric : SchemaDataTypes.Categorical, Purpose = "Label" },
                    ],
                },
            },
            Metrics = new Dictionary<string, double> { ["macro_accuracy"] = 0.95 },
        }, CancellationToken.None);
    }

    /// <summary>Twelve rows round one corner of a square for each class; an empty class is a row nobody labeled.</summary>
    private static void WriteCorners(string path, string[] classes, int seed)
    {
        var random = new Random(seed);
        File.WriteAllLines(path, classes.SelectMany((name, c) => Enumerable.Range(0, 12).Select(_ => string.Create(
                System.Globalization.CultureInfo.InvariantCulture,
                $"{(c % 2 * 10) + random.NextDouble():F4},{(c / 2 * 10) + random.NextDouble():F4},{name}")))
            .Prepend($"X1,X2,{LabelColumn}"));
    }

    private static async Task<List<string>> WarningsAsync(params string[] args)
    {
        var (exitCode, stdout, stderr) = await CliRunner.RunAsync([.. args, "--json"]);
        Assert.True(exitCode == 0, stdout + stderr);
        var warnings = System.Text.Json.JsonDocument.Parse(stdout).RootElement.GetProperty("warnings");
        return warnings.ValueKind == System.Text.Json.JsonValueKind.Null ? [] : [.. warnings.EnumerateArray().Select(w => w.GetString()!)];
    }

    /// <summary>
    /// The evaluator leaves out a row whose class the model has no key for: a file with a fourth class was measured at an accuracy of 1
    /// and nothing said that a quarter of it had not counted.
    /// </summary>
    [Theory]
    [InlineData("x", "y", "z", "w")]
    [InlineData("1", "2", "3", "4")]
    public async Task Evaluate_SaysWhichRowsAreOfAClassTheModelWasNeverTaught(string a, string b, string c, string untaught)
    {
        await CreateClassifierAsync("exp-001", [a, b, c]);
        WriteCorners("known.csv", [a, b, c], seed: 7);
        WriteCorners("more.csv", [a, b, c, untaught], seed: 7);

        Assert.DoesNotContain(await WarningsAsync("evaluate", "exp-001", "known.csv"), w => w.Contains("not trained on", StringComparison.Ordinal));
        var warning = Assert.Single(await WarningsAsync("evaluate", "exp-001", "more.csv"), w => w.Contains("not trained on", StringComparison.Ordinal));
        Assert.StartsWith($"12 row(s) are of a class the model was not trained on ('{untaught}' 12).", warning, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Evaluate_ARowNobodyLabeled_IsNotOfAnUntaughtClass()
    {
        await CreateClassifierAsync("exp-001", ["x", "y", "z"]);
        WriteCorners("gaps.csv", ["x", "y", "z", ""], seed: 7);

        Assert.DoesNotContain(await WarningsAsync("evaluate", "exp-001", "gaps.csv"), w => w.Contains("not trained on", StringComparison.Ordinal));
    }

    /// <summary>The model compared with may be the one that does not know the class; its metrics stand beside the candidate's.</summary>
    [Fact]
    public async Task Evaluate_Against_NamesTheModelThatWasNeverTaughtAClass()
    {
        await CreateClassifierAsync("exp-001", ["x", "y", "z"]);
        await CreateClassifierAsync("exp-002", ["x", "y", "z", "w"]);
        WriteCorners("more.csv", ["x", "y", "z", "w"], seed: 7);

        var warning = Assert.Single(await WarningsAsync("evaluate", "exp-002", "more.csv", "--against", "exp-001"),
            w => w.Contains("not trained on", StringComparison.Ordinal));
        Assert.StartsWith("exp-001: 12 row(s)", warning, StringComparison.Ordinal);

        // Row by row it is wrong about each of them: learning a class is an improvement the comparison shows.
        var (_, stdout, _) = await CliRunner.RunAsync("evaluate", "exp-002", "more.csv", "--against", "exp-001", "--json");
        var paired = System.Text.Json.JsonDocument.Parse(stdout).RootElement.GetProperty("comparison").GetProperty("paired");
        Assert.Equal(48, paired.GetProperty("rows").GetInt32());
        Assert.Equal(0.25, paired.GetProperty("baseline").GetDouble(), 6);
        Assert.Equal("CandidateBetter", paired.GetProperty("verdict").GetString());
    }

    // A model optimized for the mean absolute error is compared by it: by the squared one, a few rows with large errors would decide
    // against the model that does better at what it was asked for.
    [Fact]
    public async Task Evaluate_Against_PairsModelsOptimizedForTheAbsoluteErrorByIt()
    {
        await CreateRegressionFixtureAsync("default", "exp-001");
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-002", scrambled: true, metric: "mae");

        var (exitCode, stdout, stderr) = await CliRunner.RunAsync("evaluate", "exp-002", testCsvPath, "--against", "exp-001", "--json");

        Assert.True(exitCode == 0, stdout + stderr);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        var paired = doc.RootElement.GetProperty("comparison").GetProperty("paired");
        Assert.Equal("absolute_error", paired.GetProperty("measure").GetString());
        // The mean of the rows' losses is the metric itself.
        Assert.Equal(doc.RootElement.GetProperty("testMetrics").GetProperty("mae").GetDouble(), paired.GetProperty("candidate").GetDouble(), 4);

        var human = await CliRunner.RunAsync("evaluate", "exp-002", testCsvPath, "--against", "exp-001");
        Assert.Contains("by absolute error", string.Join(' ', human.Stdout.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)));
    }

    [Fact]
    public async Task Evaluate_AgainstItself_IsRefused()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("evaluate", "exp-001", testCsvPath, "--against", "exp-001", "--json");

        Assert.Equal(1, exitCode);
        using var doc = System.Text.Json.JsonDocument.Parse(stdout);
        Assert.Contains("the experiment being evaluated", doc.RootElement.GetProperty("error").GetString());
    }

    [Fact]
    public async Task Evaluate_AgainstAnUnknownExperiment_IsRefused()
    {
        var testCsvPath = await CreateRegressionFixtureAsync("default", "exp-001");

        var (exitCode, stdout, _) = await CliRunner.RunAsync("evaluate", "exp-001", testCsvPath, "--against", "exp-404", "--json");

        Assert.Equal(1, exitCode);
        var error = System.Text.Json.JsonDocument.Parse(stdout).RootElement.GetProperty("error").GetString();
        Assert.Contains("against exp-404: model 'default' has no such experiment", error);
        Assert.Contains("mloop list", error);
    }
}
