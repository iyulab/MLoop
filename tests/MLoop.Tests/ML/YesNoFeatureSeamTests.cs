using System.Globalization;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Ops;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

/// <summary>
/// A yes/no feature column (<c>yes</c>/<c>no</c>, <c>true</c>/<c>false</c>, …) is read by training's loader as a
/// boolean and turned into a number by the model. The saved schema recorded it as a category, so every reader
/// after training — <c>mloop predict</c> on a file, the serving path on rows, <c>mloop evaluate</c> — loaded
/// it as text, the model's conversion gave a missing value for every row, and the model answered as if the
/// column were absent: a classifier whose only signal was that column gave one answer for every row, with
/// accuracy 1.0 at training and AUC 0.5 at evaluation, and no error anywhere. These tests train on data where
/// the label is the yes/no column and require every reader to answer by it.
/// </summary>
[Collection("FileSystem")]
public class YesNoFeatureSeamTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), "mloop-yesno-seam-tests", Guid.NewGuid().ToString("N"));

    public YesNoFeatureSeamTests() => Directory.CreateDirectory(Path.Combine(_tempDir, ".mloop"));

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    // One yes/no column keeps its own name in the loaded view; two fold into one boolean vector.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Every_reader_answers_by_a_yes_no_feature(int yesNoColumns)
    {
        var csv = WriteTable("train.csv", 300, yesNoColumns);
        var (modelPath, schema) = await TrainAsync(csv);

        Assert.Equal(SchemaDataTypes.Boolean, schema.Columns.Single(c => c.Name == "flag").DataType);
        await AssertEveryReaderAnswersByTheFlag(modelPath, schema, csv);
        // An empty cell in a later file made the column text there, and two yes/no columns no longer folded into the vector the model reads.
        await AssertEveryReaderAnswersByTheFlag(modelPath, schema, WriteTable("gaps.csv", 120, yesNoColumns, emptyCells: true));
        // A boolean has no missing value, so that empty cell is answered as a "no", and by every reader alike.
        var emptied = EmptyEveryThirdYesAndExpectNo(WriteTable("no.csv", 120, yesNoColumns));
        await AssertEveryReaderAnswersByTheFlag(modelPath, schema, emptied);
        await AssertBothPathsSayTheEmptyCellsAreReadAsNo(modelPath, schema, emptied);
    }

    private async Task AssertBothPathsSayTheEmptyCellsAreReadAsNo(string modelPath, InputSchemaInfo schema, string csv)
    {
        const string Said = "Column 'flag' is missing from 14 of 120 row(s); it is read as \"no\".";
        using var said = Notices.Collect();
        await new PredictionEngine().PredictAsync(modelPath, csv, Path.Combine(_tempDir, "said.csv"), schema, CategoricalMapper.UnknownValueStrategy.Auto,
            labelColumnOverride: "label", taskType: "binary-classification");
        Assert.Single(said.Warnings, Said);

        var served = new PredictionEngine().PredictWithService(PredictionEngine.LoadCsvAsRows(csv, schema, "label"), schema, modelPath, "binary-classification", "label");
        Assert.Single(served.Warnings!, Said);
    }

    // A linear model answers such a row by going on in a straight line, a tree as it answers the largest it knew: neither was learned, and nothing was said.
    [Fact]
    public async Task A_number_far_past_training_is_named_for_a_file_and_for_rows()
    {
        var (modelPath, schema) = await TrainAsync(WriteTable("train.csv", 300, 1));
        var csv = WriteTable("far.csv", 60, 1);
        File.WriteAllLines(csv, File.ReadAllLines(csv).Select((line, i) => i == 7 ? "250" + line[line.IndexOf(',')..] : line));
        const string Said = "Column 'x' is far past every value the model was trained on in 1 of 60 row(s): 250, where training had 0";

        using var said = Notices.Collect();
        await new PredictionEngine().PredictAsync(modelPath, csv, Path.Combine(_tempDir, "said.csv"), schema, CategoricalMapper.UnknownValueStrategy.Auto,
            labelColumnOverride: "label", taskType: "binary-classification");
        Assert.Single(said.Warnings, w => w.StartsWith(Said, StringComparison.Ordinal));
        var served = new PredictionEngine().PredictWithService(PredictionEngine.LoadCsvAsRows(csv, schema, "label"), schema, modelPath, "binary-classification", "label");
        Assert.Single(served.Warnings!, w => w.StartsWith(Said, StringComparison.Ordinal));
        Assert.Single(PredictionEngine.FarPastTraining(modelPath, csv, schema, "label"), w => w.StartsWith(Said, StringComparison.Ordinal));
    }

    // The header is there and no row has a value: a file was answered with nothing said, where the serving path named the column.
    [Fact]
    public async Task A_number_column_with_no_value_in_the_file_is_named_with_the_share_training_had()
    {
        var (modelPath, schema) = await TrainAsync(WriteTable("train.csv", 300, 1));
        var csv = WriteTable("stopped.csv", 60, 1);
        File.WriteAllLines(csv, File.ReadAllLines(csv).Select((line, i) => i == 0 ? line : line[line.IndexOf(',')..]));

        using var said = Notices.Collect();
        await new PredictionEngine().PredictAsync(modelPath, csv, Path.Combine(_tempDir, "said.csv"), schema, CategoricalMapper.UnknownValueStrategy.Auto,
            labelColumnOverride: "label", taskType: "binary-classification");

        Assert.Single(said.Warnings, "Column 'x' is missing from 60 of 60 row(s); it is read as a missing value. In training it was missing from 0% of the rows.");
    }

    private static string EmptyEveryThirdYesAndExpectNo(string csv)
    {
        var yes = 0;
        File.WriteAllLines(csv, File.ReadAllLines(csv).Select((line, i) =>
        {
            var cells = line.Split(',');
            if (i == 0 || cells[1] != "yes" || yes++ % 3 != 0) return line;
            (cells[1], cells[^1]) = ("", "b");
            return string.Join(',', cells);
        }));
        return csv;
    }

    // A yes/no column with an empty cell is text to training's loader: a boolean has no missing value. Every reader took its two words
    // for a boolean, and a model that trained and was promoted refused every file and every request ("Could not apply a map over type
    // 'String' to column 'flag' since it has type 'Boolean'"). A file without an empty cell is read by the same model.
    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    public async Task Every_reader_answers_by_a_yes_no_feature_with_empty_cells(int yesNoColumns, bool declaredCategorical)
    {
        var csv = WriteTable("train.csv", 300, yesNoColumns, emptyCells: !declaredCategorical);
        var (modelPath, schema) = await TrainAsync(csv, declaredCategorical ? "flag" : null);

        Assert.Equal(SchemaDataTypes.Categorical, schema.Columns.Single(c => c.Name == "flag").DataType);
        await AssertEveryReaderAnswersByTheFlag(modelPath, schema, csv);
        await AssertEveryReaderAnswersByTheFlag(modelPath, schema, WriteTable("full.csv", 120, yesNoColumns));
        await AssertEveryReaderAnswersByTheFlag(modelPath, schema, WriteTable("gaps.csv", 120, yesNoColumns, emptyCells: true));
    }

    private async Task AssertEveryReaderAnswersByTheFlag(string modelPath, InputSchemaInfo schema, string csv)
    {
        var expected = File.ReadLines(csv).Skip(1).Select(l => l.Split(',')[^1]).ToList();

        // mloop predict on a file
        var output = Path.Combine(_tempDir, "out.csv");
        await new PredictionEngine().PredictAsync(modelPath, csv, output, schema,
            CategoricalMapper.UnknownValueStrategy.Auto, cancellationToken: default,
            labelColumnOverride: "label", preserveColumns: null, interval: null, taskType: "binary-classification");
        var header = File.ReadLines(output).First().TrimStart('﻿').Split(',');
        var predictedIndex = Array.IndexOf(header, "PredictedLabel");
        var filed = File.ReadLines(output).Skip(1).Select(l => l.Split(',')[predictedIndex]).ToList();

        // The serving path, on rows
        var rows = PredictionEngine.LoadCsvAsRows(csv, schema, "label");
        var served = new PredictionEngine().PredictWithService(rows, schema, modelPath, "binary-classification", "label");
        var servedLabels = served.Rows.Select(r => r.PredictedLabel ?? "").ToList();

        // mloop evaluate
        var evaluation = await new EvaluationEngine().EvaluateAsync(modelPath, csv, "label", "binary-classification",
            trainedSchema: schema);
        Assert.True(Agreement(filed, expected) > 0.95 && Agreement(servedLabels, expected) > 0.95 && evaluation.Metrics["auc"] > 0.95,
            $"agreement with the yes/no column — file predict {Agreement(filed, expected):P0}, serve {Agreement(servedLabels, expected):P0}; evaluate auc {evaluation.Metrics["auc"]:F3}");
    }

    // A label-less model reads yes/no columns as 0/1 in its vector: two clusters that differ only by them are
    // told apart by every reader. Before, these tasks warned that the columns were not used.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task Clustering_separates_by_yes_no_columns_in_every_reader(int yesNoColumns)
    {
        var path = Path.Combine(_tempDir, "clusters.csv");
        var rnd = new Random(3);
        var lines = new List<string> { yesNoColumns == 2 ? "x,flag,other" : "x,flag" };
        var truth = new List<bool>();
        for (var i = 0; i < 200; i++)
        {
            var flag = i % 2 == 0;
            truth.Add(flag);
            var x = (rnd.NextDouble() * 0.01).ToString("F4", CultureInfo.InvariantCulture);
            var yesNo = flag ? "yes" : "no";
            lines.Add(yesNoColumns == 2 ? $"{x},{yesNo},{yesNo}" : $"{x},{yesNo}");
        }
        File.WriteAllLines(path, lines);

        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _tempDir);
        var originalOut = Console.Out;
        Console.SetOut(new StringWriter());
        TrainingResult result;
        try
        {
            result = await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
            {
                ModelName = "clusters",
                DataFile = path,
                LabelColumn = "",
                Task = "clustering",
                TimeLimitSeconds = 10,
                NumClusters = 2,
            }, progress: null, CancellationToken.None);
        }
        finally
        {
            Console.SetOut(originalOut);
        }
        var modelPath = Path.Combine(store.GetExperimentPath("clusters", result.ExperimentId), ExperimentLayout.ModelFileName);

        var output = Path.Combine(_tempDir, "clusters-out.csv");
        await new PredictionEngine().PredictAsync(modelPath, path, output, result.Schema!,
            CategoricalMapper.UnknownValueStrategy.Auto, cancellationToken: default,
            labelColumnOverride: null, preserveColumns: null, interval: null, taskType: "clustering");
        var header = File.ReadLines(output).First().TrimStart('\uFEFF').Split(',');
        var clusterIndex = Array.IndexOf(header, "PredictedLabel");
        Assert.True(clusterIndex >= 0, string.Join(",", header));
        var filed = File.ReadLines(output).Skip(1).Select(l => l.Split(',')[clusterIndex]).ToList();

        var rows = PredictionEngine.LoadCsvAsRows(path, result.Schema!, null);
        var served = new PredictionEngine().PredictWithService(rows, result.Schema!, modelPath, "clustering", null);
        var servedIds = served.Rows.Select(r => r.ClusterId?.ToString() ?? "").ToList();

        Assert.True(Purity(filed, truth) > 0.95 && Purity(servedIds, truth) > 0.95,
            $"cluster purity by the yes/no column — file predict {Purity(filed, truth):P0}, serve {Purity(servedIds, truth):P0}");
    }

    // The share of rows whose cluster's majority matches their own yes/no value.
    private static double Purity(IReadOnlyList<string> clusters, IReadOnlyList<bool> truth)
        => clusters.Zip(truth).GroupBy(p => p.First).Sum(g => Math.Max(g.Count(p => p.Second), g.Count(p => !p.Second)))
           / (double)truth.Count;

    [Theory]
    [InlineData("yes", true)]
    [InlineData("No", true)]
    [InlineData("t", true)]
    [InlineData("FALSE", true)]
    [InlineData("maybe", false)]
    public void A_boolean_column_reads_the_values_the_loader_reads(string value, bool reads)
        => Assert.Equal(reads, SchemaDataTypes.ValueReadsAs(SchemaDataTypes.Boolean, value));

    // A schema written before yes/no columns were recorded as Boolean: the values identify the column.
    [Theory]
    [InlineData(new[] { "no", "yes" }, Microsoft.ML.Data.DataKind.Boolean)]
    [InlineData(new[] { "False", "True" }, Microsoft.ML.Data.DataKind.Boolean)]
    [InlineData(new[] { "No", "Yes", "No phone service" }, Microsoft.ML.Data.DataKind.String)]
    [InlineData(new[] { "a", "b" }, Microsoft.ML.Data.DataKind.String)]
    public void An_older_schema_s_yes_no_category_loads_as_a_boolean(string[] values, Microsoft.ML.Data.DataKind kind)
    {
        var column = new ColumnSchema
        {
            Name = "flag",
            DataType = SchemaDataTypes.Categorical,
            Purpose = "Feature",
            CategoricalValues = [.. values],
            UniqueValueCount = values.Length,
        };

        Assert.Equal(kind, SchemaDataTypes.FeatureLoadKind(column, Microsoft.ML.Data.DataKind.String));
    }

    private static double Agreement(IReadOnlyList<string> a, IReadOnlyList<string> b)
        => a.Zip(b).Count(p => p.First == p.Second) / (double)b.Count;

    // label = flag; x and y are noise. With two yes/no columns the second is noise too.
    private string WriteTable(string name, int rows, int yesNoColumns, bool emptyCells = false)
    {
        var path = Path.Combine(_tempDir, name);
        var rnd = new Random(7);
        var lines = new List<string> { yesNoColumns == 2 ? "x,flag,y,other,label" : "x,flag,y,label" };
        for (var i = 0; i < rows; i++)
        {
            var flag = i % 3 == 0;
            var x = rnd.NextDouble().ToString("F3", CultureInfo.InvariantCulture);
            var y = rnd.NextDouble().ToString("F3", CultureInfo.InvariantCulture);
            var other = yesNoColumns == 2 ? (rnd.Next(2) == 0 ? ",yes" : ",no") : "";
            var written = flag ? "yes" : emptyCells && i % 5 == 1 ? "" : "no";
            lines.Add($"{x},{written},{y}{other},{(flag ? "a" : "b")}");
        }
        File.WriteAllLines(path, lines);
        return path;
    }

    private async Task<(string ModelPath, InputSchemaInfo Schema)> TrainAsync(string csv, string? declaredCategory = null)
    {
        var fs = new FileSystemManager();
        var store = new ExperimentStore(fs, new ProjectDiscovery(fs), _tempDir);
        var originalOut = Console.Out;
        Console.SetOut(new StringWriter());
        TrainingResult result;
        try
        {
            result = await new TrainingEngine(fs, store).TrainAsync(new TrainingConfig
            {
                ModelName = "yesno",
                DataFile = csv,
                LabelColumn = "label",
                Task = "binary-classification",
                TimeLimitSeconds = 60,
                MaxTrials = 10,
                ColumnOverrides = declaredCategory is null ? null : new() { [declaredCategory] = "categorical" },
            }, progress: null, CancellationToken.None);
        }
        finally
        {
            Console.SetOut(originalOut);
        }

        return (Path.Combine(store.GetExperimentPath("yesno", result.ExperimentId), ExperimentLayout.ModelFileName), result.Schema!);
    }
}
