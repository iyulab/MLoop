using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Data;

/// <summary>
/// Pins the shared inference schema-reconciliation contract that predict and evaluate both
/// run after the column layout inference. Centralizing it closed the "String" trained-type and quoted-field
/// (AllowQuoting) gaps that had been fixed on the predict path but silently missing from evaluate —
/// the family of "fix one inference path, the other drifts" defects.
/// </summary>
public class InferenceSchemaReconciliationTests : IDisposable
{
    private readonly string _testDir;
    private readonly MLContext _mlContext;

    public InferenceSchemaReconciliationTests()
    {
        _testDir = Path.Combine(Path.GetTempPath(), "mloop-reconcile-test-" + Guid.NewGuid());
        Directory.CreateDirectory(_testDir);
        _mlContext = new MLContext(seed: 42);
    }

    public void Dispose()
    {
        if (Directory.Exists(_testDir))
        {
            try { Directory.Delete(_testDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void ReconcileInferredSchema_TrainedSchemaStringType_OverridesInferredKind()
    {
        // a feature training saw as String can be re-inferred as a numeric kind when the
        // inference data is sparse. The trained schema's raw "String" type name must win — this was
        // present in PredictionEngine but missing from EvaluationEngine (only "Categorical"/"Text"
        // mapped to String there), so evaluate could not reproduce the trained feature type.
        var csvPath = WriteCsv("schema_string.csv", "flag,Label\n1.5,10\n2.5,20\n3.5,30\n");
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "Label").Options;

        // Sanity: "flag" is inferred as a non-String numeric kind so the override is observable.
        var inferredFlag = inference.Columns!.First(c => c.Name == "flag").DataKind;
        Assert.NotEqual(DataKind.String, inferredFlag);

        var trainedSchema = MakeSchema(
            ("flag", "String", "Feature"),
            ("Label", "Numeric", "Label"));

        CsvDataLoader.ReconcileInferredSchemaForInference(inference, trainedSchema, "Label", csvPath, null);

        var flagCol = inference.Columns!.First(c => c.Name == "flag");
        Assert.Equal(DataKind.String, flagCol.DataKind);
    }

    [Fact]
    public void ReconcileInferredSchema_EnablesRfc4180Quoting()
    {
        // quoted fields containing commas (bbox "[1, 2, 3]", attribute dicts) must load as a
        // single column. PredictionEngine set AllowQuoting=true; EvaluationEngine did not, so evaluate
        // mis-split such rows and the feature vector width drifted from training.
        var csvPath = WriteCsv("quoting.csv", "a,Label\n1,2\n");
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "Label").Options;

        CsvDataLoader.ReconcileInferredSchemaForInference(inference, null, "Label", csvPath, null);

        Assert.True(inference.AllowQuoting);
    }

    [Fact]
    public void ReconcileInferredSchema_LeavesLabelColumnUntouched()
    {
        // The label is a legitimate divergence, not drift: predict injects a dummy label / converts
        // Boolean→String, evaluate applies task-specific (multiclass→String, regression→Single, binary
        // string→bool) handling afterward. Reconcile must NOT override the label from the trained
        // schema, or it would clobber that per-engine handling.
        var csvPath = WriteCsv("label_untouched.csv", "a,Label\n1,x\n2,y\n3,x\n");
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "Label").Options;
        var labelKindBefore = inference.Columns!.First(c => c.Name == "Label").DataKind;

        var trainedSchema = MakeSchema(
            ("a", "Numeric", "Feature"),
            ("Label", "Numeric", "Label")); // schema says Single, but reconcile must leave label alone

        CsvDataLoader.ReconcileInferredSchemaForInference(inference, trainedSchema, "Label", csvPath, null);

        var labelKindAfter = inference.Columns!.First(c => c.Name == "Label").DataKind;
        Assert.Equal(labelKindBefore, labelKindAfter);
    }

    [Fact]
    public void ReconcileInferredSchema_AGroupColumnWithATextCell_IsNotAlsoInTheVector()
    {
        // The text cell makes inference read the number column as text of its own; the trained layout puts it back into the vector, and the
        // group column must still come out of it, or the vector is one slot wider than the model's.
        var csvPath = WriteCsv("grouptext.csv", "F1,F2,QueryId,Label\n0.1,0.2,0,1\n0.3,0.4,Total,2\n0.5,0.6,1,3\n");
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "Label").Options;
        var trainedSchema = MakeSchema(("F1", "Numeric", "Feature"), ("F2", "Numeric", "Feature"), ("QueryId", "Numeric", "Feature"), ("Label", "Numeric", "Label"));

        CsvDataLoader.ReconcileInferredSchemaForInference(inference, trainedSchema, "Label", csvPath, ["QueryId"]);

        var covering = inference.Columns!.Where(c => c.Source.Any(s => s.Min <= 2 && 2 <= (s.Max ?? s.Min))).ToList();
        Assert.Equal("QueryId", Assert.Single(covering).Name);
        Assert.Equal(DataKind.Single, covering[0].DataKind);
    }

    [Fact]
    public void ReconcileInferredSchema_PreservesGroupColumn_SplitsOutOfMergedRange()
    {
        // a numeric group/user/item column adjacent to features gets merged into the
        // Features range by the layout inference. Reconcile must split it back out so a model's key transform
        // can address it. This pins that reconcile threads preserveColumns into ApplyColumnPreservation.
        var csvPath = WriteCsv("preserve.csv", "QueryId,F1,F2,Label\n0,0.1,0.2,1\n0,0.3,0.4,2\n1,0.5,0.6,3\n");
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "Label").Options;

        CsvDataLoader.ReconcileInferredSchemaForInference(
            inference, null, "Label", csvPath, new[] { "QueryId" });

        // QueryId must exist as an individually-addressable single-source column.
        var queryCol = inference.Columns!
            .FirstOrDefault(c => c.Name.Equals("QueryId", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(queryCol);
        Assert.Single(queryCol!.Source);
    }

    [Theory]
    [InlineData("x,kind,y,w")]   // the column training did not read, last
    [InlineData("w,x,kind,y")]   // first
    [InlineData("x,w,kind,y")]   // between the features
    public void ReconcileInferredSchema_ANumericColumnTrainingDidNotRead_DoesNotTakeTheOneTrainedFeatureIntoAVector(string header)
    {
        // Training read one numeric feature, so the model reads a column named after it. A file with a second numeric column (a weight,
        // an id) is inferred as one Features vector over both; narrowing the vector to the trained feature left it named Features, and
        // the model found no column 'x' ("Could not find input column") - on predict, evaluate and everything else that loads a file.
        var columns = header.Split(',');
        var rows = new[]
        {
            new Dictionary<string, string> { ["x"] = "0.5", ["kind"] = "a", ["y"] = "yes", ["w"] = "1" },
            new Dictionary<string, string> { ["x"] = "1.5", ["kind"] = "b", ["y"] = "no", ["w"] = "3" },
            new Dictionary<string, string> { ["x"] = "2.5", ["kind"] = "a", ["y"] = "yes", ["w"] = "1" },
            new Dictionary<string, string> { ["x"] = "3.5", ["kind"] = "b", ["y"] = "no", ["w"] = "3" },
        };
        var csv = string.Join('\n', new[] { header }.Concat(rows.Select(r => string.Join(',', columns.Select(c => r[c]))))) + "\n";
        var csvPath = WriteCsv("extra_numeric.csv", csv);
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "y").Options;
        var trainedSchema = MakeSchema(("x", "Numeric", "Feature"), ("kind", "Categorical", "Feature"), ("y", "Categorical", "Label"));

        CsvDataLoader.ReconcileInferredSchemaForInference(inference, trainedSchema, "y", csvPath, null);

        var x = Assert.Single(inference.Columns!, c => c.Name == "x");
        var source = Assert.Single(x.Source!);
        Assert.Equal(Array.IndexOf(columns, "x"), source.Min);
        Assert.Equal(source.Min, source.Max);
        Assert.DoesNotContain(inference.Columns!, c => c.Name == ColumnLayoutInference.NumericVectorName);
    }

    [Fact]
    public void ReconcileInferredSchema_TwoTrainedNumericFeatures_StayAVectorOfThoseTwo_WhateverTheFileAdds()
    {
        var csvPath = WriteCsv("two_numeric.csv", "x,z,w,y\n1,2,9,yes\n2,3,8,no\n3,4,7,yes\n4,5,6,no\n");
        var inference = ColumnLayoutInference.Infer(_mlContext, csvPath, "y").Options;
        var trainedSchema = MakeSchema(("x", "Numeric", "Feature"), ("z", "Numeric", "Feature"), ("y", "Categorical", "Label"));

        CsvDataLoader.ReconcileInferredSchemaForInference(inference, trainedSchema, "y", csvPath, null);

        var vector = Assert.Single(inference.Columns!, c => c.Name == ColumnLayoutInference.NumericVectorName);
        var source = Assert.Single(vector.Source!);
        Assert.Equal((0, 1), (source.Min, source.Max));
    }

    private string WriteCsv(string name, string content)
    {
        var path = Path.Combine(_testDir, name);
        File.WriteAllText(path, content, new System.Text.UTF8Encoding(true));
        return path;
    }

    private static InputSchemaInfo MakeSchema(params (string Name, string DataType, string Purpose)[] columns)
    {
        return new InputSchemaInfo
        {
            Columns = columns.Select(c => new ColumnSchema
            {
                Name = c.Name,
                DataType = c.DataType,
                Purpose = c.Purpose,
            }).ToList(),
            CapturedAt = DateTime.UtcNow,
        };
    }
}
