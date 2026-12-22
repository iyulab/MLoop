using Microsoft.ML;
using MLoop.Ops.ML;

namespace MLoop.Tests.ML;

public class DataQualityValidatorTests : IDisposable
{
    private readonly DataQualityValidator _validator;
    private readonly string _tempDir;

    public DataQualityValidatorTests()
    {
        var mlContext = new MLContext(seed: 42);
        _validator = new DataQualityValidator(mlContext);
        _tempDir = Path.Combine(Path.GetTempPath(), "mloop-dqv-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    private string CreateCsv(string content)
    {
        var path = Path.Combine(_tempDir, $"data_{Guid.NewGuid():N}.csv");
        File.WriteAllText(path, content, System.Text.Encoding.UTF8);
        return path;
    }

    #region Non-numeric cells in a numeric column

    // The loader types a column from the first 10,000 lines, so strings after them are no reason to change it: the column
    // stays numeric and each string loads as a missing value. 10,500 rows with the last twenty readings written "N/A".
    private string TableWithStrayReadings(int strayRows)
    {
        var rows = Enumerable.Range(1, 10_500).Select(i =>
            $"{(i > 10_500 - strayRows ? "N/A" : (i % 97 + 0.5).ToString(System.Globalization.CultureInfo.InvariantCulture))},{i % 13},{i * 0.25 + i % 97}");
        return CreateCsv("reading,other,y\n" + string.Join("\n", rows) + "\n");
    }

    // What a feature column holds does not depend on there being a label: these checks were skipped together with the label's.
    [Theory]
    [InlineData("clustering")]
    [InlineData("anomaly-detection")]
    public void ValidateTrainingData_WithoutALabel_StillChecksTheFeatureColumns(string task)
    {
        var stray = _validator.ValidateTrainingData(TableWithStrayReadings(20), "", task);

        Assert.True(stray.IsValid);
        Assert.Contains("20 of 10,500", Assert.Single(stray.Warnings, w => w.Contains("'reading'", StringComparison.Ordinal)), StringComparison.Ordinal);

        var formatted = _validator.ValidateTrainingData(
            CreateCsv("x,price\n" + string.Concat(Enumerable.Range(1, 60).Select(i => $"{i % 7},\"{i},{100 + i}\"\n"))), "", task);

        Assert.True(formatted.IsValid);
        Assert.Contains(formatted.Warnings, w => w.Contains("'price'", StringComparison.Ordinal));
        Assert.Contains(formatted.Warnings, w => w.Contains("is not in the model", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateTrainingData_StrayTextFarBelowTheTypingSample_IsNamedWithItsCountAndLine()
    {
        var result = _validator.ValidateTrainingData(TableWithStrayReadings(20), "y", "regression");

        var warning = Assert.Single(result.Warnings, w => w.Contains("'reading'", StringComparison.Ordinal));
        Assert.Contains("20 of 10,500", warning, StringComparison.Ordinal);
        Assert.Contains("(first: 'N/A' on line 10,482)", warning, StringComparison.Ordinal);
    }

    [Fact]
    public void ValidateTrainingData_ANumericColumnOfNumbers_IsNotWarnedAbout()
    {
        var result = _validator.ValidateTrainingData(TableWithStrayReadings(0), "y", "regression");

        Assert.DoesNotContain(result.Warnings, w => w.Contains("not (first", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateTrainingData_AColumnTheProjectDeclaresIsNotAskedAbout()
    {
        var result = _validator.ValidateTrainingData(TableWithStrayReadings(20), "y", "regression", declaredColumns: ["reading"]);

        Assert.DoesNotContain(result.Warnings, w => w.Contains("'reading'", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateTrainingData_ATaskThatReadsNoFeatureColumns_IsNotAskedAboutCells()
    {
        var result = _validator.ValidateTrainingData(TableWithStrayReadings(20), "y", "forecasting");

        Assert.DoesNotContain(result.Warnings, w => w.Contains("'reading'", StringComparison.Ordinal));
    }

    #endregion

    #region Missing numbers in a series

    private string Series(string cell) => CreateCsv("value\n" + string.Join("\n", Enumerable.Range(0, 60).Select(i => i == 30 ? cell : (10 + i * 0.1).ToString(System.Globalization.CultureInfo.InvariantCulture))) + "\n");

    [Fact]
    public void ValidateTrainingData_ANaInASeries_IsAGapTrainingRefuses_NotARowLeftOut()
    {
        const string task = "forecasting";   // time-series-anomaly has no label check at all (it is unsupervised to this validator)
        // "those rows have no label and are left out of training" is what a table does; a series keeps its rows (dropping one closes up
        // the time) and refuses the gap - the warning said the opposite of what happens next.
        var result = _validator.ValidateTrainingData(Series("NA"), "value", task);

        var matching = result.Warnings.Where(w => w.Contains("missing numbers", StringComparison.Ordinal)).ToList();
        Assert.True(matching.Count == 1, "warnings: " + string.Join(" | ", result.Warnings) + " / error: " + result.ErrorMessage);
        var warning = matching[0];
        Assert.Contains("the series 'value'", warning, StringComparison.Ordinal);
        Assert.Contains("gaps", warning, StringComparison.Ordinal);
        Assert.DoesNotContain("left out of training", warning, StringComparison.Ordinal);
    }

    [Fact]
    public void ValidateTrainingData_ANaInARegressionLabel_StillSaysTheRowIsLeftOut()
    {
        var result = _validator.ValidateTrainingData(Series("NA"), "value", "regression");

        Assert.Contains(result.Warnings, w => w.Contains("left out of training", StringComparison.Ordinal));
    }

    #endregion

    [Theory]
    [InlineData("forecasting", false)]
    [InlineData("regression", true)]
    public void ValidateTrainingData_ATinyFile_TalksOfATestSplitOnlyWhereThereIsOne(string task, bool mentionsSplit)
    {
        // A series holds out its last horizon points; "Train/Test split may produce empty test sets" described a split it does not make.
        var csv = CreateCsv("value\n" + string.Join("\n", Enumerable.Range(0, 8).Select(i => (10 + i * 0.1).ToString(System.Globalization.CultureInfo.InvariantCulture))) + "\n");

        var result = _validator.ValidateTrainingData(csv, "value", task);

        Assert.Contains(result.Warnings, w => w.Contains("Critically small dataset", StringComparison.Ordinal));
        Assert.Equal(mentionsSplit, result.Warnings.Any(w => w.Contains("Train/Test split", StringComparison.Ordinal)));
    }

    #region Structured label

    [Theory]
    [InlineData("ranking")]
    [InlineData("regression")]
    [InlineData("multiclass-classification")]
    public void ValidateTrainingData_ListInEveryLabelCell_SaysToUnpackIt_NotToClassify(string task)
    {
        // One row per query, its documents' grades packed in a list. "For text labels, use
        // classification" sent the reader to count each list as a class.
        var rows = Enumerable.Range(0, 30).Select(i => $"{i},\"[{i % 3},0,1]\"");
        var csv = CreateCsv(string.Join(Environment.NewLine, rows.Prepend("query,labels")) + Environment.NewLine);

        var result = _validator.ValidateTrainingData(csv, "labels", task);

        Assert.False(result.IsValid);
        Assert.Contains("holds a list in each row", result.ErrorMessage);
        Assert.DoesNotContain(result.Suggestions, s => s.Contains("classification"));
    }

    #endregion

    #region Feature count

    // Ten columns besides the label, fifty rows: under the 10x-features rule of thumb.
    private string WideTable() => CreateCsv(
        string.Join(",", Enumerable.Range(0, 10).Select(i => $"c{i}")) + ",value\n"
        + string.Join("\n", Enumerable.Range(0, 50).Select(r =>
            string.Join(",", Enumerable.Range(0, 10).Select(i => (r * i % 7).ToString())) + $",{r % 9}.5")) + "\n");

    [Theory]
    [InlineData("time-series-anomaly")]
    [InlineData("forecasting")]
    [InlineData("recommendation")]
    public void ValidateTrainingData_TaskThatReadsNoFeatureColumns_IsNotWarnedAboutFeatureCount(string task)
    {
        // A series model reads one column and matrix factorization two; "50 samples for 10 features"
        // counted columns the model never sees.
        var result = _validator.ValidateTrainingData(WideTable(), "value", task);

        Assert.DoesNotContain(result.Warnings, w => w.Contains("features", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidateTrainingData_TaskThatReadsFeatureColumns_IsStillWarnedAboutFeatureCount()
    {
        var result = _validator.ValidateTrainingData(WideTable(), "value", "regression");

        Assert.Contains(result.Warnings, w => w.Contains("samples for 10 features", StringComparison.Ordinal));
    }

    #endregion

    #region Text labels

    [Theory]
    [InlineData("ner", "O B-DATE B-TIME I-TIME O")]
    [InlineData("question-answering", "the answer text")]
    public void ValidateTrainingData_TextLabelTask_AcceptsTextLabels(string task, string label)
    {
        // "Not a classification task, so the label must be a number" refused every NER set before
        // its trainer was ever reached.
        var rows = string.Join("\n", Enumerable.Range(0, 12).Select(i => $"sentence number {i},{label}"));
        var path = CreateCsv("Sentence,Label\n" + rows + "\n");

        var result = _validator.ValidateTrainingData(path, "Label", task);

        Assert.True(result.IsValid, result.ErrorMessage);
    }

    #endregion

    #region Constructor

    [Fact]
    public void Constructor_NullMLContext_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => new DataQualityValidator(null!));
    }

    #endregion

    #region Empty / Missing Data

    [Fact]
    public void ValidateTrainingData_EmptyFile_ReturnsInvalid()
    {
        var path = CreateCsv("");

        var result = _validator.ValidateTrainingData(path, "Label");

        Assert.False(result.IsValid);
        Assert.Contains("empty", result.ErrorMessage!, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ValidateTrainingData_HeaderOnly_ReturnsInvalid()
    {
        var path = CreateCsv("Feature1,Feature2,Label\n");

        var result = _validator.ValidateTrainingData(path, "Label");

        Assert.False(result.IsValid);
        Assert.Contains("No data rows", result.ErrorMessage!);
    }

    [Fact]
    public void ValidateTrainingData_MissingLabelColumn_ReturnsInvalid()
    {
        var path = CreateCsv("A,B,C\n1,2,3\n4,5,6\n");

        var result = _validator.ValidateTrainingData(path, "NonExistent");

        Assert.False(result.IsValid);
        Assert.Contains("not found", result.ErrorMessage!);
    }

    #endregion

    #region Regression Validation

    [Fact]
    public void ValidateTrainingData_ValidRegression_ReturnsValid()
    {
        var csv = "Feature1,Feature2,Price\n1,2,100\n3,4,200\n5,6,300\n7,8,400\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Price", "regression");

        Assert.True(result.IsValid);
    }

    [Fact]
    public void ValidateTrainingData_AllSameValue_ReturnsInvalid()
    {
        var csv = "Feature1,Feature2,Price\n1,2,0\n3,4,0\n5,6,0\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Price", "regression");

        Assert.False(result.IsValid);
        Assert.Contains("identical", result.ErrorMessage!);
    }

    [Fact]
    public void ValidateTrainingData_NonNumericLabel_Regression_ReturnsInvalid()
    {
        var csv = "Feature1,Label\n1,cat\n2,dog\n3,bird\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Label", "regression");

        Assert.False(result.IsValid);
        Assert.Contains("No valid numeric values", result.ErrorMessage!);
    }

    [Fact]
    public void ValidateTrainingData_LowVariance_ReturnsWarning()
    {
        // All values very close together → low coefficient of variation
        var csv = "Feature1,Price\n1,100.001\n2,100.002\n3,100.003\n4,100.004\n5,100.005\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Price", "regression");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("low variance"));
    }

    #endregion

    #region Classification Validation

    [Fact]
    public void ValidateTrainingData_ValidBinaryClassification_ReturnsValid()
    {
        var csv = "Feature1,Feature2,Target\n1,2,Yes\n3,4,No\n5,6,Yes\n7,8,No\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.True(result.IsValid);
        Assert.Equal(2, result.UniqueClassCount);
    }

    [Fact]
    public void ValidateTrainingData_SingleClass_ReturnsInvalid()
    {
        var csv = "Feature1,Target\n1,Yes\n2,Yes\n3,Yes\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.False(result.IsValid);
        Assert.Contains("only one class", result.ErrorMessage!);
    }

    [Fact]
    public void ValidateTrainingData_TooManyClassesForBinary_ReturnsWarning()
    {
        // Two rows per class: one row per class is now a hard rejection (a class that small cannot
        // be in the train and test partitions at once), which would mask the warning under test.
        var csv = "Feature1,Target\n1,A\n2,A\n3,B\n4,B\n5,C\n6,C\n7,D\n8,D\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("classes") && w.Contains("binary"));
    }

    [Fact]
    public void ValidateTrainingData_ClassImbalance_ReturnsWarning()
    {
        // 95:5 ratio → ~19:1 extreme imbalance
        var lines = new List<string> { "Feature1,Target" };
        for (int i = 0; i < 95; i++) lines.Add($"{i},Majority");
        for (int i = 0; i < 5; i++) lines.Add($"{95 + i},Minority");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("imbalance"));
        Assert.True(result.ImbalanceRatio >= 10.0);
    }

    [Fact]
    public void ValidateTrainingData_BalancedClasses_NoImbalanceWarning()
    {
        var lines = new List<string> { "Feature1,Target" };
        for (int i = 0; i < 50; i++) lines.Add($"{i},A");
        for (int i = 0; i < 50; i++) lines.Add($"{50 + i},B");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.True(result.IsValid);
        Assert.DoesNotContain(result.Warnings, w => w.Contains("imbalance"));
    }

    #endregion

    #region Multiclass Minimum Samples

    [Fact]
    public void ValidateTrainingData_MulticlassTinyClasses_ReturnsWarning()
    {
        // 4 classes, some with only 2-3 samples → below 5 threshold
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 3; i++) lines.Add($"{i},ClassA");
        for (int i = 0; i < 2; i++) lines.Add($"{10 + i},ClassB");
        for (int i = 0; i < 50; i++) lines.Add($"{20 + i},ClassC");
        for (int i = 0; i < 4; i++) lines.Add($"{70 + i},ClassD");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "multiclass-classification");

        Assert.True(result.IsValid); // warning, not error
        Assert.Contains(result.Warnings, w => w.Contains("Training at risk"));
        Assert.Contains(result.Warnings, w => w.Contains("ClassB")); // 2 samples
    }

    [Fact]
    public void ValidateTrainingData_MulticlassSmallButViable_ReturnsWarning()
    {
        // 3 classes with 8-10 samples each → above 5 but below 15
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 10; i++) lines.Add($"{i},Alpha");
        for (int i = 0; i < 8; i++) lines.Add($"{10 + i},Beta");
        for (int i = 0; i < 9; i++) lines.Add($"{20 + i},Gamma");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "multiclass-classification");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("may be unstable"));
    }

    [Fact]
    public void ValidateTrainingData_MulticlassSufficientSamples_NoWarning()
    {
        // 3 classes with 20+ samples each → above 15 threshold
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 25; i++) lines.Add($"{i},Alpha");
        for (int i = 0; i < 20; i++) lines.Add($"{25 + i},Beta");
        for (int i = 0; i < 22; i++) lines.Add($"{45 + i},Gamma");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "multiclass-classification");

        Assert.True(result.IsValid);
        // Matched on the per-class wording, not on the word "Multiclass" — that word left the
        // messages when the check stopped being multiclass-only, and a substring that can no longer
        // appear would make this assertion pass no matter what the validator did.
        Assert.DoesNotContain(result.Warnings, w => w.Contains("Training at risk") || w.Contains("may be unstable"));
    }

    [Fact]
    public void ValidateTrainingData_BinaryTinyClasses_ReturnsWarning()
    {
        // Binary classification with 3 samples per class. This check used to be multiclass-only,
        // which left extremely imbalanced binary sets — the shape that actually fails in the wild —
        // without any per-class warning. The class count never made it a different problem.
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 3; i++) lines.Add($"{i},Yes");
        for (int i = 0; i < 3; i++) lines.Add($"{10 + i},No");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.True(result.IsValid); // warning, not rejection
        Assert.Contains(result.Warnings, w => w.Contains("Training at risk"));
    }

    [Fact]
    public void ValidateTrainingData_ClassWithSingleSample_IsRejected()
    {
        // One positive among many negatives: a stratified split must keep it in train, so the test
        // partition has no positive and every metric needing one is undefined. Measured end-to-end:
        // without this rejection the run burns its whole time budget and dies inside ML.NET with
        // "AUC is not defined when there is no positive class".
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 40; i++) lines.Add($"{i},No");
        lines.Add("99,Yes");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.False(result.IsValid);
        Assert.Contains("'Yes'", result.ErrorMessage!);
        Assert.Contains("fewer than 2 samples", result.ErrorMessage!);
        Assert.Contains("Only 1 class", result.ErrorMessage!);
        // The imbalance advice collected moments earlier (oversample, shorten the time limit) answers
        // a different question and must not compete with the rejection's own explanation.
        Assert.DoesNotContain(result.Suggestions, s => s.Contains("SMOTE"));
    }

    [Fact]
    public void ValidateTrainingData_MulticlassWithOneStarvedClass_TrainsOnTheRest()
    {
        // Measured against the previous release: 80/80/1 across three classes trained successfully
        // and promoted (macro-accuracy 0.92, macro-F1 0.61) — the model is genuinely useful for the
        // two healthy classes. Rejecting it because one class is unsplittable would remove working
        // capability, so a starved class is only fatal when fewer than two classes survive it.
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 40; i++) lines.Add($"{i},A");
        for (int i = 0; i < 40; i++) lines.Add($"{100 + i},B");
        lines.Add("999,Rare");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "multiclass-classification");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("'Rare'") && w.Contains("both the train and test sets"));
        Assert.Contains(result.Warnings, w => w.Contains("will not"));
    }

    [Fact]
    public void ValidateTrainingData_TwoSampleClass_IsAccepted()
    {
        // The floor is exactly 2: one row can go to train and one to test, so the run completes and
        // reports honest (likely degenerate) metrics for the promotion gate to judge. Rejecting here
        // would refuse work that currently succeeds.
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 40; i++) lines.Add($"{i},No");
        lines.Add("98,Yes");
        lines.Add("99,Yes");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "binary-classification");

        Assert.True(result.IsValid);
    }

    [Fact]
    public void ValidateTrainingData_MulticlassNumericLabels_ChecksMinSamples()
    {
        // Numeric multiclass labels with tiny classes
        var lines = new List<string> { "F1,Target" };
        for (int i = 0; i < 2; i++) lines.Add($"{i},1");
        for (int i = 0; i < 3; i++) lines.Add($"{10 + i},2");
        for (int i = 0; i < 50; i++) lines.Add($"{20 + i},3");
        var path = CreateCsv(string.Join("\n", lines));

        var result = _validator.ValidateTrainingData(path, "Target", "multiclass-classification");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("Training at risk"));
    }

    #endregion

    #region Dataset Size Warnings

    [Fact]
    public void ValidateTrainingData_SmallDataset_ReturnsWarning()
    {
        // 3 features, but only 5 samples (10× rule = need 30)
        var csv = "F1,F2,F3,Label\n1,2,3,10\n4,5,6,20\n7,8,9,30\n10,11,12,40\n13,14,15,50\n";
        var path = CreateCsv(csv);

        var result = _validator.ValidateTrainingData(path, "Label", "regression");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("Small dataset") || w.Contains("Borderline"));
    }

    // Eight rows, then blank lines: a table's blank line is not a row (the loaders skip it), so the size warnings count eight.
    private string EightRowsThenBlankLines(int blankLines) => CreateCsv(
        "x,z,y\n" + string.Concat(Enumerable.Range(0, 8).Select(i => $"{i},{i * 2},{i % 2}\n")) + new string('\n', blankLines));

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void ValidateTrainingData_BlankLinesAreNotRows_InTheDatasetSizeWarning(int blankLines)
    {
        var result = _validator.ValidateTrainingData(EightRowsThenBlankLines(blankLines), "y", "binary-classification");

        Assert.Contains(result.Warnings, w => w.Contains("Critically small dataset: only 8 rows"));
    }

    // A price written with its thousands separator is words to the loader, and a model that needed its size has none.
    private string PriceTable(Func<int, string> price) => CreateCsv(
        "id,price,other,y\n" + string.Concat(Enumerable.Range(1, 40).Select(i => $"{i},{price(i)},{i % 7},{i * 3}\n")));

    [Fact]
    public void ValidateTrainingData_ANumberColumnWrittenWithSeparators_IsNamedAndExplained()
    {
        var result = _validator.ValidateTrainingData(PriceTable(i => $"\"{i * 1000:N0}\""), "y", "regression");

        Assert.True(result.IsValid);
        Assert.Contains(result.Warnings, w => w.Contains("'price'") && w.Contains("1,000") && w.Contains("read as text"));
        Assert.Single(result.Warnings, w => w.Contains("read as text"));
        Assert.Contains(result.Suggestions, s => s.Contains("plain number"));
    }

    [Fact]
    public void ValidateTrainingData_PlainNumbers_AreNotWarnedAbout()
    {
        var result = _validator.ValidateTrainingData(PriceTable(i => (i * 1000).ToString()), "y", "regression");

        Assert.DoesNotContain(result.Warnings, w => w.Contains("read as text"));
    }

    [Fact]
    public void ValidateTrainingData_APercentColumn_IsWarnedAbout_ButNotTheLabelColumn()
    {
        var csv = CreateCsv("id,rate,y\n" + string.Concat(Enumerable.Range(1, 40).Select(i => $"{i},{i % 90}%,{(i % 2 == 0 ? "10%" : "20%")}\n")));

        var result = _validator.ValidateTrainingData(csv, "y", "binary-classification");

        Assert.Contains(result.Warnings, w => w.Contains("'rate'"));
        Assert.DoesNotContain(result.Warnings, w => w.Contains("'y'") && w.Contains("read as text"));
    }

    [Fact]
    public void ValidateTrainingData_ATaskThatReadsNoFeatureColumns_IsNotWarnedAboutThem()
    {
        var result = _validator.ValidateTrainingData(PriceTable(i => $"\"{i * 1000:N0}\""), "y", "forecasting");

        Assert.DoesNotContain(result.Warnings, w => w.Contains("read as text"));
    }

    [Fact]
    public void ValidateTrainingData_AFileOfHeaderAndBlankLinesOnly_HasNoDataRows()
    {
        var result = _validator.ValidateTrainingData(CreateCsv("x,y\n\n\n\n"), "y", "regression");

        Assert.False(result.IsValid);
        Assert.Equal("No data rows found", result.ErrorMessage);
    }

    #endregion

    #region A numeric label with values the loader does not read, far below the typing sample

    // The loader types the label from the first 10,000 lines, so a value after them never makes it text: it loads as a missing
    // number and the row is dropped — the large values first, since those are the ones written with a thousands separator.
    private string TableWithLabelTail(string tailLabel, int tailRows)
    {
        var rows = Enumerable.Range(1, 10_500).Select(i =>
            $"{i % 13},{(i > 10_500 - tailRows ? tailLabel : (i * 0.25 + i % 97).ToString(System.Globalization.CultureInfo.InvariantCulture))}");
        return CreateCsv("x,y\n" + string.Join("\n", rows) + "\n");
    }

    [Theory]
    [InlineData("regression")]
    [InlineData("ranking")]
    [InlineData("forecasting")]
    public void ValidateTrainingData_NumbersWrittenForPeopleFarBelowTheTypingSample_AreRefusedWithTheFileCount(string task)
    {
        var result = _validator.ValidateTrainingData(TableWithLabelTail("\"1,234.5\"", 20), "y", task);

        Assert.False(result.IsValid);
        Assert.Contains("20 of the 10,500 label values in the file", result.ErrorMessage!, StringComparison.Ordinal);
        Assert.Contains("'1,234.5'", result.ErrorMessage!, StringComparison.Ordinal);
        Assert.Contains("plain numbers", result.ErrorMessage!, StringComparison.Ordinal);
        // The column is numbers with holes here, not text — the sentence must not say what the loader did not do.
        Assert.DoesNotContain("is read as text", result.ErrorMessage!, StringComparison.Ordinal);
    }

    [Fact]
    public void ValidateTrainingData_MissingTokensFarBelowTheTypingSample_AreNotRefused()
    {
        foreach (var token in new[] { "N/A", "NA", "NaN", "?", "" })
        {
            var result = _validator.ValidateTrainingData(TableWithLabelTail(token, 20), "y", "regression");

            Assert.True(result.IsValid, $"'{token}' is a missing number to the loader and no reason to refuse");
        }
    }

    [Fact]
    public void ValidateTrainingData_MissingTokensInANumericLabel_AreSaidToBeMissingNumbers_NotUnparseable()
    {
        var result = _validator.ValidateTrainingData(TableWithLabelTail("N/A", 20), "y", "regression");

        Assert.True(result.IsValid);
        var warning = Assert.Single(result.Warnings, w => w.Contains("label column 'y'", StringComparison.Ordinal));
        Assert.Contains("20 values", warning, StringComparison.Ordinal);
        Assert.Contains("missing numbers", warning, StringComparison.Ordinal);
        Assert.DoesNotContain("could not be parsed", warning, StringComparison.Ordinal);
    }

    [Fact]
    public void ValidateTrainingData_AClassLabelWithTextFarBelowTheTypingSample_IsNotRefused()
    {
        // A class label holds text by nature; only a task whose label is a number asks for numbers.
        var rows = Enumerable.Range(1, 10_500).Select(i => $"{i % 13},{(i > 10_480 ? "big" : (i % 3 == 0 ? "low" : i % 3 == 1 ? "mid" : "high"))}");
        var result = _validator.ValidateTrainingData(CreateCsv("x,y\n" + string.Join("\n", rows) + "\n"), "y", "multiclass-classification");

        Assert.True(result.IsValid, result.ErrorMessage);
    }

    #endregion

    #region A label of thousands of values

    // A column of readings or timestamps given as the label of a multiclass task: every value its own class. The check counted each
    // class by scanning every row (classes x rows — minutes at two hundred thousand rows) and then named all of them.
    private string TableWithLabel(int rows, Func<int, string> label)
        => CreateCsv("x,y\n" + string.Join("\n", Enumerable.Range(0, rows).Select(i => $"{i % 7},{label(i)}")) + "\n");

    [Fact]
    public void ValidateTrainingData_ALabelWhoseValuesAlmostNeverRepeat_IsRefusedAsNotAClassColumn()
    {
        var path = TableWithLabel(5_000, i => (i * 0.000193).ToString("0.000000", System.Globalization.CultureInfo.InvariantCulture));

        var result = _validator.ValidateTrainingData(path, "y", "multiclass-classification");

        Assert.False(result.IsValid);
        Assert.Contains("5,000 different values in 5,000 rows", result.ErrorMessage!, StringComparison.Ordinal);
        Assert.Contains("appears nowhere else", result.ErrorMessage!, StringComparison.Ordinal);
        Assert.Contains(result.Suggestions, s => s.Contains("regression", StringComparison.Ordinal));
        // thousands of classes are counted, not listed
        Assert.True(result.Suggestions.Count < 10, $"{result.Suggestions.Count} suggestions");
        Assert.True(result.Warnings.Count < 10, $"{result.Warnings.Count} warnings");
    }

    [Fact]
    public void ValidateTrainingData_AFewRowsOfOneRepeatedClassAmongSingletons_IsNotRefusedAsMeasurements()
    {
        // 30 classes of 20 rows and 10 rows that are alone: the singletons are a small share of the rows
        var path = TableWithLabel(610, i => i < 600 ? $"c{i % 30}" : $"alone{i}");

        var result = _validator.ValidateTrainingData(path, "y", "multiclass-classification");

        Assert.True(result.IsValid, result.ErrorMessage);
    }

    [Fact]
    public void ValidateTrainingData_ThousandsOfThinClasses_ListsFiveAndCountsTheRest()
    {
        // 2,000 classes of three rows: none is a single row, all are below the five a fold needs
        var path = TableWithLabel(6_000, i => $"class{i % 2_000}");

        var result = _validator.ValidateTrainingData(path, "y", "multiclass-classification");

        Assert.Equal(DataQualityValidator.MaxClassesListed, result.Warnings.Count(w => w.StartsWith("   Class '", StringComparison.Ordinal)));
        Assert.Contains(result.Warnings, w => w.Contains("… and 1995 more", StringComparison.Ordinal));
    }

    [Fact]
    public void CountClasses_AnswersInTheOrderOfTheClassesGiven()
    {
        var counts = DataQualityValidator.CountClasses(["b", "a", "b", "c", "b"], ["c", "b", "a"]);

        Assert.Equal([("c", 1), ("b", 3), ("a", 1)], counts);
    }

    #endregion
}
