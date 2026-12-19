using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Data;
using MLoop.Core.Models;

namespace MLoop.Core.Tests.Data;

public class CsvDataLoaderTests : IDisposable
{
    private readonly string _tempDirectory;
    private readonly MLContext _mlContext;
    private readonly CsvDataLoader _loader;

    public CsvDataLoaderTests()
    {
        _tempDirectory = Path.Combine(Path.GetTempPath(), $"MLoopTests_{Guid.NewGuid()}");
        Directory.CreateDirectory(_tempDirectory);
        _mlContext = new MLContext(seed: 42);
        _loader = new CsvDataLoader(_mlContext);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDirectory))
        {
            Directory.Delete(_tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void Constructor_WithNullMLContext_ThrowsArgumentNullException()
    {
        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => new CsvDataLoader(null!));
    }

    [Fact]
    public void LoadData_WithNonExistentFile_ThrowsFileNotFoundException()
    {
        // Arrange
        var filePath = Path.Combine(_tempDirectory, "nonexistent.csv");

        // Act & Assert
        Assert.Throws<FileNotFoundException>(() => _loader.LoadData(filePath));
    }

    /// <summary>
    /// An empty number is missing (NaN), not zero — ML.NET's TextLoader reads it as 0 unless told otherwise
    /// (MissingNumbers), and a zero inside a column's range cannot be told from a real reading.
    /// </summary>
    [Fact]
    public void LoadData_ReadsAnEmptyNumberAsMissing_NotAsZero()
    {
        var csvPath = CreateTestCsv(new[]
        {
            "temp,flow,label",
            "1.5,,0",
            ",4.0,1",
            "2.5,6.0,0",
            "3.5,8.0,1",
        });

        var dataView = _loader.LoadData(csvPath, "label");

        var values = dataView.Schema.GetColumnOrNull("Features") is { } features
            ? dataView.GetColumn<VBuffer<float>>(features).Select(v => v.DenseValues().ToArray()).ToArray()
            : dataView.GetColumn<float>("temp").Zip(dataView.GetColumn<float>("flow"), (t, f) => new[] { t, f }).ToArray();
        Assert.True(float.IsNaN(values[0][1]), "an empty flow is NaN");
        Assert.True(float.IsNaN(values[1][0]), "an empty temp is NaN");
        Assert.Equal(new[] { 2.5f, 6.0f }, values[2]);
    }

    [Fact]
    public void LoadData_WithValidCsv_ReturnsDataView()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,feature2,label",
            "1.0,2.0,0.0",
            "3.0,4.0,1.0",
            "5.0,6.0,0.0"
        });

        // Act
        var dataView = _loader.LoadData(csvPath, "label");

        // Assert
        Assert.NotNull(dataView);
        Assert.True(dataView.Schema.Count > 0, $"Schema count is {dataView.Schema.Count}");

        // GetRowCount() may return null, use manual count as fallback
        var rowCount = GetActualRowCount(dataView);
        Assert.Equal(3, rowCount);
    }

    [Fact]
    public void LoadData_WithInvalidLabelColumn_ThrowsInvalidOperationException()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,feature2,target",
            "1.0,2.0,0",
            "3.0,4.0,1"
        });

        // Act & Assert
        var exception = Assert.Throws<ArgumentException>(
            () => _loader.LoadData(csvPath, "nonexistent_label"));

        Assert.Contains("not found", exception.Message);
    }

    [Fact]
    public void ValidateLabelColumn_WithValidColumn_ReturnsTrue()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature,label",
            "1.0,0.0",
            "2.0,1.0"
        });
        var dataView = _loader.LoadData(csvPath, "label");

        // Act
        var isValid = _loader.ValidateLabelColumn(dataView, "label");

        // Assert
        Assert.True(isValid);
    }

    [Fact]
    public void ValidateLabelColumn_WithInvalidColumn_ReturnsFalse()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature,label",
            "1.0,0.0",
            "2.0,1.0"
        });
        var dataView = _loader.LoadData(csvPath, "label");

        // Act
        var isValid = _loader.ValidateLabelColumn(dataView, "nonexistent");

        // Assert
        Assert.False(isValid);
    }

    [Fact]
    public void ValidateLabelColumn_IsCaseInsensitive()
    {
        // Arrange — the shared DataProviderBase matches column names case-insensitively
        // so a user-supplied label need not match the CSV header casing exactly.
        var csvPath = CreateTestCsv(new[]
        {
            "feature,Label",
            "1.0,0.0",
            "2.0,1.0"
        });
        var dataView = _loader.LoadData(csvPath, "Label");

        // Act & Assert
        Assert.True(_loader.ValidateLabelColumn(dataView, "label"));
        Assert.True(_loader.ValidateLabelColumn(dataView, "LABEL"));
    }

    [Fact]
    public void GetSchema_ReturnsCorrectSchema()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,feature2,label",
            "1.0,2.0,0.0",
            "3.0,4.0,1.0",
            "5.0,6.0,0.0"
        });
        var dataView = _loader.LoadData(csvPath, "label");

        // Act
        var schema = _loader.GetSchema(dataView);

        // Assert
        Assert.NotNull(schema);
        Assert.NotEmpty(schema.Columns);
        Assert.Equal(3, schema.RowCount);
    }

    [Fact]
    public void SplitData_WithValidFraction_ReturnsSplitData()
    {
        // Arrange - Use larger dataset to ensure reliable split
        var csvPath = CreateTestCsv(new[]
        {
            "feature,label",
            "1.0,0.0",
            "2.0,1.0",
            "3.0,0.0",
            "4.0,1.0",
            "5.0,0.0",
            "6.0,1.0",
            "7.0,0.0",
            "8.0,1.0",
            "9.0,0.0",
            "10.0,1.0"
        });
        var dataView = _loader.LoadData(csvPath, "label");

        // Act
        var (trainSet, testSet) = _loader.SplitData(dataView, testFraction: 0.2);

        // Assert
        Assert.NotNull(trainSet);
        Assert.NotNull(testSet);

        var trainCount = GetActualRowCount(trainSet);
        var testCount = GetActualRowCount(testSet);

        Assert.True(trainCount > 0, $"Train count is {trainCount}");
        Assert.True(testCount > 0, $"Test count is {testCount}");
        Assert.Equal(10, trainCount + testCount); // Total should equal original count
    }

    [Fact]
    public void SplitData_WithZeroFraction_ReturnsSameDataForBoth()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature,label",
            "1.0,0.0",
            "2.0,1.0",
            "3.0,0.0"
        });
        var dataView = _loader.LoadData(csvPath, "label");

        // Act
        var (trainSet, testSet) = _loader.SplitData(dataView, testFraction: 0);

        // Assert
        Assert.NotNull(trainSet);
        Assert.NotNull(testSet);
        Assert.Equal(3, GetActualRowCount(trainSet));
        Assert.Equal(3, GetActualRowCount(testSet));
    }

    [Fact]
    public void SplitData_WithInvalidFraction_ThrowsArgumentException()
    {
        // Arrange
        var csvPath = CreateTestCsv(new[]
        {
            "feature,label",
            "1.0,0.0",
            "2.0,1.0"
        });
        var dataView = _loader.LoadData(csvPath, "label");

        // Act & Assert
        Assert.Throws<ArgumentException>(() => _loader.SplitData(dataView, testFraction: 1.5));
    }

    [Fact]
    public void LoadData_WithDateTimeColumn_ExcludesFromFeatures()
    {
        // Arrange - CSV with a datetime column that should be auto-excluded
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,timestamp,label",
            "1.0,2024-01-01 09:00:00,0.0",
            "2.0,2024-01-02 10:30:00,1.0",
            "3.0,2024-01-03 11:45:00,0.0",
            "4.0,2024-01-04 14:00:00,1.0",
            "5.0,2024-01-05 16:15:00,0.0"
        });

        // Act
        var dataView = _loader.LoadData(csvPath, "label", "regression");

        // Assert - datetime column should be excluded (not in schema as feature)
        Assert.NotNull(dataView);
        // The timestamp column should still be in schema but ignored by AutoML
        var columns = dataView.Schema.Select(c => c.Name).ToList();
        Assert.Contains("feature1", columns);
        Assert.Contains("label", columns);
    }

    [Fact]
    public void LoadData_RegressionWithBooleanLabel_InfersAsSingle()
    {
        // When --task regression is specified and label has 0/1 values,
        // InferColumns detects Boolean but regression needs Single, not String.
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,feature2,Label",
            "1.0,2.0,0",
            "3.0,4.0,1",
            "5.0,6.0,0",
            "7.0,8.0,1",
            "9.0,10.0,0"
        });

        // Act - should not throw (previously threw "Schema mismatch...expected Single, got String")
        var dataView = _loader.LoadData(csvPath, "Label", "regression");

        // Assert
        Assert.NotNull(dataView);
        var labelCol = dataView.Schema["Label"];
        // Label should be Single (numeric) for regression, not String or Boolean
        Assert.Equal(typeof(float), labelCol.Type.RawType);
    }

    [Theory]
    [InlineData("ranking")]
    [InlineData("recommendation")]
    [InlineData("forecasting")]
    [InlineData("sentence-similarity")]
    public void LoadData_AnyTaskWithANumericLabel_ReadsAZeroOneLabelAsNumbers(string task)
    {
        // A relevance judged only relevant / not (0 and 1) or an implicit-feedback rating is the common case of these tasks: read as a
        // yes/no column and turned into a string it was refused as "read as text" with "0 of N values are not numbers".
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,feature2,Label",
            "1.0,2.0,0",
            "3.0,4.0,1",
            "5.0,6.0,0",
            "7.0,8.0,1",
            "9.0,10.0,0"
        });

        var dataView = _loader.LoadData(csvPath, "Label", task);

        Assert.Equal(typeof(float), dataView.Schema["Label"].Type.RawType);
    }

    [Fact]
    public void LoadData_MulticlassWithBooleanLabel_InfersAsString()
    {
        // Multiclass should still convert Boolean label to String
        var csvPath = CreateTestCsv(new[]
        {
            "feature1,feature2,Label",
            "1.0,2.0,0",
            "3.0,4.0,1",
            "5.0,6.0,0",
            "7.0,8.0,1",
            "9.0,10.0,0"
        });

        // Act
        var dataView = _loader.LoadData(csvPath, "Label", "multiclass-classification");

        // Assert - label should be String for multiclass (MapValueToKey compatibility)
        Assert.NotNull(dataView);
        var labelCol = dataView.Schema["Label"];
        Assert.Equal(typeof(ReadOnlyMemory<char>), labelCol.Type.RawType);
    }

    private string CreateTestCsv(string[] lines)
    {
        var fileName = $"test_{Guid.NewGuid()}.csv";
        var filePath = Path.Combine(_tempDirectory, fileName);
        File.WriteAllLines(filePath, lines);
        return filePath;
    }

    /// <summary>
    /// Gets actual row count from DataView, handling cases where GetRowCount() returns null.
    /// ML.NET 5.0 may return null more frequently, so we use manual counting as fallback.
    /// </summary>
    private int GetActualRowCount(IDataView dataView)
    {
        var count = dataView.GetRowCount();
        if (count.HasValue)
        {
            return (int)count.Value;
        }

        // Fallback: count manually
        int rowCount = 0;
        using (var cursor = dataView.GetRowCursor(dataView.Schema))
        {
            while (cursor.MoveNext())
            {
                rowCount++;
            }
        }
        return rowCount;
    }

    [Fact]
    public void FlattenMultiLineHeaders_SingleLineHeader_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "single_line.csv");
        File.WriteAllText(csvPath, "A,B,C\n1,2,3\n4,5,6\n");

        var result = CsvDataLoader.FlattenMultiLineHeaders(csvPath);

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void FlattenMultiLineHeaders_AQuoteInsideAColumnName_IsTheNamesAndJoinsNoLines()
    {
        var csvPath = Path.Combine(_tempDirectory, "inch_header.csv");
        File.WriteAllText(csvPath, "Pipe 5\" long,B,C\n1,2,3\n4,5,6\n");

        var result = CsvDataLoader.FlattenMultiLineHeaders(csvPath);

        Assert.Equal(csvPath, result); // the header is the first line, as written
    }

    [Fact]
    public void FlattenMultiLineHeaders_AQuotedNameThatNeverCloses_IsRefused()
    {
        var csvPath = Path.Combine(_tempDirectory, "unclosed_header.csv");
        File.WriteAllText(csvPath, "\"Col A,B,C\n1,2,3\n4,5,6\n");

        var error = Assert.Throws<UnterminatedQuoteException>(() => CsvDataLoader.FlattenMultiLineHeaders(csvPath));

        Assert.Contains("unclosed_header.csv", error.Message, StringComparison.Ordinal);
        Assert.Contains("header row", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void FlattenMultiLineHeaders_MultiLineHeader_ReturnsFlattenedFile()
    {
        var csvPath = Path.Combine(_tempDirectory, "multi_line.csv");
        // Header with newlines inside quoted fields: "Col A", "Col\nB", "Col\nC\nD"
        File.WriteAllText(csvPath, "\"Col A\",\"Col\nB\",\"Col\nC\nD\"\n1,2,3\n4,5,6\n");

        var result = CsvDataLoader.FlattenMultiLineHeaders(csvPath);

        // Should return a different file (temp)
        Assert.NotEqual(csvPath, result);
        Assert.True(File.Exists(result));

        // Read the flattened file
        var lines = File.ReadAllLines(result);
        Assert.True(lines.Length >= 3); // header + 2 data rows

        // Header should be single line with spaces instead of newlines
        Assert.Contains("Col A", lines[0]);
        Assert.Contains("Col B", lines[0]);
        Assert.Contains("Col C D", lines[0]);

        // Data rows should be preserved
        Assert.Equal("1,2,3", lines[1]);
        Assert.Equal("4,5,6", lines[2]);

        // Cleanup
        File.Delete(result);
    }

    [Fact]
    public void FlattenMultiLineHeaders_EmptyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty.csv");
        File.WriteAllText(csvPath, "");

        var result = CsvDataLoader.FlattenMultiLineHeaders(csvPath);

        Assert.Equal(csvPath, result);
    }

    #region FlattenMultiLineQuotedFields

    [Fact]
    public void FlattenMultiLineQuotedFields_NoMultiLine_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "no_multiline.csv");
        File.WriteAllText(csvPath, "Content,Label\n\"normal text\",1\n\"another row\",0\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_EmptyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty_flat.csv");
        File.WriteAllText(csvPath, "");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_MultiLineData_FlattensToSingleLine()
    {
        var csvPath = Path.Combine(_tempDirectory, "multiline_data.csv");
        // RFC 4180 compliant: newline inside quoted field
        File.WriteAllText(csvPath, "Content,Label\n\"line1\nline2\",1\n\"normal\",0\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.NotEqual(csvPath, result);
        Assert.True(File.Exists(result));

        var lines = File.ReadAllLines(result);
        Assert.Equal(3, lines.Length); // header + 2 data rows
        Assert.Equal("Content,Label", lines[0]);
        Assert.Equal("\"line1 line2\",1", lines[1]);
        Assert.Equal("\"normal\",0", lines[2]);

        File.Delete(result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_MultipleNewlinesInField()
    {
        var csvPath = Path.Combine(_tempDirectory, "multi_newlines.csv");
        File.WriteAllText(csvPath, "Content,Label\n\"line1\nline2\nline3\",1\n\"ok\",0\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.NotEqual(csvPath, result);
        var lines = File.ReadAllLines(result);
        Assert.Equal(3, lines.Length);
        Assert.Equal("\"line1 line2 line3\",1", lines[1]);

        File.Delete(result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_EscapedQuotesPreserved()
    {
        var csvPath = Path.Combine(_tempDirectory, "escaped_quotes.csv");
        // Field with escaped quotes ("") and newline
        File.WriteAllText(csvPath, "Content,Label\n\"she said \"\"hello\"\"\nand left\",1\n\"ok\",0\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.NotEqual(csvPath, result);
        var lines = File.ReadAllLines(result);
        Assert.Equal(3, lines.Length);
        // Escaped quotes should be preserved, newline replaced with space
        Assert.Equal("\"she said \"\"hello\"\" and left\",1", lines[1]);

        File.Delete(result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_CommasInsideQuotedField()
    {
        var csvPath = Path.Combine(_tempDirectory, "comma_multiline.csv");
        // Real-world case: log data with commas AND newlines inside quoted field
        File.WriteAllText(csvPath,
            "Content,Label\n" +
            "\"Mar 26 10:15:23 server01 sshd[12345]: Failed password for root\n" +
            "app-18,Data hash table of /run/log/journal, suggesting rotation.\",1\n" +
            "\"normal log entry\",0\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.NotEqual(csvPath, result);
        var lines = File.ReadAllLines(result);
        Assert.Equal(3, lines.Length);
        Assert.Equal("Content,Label", lines[0]);
        // Multiline field flattened, commas preserved inside quotes
        Assert.Contains("Failed password for root", lines[1]);
        Assert.Contains("suggesting rotation.", lines[1]);
        Assert.Equal("\"normal log entry\",0", lines[2]);

        File.Delete(result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_HeaderOnlyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "header_only_flat.csv");
        File.WriteAllText(csvPath, "Content,Label\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.Equal(csvPath, result);
    }

    [Theory]
    [InlineData("12\" pipe,3,1")]                  // a quote inside an unquoted field is part of the text
    [InlineData("say \"hi\" now,3,1")]            // so are balanced ones
    [InlineData("5\",3,1")]                        // and one that ends the field
    [InlineData("a;\"b,3,1")]                      // a delimiter-looking character of another kind in front of it
    public void FlattenMultiLineQuotedFields_AQuoteInsideAnUnquotedField_IsTheTextsAndJoinsNoLines(string row)
    {
        var csvPath = Path.Combine(_tempDirectory, "stray_quote.csv");
        File.WriteAllText(csvPath, "size,x2,y\n1,2,0\n" + row + "\n3,4,0\n4,5,1\n");

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.Equal(csvPath, result); // no line ends inside a quoted field: the file is read as written
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_AQuotedFieldAfterADelimiterOrLeadingSpaceOrBom_StillFlattens()
    {
        var csvPath = Path.Combine(_tempDirectory, "quoted_starts.csv");
        File.WriteAllText(csvPath, "\uFEFF\"a\nb\",x,y\n1,  \"c\nd\",2\n3,4,\"e\nf\"\n", new System.Text.UTF8Encoding(false));

        var result = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.NotEqual(csvPath, result);
        var lines = File.ReadAllLines(result);
        Assert.Equal(3, lines.Length);
        Assert.Contains("a b", lines[0], StringComparison.Ordinal);
        Assert.Contains("c d", lines[1], StringComparison.Ordinal);
        Assert.Contains("e f", lines[2], StringComparison.Ordinal);
        File.Delete(result);
    }

    [Fact]
    public void FlattenMultiLineQuotedFields_AQuotedFieldThatNeverCloses_IsRefused_NamingTheLineAndTheFile()
    {
        var csvPath = Path.Combine(_tempDirectory, "unclosed.csv");
        var lines = new List<string> { "x1,x2,y" };
        lines.AddRange(Enumerable.Range(1, 9).Select(i => $"{i},{i % 5},{i % 2}"));
        lines.Add("\"7,3,1");                          // line 11: opens at the start of a field and never closes
        lines.AddRange(Enumerable.Range(10, 30).Select(i => $"{i},{i % 5},{i % 2}"));
        File.WriteAllLines(csvPath, lines);

        var error = Assert.Throws<UnterminatedQuoteException>(() => CsvDataLoader.FlattenMultiLineQuotedFields(csvPath, reportedAs: "people.xlsx"));

        Assert.Contains("people.xlsx", error.Message, StringComparison.Ordinal);
        Assert.Contains("line 11", error.Message, StringComparison.Ordinal);
        Assert.Contains("30 line(s)", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("unclosed.csv", error.Message, StringComparison.Ordinal); // the user's name, not the copy's
    }

    private static string Describe(Microsoft.ML.IDataView view)
        => string.Join(",", view.Schema.Where(c => !c.IsHidden).Select(c => c.Name + ":" + c.Type));

    private (string Train, string Test) MixedColumnPair()
    {
        // One column of numbers; the one word that spoils it is in the test file only (an in-memory split puts it wherever it falls).
        string Rows(int from, int to, string? word) => string.Join("\n", Enumerable.Range(from, to - from + 1)
            .Select(i => $"{(word is not null && i == from ? word : i.ToString())},{(i * 7) % 13},{((i * 7) % 13 > 6 ? 1 : 0)}"));
        var train = Path.Combine(_tempDirectory, "mixed_train.csv");
        var test = Path.Combine(_tempDirectory, "mixed_test.csv");
        File.WriteAllText(train, "size,x2,y\n" + Rows(1, 32, null) + "\n");
        File.WriteAllText(test, "size,x2,y\n" + Rows(33, 40, "abc") + "\n");
        return (train, test);
    }

    // A binary label written as decimals (a pandas export of a 0/1 column) is inferred as a number, and no binary trainer takes
    // a number: every trainer failed its first trials with "expected Boolean, got Single". It is read as the two spellings it is.
    [Theory]
    [InlineData("0.0", "1.0")]
    [InlineData("1", "2")]
    [InlineData("0.5", "1.5")]
    public void LoadData_ReadsABinaryLabelWrittenAsNumbersAsABooleanColumn(string negative, string positive)
    {
        var path = Path.Combine(_tempDirectory, "numeric_binary.csv");
        File.WriteAllText(path, "x,y\n" + string.Join("\n", Enumerable.Range(0, 40).Select(i => $"{i * 3 % 17},{(i % 3 == 0 ? positive : negative)}")) + "\n");

        var view = _loader.LoadData(path, "y", "binary-classification");

        Assert.IsType<BooleanDataViewType>(view.Schema["y"].Type);
    }

    [Fact]
    public void LoadDataSharingLayout_ReadsTheTestFileWithTheTrainingFilesColumns()
    {
        var (train, test) = MixedColumnPair();
        var loader = new CsvDataLoader(new Microsoft.ML.MLContext(1));

        var trainView = loader.LoadData(train, "y", "binary-classification");
        var testView = loader.LoadDataSharingLayout(test, "y", "binary-classification");

        Assert.Equal(Describe(trainView), Describe(testView));
    }

    [Fact]
    public void LoadData_OnEachFileAlone_DoesNotAgree_WhichIsWhatSharingTheLayoutIsFor()
    {
        // The control: the test above would pass if the two files laid out alike on their own.
        var (train, test) = MixedColumnPair();
        var loader = new CsvDataLoader(new Microsoft.ML.MLContext(1));

        var trainView = loader.LoadData(train, "y", "binary-classification");
        var testView = loader.LoadData(test, "y", "binary-classification");

        Assert.NotEqual(Describe(trainView), Describe(testView));
    }

    [Fact]
    public void LoadDataSharingLayout_OnAFileWithOtherColumns_LaysItOutOnItsOwn()
    {
        var (train, _) = MixedColumnPair();
        var other = Path.Combine(_tempDirectory, "other_columns.csv");
        File.WriteAllText(other, "a,b,y\n1,2,0\n2,3,1\n3,4,0\n4,5,1\n");
        var loader = new CsvDataLoader(new Microsoft.ML.MLContext(1));
        loader.LoadData(train, "y", "binary-classification");

        var view = loader.LoadDataSharingLayout(other, "y", "binary-classification");

        Assert.Contains(view.Schema, c => c.Name == "a" || c.Name == "Features");
        Assert.DoesNotContain(view.Schema, c => c.Name == "size");
    }

    #endregion

    #region IsLikelyIndexColumn

    [Theory]
    [InlineData("", true)]
    [InlineData("  ", true)]
    [InlineData("Unnamed: 0", true)]
    [InlineData("Unnamed: 1", true)]
    [InlineData("unnamed: 0", true)]
    [InlineData("Unnamed", true)]
    [InlineData("Feature1", false)]
    [InlineData("id", false)]
    [InlineData("index", false)]
    [InlineData("Price", false)]
    public void IsLikelyIndexColumn_DetectsCorrectly(string columnName, bool expected)
    {
        Assert.Equal(expected, CsvDataLoader.IsLikelyIndexColumn(columnName));
    }

    #endregion

    #region RemoveIndexColumns

    [Fact]
    public void RemoveIndexColumns_NoIndexColumns_ReturnsOriginalPath()
    {
        var csv = "Feature1,Feature2,Label\n1,2,A\n3,4,B\n";
        var csvPath = Path.Combine(_tempDirectory, "noidx.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveIndexColumns(csvPath);

        Assert.Equal(csvPath, result); // No change
    }

    [Fact]
    public void RemoveIndexColumns_EmptyNameColumn_RemovesIt()
    {
        // Pandas default: ",Feature1,Feature2,Label\n0,1,2,A\n1,3,4,B"
        var csv = ",Feature1,Feature2,Label\n0,1,2,A\n1,3,4,B\n";
        var csvPath = Path.Combine(_tempDirectory, "pandas_idx.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveIndexColumns(csvPath);

        Assert.NotEqual(csvPath, result); // New file created
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Feature2,Label", content);
        Assert.Contains("1,2,A", content);
        Assert.DoesNotContain(",0,", content.Split('\n')[0]); // Index values removed
    }

    [Fact]
    public void RemoveIndexColumns_UnnamedColumn_RemovesIt()
    {
        var csv = "Unnamed: 0,Feature1,Label\n0,1,A\n1,2,B\n";
        var csvPath = Path.Combine(_tempDirectory, "unnamed_idx.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveIndexColumns(csvPath);

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
    }

    [Fact]
    public void RemoveIndexColumns_EmptyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty_idx.csv");
        File.WriteAllText(csvPath, "", System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveIndexColumns(csvPath);

        Assert.Equal(csvPath, result);
    }

    #endregion

    #region ReorderColumnsToSchema

    [Fact]
    public void ReorderColumnsToSchema_FileAlreadyInTheModelsOrder_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "inorder.csv");
        File.WriteAllText(csvPath, "F1,F2,Label\n1,2,A\n", System.Text.Encoding.UTF8);

        Assert.Equal(csvPath, CsvDataLoader.ReorderColumnsToSchema(csvPath, ["F1", "F2", "Label"]));
        // Extra columns anywhere do not move the schema's own relative order.
        File.WriteAllText(csvPath, "F1,Note,F2,Label\n1,x,2,A\n", System.Text.Encoding.UTF8);
        Assert.Equal(csvPath, CsvDataLoader.ReorderColumnsToSchema(csvPath, ["F1", "F2", "Label"]));
    }

    // The loader merges the numeric columns into one feature vector by position: a file with the same columns in
    // another order fed every slot the wrong column and the model answered without a word.
    [Fact]
    public void ReorderColumnsToSchema_FileInAnotherOrder_PutsTheSchemaColumnsFirstInItsOrder_AndKeepsTheRestAfter()
    {
        var csvPath = Path.Combine(_tempDirectory, "reordered.csv");
        File.WriteAllText(csvPath, "Label,Note,F2,F1\nA,x,2,1\nB,\"y, z\",4,3\n", System.Text.Encoding.UTF8);

        var result = CsvDataLoader.ReorderColumnsToSchema(csvPath, ["F1", "F2", "Label"]);

        Assert.NotEqual(csvPath, result);
        var lines = File.ReadAllLines(result);
        Assert.Equal("F1,F2,Label,Note", lines[0].TrimStart('\uFEFF'));
        Assert.Equal("1,2,A,x", lines[1]);
        Assert.Equal("3,4,B,\"y, z\"", lines[2]);
    }

    [Fact]
    public void ReorderColumnsToSchema_FileWithAColumnTheSchemaNamesMissing_ReordersWhatIsThere()
    {
        var csvPath = Path.Combine(_tempDirectory, "partial.csv");
        File.WriteAllText(csvPath, "F2,F1\n2,1\n", System.Text.Encoding.UTF8);

        var result = CsvDataLoader.ReorderColumnsToSchema(csvPath, ["F1", "F2", "Label"]);

        Assert.Equal("F1,F2", File.ReadAllLines(result)[0].TrimStart('\uFEFF'));
    }

    #endregion

    #region RemoveExcludedColumns

    [Fact]
    public void RemoveExcludedColumns_NoExclusions_ReturnsOriginalPath()
    {
        var csv = "F1,F2,Label\n1,2,A\n3,4,B\n";
        var csvPath = Path.Combine(_tempDirectory, "noexcl.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        // Empty exclusion set → no-op, original path.
        var result = CsvDataLoader.RemoveExcludedColumns(csvPath, System.Array.Empty<string>());

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveExcludedColumns_RemovesNamedColumns_KeepsRest()
    {
        // Mirrors training marking DateTime/constant columns as "Exclude": evaluate must drop the
        // same columns so the feature vector width matches the model.
        var csv = "F1,SPC_DATETIME,Const,Label\n1,2024-01-01,9,A\n3,2024-01-02,9,B\n";
        var csvPath = Path.Combine(_tempDirectory, "excl.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveExcludedColumns(csvPath, new[] { "SPC_DATETIME", "Const" });

        Assert.NotEqual(csvPath, result);
        var lines = File.ReadAllLines(result);
        Assert.Equal("F1,Label", lines[0]);
        Assert.Equal("1,A", lines[1]);
        Assert.Equal("3,B", lines[2]);
    }

    [Fact]
    public void RemoveExcludedColumns_MatchIsCaseInsensitive()
    {
        var csv = "F1,DateCol,Label\n1,x,A\n";
        var csvPath = Path.Combine(_tempDirectory, "excl_ci.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveExcludedColumns(csvPath, new[] { "datecol" });

        Assert.NotEqual(csvPath, result);
        Assert.Equal("F1,Label", File.ReadAllLines(result)[0]);
    }

    [Fact]
    public void RemoveExcludedColumns_NamesNotPresent_ReturnsOriginalPath()
    {
        var csv = "F1,F2,Label\n1,2,A\n";
        var csvPath = Path.Combine(_tempDirectory, "excl_absent.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveExcludedColumns(csvPath, new[] { "NotThere" });

        Assert.Equal(csvPath, result);
    }

    #endregion

    #region IsLikelyHeaderless

    [Fact]
    public void IsLikelyHeaderless_AllNumericFirstRow_ReturnsTrue()
    {
        var csv = "1,2,3,4,5\n10.5,20.3,15.2,5.1,8.0\n8.9,12.4,18.7,3.2,6.0\n";
        var csvPath = Path.Combine(_tempDirectory, "headerless.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.True(CsvDataLoader.IsLikelyHeaderless(csvPath));
    }

    [Fact]
    public void IsLikelyHeaderless_TextHeaders_ReturnsFalse()
    {
        var csv = "Feature1,Feature2,Label\n1.0,2.0,0\n3.0,4.0,1\n";
        var csvPath = Path.Combine(_tempDirectory, "with_header.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.False(CsvDataLoader.IsLikelyHeaderless(csvPath));
    }

    [Fact]
    public void IsLikelyHeaderless_MixedFirstRow_ReturnsFalse()
    {
        // Some text + some numbers in first row → likely a header
        var csv = "Name,Age,Score\nAlice,30,95.5\nBob,25,87.3\n";
        var csvPath = Path.Combine(_tempDirectory, "mixed_header.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.False(CsvDataLoader.IsLikelyHeaderless(csvPath));
    }

    [Fact]
    public void IsLikelyHeaderless_EmptyFile_ReturnsFalse()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty_headerless.csv");
        File.WriteAllText(csvPath, "", System.Text.Encoding.UTF8);

        Assert.False(CsvDataLoader.IsLikelyHeaderless(csvPath));
    }

    [Fact]
    public void IsLikelyHeaderless_SingleColumn_ReturnsFalse()
    {
        // Only one column - can't reliably judge
        var csv = "42\n100\n200\n";
        var csvPath = Path.Combine(_tempDirectory, "single_col.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.False(CsvDataLoader.IsLikelyHeaderless(csvPath));
    }

    [Fact]
    public void IsLikelyHeaderless_SequentialIntegers_ReturnsTrue()
    {
        var csv = "0,1,2,3,4\n5,6,7,8,9\n10,11,12,13,14\n";
        var csvPath = Path.Combine(_tempDirectory, "sequential.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.True(CsvDataLoader.IsLikelyHeaderless(csvPath));
    }

    #endregion

    #region Sparse Column Exclusion Tests

    // The exclusion notices below are read from the sink the loader is given, not from a captured
    // Console.Out. The loader stopped writing to the process console (a library owns no output
    // stream), so a capture would read an empty string — and the two DoesNotContain assertions here
    // would then hold no matter what the loader did. Asserting on the injected sink is also what a
    // consumer actually observes.
    [Fact]
    public void LoadData_WithSparseColumns_ExcludesFromFeatures()
    {
        // Arrange: Create CSV with a column that is >90% empty
        var lines = new List<string> { "Feature1,SparseCol,Label" };
        for (int i = 0; i < 100; i++)
        {
            var sparse = i < 5 ? "1.0" : ""; // Only 5% filled
            lines.Add($"{i * 1.5},{sparse},{i % 3}");
        }
        var csvPath = Path.Combine(_tempDirectory, "sparse.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        // Act
        var messages = new List<string>();
        new CsvDataLoader(_mlContext, messages.Add).LoadData(csvPath, "Label");
        var output = string.Join(Environment.NewLine, messages);

        // Assert: SparseCol should be excluded
        Assert.Contains("Sparse column 'SparseCol' excluded", output);
    }

    [Fact]
    public void LoadData_WithNonSparseColumns_DoesNotExclude()
    {
        // Arrange: All columns have data
        var lines = new List<string> { "Feature1,Feature2,Label" };
        for (int i = 0; i < 100; i++)
        {
            lines.Add($"{i * 1.5},{i * 2.5},{i % 3}");
        }
        var csvPath = Path.Combine(_tempDirectory, "dense.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        // Act
        var messages = new List<string>();
        new CsvDataLoader(_mlContext, messages.Add).LoadData(csvPath, "Label");
        var output = string.Join(Environment.NewLine, messages);

        // Assert: No sparse exclusion warnings
        Assert.DoesNotContain("Sparse column", output);
    }

    [Fact]
    public void LoadData_SparseLabel_IsNotExcluded()
    {
        // Arrange: Label column is sparse but should NOT be excluded
        var lines = new List<string> { "Feature1,Label" };
        for (int i = 0; i < 100; i++)
        {
            var label = i < 5 ? "1.0" : ""; // Label is mostly empty
            lines.Add($"{i * 1.5},{label}");
        }
        var csvPath = Path.Combine(_tempDirectory, "sparse_label.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        // Act
        var messages = new List<string>();
        new CsvDataLoader(_mlContext, messages.Add).LoadData(csvPath, "Label");
        var output = string.Join(Environment.NewLine, messages);

        // Assert: Label should NOT be excluded
        Assert.DoesNotContain("Sparse column 'Label' excluded", output);
    }



    #endregion

    #region Flatten in the file's own encoding

    [Fact]
    public void FlattenMultiLineQuotedFields_ACp949File_KeepsItsKoreanInTheUtf8Copy()
    {
        // A header written with a line break in a cell (Alt+Enter in a spreadsheet) is the usual reason a Korean export is flattened;
        // the copy read the file as UTF-8, so every Korean name in it became replacement characters.
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);
        var csvPath = Path.Combine(_tempDirectory, "flatten_cp949.csv");
        File.WriteAllText(csvPath, "번호,\"허용오차\n(상한값)\",결과\n1,0.5,통과\n2,0.7,불량\n", System.Text.Encoding.GetEncoding(949));

        var flattened = CsvDataLoader.FlattenMultiLineQuotedFields(csvPath);

        Assert.NotEqual(csvPath, flattened);
        Assert.Equal("번호,\"허용오차 (상한값)\",결과\n1,0.5,통과\n2,0.7,불량\n".ReplaceLineEndings("\n"),
            File.ReadAllText(flattened, new System.Text.UTF8Encoding(true)).ReplaceLineEndings("\n"));
    }

    [Fact]
    public void FlattenMultiLineHeaders_ACp949File_KeepsItsKoreanInTheUtf8Copy()
    {
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);
        var csvPath = Path.Combine(_tempDirectory, "flatten_header_cp949.csv");
        File.WriteAllText(csvPath, "번호,\"허용오차\n(상한값)\",결과\n1,0.5,통과\n2,0.7,불량\n", System.Text.Encoding.GetEncoding(949));

        var flattened = CsvDataLoader.FlattenMultiLineHeaders(csvPath);

        Assert.NotEqual(csvPath, flattened);
        Assert.Contains("허용오차", File.ReadAllText(flattened, new System.Text.UTF8Encoding(true)), StringComparison.Ordinal);
        Assert.Contains("통과", File.ReadAllText(flattened, new System.Text.UTF8Encoding(true)), StringComparison.Ordinal);
    }

    #endregion

    #region DetectMonotonicColumns

    [Theory]
    [InlineData("")]
    [InlineData("Unnamed: 0")]
    public void DetectMonotonicColumns_AnIndexColumnOfADataframe_IsNotNamed(string indexName)
    {
        // The loader removes it before training, so it is not "read as a feature": the warning named an empty column and advised
        // dropping it.
        var csv = $"{indexName},ID,Feature1,Label\n0,10,0.5,A\n1,20,0.6,B\n2,30,0.7,A\n3,40,0.8,B\n4,50,0.9,A\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_index.csv");
        File.WriteAllText(csvPath, csv);

        var result = CsvDataLoader.DetectMonotonicColumns(csvPath, "Label");

        Assert.Equal(["ID"], result);
    }

    [Fact]
    public void DetectMonotonicColumns_ConsecutiveIntegers_ReturnsColumn()
    {
        var csv = "ID,Feature1,Label\n1,0.5,A\n2,0.6,B\n3,0.7,A\n4,0.8,B\n5,0.9,A\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_consec.csv");
        File.WriteAllText(csvPath, csv);

        var result = CsvDataLoader.DetectMonotonicColumns(csvPath, "Label");
        Assert.Contains("ID", result);
    }

    [Fact]
    public void DetectMonotonicColumns_NonConsecutiveIncreasing_ReturnsColumn()
    {
        var csv = "SeqNo,Feature1,Label\n1001,0.5,A\n1005,0.6,B\n1012,0.7,A\n1020,0.8,B\n1035,0.9,A\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_nonconsec.csv");
        File.WriteAllText(csvPath, csv);

        var result = CsvDataLoader.DetectMonotonicColumns(csvPath, "Label");
        Assert.Contains("SeqNo", result);
    }

    [Fact]
    public void DetectMonotonicColumns_AQuotedFieldWithLineBreaks_IsOneRow()
    {
        // read line by line, the second line of a note is a row whose first field is not an integer
        var csv = "ID,Note,Label\n1,\"a\nb\",A\n2,plain,B\n3,\"c\nd\ne\",A\n4,plain,B\n5,\"f\ng\",A\n6,plain,B\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_multiline.csv");
        File.WriteAllText(csvPath, csv);

        Assert.Contains("ID", CsvDataLoader.DetectMonotonicColumns(csvPath, "Label"));
    }

    [Fact]
    public void DetectMonotonicColumns_NormalFeature_DoesNotReturn()
    {
        var csv = "Temperature,Pressure,Label\n25,100,A\n30,95,B\n22,105,A\n28,98,B\n26,102,A\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_normal.csv");
        File.WriteAllText(csvPath, csv);

        var result = CsvDataLoader.DetectMonotonicColumns(csvPath, "Label");
        Assert.Empty(result);
    }

    [Fact]
    public void DetectMonotonicColumns_LabelColumn_Excluded()
    {
        var csv = "Feature1,Label\n0.5,1\n0.6,2\n0.7,3\n0.8,4\n0.9,5\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_label.csv");
        File.WriteAllText(csvPath, csv);

        var result = CsvDataLoader.DetectMonotonicColumns(csvPath, "Label");
        Assert.DoesNotContain("Label", result);
    }

    [Fact]
    public void DetectMonotonicColumns_TooFewRows_ReturnsEmpty()
    {
        var csv = "ID,Feature1,Label\n1,0.5,A\n2,0.6,B\n";
        var csvPath = Path.Combine(_tempDirectory, "mono_few.csv");
        File.WriteAllText(csvPath, csv);

        var result = CsvDataLoader.DetectMonotonicColumns(csvPath, "Label");
        Assert.Empty(result);
    }

    #endregion

    #region RemoveDateTimeColumns

    [Fact]
    public void RemoveDateTimeColumns_NoDateTimeColumns_ReturnsOriginalPath()
    {
        var csv = "Feature1,Feature2,Label\n1,2,A\n3,4,B\n";
        var csvPath = Path.Combine(_tempDirectory, "nodt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveDateTimeColumns_StrongNameColumn_RemovesWithoutValueCheck()
    {
        // "datetime" is a strong pattern — removed regardless of values
        var csv = "datetime,Feature1,Label\n2024-01-15,1,A\n2024-02-20,2,B\n";
        var csvPath = Path.Combine(_tempDirectory, "strong_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
        Assert.DoesNotContain("datetime", content);
        Assert.DoesNotContain("2024-01-15", content);
    }

    [Fact]
    public void RemoveDateTimeColumns_WeakNameWithDateValues_RemovesColumn()
    {
        var csv = "created_date,Feature1,Label\n2024-01-15,1,A\n2024-02-20,2,B\n2024-03-25,3,C\n";
        var csvPath = Path.Combine(_tempDirectory, "weak_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
    }

    [Fact]
    public void RemoveDateTimeColumns_WeakNameWithNumericValues_KeepsColumn()
    {
        // "Cycle_Time" with numeric values should NOT be removed
        var csv = "Cycle_Time,Feature1,Label\n20.7,1,A\n0.044,2,B\n7.8,3,C\n";
        var csvPath = Path.Combine(_tempDirectory, "weak_numeric.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.Equal(csvPath, result); // No change — numeric values prevent removal
    }

    [Fact]
    public void RemoveDateTimeColumns_LabelColumnIsDateTime_KeepsLabel()
    {
        // Label column should never be removed even if it's DateTime
        var csv = "Feature1,datetime_label\n1,2024-01-15\n2,2024-02-20\n";
        var csvPath = Path.Combine(_tempDirectory, "label_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "datetime_label");

        Assert.Equal(csvPath, result); // Label preserved
    }

    [Fact]
    public void RemoveDateTimeColumns_ValueBasedDetection_RemovesUnnamedDateColumn()
    {
        // Column name doesn't match any pattern, but values are DateTime
        var csv = "col_x,Feature1,Label\n2024-01-15 08:30:00,1,A\n2024-02-20 14:15:00,2,B\n2024-03-25 09:00:00,3,C\n";
        var csvPath = Path.Combine(_tempDirectory, "value_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
    }

    [Fact]
    public void RemoveDateTimeColumns_DtSuffixWithDateValues_RemovesColumn()
    {
        // A _DT-suffixed column with DateTime values should be removed
        var csv = "STD_DT,MFG_DT,Feature1,Label\n2024-01-15,2024-01-15,1,A\n2024-02-20,2024-02-20,2,B\n2024-03-25,2024-03-25,3,C\n";
        var csvPath = Path.Combine(_tempDirectory, "kamp_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
        Assert.DoesNotContain("STD_DT", content);
        Assert.DoesNotContain("MFG_DT", content);
    }

    [Fact]
    public void RemoveDateTimeColumns_EmptyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty_dt.csv");
        File.WriteAllText(csvPath, "", System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveDateTimeColumns_MultipleColumns_RemovesAllDateTime()
    {
        var csv = "timestamp,Feature1,created_date,Label\n2024-01-15 08:00,1,2024-01-15,A\n2024-02-20 09:00,2,2024-02-20,B\n2024-03-25 10:00,3,2024-03-25,C\n";
        var csvPath = Path.Combine(_tempDirectory, "multi_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
        Assert.DoesNotContain("timestamp", content);
        Assert.DoesNotContain("created_date", content);
    }

    [Fact]
    public void RemoveDateTimeColumns_LogsExcludedColumns()
    {
        var csv = "datetime,Feature1,Label\n2024-01-15,1,A\n2024-02-20,2,B\n";
        var csvPath = Path.Combine(_tempDirectory, "log_dt.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var messages = new List<string>();
        CsvDataLoader.RemoveDateTimeColumns(csvPath, "Label", messages.Add);
        var output = string.Join(Environment.NewLine, messages);

        Assert.Contains("DateTime column 'datetime' excluded from features", output);
    }

    #endregion

    #region RemoveConstantColumns

    [Fact]
    public void RemoveConstantColumns_NoConstantColumns_ReturnsOriginalPath()
    {
        var csv = "Feature1,Feature2,Label\n1,2,A\n3,4,B\n5,6,A\n";
        var csvPath = Path.Combine(_tempDirectory, "noconst.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveConstantColumns_ColumnThatVariesOnlyAfterTheFirstRows_IsKept()
    {
        // Rows appended after the original training data (feedback merged in) are where the column
        // varies; a head sample judged it constant and threw that signal away.
        var lines = new List<string> { "x,site,Label" };
        lines.AddRange(Enumerable.Range(0, 500).Select(i => $"{i},A,{(i % 2 == 0 ? "y" : "n")}"));
        lines.Add("500,B,y");
        var csvPath = Path.Combine(_tempDirectory, "late-varying.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        Assert.Equal(csvPath, CsvDataLoader.RemoveConstantColumns(csvPath, "Label"));
    }

    [Fact]
    public void RemoveSparseColumns_ColumnFilledAfterTheFirstRows_IsJudgedOnEveryRow()
    {
        // Empty in the first 300 rows, filled in the next 300: half missing, not sparse.
        var lines = new List<string> { "x,note,Label" };
        lines.AddRange(Enumerable.Range(0, 600).Select(i => $"{i},{(i < 300 ? "" : "v" + i)},y"));
        var csvPath = Path.Combine(_tempDirectory, "late-filled.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        Assert.Equal(csvPath, CsvDataLoader.RemoveSparseColumns(csvPath, "Label"));
    }

    [Fact]
    public void DetermineExcludedColumns_ClaimedColumn_IsNeverExcluded_ByAnyRule()
    {
        // A weight of all 1s is "constant", an ordered date is "DateTime", a mostly-empty group is
        // "sparse" — rules about features. A column claimed for a role is not a feature candidate.
        var lines = new List<string> { "x,w,when,g,Label" };
        lines.AddRange(Enumerable.Range(0, 50).Select(i =>
            $"{i},1,2026-01-{i % 28 + 1:00},{(i == 0 ? "g1" : "")},{(i % 2 == 0 ? "y" : "n")}"));
        var csvPath = Path.Combine(_tempDirectory, "claimed.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        var unclaimed = CsvDataLoader.DetermineExcludedColumns(csvPath, "Label").Select(c => c.Name);
        var claimed = CsvDataLoader.DetermineExcludedColumns(csvPath, "Label", protectedColumns: ["w", "when", "g"]);

        Assert.Superset(new HashSet<string> { "w", "when", "g" }, unclaimed.ToHashSet());
        Assert.Empty(claimed);
    }

    [Fact]
    public void RemoveConstantColumns_SingleConstantColumn_RemovesIt()
    {
        var csv = "Feature1,ConstCol,Label\n1,X,A\n2,X,B\n3,X,A\n";
        var csvPath = Path.Combine(_tempDirectory, "oneconst.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
        Assert.DoesNotContain("ConstCol", content);
    }

    [Fact]
    public void RemoveConstantColumns_MultipleConstantColumns_RemovesAll()
    {
        var csv = "Feature1,Const1,Const2,Label\n1,X,99,A\n2,X,99,B\n3,X,99,A\n";
        var csvPath = Path.Combine(_tempDirectory, "multiconst.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.StartsWith("Feature1,Label", content);
        Assert.DoesNotContain("Const1", content);
        Assert.DoesNotContain("Const2", content);
    }

    [Fact]
    public void RemoveConstantColumns_LabelColumnIsConstant_KeepsLabel()
    {
        // Label column should never be removed even if constant
        var csv = "Feature1,Feature2,Label\n1,2,A\n3,4,A\n5,6,A\n";
        var csvPath = Path.Combine(_tempDirectory, "constlabel.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        // Label is constant but should be kept
        var content = File.ReadAllText(result);
        Assert.Contains("Label", content);
    }

    [Fact]
    public void RemoveConstantColumns_EmptyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty_const.csv");
        File.WriteAllText(csvPath, "", System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveConstantColumns_AllMissing_NotConstant()
    {
        // Column with all empty values has 0 unique values, not 1 — should NOT be removed as constant
        var csv = "Feature1,EmptyCol,Label\n1,,A\n2,,B\n3,,A\n";
        var csvPath = Path.Combine(_tempDirectory, "allempty.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.Equal(csvPath, result); // Empty column has 0 unique values, not treated as constant
    }

    [Fact]
    public void RemoveConstantColumns_OneValueBesideEmptyCells_IsKept()
    {
        // Whether the value is there can be the signal (a test that was run or not), and the search gives such a
        // column a missing-value indicator — which it cannot do for a column removed here.
        var csv = "Feature1,Measured,Label\n1,0,A\n2,,B\n3,0,A\n4,,B\n";
        var csvPath = Path.Combine(_tempDirectory, "onevaluegaps.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.Equal(csvPath, CsvDataLoader.RemoveConstantColumns(csvPath, "Label"));
    }

    [Fact]
    public void RemoveConstantColumns_OneValueAndARowThatEndsBeforeTheColumn_IsKept()
    {
        // A short row leaves the column's cell empty, like a written empty cell.
        var csv = "Label,Feature1,Trailing\nA,1,7\nB,2\nA,3,7\n";
        var csvPath = Path.Combine(_tempDirectory, "shortrow.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        Assert.Equal(csvPath, CsvDataLoader.RemoveConstantColumns(csvPath, "Label"));
    }

    [Fact]
    public void RemoveConstantColumns_OneValueBesideEmptyCells_DoesNotKeepAColumnThatIsTheSameInEveryRow()
    {
        var csv = "Feature1,Measured,Same,Label\n1,0,5,A\n2,,5,B\n3,0,5,A\n";
        var csvPath = Path.Combine(_tempDirectory, "gapsbesideconst.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var header = File.ReadLines(result).First();
        Assert.Equal("Feature1,Measured,Label", header);
    }

    [Fact]
    public void RemoveConstantColumns_ABlankLineIsNotARowOfEmptyCells()
    {
        // A blank line between the rows, and one at the end, leave a constant column constant.
        var csv = "Feature1,Same,Label\n1,5,A\n\n2,5,B\n3,5,A\n\n";
        var csvPath = Path.Combine(_tempDirectory, "blankline.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        Assert.Equal("Feature1,Label", File.ReadLines(result).First());
    }

    [Fact]
    public void RemoveConstantColumns_LogsExcludedColumns()
    {
        var csv = "Feature1,AlwaysZero,Label\n1,0,A\n2,0,B\n3,0,A\n";
        var csvPath = Path.Combine(_tempDirectory, "logconst.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var messages = new List<string>();
        CsvDataLoader.RemoveConstantColumns(csvPath, "Label", messages.Add);
        var output = string.Join(Environment.NewLine, messages);

        Assert.Contains("Constant column 'AlwaysZero' excluded", output);
    }

    [Fact]
    public void RemoveConstantColumns_QuotedValues_DetectsConstant()
    {
        // Quoted values should be compared after quote stripping
        var csv = "Feature1,QuotedConst,Label\n1,\"value\",A\n2,\"value\",B\n3,\"value\",A\n";
        var csvPath = Path.Combine(_tempDirectory, "quotedconst.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.DoesNotContain("QuotedConst", content);
    }

    [Fact]
    public void RemoveConstantColumns_MixedWithSparse_OnlyRemovesConstant()
    {
        // Sparse (empty) column should NOT be removed by constant detection
        // Only truly constant (1 unique non-empty value) columns removed
        var csv = "Feature1,SparseCol,ConstCol,Label\n1,,X,A\n2,,X,B\n3,,X,A\n";
        var csvPath = Path.Combine(_tempDirectory, "mixed.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var content = File.ReadAllText(result);
        Assert.Contains("SparseCol", content); // Sparse kept (0 unique, not 1)
        Assert.DoesNotContain("ConstCol", content); // Constant removed
    }

    [Fact]
    public void RemoveConstantColumns_SingleColumn_ReturnsOriginal()
    {
        // Only one column (label) — nothing to remove
        var csv = "Label\nA\nB\nA\n";
        var csvPath = Path.Combine(_tempDirectory, "singlecol.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    #endregion

    #region RemoveIdentifierColumns

    private string CreateIdentifierCsv(string fileName, int rows, Func<int, string> idValue, string extraHeader = "", Func<int, string>? extraValue = null)
    {
        var lines = new List<string> { $"Id,Feature1{extraHeader},Label" };
        for (int i = 0; i < rows; i++)
        {
            var extra = extraValue is null ? "" : "," + extraValue(i);
            lines.Add($"{idValue(i)},{i % 5}{extra},{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, fileName);
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);
        return csvPath;
    }

    [Fact]
    public void RemoveIdentifierColumns_DistinctTextInEveryRow_RemovesIt()
    {
        var csvPath = CreateIdentifierCsv("id.csv", 30, i => $"C{i:D4}-X");

        var messages = new List<string>();
        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label", null, messages.Add);

        Assert.NotEqual(csvPath, result);
        var header = File.ReadLines(result).First();
        Assert.DoesNotContain("Id", header.Split(','));
        Assert.Contains("Feature1", header.Split(','));
        Assert.Contains("Identifier column 'Id' excluded", string.Join("\n", messages));
    }

    [Fact]
    public void RemoveIdentifierColumns_NumericColumn_IsNeverAnIdentifier()
    {
        // Measurements are routinely distinct per row; ML.NET's own Ignore rule is text-only too.
        var csvPath = CreateIdentifierCsv("numeric.csv", 30, i => (i * 0.37 + 1.1).ToString(System.Globalization.CultureInfo.InvariantCulture));

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_ValuesWithWhitespace_AreFreeText_NotIdentifier()
    {
        var csvPath = CreateIdentifierCsv("text.csv", 30, i => $"review number {i} was fine");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_OneDuplicate_DisqualifiesTheColumn()
    {
        // "One row per entity" is the property, not high cardinality: a single repeat means the
        // column is a (very fine-grained) category, and a category is a feature.
        var csvPath = CreateIdentifierCsv("dup.csv", 30, i => i == 29 ? "C0000-X" : $"C{i:D4}-X");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_MissingValue_DisqualifiesTheColumn()
    {
        var csvPath = CreateIdentifierCsv("missing.csv", 30, i => i == 3 ? "" : $"C{i:D4}-X");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_BelowMinimumRows_DoesNotRun()
    {
        // With a handful of rows every categorical column is all-distinct; the rule has no evidence.
        var csvPath = CreateIdentifierCsv("tiny.csv", CsvDataLoader.IdentifierDetectionMinimumRows - 1, i => $"C{i:D4}-X");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_DistinctLabel_KeepsLabel()
    {
        // A regression-like text label that happens to be distinct per row is still the label.
        var lines = new List<string> { "Feature1,Label" };
        for (int i = 0; i < 30; i++)
            lines.Add($"{i % 5},L{i:D3}");
        var csvPath = Path.Combine(_tempDirectory, "label.csv");
        File.WriteAllLines(csvPath, lines, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_ProtectedColumn_IsKept()
    {
        var csvPath = CreateIdentifierCsv("protected.csv", 30, i => $"U{i:D3}");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label", new[] { "id" });

        Assert.Equal(csvPath, result); // case-insensitive, like every column match in this loader
    }

    [Fact]
    public void RemoveIdentifierColumns_ReadsTheWholeFile_NotASample()
    {
        // 300 distinct values followed by a repeat: a 200-row sample would call this an identifier.
        var csvPath = CreateIdentifierCsv("late_dup.csv", 301, i => i == 300 ? "C0000-X" : $"C{i:D4}-X");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveIdentifierColumns_QuotedValuesWithCommas_SurviveRewrite()
    {
        // The rewrite re-quotes fields that need it, the same way the other Remove* steps do.
        var csvPath = CreateIdentifierCsv("quoted.csv", 30, i => $"C{i:D4}-X", ",Note", i => "\"a, b\"");

        var result = CsvDataLoader.RemoveIdentifierColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var second = File.ReadLines(result).Skip(1).First();
        Assert.Contains("\"a, b\"", second);
    }

    #endregion

    #region RemoveSparseColumns

    [Fact]
    public void RemoveSparseColumns_NoSparseColumns_ReturnsOriginalPath()
    {
        var csv = "Feature1,Feature2,Label\n1,2,A\n3,4,B\n5,6,A\n";
        var csvPath = Path.Combine(_tempDirectory, "nosparse.csv");
        File.WriteAllText(csvPath, csv, System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveSparseColumns_ColumnOver90PercentMissing_RemovesIt()
    {
        // Feature2 has >90% missing (10 out of 10 rows)
        var lines = new List<string> { "Feature1,Feature2,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},,{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "sparse_column.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var resultLines = File.ReadAllLines(result);
        Assert.Equal("Feature1,Label", resultLines[0]);
    }

    [Fact]
    public void RemoveSparseColumns_LabelColumnSparse_KeepsLabel()
    {
        // Label column has >90% missing, but should not be removed
        var lines = new List<string> { "Feature1,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},");
        }
        var csvPath = Path.Combine(_tempDirectory, "sparse_label.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.Equal(csvPath, result); // Nothing removed since label is protected
    }

    [Fact]
    public void RemoveSparseColumns_ExactlyAtThreshold_RemovesColumn()
    {
        // Feature2 has exactly 90% missing (9 out of 10 rows)
        var lines = new List<string> { "Feature1,Feature2,Label" };
        for (int i = 0; i < 10; i++)
        {
            var feat2 = i == 0 ? "value" : "";
            lines.Add($"{i},{feat2},{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "sparse_threshold.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var resultLines = File.ReadAllLines(result);
        Assert.Equal("Feature1,Label", resultLines[0]);
    }

    [Fact]
    public void RemoveSparseColumns_BelowThreshold_KeepsColumn()
    {
        // Feature2 has 80% missing (8 out of 10 rows) — below 90% threshold
        var lines = new List<string> { "Feature1,Feature2,Label" };
        for (int i = 0; i < 10; i++)
        {
            var feat2 = i < 2 ? "value" : "";
            lines.Add($"{i},{feat2},{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "not_sparse.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveSparseColumns_MultipleSparseColumns_RemovesAll()
    {
        var lines = new List<string> { "Feature1,Sparse1,Sparse2,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},,,{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "multi_sparse.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.NotEqual(csvPath, result);
        var resultLines = File.ReadAllLines(result);
        Assert.Equal("Feature1,Label", resultLines[0]);
    }

    [Fact]
    public void RemoveSparseColumns_EmptyFile_ReturnsOriginalPath()
    {
        var csvPath = Path.Combine(_tempDirectory, "empty_sparse.csv");
        File.WriteAllText(csvPath, "", System.Text.Encoding.UTF8);

        var result = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");

        Assert.Equal(csvPath, result);
    }

    [Fact]
    public void RemoveSparseColumns_LogsExcludedColumns()
    {
        var lines = new List<string> { "Feature1,SparseCol,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},,{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "sparse_log.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        var messages = new List<string>();
        CsvDataLoader.RemoveSparseColumns(csvPath, "Label", log: messages.Add);
        var output = string.Join(Environment.NewLine, messages);

        Assert.Contains("Sparse column 'SparseCol' excluded", output);
    }

    #endregion

    #region Column Exclusion Pipeline Integration

    [Fact]
    public void ExclusionPipeline_SparseAndConstant_BothRemoved()
    {
        // SparseCol: 100% missing, ConstCol: all same value
        var lines = new List<string> { "Feature1,SparseCol,ConstCol,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},,42,{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "pipeline_both.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        // Apply in training order
        var path = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");
        path = CsvDataLoader.RemoveConstantColumns(path, "Label");

        var resultLines = File.ReadAllLines(path);
        Assert.Equal("Feature1,Label", resultLines[0]);
        Assert.Equal(11, resultLines.Length); // header + 10 data
    }

    [Fact]
    public void ExclusionPipeline_AllMissing_IsSparseNotConstant()
    {
        // A column that is 100% empty is sparse (not constant since 0 unique values)
        var lines = new List<string> { "Feature1,EmptyCol,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},,{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath = Path.Combine(_tempDirectory, "pipeline_empty.csv");
        File.WriteAllText(csvPath, string.Join("\n", lines), System.Text.Encoding.UTF8);

        // RemoveSparseColumns should catch it (100% missing > 90%)
        var sparseResult = CsvDataLoader.RemoveSparseColumns(csvPath, "Label");
        Assert.NotEqual(csvPath, sparseResult);

        // RemoveConstantColumns should NOT catch it (0 unique values != 1)
        var constResult = CsvDataLoader.RemoveConstantColumns(csvPath, "Label");
        Assert.Equal(csvPath, constResult);
    }

    [Fact]
    public void ExclusionPipeline_OrderIndependent_SameResult()
    {
        // Both sparse and constant columns present — order should not matter for final result
        var lines = new List<string> { "Feature1,SparseCol,ConstCol,Label" };
        for (int i = 0; i < 10; i++)
        {
            lines.Add($"{i},,99,{(i % 2 == 0 ? "A" : "B")}");
        }
        var csvPath1 = Path.Combine(_tempDirectory, "pipeline_order1.csv");
        var csvPath2 = Path.Combine(_tempDirectory, "pipeline_order2.csv");
        var content = string.Join("\n", lines);
        File.WriteAllText(csvPath1, content, System.Text.Encoding.UTF8);
        File.WriteAllText(csvPath2, content, System.Text.Encoding.UTF8);

        // Order 1: sparse → constant
        var result1 = CsvDataLoader.RemoveSparseColumns(csvPath1, "Label");
        result1 = CsvDataLoader.RemoveConstantColumns(result1, "Label");

        // Order 2: constant → sparse
        var result2 = CsvDataLoader.RemoveConstantColumns(csvPath2, "Label");
        result2 = CsvDataLoader.RemoveSparseColumns(result2, "Label");

        var lines1 = File.ReadAllLines(result1);
        var lines2 = File.ReadAllLines(result2);

        Assert.Equal(lines1[0], lines2[0]); // Same headers
        Assert.Equal(lines1.Length, lines2.Length);
    }

    #endregion

    private string WriteTempCsv(string fileName, string content)
    {
        var path = Path.Combine(_tempDirectory, fileName);
        File.WriteAllText(path, content, System.Text.Encoding.UTF8);
        return path;
    }

    #region WarnMixedTypeColumns

    [Fact]
    public void WarnMixedTypeColumns_AllNumeric_ReturnsEmpty()
    {
        var lines = new List<string> { "A,B,Label" };
        for (int i = 0; i < 20; i++) lines.Add($"{i},{i * 2},class{i % 3}");
        var csvPath = WriteTempCsv("all_numeric.csv", string.Join("\n", lines));

        var result = CsvDataLoader.WarnMixedTypeColumns(csvPath, "Label");

        Assert.Empty(result);
    }

    [Fact]
    public void WarnMixedTypeColumns_AllText_ReturnsEmpty()
    {
        var lines = new List<string> { "Name,City,Label" };
        for (int i = 0; i < 20; i++) lines.Add($"name{i},city{i},label{i}");
        var csvPath = WriteTempCsv("all_text.csv", string.Join("\n", lines));

        var result = CsvDataLoader.WarnMixedTypeColumns(csvPath, "Label");

        Assert.Empty(result);
    }

    [Fact]
    public void WarnMixedTypeColumns_MostlyNumericWithSomeText_DetectsMixed()
    {
        var lines = new List<string> { "Stock,Price,Label" };
        for (int i = 0; i < 90; i++) lines.Add($"{i * 100},{i * 1.5},A");
        // Add text values to Stock column
        lines.Add("secret,95.0,A");
        lines.Add("N/A,96.0,B");
        lines.Add("hidden,97.0,A");
        var csvPath = WriteTempCsv("mixed.csv", string.Join("\n", lines));

        var result = CsvDataLoader.WarnMixedTypeColumns(csvPath, "Label");

        Assert.Contains("Stock", result);
        Assert.DoesNotContain("Price", result); // Price is 100% numeric
        Assert.DoesNotContain("Label", result); // Label column excluded
    }

    [Fact]
    public void WarnMixedTypeColumns_LabelColumnExcluded()
    {
        var lines = new List<string> { "Feature,Label" };
        for (int i = 0; i < 90; i++) lines.Add($"{i},{i % 5}");
        lines.Add("text,3");
        lines.Add("text2,4");
        var csvPath = WriteTempCsv("label_excluded.csv", string.Join("\n", lines));

        var result = CsvDataLoader.WarnMixedTypeColumns(csvPath, "Label");

        Assert.DoesNotContain("Label", result);
    }

    [Fact]
    public void WarnMixedTypeColumns_TooFewRows_ReturnsEmpty()
    {
        var csvPath = WriteTempCsv("few_rows.csv", "A,B\n1,text\n2,3\n");

        var result = CsvDataLoader.WarnMixedTypeColumns(csvPath, null);

        Assert.Empty(result);
    }

    [Fact]
    public void WarnMixedTypeColumns_EmitsWarningLog()
    {
        var lines = new List<string> { "Amount,Label" };
        for (int i = 0; i < 50; i++) lines.Add($"{i * 100},A");
        lines.Add("closed,B");
        lines.Add("hidden,A");
        var csvPath = WriteTempCsv("warn_log.csv", string.Join("\n", lines));

        var warnings = new List<string>();
        CsvDataLoader.WarnMixedTypeColumns(csvPath, "Label", msg => warnings.Add(msg));

        Assert.Single(warnings);
        Assert.Contains("Amount", warnings[0]);
        Assert.Contains("column_overrides", warnings[0]);
    }

    #endregion
}
