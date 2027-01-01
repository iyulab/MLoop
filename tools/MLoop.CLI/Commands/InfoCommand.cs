using System.CommandLine;
using System.Globalization;
using DataLens;
using DataLens.Models;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.ML;
using MLoop.Core.Data;
using MLoop.Core.Prediction;
using MLoop.Core.Storage;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using MLoop.Ops.ML;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop info - Display dataset profiling information
/// </summary>
public static class InfoCommand
{
    public static Command Create()
    {
        var dataFileArg = new Argument<string>("data-file")
        {
            Description = "Path to data file to analyze"
        };

        var labelOption = new Option<string?>("--label", "-l")
        {
            Description = "Label column name (overrides mloop.yaml setting)"
        };

        var nameOption = new Option<string>("--name", "-n")
        {
            Description = "Model name to read label configuration from mloop.yaml",
            DefaultValueFactory = _ => "default"
        };

        var analyzeOption = new Option<bool>("--analyze")
        {
            Description = "Run deep analysis: correlation, feature importance, distribution, anomaly detection"
        };

        var sampleSizeOption = new Option<int>("--sample-size")
        {
            Description = "Maximum rows to sample for deep analysis",
            DefaultValueFactory = _ => 50_000
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit the profiling result as JSON to stdout instead of the human report. " +
                          "Progress and narration go to stderr."
        };

        var command = new Command("info", "Display dataset profiling information");
        command.Arguments.Add(dataFileArg);
        command.Options.Add(labelOption);
        command.Options.Add(nameOption);
        command.Options.Add(analyzeOption);
        command.Options.Add(sampleSizeOption);
        command.Options.Add(jsonOption);
        var recordsOption = DataFileOptions.Records();
        command.Options.Add(recordsOption);

        command.SetAction((parseResult) =>
        {
            var dataFile = parseResult.GetValue(dataFileArg)!;
            var label = parseResult.GetValue(labelOption);
            var modelName = parseResult.GetValue(nameOption)!;
            var analyze = parseResult.GetValue(analyzeOption);
            var sampleSize = parseResult.GetValue(sampleSizeOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteAsync(dataFile, label, modelName, analyze, sampleSize, json, parseResult.GetValue(recordsOption));
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string dataFile, string? labelOption, string modelName,
        bool analyze, int sampleSize, bool jsonOutput = false, string? records = null)
    {
        // In --json mode stdout must be pure JSON, so narration routes to stderr for the
        // duration — and the scope guarantees stdout still carries a document on an exit
        // that skips this command's own emitter.
        using var machineOutput = jsonOutput ? new JsonOutputScope() : null;

        try
        {
            // Initialize components
            var fileSystem = new FileSystemManager();
            var projectDiscovery = new ProjectDiscovery(fileSystem);

            // Find project root (optional for this command)
            string? projectRoot = null;
            try
            {
                projectRoot = projectDiscovery.FindRoot();
            }
            catch
            {
                // Not in a project, that's ok for info command
            }

            // Resolve data file path (a folder named with a trailing separator still has a name)
            dataFile = Path.TrimEndingDirectorySeparator(dataFile);
            var resolvedDataFile = ProjectPaths.Resolve(dataFile, projectRoot);

            // A folder of data files is one table, profiled below like a file; any other folder is
            // described as an image dataset, or named as a folder.
            if (Directory.Exists(resolvedDataFile) && !TabularDataFile.IsTableFolder(resolvedDataFile))
                return DescribeFolder(resolvedDataFile, analyze, jsonOutput);

            if (!TabularDataFile.Exists(resolvedDataFile))
            {
                ErrorConsole.Error(
                    $"File not found: {resolvedDataFile}",
                    projectRoot != null ? ErrorConsole.PathNotFoundTip(projectRoot) : ErrorConsole.PathNotFoundTipCwd());
                EmitJson(resolvedDataFile, null, null, analyze, null, null, null, null, null,
                    [$"File not found: {resolvedDataFile}"], jsonOutput);
                return 1;
            }

            // Determine label column: 1) --label option, 2) mloop.yaml, 3) first column (fallback)
            string? labelColumn = labelOption;
            string? labelSource = labelOption != null ? "--label option" : null;
            MLoopConfig? config = null;

            if (projectRoot != null)
            {
                // Try to load config from mloop.yaml
                var configLoader = new ConfigLoader(fileSystem, projectDiscovery);
                config = await configLoader.LoadUserConfigAsync();
            }

            if (labelColumn == null && config?.Models != null &&
                config.Models.TryGetValue(modelName, out var modelDef))
            {
                if (!string.IsNullOrEmpty(modelDef.Label))
                {
                    labelColumn = modelDef.Label;
                    labelSource = $"mloop.yaml (model: {modelName})";
                }
            }

            ValueLine.Write("[blue]Analyzing:[/] ", Path.GetFileName(resolvedDataFile));
            if (labelSource != null)
            {
                AnsiConsole.MarkupLineInterpolated($"[blue]Label column:[/] [green]{labelColumn}[/] (from {labelSource})");
            }
            AnsiConsole.WriteLine();

            // Get column overrides from config
            Dictionary<string, string>? columnOverrides = null;
            ModelDefinition? modelDefForOverrides = null;
            if (config?.Models != null && config.Models.TryGetValue(modelName, out modelDefForOverrides))
            {
                columnOverrides = modelDefForOverrides.Columns?.ToDictionary(
                    kvp => kvp.Key, kvp => kvp.Value.Type);
            }

            // The columns `features:` leaves out are no features either, the model's selection standing before the project's as in training.
            Func<IReadOnlyList<string>, IReadOnlyList<string>>? leftOut = null;
            if ((modelDefForOverrides?.Features ?? config?.Features) is { } selection && projectRoot != null)
                leftOut = columns => selection.Read(columns, projectRoot,
                    [labelColumn, .. modelDefForOverrides is null ? [] : ModelTrainingConfig.From(modelDefForOverrides, modelName, resolvedDataFile, 0, 0).RoleColumns]).Excluded;

            // Profile the dataset
            return await ProfileDatasetAsync(resolvedDataFile, labelColumn, labelSource, analyze, sampleSize, columnOverrides, jsonOutput, records, leftOut);
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "info");
            return 1;
        }
    }

    /// <summary>
    /// A folder is a dataset only in the image-classification layout (one subfolder of images
    /// per class) — described by the loader's own scan. Any other folder is named as a folder,
    /// not reported missing.
    /// </summary>
    private static int DescribeFolder(string folder, bool analyze, bool jsonOutput)
    {
        var imagesPerClass = ImageDirectoryLoader.CountImagesPerClass(folder);
        if (imagesPerClass.Count == 0)
        {
            var message = $"'{folder}' is a folder with neither data files nor class folders of images. `mloop info` " +
                          "profiles a data file (CSV, TSV, Excel, Parquet, JSON, SVMlight), a folder of such files, " +
                          "or an image-classification folder (one subfolder of images per class).";
            ErrorConsole.Error(Markup.Escape(message));
            EmitJson(folder, null, null, analyze, null, null, null, null, null, [message], jsonOutput);
            return 1;
        }

        var total = imagesPerClass.Values.Sum();
        ValueLine.Write("[blue]Analyzing:[/] ", Path.GetFileName(Path.TrimEndingDirectorySeparator(folder)));
        AnsiConsole.MarkupLine(
            $"Image folder — [green]{total:N0} images[/] in {imagesPerClass.Count} class folder(s); folder name = label " +
            "(the layout [blue]--task image-classification[/] trains on).");
        AnsiConsole.WriteLine();

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Class");
        table.AddColumn(new TableColumn("Images").RightAligned());
        table.AddColumn(new TableColumn("Share").RightAligned());
        foreach (var (label, count) in imagesPerClass)
            table.AddRow(Markup.Escape(label), count.ToString("N0"), $"{count * 100.0 / total:F1}%");
        AnsiConsole.Write(table);

        if (analyze)
            AnsiConsole.MarkupLine("[yellow]Note:[/] --analyze profiles table columns; an image folder has none, so it was skipped.");

        EmitJson(folder, ImageDirectoryLoader.DefaultLabelColumn, "folder names", analyze, null, null,
            imagesPerClass.ToDictionary(), null, null, null, jsonOutput);
        return 0;
    }

    private static async Task<int> ProfileDatasetAsync(
        string dataFile, string? labelColumn, string? labelSource, bool analyze, int sampleSize,
        Dictionary<string, string>? columnOverrides = null, bool jsonOutput = false, string? records = null,
        Func<IReadOnlyList<string>, IReadOnlyList<string>>? leftOut = null)
    {
        var reportedDataFile = dataFile;
        var mlContext = new MLContext(seed: 42);

        // A data file in another format (Parquet, Excel, JSON, TSV) is read as a table from here on.
        dataFile = await ScoringTable.OpenAsync(dataFile, task: null, WarningConsole.WarnText, records);

        // Keep original path for DataLens (which requires .csv extension via CsvBridge)
        var originalDataFile = dataFile;

        // Detect and convert encoding to UTF-8 with BOM for ML.NET compatibility
        var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(dataFile);
        if (detection.WasConverted && detection.EncodingName != "UTF-8")
        {
            AnsiConsole.MarkupLine($"[green]Info:[/] Converted {detection.EncodingName} -> UTF-8");
        }

        // Use converted path for ML.NET operations
        dataFile = convertedPath;

        // Flatten multi-line quoted fields in data rows (RFC 4180 multiline support)
        dataFile = CsvDataLoader.FlattenMultiLineQuotedFields(dataFile, CoreNarration.Sink);

        // Flatten multi-line quoted headers (ML.NET doesn't support them)
        dataFile = CsvDataLoader.FlattenMultiLineHeaders(dataFile, CoreNarration.Sink);

        // Remove unnamed/pandas index columns (matches CsvDataLoader.LoadData behavior)
        var preIndexPath = dataFile;
        dataFile = CsvDataLoader.RemoveIndexColumns(dataFile, CoreNarration.Sink);
        if (dataFile != preIndexPath)
        {
            AnsiConsole.MarkupLine("[green]Info:[/] Removed unnamed index column(s) (pandas artifact)");
        }

        // Size and modification time describe the file the user named; the rows are counted in the
        // table MLoop reads, which may be a converted or flattened copy of it.
        var reportedSize = TabularDataFile.SizeOf(reportedDataFile);
        var reportedWritten = TabularDataFile.LastWriteTimeOf(reportedDataFile);

        int lineCount = 0;
        string? firstLine = null;
        using (var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
        {
            firstLine = reader.ReadLine(); // Read header
            var width = firstLine is null ? 0 : CsvFieldParser.ParseFields(firstLine).Length;
            string? row;
            while ((row = reader.ReadLine()) != null)
            {
                if (TableRows.IsRow(row, width))
                    lineCount++;
            }
        }

        if (string.IsNullOrEmpty(firstLine))
        {
            ErrorConsole.Error("File is empty");
            EmitJson(reportedDataFile, labelColumn, labelSource, analyze, null, null, null, null, null,
                ["File is empty"], jsonOutput);
            return 1;
        }

        // 1. File Information
        InfoPresenter.DisplayFileInfo(
            Path.GetFileName(reportedDataFile), reportedSize, lineCount, reportedWritten);

        var columns = CsvFieldParser.ParseFields(firstLine);
        if (leftOut?.Invoke(columns) is { Count: > 0 } unselected)
        {
            columnOverrides = new Dictionary<string, string>(columnOverrides ?? [], StringComparer.OrdinalIgnoreCase);
            foreach (var column in unselected)
                columnOverrides[column] = "ignore";
        }

        // Determine label for InferColumns
        string inferLabel;
        if (!string.IsNullOrEmpty(labelColumn) && columns.Contains(labelColumn))
        {
            inferLabel = labelColumn;
        }
        else
        {
            if (!string.IsNullOrEmpty(labelColumn) && !columns.Contains(labelColumn))
            {
                WarningConsole.Warn($"Label column '{labelColumn}' not found in file");
            }

            // Heuristic: prefer common label column names (case-insensitive)
            var commonLabelNames = new[] { "label", "target", "class", "category", "y", "output" };
            var matched = columns.FirstOrDefault(c =>
                commonLabelNames.Contains(c, StringComparer.OrdinalIgnoreCase));

            if (matched != null)
            {
                inferLabel = matched;
            }
            else
            {
                // Fall back to last column (ML convention: label is typically the last column)
                inferLabel = columns.Length > 0 ? columns[^1] : "dummy";
            }
        }

        // A file of one column is a series, not a table: the layout is how training splits a file into a label and
        // features, and it refuses a file that does not split. Everything this report says about such a file it reads
        // from the sample.
        ColumnLayout? layout = null;
        try
        {
            layout = ColumnLayoutInference.Infer(mlContext, dataFile, inferLabel);
        }
        catch (ColumnLayoutException) when (columns.Length == 1)
        {
        }

        // A guessed label only lets the inference run; no one named it the label, so no column is
        // reported as one — each keeps the role its type gives it.
        var reportedLabel = inferLabel == labelColumn ? labelColumn : null;

        // What training will drop before featurizing — the one authority, run silently: the table
        // below states it per column.
        var excluded = CsvDataLoader.DetermineExcludedColumns(dataFile, labelColumn, _ => { })
            .DistinctBy(c => c.Name, StringComparer.Ordinal) // a file may have two columns of one name
            .ToDictionary(c => c.Name, c => c.Reason, StringComparer.Ordinal);

        // Which untyped string columns training one-hot encodes rather than featurizes as text — the one authority,
        // asked of the whole file like the exclusions above. A column the user named, typed or training drops is not
        // judged there, so the table keeps reading those from the sample.
        var categories = CategoryReading.Of(
            CategoryColumns.Decide(dataFile, skip: SkippedByTraining(labelColumn, excluded, columnOverrides)),
            SkippedByTraining(labelColumn, excluded, columnOverrides));

        // Sample data lines for text-likeness analysis (reuses TrainingEngine logic)
        var sampleLines = ReadSampleLines(dataFile, 200);

        // 2. Column Information
        InfoPresenter.DisplayColumnInfo(
            columns,
            (colName, colIdx) => InferDisplayType(colName, layout, colIdx, sampleLines, categories),
            (colName, dataType) => GetColumnPurpose(colName, reportedLabel, layout?.Columns ?? [], dataType, excluded, categories),
            columnOverrides);

        foreach (var (column, example) in FormattedNumberColumns(columns, sampleLines, labelColumn, columnOverrides))
            WarningConsole.Warn($"Column '{column}' holds numbers written for people (e.g. {example}) and is read as text: " +
                "training gets its characters, not its size. Write the plain number in the file, or convert it in a preprocessing script.");

        // 3. DataLens Profile (always-on, nullable)
        // DataLens uses its own CSV loading (FilePrepper CsvBridge) which requires .csv extension,
        // so we pass the original file path instead of the ML.NET-converted .tmp path.
        var dataLens = new DataLensAnalyzer();
        ProfileReport? profile = null;

        if (dataLens.IsAvailable)
        {
            // Size gate: skip profiling for files > 200MB (unless --analyze forces deep analysis)
            if (reportedSize <= 200 * 1024 * 1024 || analyze)
            {
                profile = await dataLens.ProfileAsync(originalDataFile);
            }

            if (dataLens.Version != null)
            {
                AnsiConsole.MarkupLine($"[grey]DataLens {dataLens.Version} active[/]");
                AnsiConsole.WriteLine();
            }
        }

        // 4. Calculate column stats from raw CSV
        // The columns the loader reads as numbers are asked, over every row, whether a cell is one — the loader types a
        // column from the start of the file and loads the rest as missing values without a word. A column the user typed
        // or the label is not asked.
        var numericCells = new NonNumericCells(columns.Select(c =>
            !string.Equals(c, labelColumn, StringComparison.OrdinalIgnoreCase)
            && columnOverrides?.ContainsKey(c) != true
            && layout?.FileColumn(c)?.Kind == DataKind.Single).ToArray());
        var (columnStats, labelDistribution) = CalculateColumnStats(dataFile, columns, labelColumn, numericCells: numericCells);

        for (int ci = 0; ci < columns.Length; ci++)
        {
            if (numericCells.Describe(ci, columns[ci]) is { } sentence)
                WarningConsole.Warn(sentence + ". The profile below, read from the text, may call the column text.");
        }

        // Convert to the format InfoPresenter expects
        var statsDict = columnStats.ToDictionary(
            kvp => kvp.Key,
            kvp => (kvp.Value.MissingCount, kvp.Value.UniqueCount));

        // Same per-column classification InfoPresenter.DisplayColumnInfo just rendered, built again
        // here as plain data for --json (the lambdas are pure and cheap per column; keeping the
        // display call's own signature untouched avoids threading a view model through it).
        var columnRows = new List<ColumnInfoRow>();
        for (int ci = 0; ci < columns.Length; ci++)
        {
            var dataType = InferDisplayType(columns[ci], layout, ci, sampleLines, categories);
            var purpose = GetColumnPurpose(columns[ci], reportedLabel, layout?.Columns ?? [], dataType, excluded, categories);
            string? overrideType = columnOverrides != null && columnOverrides.TryGetValue(columns[ci], out var ot)
                ? ot
                : null;
            var stat = columnStats.TryGetValue(columns[ci], out var s) ? s : new ColumnStatInfo(0, 0);
            var (strayCount, strayLine, strayExample) = numericCells.Of(ci);
            columnRows.Add(new ColumnInfoRow(columns[ci], dataType, purpose, overrideType, stat.MissingCount, stat.UniqueCount,
                strayCount > 0 ? strayCount : null, strayCount > 0 ? strayLine : null, strayCount > 0 ? strayExample : null));
        }

        // 5. Display enhanced stats (with profile data if available)
        InfoPresenter.DisplayDataStatistics(columns, statsDict, lineCount, profile);

        // 6. Label distribution
        if (labelDistribution != null && labelDistribution.Count > 0)
        {
            InfoPresenter.DisplayLabelDistribution(labelDistribution, lineCount);
        }

        // 7. Date column warning (uses shared DateTimeDetector for consistent detection)
        for (int ci = 0; ci < columns.Length; ci++)
        {
            if (DateTimeDetector.IsDateTimeColumnName(columns[ci]))
            {
                AnsiConsole.MarkupLineInterpolated($"[yellow]Note:[/] Column '[cyan]{columns[ci]}[/]' appears to be a date/time column. Classification and regression read a date by its parts (year, month, day of the week, hour); other tasks leave it out.");
                AnsiConsole.WriteLine();
                break;
            }
        }

        // 8. Deep analysis (--analyze)
        AnalysisResult? analysisResult = null;
        if (analyze)
        {
            analysisResult = await RunDeepAnalysisAsync(dataLens, originalDataFile, labelColumn, columns);
        }

        EmitJson(
            reportedDataFile, labelColumn, labelSource, analyze,
            new FileInfoRow(Path.GetFileName(reportedDataFile), reportedSize, lineCount, reportedWritten),
            columnRows, labelDistribution, profile, analysisResult, null, jsonOutput);

        return 0;
    }

    private static async Task<AnalysisResult?> RunDeepAnalysisAsync(
        DataLensAnalyzer dataLens, string dataFile, string? labelColumn, IReadOnlyList<string> fileColumns)
    {
        if (!dataLens.IsAvailable)
        {
            WarningConsole.Warn("--analyze requires DataLens library. Skipping deep analysis.");
            AnsiConsole.MarkupLine("[grey]  Install DataLens NuGet package to enable.[/]");
            AnsiConsole.WriteLine();
            return null;
        }

        AnsiConsole.Write(new Rule("[blue]Deep Analysis (DataLens)[/]").LeftJustified());
        AnsiConsole.WriteLine();

        var options = DataLensAnalyzer.Only(o =>
        {
            o.IncludeDescriptive = true;
            o.IncludeCorrelation = true;
            o.IncludeDistribution = true;
            o.IncludeOutliers = true;
            o.IncludeFeatures = !string.IsNullOrEmpty(labelColumn);
            o.TargetColumn = labelColumn;
        });

        var result = await dataLens.AnalyzeAsync(dataFile, options);
        if (result == null)
        {
            AnsiConsole.MarkupLine("[yellow]Deep analysis returned no results.[/]");
            AnsiConsole.WriteLine();
            return null;
        }

        // a. Descriptive Statistics (quartiles, skewness, kurtosis)
        if (result.Descriptive?.Columns is { Count: > 0 })
        {
            InfoPresenter.DisplayDescriptiveStatistics(result.Descriptive);
        }

        // b. Correlation
        if (result.Correlation != null)
        {
            InfoPresenter.DisplayCorrelation(result.Correlation);
        }

        // c. Feature Importance
        if (result.Features?.Importance != null)
        {
            InfoPresenter.DisplayFeatureImportance(result.Features, labelColumn, fileColumns);
        }

        // d. Distribution
        if (result.Distribution?.Columns is { Count: > 0 })
        {
            InfoPresenter.DisplayDistributions(result.Distribution);
        }

        // e. Outlier detection
        if (result.Outliers != null)
        {
            InfoPresenter.DisplayOutlierSummary(result.Outliers);
        }

        return result;
    }

    /// <summary>
    /// Plain semantic classification of a column's role (Label / Ignored / Text Feature / ...).
    /// Display-only coloring is applied by <see cref="InfoPresenter"/>, not here, so this value is
    /// also what the <c>--json</c> payload reports for each column.
    /// </summary>
    /// <param name="excluded">Columns training drops before featurizing, with the reason — the
    /// decision of <see cref="CsvDataLoader.DetermineExcludedColumns"/>, so the report names what
    /// training will do instead of calling a dropped column a feature.</param>
    /// <param name="categories">Which string columns training one-hot encodes
    /// (<see cref="CategoryColumns.Decide"/>) — the decision that says "Categorical Feature" or "Text Feature"
    /// for a string column, instead of ML.NET's own inference, which reads some two-value columns as text.</param>
    internal static string GetColumnPurpose(
        string columnName, string? label, IReadOnlyList<ColumnLayoutColumn> layout, string dataType,
        IReadOnlyDictionary<string, string>? excluded = null, CategoryReading? categories = null)
    {
        var inferred = PurposeOf(layout, columnName);
        if (label == columnName)
            return "Label";
        if (excluded is not null && excluded.TryGetValue(columnName, out var reason))
            return $"Excluded ({reason})";
        if (inferred == ColumnLayoutPurpose.Ignore)
            return "Ignored";

        // A string column training judged: what it will do with it is the answer.
        if (categories?.IsCategory(columnName) is { } category && dataType is "Text" or "Text/Categorical")
            return category ? "Categorical Feature" : "Text Feature";

        // Use dataType (which incorporates text-likeness reclassification) over raw ML.NET inference
        if (dataType == "Text")
            return "Text Feature";
        switch (inferred)
        {
            case ColumnLayoutPurpose.Categorical:
                return "Categorical Feature";
            case ColumnLayoutPurpose.Numeric:
                return "Numeric Feature";
            case ColumnLayoutPurpose.Text:
                return "Text Feature";
        }

        return dataType switch
        {
            "Numeric" or "Integer" => "Numeric Feature",
            "Boolean" => "Numeric Feature",
            _ => "Feature"
        };
    }

    // A loaded column of the layout carries the name of the file column only when it covers that one
    // column alone; a folded vector (Features) is found by the file column's index instead.
    private static ColumnLayoutPurpose? PurposeOf(IReadOnlyList<ColumnLayoutColumn> layout, string columnName) =>
        layout.FirstOrDefault(c => c.Name == columnName)?.Purpose;

    // The layout's column at the file's column index (the layout has one per column of the same file); by name only past its end.
    private static ColumnLayoutFileColumn? FileColumnAt(ColumnLayout? layout, int csvColumnIndex, string columnName) =>
        layout is null ? null
        : csvColumnIndex >= 0 && csvColumnIndex < layout.FileColumns.Count ? layout.FileColumns[csvColumnIndex]
        : layout.FileColumn(columnName);

    private static string InferDisplayType(
        string columnName, ColumnLayout? layout, int csvColumnIndex, string[] sampleLines, CategoryReading? categories = null)
    {
        var inferred = PurposeOf(layout?.Columns ?? [], columnName);
        // A string column training judged is a category or it is text, whatever ML.NET's inference — which
        // leaves out the column it guessed to be the label — made of it.
        if (categories?.IsCategory(columnName) is { } category && layout is not null && IsStringColumn(layout, csvColumnIndex, columnName))
            return category ? "Text/Categorical" : "Text";

        // A feature column, folded into a vector or loaded alone: what the layout read it as. Found by its place in the file, not by
        // its name - two columns whose names differ only in the white space around them both answer to one name.
        var fileColumn = FileColumnAt(layout, csvColumnIndex, columnName);
        if (fileColumn is { Purpose: ColumnLayoutPurpose.Numeric })
            return fileColumn.Kind == DataKind.Boolean ? "Boolean" : "Numeric";
        if (inferred is null && fileColumn is { } folded && folded.Purpose != ColumnLayoutPurpose.Label)
            return folded.Kind == DataKind.Boolean ? "Boolean" : folded.Kind.ToString();

        if (inferred == ColumnLayoutPurpose.Categorical)
        {
            // Apply text-likeness check: reclassify categorical columns that look like text
            var uniqueValues = new HashSet<string>();
            foreach (var line in sampleLines)
            {
                var fields = CsvFieldParser.ParseFields(line);
                if (csvColumnIndex < fields.Length)
                {
                    var value = fields[csvColumnIndex].Trim();
                    if (!string.IsNullOrEmpty(value))
                        uniqueValues.Add(value);
                }
            }
            if (TrainingEngine.LooksLikeText(csvColumnIndex, sampleLines, uniqueValues.Count))
                return "Text";
            return "Text/Categorical";
        }
        if (inferred == ColumnLayoutPurpose.Numeric)
            return "Numeric";
        if (inferred == ColumnLayoutPurpose.Text)
            return "Text";

        // A column folded into a vector, or the label: its type from the loader column covering it
        foreach (var col in layout?.Options.Columns ?? [])
        {
            bool matched = false;

            if (col.Name == columnName)
            {
                matched = true;
            }
            else if (col.Source != null)
            {
                foreach (var range in col.Source)
                {
                    if (csvColumnIndex >= range.Min && csvColumnIndex <= (range.Max ?? range.Min))
                    {
                        matched = true;
                        break;
                    }
                }
            }

            if (matched)
            {
                return col.DataKind switch
                {
                    DataKind.Single or DataKind.Double => "Numeric",
                    DataKind.Int32 or DataKind.Int64 or DataKind.UInt32 or DataKind.UInt64 => "Integer",
                    DataKind.String => "Text",
                    DataKind.Boolean => "Boolean",
                    _ => col.DataKind.ToString()
                };
            }
        }

        return layout is null ? ReadFromSample(csvColumnIndex, sampleLines) : "Unknown";
    }

    // A column no layout covers is numeric when every value in the sample is a number, text otherwise.
    private static string ReadFromSample(int csvColumnIndex, string[] sampleLines)
    {
        var values = sampleLines
            .Select(line => CsvFieldParser.ParseFields(line))
            .Where(fields => csvColumnIndex < fields.Length && !string.IsNullOrWhiteSpace(fields[csvColumnIndex]))
            .Select(fields => fields[csvColumnIndex].Trim())
            .ToList();
        return values.Count > 0 && values.All(v => double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
            ? "Numeric" : "Text";
    }

    /// <summary>The columns <see cref="CategoryColumns.Decide"/> does not judge: the label the user named, what training
    /// drops, and what the user typed — the same set training passes.</summary>
    private static IReadOnlyList<string> SkippedByTraining(
        string? label, IReadOnlyDictionary<string, string> excluded, IReadOnlyDictionary<string, string>? overrides) =>
        new[] { label }.Where(l => !string.IsNullOrEmpty(l)).Select(l => l!)
            .Concat(excluded.Keys)
            .Concat(overrides?.Keys ?? Enumerable.Empty<string>())
            .ToList();

    /// <summary>Whether the loader reads this file column as a string — the only kind a category decision is about.</summary>
    private static bool IsStringColumn(ColumnLayout layout, int csvColumnIndex, string columnName)
    {
        foreach (var col in layout.Options.Columns)
        {
            var covers = col.Name == columnName
                || col.Source?.Any(r => csvColumnIndex >= r.Min && csvColumnIndex <= (r.Max ?? r.Min)) == true;
            if (covers)
                return col.DataKind == DataKind.String;
        }

        return PurposeOf(layout.Columns, columnName) is ColumnLayoutPurpose.Categorical or ColumnLayoutPurpose.Text;
    }

    /// <summary>
    /// What <see cref="CategoryColumns.Decide"/> said of a file's string columns: the ones it called categories, and
    /// the ones it was told not to judge (they are read the old way, from the sample).
    /// </summary>
    internal sealed class CategoryReading
    {
        private readonly HashSet<string> _categories;
        private readonly HashSet<string> _notJudged;

        private CategoryReading(HashSet<string> categories, HashSet<string> notJudged)
        {
            _categories = categories;
            _notJudged = notJudged;
        }

        internal static CategoryReading Of(IEnumerable<string> categories, IEnumerable<string> notJudged) =>
            new(new HashSet<string>(categories, StringComparer.Ordinal), new HashSet<string>(notJudged, StringComparer.Ordinal));

        /// <summary><see langword="true"/> a category, <see langword="false"/> text, <see langword="null"/> not judged.</summary>
        internal bool? IsCategory(string column) =>
            _categories.Contains(column) ? true : _notJudged.Contains(column) ? null : false;
    }

    /// <summary>
    /// The columns of the file whose sampled values are numbers with a thousands separator, a percent sign or a currency
    /// sign, with a value of each — read as text by the loader, so a model has their characters and not their size. The
    /// label and the columns the user typed are not asked. A column training drops as an identifier is: a price whose
    /// values are all different looks like one, and then the model has neither its size nor the column.
    /// </summary>
    internal static IEnumerable<(string Column, string Example)> FormattedNumberColumns(
        string[] columns, string[] sampleLines, string? labelColumn, IReadOnlyDictionary<string, string>? overrides)
    {
        var rows = sampleLines.Where(line => TableRows.IsRow(line, columns.Length)).Select(CsvFieldParser.ParseFields).ToList();
        for (var i = 0; i < columns.Length; i++)
        {
            var name = columns[i];
            if (string.Equals(name, labelColumn, StringComparison.OrdinalIgnoreCase)
                || overrides?.ContainsKey(name) == true)
                continue;
            if (FormattedNumbers.Looks(rows.Select(r => i < r.Length ? r[i] : ""), out var example) && example is not null)
                yield return (name, example);
        }
    }

    private static string[] ReadSampleLines(string dataFile, int maxLines)
    {
        var lines = new List<string>();
        using var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        reader.ReadLine(); // skip header
        string? line;
        while ((line = reader.ReadLine()) != null && lines.Count < maxLines)
        {
            lines.Add(line);
        }
        return lines.ToArray();
    }

    internal record ColumnStatInfo(long MissingCount, int UniqueCount);

    internal static (Dictionary<string, ColumnStatInfo> Stats, Dictionary<string, int>? LabelDistribution)
        CalculateColumnStats(string dataFile, string[] columns, string? labelColumn, int maxUniqueRows = 10000,
            NonNumericCells? numericCells = null)
    {
        var missingCounts = new long[columns.Length];
        var uniqueSets = new HashSet<string>[columns.Length];
        for (int i = 0; i < columns.Length; i++)
            uniqueSets[i] = new HashSet<string>();

        int labelIndex = labelColumn != null ? Array.IndexOf(columns, labelColumn) : -1;
        Dictionary<string, int>? labelDistribution = labelIndex >= 0 ? new Dictionary<string, int>() : null;

        int rowCount = 0;
        long lineNumber = 1;
        using (var reader = new StreamReader(dataFile, System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true))
        {
            reader.ReadLine(); // skip header
            string? line;
            while ((line = reader.ReadLine()) != null)
            {
                lineNumber++;
                if (!TableRows.IsRow(line, columns.Length))
                    continue;
                rowCount++;
                var fields = CsvFieldParser.ParseFields(line);
                numericCells?.Add(fields, lineNumber);
                for (int i = 0; i < Math.Min(fields.Length, columns.Length); i++)
                {
                    if (string.IsNullOrWhiteSpace(fields[i]))
                        missingCounts[i]++;
                    if (rowCount <= maxUniqueRows && !string.IsNullOrWhiteSpace(fields[i]))
                        uniqueSets[i].Add(fields[i]);
                }

                if (labelDistribution != null && labelIndex >= 0 && labelIndex < fields.Length)
                {
                    var value = fields[labelIndex];
                    if (string.IsNullOrWhiteSpace(value)) value = "(empty)";
                    labelDistribution.TryGetValue(value, out var count);
                    labelDistribution[value] = count + 1;
                }
            }
        }

        var result = new Dictionary<string, ColumnStatInfo>();
        for (int i = 0; i < columns.Length; i++)
        {
            result[columns[i]] = new ColumnStatInfo(missingCounts[i], uniqueSets[i].Count);
        }

        return (result, labelDistribution);
    }

    internal record FileInfoRow(string FileName, long SizeBytes, int LineCount, DateTime LastModified);

    /// <param name="NonNumericCount">For a column the loader reads as numbers: how many cells are not numbers (they load as missing).</param>
    /// <param name="FirstNonNumericLine">The file line of the first of them (the header is line 1).</param>
    /// <param name="NonNumericExample">That cell's text.</param>
    internal record ColumnInfoRow(
        string Name, string DataType, string Purpose, string? Override, long MissingCount, int UniqueCount,
        long? NonNumericCount = null, long? FirstNonNumericLine = null, string? NonNumericExample = null);

    private static void EmitJson(
        string dataFile,
        string? labelColumn,
        string? labelSource,
        bool analyze,
        FileInfoRow? fileInfo,
        List<ColumnInfoRow>? columns,
        Dictionary<string, int>? labelDistribution,
        ProfileReport? profile,
        AnalysisResult? analysis,
        List<string>? errors,
        bool jsonOutput)
    {
        if (!jsonOutput)
            return;

        var payload = new
        {
            DataFile = dataFile,
            LabelColumn = labelColumn,
            LabelSource = labelSource,
            Analyze = analyze,
            FileInfo = fileInfo,
            Columns = columns,
            // A label that is a quantity is described, not listed: one entry per distinct value of a continuous label made the answer
            // as long as the file (14,620 entries for a 36,584-row table) and no longer a distribution of anything.
            LabelDistribution = labelDistribution is { Count: > 0 } && InfoPresenter.IsContinuousLabel(labelDistribution) ? null : labelDistribution,
            LabelStatistics = labelDistribution is { Count: > 0 } && InfoPresenter.IsContinuousLabel(labelDistribution)
                ? InfoPresenter.StatisticsOf(labelDistribution) : null,
            Profile = profile,
            Analysis = analysis,
            // The reason where every command's failure has it; `errors` lists all of them.
            Error = errors is { Count: > 0 } ? JsonOutputScope.ReportedError ?? string.Join(" ", errors) : null,
            Errors = errors,
            Warnings = JsonOutputScope.Warnings,
        };
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(payload, new System.Text.Json.JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase,
            DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
            // Descriptive stats (e.g. kurtosis on a near-constant or tiny sample) and DataLens's own
            // profile numerics can legitimately be NaN/Infinity — the default serializer throws
            // rather than emit them. This writes them as the quoted strings "NaN"/"Infinity"/
            // "-Infinity" instead, matching the values themselves being non-numbers.
            NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
            Converters = { new Double2DArrayJsonConverter() }
        }));
    }

    /// <summary>
    /// <c>System.Text.Json</c> has no built-in support for multi-dimensional arrays (thrown as
    /// "Serialization and deserialization of 'System.Double[,]' instances is not supported") —
    /// DataLens's <c>CorrelationReport.Matrix</c> and <c>PcaReport.Loadings</c> are both <see
    /// cref="double"/>[,]. Writes rows as nested JSON arrays; a general fix rather than reshaping
    /// each report type individually, since any future DataLens report field of this shape would
    /// hit the same gap.
    /// </summary>
    internal sealed class Double2DArrayJsonConverter : System.Text.Json.Serialization.JsonConverter<double[,]>
    {
        public override double[,] Read(
            ref System.Text.Json.Utf8JsonReader reader, Type typeToConvert, System.Text.Json.JsonSerializerOptions options)
            => throw new NotSupportedException("info --json output is not deserialized back into this type.");

        public override void Write(System.Text.Json.Utf8JsonWriter writer, double[,] value, System.Text.Json.JsonSerializerOptions options)
        {
            writer.WriteStartArray();
            for (int r = 0; r < value.GetLength(0); r++)
            {
                writer.WriteStartArray();
                for (int c = 0; c < value.GetLength(1); c++)
                    WriteDouble(writer, value[r, c]);
                writer.WriteEndArray();
            }
            writer.WriteEndArray();
        }

        // A zero-variance column makes Pearson correlation 0/0 = NaN, so this is reachable on
        // ordinary data, not just constructed edge cases. Matches the scalar-double path elsewhere
        // in this payload (JsonNumberHandling.AllowNamedFloatingPointLiterals), which writes these
        // as the quoted strings "NaN"/"Infinity"/"-Infinity" — bare, unquoted NaN is not valid JSON.
        private static void WriteDouble(System.Text.Json.Utf8JsonWriter writer, double value)
        {
            if (double.IsNaN(value)) writer.WriteStringValue("NaN");
            else if (double.IsPositiveInfinity(value)) writer.WriteStringValue("Infinity");
            else if (double.IsNegativeInfinity(value)) writer.WriteStringValue("-Infinity");
            else writer.WriteNumberValue(value);
        }
    }
}
