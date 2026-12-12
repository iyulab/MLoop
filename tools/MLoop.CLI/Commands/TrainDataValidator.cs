using System.Text;
using FilePrepper.Pipeline;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// Handles data file resolution and label validation for train command.
/// Extracted from TrainCommand to reduce file size and improve separation of concerns.
/// </summary>
internal static class TrainDataValidator
{
    /// <summary>
    /// Validates that the label column exists in the data file.
    /// Throws ArgumentException with helpful message if not found.
    /// </summary>
    public static async Task ValidateLabelColumnAsync(string dataFilePath, string labelColumn, string modelName)
    {
        // Read header with encoding detection
        var (readPath, detection) = EncodingDetector.ConvertToUtf8WithBom(dataFilePath);
        string? headerLine;
        try
        {
            using var reader = new StreamReader(readPath, Encoding.UTF8);
            headerLine = await reader.ReadLineAsync().ConfigureAwait(false);
        }
        finally
        {
            if (readPath != dataFilePath && File.Exists(readPath))
            {
                try { File.Delete(readPath); } catch { /* ignore */ }
            }
        }

        if (string.IsNullOrEmpty(headerLine))
        {
            throw new InvalidOperationException($"Data file is empty: {dataFilePath}");
        }

        var availableColumns = MLoop.Core.Prediction.CsvFieldParser.ParseFields(headerLine);

        if (!availableColumns.Contains(labelColumn))
        {
            // The column list is what makes this failure fixable, so it belongs in the cause rather
            // than in a stdout aside — the exception below has always carried it, and a --json
            // consumer would otherwise get "label not found" with no way to see what was available.
            var columnList = Markup.Escape(string.Join(", ", availableColumns));
            AnsiConsole.WriteLine();
            ErrorConsole.Error(
                $"Label column '[cyan]{labelColumn}[/]' not found in data for model " +
                $"'[cyan]{modelName}[/]'. Available columns: {columnList}",
                $"Update the label in mloop.yaml or use --label option for --name {modelName}");
            AnsiConsole.WriteLine();

            throw new ArgumentException(
                $"Label column '{labelColumn}' not found in data for model '{modelName}'.\n" +
                $"Available columns: {string.Join(", ", availableColumns)}",
                nameof(labelColumn));
        }
    }

    /// <summary>
    /// Resolves the data file path from various sources (explicit path, config, or auto-discovery).
    /// </summary>
    public static Task<string?> ResolveDataFileAsync(
        string? dataFile,
        MLoopConfig userConfig,
        string projectRoot,
        IDatasetDiscovery datasetDiscovery,
        IFileSystemManager fileSystem)
    {
        if (!string.IsNullOrEmpty(dataFile))
        {
            var resolvedPath = ProjectPaths.Resolve(dataFile, projectRoot);

            return TabularDataFile.Exists(resolvedPath)
                ? Task.FromResult<string?>(resolvedPath)
                : Task.FromResult<string?>(null);
        }

        // data.train of mloop.yaml, else datasets/train.csv — the order every default data file follows
        return Task.FromResult(ProjectDataFiles.Resolve(DatasetRole.Train, userConfig, projectRoot, datasetDiscovery).Path);
    }
}
