using System.Globalization;
using CsvHelper;
using MLoop.Extensibility;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Data;

/// <summary>
/// High-performance CSV helper implementation using CsvHelper library.
/// Provides simple dictionary-based CSV reading and writing for preprocessing scripts.
/// </summary>
public class CsvHelperImpl : ICsvHelper
{
    /// <summary>
    /// Reads a CSV file and returns the data as a list of dictionaries.
    /// Each dictionary represents a row, with column names as keys.
    /// Automatically detects encoding (including CP949/EUC-KR for Korean files).
    /// </summary>
    public async Task<List<Dictionary<string, string>>> ReadAsync(
        string path,
        System.Text.Encoding? encoding = null,
        CancellationToken cancellationToken = default)
    {
        var records = new List<Dictionary<string, string>>();
        IReadOnlyList<string> headers = [];
        await foreach (var values in ReadRowsAsync(path, h => headers = h, encoding, cancellationToken).ConfigureAwait(false))
        {
            var record = new Dictionary<string, string>(headers.Count);
            for (var i = 0; i < headers.Count; i++)
                record[headers[i]] = values[i];
            records.Add(record);
        }
        return records;
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<string[]> ReadRowsAsync(
        string path,
        Action<IReadOnlyList<string>>? onHeaders = null,
        System.Text.Encoding? encoding = null,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"CSV file not found: {path}");
        }

        // Auto-detect encoding if not explicitly provided
        string readPath = path;
        string? tempFile = null;

        if (encoding == null)
        {
            var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(path);
            readPath = convertedPath;
            if (detection.WasConverted)
            {
                tempFile = convertedPath;
            }
        }

        try
        {
            var targetEncoding = encoding ?? System.Text.Encoding.UTF8;

            using var reader = new StreamReader(readPath, targetEncoding, detectEncodingFromByteOrderMarks: true);
            using var csv = CsvReader.Create(reader, CsvDialect.Reader(trim: true)); // short rows read empty, bad quotes recovered

            await csv.ReadHeaderAsync().ConfigureAwait(false);
            var headers = csv.Headers.Count > 0 ? csv.Headers.ToArray() : throw new InvalidOperationException("The file is empty: it has no header row naming its columns, and no data.");
            onHeaders?.Invoke(headers);

            while (await csv.ReadAsync().ConfigureAwait(false))
            {
                cancellationToken.ThrowIfCancellationRequested();
                var values = new string[headers.Length];
                for (var i = 0; i < headers.Length; i++)
                {
                    // A field is returned as written (trimmed): a number written for people (1,234 · 3,14 · 12%) is not rewritten here -
                    // a reader that cleaned some of them only when a step happened to rewrite the file made the same data train or be
                    // refused by what else it held, turned the decimal comma of 3,14 into 314, and left every file that was not
                    // rewritten (what `predict` and `evaluate` read) unread. FormattedNumbers names them; the file says its numbers plainly.
                    values[i] = csv.GetString(i);
                }
                yield return values;
            }
        }
        finally
        {
            // Clean up temp file if encoding conversion was performed
            if (tempFile != null && File.Exists(tempFile))
            {
                try { File.Delete(tempFile); } catch (IOException) { /* Ignore cleanup errors */ }
            }
        }
    }

    /// <summary>
    /// Writes data to a CSV file.
    /// Column names are taken from the dictionary keys in the first row.
    /// </summary>
    public async Task<string> WriteAsync(
        string path,
        List<Dictionary<string, string>> data,
        System.Text.Encoding? encoding = null,
        CancellationToken cancellationToken = default)
    {
        if (data == null || data.Count == 0)
        {
            throw new ArgumentException("Data cannot be null or empty", nameof(data));
        }

        var targetEncoding = encoding ?? System.Text.Encoding.UTF8;

        // Ensure directory exists
        var directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }

        using var writer = new StreamWriter(path, false, targetEncoding);
        using var csv = CsvWriter.Create(writer, CsvDialect.Writer());

        // Get headers from first record
        var headers = data[0].Keys.ToList();

        // Write header (always included)
        foreach (var header in headers)
        {
            csv.WriteField(header);
        }
        await csv.EndRecordAsync().ConfigureAwait(false);

        // Write records
        foreach (var record in data)
        {
            foreach (var header in headers)
            {
                csv.WriteField(record.TryGetValue(header, out var value) ? value : string.Empty);
            }
            await csv.EndRecordAsync().ConfigureAwait(false);
        }

        // Return absolute path
        return Path.GetFullPath(path);
    }

    /// <summary>
    /// Writes data to CSV file with specified column order.
    /// </summary>
    public async Task<string> WriteAsync(
        string path,
        List<Dictionary<string, string>> data,
        List<string>? columnOrder,
        CancellationToken cancellationToken = default)
    {
        if (data == null || data.Count == 0)
        {
            throw new ArgumentException("Data cannot be null or empty", nameof(data));
        }

        // Use specified column order or get from first record
        var headers = columnOrder ?? data[0].Keys.ToList();
        return await WriteRowsAsync(path, headers,
            data.Select(record => headers.Select(h => record.TryGetValue(h, out var value) ? value : string.Empty).ToArray())
                .ToAsyncEnumerable(),
            cancellationToken).ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<string> WriteRowsAsync(
        string path,
        IReadOnlyList<string> headers,
        IAsyncEnumerable<string[]> rows,
        CancellationToken cancellationToken = default)
    {
        // Ensure directory exists
        var directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }

        using var writer = new StreamWriter(path, false, System.Text.Encoding.UTF8);
        using var csv = CsvWriter.Create(writer, CsvDialect.Writer());

        foreach (var header in headers)
        {
            csv.WriteField(header);
        }
        await csv.EndRecordAsync().ConfigureAwait(false);

        await foreach (var row in rows.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            foreach (var value in row)
            {
                csv.WriteField(value);
            }
            await csv.EndRecordAsync().ConfigureAwait(false);
        }

        return Path.GetFullPath(path);
    }

    /// <summary>
    /// Reads CSV file headers only (first row).
    /// Useful for schema validation without loading entire file.
    /// Automatically detects encoding (including CP949/EUC-KR for Korean files).
    /// </summary>
    public async Task<List<string>> ReadHeadersAsync(
        string path,
        System.Text.Encoding? encoding = null,
        CancellationToken cancellationToken = default)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"CSV file not found: {path}");
        }

        // Auto-detect encoding if not explicitly provided
        string readPath = path;
        string? tempFile = null;

        if (encoding == null)
        {
            var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(path);
            readPath = convertedPath;
            if (detection.WasConverted)
            {
                tempFile = convertedPath;
            }
        }

        try
        {
            var targetEncoding = encoding ?? System.Text.Encoding.UTF8;

            using var reader = new StreamReader(readPath, targetEncoding, detectEncodingFromByteOrderMarks: true);
            using var csv = CsvReader.Create(reader, CsvDialect.Reader(trim: true));

            await csv.ReadHeaderAsync().ConfigureAwait(false);

            return csv.Headers.Count > 0 ? csv.Headers.ToList() : throw new InvalidOperationException("The file is empty: it has no header row naming its columns, and no data.");
        }
        finally
        {
            // Clean up temp file if encoding conversion was performed
            if (tempFile != null && File.Exists(tempFile))
            {
                try { File.Delete(tempFile); } catch (IOException) { /* Ignore cleanup errors */ }
            }
        }
    }
}
