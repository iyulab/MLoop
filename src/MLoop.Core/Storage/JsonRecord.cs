using System.Text.Json;

namespace MLoop.Core.Storage;

/// <summary>Reads a JSON file MLoop wrote, and names the file when it is no longer what was written.</summary>
public static class JsonRecord
{
    /// <summary>What <paramref name="path"/> holds.</summary>
    /// <exception cref="DamagedRecordException">The file is damaged.</exception>
    public static T Read<T>(string path, JsonSerializerOptions options) => Parse<T>(File.ReadAllText(path), path, options);

    /// <inheritdoc cref="Read"/>
    public static async Task<T> ReadAsync<T>(string path, JsonSerializerOptions options, CancellationToken cancellationToken = default)
        => Parse<T>(await File.ReadAllTextAsync(path, cancellationToken).ConfigureAwait(false), path, options);

    private static T Parse<T>(string json, string path, JsonSerializerOptions options)
    {
        T? read = default;
        try
        {
            read = JsonSerializer.Deserialize<T>(json, options);
        }
        catch (JsonException)
        {
            // Said below. The reader's text speaks of .NET types and byte positions, and is shown wherever an inner exception is.
        }
        return read ?? throw new DamagedRecordException(path);
    }
}

/// <summary>A JSON file MLoop wrote no longer holds what was written. The message names it and says what to do.</summary>
public sealed class DamagedRecordException(string path) : JsonException(
    $"The file '{path}' is damaged: it does not hold what MLoop writes there. Restore it from version control or a backup.");
