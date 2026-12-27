using System.Text.Json;
using MLoop.Core.Embedding;

namespace MLoop.API;

/// <summary>
/// Images sent to the server by their contents — base64 in JSON (<c>{"images": ["…", …]}</c>) or files in a multipart
/// form — the way <c>POST /embed</c> and <c>POST /predict</c> both take them. Never a path: a path assumes the client
/// and the server share a disk.
/// </summary>
public static class ImageInputs
{
    /// <summary>The JSON body's property that carries images.</summary>
    public const string Property = "images";

    /// <summary>Images in one request, at most — <see cref="EmbedderPool.MaxImages"/>, one limit for both endpoints.</summary>
    public const int Max = EmbedderPool.MaxImages;

    /// <summary>What a request with no image is told.</summary>
    public const string Expected = "send {\"images\": [\"<base64>\", …]} or image files as multipart form data";

    /// <summary>The request's form.</summary>
    /// <exception cref="UnreadableFormException">The body is not the form its Content-Type header describes.</exception>
    public static async Task<IFormCollection> ReadFormAsync(HttpRequest request, CancellationToken ct)
    {
        try
        {
            return await request.ReadFormAsync(ct);
        }
        catch (Exception ex) when (ex is InvalidDataException or (IOException and not BadHttpRequestException))
        {
            throw new UnreadableFormException(ex);
        }
    }

    /// <summary>A multipart form's files, in order.</summary>
    public static async Task<List<byte[]>> FromFormAsync(IFormCollection form, CancellationToken ct)
    {
        var files = new List<byte[]>(form.Files.Count);
        foreach (var file in form.Files)
        {
            using var buffer = new MemoryStream();
            await file.CopyToAsync(buffer, ct);
            files.Add(buffer.ToArray());
        }
        return files;
    }

    /// <summary>The body's <c>images</c> property; false when the body has none.</summary>
    public static bool TryGetImages(JsonElement body, out JsonElement images) => TryGetField(body, Property, out images);

    /// <summary>A field of the JSON body, its name compared ignoring case as in every request body; false when the body has none.</summary>
    public static bool TryGetField(JsonElement body, string name, out JsonElement value)
    {
        value = default;
        if (body.ValueKind != JsonValueKind.Object)
            return false;
        foreach (var property in body.EnumerateObject())
            if (property.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                value = property.Value;
                return true;
            }
        return false;
    }

    /// <summary>
    /// Why the request is refused when its body - a JSON object or a form beside its files - has a field that is not in <paramref name="known"/>,
    /// or <c>null</c>: a misspelt field is not ignored. <paramref name="inQuery"/> are the names that belong in the address, for the one who
    /// put one in the body.
    /// </summary>
    public static string? UnknownField(HttpRequest request, JsonElement body, string[] known, string[] inQuery)
    {
        IEnumerable<string> sent = request.HasFormContentType
            ? request.Form.Keys
            : body.ValueKind == JsonValueKind.Object ? body.EnumerateObject().Select(p => p.Name) : [];
        if (sent.FirstOrDefault(f => !known.Contains(f, StringComparer.OrdinalIgnoreCase)) is not { } unknown)
            return null;
        return inQuery.FirstOrDefault(q => q.Equals(unknown, StringComparison.OrdinalIgnoreCase)) is { } elsewhere
            ? $"'{elsewhere}' belongs in the address, not in the request body: {request.Path}?{elsewhere}=…"
            : $"Unknown field '{unknown}' in the request body: this endpoint does not take it (a field it does not know is refused, not ignored). "
                + $"It takes: {(known.Length == 0 ? "image files" : string.Join(", ", known))}.";
    }

    /// <summary>The images of a JSON <c>images</c> array of base64 strings, or why they cannot be read.</summary>
    public static (List<byte[]>? Images, string? Error) FromJson(JsonElement images)
    {
        if (images.ValueKind != JsonValueKind.Array)
            return (null, $"\"{Property}\" is not an array of base64 strings.");
        var decoded = new List<byte[]>(images.GetArrayLength());
        var i = 0;
        foreach (var image in images.EnumerateArray())
        {
            try
            {
                decoded.Add(Convert.FromBase64String(image.ValueKind == JsonValueKind.String ? image.GetString()! : "?"));
            }
            catch (FormatException)
            {
                return (null, $"Image {i} is not base64.");
            }
            i++;
        }
        return (decoded, null);
    }

    /// <summary>Why <paramref name="images"/> cannot be taken — none, or more than <see cref="Max"/> (413) — or nothing.</summary>
    public static IResult? Refusal(List<byte[]> images) => images.Count switch
    {
        0 => Results.BadRequest(new ErrorResponse($"No image given: {Expected}.")),
        > Max => Results.Json(new ErrorResponse($"{images.Count} images in one request; at most {Max}."),
            statusCode: StatusCodes.Status413PayloadTooLarge),
        _ => null,
    };
}

/// <summary>A form that cannot be taken apart: no boundary in its Content-Type header, or a body cut short (<see cref="RequestBodyGuard"/> answers it).</summary>
public sealed class UnreadableFormException(Exception cause) : Exception("The form cannot be read.", cause);
