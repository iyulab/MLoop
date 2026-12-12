using System.Text.Json;
using System.Text.RegularExpressions;

namespace MLoop.API;

/// <summary>
/// A request the server cannot read is the caller's mistake, and the answer says which part, as JSON like every other answer.
/// ASP.NET answers such a request with a bare status and, outside development, no text at all — a caller who wrote
/// <c>modelName</c> where the model is <c>name</c> (a field the request records refuse: they do not ignore what they do not
/// know) saw only that the request failed; in development it answers a page of plain text with a stack trace.
/// <see cref="UseRequestBodyGuard"/> runs next to <see cref="InvalidModelNameGuard"/>, after authentication and
/// authorization, so a caller without a token is refused as before; <see cref="UseRefusalBodies"/> runs around the whole pipeline.
/// </summary>
public static partial class RequestBodyGuard
{
    /// <summary>Makes the framework report an unreadable request to the guard in every environment, not only in development.</summary>
    public static IServiceCollection AddRequestBodyGuard(this IServiceCollection services)
        => services.Configure<RouteHandlerOptions>(options => options.ThrowOnBadRequest = true)
            // A refusal written as a problem document says its reason in `error` too, where every other refusal has it.
            .AddProblemDetails(options => options.CustomizeProblemDetails = context =>
            {
                context.ProblemDetails.Extensions.Remove("traceId");
                if (context.ProblemDetails.Detail is { } detail)
                    context.ProblemDetails.Detail = MLoop.Ops.ErrorText.Plain(detail);
                context.ProblemDetails.Extensions["error"] = context.ProblemDetails.Detail ?? context.ProblemDetails.Title;
            });

    public static IApplicationBuilder UseRequestBodyGuard(this IApplicationBuilder app) => app.Use(async (context, next) =>
    {
        try
        {
            await next();
        }
        catch (BadHttpRequestException ex) when (!context.Response.HasStarted)
        {
            context.Response.Clear();
            context.Response.StatusCode = ex.StatusCode;
            await context.Response.WriteAsJsonAsync(new ErrorResponse(Describe(ex, context.Request)));
        }
        catch (UnreadableFormException) when (!context.Response.HasStarted)
        {
            context.Response.Clear();
            context.Response.StatusCode = StatusCodes.Status400BadRequest;
            await context.Response.WriteAsJsonAsync(new ErrorResponse(
                $"{context.Request.Method} {context.Request.Path} got a form it cannot read: its parts are not separated by the boundary the Content-Type header names. "
                + "Let the HTTP client build the form and set that header, or send JSON with the header 'Content-Type: application/json'."));
        }
    });

    /// <summary>
    /// Gives a refusal that has no body (no such path, a method or content type the endpoint does not take) the body every other
    /// refusal has. An answer that already has one is left as it is.
    /// </summary>
    public static IApplicationBuilder UseRefusalBodies(this IApplicationBuilder app) => app.UseStatusCodePages(async context =>
    {
        var response = context.HttpContext.Response;
        await response.WriteAsJsonAsync(new ErrorResponse(DescribeStatus(response.StatusCode, context.HttpContext.Request, response.Headers.Allow)));
    });

    /// <summary>
    /// A failure of the server's own: logged with its stack trace (by the framework) and answered without it — <c>mloop serve</c> runs in
    /// the development environment unless told otherwise, whose answer to a caller is the whole trace and the request's headers.
    /// A failure MLoop has words for (a damaged record of the project, an mloop.yaml that cannot be read) is said in them, as the commands say it.
    /// </summary>
    public static IApplicationBuilder UseFailureBodies(this IApplicationBuilder app) => app.UseExceptionHandler(failed => failed.Run(
        context => context.Response.WriteAsJsonAsync(new ErrorResponse(
            context.Features.Get<Microsoft.AspNetCore.Diagnostics.IExceptionHandlerFeature>()?.Error is { } error && MLoop.Ops.ErrorText.IsOwn(error)
                ? ProjectRelativeText.In(error.Message, context.RequestServices.GetRequiredService<ProjectRootPath>().Value)!
                : $"The server failed while answering {context.Request.Method} {context.Request.Path}. Its log has the cause."))));

    private static string Describe(BadHttpRequestException ex, HttpRequest request)
    {
        if (ex.InnerException is JsonException json)
            return Describe(json);
        // «Failed to bind parameter "Nullable<int> limit" from "abc".»
        if (UnboundParameter().Match(ex.Message) is { Success: true } unbound)
            return $"'{unbound.Groups["value"].Value}' is not a value '{unbound.Groups["name"].Value}' takes.";
        if (ex.StatusCode != StatusCodes.Status400BadRequest)
            return DescribeStatus(ex.StatusCode, request, allow: null);
        if (ex.Message.Contains("from body", StringComparison.Ordinal))
            return $"{request.Method} {request.Path} takes a JSON request body, and this request has none.";
        return MissingParameter().Match(ex.Message) is { Success: true } missing
            ? $"{request.Method} {request.Path} needs '{missing.Groups["name"].Value}'."
            : "The request could not be read.";
    }

    private static string DescribeStatus(int status, HttpRequest request, string? allow) => status switch
    {
        StatusCodes.Status404NotFound => $"There is no {request.Path} on this server. /swagger lists the endpoints.",
        StatusCodes.Status405MethodNotAllowed => $"{request.Path} does not take {request.Method}{(string.IsNullOrEmpty(allow) ? "" : $", it takes {allow}")}.",
        StatusCodes.Status413PayloadTooLarge => "The request body is larger than this server takes.",
        StatusCodes.Status415UnsupportedMediaType => string.IsNullOrEmpty(request.ContentType)
            ? $"{request.Method} {request.Path} needs the header 'Content-Type: application/json'."
            : $"{request.Method} {request.Path} does not take '{request.ContentType}'. Send JSON with the header 'Content-Type: application/json'.",
        _ => $"The request was refused (HTTP {status})."
    };

    /// <summary>What to tell the caller: the field when the JSON names one the endpoint does not take, else where the body went wrong.</summary>
    public static string Describe(JsonException json)
    {
        if (SyntaxError(json) is { } where)
            return $"The request body is not valid JSON{where}.";
        var field = json.Path?.Split('.', StringSplitOptions.RemoveEmptyEntries).LastOrDefault();
        // System.Text.Json says «could not be mapped to any .NET member» for a property a type that refuses unknown members does not have.
        if (json.Message.Contains("could not be mapped", StringComparison.Ordinal) && !string.IsNullOrEmpty(field))
            return $"Unknown field '{field}' in the request body: this endpoint does not take it (a field it does not know is refused, not ignored).{FieldsOf(json)}";
        return string.IsNullOrEmpty(json.Path) || json.Path == "$"
            ? "The request body is JSON, but not the object this endpoint takes."
            : $"The value of '{json.Path.Replace("$.", "", StringComparison.Ordinal)}' in the request body is not of the kind this endpoint takes.";
    }

    /// <summary>" It takes: name, to." for the request type the serializer names in its message, or nothing when it names none of this server's.</summary>
    private static string FieldsOf(JsonException json)
    {
        if (MemberType().Match(json.Message) is not { Success: true } named
            || typeof(RequestBodyGuard).Assembly.GetType(named.Groups["type"].Value) is not { } type)
            return "";
        var fields = type.GetProperties()
            .Where(p => p.GetMethod is { IsStatic: false } && p.GetCustomAttributes(typeof(System.Text.Json.Serialization.JsonIgnoreAttribute), false).Length == 0)
            .Select(p => p.GetCustomAttributes(typeof(System.Text.Json.Serialization.JsonPropertyNameAttribute), false) is [System.Text.Json.Serialization.JsonPropertyNameAttribute given]
                ? given.Name
                : JsonNamingPolicy.CamelCase.ConvertName(p.Name));
        return $" It takes: {string.Join(", ", fields)}.";
    }

    /// <summary>Where text stops being JSON (" (line 1, position 5)"), or null when it is JSON of another shape.</summary>
    private static string? SyntaxError(JsonException json)
    {
        // The reader's own exception, bare from JsonDocument and inside the serializer's.
        var reader = json.GetType() != typeof(JsonException) ? json : json.InnerException as JsonException;
        return reader is null ? null
            : reader is { LineNumber: { } line, BytePositionInLine: { } position } ? $" (line {line + 1}, position {position + 1})" : "";
    }

    [GeneratedRegex("""^Failed to bind parameter "\S+ (?<name>\w+)" from "(?<value>.*)"\.$""", RegexOptions.Singleline)]
    private static partial Regex UnboundParameter();

    [GeneratedRegex("""^Required parameter "\S+ (?<name>\w+)" was not provided""")]
    private static partial Regex MissingParameter();

    [GeneratedRegex("contained in type '(?<type>[^']+)'")]
    private static partial Regex MemberType();
}
