using System.Globalization;
using Microsoft.AspNetCore.Http.HttpResults;
using MLoop.Core.Storage;

namespace MLoop.API;

/// <summary>
/// The answer when promotions followed one another so closely that production could not be read as one model: neither the request nor the
/// server is at fault and the same request can be answered a moment later, so it is 503 with <c>Retry-After</c>.
/// </summary>
internal static class ProductionBeingReplaced
{
    public static ProblemHttpResult Answer(HttpResponse response, ProductionKeepsBeingReplacedException refusal)
    {
        response.Headers.RetryAfter = ((int)ProductionKeepsBeingReplacedException.RetryAfter.TotalSeconds).ToString(CultureInfo.InvariantCulture);
        return TypedResults.Problem(title: "Production model is being replaced", detail: refusal.Message, statusCode: StatusCodes.Status503ServiceUnavailable);
    }
}
