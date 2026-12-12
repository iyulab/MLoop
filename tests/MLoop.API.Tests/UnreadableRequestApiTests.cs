using System.Text;
using System.Text.Json;
using AwesomeAssertions;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;

namespace MLoop.API.Tests;

/// <summary>
/// A request the server cannot read is answered as every other refusal is: the right status and one JSON body whose <c>error</c> names
/// what was wrong — in development, where the framework would answer a stack trace, and in production, where it would answer nothing.
/// </summary>
public class UnreadableRequestApiTests : IClassFixture<TestWebApplicationFactory>
{
    private readonly TestWebApplicationFactory _factory;

    public UnreadableRequestApiTests(TestWebApplicationFactory factory) => _factory = factory;

    [Theory]
    [InlineData("POST", "/predict", "application/json", "hello there", 400, "not valid JSON (line 1, position 1)")]
    [InlineData("POST", "/embed", "application/json", "hello there", 400, "not valid JSON (line 1, position 1)")]
    [InlineData("POST", "/train", "application/json", "{\"dataFile\":", 400, "not valid JSON (line 1")]
    [InlineData("POST", "/train", "application/json", "{\"dataFile\":5}", 400, "'dataFile'")]
    [InlineData("POST", "/train", "application/json", "{\"dataFil\":\"x\"}", 400, "Unknown field 'dataFil'")]
    [InlineData("POST", "/evaluate", "application/json", "{\"testDataPat\":\"x\"}", 400, "Unknown field 'testDataPat'")]
    [InlineData("POST", "/rollback", "application/json", "{\"too\":\"x\"}", 400, "It takes: name, to.")]
    [InlineData("POST", "/rollback", "application/json", "{\"to\":\"exp-009\"}", 409, "GET /promotions?name=default")]
    [InlineData("POST", "/train", null, null, 400, "has none")]
    [InlineData("POST", "/predict", "text/plain", "{\"x\":1}", 415, "'Content-Type: application/json'")]
    [InlineData("POST", "/train", "text/plain", "{\"dataFile\":\"x\"}", 415, "'Content-Type: application/json'")]
    [InlineData("POST", "/predict", "multipart/form-data", "abc", 400, "a form it cannot read")]
    [InlineData("POST", "/embed", "multipart/form-data", "abc", 400, "a form it cannot read")]
    [InlineData("GET", "/logs?limit=abc", null, null, 400, "'abc' is not a value 'limit' takes")]
    [InlineData("GET", "/no-such-path", null, null, 404, "/no-such-path")]
    [InlineData("GET", "/predict", null, null, 405, "it takes POST")]
    public async Task IsRefusedWithOneJsonBody_ThatNamesWhatWasWrong(string method, string url, string? contentType, string? body, int status, string says)
    {
        foreach (var environment in new[] { "Development", "Production" })
        {
            using var host = _factory.WithWebHostBuilder(builder =>
            {
                builder.UseEnvironment(environment);
                builder.UseSetting("Jwt:Key", "a-key-for-this-test-of-more-than-32-characters");
            });
            using var request = new HttpRequestMessage(new HttpMethod(method), url);
            if (body is not null)
            {
                request.Content = new StringContent(body, Encoding.UTF8);
                request.Content.Headers.ContentType = new(contentType!);
            }

            var response = await host.CreateClient().SendAsync(request, TestContext.Current.CancellationToken);
            var text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

            ((int)response.StatusCode).Should().Be(status, $"{environment}: {text}");
            response.Content.Headers.ContentType?.MediaType.Should().Be("application/json", environment);
            var error = JsonDocument.Parse(text).RootElement.GetProperty("error").GetString();
            error.Should().Contain(says, environment);
            error.Should().NotContainAny("System.", "BytePositionInLine", "parameter \"", "   at ");
        }
    }

    [Fact]
    public async Task ADamagedRecordOfTheProject_IsNamedAsTheCommandsNameIt()
    {
        using var factory = new TestWebApplicationFactory();
        var client = factory.CreateClient();
        var history = Path.Combine(factory.TestProjectRoot, "models", "damaged", "promotion-history.json");
        Directory.CreateDirectory(Path.GetDirectoryName(history)!);
        await File.WriteAllTextAsync(history, "{\"a\":", TestContext.Current.CancellationToken);

        var response = await client.GetAsync("/promotions?name=damaged", TestContext.Current.CancellationToken);
        var text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

        ((int)response.StatusCode).Should().Be(500, text);
        var error = JsonDocument.Parse(text).RootElement.GetProperty("error").GetString();
        error.Should().Contain("promotion-history.json").And.Contain("is damaged");
        error.Should().NotContain(factory.TestProjectRoot);
    }

    [Fact]
    public async Task AFailureInsideTheServer_IsAnsweredWithoutItsStackTrace()
    {
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { EnvironmentName = "Development" });
        builder.WebHost.UseTestServer();
        await using var app = builder.Build();
        app.UseFailureBodies();
        app.MapGet("/fails", string () => throw new InvalidOperationException("a secret"));
        await app.StartAsync(TestContext.Current.CancellationToken);

        var response = await app.GetTestClient().GetAsync("/fails", TestContext.Current.CancellationToken);
        var text = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

        ((int)response.StatusCode).Should().Be(500);
        JsonDocument.Parse(text).RootElement.GetProperty("error").GetString().Should().Contain("GET /fails");
        text.Should().NotContain("a secret");
    }
}
