using MLoop.Core.DeepLearning;

namespace MLoop.Core.DeepLearning.Tests.Handlers;

public class PretrainedWeightsTests
{
    // The shape ML.NET's TorchSharp trainers throw when their weights cannot be fetched
    // (ResourceManagerUtils.GetErrorMessage + the trainer's own suffix), as observed.
    private const string Url = "https://aka.ms/mlnet-resources/models/pretrained_Roberta_encoder.tsm";
    private static readonly Exception DownloadFailure = new InvalidOperationException(
        $"Error downloading resource from '{Url}': DownloadFailed with exception One or more errors occurred. "
        + "(The wait completed due to an abandoned mutex.)\n\nmodel file could not be downloaded!");

    [Fact]
    public void A_failed_download_is_fetched_by_mloop_and_the_fit_runs_again()
    {
        var fits = 0;
        string? fetched = null;

        var result = PretrainedWeights.Guard(() => ++fits == 1 ? throw new AggregateException(DownloadFailure) : 7,
            fetch: (url, file) => fetched = $"{url} -> {file}");

        Assert.Equal(7, result);
        Assert.Equal(2, fits);
        Assert.Equal($"{Url} -> {Path.Combine(Path.GetTempPath(), "mlnet", "pretrained_Roberta_encoder.tsm")}", fetched);
    }

    // The default fetch is a real HTTP download into the folder the trainer reads, through a partial file moved into place.
    [Fact]
    public async Task The_default_fetch_downloads_the_named_file_into_the_trainers_folder()
    {
        var port = FreePort();
        var name = $"mloop-test-weights-{Guid.NewGuid():N}.bin";
        var url = $"http://127.0.0.1:{port}/{name}";
        var bytes = Enumerable.Range(0, 100_000).Select(i => (byte)(i % 251)).ToArray();
        using var listener = new System.Net.HttpListener();
        listener.Prefixes.Add($"http://127.0.0.1:{port}/");
        listener.Start();
        var serving = Task.Run(() =>
        {
            var context = listener.GetContext();
            context.Response.ContentLength64 = bytes.Length;
            context.Response.OutputStream.Write(bytes);
            context.Response.Close();
        });
        var file = Path.Combine(PretrainedWeights.CacheDirectory, name);
        var failure = new InvalidOperationException($"Error downloading resource from '{url}': DownloadFailed with exception ...");
        try
        {
            var fits = 0;
            var result = PretrainedWeights.Guard(() => ++fits == 1 ? throw failure : File.ReadAllBytes(file).Length);

            await serving.WaitAsync(TimeSpan.FromSeconds(30));
            Assert.Equal(bytes.Length, result);
            Assert.Equal(bytes, File.ReadAllBytes(file));
            Assert.False(File.Exists(file + ".part"));
        }
        finally
        {
            File.Delete(file);
        }
    }

    private static int FreePort()
    {
        var socket = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        socket.Start();
        var port = ((System.Net.IPEndPoint)socket.LocalEndpoint).Port;
        socket.Stop();
        return port;
    }

    // When MLoop's own fetch fails too, the user is told what to fetch, where it goes, and why both failed.
    [Fact]
    public void A_failed_download_is_told_with_the_file_the_folder_and_how_to_fetch_it()
    {
        var ex = Assert.Throws<PretrainedWeightsUnavailableException>(() =>
            PretrainedWeights.Guard<int>(() => throw new AggregateException(DownloadFailure),
                fetch: (_, _) => throw new HttpRequestException("Name or service not known")));
        Assert.Contains("MLoop's own download failed too: Name or service not known", ex.Message);

        var cache = Path.Combine(Path.GetTempPath(), "mlnet");
        Assert.Contains(Url, ex.Message);
        Assert.Contains(Path.Combine(cache, "pretrained_Roberta_encoder.tsm"), ex.Message);
        Assert.Contains("curl -L -o", ex.Message);
        Assert.Contains("dotnet/machinelearning#6980", ex.Message);
        Assert.Same(DownloadFailure, ex.InnerException?.InnerException);
    }

    [Fact]
    public void Any_other_failure_passes_through_untouched()
    {
        var other = new InvalidOperationException("Could not find input column 'context'");

        var ex = Assert.Throws<InvalidOperationException>(() => PretrainedWeights.Guard<int>(() => throw other));

        Assert.Same(other, ex);
    }

    [Fact]
    public void A_result_passes_through() => Assert.Equal(7, PretrainedWeights.Guard(() => 7));
}
