using MLoop.Core.Storage;

namespace MLoop.Core.Tests.Storage;

/// <summary>
/// Pins the canonical experiment-staging layout values. These constants are the single authority
/// shared by MLoop.CLI's ExperimentStore (writer) and MLoop.Ops services (readers); two such drifts were
/// caused by an independent Ops copy drifting to a non-existent "experiments" directory. Locking the
/// values here makes any future drift a failing test rather than a silently broken read path.
/// </summary>
public class ExperimentLayoutTests
{
    [Fact]
    public void CanonicalValues_AreLocked()
    {
        Assert.Equal("models", ExperimentLayout.ModelsDirectory);
        Assert.Equal("staging", ExperimentLayout.StagingDirectory);
        Assert.Equal("production", ExperimentLayout.ProductionDirectory);
        Assert.Equal("model.zip", ExperimentLayout.ModelFileName);
        Assert.Equal("residual-model.zip", ExperimentLayout.ResidualModelFileName);
        Assert.Equal("metadata.json", ExperimentLayout.MetadataFileName);
        Assert.Equal("metrics.json", ExperimentLayout.MetricsFileName);
        Assert.Equal("config.json", ExperimentLayout.ConfigFileName);
        Assert.Equal("experiment-index.json", ExperimentLayout.IndexFileName);
        Assert.Equal("trials.ndjson", ExperimentLayout.TrialsFileName);
        Assert.Equal("leaderboard.json", ExperimentLayout.LeaderboardFileName);
        Assert.Equal("report.md", ExperimentLayout.ReportFileName);
        Assert.Equal("decision-threshold.json", ExperimentLayout.DecisionThresholdFileName);
        Assert.Equal("calibration.json", ExperimentLayout.CalibrationFileName);
        Assert.Equal("series.csv", ExperimentLayout.SeriesFileName);
        Assert.Equal("record", ExperimentLayout.ProductionRecordDirectory);
        Assert.Equal("forecast-band.json", ExperimentLayout.ForecastBandFileName);
    }
}
