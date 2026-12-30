using MLoop.Core.Data;
using MLoop.Core.Training;

namespace MLoop.Ops.ML;

/// <summary>Cuts a training file down to a row limit, the same way for every caller that trains.</summary>
public static class TrainingSample
{
    /// <summary>
    /// Applies data sampling if the dataset exceeds maxRows.
    /// Uses task-aware default strategy: stratified for classification, the latest rows of a time series, random for others.
    /// Returns the (possibly sampled) data file path.
    /// </summary>
    public static async Task<string> ApplySamplingIfNeededAsync(
        string dataFilePath,
        int maxRows,
        string taskType,
        string? labelColumn,
        string? explicitStrategy,
        int seed,
        string projectRoot)
    {
        // A name that is neither strategy used to fall through to random sampling; no caller gets that now.
        if (SamplingStrategies.Refusal(explicitStrategy) is { } unknownStrategy)
            throw new ArgumentException(unknownStrategy, nameof(explicitStrategy));

        // Remember original directory for output (before any encoding conversion)
        var originalDir = Path.GetDirectoryName(dataFilePath)!;

        // Count rows
        int rowCount = 0;
        using (var reader = new StreamReader(dataFilePath))
        {
            await reader.ReadLineAsync().ConfigureAwait(false); // Skip header
            while (await reader.ReadLineAsync().ConfigureAwait(false) != null)
                rowCount++;
        }

        if (rowCount <= maxRows)
            return dataFilePath;

        // Convert encoding before sampling (CP949/EUC-KR → UTF-8)
        // FilePrepper reads as UTF-8, so non-UTF-8 files must be converted first
        var (convertedPath, detection) = EncodingDetector.ConvertToUtf8WithBom(dataFilePath);
        if (convertedPath != dataFilePath)
        {
            Notices.Narrate($"Encoding converted: {detection.Encoding.EncodingName} → UTF-8");
            dataFilePath = convertedPath;
        }

        // Determine sampling strategy
        var strategy = SamplingStrategies.Normalize(explicitStrategy);
        // Rows drawn from a series leave holes in it, and its model would read across them as if no time had passed: the last
        // rows are the same series, shorter.
        var latest = TrainingRunner.IsTimeSeriesTask(taskType);
        if (latest && strategy is not null)
            throw new ArgumentException($"A time series is cut to its latest rows; a {strategy} sample would leave holes in it. Leave --sampling-strategy out.", nameof(explicitStrategy));
        if (strategy is null)
        {
            // Task-aware default: stratified sampling needs classes it can count in the label
            // column — the same composed question the stratified split asks. The legacy spellings
            // this used to list are folded before they reach here (TaskTypes.Canonical).
            strategy =
                TrainingRunner.IsClassification(taskType) && !DataLoaderFactory.IsDirectoryBased(taskType)
                    ? SamplingStrategies.Stratified
                    : SamplingStrategies.Random;
        }

        // Stratified requires a label column; fall back to random if unavailable
        if (strategy == SamplingStrategies.Stratified && string.IsNullOrEmpty(labelColumn))
            strategy = SamplingStrategies.Random;

        // Use FilePrepper DataPipeline for sampling
        var pipeline = await FilePrepper.Pipeline.DataPipeline.FromCsvAsync(dataFilePath).ConfigureAwait(false);
        var totalRows = pipeline.RowCount;
        var random = new Random(seed);

        FilePrepper.Pipeline.DataPipeline sampled;
        string strategyLabel;

        if (latest)
        {
            int filterIdx = 0;
            sampled = pipeline.FilterRows(_ => filterIdx++ >= totalRows - maxRows);
            strategyLabel = "the latest";
        }
        else if (strategy == SamplingStrategies.Stratified && !string.IsNullOrEmpty(labelColumn))
        {
            // Stratified: proportional sampling per class
            var ratio = (double)maxRows / totalRows;
            var groups = new Dictionary<string, List<int>>();
            int scanIdx = 0;

            pipeline.FilterRows(row =>
            {
                var key = row.GetValueOrDefault(labelColumn, "");
                if (!groups.ContainsKey(key))
                    groups[key] = [];
                groups[key].Add(scanIdx++);
                return true;
            });

            var selected = new HashSet<int>();
            foreach (var group in groups.Values)
            {
                var groupSize = Math.Max(1, (int)(group.Count * ratio));
                foreach (var idx in group.OrderBy(_ => random.NextDouble()).Take(groupSize))
                    selected.Add(idx);
            }

            int filterIdx = 0;
            sampled = pipeline.FilterRows(_ => selected.Contains(filterIdx++));
            strategyLabel = $"stratified by {labelColumn}";
        }
        else
        {
            // Random sampling
            var indices = Enumerable.Range(0, totalRows).ToArray();
            for (int i = totalRows - 1; i > 0 && i >= totalRows - maxRows; i--)
            {
                int j = random.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
            var selected = new HashSet<int>(indices.Skip(Math.Max(0, totalRows - maxRows)));

            int filterIdx = 0;
            sampled = pipeline.FilterRows(_ => selected.Contains(filterIdx++));
            strategyLabel = SamplingStrategies.Random;
        }

        // Write sampled data to original directory (not temp if encoding was converted)
        var sampledPath = Path.Combine(originalDir, "train_sampled.csv");
        await sampled.ToCsvAsync(sampledPath).ConfigureAwait(false);

        Notices.Narrate($"Sampled {rowCount:N0} → {sampled.RowCount:N0} rows ({strategyLabel}{(latest ? "" : $", seed={seed}")})");

        return sampledPath;
    }
}
