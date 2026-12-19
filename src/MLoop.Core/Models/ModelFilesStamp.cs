using System.Globalization;
using System.Text;
using MLoop.Core.Storage;

namespace MLoop.Core.Models;

/// <summary>
/// What a kept model (or anything read from its files) is fresh against: the name, the write time and the length of every file that
/// belongs to a model, as they are on disk now. Two stamps are equal only when none of those files was written, added or removed.
/// </summary>
/// <remarks>
/// The model file's own time does not tell two models apart. A copy keeps the times of what it copies, so in a project whose files
/// share one time (checked out or copied as a whole) a promotion puts a model of the same time, and often of the same length, in the
/// place of the previous one. The slot's own record (<see cref="ExperimentLayout.MetadataFileName"/>) is written anew by every
/// promotion and every rollback, so it is part of the stamp.
/// </remarks>
public sealed record ModelFilesStamp
{
    private static readonly string[] Names =
    [
        ExperimentLayout.ModelFileName, ExperimentLayout.MetadataFileName, ExperimentLayout.ConfigFileName, ExperimentLayout.ResidualModelFileName,
        ExperimentLayout.CalibrationFileName, ExperimentLayout.DecisionThresholdFileName, ExperimentLayout.AnomalyScoringFileName,
        ExperimentLayout.ForecastBandFileName, ExperimentLayout.TextEncodersFileName, ExperimentLayout.ImageEncoderFileName,
        ExperimentLayout.ImageAnomalyFileName, ExperimentLayout.PatchBankFileName,
    ];

    private ModelFilesStamp(string files, DateTime newestWriteUtc)
    {
        Files = files;
        NewestWriteUtc = newestWriteUtc;
    }

    /// <summary>The files as they were, one after another; meaningful only compared with another stamp's.</summary>
    public string Files { get; }

    /// <summary>The newest of the files' write times, for a reader.</summary>
    public DateTime NewestWriteUtc { get; }

    /// <summary>The stamp of the model file at <paramref name="modelPath"/> (whatever its name) and of the files beside it that belong to a model.</summary>
    public static ModelFilesStamp Of(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        var model = Path.GetFullPath(modelPath);
        var folder = Path.GetDirectoryName(model) ?? ".";
        var files = new StringBuilder();
        var newest = DateTime.MinValue;
        Add(model);
        foreach (var name in Names)
        {
            var path = Path.Combine(folder, name);
            if (!string.Equals(path, model, StringComparison.Ordinal))
                Add(path);
        }
        // The record a promotion leaves in the slot: the columns the model reads are there.
        foreach (var name in ExperimentLayout.RecordFileNames)
            Add(Path.Combine(folder, ExperimentLayout.ProductionRecordDirectory, name), $"{ExperimentLayout.ProductionRecordDirectory}/{name}");
        return new ModelFilesStamp(files.ToString(), newest);

        void Add(string path, string? shownAs = null)
        {
            var file = new FileInfo(path);
            if (!file.Exists)
                return;
            files.Append(CultureInfo.InvariantCulture, $"{shownAs ?? file.Name}|{file.LastWriteTimeUtc.Ticks}|{file.Length}\n");
            if (file.LastWriteTimeUtc > newest)
                newest = file.LastWriteTimeUtc;
        }
    }
}
