using System.Collections.Concurrent;
using System.Security.Cryptography;
using MLoop.Core.Storage;

namespace MLoop.Core.Models;

/// <summary>
/// The SHA-256 of a model file — which model answered, in a form unique beyond the project. An experiment id
/// (<c>exp-001</c>) names a model only inside one project's models folder; a caller that records answers from
/// several projects or machines, as a pretrained encoder's <c>sha256</c> is recorded, needs the content.
/// </summary>
/// <remarks>
/// Remembered per file while its size and last-write time stay the same — the model cache's own test of
/// whether a model changed — so a server answering many requests with one model reads it once. A model of
/// a couple of hundred megabytes takes about a second to hash.
/// </remarks>
public static class ModelFingerprint
{
    private static readonly ConcurrentDictionary<string, (DateTime WrittenUtc, long Length, string Sha256)> Known =
        new(StringComparer.Ordinal);

    /// <summary>
    /// The file whose bytes decide the answers of the model at <paramref name="modelPath"/> (its <c>model.zip</c>), and that file's
    /// SHA-256 — what every answer reports as <c>modelSha256</c> and a promotion records as the slot's fingerprint
    /// (<see cref="Storage.ProductionMetadata.Fingerprint"/>). For most models it is <c>model.zip</c> itself. An image-anomaly model's
    /// <c>model.zip</c> is an empty chain that every such model shares; it is its patch bank (<see cref="ExperimentLayout.PatchBankFileName"/>)
    /// that answers, so the bank is the one hashed — a hash of <c>model.zip</c> would name no model at all.
    /// </summary>
    public static ModelFile Of(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        var bank = MLoop.Core.ImageAnomaly.ImageAnomalyModel.BankPathBeside(modelPath);
        var defining = File.Exists(MLoop.Core.ImageAnomaly.ImageAnomalyModel.PathBeside(modelPath)) && File.Exists(bank)
            ? bank
            : Path.GetFullPath(modelPath);
        return new ModelFile(Path.GetFileName(defining), Sha256(defining));
    }

    /// <summary>The lowercase hex SHA-256 of the file at <paramref name="modelPath"/> — the bytes of that one file, whatever model it is part of.</summary>
    public static string Sha256(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        var file = new FileInfo(Path.GetFullPath(modelPath));
        var (written, length) = (file.LastWriteTimeUtc, file.Length);
        if (Known.TryGetValue(file.FullName, out var known) && known.WrittenUtc == written && known.Length == length)
            return known.Sha256;

        using var stream = file.OpenRead();
        var sha256 = Convert.ToHexStringLower(SHA256.HashData(stream));
        Known[file.FullName] = (written, length, sha256);
        return sha256;
    }
}

/// <summary>A model's defining file, by name beside its <c>model.zip</c>, and that file's lowercase hex SHA-256 (<see cref="ModelFingerprint.Of"/>).</summary>
public sealed record ModelFile(string FileName, string Sha256);
