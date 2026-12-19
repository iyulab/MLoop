using System.Security.Cryptography;
using MLoop.Core.Models;
using MLoop.Core.Storage;

namespace MLoop.Core.Tests.Models;

public sealed class ModelFingerprintTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mloop_fp_" + Guid.NewGuid().ToString("N"));

    public ModelFingerprintTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Fact]
    public void Sha256_is_the_files_content_hash()
    {
        var path = Path.Combine(_dir, "model.zip");
        File.WriteAllBytes(path, [1, 2, 3]);

        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(new byte[] { 1, 2, 3 })), ModelFingerprint.Sha256(path));
    }

    [Fact]
    public void Sha256_follows_a_model_replaced_in_place()
    {
        // Promotion overwrites production/model.zip; a remembered hash must not outlive the file it was taken of.
        var path = Path.Combine(_dir, "model.zip");
        File.WriteAllBytes(path, [1, 2, 3]);
        var first = ModelFingerprint.Sha256(path);

        File.WriteAllBytes(path, [4, 5, 6, 7]);
        File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(1));

        Assert.NotEqual(first, ModelFingerprint.Sha256(path));
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(new byte[] { 4, 5, 6, 7 })), ModelFingerprint.Sha256(path));
    }

    [Fact]
    public void Sha256_follows_a_promoted_model_of_the_same_length_and_write_time()
    {
        // A copy keeps the time of what it copies, and two models of one shape are often of one length; the slot's record is new.
        var path = Path.Combine(_dir, "model.zip");
        var record = Path.Combine(_dir, "metadata.json");
        var time = new DateTime(2026, 1, 2, 3, 4, 5, DateTimeKind.Utc);
        File.WriteAllBytes(path, [1, 2, 3]);
        File.SetLastWriteTimeUtc(path, time);
        File.WriteAllText(record, "{\"experimentId\":\"exp-001\"}");
        File.SetLastWriteTimeUtc(record, time);
        _ = ModelFingerprint.Sha256(path);

        File.WriteAllBytes(path, [4, 5, 6]);
        File.SetLastWriteTimeUtc(path, time);
        File.WriteAllText(record, "{\"experimentId\":\"exp-002\"}");

        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(new byte[] { 4, 5, 6 })), ModelFingerprint.Sha256(path));
    }

    [Theory]
    [InlineData("calibration.json")]
    [InlineData("decision-threshold.json")]
    [InlineData("anomaly-scoring.json")]
    [InlineData("image-encoder.json")]
    [InlineData("text-encoders.json")]
    [InlineData("patch-bank.bin")]
    [InlineData("residual-model.zip")]
    public void A_models_stamp_changes_when_a_file_of_the_model_is_added_or_removed_whatever_its_time(string name)
    {
        var path = Path.Combine(_dir, "model.zip");
        File.WriteAllBytes(path, [1, 2, 3]);
        var without = ModelFilesStamp.Of(path);

        var beside = Path.Combine(_dir, name);
        File.WriteAllText(beside, "{}");
        File.SetLastWriteTimeUtc(beside, new DateTime(2001, 1, 1, 0, 0, 0, DateTimeKind.Utc));
        var with = ModelFilesStamp.Of(path);
        File.Delete(beside);

        Assert.NotEqual(without, with);
        Assert.Equal(without, ModelFilesStamp.Of(path));

        // the experiment's record a promotion leaves in the slot: the columns the model reads are in it
        var record = Directory.CreateDirectory(Path.Combine(Path.GetDirectoryName(path)!, ExperimentLayout.ProductionRecordDirectory));
        File.WriteAllText(Path.Combine(record.FullName, ExperimentLayout.ConfigFileName), "{}");
        Assert.NotEqual(without, ModelFilesStamp.Of(path));
    }
}
