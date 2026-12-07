using MLoop.Core.Embedding;

namespace MLoop.Core.ImageAnomaly;

/// <summary>What an image-anomaly model scored on a labeled folder: which subfolders were normal, which anomalous, and how well it told them apart.</summary>
public sealed record ImageAnomalyFolderResult(IReadOnlyList<string> NormalClasses, IReadOnlyList<string> AnomalyClasses, AnomalyQuality Quality);

/// <summary>
/// An image-anomaly model evaluated on a folder of pictures: one subfolder of normal images (<c>normal</c>, <c>good</c> or
/// <c>ok</c>, or the one named) and one or more of anomalous ones — the one evaluation <c>mloop evaluate</c> and
/// <c>POST /evaluate</c> both run.
/// </summary>
public static class ImageAnomalyFolderEvaluation
{
    /// <summary>The shape a test folder must have, for a refusal to end on.</summary>
    public const string FolderShape =
        "Give a folder with one subfolder of normal images (normal, good or ok) and one or more of anomalous ones.";

    /// <summary>
    /// Scores every picture of <paramref name="folder"/> against the bank beside <paramref name="modelPath"/>.
    /// A folder of the wrong shape, a model that cannot be opened, a picture that cannot be read or a side with no
    /// pictures is a refusal (the result is <c>null</c>), never an exception. <paramref name="warn"/> takes what must be said beside the result
    /// (<see cref="ImageAnomalyScorer.Open"/>); <paramref name="pool"/> is the server's loaded encoders.
    /// </summary>
    public static (ImageAnomalyFolderResult? Result, string? Refusal) Evaluate(string modelPath, string folder, string? normalClass, Action<string> warn, EmbedderPool? pool = null)
    {
        if (!Directory.Exists(folder))
            return (null, $"Test folder not found: {folder}. {FolderShape}");

        var normalNames = normalClass is { Length: > 0 } ? [normalClass.Trim()] : ImageAnomalyEvaluator.NormalFolderNames;
        var classes = Directory.GetDirectories(folder).OrderBy(d => d, StringComparer.Ordinal).ToList();
        var normalDirs = classes.Where(d => normalNames.Contains(Path.GetFileName(d), StringComparer.OrdinalIgnoreCase)).ToList();
        var anomalyDirs = classes.Except(normalDirs).ToList();
        if (normalDirs.Count == 0 || anomalyDirs.Count == 0)
            return (null,
                $"{Path.GetFileName(folder)} has {classes.Count} subfolder(s): {string.Join(", ", classes.Select(Path.GetFileName))}. "
                + $"Evaluation tells normal images from anomalous ones: one subfolder named {string.Join(" / ", normalNames)} (normal) "
                + "and at least one other (anomalous); the normal one can be named.");

        var (scorer, refusal) = ImageAnomalyScorer.Open(modelPath, warn, pool);
        if (scorer is null)
            return (null, refusal);

        try
        {
            var quality = ImageAnomalyEvaluator.Evaluate(ScoreAll(scorer, normalDirs), ScoreAll(scorer, anomalyDirs));
            return (new ImageAnomalyFolderResult(
                [.. normalDirs.Select(d => Path.GetFileName(d))], [.. anomalyDirs.Select(d => Path.GetFileName(d))], quality), null);
        }
        catch (ArgumentException ex)
        {
            return (null, $"{ex.Message} ({Path.GetFileName(folder)})");
        }
        catch (InvalidOperationException ex)
        {
            return (null, ex.Message);
        }
    }

    private static double[] ScoreAll(ImageAnomalyScorer scorer, IEnumerable<string> dirs)
    {
        var files = dirs.SelectMany(ImageAnomalyTrainer.ListImages).ToList();
        try
        {
            return [.. scorer.Score([.. files.Select(File.ReadAllBytes)]).Select(s => s.Score)];
        }
        catch (UnreadableImageException ex)
        {
            throw new InvalidOperationException($"'{files[ex.Index]}' could not be read as an image: {ex.Reason}. {Data.PictureFiles.UnreadableHint}", ex);
        }
    }
}
