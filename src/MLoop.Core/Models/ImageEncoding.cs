using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML;
using Microsoft.ML.Data;
using MLoop.Core.Embedding;
using MLoop.Core.Storage;

namespace MLoop.Core.Models;

/// <summary>
/// The picture column an image classifier reads through an image encoder (<see cref="EncoderKind.Image"/>): the column holds
/// picture paths, and the model beside this record is a head trained on the encoder's vectors of those pictures, read from a
/// column beside it (<see cref="VectorColumnOf"/>). It lives beside the model (<see cref="ExperimentLayout.ImageEncoderFileName"/>)
/// and <see cref="ScoringModel.Load(MLContext, string, Action{string}, out DataViewSchema, string?, ScoringLayers, MLoop.Core.Embedding.EmbedderPool?)"/> puts the
/// same encoding in front of the model, so predict, serve and evaluate give it the vectors it was trained on from the picture a
/// row names — and refuse when the installed encoder is not the one it was trained with.
/// </summary>
/// <param name="Column">The column of picture paths.</param>
/// <param name="Encoder">The encoder that made the vectors the head was trained on.</param>
public sealed record ImageEncoding(string Column, EncoderIdentity Encoder)
{
    private static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    /// <summary>The tasks a model of this kind is trained for.</summary>
    public static IReadOnlyList<string> Tasks { get; } = ["image-classification"];

    /// <summary>The column a picture column's vectors are read from: <c>&lt;column&gt;.embedding</c>, as for an encoded text column.</summary>
    public static string VectorColumnOf(string column) => TextEncodings.VectorColumnOf(column);

    /// <summary>The column the head reads this model's vectors from.</summary>
    [JsonIgnore]
    public string VectorColumn => VectorColumnOf(Column);

    /// <summary>The encoding beside <paramref name="modelPath"/>, or <see langword="null"/> when the model reads no picture through an encoder.</summary>
    public static ImageEncoding? ReadBeside(string modelPath)
    {
        var path = PathBeside(modelPath);
        return File.Exists(path) ? JsonRecord.Read<ImageEncoding>(path, Options) : null;
    }

    /// <summary>Writes this encoding beside <paramref name="modelPath"/>.</summary>
    public void WriteBeside(string modelPath) => File.WriteAllText(PathBeside(modelPath), JsonSerializer.Serialize(this, Options));

    /// <summary>Where the encoding beside <paramref name="modelPath"/> lives.</summary>
    public static string PathBeside(string modelPath)
        => Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath)) ?? ".", ExperimentLayout.ImageEncoderFileName);

    /// <summary>
    /// <paramref name="model"/> with the encoding beside <paramref name="modelPath"/> in front of it, when there is one — the encoder
    /// opened from <paramref name="pool"/> (<see cref="EmbedderPool.Shared"/> when not given).
    /// </summary>
    /// <exception cref="EncoderUnavailableException">
    /// The encoder the model was trained with is not installed, is another (other weights, preprocessing or dimension), or cannot
    /// run here — the message says which and what to install.
    /// </exception>
    public static ITransformer ApplyBeside(MLContext mlContext, ITransformer model, string modelPath, EmbedderPool? pool = null)
        => ReadBeside(modelPath) is { } encoding
            ? new TransformerChain<ITransformer>(encoding.Open(mlContext, pool ?? EmbedderPool.Shared), model)
            : model;

    /// <summary>The encoding of this column, from the encoder in <paramref name="pool"/> — checked to be the one recorded.</summary>
    /// <exception cref="EncoderUnavailableException">The encoder is missing, another, or cannot run here.</exception>
    public ImageEncodingLayer Open(MLContext mlContext, EmbedderPool pool)
    {
        ArgumentNullException.ThrowIfNull(pool);
        var (embedder, refusal) = pool.Get(Encoder.Id);
        if (embedder is null)
            throw new EncoderUnavailableException($"This model reads its pictures through image encoder '{Encoder.Id}': {refusal}");
        if (Encoder.DifferenceFrom(EncoderIdentity.Of(embedder.Encoder)) is { } difference)
            throw new EncoderUnavailableException(
                $"This model reads its pictures through image encoder '{Encoder.Id}' with {difference}; it reads only those vectors. " +
                "Install the encoder it was trained with, or retrain.");
        return new ImageEncodingLayer(mlContext, Column, embedder);
    }
}

/// <summary>
/// Adds a picture column's vectors (<c>Vector&lt;Single, dimension&gt;</c>, named <see cref="ImageEncoding.VectorColumnOf"/>) beside it
/// — the step in front of an image classifier trained on an encoder's vectors. A data view is encoded in batches: its pictures
/// are read once and embedded together, then looked up row by row; a row scored alone is embedded alone. Vectors are kept by
/// the picture's content, never its path — a server writes each request's pictures to files, and a path may name another
/// picture the next time. Not saved with a model: it is put in front of one when it is loaded (<see cref="ImageEncoding.ApplyBeside"/>),
/// from the encoder installed then.
/// </summary>
public sealed class ImageEncodingLayer : ITransformer
{
    // Pictures kept at most: a long-running server scoring ever new pictures must not grow without end — past this, a picture
    // is embedded where it is read.
    private const int MaxRemembered = 20_000;

    private readonly string _column;
    private readonly ImageEmbedder _embedder;
    private readonly ConcurrentDictionary<string, float[]> _vectors = new(StringComparer.Ordinal);
    private readonly ITransformer _mapping;

    internal ImageEncodingLayer(MLContext mlContext, string column, ImageEmbedder embedder)
    {
        ArgumentNullException.ThrowIfNull(mlContext);
        _column = column;
        _embedder = embedder;
        var input = SchemaDefinition.Create(typeof(PathIn));
        input[0].ColumnName = column;
        var output = SchemaDefinition.Create(typeof(VectorOut));
        output[0].ColumnName = ImageEncoding.VectorColumnOf(column);
        output[0].ColumnType = new VectorDataViewType(NumberDataViewType.Single, embedder.Encoder.Dimension);
        _mapping = mlContext.Transforms.CustomMapping<PathIn, VectorOut>(
                (row, result) => result.Vector = Vector(row.Path ?? ""), contractName: null, input, output)
            .Fit(mlContext.Data.LoadFromEnumerable(Array.Empty<PathIn>(), input));
    }

    /// <summary>The column encoded, with the encoder's identity — what <see cref="ImageEncoding"/> records.</summary>
    public ImageEncoding Encoding => new(_column, EncoderIdentity.Of(_embedder.Encoder));

    public bool IsRowToRowMapper => true;

    public DataViewSchema GetOutputSchema(DataViewSchema inputSchema) => _mapping.GetOutputSchema(inputSchema);

    public IRowToRowMapper GetRowToRowMapper(DataViewSchema inputSchema) => _mapping.GetRowToRowMapper(inputSchema);

    /// <summary>Encodes <paramref name="input"/>: its pictures are embedded in batches first, then each row reads its vector.</summary>
    /// <exception cref="UnreadableImageException">A picture could not be decoded.</exception>
    public IDataView Transform(IDataView input)
    {
        ArgumentNullException.ThrowIfNull(input);
        Remember(input.GetColumn<ReadOnlyMemory<char>>(_column).Select(p => p.ToString()));
        return _mapping.Transform(input);
    }

    /// <summary>
    /// The vector of every picture at <paramref name="paths"/> in order, embedded in batches — the vectors the head of a model
    /// trained on these pictures reads.
    /// </summary>
    public IReadOnlyList<float[]> Embed(IReadOnlyList<string> paths)
    {
        ArgumentNullException.ThrowIfNull(paths);
        // Read and embedded a batch at a time, not kept: a training set may hold more pictures than a server remembers.
        var vectors = new List<float[]>(paths.Count);
        foreach (var batch in paths.Chunk(EmbedderPool.MaxImages))
            vectors.AddRange(_embedder.Embed([.. batch.Select(Read)]).Vectors);
        return vectors;
    }

    void ICanSaveModel.Save(ModelSaveContext ctx) => throw new NotSupportedException(
        $"An image encoding is put in front of a model when it is loaded, from {ExperimentLayout.ImageEncoderFileName}; it is not saved in it.");

    // The vector of every picture not yet known, embedded in batches of what one encoder run takes — read, embedded and let go a
    // batch at a time, so a folder is never held in memory whole.
    private void Remember(IEnumerable<string> paths)
    {
        var batch = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (var path in paths)
        {
            if (_vectors.Count + batch.Count >= MaxRemembered)
                break;
            var bytes = Read(path);
            var key = Key(bytes);
            if (!_vectors.ContainsKey(key))
                batch.TryAdd(key, bytes);
            if (batch.Count == EmbedderPool.MaxImages)
                EmbedAndKeep(batch);
        }
        EmbedAndKeep(batch);
    }

    private void EmbedAndKeep(Dictionary<string, byte[]> batch)
    {
        if (batch.Count == 0)
            return;
        var keys = batch.Keys.ToList();
        var vectors = _embedder.Embed([.. keys.Select(k => batch[k])]).Vectors;
        for (var i = 0; i < keys.Count; i++)
            _vectors[keys[i]] = vectors[i];
        batch.Clear();
    }

    private float[] Vector(string path)
    {
        var bytes = Read(path);
        return _vectors.TryGetValue(Key(bytes), out var vector) ? vector : _embedder.Embed([bytes]).Vectors[0];
    }

    private static byte[] Read(string path)
    {
        try
        {
            return File.ReadAllBytes(path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            throw new InvalidOperationException($"The picture '{path}' could not be read: {ex.Message}", ex);
        }
    }

    private static string Key(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

    private sealed class PathIn
    {
        public string? Path { get; set; }
    }

    private sealed class VectorOut
    {
        public float[] Vector { get; set; } = [];
    }
}
