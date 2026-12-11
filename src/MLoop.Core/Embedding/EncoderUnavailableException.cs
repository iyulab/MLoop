namespace MLoop.Core.Embedding;

/// <summary>
/// A model reads its input through an encoder that cannot be used here: not installed, another one under its id (other weights,
/// tokenizer, preprocessing or dimension), or ONNX Runtime cannot run. The machine's state, not the request's — a server answers
/// it as a conflict, not as its own failure.
/// </summary>
public sealed class EncoderUnavailableException(string message) : InvalidOperationException(message);
