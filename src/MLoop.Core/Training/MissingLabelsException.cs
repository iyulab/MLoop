namespace MLoop.Core.Training;

/// <summary>A file to score a model against that has no label in any row. The message says what to send instead.</summary>
public sealed class MissingLabelsException(string message) : InvalidOperationException(message);
