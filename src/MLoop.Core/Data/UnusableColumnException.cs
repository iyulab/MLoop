namespace MLoop.Core.Data;

/// <summary>A column the caller named — to weigh rows by, or to slice them by — that the file lacks or that cannot serve for it.</summary>
public sealed class UnusableColumnException(string message) : InvalidOperationException(message);
