namespace MLoop.Core.Storage;

/// <summary>
/// Whether a failure says that there is no room left on the disk. It is asked where the answer changes what is said or done: a lock file
/// that cannot be created for lack of room is not a lock somebody holds, and a turn that cannot write says to free space.
/// </summary>
public static class DiskFull
{
    /// <summary>Whether <paramref name="error"/> is the system's "no space left" (<c>ENOSPC</c> on Linux and macOS,
    /// <c>ERROR_DISK_FULL</c> or <c>ERROR_HANDLE_DISK_FULL</c> on Windows).</summary>
    public static bool Is(IOException error)
    {
        ArgumentNullException.ThrowIfNull(error);
        // The numbers mean other things on the other system (39 is ENOTEMPTY on Linux), so each is read only where it belongs.
        var code = error.HResult & 0xFFFF;
        return (OperatingSystem.IsWindows() ? code is 112 or 39 : code is 28) || IsText(error.Message);
    }

    /// <summary>Whether a message says it: the runtime's own, or one of a training that carried it.</summary>
    public static bool IsText(string message)
    {
        ArgumentNullException.ThrowIfNull(message);
        return message.Contains("No space left", StringComparison.OrdinalIgnoreCase) || message.Contains("disk was full", StringComparison.OrdinalIgnoreCase)
            || message.Contains("disk is full", StringComparison.OrdinalIgnoreCase) || message.Contains("not enough space on the disk", StringComparison.OrdinalIgnoreCase);
    }
}
