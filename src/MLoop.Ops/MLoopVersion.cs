using System.Reflection;

namespace MLoop.Ops;

/// <summary>The version of MLoop that is running — one number for every assembly of a build — as experiments record it.</summary>
public static class MLoopVersion
{
    /// <summary><c>major.minor.patch</c>, without the commit it was built from.</summary>
    public static string Current { get; } = typeof(MLoopVersion).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0.0.0";
}
