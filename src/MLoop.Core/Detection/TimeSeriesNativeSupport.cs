using Microsoft.ML;
using Microsoft.ML.TimeSeries;

namespace MLoop.Core.Detection;

/// <summary>
/// Single authority for "can this machine run ML.NET's time-series algorithms" — the probe, the
/// exception predicate, and the sentence a user is shown when the answer is no.
/// </summary>
/// <remarks>
/// <para>
/// Every time-series surface in ML.NET — <c>ForecastBySsa</c>, <c>DetectAnomalyBySrCnn</c>,
/// <c>DetectSpikeBySsa</c>, <c>DetectEntireAnomalyBySrCnn</c>, <c>DetectSeasonality</c> — routes its
/// FFT through <c>Microsoft.ML.Transforms.TimeSeries.FftUtils</c>, which P/Invokes the
/// <c>MklImports</c> native library. That library is shipped by <c>Microsoft.ML.Mkl.Redist</c>, and
/// what it ships is not the same on every platform:
/// </para>
/// <list type="bullet">
/// <item><description>
/// <b>Windows</b> — <c>MklImports.dll</c> plus the Intel OpenMP runtime it links against
/// (<c>libiomp5md.dll</c>). Self-contained; everything works out of the box.
/// </description></item>
/// <item><description>
/// <b>Linux</b> — <c>libMklImports.so</c> ships, but the OpenMP runtime it links against does
/// <i>not</i>, and that is upstream's stated intent rather than an oversight: ML.NET's own build
/// notes say not to copy <c>libiomp5</c> on Linux because it "relies on OpenMP to be installed on
/// the system". Loading fails with <c>libiomp5.so: cannot open shared object file</c> until one is.
/// LLVM's runtime is ABI-compatible, which is why installing <c>libomp5</c> and exposing it as
/// <c>libiomp5.so</c> resolves it (measured). So this is a system prerequisite this project never
/// documented, not a bug to report upstream.
/// </description></item>
/// <item><description>
/// <b>macOS on Apple silicon and Linux on arm64</b> — no <c>osx-arm64</c> or <c>linux-arm64</c> native is
/// published at all (the redistributable carries <c>linux-x64</c>, <c>osx-x64</c>, <c>win-x64</c> and
/// <c>win-x86</c> only), so there is nothing to load and nothing to install. Time-series algorithms are
/// simply unavailable there.
/// </description></item>
/// </list>
/// <para>
/// Before this type the knowledge lived as five independent copies of a <c>MklAvailable</c> probe in
/// four test projects, and product code had none — so a user on Linux was shown
/// <c>The type initializer for 'FftUtils' threw an exception</c>, which names neither the missing
/// runtime nor the way to supply it. A sixth site then guarded nothing at all, because a copy is
/// only added by someone who already knows to add it: that omission is what turned a known platform
/// condition into a red CI run that blocked a release.
/// </para>
/// </remarks>
public static class TimeSeriesNativeSupport
{
    /// <summary>The sentence every variant of the message starts with — what the algorithms need and that it could not be loaded.</summary>
    public const string UnavailableLead =
        "Time-series algorithms (forecasting, time-series anomaly detection) need ML.NET's "
        + "MKL native library, and it could not be loaded here.";

    private const string LinuxOpenMpAdvice =
        " On Linux that library expects an Intel-ABI OpenMP runtime to be installed on the system — ML.NET deliberately does not "
        + "bundle one — so install it and expose it under the name it looks for: "
        + "'apt-get update && apt-get install -y libomp5', then make libiomp5.so a symlink to libomp.so.5 "
        + "(in the same directory, as the README shows).";

    private const string MacOpenMpAdvice =
        " On macOS that library looks for an Intel-ABI OpenMP runtime beside itself, and ML.NET does not bundle one: put an x86_64 build of "
        + "LLVM's libomp.dylib in the folder of libMklImports.dylib (runtimes/osx-x64/native) under the name libiomp5.dylib.";

    private const string NoBuildAdvice =
        " ML.NET publishes no osx-arm64 or linux-arm64 build of this library at all, so these algorithms are unavailable there "
        + "and no install resolves it.";

    /// <summary>
    /// What a user is told when the native is unavailable and the machine is not known — both causes. Names the missing runtime and
    /// the action that supplies it, because the underlying loader error names only a type initializer.
    /// </summary>
    public const string UnavailableMessage = UnavailableLead + LinuxOpenMpAdvice + " On macOS running Apple silicon and on Linux arm64,"
        + NoBuildAdvice;

    /// <summary>
    /// The message for the machine this runs on: <see cref="UnavailableFor"/> of its operating system and the architecture of this process —
    /// an x64 process on an arm64 machine loads the x64 library.
    /// </summary>
    public static string UnavailableHere => UnavailableFor(
        System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX) ? "macOS"
        : System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Linux) ? "Linux"
        : System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows) ? "Windows"
        : "this operating system",
        System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture);

    /// <summary>
    /// The one cause that applies to <paramref name="os"/> on <paramref name="architecture"/>, and what to do about it. On Linux x64
    /// the runtime is the system's to supply (the install steps), in an x64 process on macOS it belongs beside the library; in an arm64 process there is no build to load, so the sentence says
    /// the platform cannot run these algorithms and names the place that can (a Linux x64 machine or container) and what needs none
    /// (<c>mloop detect</c>). Any other machine gets both causes.
    /// </summary>
    public static string UnavailableFor(string os, System.Runtime.InteropServices.Architecture architecture)
    {
        if (architecture == System.Runtime.InteropServices.Architecture.Arm64)
            return $"{UnavailableLead} ML.NET publishes no build of this library for {os} on arm64, so forecasting and time-series anomaly "
                + "training cannot run on this machine and no install changes that. Run the training on a Linux x64 machine or container "
                + "(a linux/amd64 image after the OpenMP step in the README), or find a series' anomalies here without training: mloop detect <data-file>.";
        if (os == "Linux" && architecture == System.Runtime.InteropServices.Architecture.X64)
            return UnavailableLead + LinuxOpenMpAdvice;
        if (os == "macOS" && architecture == System.Runtime.InteropServices.Architecture.X64)
            return UnavailableLead + MacOpenMpAdvice;
        return UnavailableMessage;
    }

    /// <summary>
    /// True when <paramref name="ex"/> is the native library failing to load, rather than a genuine
    /// error from the algorithm.
    /// </summary>
    /// <remarks>
    /// A <see cref="TypeInitializationException"/> counts only when a <see cref="DllNotFoundException"/>
    /// is what it wraps. The predicate this replaced accepted <i>any</i> type-initializer failure,
    /// which would also have swallowed an unrelated static-constructor bug and reported it to the
    /// user as a missing native.
    /// </remarks>
    public static bool IsMissingNative(Exception ex) => MLoop.Core.Runtime.NativeLoad.IsMissing(ex);

    /// <summary>
    /// Whether the native loads on this machine. Probed once, through the same
    /// <c>FftUtils</c> entry point every time-series algorithm uses, so a positive answer means all
    /// of them can run and a negative one means none can.
    /// </summary>
    public static bool IsAvailable => s_available.Value;

    private static readonly Lazy<bool> s_available = new(Probe);

    private const int ProbePoints = 12;

    private static bool Probe()
    {
        try
        {
            // The shortest path into FftUtils: DetectSeasonality computes a forward FFT and nothing
            // else native. A dozen points is enough to reach it.
            var ml = new MLContext(seed: 0);
            var data = ml.Data.LoadFromEnumerable(
                Enumerable.Range(0, ProbePoints)
                          .Select(i => new ProbePoint { Value = i % 3 }));
            ml.AnomalyDetection.DetectSeasonality(data, nameof(ProbePoint.Value));
            return true;
        }
        catch (Exception ex) when (IsMissingNative(ex))
        {
            return false;
        }
    }

    private sealed class ProbePoint
    {
        public double Value { get; set; }
    }

    /// <summary>
    /// Runs <paramref name="action"/>, translating a missing-native failure into a
    /// <see cref="PlatformNotSupportedException"/> carrying <see cref="UnavailableMessage"/>. Every
    /// other exception passes through untouched.
    /// </summary>
    public static T Guard<T>(Func<T> action)
    {
        try
        {
            return action();
        }
        catch (Exception ex) when (IsMissingNative(ex))
        {
            throw new PlatformNotSupportedException(UnavailableHere, ex);
        }
    }

    /// <inheritdoc cref="Guard{T}(Func{T})"/>
    public static void Guard(Action action)
    {
        Guard<object?>(() =>
        {
            action();
            return null;
        });
    }
}
