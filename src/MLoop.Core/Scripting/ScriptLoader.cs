using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using MLoop.Extensibility;
using MLoop.Extensibility.Preprocessing;

namespace MLoop.Core.Scripting;

/// <summary>
/// Loads and compiles .cs scripts into executable types with DLL caching for performance.
/// Implements hybrid strategy: Roslyn compilation on first run, cached DLL loading on subsequent runs.
/// </summary>
public class ScriptLoader
{
    private readonly string _cacheDirectory;
    private readonly Action<string> _log;

    /// <summary>
    /// Where a project keeps its compiled scripts — the one place that spells this layout.
    /// </summary>
    /// <remarks>
    /// The cache belongs to the project whose scripts were compiled, not to the directory a command
    /// happened to be invoked from. Every caller here already holds a project root and used to drop
    /// it, leaving a relative path that resolved against the shell's working directory: a run from a
    /// subdirectory wrote the cache there, left it behind, and recompiled the same scripts the next
    /// time it was run from anywhere else.
    /// </remarks>
    /// <param name="projectRoot">The project whose scripts are being compiled.</param>
    public static string CacheDirectoryFor(string projectRoot) =>
        Path.Combine(projectRoot, ".mloop", ".cache", "scripts");

    /// <summary>
    /// Initializes a new instance of ScriptLoader.
    /// </summary>
    /// <param name="cacheDirectory">
    /// Directory for cached DLL storage. Defaults to <see cref="CacheDirectoryFor"/> the current
    /// directory — correct only for a caller that has no project root of its own; one that does
    /// should pass it.
    /// </param>
    /// <param name="log">Optional logging callback; discarded when omitted (a library owns no output stream).</param>
    public ScriptLoader(string? cacheDirectory = null, Action<string>? log = null)
    {
        _cacheDirectory = cacheDirectory ?? CacheDirectoryFor(Directory.GetCurrentDirectory());
        _log = log ?? Data.CsvDataLoader.NoLog;
    }

    /// <summary>
    /// Loads a script and returns instances of all types implementing the specified interface, or an empty list when it
    /// cannot — the failure is logged. For extensions whose absence leaves the run correct (hooks, metrics); a caller whose
    /// result depends on the script running uses <see cref="LoadOrThrowAsync{T}"/>.
    /// </summary>
    /// <typeparam name="T">Interface type to search for (IMLoopHook or IMLoopMetric)</typeparam>
    /// <param name="scriptPath">Path to .cs script file</param>
    /// <returns>List of instances implementing T, or empty list on failure</returns>
    public async Task<List<T>> LoadScriptAsync<T>(string scriptPath) where T : class
    {
        try
        {
            if (!File.Exists(scriptPath))
            {
                _log($"⚠️ Script not found: {scriptPath}");
                return new List<T>();
            }

            return await LoadOrThrowAsync<T>(scriptPath).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _log($"❌ Failed to load script {scriptPath}: {ex.Message}");
            return new List<T>();  // Graceful degradation
        }
    }

    /// <summary>
    /// Loads a script and returns instances of all types implementing <typeparamref name="T"/> — possibly none — and throws
    /// when the script cannot be read or compiled. Uses DLL caching to improve performance on subsequent loads.
    /// </summary>
    /// <exception cref="InvalidOperationException">The script does not compile; the message holds the compiler's errors.</exception>
    public async Task<List<T>> LoadOrThrowAsync<T>(string scriptPath) where T : class
    {
        var scriptContent = await File.ReadAllTextAsync(scriptPath).ConfigureAwait(false);
        var scriptHash = ComputeHash(scriptContent);
        var cachedDllPath = GetCachedDllPath(scriptPath, scriptHash);

        Assembly assembly;

        // Check if cached DLL exists and is up-to-date
        if (File.Exists(cachedDllPath))
        {
            // Load from cache (fast path) - use byte array to avoid file locking
            var assemblyBytes = await File.ReadAllBytesAsync(cachedDllPath).ConfigureAwait(false);
            assembly = Assembly.Load(assemblyBytes);
        }
        else
        {
            // Compile and cache (slow path)
            assembly = await CompileAndCacheAsync(scriptPath, scriptContent, cachedDllPath).ConfigureAwait(false);
        }

        // Find and instantiate all types implementing T
        return InstantiateTypes<T>(assembly);
    }

    /// <summary>
    /// Compiles a .cs script using Roslyn and caches the resulting DLL.
    /// </summary>
    private async Task<Assembly> CompileAndCacheAsync(string scriptPath, string scriptContent, string cachedDllPath)
    {
        // Parse the script to extract class definitions
        var syntaxTree = CSharpSyntaxTree.ParseText(scriptContent);

        // Create compilation with necessary references
        var mlAssembly = typeof(Microsoft.ML.MLContext).Assembly;
        var filePrepperAssembly = typeof(FilePrepper.Pipeline.DataPipeline).Assembly;

        // Get references - handle single-file publish where Assembly.Location is empty
        var additionalReferences = new List<MetadataReference>();
        additionalReferences.AddRange(GetMetadataReferences(
            typeof(object).Assembly,
            typeof(IPreprocessingScript).Assembly,
            typeof(ScriptLoader).Assembly,                       // MLoop.Core
            typeof(Microsoft.Data.Analysis.DataFrame).Assembly, // Microsoft.Data.Analysis (DataFrameColumn)
            mlAssembly,
            filePrepperAssembly,
            typeof(System.Threading.Tasks.Task).Assembly,
            typeof(System.Linq.Enumerable).Assembly,
            typeof(System.Linq.AsyncEnumerable).Assembly,         // LINQ over ICsvHelper.ReadRowsAsync
            typeof(System.IO.Path).Assembly,
            typeof(Console).Assembly,
            // BCL assemblies that live outside System.Private.CoreLib and are commonly used by
            // user scripts (hooks/metrics). Without these, scripts referencing Regex or
            // JsonSerializer fail to compile with "type could not be found ... add a reference".
            typeof(System.Text.RegularExpressions.Regex).Assembly,   // System.Text.RegularExpressions
            typeof(System.Text.Json.JsonSerializer).Assembly         // System.Text.Json
        ));

        // Add ML.NET DataView assembly if available
        var dataViewAssembly = mlAssembly.GetReferencedAssemblies()
            .FirstOrDefault(a => a.Name == "Microsoft.ML.DataView");
        if (dataViewAssembly != null)
        {
            try
            {
                var assembly = Assembly.Load(dataViewAssembly);
                additionalReferences.AddRange(GetMetadataReferences(assembly));
            }
            catch (Exception) { /* Ignore if DataView assembly cannot be loaded */ }
        }

        // Add runtime assemblies for .NET
        var runtimePath = GetRuntimeDirectory();
        var runtimeReferences = new[]
        {
            "System.Runtime.dll",
            "System.Collections.dll",
            "System.Collections.Immutable.dll",
            "System.Text.RegularExpressions.dll",
            "System.Text.Json.dll",
            "netstandard.dll"
        }
        .Select(name => Path.Combine(runtimePath, name))
        .Where(File.Exists)
        .Select(path => MetadataReference.CreateFromFile(path));

        var compilation = CSharpCompilation.Create(
            assemblyName: Path.GetFileNameWithoutExtension(scriptPath),
            syntaxTrees: new[] { syntaxTree },
            references: additionalReferences.Concat(runtimeReferences),
            options: new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release
            )
        );

        // Compile to memory stream
        using var ms = new MemoryStream();
        var result = compilation.Emit(ms);

        if (!result.Success)
        {
            var errors = string.Join("\n", result.Diagnostics
                .Where(d => d.Severity == DiagnosticSeverity.Error)
                .Select(d => d.Location.GetLineSpan().StartLinePosition is var at
                    // Roslyn counts from 0; an editor, and the person reading this, from 1.
                    ? $"  line {at.Line + 1}, column {at.Character + 1}: {d.GetMessage()}"
                    : ""));

            throw new InvalidOperationException($"Compilation failed:\n{errors}");
        }

        // Save to cache - ensure directory exists
        ms.Seek(0, SeekOrigin.Begin);
        var assemblyBytes = ms.ToArray();
        var cacheDir = Path.GetDirectoryName(cachedDllPath);
        if (!string.IsNullOrEmpty(cacheDir) && !Directory.Exists(cacheDir))
        {
            Directory.CreateDirectory(cacheDir);
        }
        await File.WriteAllBytesAsync(cachedDllPath, assemblyBytes).ConfigureAwait(false);

        // Load from memory to avoid file locking
        return Assembly.Load(assemblyBytes);
    }

    /// <summary>
    /// Finds all types in assembly implementing T and creates instances.
    /// </summary>
    private List<T> InstantiateTypes<T>(Assembly assembly) where T : class
    {
        var instances = new List<T>();

        try
        {
            var interfaceType = typeof(T);
            var types = assembly.GetTypes()
                .Where(t => t.IsClass && !t.IsAbstract && interfaceType.IsAssignableFrom(t));

            foreach (var type in types)
            {
                var instance = Activator.CreateInstance(type) as T;
                if (instance != null)
                {
                    instances.Add(instance);
                }
            }
        }
        catch (Exception ex)
        {
            _log($"⚠️ Error instantiating types: {ex.Message}");
        }

        return instances;
    }

    /// <summary>
    /// Computes SHA256 hash of script content for cache invalidation.
    /// </summary>
    private string ComputeHash(string content)
    {
        var bytes = Encoding.UTF8.GetBytes(content);
        var hash = SHA256.HashData(bytes);
        return Convert.ToHexString(hash);
    }

    /// <summary>
    /// Gets the cached DLL path for a script based on its hash.
    /// </summary>
    private string GetCachedDllPath(string scriptPath, string hash)
    {
        var scriptFileName = Path.GetFileNameWithoutExtension(scriptPath);
        return Path.Combine(_cacheDirectory, $"{scriptFileName}_{hash[..8]}.dll");
    }

    /// <summary>
    /// Clears all cached DLLs.
    /// </summary>
    public void ClearCache()
    {
        try
        {
            if (Directory.Exists(_cacheDirectory))
            {
                Directory.Delete(_cacheDirectory, recursive: true);
                Directory.CreateDirectory(_cacheDirectory);
            }
        }
        catch (Exception ex)
        {
            _log($"⚠️ Failed to clear cache: {ex.Message}");
        }
    }

    /// <summary>
    /// A compiler reference to each assembly. An assembly with a file is read from it; one without (an assembly bundled into a
    /// single-file executable, or loaded from bytes) is read from its metadata in memory — the runtime directory holds only
    /// the framework, so looking there for an application assembly finds nothing.
    /// </summary>
    /// <exception cref="InvalidOperationException">An assembly has neither a file nor metadata the runtime will hand out.
    /// Skipping it would turn every script into "type could not be found" errors that point at the script, not at this.</exception>
    [UnconditionalSuppressMessage("SingleFile", "IL3000",
        Justification = "An empty Location (single-file publish, or an assembly loaded from bytes) is read from its metadata in memory.")]
    internal static IEnumerable<MetadataReference> GetMetadataReferences(params Assembly[] assemblies)
    {
        foreach (var assembly in assemblies)
        {
            var location = assembly.Location;
            yield return !string.IsNullOrEmpty(location) && File.Exists(location)
                ? MetadataReference.CreateFromFile(location)
                : InMemoryReference(assembly);
        }
    }

    private static unsafe MetadataReference InMemoryReference(Assembly assembly)
    {
        // The blob belongs to the loaded assembly and lives as long as it does; an assembly in the default context is never unloaded.
        if (!System.Reflection.Metadata.AssemblyExtensions.TryGetRawMetadata(assembly, out var blob, out var length))
            throw new InvalidOperationException(
                $"Scripts cannot be compiled here: the assembly {assembly.GetName().Name} has no file and no readable metadata to compile against.");
        return AssemblyMetadata.Create(ModuleMetadata.CreateFromMetadata((IntPtr)blob, length)).GetReference();
    }

    /// <summary>
    /// Gets the .NET runtime directory for loading reference assemblies.
    /// </summary>
    [UnconditionalSuppressMessage("SingleFile", "IL3000",
        Justification = "An empty Location (single-file publish) is handled: the runtime directory is asked for instead.")]
    private static string GetRuntimeDirectory()
    {
        // Try Assembly.Location first (works in normal execution)
        var coreLibLocation = typeof(object).Assembly.Location;
        if (!string.IsNullOrEmpty(coreLibLocation))
        {
            return Path.GetDirectoryName(coreLibLocation)!;
        }

        // Fallback for single-file publish: use RuntimeEnvironment
        var runtimeDir = System.Runtime.InteropServices.RuntimeEnvironment.GetRuntimeDirectory();
        if (!string.IsNullOrEmpty(runtimeDir) && Directory.Exists(runtimeDir))
        {
            return runtimeDir;
        }

        // Last resort: AppContext.BaseDirectory
        return AppContext.BaseDirectory;
    }
}
