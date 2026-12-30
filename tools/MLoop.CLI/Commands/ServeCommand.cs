using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using MLoop.CLI.Infrastructure;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// Serve command to start REST API for model serving
/// </summary>
public class ServeCommand : Command
{
    public ServeCommand() : base("serve",
        "Start REST API server for model serving. All endpoints except /health require a JWT bearer " +
        "token — mint one with `mloop token` (add `--role admin` for write endpoints) and send it as " +
        "the `Authorization: Bearer <token>` header. Set `Jwt:Key` for production.")
    {
        var portOption = new Option<int>("--port", "-p")
        {
            Description = "Port to run the server on",
            DefaultValueFactory = _ => 5000
        };

        portOption.Validators.Add(result =>
        {
            // A value that is no number is the parser's to report.
            if (result.Tokens is [var token] && long.TryParse(token.Value, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var port) && port is < 0 or > 65535)
                result.AddError($"--port takes a number from 0 to 65535, not {token.Value}.");
        });

        var hostOption = new Option<string>("--host")
        {
            Description = "Host address to bind to",
            DefaultValueFactory = _ => "localhost"
        };

        var detachOption = new Option<bool>("--detach")
        {
            Description = "Run server in background",
            DefaultValueFactory = _ => false
        };

        this.Options.Add(portOption);
        this.Options.Add(hostOption);
        this.Options.Add(detachOption);

        this.SetAction((parseResult) =>
        {
            var port = parseResult.GetValue(portOption);
            var host = parseResult.GetValue(hostOption)!;
            var detach = parseResult.GetValue(detachOption);

            // Initialize services
            var fileSystem = new FileSystemManager();
            var projectDiscovery = new ProjectDiscovery(fileSystem);

            return ExecuteAsync(port, host, detach, projectDiscovery);
        });
    }

    /// <summary>
    /// Returns the process exit code: <c>0</c> when the server ran and stopped normally, non-zero
    /// when it could not start or the child API exited with a failure.
    /// </summary>
    /// <remarks>
    /// This returned <c>Task</c> rather than <c>Task&lt;int&gt;</c>, so every failure — a missing
    /// API assembly, an unhandled exception, a child that refused to start — printed a diagnostic
    /// and then exited <c>0</c>. A supervisor or a CI step that starts the server and branches on
    /// the exit code was told the server was running whenever <c>mloop serve</c> returned at all.
    /// <c>ErrorSuggestions.DisplayError</c> already documents the CLI-wide contract it serves
    /// ("every command's top-level catch funnels here before returning a non-zero exit code");
    /// serve was the command that did not hold up its half.
    /// </remarks>
    // How long a starting server may take to answer /health — loading preloaded models included.
    private static readonly TimeSpan ReadinessTimeout = TimeSpan.FromSeconds(60);

    /// <summary>
    /// How to start <paramref name="program"/> so it keeps running after this command returns without holding anything of the
    /// caller's open: a shell opens the log for its output and <c>/dev/null</c> for its input, then becomes the program
    /// (<c>exec</c> — the process id stays the one the caller is told). Unix only.
    /// </summary>
    internal static ProcessStartInfo DetachedStartInfo(
        string program, IReadOnlyList<string> arguments, string logFile, string workingDirectory)
    {
        var info = new ProcessStartInfo
        {
            FileName = "/bin/sh",
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = workingDirectory
        };
        info.ArgumentList.Add("-c");
        // "$0" is a name for the shell, "$1" the log, the rest the program and its arguments, each passed whole.
        info.ArgumentList.Add("log=$1; shift; exec \"$@\" >>\"$log\" 2>&1 </dev/null");
        info.ArgumentList.Add("mloop-serve");
        info.ArgumentList.Add(logFile);
        info.ArgumentList.Add(program);
        foreach (var argument in arguments)
            info.ArgumentList.Add(argument);
        return info;
    }

    /// <summary>Whether <paramref name="host"/> is something a server binds to: a host name, an address, or <c>*</c> / <c>+</c>.</summary>
    internal static bool IsBindableHost(string host) =>
        host is "*" or "+" || Uri.CheckHostName(host.Trim('[', ']')) != UriHostNameType.Unknown;

    /// <summary>
    /// Whether the server this command would start is certain to refuse: <paramref name="host"/> is reachable from another
    /// machine and nothing here could give the server a signing key. A key can come from the environment (<c>Jwt__Key</c>,
    /// with or without the <c>ASPNETCORE_</c> / <c>DOTNET_</c> prefix) or from an <c>appsettings*.json</c> in the project,
    /// which the server reads and this command does not — with one present the server decides.
    /// </summary>
    internal static bool ServesDefaultKeyOffLoopback(string host, string projectRoot, IEnumerable<string> environmentNames)
    {
        if (MLoop.Core.Security.DefaultKeyExposure.IsLoopbackHost(host))
            return false;
        string[] keyNames = ["Jwt__Key", "ASPNETCORE_Jwt__Key", "DOTNET_Jwt__Key"];
        if (environmentNames.Any(name => keyNames.Contains(name, StringComparer.OrdinalIgnoreCase)))
            return false;
        return !Directory.EnumerateFiles(projectRoot, "appsettings*.json").Any();
    }

    private static async Task<int> ExecuteAsync(
        int port,
        string host,
        bool detach,
        IProjectDiscovery projectDiscovery)
    {
        // The host becomes part of the API's command line (--urls http://<host>:<port>), so only a host name or address
        // is taken: a value with spaces in it would add arguments of its own — another --urls, a signing key.
        if (!IsBindableHost(host))
        {
            ErrorConsole.Error(
                Markup.Escape($"'{host}' is not a host to bind to."),
                "Give a host name or address — localhost, 127.0.0.1, ::1, 0.0.0.0 — or * for every address.");
            return 1;
        }

        try
        {
            // Verify we're in an MLoop project. Said as every command says it: the general failure advice below sends a
            // caller who is merely in the wrong directory to look for MLOOP_API_PATH.
            string projectRoot;
            try
            {
                projectRoot = projectDiscovery.FindRoot();
            }
            catch (InvalidOperationException)
            {
                ErrorConsole.Error(ProjectDiscovery.NotInsideProjectCause, ProjectDiscovery.NotInsideProjectGuidance);
                return 1;
            }

            AnsiConsole.MarkupLine("[bold blue]🚀 Starting MLoop API Server...[/]");
            AnsiConsole.MarkupLine($"[grey]📂 Project: {projectRoot}[/]");
            AnsiConsole.MarkupLine($"[grey]🌐 Address: http://{host}:{port}[/]");
            AnsiConsole.WriteLine();

            // Find the MLoop.API executable
            var apiAssembly = FindApiAssembly();

            if (apiAssembly == null)
            {
                // stderr, not stdout: this is why the command is about to exit non-zero, and a
                // caller reading the failure reason reads stderr. The lines below said the same
                // thing on the success channel, where a supervisor never looks.
                ErrorConsole.Error(
                    "MLoop.API assembly not found.",
                    "Point MLOOP_API_PATH at the built assembly (MLOOP_API_PATH=<path>/MLoop.API.dll), "
                    + "or build from source: dotnet build MLoop.slnx");
                return 1;
            }

            // A port another process holds would let the server exit moments after starting, and in that window the
            // other process answers in its name — a different project's model read as this one's.
            if (ServerReadiness.PortInUse(host, port))
            {
                ErrorConsole.Error(
                    $"Port {port} is already in use on {host} — another server (an earlier mloop serve?) answers there.",
                    $"Stop it, or serve on another port: mloop serve --port {port + 1}"
                    + (OperatingSystem.IsMacOS() && port == 5000
                        ? " (on macOS the AirPlay Receiver holds port 5000: turn it off in System Settings > General > AirDrop & Handoff)"
                        : ""));
                return 1;
            }

            // The server refuses the default signing key on an address another machine can reach. Where it is certain
            // that it will — no key in the environment, no settings file in the project to carry one — say so here, in
            // the server's words, rather than start a process to say it (a detached one says it into a log file).
            if (ServesDefaultKeyOffLoopback(host, projectRoot, Environment.GetEnvironmentVariables().Keys.Cast<string>()
                    .Where(name => !string.IsNullOrEmpty(Environment.GetEnvironmentVariable(name)))))
            {
                ErrorConsole.Error(
                    MLoop.Core.Security.DefaultKeyExposure.Refusal($"http://{host}:{port}"),
                    $"Jwt__Key=<your-key> mloop serve --host {host} --port {port}   — then: mloop token --key <your-key>");
                return 1;
            }

            // Set environment variable for project root
            Environment.SetEnvironmentVariable("MLOOP_PROJECT_ROOT", projectRoot);

            // `mloop serve` is a local serving convenience (binds localhost by default), so default the
            // child API to the Development environment unless the user explicitly set one. Otherwise the
            // API starts in Production, rejects the default JWT key, and exits immediately — making
            // `mloop serve` unusable out of the box. Production deployments set ASPNETCORE_ENVIRONMENT
            // (and a real Jwt:Key) themselves; this only fills the unset case.
            if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("ASPNETCORE_ENVIRONMENT")))
            {
                Environment.SetEnvironmentVariable("ASPNETCORE_ENVIRONMENT", "Development");
            }

            // Start the API server. A server in the background has nothing to write to but a file: handed the caller's
            // output it holds the caller's pipe open for as long as it runs (`mloop serve --detach | tee`, a CI step
            // reading the command's output, never returns), so on Unix it writes to a log beside the project's other
            // temporary files. (Windows starts it through the shell, which hands it no handles of the caller's.)
            var (program, programArguments) = HowToRun(apiAssembly);
            string? detachedLog = null;
            ProcessStartInfo startInfo;
            if (detach && !OperatingSystem.IsWindows())
            {
                detachedLog = Path.Combine(projectRoot, ".mloop", "temp", $"serve-{port}.log");
                Directory.CreateDirectory(Path.GetDirectoryName(detachedLog)!);
                startInfo = DetachedStartInfo(
                    program, [.. programArguments, "--urls", $"http://{host}:{port}"], detachedLog, projectRoot);
            }
            else
            {
                startInfo = new ProcessStartInfo
                {
                    FileName = program,
                    Arguments = $"{string.Concat(programArguments.Select(a => $"\"{a}\" "))}--urls http://{host}:{port}"
                        // The server ends with this command however it ends (the server's StopWithParent); one in the background outlives it.
                        + (detach ? "" : $" --started-by {Environment.ProcessId}"),
                    UseShellExecute = detach,
                    CreateNoWindow = !detach,
                    // Started through the shell on Windows, it has a console of its own: in a window, closing the window ended the server.
                    WindowStyle = detach ? ProcessWindowStyle.Hidden : ProcessWindowStyle.Normal,
                    WorkingDirectory = projectRoot
                };

                if (!detach)
                {
                    startInfo.RedirectStandardOutput = true;
                    startInfo.RedirectStandardError = true;
                }
            }

            var process = new Process { StartInfo = startInfo };

            if (!detach)
            {
                // Attach output handlers for interactive mode
                process.OutputDataReceived += (sender, e) =>
                {
                    if (!string.IsNullOrEmpty(e.Data))
                    {
                        AnsiConsole.MarkupLine($"[grey]{Markup.Escape(e.Data)}[/]");
                    }
                };

                // The child's stderr stays stderr. Folding it into the parent's stdout made the
                // API's own failure lines indistinguishable from its startup log for anything
                // reading the streams rather than watching them.
                process.ErrorDataReceived += (sender, e) =>
                {
                    if (!string.IsNullOrEmpty(e.Data))
                    {
                        ErrorConsole.Out.MarkupLine($"[red]{Markup.Escape(e.Data)}[/]");
                    }
                };
            }

            process.Start();

            if (detach)
            {
                // Started means answering: a process that exits while binding is not a server in the background.
                if (!await ServerReadiness.WaitUntilAnsweringAsync(process, host, port, ReadinessTimeout))
                {
                    if (process.HasExited)
                    {
                        ErrorConsole.Error(
                            $"MLoop.API exited with code {process.ExitCode} before it answered on http://{host}:{port}.",
                            detachedLog is null
                                ? "Run mloop serve without --detach to see why."
                                : $"The server's output is in {detachedLog} — or run mloop serve without --detach to watch it.");
                        return process.ExitCode == 0 ? 1 : process.ExitCode;
                    }
                    WarningConsole.Warn($"The server (PID {process.Id}) is running but did not answer http://{host}:{port}/health within {ReadinessTimeout.TotalSeconds:0} s.");
                    return 0;
                }
                AnsiConsole.MarkupLine($"[green]✅ Server started in background (PID: {process.Id})[/]");
                if (detachedLog is not null)
                    AnsiConsole.MarkupLine($"[grey]📝 Server output: {Markup.Escape(detachedLog)}[/]");
                AnsiConsole.MarkupLine($"[blue]📖 API Documentation: http://{host}:{port}/swagger[/]");
                AnsiConsole.MarkupLine($"[blue]❤️  Health Check: http://{host}:{port}/health[/]");
                AnsiConsole.WriteLine();
                AnsiConsole.MarkupLine("[yellow]To stop the server:[/]");
                AnsiConsole.MarkupLine($"[grey]   kill {process.Id}  # Unix/macOS[/]");
                AnsiConsole.MarkupLine($"[grey]   taskkill /PID {process.Id} /F  # Windows[/]");
            }
            else
            {
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();

                // A stop sent to `mloop serve` (docker stop, a supervisor, kill) is the server's to act on.
                using var forwarding = StopSignalForwarding.To(process);

                // A parent killed outright (taskkill /F, Stop-Process) runs nothing to forward: on Windows the system ends the server when
                // this process's handle on the job closes, instead of leaving it listening on its port with the model files open.
                using var job = OperatingSystem.IsWindows() ? KillOnCloseJob.Hold(process) : null;

                // Started means answering; a server that exits first reports through its exit code below.
                if (await ServerReadiness.WaitUntilAnsweringAsync(process, host, port, ReadinessTimeout))
                {
                    AnsiConsole.MarkupLine("[green]✅ Server started. Press Ctrl+C to stop.[/]");
                    AnsiConsole.MarkupLine($"[blue]📖 API Documentation: http://{host}:{port}/swagger[/]");
                    AnsiConsole.MarkupLine($"[blue]❤️  Health Check: http://{host}:{port}/health[/]");
                    AnsiConsole.MarkupLine($"[blue]📊 Model Info: http://{host}:{port}/info[/]");
                    AnsiConsole.MarkupLine($"[blue]🔮 Predictions: POST http://{host}:{port}/predict[/]");
                    AnsiConsole.WriteLine();
                }
                else if (!process.HasExited)
                {
                    WarningConsole.Warn($"The server is running but did not answer http://{host}:{port}/health within {ReadinessTimeout.TotalSeconds:0} s.");
                }

                await process.WaitForExitAsync();

                // The child is the server; if it failed, serve failed. Reporting 0 here would tell
                // a supervisor the run was clean whenever the API crashed after starting.
                if (process.ExitCode != 0)
                {
                    ErrorConsole.Error(
                        $"MLoop.API exited with code {process.ExitCode}.",
                        "The server's own output above carries the cause.");
                    return process.ExitCode;
                }
            }

            return 0;
        }
        catch (OperationCanceledException)
        {
            // A deliberate stop is not a failure.
            AnsiConsole.MarkupLine("\n[yellow]👋 Server stopped by user[/]");
            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "serve");
            return 1;
        }
    }

    /// <summary>
    /// How the server is started: by <c>dotnet</c>, or - where the .NET runtime lies beside it - as the program it is. A machine that was given
    /// the runtime with mloop may have no <c>dotnet</c>.
    /// </summary>
    internal static (string Program, IReadOnlyList<string> Arguments) HowToRun(string apiAssembly)
    {
        var itself = Path.ChangeExtension(apiAssembly, OperatingSystem.IsWindows() ? ".exe" : null);
        return Infrastructure.Update.InstallDetector.CarriesRuntime(Path.GetDirectoryName(apiAssembly)!) && File.Exists(itself)
            ? (itself, [])
            : ("dotnet", [apiAssembly]);
    }

    private static string? FindApiAssembly()
    {
        // 1. Check MLOOP_API_PATH environment variable first (highest priority)
        var envPath = Environment.GetEnvironmentVariable("MLOOP_API_PATH");
        if (!string.IsNullOrEmpty(envPath) && File.Exists(envPath))
        {
            return Path.GetFullPath(envPath);
        }

        // 2. Look for MLoop.API.dll in common locations
        var searchPaths = new List<string>
        {
            // Same directory as CLI (for bundled deployments). The packed `mloop`
            // dotnet tool bundles MLoop.API here via MLoop.CLI.csproj's
            // BundleApiIntoTool target, so installed-tool serve works out-of-box.
            Path.Combine(AppContext.BaseDirectory, "MLoop.API.dll"),
            // Relative paths from CLI location
            Path.Combine(AppContext.BaseDirectory, "..", "MLoop.API", "MLoop.API.dll"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "MLoop.API", "MLoop.API.dll"),
        };

        // 2b. Fixed deployment locations are deterministic — first existing wins.
        foreach (var path in searchPaths)
        {
            var fullPath = Path.GetFullPath(path);
            if (File.Exists(fullPath))
            {
                return fullPath;
            }
        }

        // 3. Search development build output with dynamic TFM detection.
        var devRoots = new[]
        {
            // From CLI bin directory: navigate up to solution root
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."),
            // From current working directory
            Directory.GetCurrentDirectory(),
        };

        var devCandidates = new List<string>();
        foreach (var root in devRoots)
        {
            var apiProjectDir = Path.Combine(root, "tools", "MLoop.API", "bin");
            if (!Directory.Exists(apiProjectDir)) continue;

            // Collect every built MLoop.API.dll across all configurations and target frameworks.
            foreach (var config in new[] { "Debug", "Release" })
            {
                var configDir = Path.Combine(apiProjectDir, config);
                if (!Directory.Exists(configDir)) continue;

                // Find net* directories dynamically (net9.0, net10.0, etc.)
                try
                {
                    foreach (var tfmDir in Directory.GetDirectories(configDir, "net*"))
                    {
                        devCandidates.Add(Path.GetFullPath(Path.Combine(tfmDir, "MLoop.API.dll")));
                    }
                }
                catch (IOException)
                {
                    // Directory access error, skip
                }
            }
        }

        // D9: among dev builds, prefer the most recently built — a fresh Release build must win
        // over a stale Debug one. The old "first existing, Debug before Release" order loaded the
        // stale Debug assembly, hiding fixes built into Release, which is why MLOOP_API_PATH exists.
        return NewestExisting(devCandidates, File.Exists, File.GetLastWriteTimeUtc);
    }

    /// <summary>
    /// Returns the existing candidate with the most recent last-write time, or <see langword="null"/>
    /// when none exist. Pure selection policy (filesystem access injected) so the
    /// newest-build-wins rule is unit-testable. <paramref name="exists"/>/<paramref name="lastWriteUtc"/>
    /// default to the real filesystem.
    /// </summary>
    internal static string? NewestExisting(
        IEnumerable<string> candidates,
        Func<string, bool> exists,
        Func<string, DateTime> lastWriteUtc)
    {
        string? best = null;
        var bestTime = DateTime.MinValue;
        foreach (var candidate in candidates)
        {
            if (!exists(candidate)) continue;
            var time = lastWriteUtc(candidate);
            if (best is null || time > bestTime)
            {
                best = candidate;
                bestTime = time;
            }
        }
        return best;
    }
}
