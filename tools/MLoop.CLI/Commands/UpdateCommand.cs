using System.CommandLine;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.CLI.Infrastructure.Update;
using Spectre.Console;

namespace MLoop.CLI.Commands;

public static class UpdateCommand
{
    private const string ReleaseNotes = "https://github.com/iyulab/MLoop/blob/main/CHANGELOG.md";

    public static Command Create()
    {
        var checkOption = new Option<bool>("--check")
        {
            Description = "Check for updates without installing",
            DefaultValueFactory = _ => false
        };
        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit the versions, how this copy was installed and the command that updates it as JSON to stdout. Progress and narration go to stderr."
        };

        var command = new Command("update", "Check for and install MLoop CLI updates");
        command.Options.Add(checkOption);
        command.Options.Add(jsonOption);

        command.SetAction(async (parseResult) =>
        {
            var json = parseResult.GetValue(jsonOption);
            using var machineOutput = json ? new JsonOutputScope() : null;
            return await ExecuteAsync(parseResult.GetValue(checkOption), json);
        });

        return command;
    }

    /// <summary>What <c>mloop update --json</c> answers. <c>updated</c> is there only when an update was asked for, not with <c>--check</c>.</summary>
    internal sealed record Answer(string CurrentVersion, string LatestVersion, bool UpdateAvailable, string Install, string? Command, bool? Updated);

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private const string SelfContainedTip = "Unpack the new version's archive in place of this folder: https://github.com/iyulab/MLoop/releases/latest";

    private static int SelfContained()
    {
        ErrorConsole.Error("This copy of mloop is a folder with its own .NET runtime, which mloop does not replace file by file.", SelfContainedTip);
        return 1;
    }

    /// <summary>
    /// Returns the process exit code: <c>0</c> when the check or the update succeeded, non-zero
    /// when the version could not be checked or the update did not install.
    /// </summary>
    /// <remarks>
    /// `mloop update` is the command most often written into a provisioning script or a scheduled job, where the exit code is the
    /// only thing read — a self-update that did not happen must not look like one that did.
    /// </remarks>
    internal static async Task<int> ExecuteAsync(bool checkOnly, bool json = false)
    {
        var installation = DetectInstall();
        AnsiConsole.MarkupLine("[blue]Checking for updates...[/]");

        if (installation.Method == InstallMethod.SourceBuild)
        {
            ErrorConsole.Error("This copy of mloop is a build output, not an installation, so there is nothing to update.",
                "Install the published tool: dotnet tool install --global mloop");
            return 1;
        }

        var check = await UpdateChecker.AskForLatestAsync(installation);
        if (check.Info is not { } info)
        {
            ErrorConsole.Error(Markup.Escape(check.Failure!), Markup.Escape(check.Tip!));
            return 1;
        }

        int Done(bool? updated)
        {
            if (json)
                Console.WriteLine(JsonSerializer.Serialize(new Answer(info.CurrentVersion, info.LatestVersion, info.UpdateAvailable,
                    installation.Name, installation.UpdateCommand, updated), JsonOptions));
            return 0;
        }

        AnsiConsole.MarkupLine($"  Current version: [grey]{info.CurrentVersion}[/]");
        AnsiConsole.MarkupLine($"  Latest version:  [green]{info.LatestVersion}[/]");

        if (!info.UpdateAvailable)
        {
            AnsiConsole.MarkupLine("[green]You are running the latest version.[/]");
            return Done(checkOnly ? null : false);
        }

        if (checkOnly)
        {
            AnsiConsole.MarkupLine($"[yellow]A new version (v{info.LatestVersion}) is available![/]");
            AnsiConsole.MarkupLine(installation.Method switch
            {
                InstallMethod.LocalTool => $"Update it where its tool manifest is: [blue]{installation.UpdateCommand}[/]",
                InstallMethod.SelfContained => SelfContainedTip,
                _ => "Run [blue]mloop update[/] to install the update."
            });
            return Done(null);
        }

        var exitCode = installation.Method switch
        {
            InstallMethod.DotnetTool => await UpdateViaDotnetToolAsync(installation, info),
            InstallMethod.StandaloneBinary => await UpdateViaStandaloneBinaryAsync(info.LatestVersion),
            InstallMethod.SelfContained => SelfContained(),
            // The version a repository pins is its manifest's to say, and which manifest this copy was run from is not known here.
            _ => LocalTool(installation)
        };
        if (exitCode != 0)
            return exitCode;

        AnsiConsole.MarkupLine($"[green]Updated {info.CurrentVersion} → {info.LatestVersion}[/]");
        AnsiConsole.MarkupLine($"[grey]What changed: {ReleaseNotes}[/]");
        return Done(true);
    }

    /// <summary>How the running copy was installed — a seam, so a test chooses the path the update takes.</summary>
    internal static Func<Installation> DetectInstall { get; set; } = InstallDetector.Detect;

    /// <summary>The command that updates a dotnet tool install — a seam, so a test runs a harmless one and sees both outcomes.</summary>
    internal static Func<Installation, (string FileName, IReadOnlyList<string> Arguments)> ToolUpdateCommand { get; set; }
        = installation => (DotnetHost(), installation.DotnetArguments!);

    /// <summary><c>dotnet</c> from the PATH, or the one a tool finds its runtime in when the PATH has none.</summary>
    private static string DotnetHost()
    {
        var name = OperatingSystem.IsWindows() ? "dotnet.exe" : "dotnet";
        var onPath = (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Any(folder => File.Exists(Path.Combine(folder, name)));
        return !onPath && Environment.GetEnvironmentVariable("DOTNET_ROOT") is { Length: > 0 } root && File.Exists(Path.Combine(root, name))
            ? Path.Combine(root, name)
            : "dotnet";
    }

    private static int LocalTool(Installation installation)
    {
        ErrorConsole.Error("This copy of mloop belongs to a tool manifest (dotnet-tools.json), which says what version it is.",
            $"Update it in the folder of that manifest: {installation.UpdateCommand}");
        return 1;
    }

    private static async Task<int> UpdateViaDotnetToolAsync(Installation installation, UpdateInfo info)
    {
        var (fileName, arguments) = ToolUpdateCommand(installation);
        AnsiConsole.MarkupLine("[blue]Updating via dotnet tool...[/]");

        Process? process;
        try
        {
            if (OperatingSystem.IsWindows())
                UpdateChecker.ReleaseRunningFiles(installation.ToolFolder!);
            process = Process.Start(new ProcessStartInfo(fileName, arguments)
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false
            });
        }
        catch (System.ComponentModel.Win32Exception)
        {
            // The program is not on PATH: Process.Start throws rather than returning null, which used to end `mloop update` in a stack trace.
            process = null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            ErrorConsole.Error(Markup.Escape($"The files of mloop in {installation.ToolFolder} cannot be replaced: {ex.Message}"),
                Markup.Escape($"Close other running copies of mloop, then run: {installation.UpdateCommand}"));
            return 1;
        }

        if (process is null)
        {
            ErrorConsole.Error(
                Markup.Escape($"Failed to start '{fileName}'."),
                Markup.Escape($"Check that the .NET SDK is on PATH, then run: {installation.UpdateCommand}"));
            return 1;
        }

        using (process)
        {
            var output = process.StandardOutput.ReadToEndAsync();
            var error = process.StandardError.ReadToEndAsync();
            await process.WaitForExitAsync();

            if (process.ExitCode != 0)
            {
                // dotnet says on either stream why it did not update
                var said = string.Join(' ', new[] { await error, await output }.Select(t => t.Trim()).Where(t => t.Length > 0));
                ErrorConsole.Error($"Update failed (dotnet tool update exited {process.ExitCode}).",
                    Markup.Escape($"Run it yourself: {installation.UpdateCommand}{(said.Length == 0 ? "" : $" — it said: {said}")}"));
                return process.ExitCode;
            }
        }

        // dotnet succeeds without changing anything when the package sources this machine is set up with do not have the new version.
        if (InstalledVersion(installation.ToolFolder) is { } installed && UpdateChecker.CompareVersions(installed, info.LatestVersion) < 0)
        {
            ErrorConsole.Error($"dotnet tool update finished, but mloop is still {installed}.",
                Markup.Escape($"The package sources of this machine do not offer {info.LatestVersion} (dotnet nuget list source). "
                    + $"Try: {installation.UpdateCommand} --version {info.LatestVersion} --add-source https://api.nuget.org/v3/index.json"));
            return 1;
        }
        return 0;
    }

    /// <summary>The version a tool folder holds now, from its store; null when it cannot be told.</summary>
    private static string? InstalledVersion(string? toolFolder)
    {
        var store = toolFolder is null ? null : Path.Combine(toolFolder, ".store", "mloop");
        return store is not null && Directory.Exists(store) && Directory.GetDirectories(store) is [var only] ? Path.GetFileName(only) : null;
    }

    private static async Task<int> UpdateViaStandaloneBinaryAsync(string version)
    {
        var rid = InstallDetector.GetRuntimeIdentifier();
        var ext = rid.StartsWith("win", StringComparison.Ordinal) ? ".exe" : "";
        var tempPath = Path.Combine(Path.GetTempPath(), $"mloop-update-{Guid.NewGuid():N}{ext}");

        try
        {
            await AnsiConsole.Progress()
                .StartAsync(async ctx =>
                {
                    var task = ctx.AddTask($"[blue]Downloading mloop-{rid}{ext}[/]");

                    await UpdateChecker.DownloadLatestBinaryAsync(version, rid, tempPath,
                        (downloaded, total) =>
                        {
                            if (total.HasValue && total.Value > 0)
                            {
                                task.MaxValue = total.Value;
                                task.Value = downloaded;
                            }
                        });

                    task.StopTask();
                });

            AnsiConsole.MarkupLine("[blue]Replacing executable...[/]");
            UpdateChecker.ReplaceExecutable(tempPath);
            return 0;
        }
        catch (RequestLimitException ex)
        {
            ErrorConsole.Error(Markup.Escape(ex.Message), Markup.Escape(ex.Tip));
            return 1;
        }
        catch (UnverifiedDownloadException ex)
        {
            ErrorConsole.Error(Markup.Escape(ex.Message),
                "Run 'mloop update' again; if it repeats, something on the way (a proxy, a gateway) changes the file. By hand: https://github.com/iyulab/MLoop/releases");
            return 1;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "update");
            return 1;
        }
        finally
        {
            try { File.Delete(tempPath); } catch (IOException) { }
        }
    }
}
