using MLoop.CLI.Commands;
using MLoop.CLI.Infrastructure.Update;

namespace MLoop.Tests.Infrastructure.Update;

public class InstallDetectorTests
{
    [Fact]
    public void GetRuntimeIdentifier_ReturnsValidFormat()
    {
        var rid = InstallDetector.GetRuntimeIdentifier();

        Assert.NotNull(rid);
        Assert.Contains("-", rid); // e.g., "win-x64", "linux-arm64"
    }

    [Fact]
    public void GetRuntimeIdentifier_StartsWithKnownOs()
    {
        var rid = InstallDetector.GetRuntimeIdentifier();

        var os = rid.Split('-')[0];
        Assert.Contains(os, new[] { "win", "osx", "linux" });
    }

    [Fact]
    public void GetRuntimeIdentifier_EndsWithKnownArch()
    {
        var rid = InstallDetector.GetRuntimeIdentifier();

        var arch = rid.Split('-')[1];
        Assert.Contains(arch, new[] { "x64", "arm64" });
    }

    [Fact]
    public void ATestRun_IsABuildOutput() => Assert.Equal(InstallMethod.SourceBuild, InstallDetector.Detect().Method);

    [Fact]
    public void ADotnetTool_IsKnownByItsStore_WhateverItsFolderIsCalled()
    {
        var root = Path.Combine(Path.GetTempPath(), "a home");
        var global = Path.Combine(root, ".dotnet", "tools");
        var elsewhere = Path.Combine(root, "my tools");
        string Store(string folder) => Path.Combine(folder, ".store", "mloop", "0.55.0", "mloop", "0.55.0", "tools", "net10.0", "any") + Path.DirectorySeparatorChar;

        var globalInstall = InstallDetector.Detect(Store(global), singleFile: false, [global]);
        var toolPathInstall = InstallDetector.Detect(Store(elsewhere), singleFile: false, [global]);

        Assert.Equal(("dotnet-tool", "dotnet tool update --global mloop"), (globalInstall.Name, globalInstall.UpdateCommand));
        Assert.Equal(InstallMethod.DotnetTool, toolPathInstall.Method);
        Assert.Equal(("dotnet-tool-path", elsewhere), (toolPathInstall.Name, toolPathInstall.ToolFolder));
        Assert.Equal(["tool", "update", "--tool-path", elsewhere, "mloop"], toolPathInstall.DotnetArguments!);
        Assert.Equal($"dotnet tool update --tool-path \"{elsewhere}\" mloop", toolPathInstall.UpdateCommand);
    }

    [Fact]
    public void AManifestTool_ABinary_AndABuildOutput_AreToldApart()
    {
        var package = Path.Combine(Path.GetTempPath(), ".nuget", "packages", "mloop", "0.55.0", "tools", "net10.0", "any") + Path.DirectorySeparatorChar;
        var folder = Path.Combine(Path.GetTempPath(), "bin") + Path.DirectorySeparatorChar;

        Assert.Equal(InstallMethod.LocalTool, InstallDetector.Detect(package, singleFile: false, []).Method);
        Assert.Equal(InstallMethod.StandaloneBinary, InstallDetector.Detect(folder, singleFile: true, []).Method);
        Assert.Equal(InstallMethod.SourceBuild, InstallDetector.Detect(folder, singleFile: false, []).Method);
    }

    [Fact]
    public void AFolderThatCarriesTheRuntime_IsKnown_AndItsServerRunsWithoutDotnet()
    {
        var folder = Directory.CreateTempSubdirectory("mloop-carried-").FullName;
        try
        {
            var api = Path.Combine(folder, "MLoop.API.dll");
            var program = Path.Combine(folder, OperatingSystem.IsWindows() ? "MLoop.API.exe" : "MLoop.API");
            File.WriteAllText(program, "");
            Assert.Equal(("dotnet", api), (ServeCommand.HowToRun(api).Program, ServeCommand.HowToRun(api).Arguments.Single()));

            File.WriteAllText(Path.Combine(folder, "libhostfxr.so"), "");

            var installation = InstallDetector.Detect(folder + Path.DirectorySeparatorChar, singleFile: false, []);
            Assert.Equal((InstallMethod.SelfContained, "self-contained", null), (installation.Method, installation.Name, installation.UpdateCommand));
            Assert.Equal(program, ServeCommand.HowToRun(api).Program);
            Assert.Empty(ServeCommand.HowToRun(api).Arguments);
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }
}
