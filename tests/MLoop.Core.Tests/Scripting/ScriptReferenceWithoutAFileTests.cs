using System.Reflection;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using MLoop.Core.Scripting;

namespace MLoop.Core.Tests.Scripting;

/// <summary>
/// A script compiles against the assemblies the tool runs on. In a single-file executable those assemblies are inside the
/// bundle and have no file (<see cref="Assembly.Location"/> is empty); an assembly loaded from bytes is the same case
/// inside a test process, where every other assembly has a file and the case cannot otherwise be seen.
/// </summary>
public class ScriptReferenceWithoutAFileTests
{
    private static Assembly LoadedFromBytes()
    {
        var library = CSharpCompilation.Create(
            "BundledLibrary_" + Guid.NewGuid().ToString("N"),
            [CSharpSyntaxTree.ParseText("namespace Bundled { public static class Thing { public static int Two => 2; } }")],
            ScriptLoader.GetMetadataReferences(typeof(object).Assembly),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var bytes = new MemoryStream();
        Assert.True(library.Emit(bytes).Success);
        return Assembly.Load(bytes.ToArray());
    }

    [Fact]
    public void An_assembly_without_a_file_is_referenced_from_its_metadata_in_memory()
    {
        var bundled = LoadedFromBytes();
        Assert.Equal("", bundled.Location);

        var script = CSharpCompilation.Create(
            "Script",
            [CSharpSyntaxTree.ParseText("public class UsesIt { public int Value => Bundled.Thing.Two; }")],
            ScriptLoader.GetMetadataReferences(typeof(object).Assembly, bundled),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));

        var errors = script.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).ToList();
        Assert.True(errors.Count == 0, string.Join("\n", errors));
    }

    [Fact]
    public void Every_assembly_given_yields_a_reference()
    {
        // Before, an assembly with no file was looked up in the runtime directory and, not found there, left out.
        var references = ScriptLoader.GetMetadataReferences(typeof(object).Assembly, LoadedFromBytes()).ToList();

        Assert.Equal(2, references.Count);
    }
}
