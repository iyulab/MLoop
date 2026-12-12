using MLoop.Ops;
using Spectre.Console;

namespace MLoop.CLI.Infrastructure.Diagnostics;

/// <summary>
/// The single seam a training warning goes through, mirroring <see cref="ErrorConsole"/> for the
/// non-fatal channel. A warning renders as a <c>Warning:</c> line for a human and, in machine mode,
/// is reported as a <c>warning</c> event (<c>train</c>'s stream) or kept for the command's document
/// (<see cref="JsonOutputScope.Warnings"/>) — from one call site, so the audiences cannot drift.
/// </summary>
/// <remarks>
/// <para>
/// Warnings deliberately stay on <b>stdout</b>, unlike errors. A successful run must leave stderr
/// empty — consumers read any stderr as a failure signal (the other half of the 0.28.0 channel
/// contract) — and a warning is by definition something the run recovered from.
/// </para>
/// <para>
/// Before this seam existed, warnings were raised from scattered <c>Console.WriteLine("[Warning] …")</c>
/// and Spectre <c>[yellow]Warning:[/]</c> calls across three assemblies. In machine mode all of those
/// are silenced with the rest of the narration, so a <c>--json</c> consumer saw <em>fewer</em>
/// warnings than a human at the terminal — and the downstream consumer had already declared they
/// will not parse <c>[Warning]</c> prose out of a captured stream.
/// </para>
/// </remarks>
public static class WarningConsole
{
    /// <summary>
    /// <see cref="Warn(string)"/> from <c>$"…"</c>: the literal is markup, each interpolated value is text
    /// (<see cref="MarkupText"/>) — a path or name with brackets is shown as given.
    /// </summary>
    public static void Warn(MarkupText markup) => Warn(markup.ToString());

    /// <summary>
    /// <see cref="Warn(string)"/> for a sentence that is text, not markup — one written by MLoop.Core, which knows no console, and passed
    /// where it asks for a sink (a changed production model, <c>ScoringModel.Load</c>).
    /// </summary>
    public static void WarnText(string text) => Warn(Markup.Escape(text));

    /// <summary>
    /// Renders a <c>Warning:</c> line (ambient console — silenced in machine mode) and reports the
    /// same text as a <c>warning</c> event when a machine-output scope is active.
    /// <paramref name="markup"/> is Spectre markup, used as given — a string built elsewhere escapes its user data with
    /// <see cref="Markup.Escape"/>; <c>$"…"</c> goes to <see cref="Warn(MarkupText)"/>, which does.
    /// </summary>
    public static void Warn(string markup)
    {
        markup = Notices.WithoutOwnWarningSign(markup);
        Show(markup);
        Notices.Record(Plain(markup));
    }

    /// <summary>The warning as this process's reader gets it: where <see cref="Notices"/> sends what the libraries warn of.</summary>
    internal static void Show(string markup)
    {
        AnsiConsole.MarkupLine($"[yellow]Warning:[/] {markup}");
        MachineOutputScope.ReportWarning(markup);
        JsonOutputScope.ReportWarning(markup);
    }

    private static string Plain(string markup)
    {
        try { return Markup.Remove(markup); }
        catch (InvalidOperationException) { return markup; } // not valid markup — kept verbatim
    }
}
