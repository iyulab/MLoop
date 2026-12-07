using System.CommandLine;
using System.Text.Json;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Embedding;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// <c>mloop encoder</c> — the pretrained image and text encoders <c>mloop embed</c> and <c>POST /embed</c> run, kept outside any
/// project (<see cref="EncoderStore"/>).
/// </summary>
public static class EncoderCommand
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

    public static Command Create()
    {
        var command = new Command("encoder", "Manage pretrained image and text encoders. They run for mloop embed and for text columns read through an encoder.");
        command.Subcommands.Add(CreateListCommand());
        command.Subcommands.Add(CreateInstallCommand());
        command.Subcommands.Add(CreateAddCommand());
        command.Subcommands.Add(CreateRemoveCommand());
        return command;
    }

    /// <summary>An installed encoder's identity as JSON, with its license beside it when known (not part of the identity).</summary>
    private static System.Text.Json.Nodes.JsonObject Listing(EncoderDefinition definition)
    {
        var node = JsonSerializer.SerializeToNode(EncoderIdentity.Of(definition), Json)!.AsObject();
        if (EncoderCatalog.LicenseOf(definition) is { } license)
            node["license"] = license;
        return node;
    }

    private static Command CreateListCommand()
    {
        var jsonOption = new Option<bool>("--json") { Description = "Emit the encoder list as JSON to stdout instead of the table" };
        var command = new Command("list", "List installed encoders");
        command.Options.Add(jsonOption);

        command.SetAction(parseResult =>
        {
            var store = new EncoderStore();
            var encoders = store.List();
            var json = parseResult.GetValue(jsonOption);
            using var machineOutput = json ? new JsonOutputScope() : null;
            if (json)
            {
                Console.WriteLine(JsonSerializer.Serialize(new { encoders = encoders.Select(e => Listing(e.Definition)) }, Json));
                return 0;
            }

            if (encoders.Count == 0)
            {
                AnsiConsole.MarkupLine($"[dim]No encoder installed in {Markup.Escape(store.Root)}.[/]");
                AnsiConsole.MarkupLine($"Install one with: [cyan]{Markup.Escape(EncoderCatalog.InstallCommand()!)}[/], or add your own: [cyan]{Markup.Escape("mloop encoder add <encoder.json> --model <model.onnx> [--tokenizer <tokenizer.model>]")}[/]");
                return 0;
            }

            var table = new Table();
            table.AddColumn("ID");
            table.AddColumn("Version");
            table.AddColumn("Dimension");
            table.AddColumn("Input");
            table.AddColumn("License");
            table.AddColumn("SHA-256");
            foreach (var e in encoders)
            {
                var d = e.Definition;
                table.AddRow(Markup.Escape(d.Id), Markup.Escape(d.Version), d.Dimension.ToString(System.Globalization.CultureInfo.InvariantCulture),
                    d.Preprocessing is { } image ? $"{image.CropSize}²" : $"text, {d.Text?.MaxTokens} tokens",
                    Markup.Escape(EncoderCatalog.LicenseOf(d) ?? "-"),
                    Markup.Escape(d.Sha256?[..12] ?? "-"));
            }
            AnsiConsole.Write(table);
            return 0;
        });
        return command;
    }

    private static Command CreateInstallCommand()
    {
        var idArg = new Argument<string>("encoder") { Description = $"The catalog encoder to install ({EncoderCatalog.Ids})" };
        var jsonOption = new Option<bool>("--json") { Description = "Emit the installed encoder's identity as JSON to stdout" };
        var command = new Command("install", "Download a catalog encoder, check its pinned SHA-256 and install it");
        command.Arguments.Add(idArg);
        command.Options.Add(jsonOption);

        command.SetAction(async (parseResult, cancellationToken) =>
        {
            var id = parseResult.GetValue(idArg)!;
            var json = parseResult.GetValue(jsonOption);
            if (EncoderCatalog.Find(id) is not { } entry)
            {
                ErrorConsole.Error(Markup.Escape($"'{id}' is not in the encoder catalog ({EncoderCatalog.Ids}). An encoder of your own is added with: mloop encoder add <encoder.json> --model <model.onnx> [--tokenizer <tokenizer.model>]"));
                return 1;
            }

            using var machineOutput = json ? new JsonOutputScope() : null;
            using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
            var store = new EncoderStore();
            try
            {
                InstalledEncoder installed;
                if (json)
                {
                    installed = await store.InstallAsync(entry, http, cancellationToken: cancellationToken);
                    Console.WriteLine(JsonSerializer.Serialize(new { encoder = EncoderIdentity.Of(installed.Definition) }, Json));
                    return 0;
                }

                installed = await AnsiConsole.Progress()
                    .Columns(new TaskDescriptionColumn(), new ProgressBarColumn(), new PercentageColumn(), new DownloadedColumn())
                    .StartAsync(async context =>
                    {
                        var task = context.AddTask($"Downloading {Markup.Escape(entry.Id)}", maxValue: 1);
                        var progress = new Progress<(long Downloaded, long? Total)>(p =>
                        {
                            if (p.Total is { } total && task.MaxValue != total)
                            {
                                task.MaxValue = total;
                                // The size in the description too: a console that is not a terminal shows the description and
                                // the percentage only, and the download is several hundred megabytes.
                                task.Description = $"Downloading {Markup.Escape(entry.Id)} ({Math.Max(1, total / (1024 * 1024))} MB)";
                            }
                            task.Value = p.Downloaded;
                        });
                        return await store.InstallAsync(entry, http, progress, cancellationToken);
                    });
                AnsiConsole.MarkupLine($"[green]✓[/] Encoder [cyan]{Markup.Escape(installed.Definition.Id)}[/] installed " +
                                       $"({installed.Definition.Dimension} dimensions, SHA-256 {installed.Definition.Sha256![..12]}…) in {Markup.Escape(store.Root)}");
                return 0;
            }
            catch (Exception ex) when (ex is HttpRequestException or IOException or InvalidDataException or UnauthorizedAccessException
                                         or TaskCanceledException { CancellationToken.IsCancellationRequested: false })
            {
                ErrorConsole.Error(Markup.Escape($"Encoder '{entry.Id}' was not installed: {ex.Message}"));
                return 1;
            }
        });
        return command;
    }

    private static Command CreateAddCommand()
    {
        var definitionArg = new Argument<string>("definition") { Description = "The encoder's definition (encoder.json)" };
        var modelOption = new Option<string>("--model") { Description = "The encoder's ONNX graph", Required = true };
        var tokenizerOption = new Option<string?>("--tokenizer") { Description = "A text encoder's tokenizer model (SentencePiece .model)" };
        var command = new Command("add", "Install an encoder from its definition and ONNX graph (and, for text, its tokenizer model)");
        command.Arguments.Add(definitionArg);
        command.Options.Add(modelOption);
        command.Options.Add(tokenizerOption);

        command.SetAction(parseResult =>
        {
            var definitionPath = parseResult.GetValue(definitionArg)!;
            var modelPath = parseResult.GetValue(modelOption)!;
            try
            {
                var definition = EncoderStore.ReadDefinition(definitionPath);
                // A definition that cannot run is refused by Add with its own message; the graph is looked at only once it could.
                var graph = definition.Problem() is null && File.Exists(modelPath) ? EncoderGraphCheck.Check(definition, modelPath) : null;
                if (graph?.Problem is { } problem)
                {
                    ErrorConsole.Error(Markup.Escape($"Encoder '{definition.Id}' was not installed: {problem}."));
                    return 1;
                }
                var installed = new EncoderStore().Add(definition, modelPath, parseResult.GetValue(tokenizerOption));
                AnsiConsole.MarkupLine($"[green]✓[/] Encoder [cyan]{Markup.Escape(installed.Definition.Id)}[/] installed " +
                                       $"({installed.Definition.Dimension} dimensions, SHA-256 {installed.Definition.Sha256![..12]}…)");
                if (graph?.NotChecked is { } skipped)
                    AnsiConsole.MarkupLine($"[yellow]The graph's input and output were not checked against the definition:[/] {Markup.Escape(skipped)}");
                return 0;
            }
            catch (Exception ex) when (ex is IOException or JsonException or InvalidDataException or ArgumentException or InvalidOperationException or UnauthorizedAccessException)
            {
                ErrorConsole.Error(Markup.Escape(ex.Message));
                return 1;
            }
        });
        return command;
    }

    private static Command CreateRemoveCommand()
    {
        var idArg = new Argument<string>("encoder") { Description = "The encoder to remove" };
        var command = new Command("remove", "Remove an installed encoder");
        command.Arguments.Add(idArg);

        command.SetAction(parseResult =>
        {
            var id = parseResult.GetValue(idArg)!;
            if (new EncoderStore().Remove(id))
                AnsiConsole.MarkupLine($"[green]✓[/] Encoder {Markup.Escape(id)} removed");
            else
                AnsiConsole.MarkupLine($"[dim]Encoder {Markup.Escape(id)} is not installed[/]");
            return 0;
        });
        return command;
    }
}
