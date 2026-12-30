using System.CommandLine;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Serialization;
using MLoop.CLI.Infrastructure.Diagnostics;
using MLoop.Core.Data;
using MLoop.Core.Evaluation;
using MLoop.Core.Models;
using MLoop.Core.Storage;
using MLoop.Core.Training;
using MLoop.Ops;
using MLoop.Ops.Configuration;
using MLoop.Ops.FileSystem;
using Spectre.Console;

namespace MLoop.CLI.Commands;

/// <summary>
/// mloop init - Initializes a new MLoop project with multi-model support
/// </summary>
public static class InitCommand
{

    /// <summary>
    /// The task types a new project can be scaffolded for — the shared vocabulary, not a copy of
    /// it, so a task added to <see cref="TaskTypes"/> is scaffoldable, validatable and documented
    /// in one edit. The round-trip test reads this same list, which is what makes a new task fail
    /// there rather than in a user's first project.
    /// </summary>
    internal static IReadOnlyList<string> ValidTasks => TaskTypes.All;
    public static Command Create()
    {
        var projectNameArg = new Argument<string>("project-name")
        {
            Description = "Name of the project to create (use '.' for current directory)"
        };

        var taskOption = new Option<string>("--task", "-t")
        {
            Description = $"ML task type ({TaskTypes.Listed})",
            DefaultValueFactory = _ => "binary-classification"
        };

        var nameOption = new Option<string>("--name", "-n")
        {
            Description = $"Initial model name (default: '{ConfigDefaults.DefaultModelName}')",
            DefaultValueFactory = _ => ConfigDefaults.DefaultModelName
        };

        var labelOption = new Option<string>("--label", "-l")
        {
            Description = "Label column name (can be set later in mloop.yaml)",
            DefaultValueFactory = _ => "Label"
        };

        var forceOption = new Option<bool>("--force", "-f")
        {
            Description = "Reinitialize an existing project: rebuild .mloop/ (its scripts/ kept). mloop.yaml and other project files are never overwritten",
            DefaultValueFactory = _ => false
        };

        var jsonOption = new Option<bool>("--json")
        {
            Description = "Emit the created project as JSON to stdout (narration goes to stderr)"
        };

        var command = new Command("init", "Initialize a new ML project with multi-model support");
        command.Arguments.Add(projectNameArg);
        command.Options.Add(taskOption);
        command.Options.Add(nameOption);
        command.Options.Add(labelOption);
        command.Options.Add(forceOption);
        command.Options.Add(jsonOption);

        command.SetAction((parseResult) =>
        {
            var projectName = parseResult.GetValue(projectNameArg)!;
            var task = parseResult.GetValue(taskOption)!;
            var model = parseResult.GetValue(nameOption)!;
            var label = parseResult.GetValue(labelOption)!;
            var force = parseResult.GetValue(forceOption);
            var json = parseResult.GetValue(jsonOption);
            return ExecuteAsync(projectName, task, model, label, force, json);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string projectName,
        string task,
        string modelName,
        string labelColumn,
        bool force,
        bool json = false)
    {
        using var machineOutput = json ? new JsonOutputScope() : null;
        try
        {
            AnsiConsole.MarkupLine($"[blue]Initializing MLoop project:[/] [green]{projectName}[/]");
            AnsiConsole.WriteLine();

            // Validate project name
            if (string.IsNullOrWhiteSpace(projectName))
            {
                ErrorConsole.Error("Project name cannot be empty");
                return 1;
            }

            if (projectName != "." && projectName.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            {
                var offending = projectName
                    .Where(c => Path.GetInvalidFileNameChars().Contains(c))
                    .Distinct();
                ErrorConsole.Error(
                    "Project name contains invalid characters.",
                    $"Remove: {string.Join(" ", offending.Select(c => $"'{c}'"))} — a project name becomes a directory name.");
                return 1;
            }

            // Validate task
            if (!TaskTypes.IsValid(task))
            {
                ErrorConsole.Error($"Invalid task type. Valid options: {TaskTypes.Listed}");
                return 1;
            }

            // Validate model name
            if (!IsValidModelName(modelName))
            {
                // The old message named only the length/character rule, so a name rejected for
                // being one of IsValidModelName's reserved words (e.g. "staging") was told a rule
                // it already satisfied. It also bypassed ErrorConsole entirely — stdout, not
                // stderr, and never reported to MachineOutputScope, so a --json consumer got no
                // signal at all for this failure (worse than the wrong-channel class the
                // fixed, which at least reported the cause).
                ErrorConsole.Error(
                    $"Invalid model name '{modelName}'.",
                    MLoop.Core.Storage.ModelName.DescribeViolation(modelName)
                        ?? "Model name rejected.");
                return 1;
            }

            // For unsupervised tasks, clear default label if user didn't explicitly set one
            // (TrainingRunner.RequiresLabel — single source shared with merge/train/validate).
            if (!TrainingRunner.RequiresLabel(task) && labelColumn == "Label")
                labelColumn = "";

            // Resolve project path (allow "." for current directory)
            var projectPath = projectName == "."
                ? Directory.GetCurrentDirectory()
                : Path.Combine(Directory.GetCurrentDirectory(), projectName);

            var mloopDir = Path.Combine(projectPath, ".mloop");
            var isReinitialize = Directory.Exists(mloopDir);

            // Check if directory/project already exists
            if (projectName != "." && Directory.Exists(projectPath) && !force)
            {
                ErrorConsole.Error(
                    $"Directory '{projectName}' already exists",
                    "Use --force to reinitialize (preserves scripts/)");
                return 1;
            }

            if (isReinitialize && !force)
            {
                ErrorConsole.Error(
                    $"Project already initialized at {projectPath}",
                    "Use --force to reinitialize (preserves scripts/)");
                return 1;
            }

            // Handle reinitialization with script preservation
            string? scriptsBackupPath = null;
            if (isReinitialize && force)
            {
                AnsiConsole.MarkupLine("[yellow]Reinitializing existing project[/]");

                var scriptsDir = Path.Combine(mloopDir, "scripts");
                if (Directory.Exists(scriptsDir))
                {
                    scriptsBackupPath = Path.Combine(Path.GetTempPath(), $"mloop_scripts_backup_{Guid.NewGuid()}");
                    Directory.CreateDirectory(scriptsBackupPath);
                    CopyDirectory(scriptsDir, scriptsBackupPath);
                    AnsiConsole.MarkupLine($"[green]>[/] Backed up scripts/ to temp location");
                }

                Directory.Delete(mloopDir, recursive: true);
                AnsiConsole.MarkupLine($"[green]>[/] Cleaned .mloop directory");
                AnsiConsole.WriteLine();
            }

            var displayName = projectName == "." ? Path.GetFileName(projectPath) : projectName;
            var kept = new List<string>();

            await AnsiConsole.Progress()
                .StartAsync(async ctx =>
                {
                    var progressTask = ctx.AddTask("[green]Setting up project...[/]");

                    var fileSystem = new FileSystemManager();

                    // Step 1: Create directory structure
                    progressTask.Description = "[green]Creating directory structure...[/]";
                    await CreateDirectoryStructure(fileSystem, projectPath, modelName, task, kept);
                    progressTask.Increment(30);

                    // Step 2: Create configuration files
                    progressTask.Description = "[green]Creating configuration files...[/]";
                    await CreateConfigurationFiles(fileSystem, projectPath, displayName, task, modelName, labelColumn, kept);
                    progressTask.Increment(30);

                    // Step 3: Create documentation
                    progressTask.Description = "[green]Creating documentation...[/]";
                    await CreateDocumentation(fileSystem, projectPath, displayName, task, modelName, kept);
                    progressTask.Increment(20);

                    // Step 4: Create .gitignore
                    progressTask.Description = "[green]Creating .gitignore...[/]";
                    await CreateGitIgnore(fileSystem, projectPath, kept);
                    progressTask.Increment(10);

                    // Step 5: Create example extensibility scripts
                    progressTask.Description = "[green]Creating example scripts...[/]";
                    await CreateExampleScripts(fileSystem, projectPath);
                    progressTask.Increment(10);

                    progressTask.Description = "[green]Project initialized![/]";

                    // Restore scripts if this was a reinitialize
                    if (scriptsBackupPath != null && Directory.Exists(scriptsBackupPath))
                    {
                        progressTask.Description = "[green]Restoring scripts...[/]";
                        var scriptsDir = Path.Combine(mloopDir, "scripts");
                        CopyDirectory(scriptsBackupPath, scriptsDir);
                        Directory.Delete(scriptsBackupPath, recursive: true);
                        AnsiConsole.MarkupLine($"[green]>[/] Restored scripts/ directory");
                    }
                });

            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine($"[green]>[/] Project '{displayName}' created successfully!");
            var keptConfiguration = kept.Contains(ProjectConfigFile);
            if (kept.Count > 0)
            {
                AnsiConsole.MarkupLine($"[yellow]>[/] Kept what was already there: {Markup.Escape(string.Join(", ", kept))}");
                if (keptConfiguration)
                    AnsiConsole.MarkupLine($"  [grey]The models, tasks and labels are the ones in the existing {ProjectConfigFile}; --task and --label were not applied.[/]");
            }
            AnsiConsole.WriteLine();

            // Display configuration summary
            var table = new Table()
                .BorderColor(Color.Grey)
                .AddColumn("Setting")
                .AddColumn("Value");

            table.AddRow("Project", Markup.Escape(displayName));
            if (!keptConfiguration)
            {
                table.AddRow("Model", $"[cyan]{modelName}[/]");
                table.AddRow("Task", task);
                table.AddRow("Label Column", Markup.Escape(labelColumn));
            }

            AnsiConsole.Write(table);
            AnsiConsole.WriteLine();

            var isDirectoryBased = DataLoaderFactory.IsDirectoryBased(task);

            AnsiConsole.MarkupLine("[yellow]Next steps:[/]");
            if (projectName != ".")
            {
                AnsiConsole.MarkupLine($"  1. cd {projectName}");
            }
            var isObjectDetection = task.Equals("object-detection", StringComparison.OrdinalIgnoreCase);
            // A task whose runtime has no build here is said now, not after the pictures are in place.
            var noRuntimeHere = MLoop.Core.Runtime.RuntimeRegistry.GetRequiredByTask(task) is { } needed
                && !needed.NuGetPackages.ContainsKey(MLoop.Core.Runtime.PlatformDetector.GetRuntimeIdentifier());
            if (noRuntimeHere && MLoop.Core.Runtime.RuntimeManager.ObstacleFor(task) is { } obstacle)
            {
                WarningConsole.Warn(Markup.Escape($"{obstacle.Message} {obstacle.Hint}"));
            }
            if (IsImageAnomaly(task))
            {
                AnsiConsole.MarkupLine("  2. Place pictures of normal items under datasets/normal/");
                AnsiConsole.MarkupLine("  3. mloop runtime install onnxruntime [cyan]# one-time ONNX Runtime[/]");
                AnsiConsole.MarkupLine("     mloop encoder install dinov2-small [cyan]# one-time image encoder[/]");
                AnsiConsole.MarkupLine("  4. mloop train  [cyan]# Auto-detects datasets/normal/[/]");
            }
            else if (isObjectDetection)
            {
                AnsiConsole.MarkupLine("  2. Edit datasets/coco/annotations.json  [cyan]# COCO format; add images + bounding boxes[/]");
                AnsiConsole.MarkupLine("  3. mloop runtime install torch  [cyan]# one-time TorchSharp runtime[/]");
                AnsiConsole.MarkupLine("  4. mloop train  [cyan]# Auto-detects datasets/coco/[/]");
            }
            else if (isDirectoryBased)
            {
                AnsiConsole.MarkupLine("  2. Place images under datasets/images/<class>/  [cyan]# folder name = label[/]");
                // No install line for a runtime that has no build here: the command could only refuse.
                if (noRuntimeHere)
                {
                    AnsiConsole.MarkupLine("  3. Train on one of the platforms named above  [cyan]# mloop runtime install tf, then mloop train[/]");
                }
                else
                {
                    AnsiConsole.MarkupLine("  3. mloop runtime install tf  [cyan]# one-time TensorFlow CPU runtime (~182MB)[/]");
                    AnsiConsole.MarkupLine("  4. mloop train  [cyan]# Auto-detects datasets/images/[/]");
                }
            }
            else
            {
                AnsiConsole.MarkupLine("  2. Place your training data in datasets/train.csv");
                // "Label" is what init writes when none was given - the placeholder, not a column of the user's file. `train --label`
                // names the real one in the same command that trains.
                AnsiConsole.MarkupLine(labelColumn == "Label"
                    ? "  3. mloop train --label <column>  [cyan]# Auto-detects datasets/train.csv; name your label column here (or as label: in mloop.yaml)[/]"
                    : $"  3. mloop train  [cyan]# Auto-detects datasets/train.csv; the label column is {Markup.Escape(labelColumn)}[/]");
            }
            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine("[grey]Folder structure:[/]");
            foreach (var (path, what) in FolderStructure(modelName, isObjectDetection, isDirectoryBased, IsImageAnomaly(task)))
            {
                AnsiConsole.MarkupLine($"  {Markup.Escape(path)}[cyan]# {Markup.Escape(what)}[/]");
            }
            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine("[grey]Multi-model support:[/]");
            AnsiConsole.MarkupLine("  mloop train --name churn     [cyan]# Train different model[/]");
            AnsiConsole.MarkupLine("  mloop list --name churn      [cyan]# List model experiments[/]");
            AnsiConsole.MarkupLine("  mloop predict --name churn   [cyan]# Predict with specific model[/]");
            AnsiConsole.WriteLine();

            if (json)
            {
                // What the human summary says, as a document: the configuration is the existing
                // mloop.yaml's when it was kept, so the task and label are only claimed otherwise.
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    project = displayName,
                    path = projectPath,
                    reinitialized = isReinitialize,
                    configurationKept = keptConfiguration,
                    model = keptConfiguration ? null : modelName,
                    task = keptConfiguration ? null : task,
                    label = keptConfiguration ? null : labelColumn,
                    kept,
                    warnings = JsonOutputScope.Warnings
                }, new JsonSerializerOptions { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.CamelCase, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull }));
            }

            return 0;
        }
        catch (Exception ex)
        {
            ErrorSuggestions.DisplayError(ex, "init");
            return 1;
        }
    }

    private static async Task CreateDirectoryStructure(
        IFileSystemManager fileSystem,
        string projectPath,
        string modelName,
        string task,
        List<string> kept)
    {
        // Create main project directory
        await fileSystem.CreateDirectoryAsync(projectPath);

        // Create .mloop directory (internal)
        var mloopPath = fileSystem.CombinePath(projectPath, ".mloop");
        await fileSystem.CreateDirectoryAsync(mloopPath);

        // MLOps convention: datasets/ folder for training data
        var datasetsPath = fileSystem.CombinePath(projectPath, ProjectLayout.DatasetsDirectory);
        await fileSystem.CreateDirectoryAsync(datasetsPath);

        // Directory-based tasks read a directory rather than a CSV. Image classification
        // uses datasets/images/<class>/; object detection uses a COCO annotations file under
        // datasets/coco/. Scaffold the appropriate layout plus a README documenting it.
        if (task.Equals("object-detection", StringComparison.OrdinalIgnoreCase))
        {
            var cocoPath = fileSystem.CombinePath(datasetsPath, "coco");
            await fileSystem.CreateDirectoryAsync(cocoPath);
            await WriteIfAbsentAsync(fileSystem, projectPath, kept,
                fileSystem.CombinePath(cocoPath, "annotations.json"),
                "{\n" +
                "  \"images\": [\n" +
                "    { \"id\": 1, \"file_name\": \"img001.jpg\", \"width\": 640, \"height\": 480 }\n" +
                "  ],\n" +
                "  \"annotations\": [\n" +
                "    { \"image_id\": 1, \"category_id\": 1, \"bbox\": [100, 120, 80, 60] }\n" +
                "  ],\n" +
                "  \"categories\": [\n" +
                "    { \"id\": 1, \"name\": \"defect\" }\n" +
                "  ]\n" +
                "}\n");
            await WriteIfAbsentAsync(fileSystem, projectPath, kept,
                fileSystem.CombinePath(cocoPath, "README.txt"),
                "Object detection dataset layout (COCO format):\n\n" +
                "  datasets/coco/\n" +
                "  ├── annotations.json   # COCO: images[], annotations[] (bbox=[x,y,w,h]), categories[]\n" +
                "  ├── img001.jpg\n" +
                "  └── img002.jpg ...\n\n" +
                "Each annotation's bbox is [x, y, width, height] in absolute pixels; MLoop converts it\n" +
                "to the x0 y0 x1 y1 order the trainer expects. file_name is resolved relative to this folder.\n" +
                "Edit annotations.json (the scaffold is a template), then run:\n" +
                "  mloop runtime install torch    # one-time TorchSharp runtime\n" +
                "  mloop train --task object-detection\n\n" +
                "Supported conventional file names: annotations.json, _annotations.coco.json (Roboflow).\n");
        }
        else if (IsImageAnomaly(task))
        {
            var normalPath = fileSystem.CombinePath(datasetsPath, "normal");
            await fileSystem.CreateDirectoryAsync(normalPath);
            await WriteIfAbsentAsync(fileSystem, projectPath, kept,
                fileSystem.CombinePath(normalPath, "README.txt"),
                "Pictures of normal items (subfolders are fine). No label: every picture here is taken as normal,\n" +
                "so keep defective ones out of this folder.\n\n" +
                "Then run:\n" +
                "  mloop runtime install onnxruntime    # one-time ONNX Runtime (the encoder runs on it)\n" +
                "  mloop encoder install dinov2-small   # one-time image encoder\n" +
                "  mloop train datasets/normal --task image-anomaly\n\n" +
                "Supported extensions: .jpg .jpeg .png .bmp .gif\n");
        }
        else if (DataLoaderFactory.IsDirectoryBased(task))
        {
            var imagesPath = fileSystem.CombinePath(datasetsPath, "images");
            await fileSystem.CreateDirectoryAsync(imagesPath);
            await WriteIfAbsentAsync(fileSystem, projectPath, kept,
                fileSystem.CombinePath(imagesPath, "README.txt"),
                "Image classification dataset layout (folder name = class label):\n\n" +
                "  datasets/images/\n" +
                "  ├── OK/   img001.jpg img002.jpg ...\n" +
                "  └── NG/   img101.jpg img102.jpg ...\n\n" +
                "Place each class's images in its own subfolder, then run:\n" +
                "  mloop runtime install tf      # one-time TensorFlow CPU runtime (~182MB)\n" +
                "  mloop train --task image-classification\n\n" +
                "Supported extensions: .jpg .jpeg .png .bmp .gif\n");
        }

        // MLOps convention: models/{modelName}/ folder structure
        var modelPath = fileSystem.CombinePath(projectPath, ExperimentLayout.ModelsDirectory, modelName);
        await fileSystem.CreateDirectoryAsync(fileSystem.CombinePath(modelPath, ExperimentLayout.StagingDirectory));
        await fileSystem.CreateDirectoryAsync(fileSystem.CombinePath(modelPath, ExperimentLayout.ProductionDirectory));

        // Extensibility: scripts/ folder structure for hooks and metrics
        // Initialize hook directories (pre-train, post-train, pre-predict, post-evaluate)
        var hookEngine = new MLoop.Core.Hooks.HookEngine(projectPath, SilentLogger.Instance);
        hookEngine.InitializeDirectories();

        await fileSystem.CreateDirectoryAsync(fileSystem.CombinePath(mloopPath, "scripts", "metrics"));
    }

    private static async Task CreateConfigurationFiles(
        IFileSystemManager fileSystem,
        string projectPath,
        string projectName,
        string task,
        string modelName,
        string labelColumn,
        List<string> kept)
    {
        // Create .mloop/config.json (project metadata)
        var configData = new
        {
            project = projectName,
            version = "1.0",
            created_at = DateTime.UtcNow,
            mloop_version = typeof(InitCommand).Assembly
                .GetCustomAttribute<System.Reflection.AssemblyInformationalVersionAttribute>()
                ?.InformationalVersion ?? typeof(InitCommand).Assembly.GetName().Version?.ToString() ?? "unknown"
        };

        var configPath = fileSystem.CombinePath(projectPath, ".mloop", "config.json");
        await fileSystem.WriteJsonAsync(configPath, configData);

        // Create mloop.yaml with new multi-model schema
        var yamlContent = GetYamlTemplate(projectName, task, modelName, labelColumn);
        var yamlPath = fileSystem.CombinePath(projectPath, ProjectConfigFile);
        await WriteIfAbsentAsync(fileSystem, projectPath, kept, yamlPath, yamlContent);
    }

    private static async Task CreateDocumentation(
        IFileSystemManager fileSystem,
        string projectPath,
        string projectName,
        string task,
        string modelName,
        List<string> kept)
    {
        var readme = $@"# {projectName}

MLoop machine learning project for {task}.

## Quick Start

### 1. Prepare Your Data

Place your training data in `datasets/train.csv`:

```bash
# Your CSV should have:
# - One column for the label (target variable)
# - Other columns as features
```

### 2. Train a Model

```bash
# Train the default model
mloop train --label <your-label-column>

# Train with specific model name
mloop train --name {modelName} --label <your-label-column>
```

### 3. Make Predictions

```bash
# Predict using default model
mloop predict new-data.csv

# Predict using specific model
mloop predict new-data.csv --name {modelName}
```

## Multi-Model Support

MLoop supports multiple models per project. Each model has its own:
- Experiments (staging)
- Production deployment
- Metrics history

```bash
# Train different models for different targets
mloop train --name churn --label Churned --task binary-classification
mloop train --name revenue --label Revenue --task regression

# List experiments per model
mloop list --name churn
mloop list --name revenue

# Promote and predict
mloop promote exp-001 --name churn
mloop predict new-data.csv --name churn
```

## Project Structure

```
{projectName}/
├── .mloop/              # Internal MLoop metadata (gitignored)
│   └── scripts/         # Hooks and custom metrics
├── mloop.yaml           # User configuration
├── datasets/            # Training data (train.csv)
└── models/
    └── {modelName}/
        ├── staging/     # Experimental models (exp-001, exp-002, ...)
        └── production/  # Promoted production model
```

## Configuration

Edit `mloop.yaml` to configure:
- Model definitions (task, label, training settings)
- Default data paths

## Commands

- `mloop init` - Initialize a new project
- `mloop train` - Train a model
- `mloop predict` - Make predictions
- `mloop list` - List experiments
- `mloop promote` - Promote experiment to production
- `mloop evaluate` - Evaluate model performance

## Documentation

For more information, see [MLoop documentation](https://github.com/iyulab/MLoop).
";

        var readmePath = fileSystem.CombinePath(projectPath, "README.md");
        await WriteIfAbsentAsync(fileSystem, projectPath, kept, readmePath, readme);
    }

    private static async Task CreateGitIgnore(IFileSystemManager fileSystem, string projectPath, List<string> kept)
    {
        var gitignore = @"# MLoop user project .gitignore

# .NET Build outputs (if any scripts)
bin/
obj/
*.user
*.suo

# MLoop internal (keep metadata, ignore binaries)
.mloop/cache/
.mloop/.cache/
.mloop/temp/
.mloop/merged/

# Model binaries (large files)
models/*/staging/*/model.zip
models/*/production/model.zip
models/*/staging/*/training.log

# A damaged experiment index, kept beside the rebuilt one for a look
models/*/experiment-index.json.corrupt-*

# Prediction outputs
predictions/

# OS
.DS_Store
Thumbs.db
*.swp
";

        var gitignorePath = fileSystem.CombinePath(projectPath, ".gitignore");
        await WriteIfAbsentAsync(fileSystem, projectPath, kept, gitignorePath, gitignore);
    }

    private static async Task CreateExampleScripts(IFileSystemManager fileSystem, string projectPath)
    {
        // Create example hook README
        var hookReadme = @"# MLoop Hooks

Hooks run at lifecycle points. Put each hook in the folder of its stage — `pre-train/` and
`post-train/` (run by `mloop train`), `pre-predict/` (`mloop predict`), `post-evaluate/`
(`mloop evaluate`) — not in this folder itself: a file here runs at no stage.
`mloop new hook <name> pre-train` writes one.

## Example Hook

```csharp
using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using MLoop.Extensibility.Hooks;

public class DataValidationHook : IMLoopHook
{
    public string Name => ""Data Validation"";

    public Task<HookResult> ExecuteAsync(HookContext ctx)
    {
        // The pre-train stage reads a file: its path is in the hook's metadata.
        var dataFile = ctx.GetMetadata<string>(""DataFile"", """");
        var rowCount = File.Exists(dataFile)
            ? File.ReadLines(dataFile).Count(line => !string.IsNullOrWhiteSpace(line)) - 1   // minus the header
            : 0;

        if (rowCount < 100)
            return Task.FromResult(HookResult.Abort($""Insufficient data: {rowCount} rows, need at least 100""));

        ctx.Logger.Info($""Data validation passed: {rowCount} rows"");
        return Task.FromResult(HookResult.Continue());
    }
}
```

## Usage

1. Create a new .cs file in the folder of its stage
2. Implement the `IMLoopHook` interface
3. Run the command of that stage - hooks are compiled and run there

See the Extensibility section of the MLoop guide (docs/GUIDE.md).
";

        var hookReadmePath = fileSystem.CombinePath(projectPath, ".mloop", "scripts", "hooks", "README.md");
        await fileSystem.WriteTextAsync(hookReadmePath, hookReadme);

        // Create example metric README
        var metricReadme = @"# MLoop Custom Metrics

Place your custom metric scripts in this directory, one metric per file. After training, each is computed over the
held-out rows and recorded with the run's metrics (metrics.json, the results table, `mloop list --json`).

## Example Metric

```csharp
using System.Threading.Tasks;
using MLoop.Extensibility.Metrics;

public class ProfitMetric : IMLoopMetric
{
    public string Name => ""expected_profit"";
    public string Description => ""100 per true positive, -50 per false positive"";

    public Task<MetricResult> CalculateAsync(MetricContext ctx)
    {
        var predicted = (bool[])ctx.Predictions;   // binary-classification: bool[]
        var actual = (bool[])ctx.Labels;
        double profit = 0;
        for (var i = 0; i < predicted.Length; i++)
            if (predicted[i]) profit += actual[i] ? 100 : -50;
        return Task.FromResult(new MetricResult { Name = Name, Value = profit });
    }
}
```

`Predictions` / `Labels`: `bool[]` for binary-classification, `int[]` class indices for
multiclass-classification, `float[]` for regression.

See the Extensibility section of the MLoop guide (docs/GUIDE.md).
";

        var metricReadmePath = fileSystem.CombinePath(projectPath, ".mloop", "scripts", "metrics", "README.md");
        await fileSystem.WriteTextAsync(metricReadmePath, metricReadme);
    }

    internal static string GetYamlTemplate(string projectName, string task, string modelName, string labelColumn)
    {
        // Task→primary-metric mapping lives in the shared TaskMetadata source of truth so the
        // yaml example, the promotion gate, and AutoML all agree. Tasks without a
        // canonical metric (object detection, unknown) defer to "auto".
        // A classifier is written as `auto`: its search then optimizes AUC / log-loss (MetricNames.SearchObjective),
        // which finds better models by accuracy too; promotion judges on TaskMetadata.AutoMetric (AUC for binary).
        var searchObjective = MetricNames.SearchObjective(task, MetricNames.Auto);
        var metricExample = searchObjective is null ? TaskMetadata.PrimaryMetricOrAuto(task) : MetricNames.Auto;
        var metricNote = searchObjective is null
            ? ""
            : $"\n      # auto: the search optimizes {searchObjective}; promotion is judged on {TaskMetadata.AutoMetric(task) ?? MetricNames.Auto}. Name a metric to optimize that one.";

        var taskSpecificFields = task switch
        {
            "forecasting" => "\n    horizon: 10",
            "panel-forecasting" => "\n    horizon: 14\n    panel:\n      series: [store]   # the columns that name a series\n      time: date        # the column of the dates\n      # known_ahead: [promo]   # columns known for the dates forecast",
            "ranking" => "\n    group_column: query_id",
            "recommendation" => "\n    user_column: user_id\n    item_column: item_id",
            "clustering" => "\n    # num_clusters: auto",
            "anomaly-detection" => "\n    # contamination: 0.05   # the share of the training rows called anomalous (above 0, below 0.5); the threshold is placed so that this share of them score above it",
            "time-series-anomaly" => "\n    # anomaly_threshold: 0.3   # flag a point whose score passes this (above 0, below 1); lower finds smaller spikes and flags more ordinary points",
            _ => ""
        };

        return $@"# MLoop Project Configuration
# Multi-model MLOps with minimal cost

project: {projectName}

# Model definitions
# Each model has its own experiment namespace and production slot
models:
  {modelName}:
    task: {task}
    label: {labelColumn}{taskSpecificFields}
    description: Default model for {task}
    training:
      # time_limit_seconds: 300   # optional — omit to let mloop auto-estimate the training
      #                             time from data size ([30, 1800]s). Set a fixed value to override.
      metric: {metricExample}{metricNote}
      test_split: 0.2

# Add more models as needed:
# models:
#   churn:
#     task: binary-classification
#     label: Churned
#   revenue:
#     task: regression
#     label: Revenue

# Default data paths
data:
  train: datasets/train.csv
  test: datasets/test.csv
";
    }

    /// <summary>
    /// The directories a new project is told about, each already padded to the column its comment
    /// starts in.
    /// </summary>
    /// <remarks>
    /// The padding is computed from the widest path rather than written into the strings. Two of
    /// these paths carry the model's name, so a literal column only ever lines up for one name —
    /// <c>--name churn</c> moved every comment three characters left — and the default it was
    /// written for was one character out to begin with.
    /// </remarks>
    internal static (string Path, string What)[] FolderStructure(
        string modelName, bool isObjectDetection, bool isDirectoryBased, bool isImageAnomaly = false)
    {
        (string Path, string What)[] folders =
        [
            isImageAnomaly
                ? ($"{ProjectLayout.DatasetsDirectory}/normal/", "Pictures of normal items")
                : isObjectDetection
                ? ($"{ProjectLayout.DatasetsDirectory}/coco/", "COCO annotations.json + images")
                : isDirectoryBased
                    ? ($"{ProjectLayout.DatasetsDirectory}/images/<class>/", "Training images (folder = label)")
                    : ($"{ProjectLayout.DatasetsDirectory}/", $"Training data ({ProjectLayout.TrainFileName})"),
            ($"{ExperimentLayout.ModelsDirectory}/{modelName}/{ExperimentLayout.StagingDirectory}/", "Experimental models"),
            ($"{ExperimentLayout.ModelsDirectory}/{modelName}/{ExperimentLayout.ProductionDirectory}/", "Promoted production model"),
        ];

        var column = folders.Max(f => f.Path.Length) + 1;
        return [.. folders.Select(f => (f.Path.PadRight(column), f.What))];
    }

    private static bool IsImageAnomaly(string task) =>
        string.Equals(MLoop.Core.Models.TaskTypes.Canonical(task), "image-anomaly", StringComparison.Ordinal);

    // The rule itself lives in MLoop.Core.Storage.ModelName — a model name is a directory name, so
    // Ops and the API need the same answer and cannot reach into the CLI.
    internal static bool IsValidModelName(string name) => MLoop.Core.Storage.ModelName.IsValid(name);

    /// <summary>The project configuration file, at the project root.</summary>
    private const string ProjectConfigFile = "mloop.yaml";

    /// <summary>
    /// Writes a scaffold file only where none exists, and records the one it left alone.
    /// </summary>
    /// <remarks>
    /// <c>init .</c> runs where a project's files may already be — a cloned repository carries its
    /// <c>mloop.yaml</c>, README and <c>.gitignore</c> but not the <c>.mloop/</c> marker, and a dataset
    /// folder may hold real COCO annotations. Overwriting them replaced the project's own models, tasks
    /// and labels with a template's, without a word. <c>--force</c> rebuilds <c>.mloop/</c>; it does not
    /// reach the user's files either — deleting one is how to get the template back.
    /// </remarks>
    private static async Task WriteIfAbsentAsync(
        IFileSystemManager fileSystem, string projectPath, List<string> kept, string path, string content)
    {
        if (fileSystem.FileExists(path))
        {
            kept.Add(Path.GetRelativePath(projectPath, path).Replace(Path.DirectorySeparatorChar, '/'));
            return;
        }
        await fileSystem.WriteTextAsync(path, content);
    }

    private static void CopyDirectory(string sourceDir, string destDir)
        => MLoop.Ops.Services.FilePromotionManager.CopyDirectory(sourceDir, destDir);
}
