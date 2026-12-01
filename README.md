# agents

## Abstract

`agents` is a Go library for defining, versioning, and running reusable AI agents. It brings prompts, input templates, output formats, model settings, and tools together in agent definitions, with a runner that renders inputs and calls configured providers. A registry and optional GORM-backed storage support reuse and versioned changes, while prompt guards, execution metadata, and optional logging support integration into applications. The library was extracted from the commercial [Rolling Meals](https://rollingmeals.de) project after OpenAI announced the discontinuation of prompt objects. It is developed in the [wswag/agents repository](https://github.com/wswag/agents) and distributed as the Go module `github.com/wswag/agents`.

## Define an agent

Keep each agent definition in its own file so its prompt and configuration are easy to find and maintain. For this example, create a Go module, install the library with `go get github.com/wswag/agents`, and add `agent.go`:

```go
package main

import "github.com/wswag/agents"

// IdeaAgentStartToken supplies the fields used by the input template.
type IdeaAgentStartToken struct {
    Subject string
}

// IdeaAgentResult is the JSON response produced by the blog idea agent.
type IdeaAgentResult struct {
    Title string `json:"title"`
}

// IdeaAgent defines a reusable agent for suggesting blog topics.
func IdeaAgent() agents.Agent {
    return agents.Agent{
        Key:           "blog-idea", // Stable identifier used by the registry.
        Model:         "gpt-4.1-mini", // Language model used for execution.
        SystemPrompt:  "Suggest one useful blog topic.", // Instructions defining the task.
        InputTemplate: "Subject: {{.Subject}}", // Renders the input object into the user message.
        OutputSchema:  `Return only JSON in the form {"title":"..."}.`, // Expected response format.
    }
}
```

Explicitly declaring `IdeaAgentStartToken` and `IdeaAgentResult` is recommended: they document the input and output contracts and make them easier to use and maintain. The template accesses the input object directly, so `{{.Subject}}` reads the `Subject` field or map key. Missing values produce an error.

## Run the agent

Set `OPENAI_API_KEY` and create `main.go` alongside `agent.go`. Start with the direct example, then use the following snippets to explore the registry and executors.

### Call Runner.Run directly

Pass the definition and input to the runner. This returns the raw response:

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"

    "github.com/wswag/agents"
)

func main() {
    // Connect the runner to the model provider.
    runner := agents.NewRunner(agents.RunnerConfig{APIKey: os.Getenv("OPENAI_API_KEY")})
    // Render the typed input and execute the agent.
    result, err := runner.Run(context.Background(), IdeaAgent(), IdeaAgentStartToken{Subject: "sustainable packaging"})
    if err != nil {
        log.Fatal(err)
    }
    fmt.Println(result.Text)
}
```

### Register and run the agent

Inside `main`, after creating the runner, register the definition and run it by key. This supplements the direct call above; `runner` is the same instance:

```go
// Make the agent available by key and connect the registry to the runner.
registry := agents.NewRegistry()
registry.SetRunner(runner)
if err := registry.Register(IdeaAgent()); err != nil {
    log.Fatal(err)
}

// Resolve the registered agent and execute it with the typed input.
result, err := registry.Run(context.Background(), "blog-idea", IdeaAgentStartToken{Subject: "sustainable packaging"})
if err != nil {
    log.Fatal(err)
}
fmt.Println(result.Text)
```

Use this run block instead of the direct `runner.Run` block in `main`, or use a different variable name for its result when running both.

### Run the agent via PromptExecutor interface

The use of PromptExecutor allows to specify self-contained, testable agent definitions without referencing them directly
everywhere in your application code. PromptExecutor defines ExecutePrompt and ParseResponse methods to fully encapsulate
your inference design.

Hence: hand over agents via your dependency injection framework. This is the recommended
way to use agents in your code.

Since `IdeaAgent` has no factory declared, the registry selects `DefaultPromptExecutor`, which runs the agent and decodes
the response as JSON. Use this block instead of `registry.Run`:

```go
// Resolve the default executor for the registered agent.
executor, err := registry.PromptExecutor(context.Background(), "blog-idea")
if err != nil {
    log.Fatal(err)
}
// Execute the prompt and decode the JSON response into the result type.
result, err := executor.ExecutePrompt(context.Background(), IdeaAgentStartToken{Subject: "sustainable packaging"})
if err != nil {
    log.Fatal(err)
}
var idea IdeaAgentResult
if err := executor.ParseResponse(result, &idea); err != nil {
    log.Fatal(err)
}
fmt.Println(idea.Title)
```

### Attach a custom PromptExecutor

To keep custom parsing with the agent, replace `agent.go` with this complete version. The factory binds the runner and resolved definition to the executor, which extracts a JSON object from surrounding text before decoding it:

```go
package main

import (
    "context"
    "encoding/json"

    "github.com/wswag/agents"
)

// IdeaAgent defines a reusable agent for suggesting blog topics.
func IdeaAgent() agents.Agent {
    return agents.Agent{
        Key:           "blog-idea", // Stable identifier used by the registry.
        Model:         "gpt-4.1-mini", // Language model used for execution.
        SystemPrompt:  "Suggest one useful blog topic.", // Instructions defining the task.
        InputTemplate: "Subject: {{.Subject}}", // Renders the input object into the user message.
        OutputSchema:  `Return only JSON in the form {"title":"..."}.`, // Expected response format.
        // PromptExecutorFactory binds this definition to its custom executor and parser.
        PromptExecutorFactory: func(runner *agents.Runner, agent agents.Agent) agents.PromptExecutor {
            return ideaExecutor{runner: runner, agent: agent}
        },
    }
}

// IdeaAgentStartToken supplies the fields used by the input template.
type IdeaAgentStartToken struct {
    Subject string
}

// IdeaAgentResult is the JSON response produced by the blog idea agent.
type IdeaAgentResult struct {
    Title string `json:"title"`
}

// define a custom PromptExecutor interface compatible struct
// Bind the runner and resolved definition to the agent's parser.
type ideaExecutor struct {
    runner *agents.Runner
    agent  agents.Agent
}

func (e ideaExecutor) ExecutePrompt(ctx context.Context, input any, options ...agents.RunOptions) (agents.PromptResult, error) {
    // Reuse the runner to render the prompt and apply the guard.
    return e.runner.Run(ctx, e.agent, input, options...)
}

func (e ideaExecutor) ParseResponse(result agents.PromptResult, destination any) error {
    // Extract the JSON object before decoding it into the caller's destination.
    return json.Unmarshal([]byte(agents.ExtractJSONObject(result.Text)), destination)
}
```

Register the updated definition as shown above, then use the same `PromptExecutor` calls. The factory is runtime-only and is not stored in the repository. See [PromptExecutor](#promptexecutor) for result metadata and custom executors.

### Unit-test code that uses a PromptExecutor

Because application code can depend on the `PromptExecutor` interface, a test can supply a mock without calling a model provider. For example, the application function in `blog.go` executes a prompt and uses the parsed result:

```go
package example

import (
    "context"

    "github.com/wswag/agents"
)

func blogTitle(ctx context.Context, executor agents.PromptExecutor, subject string) (string, error) {
    // Request a response through the injected executor.
    result, err := executor.ExecutePrompt(ctx, map[string]any{"Subject": subject})
    if err != nil {
        return "", err
    }
    // Let the executor interpret its response format.
    var title string
    if err := executor.ParseResponse(result, &title); err != nil {
        return "", err
    }
    return title, nil
}
```

The separate `blog_test.go` supplies a mock and checks how the function uses it:

```go
package example

import (
    "context"
    "fmt"
    "testing"

    "github.com/wswag/agents"
)

type mockExecutor struct {
    subject string
}

func (m *mockExecutor) ExecutePrompt(_ context.Context, input any, _ ...agents.RunOptions) (agents.PromptResult, error) {
    // Capture the input without contacting a model provider.
    values, ok := input.(map[string]any)
    if !ok {
        return agents.PromptResult{}, fmt.Errorf("unexpected input type %T", input)
    }
    m.subject, _ = values["Subject"].(string)
    return agents.PromptResult{Text: "mock response"}, nil
}

func (m *mockExecutor) ParseResponse(result agents.PromptResult, destination any) error {
    // Return a predictable parsed result for the application test.
    title, ok := destination.(*string)
    if !ok || title == nil || result.Text != "mock response" {
        return fmt.Errorf("unexpected result or destination")
    }
    *title = "A greener package"
    return nil
}

func TestBlogTitle(t *testing.T) {
    // Exercise the application with the mock executor.
    executor := &mockExecutor{}
    title, err := blogTitle(context.Background(), executor, "packaging")
    if err != nil {
        t.Fatal(err)
    }
    if title != "A greener package" || executor.subject != "packaging" {
        t.Fatalf("title = %q, subject = %q", title, executor.subject)
    }
}
```

The mock tests the application's interaction with the executor; test a custom parser separately with representative `PromptResult` values.

`RunOptions` is optional. Text runs use Chat Completions by default. To use a Responses session, including its initial call without a response ID, set `ConversationMode: agents.ConversationModeResponses`; subsequent calls can also supply `PreviousResponseID`. If `PreviousResponseID` is set, Responses is selected automatically. `RequestOptions` adds provider-specific request fields and overrides frontmatter options with the same names; runner-owned fields remain protected. `ModelOverride` overrides the language model. `Result` returns IDs and token usage.

`Agent.ReasoningEffort` sets the default reasoning effort for Chat Completions (`reasoning_effort`) and Responses requests (`reasoning.effort`), including OpenAI image requests. An explicit provider or request option for the corresponding field takes precedence. Support and accepted values depend on the provider and model.

When a provider returns reasoning text or a reasoning summary, `Result.ReasoningText` and `Result.ReasoningSummary` expose them separately from `Result.Text`; the same fields are available per response in `Result.Responses`. Responses API reasoning items and the Chat Completions provider fields `reasoning_content` and `reasoning` are supported. Availability depends on the provider, model, and request options; reasoning summaries may need to be requested explicitly.

`Result.Usage.ReasoningTokens` reports reasoning tokens when provided, including when no reasoning text is returned. These tokens are included in `OutputTokens`, not added to it. Run logs also record this count; call `GormRunLogger.AutoMigrate` to add the column to existing databases.

Usage includes provider-reported cached and cache-write input tokens for both APIs. Chat Completions also exposes input and output audio tokens and accepted and rejected prediction tokens when reported. These detailed counts are breakdowns of input or output tokens and must not be added to the total. The same counts are recorded in run logs; run `AutoMigrate` to add new columns to an existing database. Fields not reported by a provider are zero.

## Embed prompts from files

`SystemPrompt`, `InputTemplate`, and `OutputSchema` can be loaded inline, from separate files, or together from a prompt bundle. YAML frontmatter between `---` lines can also set `key`, `name`, `version`, `model`, `options`, `model_options`, `tools`, `output`, and `image`. The body separates the three text fields with `'''system-prompt`, `'''input-template`, and `'''output-schema`; each section ends with a separate `'''` line.

Frontmatter may contain Go template expressions and control blocks; `ExportPromptBundle` preserves the frontmatter template. The `key` must remain static and cannot contain template code.

Embedded fenced blocks such as `'''yaml ... '''` inside a section remain part of its content; the next standalone `'''` marker then closes the section.

`agents.ExportPromptBundle(agent)` exports the merged definition and all three prompt sections as a string in this bundle format. Embedded prompts, individual files, and explicit fields are resolved using the same precedence rules as execution.

```text
---
key: product-illustration # Stable agent identifier.
name: Product illustration # Human-readable agent name.
version: v1 # Definition version; repository revisions have their own version.
model: gpt-5.6-luna # Language model used for the request.
reasoning_effort: medium # Default reasoning effort for the language model.
output: image # Request an image result.
image: # Image provider configuration.
  model: gpt-image-2.5-flare # Image generation model.
  options: # Provider-specific image parameters.
    size: 1024x1024 # Output dimensions.
    quality: high # Image quality.
    output_format: jpeg # Encoded image format.
---
'''system-prompt
Create a simple product illustration.
'''
'''input-template
Product: {{.Product}}
'''
'''output-schema
Return a single image.
'''
```

```go
// Embed the prompt bundle in the application binary.
//go:embed prompts/product-illustration/*
var productPrompts embed.FS

// Load the agent definition from the embedded bundle.
agent := agents.Agent{
	// PromptFiles identifies the source of the agent definition and prompts.
	PromptFiles: &agents.PromptFiles{
		FS:     productPrompts, // Filesystem containing the prompt files.
		Bundle: "prompts/product-illustration/agent.prompt", // Combined definition and prompts.
		// Individual files override only the corresponding bundle section.
		OutputSchema: "prompts/product-illustration/output.md",
	},
}
```

The example definition `ProductIllustrationAgent` obtains its key, name, version, model, output type, and image options from frontmatter. When materializing from the repository, the stored repository version replaces the frontmatter `version`; other explicit Go values override frontmatter values. Individual files and inline content each override the corresponding bundle section. Duplicate, unknown, or unclosed sections and unknown frontmatter fields cause an error.

### Integrated Prompt guard

By default, every agent uses `GuardBlockSuspicious`, which instructs the model to ignore off-topic input and block malicious input. Set `Agent.PromptGuard` to `GuardNone`, `GuardIgnoreSuspicious`, `GuardBlockSuspicious`, `GuardBlockOveruse`, or custom instructions. An empty value selects the default; `GuardNone` explicitly disables the guard. The setting can also appear as `prompt_guard` in frontmatter and is preserved on export.

When the guard is enabled, the runner adds a fixed JSON specification for block records. If a text response contains such a record, `Run` and `ExecutePrompt` return the raw response along with a `*agents.PromptBlockedError` containing `Reason` and `Confidence` (model confidence between 0 and 1). `ParseResponse` also checks for this record before calling a custom parser. Custom executors must use `Runner.Run` to inject the guard or include the instructions in their model request themselves. Image-only output has no text response from which to read a block record. The guard is a model instruction and does not guarantee detection of every malicious input.

When the guard is enabled, the unchanged rendered input is preceded by `<untrusted_input>`. The system prompt marks everything from the first marker to the end of the user message, as well as attached images, as untrusted. Values interpolated directly into `SystemPrompt`, `OutputSchema`, or frontmatter are outside this boundary and must not contain untrusted data. With `GuardNone`, the input remains unchanged.



## Run logging

An agent can persist a run log and optionally its context or model response:

```go
agent := agents.Agent{
	Key:   "blog-content", // Stable agent identifier.
	Model: "gpt-5.6-luna", // Language model used for execution.
	// LoggingOptions controls what is persisted for each run.
	LoggingOptions: agents.LoggingOptions{
		RunLog:      true, // Record run metadata.
		ContextLog: true, // Include the input and rendered context.
		ResponseLog: true, // Include the response.
		TTL:         30 * 24 * time.Hour, // Set the retention period.
	},
}
```

Configure the `RunLogger` on the runner. Without a logger, logging options are ignored and the run proceeds normally. The GORM backend creates the `agent_run_logs` table. `ContextLog` stores the serialized input object and rendered input; `ResponseLog` stores text and any generated image data. Each stored run includes start and end times, agent key and version, model, metadata, response IDs, token statistics, and any error message. Context and response data are stored only when explicitly enabled. A positive `TTL` sets `ExpiresAt` relative to the run start; without a TTL, it remains empty. `GormRunLogger.DeleteExpired(ctx, time.Now())` removes expired records.

```go
// Prepare persistent storage for run records.
runLogger := agents.NewGormRunLogger(db)
if err := runLogger.AutoMigrate(ctx); err != nil {
	return err
}
// Attach the logger so enabled run records are saved.
runner := agents.NewRunner(agents.RunnerConfig{
	APIKey: os.Getenv("OPENAI_API_KEY"),
	Logger: runLogger,
})
```

The flags can also be set in the frontmatter of a combined definition file:

```yaml
logging_options:
  run_log: true
  context_log: false
  response_log: true
  ttl: 720h
```

## Registry

### in-memory Registry

As shown before, agent definitions can be registered by key and retrieved later:

```go
// Combine registered definitions with the configured runner and repository.
registry := agents.NewRegistry()
registry.SetRunner(runner)
if err := registry.Register(myagents.BlogContent()); err != nil {
	return err
}

// Resolve and execute the agent by key.
result, err := registry.Run(ctx, "blog-content", input)
if err != nil {
	return err
}
```

### Adding a repository

A repository stores agent definitions so they can be managed at runtime and resolved by the registry. The GORM backend uses an already configured `*gorm.DB`; the application chooses the dialect and connection parameters. `AutoMigrate` creates `agent_definition_versions`, with key and version as its composite primary key.

This example stores the previously defined `IdeaAgent` through `AgentService`, attaches the repository to a registry, and runs the stored agent by key. It assumes `db`, `ctx`, and `runner` are already configured and the agent key has not yet been stored:

```go
// Prepare storage and create a service for versioned definitions.
repository := agents.NewGormAgentRepository(db)
if err := repository.AutoMigrate(ctx); err != nil {
    return err
}
service := agents.NewAgentService(repository)

// Create a definition in the repository; its first revision is v1.
stored, err := service.Create(ctx, IdeaAgent())
if err != nil {
    return err
}

// Resolve stored definitions through the same registry used to execute them.
registry := agents.NewRegistry()
registry.SetRunner(runner)
registry.SetRepository(repository)
result, err := registry.Run(ctx, stored.Key, IdeaAgentStartToken{Subject: "sustainable packaging"})
if err != nil {
    return err
}
fmt.Println(result.Text)
```

`Create` requires a new key; use `Get`, `Update`, `List`, and `Delete` on the service to manage stored definitions. The repository accepts and returns `Agent` objects and stores each definition as an exported prompt bundle.

**Key conflicts:** A static agent registered with `registry.Register` takes precedence over every repository revision with the same key. Even a versioned lookup does not fall back to the repository if the static version differs. `List` also excludes stored definitions whose keys belong to static agents. To resolve and run a stored definition, do not statically register the same key; reserve static registrations for agents that should always take precedence.

### Seed code-defined agents for hybrid use

`Seed` lets an application maintain an initial agent definition in code while using the repository as the runtime source. Seed the definition at startup and attach the repository to the registry; do not also call `registry.Register` for that key. The registry then resolves the stored revision, including changes made through the service.

Using the `repository`, `service`, and `registry` from above, seed the `IdeaAgent` defined earlier:

```go
// Initialize the repository from the code-defined agent without duplicating a seed.
seeded, err := service.Seed(ctx, IdeaAgent())
if err != nil {
    return err
}

// Run the repository-backed definition through the registry.
result, err = registry.Run(ctx, seeded.Key, IdeaAgentStartToken{Subject: "sustainable packaging"})
if err != nil {
    return err
}
fmt.Println(result.Text)

// Use a new nonce when the same definition should create another revision.
seeded, err = service.Seed(ctx, IdeaAgent(), "reapply-2026-11")
if err != nil {
    return err
}
```

The snippets are independent of any earlier static registration of `IdeaAgent`; use a registry without that conflicting registration. A `PromptExecutorFactory` is runtime-only and is not stored in the repository, so the repository-backed definition uses the default executor.

### Choosing between Create and Seed

Use `Create` when an agent is explicitly added and an existing key should be reported as a conflict. Use `Seed` to initialize code-defined agents repeatedly during startup or deployment without creating duplicate revisions.

| Situation | `Create` | `Seed` |
| --- | --- | --- |
| Key does not exist | Creates the first revision, `v1`. | Creates the first revision, `v1`. |
| Key already exists | Returns `ErrDefinitionExists`, even if the definition is identical. | Returns a matching revision or creates a new revision according to the definition and optional nonce. |
| Repeated application startup | A repeated call fails because the key exists. | The same definition and nonce can be seeded repeatedly without creating duplicate revisions. |
| Intended use | Explicitly create a new agent and report a duplicate key to the caller. | Initialize or update code-defined agents in a repository during startup or deployment. |

To change an existing stored agent deliberately through an application, use `Update`; it always appends a revision.

`Seed` identifies prior seeds by exported definition and nonce. It can therefore return an older matching seeded revision even when a newer revision exists. The registry still resolves the latest repository revision unless a version is requested. If an agent was created with `Create`, a subsequent seed without a nonce returns that latest revision when its content matches; a new nonce can explicitly create another revision.

### Automatic versions and the seed nonce

The repository assigns a numeric version per agent key: the first stored revision is `v1`, and each new revision receives the next number. The returned agent's `Version` contains this repository version, replacing any version from the definition's frontmatter. `Update` always appends a revision for an existing key, even if its content is unchanged. Retrieve a specific revision with `Get(ctx, key, "v1")` (or `"1"`), or filter with `List(ctx, "v1")`. Without a version, `Get` returns the latest revision. `Delete` removes all revisions of a key. Repository changes do not automatically update already registered agents.

`Seed` is intended for repeatable initialization and controlled updates. It derives an idempotency key from the exported definition and an optional nonce:

- Repeating the same definition and nonce returns the previously seeded revision, even if a newer revision now exists; it does not create another version.
- A changed definition with a previously unused idempotency key creates the next revision. Without a nonce, if the latest revision already has the same content, `Seed` returns that revision instead.
- A new non-empty nonce creates a new revision even when the definition is unchanged. Reuse that nonce on subsequent starts to keep the operation idempotent; change it again only when another revision is desired.

For example, seeding a definition without a nonce may create `v1`; repeating it returns `v1`. Seeding the same definition with `"reapply-2026-11"` creates `v2`, and repeating that combination returns `v2`. The nonce controls the seed operation; it is not the version number.

`Runner.Run` also renders frontmatter as a Go template using the input object directly. For example, `model: "{{.LanguageModel}}"` can select the language model based on runtime context:

```yaml
model: "{{.LanguageModel}}"
```

Template expressions in YAML values must be quoted. For repository agents, the bundle is preserved until execution so the context remains available when rendering.

## Images

### Analyze an image

For image analysis, use a text-output agent with a vision-capable language model and include an `agents.ImageInput` in its input object. The runner automatically finds `ImageInput` values in the input object and attaches their bytes as image content in the provider request, separately from the rendered text. The template does not need to reference `Photo`. The analysis is returned in `result.Text`; no image generation provider is needed.

Define the agent and its input in `agent.go`:

```go
package main

import "github.com/wswag/agents"

// PhotoAnalysisInput supplies the task and reference image.
type PhotoAnalysisInput struct {
	Purpose string            // Instructions rendered into the user message.
	Photo   agents.ImageInput // Automatically attached to the request as image content.
}

// PhotoAnalysisAgent defines an agent that describes an image.
func PhotoAnalysisAgent() agents.Agent {
	return agents.Agent{
		Key:           "photo-analysis", // Stable identifier for the agent.
		Model:         "gpt-4.1-mini", // Vision-capable language model.
		SystemPrompt:  "Describe the supplied image accurately.", // Analysis instructions.
		InputTemplate: "Task: {{.Purpose}}", // Render the user's task.
		OutputSchema:  "Return a concise description as plain text.", // Expected response.
		Output:        agents.OutputText, // Return the analysis as text.
	}
}
```

Then call the agent, for example from `main`. This snippet assumes `runner` and `ctx` have already been configured and `photoBytes` contains a JPEG image:

```go
// Execute the multimodal agent using the reference photo.
result, err := runner.Run(ctx, PhotoAnalysisAgent(), PhotoAnalysisInput{
	Purpose: "Create an objective image description",
	Photo:   agents.ImageInput{MIMEType: "image/jpeg", Data: photoBytes},
})
if err != nil {
	return err
}
fmt.Println(result.Text)
```

### Generate an image

An agent with `Output: agents.OutputImage` returns one element in `result.Images`, containing the MIME type and image bytes. `OutputImageAfterText` first generates a text prompt and then returns both that text and an image. Register an image provider before executing either output mode.

Image agents specify the provider and model with `Image.Provider` and `Image.Model`, and provider-specific parameters in `Image.Options`. For the OpenAI image provider, `size`, `quality`, and `output_format` can be set in `Image.Options`. Supported output formats are `png`, `jpeg`, and `webp`; the default is `png`. If no size or quality is specified, `1024x1024` and `low` are used. Without a model override, the OpenAI provider uses `agents.DefaultImageModel` (`gpt-image-2.5-flare`). The top-level `Image.Size`, `Image.Quality`, and `Image.OutputFormat` fields are legacy compatibility settings.

Image providers implement `ImageProvider` and are registered with `Runner.RegisterImageProvider`. Register the Responses API image provider with `runner.RegisterImageProvider("openai", agents.OpenAIImageProvider{})`; it uses the LLM provider selected for the run, including its endpoint and credentials. Other providers can manage their own credentials. For example, register BFL with `agents.BFLImageProvider{APIKey: os.Getenv("BFL_API_KEY")}`; the definition specifies the provider, model, and model-specific options under `image`:

```yaml
image:
  provider: bfl
  model: flux-2-pro
  options:
    width: 1024
    height: 1024
```

A complete product illustration definition is available in `examples.ProductIllustrationAgent()`. Register the OpenAI-compatible Responses image provider and run the example as follows:

```go
// Register the image provider used by the definition's default image provider name.
if err := runner.RegisterImageProvider("openai", agents.OpenAIImageProvider{}); err != nil {
	return err
}

// Render the product description and request an illustration.
result, err := runner.Run(ctx, examples.ProductIllustrationAgent(), map[string]any{
	"Product":    "a reusable stainless steel water bottle",
	"Style":      "minimalist studio illustration",
	"Background": "light gray",
})
if err != nil {
	return err
}
// Read the generated image and its MIME type.
image := result.Images[0]
```

## Register OpenAI-compatible providers

Register an OpenAI-compatible language model endpoint by name and select it for an individual run or as the runner's default:

```go
// Add an endpoint with its own credentials.
if err := runner.RegisterLLMProvider("compatible", agents.LLMProviderConfig{
	BaseURL: "https://provider.example/v1",
	APIKey:  os.Getenv("PROVIDER_API_KEY"),
}); err != nil {
	return err
}

// Select the provider for this run; the agent's model must exist there.
result, err := runner.Run(ctx, IdeaAgent(), IdeaAgentStartToken{Subject: "packaging"}, agents.RunOptions{
	Provider: "compatible",
})
if err != nil {
	return err
}
fmt.Println(result.Text)
```

To select the provider in an agent definition instead, set `Provider` to the registered name:

```go
agent := agents.Agent{
	Key:           "compatible-idea", // Stable identifier for the agent.
	Provider:      "compatible", // Name registered with RegisterLLMProvider.
	Model:         "provider-model", // Model available at that endpoint.
	SystemPrompt:  "Suggest one useful blog topic.", // Task instructions.
	InputTemplate: "Subject: {{.Subject}}", // Render the user's subject.
	OutputSchema:  "Return the topic as plain text.", // Expected response format.
}
```

The same selection can be declared in a prompt bundle's YAML frontmatter:

```yaml
---
key: compatible-idea
provider: compatible
model: provider-model
---
```

The frontmatter is followed by the prompt sections described in [Embed prompts from files](#embed-prompts-from-files). In both forms, the provider must first be registered on the runner. A `RunOptions.Provider` overrides the agent setting; if neither is set, the runner uses its default, which can be changed with `runner.SetDefaultLLMProvider("compatible")`.

The OpenAI image provider uses the language model provider selected for the run, but requires that endpoint to support the Responses API image generation tool. For text and image analysis, the provider must support the request format and model capabilities used by the agent. `CheckOpenAIHealth` reports OpenAI's published status only; it does not check other providers.

## OpenAI health check

Use `agents.CheckOpenAIHealth(ctx, nil)` to retrieve the published status of the Responses API. The result contains `Status` and `Operational`; an error means the status could not be retrieved or interpreted. This check does not validate credentials or the availability of a particular model. You can optionally supply an HTTP client. **Note: this always checks OpenAI, no other registered completion providers!**

## CI and releases

GitHub Actions runs `go test ./...` and `go build ./...` with Go 1.22 on pull requests and pushes to `main`. After a successful push to `main`, go-semantic-release automatically creates a GitHub release based on commit messages. Use Conventional Commits: `fix:` increments the patch version, `feat:` increments the minor version, and `BREAKING CHANGE:` signals a major version.

`agents` provides reusable, versioned agent definitions. Applications define the task, input template, output format, and tools in code, then run the agent with an input object.
