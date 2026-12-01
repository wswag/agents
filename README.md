# agents

## Abstract

`agents` is a Go library for defining, versioning, and running reusable AI agents. It brings prompts, input templates, output formats, model settings, and tools together in agent definitions, with a runner that renders inputs and calls configured providers. A registry and optional GORM-backed storage support reuse and versioned changes, while prompt guards, execution metadata, and optional logging support integration into applications. The library was extracted from the commercial [Rolling Meals](https://rollingmeals.de) project after OpenAI announced the discontinuation of prompt objects. It is developed in the [wswag/agents repository](https://github.com/wswag/agents) and distributed as the Go module `github.com/wswag/agents`.

## CI and releases

GitHub Actions runs `go test ./...` and `go build ./...` with Go 1.22 on pull requests and pushes to `main`. After a successful push to `main`, go-semantic-release automatically creates a GitHub release based on commit messages. Use Conventional Commits: `fix:` increments the patch version, `feat:` increments the minor version, and `BREAKING CHANGE:` signals a major version.

`agents` provides reusable, versioned agent definitions. Applications define the task, input template, output format, and tools in code, then run the agent with an input object.

## Define an agent

```go
package myagents

import "github.com/wswag/agents"

func BlogContent() agents.Agent {
	return agents.Agent{
		Key:          "blog-content",
		Name:         "Blog Content",
		Version:      "v1",
		Model:        "gpt-5.6-luna",
		Tools:        []agents.Tool{{Type: agents.ToolWebSearch}},
		SystemPrompt: "Develop editorial ideas and explain your recommendations.",
	InputTemplate: `Topic: {{.Topic}}
Audience: {{.Audience}}
Goal: {{.Goal}}`,
		OutputSchema: "Respond with concrete recommendations.",
		Output:       agents.OutputText,
	}
}
```

## Run an agent

### Prompt guard

By default, every agent uses `GuardBlockSuspicious`, which instructs the model to ignore off-topic input and block malicious input. Set `Agent.PromptGuard` to `GuardNone`, `GuardIgnoreSuspicious`, `GuardBlockSuspicious`, `GuardBlockOveruse`, or custom instructions. An empty value selects the default; `GuardNone` explicitly disables the guard. The setting can also appear as `prompt_guard` in frontmatter and is preserved on export.

When the guard is enabled, the runner adds a fixed JSON specification for block records. If a text response contains such a record, `Run` and `ExecutePrompt` return the raw response along with a `*agents.PromptBlockedError` containing `Reason` and `Confidence` (model confidence between 0 and 1). `ParseResponse` also checks for this record before calling a custom parser. Custom executors must use `Runner.Run` to inject the guard or include the instructions in their model request themselves. Image-only output has no text response from which to read a block record. The guard is a model instruction and does not guarantee detection of every malicious input.

When the guard is enabled, the unchanged rendered input is preceded by `<untrusted_input>`. The system prompt marks everything from the first marker to the end of the user message, as well as attached images, as untrusted. Values interpolated directly into `SystemPrompt`, `OutputSchema`, or frontmatter are outside this boundary and must not contain untrusted data. With `GuardNone`, the input remains unchanged.

Use `agents.CheckOpenAIHealth(ctx, nil)` to retrieve the published status of the Responses API. The result contains `Status` and `Operational`; an error means the status could not be retrieved or interpreted. This check does not validate credentials or the availability of a particular model. You can optionally supply an HTTP client.

```go
runner := agents.NewRunner(agents.RunnerConfig{
	APIKey: os.Getenv("OPENAI_API_KEY"),
})

result, err := runner.Run(ctx, myagents.BlogContent(), map[string]any{
	"Topic":    "sustainable packaging",
	"Audience": "B2B purchasing teams",
	"Goal":     "topic ideas for an industry blog",
}, agents.RunOptions{
	RequestOptions: map[string]any{"temperature": 0.7},
	PreviousResponseID:  "resp_previous",
	ModelOverride:       "gpt-5.6-terra",
})
if err != nil {
	return err
}
fmt.Println(result.Text)
fmt.Println("response:", result.ResponseID)
fmt.Println("tokens:", result.Usage.TotalTokens, "cached:", result.Usage.CachedTokens)
```

Templates access the input object directly, for example through `{{.Topic}}`. Missing template values are reported as errors.
`RunOptions` is optional. Text runs use Chat Completions by default. To use a Responses session, including its initial call without a response ID, set `ConversationMode: agents.ConversationModeResponses`; subsequent calls can also supply `PreviousResponseID`. If `PreviousResponseID` is set, Responses is selected automatically. `RequestOptions` adds provider-specific request fields and overrides frontmatter options with the same names; runner-owned fields remain protected. `ModelOverride` overrides the language model. `Result` returns IDs and token usage.

`Agent.ReasoningEffort` sets the default reasoning effort for Chat Completions (`reasoning_effort`) and Responses requests (`reasoning.effort`), including OpenAI image requests. An explicit provider or request option for the corresponding field takes precedence. Support and accepted values depend on the provider and model.

## Run logging

An agent can persist a run log and optionally its context or model response:

```go
agent := agents.Agent{
	Key:   "blog-content",
	Model: "gpt-5.6-luna",
	LoggingOptions: agents.LoggingOptions{
		RunLog:      true,
		ContextLog: true,
		ResponseLog: true,
		TTL:         30 * 24 * time.Hour,
	},
}
```

Configure the `RunLogger` on the runner. Without a logger, logging options are ignored and the run proceeds normally. The GORM backend creates the `agent_run_logs` table. `ContextLog` stores the serialized input object and rendered input; `ResponseLog` stores text and any generated image data. Each stored run includes start and end times, agent key and version, model, metadata, response IDs, token statistics, and any error message. Context and response data are stored only when explicitly enabled. A positive `TTL` sets `ExpiresAt` relative to the run start; without a TTL, it remains empty. `GormRunLogger.DeleteExpired(ctx, time.Now())` removes expired records.

```go
runLogger := agents.NewGormRunLogger(db)
if err := runLogger.AutoMigrate(ctx); err != nil {
	return err
}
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

### PromptExecutor

An agent can register a custom `PromptExecutor` using `PromptExecutorFactory`. The factory receives the runner and resolved agent definition. Without a factory, the default executor calls `Runner.Run` and parses responses as JSON. Factory functions are available only at runtime and are not stored in the repository.

```go
executor, err := registry.PromptExecutor(ctx, "blog-content")
if err != nil { return err }
raw, err := executor.ExecutePrompt(ctx, input, agents.RunOptions{PreviousResponseID: previousID})
if err != nil { return err }
var output MyOutput
if err := executor.ParseResponse(raw, &output); err != nil { return err }
fmt.Println(raw.Usage.TotalTokens, raw.ResponseID)
fmt.Println(raw.RenderedPrompt[agents.RenderedPromptSystem], raw.RenderedPrompt[agents.RenderedPromptOutputFormat], raw.RenderedPrompt[agents.RenderedPromptUserInput])
fmt.Println(string(raw.AgentMetadata)) // JSON containing agent and runtime metadata
```

`Result.RenderedPrompt` contains the separately rendered templates under the keys `RenderedPromptSystem`, `RenderedPromptOutputFormat`, and `RenderedPromptUserInput`. These values are also returned by `Runner.Run` and are captured before guard instructions or the input guard marker are added. For `OutputImageAfterText`, the output format also contains the image prompt instruction. Custom executors must populate the map themselves unless they use `Runner.Run`.

`Result.AgentMetadata` is a JSON object containing `key`, `name`, `version`, `model`, `provider`, `output`, `reasoning_effort`, configured provider options under `options`, and runtime options under `request_options`. The two options objects contain the supplied values before merging and filtering protected request fields. Runtime model and provider overrides are reflected in the metadata. Custom executors that do not use `Runner.Run` can set the metadata themselves.

Alternatively, `runner.PromptExecutor(ctx, registry, key)` resolves the executor. Custom implementations can use `Runner.Run` for execution and the available response and token metadata, while implementing their own parsing.

Agent definitions can be registered by key and retrieved later:

```go
registry := agents.NewRegistry()
registry.SetRunner(runner)
registry.SetRepository(repository)
if err := registry.Register(myagents.BlogContent()); err != nil {
	return err
}

result, err := registry.Run(ctx, "blog-content", input)
if err != nil {
	return err
}
```

Duplicate static keys are rejected. `SetRepository` also makes dynamic repository definitions available. Static registry agents always take precedence when keys conflict; repository versions of the same key are not used as a fallback, even for versioned lookups. `Get` and `Run` resolve agents by key; set `RunOptions.AgentVersion` to select a dynamic revision. `List` combines static agents and dynamic repository agents, skips conflicting repository keys, and returns the latest revision per dynamic key when no version filter is supplied.

## GORM repository and service

The persistent backend uses an already configured `*gorm.DB`; the caller selects the GORM dialect and connection parameters. `AutoMigrate` creates the `agent_definition_versions` table with a composite primary key of key and version.

```go
repository := agents.NewGormAgentRepository(db)
if err := repository.AutoMigrate(ctx); err != nil {
	return err
}
service := agents.NewAgentService(repository)

agent, err := service.Seed(ctx, myagents.BlogContentAgent()) // initializes or updates idempotently
if err != nil {
	return err
}

agent, err = service.Seed(ctx, myagents.BlogContentAgent(), "reapply-2026-11") // deliberately create a new revision of the same definition
if err != nil {
	return err
}

agent, err = service.Update(ctx, agent.Key, revisedAgent) // a dynamic update also appends a revision
if err != nil {
	return err
}

latest, err := service.Get(ctx, agent.Key)             // latest revision
historical, err := service.Get(ctx, agent.Key, "v1") // specific revision
_ = historical
if err := registry.Register(latest); err != nil {
	return err
}
```

For a shared registry, call `SetRunner` and `SetRepository` immediately after creation. Code-defined agents and stored definitions can then use the same `Get`, `List`, and `Run` interface; static definitions retain precedence.

The repository accepts and returns `Agent` objects. The GORM backend internally exports each agent to the combined format using `ExportPromptBundle` and stores it as a versioned definition. `Seed` derives an idempotency key from the export hash and optional nonce: repeating the same seed creates no new revision, while a changed export or a new nonce does. `Create` starts a definition at `v1`; `Update` independently appends the next dynamic version for an existing key. A specific version can be written as `"v1"` or `"1"`; `List(ctx, "v1")` also filters by version. `Delete` removes all revisions of a key. The repository version in the returned agent replaces the version from frontmatter. CRUD changes do not automatically update already registered agents.

`Runner.Run` also renders frontmatter as a Go template using the input object directly. For example, `model: "{{.LanguageModel}}"` can select the language model based on runtime context:

```yaml
model: "{{.LanguageModel}}"
```

Template expressions in YAML values must be quoted. For repository agents, the bundle is preserved until execution so the context remains available when rendering.

## Images

An agent with `Output: agents.OutputImage` returns one element in `result.Images`, containing the MIME type and image bytes. `OutputImageAfterText` returns text and an image. For reference images, include an `agents.ImageInput` value in the input object; multimodal tasks can process text and reference images together.

```go
type PhotoContext struct {
	Purpose string
	Photo   agents.ImageInput
}

result, err := runner.Run(ctx, photoAgent, PhotoContext{
	Purpose: "Create an objective image description",
	Photo:   agents.ImageInput{MIMEType: "image/jpeg", Data: photoBytes},
})
```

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

A complete product illustration definition is available in `examples.ProductIllustrationAgent()`. For example, run it as follows:

```go
result, err := runner.Run(ctx, examples.ProductIllustrationAgent(), map[string]any{
	"Product":    "a reusable stainless steel water bottle",
	"Style":      "minimalist studio illustration",
	"Background": "light gray",
})
if err != nil {
	return err
}
image := result.Images[0]
```

## Embed prompts from files

`SystemPrompt`, `InputTemplate`, and `OutputSchema` can be loaded inline, from separate files, or together from a prompt bundle. YAML frontmatter between `---` lines can also set `key`, `name`, `version`, `model`, `options`, `model_options`, `tools`, `output`, and `image`. The body separates the three text fields with `'''system-prompt`, `'''input-template`, and `'''output-schema`; each section ends with a separate `'''` line.

Frontmatter may contain Go template expressions and control blocks; `ExportPromptBundle` preserves the frontmatter template. The `key` must remain static and cannot contain template code.

Embedded fenced blocks such as `'''yaml ... '''` inside a section remain part of its content; the next standalone `'''` marker then closes the section.

`agents.ExportPromptBundle(agent)` exports the merged definition and all three prompt sections as a string in this bundle format. Embedded prompts, individual files, and explicit fields are resolved using the same precedence rules as execution.

```text
---
key: product-illustration
name: Product illustration
version: v1
model: gpt-5.6-luna
reasoning_effort: medium
output: image
image:
  model: gpt-image-2.5-flare
  options:
    size: 1024x1024
    quality: high
    output_format: jpeg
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
//go:embed prompts/product-illustration/*
var productPrompts embed.FS

agent := agents.Agent{
	PromptFiles: &agents.PromptFiles{
		FS:     productPrompts,
		Bundle: "prompts/product-illustration/agent.prompt",
		// Individual files override only the corresponding bundle section.
		OutputSchema: "prompts/product-illustration/output.md",
	},
}
```

The example definition `ProductIllustrationAgent` obtains its key, name, version, model, output type, and image options from frontmatter. When materializing from the repository, the stored repository version replaces the frontmatter `version`; other explicit Go values override frontmatter values. Individual files and inline content each override the corresponding bundle section. Duplicate, unknown, or unclosed sections and unknown frontmatter fields cause an error.
