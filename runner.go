package agents

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"net/url"
	"reflect"
	"strings"
	"text/template"
	"time"

	openai "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"gopkg.in/yaml.v3"
)

// RunnerConfig contains provider configuration; agent callers only use Run.
type RunnerConfig struct {
	APIKey     string
	BaseURL    string
	HTTPClient *http.Client
	Logger     RunLogger
}

type LLMProviderConfig struct{ Name, APIKey, BaseURL string }

// Runner executes code-defined agents through the configured provider.
type Runner struct {
	client             *openai.Client
	llmProviders       map[string]*openai.Client
	defaultLLMProvider string
	logger             RunLogger
	httpClient         *http.Client
	imageProviders     map[string]ImageProvider
}

// ImageInput lets a parameter or context object include an image for visual tasks.
type ImageInput struct {
	MIMEType string
	Data     []byte
}

// Image is a generated image returned by an agent run.
type Image struct {
	MIMEType string
	Data     []byte
}

// Keys for Result.RenderedPrompt.
const (
	RenderedPromptSystem       = "system_prompt"
	RenderedPromptOutputFormat = "output_format"
	RenderedPromptUserInput    = "user_input"
)

// Result contains the requested text and/or generated images.
type Result struct {
	RenderedPrompt map[string]string
	// AgentMetadata is a JSON object describing the resolved agent and run configuration.
	AgentMetadata      json.RawMessage
	Text               string
	ReasoningText      string
	ReasoningSummary   string
	Images             []Image
	ResponseID         string
	ResponseIDs        []string
	PreviousResponseID string
	Responses          []ResponseMetadata
	Usage              TokenUsage
}

// ResponseMetadata ties token usage to the response that produced it.
type ResponseMetadata struct {
	ID                 string
	PreviousResponseID string
	Usage              TokenUsage
	ReasoningText      string
	ReasoningSummary   string
}

// RunOptions carries request-level cache and conversation state.
type RunOptions struct {
	ConversationMode   ConversationMode
	PreviousResponseID string
	ModelOverride      string
	AgentVersion       string
	RequestOptions     map[string]any
	Provider           string
}

type ConversationMode string

const (
	ConversationModeChatCompletions ConversationMode = "chat_completions"
	ConversationModeResponses       ConversationMode = "responses"
)

// TokenUsage summarizes provider-reported token counts. Detail counts are
// breakdowns of input or output tokens, not additional tokens to add to totals.
type TokenUsage struct {
	InputTokens      int64
	CachedTokens     int64
	CacheWriteTokens int64
	OutputTokens     int64
	// ReasoningTokens is included in OutputTokens when reported by the provider.
	ReasoningTokens          int64
	InputAudioTokens         int64
	OutputAudioTokens        int64
	AcceptedPredictionTokens int64
	RejectedPredictionTokens int64
	TotalTokens              int64
}

const imagePromptOutputSchema = `Turn the input into a clear, specific, visually actionable prompt for the configured image generator. Return only that image prompt as text. Do not generate the image yourself or add explanations outside the prompt.`

// NewRunner configures an agent runner. BaseURL may be a /v1 URL or an older /v1/responses URL.
func NewRunner(config RunnerConfig) *Runner {
	httpClient := config.HTTPClient
	if httpClient == nil {
		httpClient = http.DefaultClient
	}
	baseURL := strings.TrimSpace(config.BaseURL)
	if baseURL == "" {
		baseURL = "https://api.openai.com/v1"
	} else if parsed, err := url.Parse(baseURL); err == nil {
		parsed.Path = strings.TrimSuffix(parsed.Path, "/responses")
		parsed.RawQuery = ""
		baseURL = strings.TrimRight(parsed.String(), "/")
	} else {
		baseURL = strings.TrimSuffix(baseURL, "/responses")
	}
	client := openai.NewClient(option.WithAPIKey(config.APIKey), option.WithBaseURL(baseURL), option.WithHTTPClient(httpClient))
	runner := &Runner{client: &client, logger: config.Logger, httpClient: httpClient, imageProviders: make(map[string]ImageProvider), llmProviders: make(map[string]*openai.Client)}
	if config.APIKey != "" || config.BaseURL != "" {
		_ = runner.RegisterLLMProvider("openai", LLMProviderConfig{Name: "openai", APIKey: config.APIKey, BaseURL: baseURL}, httpClient)
	}
	return runner
}

// RegisterLLMProvider registers a named language model provider.
func (r *Runner) RegisterLLMProvider(name string, config LLMProviderConfig, clients ...*http.Client) error {
	if r == nil {
		return errors.New("agent runner ist nicht initialisiert")
	}
	name = strings.TrimSpace(name)
	if name == "" {
		return errors.New("LLM provider name ist leer")
	}
	httpClient := r.httpClient
	if len(clients) > 0 && clients[0] != nil {
		httpClient = clients[0]
	}
	base := strings.TrimSpace(config.BaseURL)
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	if parsed, err := url.Parse(base); err == nil {
		parsed.Path = strings.TrimSuffix(parsed.Path, "/responses")
		parsed.RawQuery = ""
		base = strings.TrimRight(parsed.String(), "/")
	}
	c := openai.NewClient(option.WithAPIKey(config.APIKey), option.WithBaseURL(base), option.WithHTTPClient(httpClient))
	r.llmProviders[name] = &c
	if r.defaultLLMProvider == "" {
		r.defaultLLMProvider = name
	}
	return nil
}

// SetDefaultLLMProvider selects the default language model provider.
func (r *Runner) SetDefaultLLMProvider(name string) error {
	if r == nil || r.llmProviders[name] == nil {
		return fmt.Errorf("unbekannter LLM provider %q", name)
	}
	r.defaultLLMProvider = name
	return nil
}

// llmClient resolves the language model client for a run.
func (r *Runner) llmClient(agent Agent, options RunOptions) (*openai.Client, error) {
	name := options.Provider
	if name == "" {
		name = agent.Provider
	}
	if name == "" {
		name = r.defaultLLMProvider
	}
	c := r.llmProviders[name]
	if c == nil {
		return nil, fmt.Errorf("unbekannter LLM provider %q", name)
	}
	return c, nil
}

// Run renders the agent templates directly from the input object, then executes the agent.
func (r *Runner) Run(ctx context.Context, agent Agent, inputObject any, options ...RunOptions) (runResult Result, runErr error) {
	if r == nil || r.client == nil {
		return Result{}, errors.New("agent runner ist nicht initialisiert")
	}
	if err := validateStaticAgentKey(agent.Key); err != nil {
		return Result{}, err
	}
	if len(options) > 1 {
		return Result{}, errors.New("höchstens ein RunOptions-Objekt darf übergeben werden")
	}
	var runOptions RunOptions
	if len(options) == 1 {
		runOptions = options[0]
	}
	var frontmatter Agent
	// Resolve input-dependent frontmatter before applying agent defaults.
	systemPrompt, inputTemplate, outputSchema, frontmatter, err := resolveAgentPromptsWithInput(agent, inputObject)
	if err != nil {
		return Result{}, err
	}
	agent = mergeAgentDefinition(agent, frontmatter)
	loggingOptions := agent.LoggingOptions
	loggingRequested := loggingOptions.RunLog || loggingOptions.ContextLog || loggingOptions.ResponseLog
	loggingEnabled := loggingRequested && r.logger != nil
	var logRecord *RunLogRecord
	// Persist only the categories explicitly enabled for this agent.
	if loggingEnabled {
		if loggingOptions.TTL < 0 {
			return Result{}, errors.New("agent logging TTL darf nicht negativ sein")
		}
		startedAt := time.Now().UTC()
		logRecord = &RunLogRecord{
			StartedAt: startedAt, AgentKey: agent.Key, AgentVersion: agent.Version,
			PreviousResponseID: runOptions.PreviousResponseID,
			MetadataJSON:       runMetadataJSON(agent),
		}
		if loggingOptions.TTL > 0 {
			logRecord.ExpiresAt = startedAt.Add(loggingOptions.TTL)
		}
		if loggingOptions.ContextLog {
			contextJSON, marshalErr := json.Marshal(inputObject)
			if marshalErr != nil {
				defer saveRunLog(ctx, r.logger, logRecord, &runResult, &runErr, loggingOptions)
				return Result{}, fmt.Errorf("agent run context für logging serialisieren: %w", marshalErr)
			}
			logRecord.ContextJSON = string(contextJSON)
		}
		defer saveRunLog(ctx, r.logger, logRecord, &runResult, &runErr, loggingOptions)
	}
	if model := strings.TrimSpace(runOptions.ModelOverride); model != "" {
		agent.Model = model
	}
	llmClient, err := r.llmClient(agent, runOptions)
	if err != nil {
		return Result{}, err
	}
	if logRecord != nil {
		logRecord.Model = agent.Model
	}
	if strings.TrimSpace(agent.Model) == "" {
		return Result{}, errors.New("agent model ist nicht gesetzt")
	}
	if agent.Output == "" {
		agent.Output = OutputText
	}
	if agent.Output != OutputText && agent.Output != OutputImage && agent.Output != OutputImageAfterText {
		return Result{}, fmt.Errorf("unbekannter agent output-typ %q", agent.Output)
	}
	// Render the three prompt components independently for inspection and execution.
	input, err := renderAgentTemplate(agent.Key+"-input", inputTemplate, inputObject)
	if err != nil {
		return Result{}, err
	}
	if logRecord != nil && loggingOptions.ContextLog {
		contextJSON, marshalErr := json.Marshal(struct {
			Context       json.RawMessage `json:"context"`
			RenderedInput string          `json:"rendered_input"`
		}{Context: json.RawMessage(logRecord.ContextJSON), RenderedInput: input})
		if marshalErr != nil {
			return Result{}, fmt.Errorf("agent run context-log serialisieren: %w", marshalErr)
		}
		logRecord.ContextJSON = string(contextJSON)
	}
	renderedSystem, err := renderAgentTemplate(agent.Key+"-system", systemPrompt, inputObject)
	if err != nil {
		return Result{}, err
	}
	if agent.Output == OutputImageAfterText {
		outputSchema += "\n\n" + imagePromptOutputSchema
	}
	renderedOutput, err := renderAgentTemplate(agent.Key+"-output", outputSchema, inputObject)
	if err != nil {
		return Result{}, err
	}
	instructions := renderedSystem + "\noutput format:\n" + renderedOutput
	provider := runOptions.Provider
	if provider == "" {
		provider = agent.Provider
	}
	if provider == "" {
		provider = r.defaultLLMProvider
	}
	metadata, err := json.Marshal(map[string]any{
		"key": agent.Key, "name": agent.Name, "version": agent.Version,
		"model": agent.Model, "provider": provider, "output": string(agent.Output),
		"reasoning_effort": agent.ReasoningEffort,
		"options":          agent.Options, "request_options": runOptions.RequestOptions,
	})
	if err != nil {
		return Result{}, fmt.Errorf("agent metadata serialisieren: %w", err)
	}
	result := Result{PreviousResponseID: runOptions.PreviousResponseID, AgentMetadata: metadata, RenderedPrompt: map[string]string{
		RenderedPromptSystem: renderedSystem, RenderedPromptOutputFormat: renderedOutput, RenderedPromptUserInput: input,
	}}
	// Mark user content as untrusted while keeping the returned templates unchanged.
	if guard := effectivePromptGuard(agent.PromptGuard); guard != "" {
		instructions += "\n\n" + promptGuardInputSpecification + "\n\n" + string(guard) + "\n\n" + promptGuardBlockSpecification
		if input != "" {
			input = fenceUntrustedInput(input)
		}
	}
	images := collectImages(reflect.ValueOf(inputObject))

	// Generate text first, including the image prompt for two-stage image runs.
	if agent.Output == OutputText || agent.Output == OutputImageAfterText {
		text, metadata, err := r.runText(ctx, llmClient, agent, instructions, input, images, runOptions)
		if err != nil {
			return result, err
		}
		result.Text = text
		result.ReasoningText = metadata.ReasoningText
		result.ReasoningSummary = metadata.ReasoningSummary
		result.addMetadata(metadata)
		if effectivePromptGuard(agent.PromptGuard) != "" {
			if err := checkPromptBlock(result); err != nil {
				return result, err
			}
		}
		if agent.Output == OutputImageAfterText {
			input = text
			instructions = ""
		}
	}

	// Send either the rendered input or the generated image prompt to the image provider.
	if agent.Output == OutputImage || agent.Output == OutputImageAfterText {
		image, response, err := r.runImage(ctx, llmClient, agent, instructions, input, images, runOptions)
		if err != nil {
			return result, err
		}
		result.Images = []Image{image}
		result.addMetadata(response)
	}
	return result, nil
}

// resolveAgentPrompts resolves an agent’s prompt templates and metadata.
func resolveAgentPrompts(agent Agent) (string, string, string, Agent, error) {
	return resolveAgentPromptsInternal(agent, nil, false)
}

// resolveAgentPromptsWithInput resolves prompt templates with input-aware frontmatter.
func resolveAgentPromptsWithInput(agent Agent, inputObject any) (string, string, string, Agent, error) {
	return resolveAgentPromptsInternal(agent, inputObject, true)
}

// resolveAgentPromptsInternal loads prompt templates and optionally renders frontmatter.
func resolveAgentPromptsInternal(agent Agent, inputObject any, renderFrontmatter bool) (string, string, string, Agent, error) {
	bundle := map[string]string{}
	var metadata Agent
	files := agent.PromptFiles
	if files != nil && files.Bundle != "" && files.BundleContent != "" {
		return "", "", "", Agent{}, errors.New("PromptFiles.Bundle und BundleContent können nicht gleichzeitig gesetzt sein")
	}
	if files != nil && (files.Bundle != "" || files.BundleContent != "") {
		content := files.BundleContent
		if files.Bundle != "" {
			var err error
			content, err = readAgentFile(files.FS, files.Bundle)
			if err != nil {
				return "", "", "", Agent{}, err
			}
		}
		var err error
		if renderFrontmatter {
			bundle, metadata, err = parsePromptBundleWithInput(content, inputObject)
		} else {
			bundle, metadata, err = parsePromptBundle(content)
		}
		if err != nil {
			return "", "", "", Agent{}, fmt.Errorf("prompt bundle parsen: %w", err)
		}
	}
	resolve := func(inline, path, section string) (string, error) {
		if path != "" {
			return readAgentFile(files.FS, path)
		}
		if inline != "" {
			return inline, nil
		}
		return bundle[section], nil
	}
	systemPrompt, err := resolve(agent.SystemPrompt, promptPath(files, func(p *PromptFiles) string { return p.SystemPrompt }), "system-prompt")
	if err != nil {
		return "", "", "", Agent{}, err
	}
	inputTemplate, err := resolve(agent.InputTemplate, promptPath(files, func(p *PromptFiles) string { return p.InputTemplate }), "input-template")
	if err != nil {
		return "", "", "", Agent{}, err
	}
	outputSchema, err := resolve(agent.OutputSchema, promptPath(files, func(p *PromptFiles) string { return p.OutputSchema }), "output-schema")
	if err != nil {
		return "", "", "", Agent{}, err
	}
	return systemPrompt, inputTemplate, outputSchema, metadata, nil
}

// mergeAgentDefinition merges explicit agent settings with frontmatter defaults.
func mergeAgentDefinition(explicit, frontmatter Agent) Agent {
	if explicit.PromptGuard == "" {
		explicit.PromptGuard = frontmatter.PromptGuard
	}
	if explicit.Key == "" {
		explicit.Key = frontmatter.Key
	}
	if explicit.Name == "" {
		explicit.Name = frontmatter.Name
	}
	if explicit.Version == "" {
		explicit.Version = frontmatter.Version
	}
	if explicit.Model == "" || (isTemplateText(explicit.Model) && frontmatter.Model != "") {
		explicit.Model = frontmatter.Model
	}
	if explicit.Provider == "" {
		explicit.Provider = frontmatter.Provider
	}
	if explicit.Options == nil {
		explicit.Options = frontmatter.Options
	}
	if explicit.ReasoningEffort == "" || (isTemplateText(explicit.ReasoningEffort) && frontmatter.ReasoningEffort != "") {
		explicit.ReasoningEffort = frontmatter.ReasoningEffort
	}
	if len(explicit.ModelOptions) == 0 {
		explicit.ModelOptions = frontmatter.ModelOptions
	}
	if len(explicit.Tools) == 0 {
		explicit.Tools = frontmatter.Tools
	}
	if explicit.Output == "" {
		explicit.Output = frontmatter.Output
	}
	if explicit.Image.Model == "" {
		explicit.Image.Model = frontmatter.Image.Model
	}
	if explicit.Image.Provider == "" {
		explicit.Image.Provider = frontmatter.Image.Provider
	}
	if explicit.Image.Options == nil {
		explicit.Image.Options = frontmatter.Image.Options
	}
	if explicit.Image.Size == "" {
		explicit.Image.Size = frontmatter.Image.Size
	}
	if explicit.Image.Quality == "" {
		explicit.Image.Quality = frontmatter.Image.Quality
	}
	if explicit.Image.OutputFormat == "" {
		explicit.Image.OutputFormat = frontmatter.Image.OutputFormat
	}
	if explicit.LoggingOptions == (LoggingOptions{}) {
		explicit.LoggingOptions = frontmatter.LoggingOptions
	}
	return explicit
}

// isTemplateText reports whether text contains template actions.
func isTemplateText(value string) bool {
	return strings.Contains(value, "{{") && strings.Contains(value, "}}")
}

// promptPath returns the configured path for a prompt file.
func promptPath(files *PromptFiles, get func(*PromptFiles) string) string {
	if files == nil {
		return ""
	}
	return get(files)
}

// readAgentFile reads a prompt file from the configured filesystem.
func readAgentFile(source fs.FS, path string) (string, error) {
	if source == nil {
		return "", fmt.Errorf("agent prompt datei %q angegeben, aber PromptFiles.FS ist nil", path)
	}
	content, err := fs.ReadFile(source, path)
	if err != nil {
		return "", fmt.Errorf("agent prompt datei %q lesen: %w", path, err)
	}
	return string(content), nil
}

// parsePromptBundle parses a prompt bundle and its frontmatter.
func parsePromptBundle(source string) (map[string]string, Agent, error) {
	return parsePromptBundleInternal(source, nil, false)
}

// parsePromptBundleWithInput parses a prompt bundle with input-aware frontmatter.
func parsePromptBundleWithInput(source string, inputObject any) (map[string]string, Agent, error) {
	return parsePromptBundleInternal(source, inputObject, true)
}

// parsePromptBundleInternal parses prompt sections and optionally renders frontmatter.
func parsePromptBundleInternal(source string, inputObject any, renderFrontmatter bool) (map[string]string, Agent, error) {
	metadata := Agent{}
	source = strings.ReplaceAll(source, "\r\n", "\n")
	if strings.HasPrefix(source, "---\n") {
		end := strings.Index(source[4:], "\n---\n")
		if end < 0 {
			return nil, Agent{}, errors.New("frontmatter wurde nicht mit --- geschlossen")
		}
		frontmatterText := source[4 : 4+end]
		if err := validateFrontmatterKeyTemplate(frontmatterText); err != nil {
			return nil, Agent{}, err
		}
		if renderFrontmatter {
			var err error
			frontmatterText, err = renderAgentTemplate("agent-frontmatter", frontmatterText, inputObject)
			if err != nil {
				return nil, Agent{}, err
			}
		}
		decoder := yaml.NewDecoder(strings.NewReader(frontmatterText))
		decoder.KnownFields(true)
		var frontmatter struct {
			PromptGuard     PromptGuard    `yaml:"prompt_guard"`
			Key             string         `yaml:"key"`
			Name            string         `yaml:"name"`
			Version         string         `yaml:"version"`
			Model           string         `yaml:"model"`
			Provider        string         `yaml:"provider"`
			Options         map[string]any `yaml:"options"`
			ReasoningEffort string         `yaml:"reasoning_effort"`
			ModelOptions    []ModelOption  `yaml:"model_options"`
			Tools           []Tool         `yaml:"tools"`
			Output          OutputType     `yaml:"output"`
			Image           ImageOptions   `yaml:"image"`
			LoggingOptions  struct {
				RunLog      bool   `yaml:"run_log"`
				ContextLog  bool   `yaml:"context_log"`
				ResponseLog bool   `yaml:"response_log"`
				TTL         string `yaml:"ttl"`
			} `yaml:"logging_options"`
			AgentOverrides exportedAgentOverrides `yaml:"agent_overrides"`
		}
		if err := decoder.Decode(&frontmatter); err != nil {
			if renderFrontmatter || !strings.Contains(frontmatterText, "{{") {
				return nil, Agent{}, fmt.Errorf("frontmatter lesen: %w", err)
			}
		} else {
			loggingTTL := time.Duration(0)
			if strings.TrimSpace(frontmatter.LoggingOptions.TTL) != "" {
				var err error
				loggingTTL, err = time.ParseDuration(frontmatter.LoggingOptions.TTL)
				if err != nil {
					return nil, Agent{}, fmt.Errorf("frontmatter logging_options.ttl lesen: %w", err)
				}
			}
			metadata = Agent{
				PromptGuard: frontmatter.PromptGuard,
				Key:         frontmatter.Key, Name: frontmatter.Name, Version: frontmatter.Version,
				Model: frontmatter.Model, Provider: frontmatter.Provider, Options: frontmatter.Options, ReasoningEffort: frontmatter.ReasoningEffort,
				ModelOptions: frontmatter.ModelOptions, Tools: frontmatter.Tools,
				Output: frontmatter.Output, Image: frontmatter.Image,
				LoggingOptions: LoggingOptions{
					RunLog: frontmatter.LoggingOptions.RunLog, ContextLog: frontmatter.LoggingOptions.ContextLog,
					ResponseLog: frontmatter.LoggingOptions.ResponseLog, TTL: loggingTTL,
				},
			}
			if err := validateStaticAgentKey(metadata.Key); err != nil {
				return nil, Agent{}, err
			}
			overrides, err := frontmatter.AgentOverrides.toAgent()
			if err != nil {
				return nil, Agent{}, fmt.Errorf("frontmatter agent_overrides lesen: %w", err)
			}
			metadata = applyAgentOverrides(metadata, overrides)
			if err := validateStaticAgentKey(metadata.Key); err != nil {
				return nil, Agent{}, err
			}
		}
		source = source[4+end+len("\n---\n"):]
	}
	sections := map[string]string{}
	var current string
	nestedFence := false
	var content strings.Builder
	for _, line := range strings.SplitAfter(source, "\n") {
		trimmed := strings.TrimSpace(line)
		if current == "" {
			if trimmed == "" {
				continue
			}
			if !strings.HasPrefix(trimmed, "'''") {
				return nil, Agent{}, fmt.Errorf("unerwarteter Inhalt außerhalb eines Abschnitts: %q", trimmed)
			}
			section := strings.TrimSpace(strings.TrimPrefix(trimmed, "'''"))
			switch section {
			case "system-prompt", "input-template", "output-schema":
			default:
				return nil, Agent{}, fmt.Errorf("unbekannter Prompt-Abschnitt %q", section)
			}
			if _, exists := sections[section]; exists {
				return nil, Agent{}, fmt.Errorf("Prompt-Abschnitt %q ist mehrfach definiert", section)
			}
			current = section
			content.Reset()
			continue
		}
		if nestedFence {
			if trimmed == "'''" {
				nestedFence = false
			}
			content.WriteString(line)
			continue
		}
		if trimmed == "'''" {
			sections[current] = strings.TrimSpace(content.String())
			current = ""
			content.Reset()
			continue
		}
		if strings.HasPrefix(trimmed, "'''") && strings.TrimSpace(strings.TrimPrefix(trimmed, "'''")) != "" {
			nestedFence = true
		}
		content.WriteString(line)
	}
	if nestedFence {
		return nil, Agent{}, fmt.Errorf("eingebetteter Prompt-Fence in Abschnitt %q wurde nicht mit ''' geschlossen", current)
	}
	if current != "" {
		return nil, Agent{}, fmt.Errorf("Prompt-Abschnitt %q wurde nicht mit ''' geschlossen", current)
	}
	return sections, metadata, nil
}

// addMetadata adds response metadata and token usage to the result.
func (r *Result) addMetadata(metadata ResponseMetadata) {
	if metadata.ID != "" {
		r.ResponseID = metadata.ID
		r.ResponseIDs = append(r.ResponseIDs, metadata.ID)
	}
	r.Responses = append(r.Responses, metadata)
	usage := metadata.Usage
	r.Usage.InputTokens += usage.InputTokens
	r.Usage.CachedTokens += usage.CachedTokens
	r.Usage.CacheWriteTokens += usage.CacheWriteTokens
	r.Usage.OutputTokens += usage.OutputTokens
	r.Usage.ReasoningTokens += usage.ReasoningTokens
	r.Usage.InputAudioTokens += usage.InputAudioTokens
	r.Usage.OutputAudioTokens += usage.OutputAudioTokens
	r.Usage.AcceptedPredictionTokens += usage.AcceptedPredictionTokens
	r.Usage.RejectedPredictionTokens += usage.RejectedPredictionTokens
	r.Usage.TotalTokens += usage.TotalTokens
}

// responseMetadataFromResponse extracts response metadata from a provider response.
func responseMetadataFromResponse(response *responses.Response, previousResponseID string) ResponseMetadata {
	if response == nil {
		return ResponseMetadata{}
	}
	return ResponseMetadata{ID: response.ID, PreviousResponseID: previousResponseID, Usage: TokenUsage{InputTokens: response.Usage.InputTokens, CachedTokens: response.Usage.InputTokensDetails.CachedTokens, CacheWriteTokens: response.Usage.InputTokensDetails.CacheWriteTokens, OutputTokens: response.Usage.OutputTokens, ReasoningTokens: response.Usage.OutputTokensDetails.ReasoningTokens, TotalTokens: response.Usage.TotalTokens}}
}

// renderAgentTemplate renders a named template with the input object.
func renderAgentTemplate(name, source string, inputObject any) (string, error) {
	t, err := template.New(name).Option("missingkey=error").Parse(source)
	if err != nil {
		return "", fmt.Errorf("agent template %q parsen: %w", name, err)
	}
	var rendered strings.Builder
	if err := t.Execute(&rendered, inputObject); err != nil {
		return "", fmt.Errorf("agent template %q ausführen: %w", name, err)
	}
	return strings.TrimSpace(rendered.String()), nil
}

// runText executes a text request using the selected conversation mode.
func (r *Runner) runText(ctx context.Context, client *openai.Client, agent Agent, instructions, input string, images []ImageInput, options RunOptions) (string, ResponseMetadata, error) {
	mode := options.ConversationMode
	if mode == "" {
		mode = ConversationModeChatCompletions
	}
	if options.PreviousResponseID != "" {
		mode = ConversationModeResponses
	}
	if mode != ConversationModeChatCompletions && mode != ConversationModeResponses {
		return "", ResponseMetadata{}, fmt.Errorf("unbekannter conversation mode %q", mode)
	}
	if mode == ConversationModeResponses {
		return r.runTextResponses(ctx, client, agent, instructions, input, images, options)
	}
	if input == "" && len(images) == 0 {
		return "", ResponseMetadata{}, errors.New("agent input ist leer")
	}
	content := []any{}
	if input != "" {
		content = append(content, map[string]any{"type": "text", "text": input})
	}
	for _, image := range images {
		if len(image.Data) == 0 || strings.TrimSpace(image.MIMEType) == "" {
			return "", ResponseMetadata{}, errors.New("agent image input benötigt MIMEType und Data")
		}
		dataURL := "data:" + image.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(image.Data)
		content = append(content, map[string]any{"type": "image_url", "image_url": map[string]string{"url": dataURL}})
	}
	messages := []any{map[string]any{"role": "system", "content": instructions}, map[string]any{"role": "user", "content": content}}
	request := map[string]any{"model": agent.Model, "messages": messages}
	if len(agent.Tools) > 0 {
		request["tools"] = agent.Tools
	}
	addRequestOptions(request, agent.Options, options.RequestOptions)
	addReasoningEffort(request, agent.ReasoningEffort, false)
	body, err := json.Marshal(request)
	if err != nil {
		return "", ResponseMetadata{}, fmt.Errorf("agent request serialisieren: %w", err)
	}
	var params openai.ChatCompletionNewParams
	if err := json.Unmarshal(body, &params); err != nil {
		return "", ResponseMetadata{}, fmt.Errorf("agent request in SDK-parameter umwandeln: %w", err)
	}
	response, err := client.Chat.Completions.New(ctx, params, option.WithRequestBody("application/json", body))
	if err != nil {
		return "", ResponseMetadata{}, fmt.Errorf("agent %q ausführen: %w", agent.Key, err)
	}
	text := ""
	reasoning := ""
	if len(response.Choices) > 0 {
		text = strings.TrimSpace(response.Choices[0].Message.Content)
		var message struct {
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
		}
		if json.Unmarshal([]byte(response.Choices[0].Message.RawJSON()), &message) == nil {
			reasoning = message.ReasoningContent
			if reasoning == "" {
				reasoning = message.Reasoning
			}
		}
	}
	usage := TokenUsage{
		InputTokens:              response.Usage.PromptTokens,
		CachedTokens:             response.Usage.PromptTokensDetails.CachedTokens,
		CacheWriteTokens:         response.Usage.PromptTokensDetails.CacheWriteTokens,
		InputAudioTokens:         response.Usage.PromptTokensDetails.AudioTokens,
		OutputTokens:             response.Usage.CompletionTokens,
		ReasoningTokens:          response.Usage.CompletionTokensDetails.ReasoningTokens,
		OutputAudioTokens:        response.Usage.CompletionTokensDetails.AudioTokens,
		AcceptedPredictionTokens: response.Usage.CompletionTokensDetails.AcceptedPredictionTokens,
		RejectedPredictionTokens: response.Usage.CompletionTokensDetails.RejectedPredictionTokens,
		TotalTokens:              response.Usage.TotalTokens,
	}
	return text, ResponseMetadata{ID: response.ID, Usage: usage, ReasoningText: reasoning}, nil
}

// runTextResponses executes a text request through the Responses API.
func (r *Runner) runTextResponses(ctx context.Context, client *openai.Client, agent Agent, instructions, input string, images []ImageInput, options RunOptions) (string, ResponseMetadata, error) {
	if input == "" && len(images) == 0 {
		return "", ResponseMetadata{}, errors.New("agent input ist leer")
	}
	content := make([]responses.ResponseInputContentUnionParam, 0, len(images)+1)
	if input != "" {
		content = append(content, responses.ResponseInputContentUnionParam{OfInputText: &responses.ResponseInputTextParam{Text: input}})
	}
	for _, image := range images {
		if len(image.Data) == 0 || strings.TrimSpace(image.MIMEType) == "" {
			return "", ResponseMetadata{}, errors.New("agent image input benötigt MIMEType und Data")
		}
		url := "data:" + image.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(image.Data)
		content = append(content, responses.ResponseInputContentUnionParam{OfInputImage: &responses.ResponseInputImageParam{Detail: responses.ResponseInputImageDetailAuto, ImageURL: openai.String(url)}})
	}
	request := map[string]any{"model": agent.Model, "instructions": instructions, "input": []any{map[string]any{"role": "user", "content": content}}, "store": false}
	addRunOptions(request, options)
	if len(agent.Tools) > 0 {
		request["tools"] = agent.Tools
	}
	addRequestOptions(request, agent.Options, options.RequestOptions)
	addReasoningEffort(request, agent.ReasoningEffort, true)
	body, err := json.Marshal(request)
	if err != nil {
		return "", ResponseMetadata{}, err
	}
	var params responses.ResponseNewParams
	if err = json.Unmarshal(body, &params); err != nil {
		return "", ResponseMetadata{}, err
	}
	response, err := client.Responses.New(ctx, params, option.WithRequestBody("application/json", body))
	if err != nil {
		return "", ResponseMetadata{}, fmt.Errorf("agent %q ausführen: %w", agent.Key, err)
	}
	text := strings.TrimSpace(response.OutputText())
	var reasoningText, reasoningSummary []string
	for _, item := range response.Output {
		if item.Type != "reasoning" {
			continue
		}
		reasoning := item.AsReasoning()
		for _, part := range reasoning.Content {
			reasoningText = append(reasoningText, part.Text)
		}
		for _, part := range reasoning.Summary {
			reasoningSummary = append(reasoningSummary, part.Text)
		}
	}
	usage := TokenUsage{InputTokens: response.Usage.InputTokens, CachedTokens: response.Usage.InputTokensDetails.CachedTokens, CacheWriteTokens: response.Usage.InputTokensDetails.CacheWriteTokens, OutputTokens: response.Usage.OutputTokens, ReasoningTokens: response.Usage.OutputTokensDetails.ReasoningTokens, TotalTokens: response.Usage.TotalTokens}
	return text, ResponseMetadata{ID: response.ID, PreviousResponseID: options.PreviousResponseID, Usage: usage, ReasoningText: strings.Join(reasoningText, "\n"), ReasoningSummary: strings.Join(reasoningSummary, "\n")}, nil
}

// runImage executes an image request with the configured provider.
func (r *Runner) runImage(ctx context.Context, client *openai.Client, agent Agent, instructions, input string, images []ImageInput, options RunOptions) (Image, ResponseMetadata, error) {
	provider := agent.Image.Provider
	if provider == "" {
		provider = "openai"
	}
	prompt := strings.TrimSpace(instructions + "\n\n" + input)
	if prompt == "" {
		return Image{}, ResponseMetadata{}, errors.New("agent image prompt ist leer")
	}
	imageProvider := r.imageProviders[provider]
	if imageProvider == nil {
		return Image{}, ResponseMetadata{}, fmt.Errorf("unbekannter image provider %q", provider)
	}
	imageOptions := map[string]any{}
	for k, v := range agent.Image.Options {
		imageOptions[k] = v
	}
	image, metadata, err := imageProvider.GenerateImage(ctx, ImageProviderRequest{Prompt: prompt, Model: agent.Image.Model, Options: imageOptions, Agent: agent, Instructions: instructions, Input: input, Images: images, RunOptions: options, Client: client})
	if err != nil {
		return Image{}, ResponseMetadata{}, err
	}
	return image, ResponseMetadata{ID: metadata.ResponseID, PreviousResponseID: options.PreviousResponseID, Usage: metadata.Usage}, nil
}

// addReasoningEffort supplies the agent default unless provider options override it.
func addReasoningEffort(request map[string]any, effort string, responsesAPI bool) {
	if strings.TrimSpace(effort) == "" {
		return
	}
	if !responsesAPI {
		if _, exists := request["reasoning_effort"]; !exists {
			request["reasoning_effort"] = effort
		}
		return
	}
	if _, exists := request["reasoning"]; !exists {
		request["reasoning"] = map[string]any{"effort": effort}
	}
}

// addRunOptions adds conversation state to a provider request.
func addRunOptions(request map[string]any, options RunOptions) {
	if options.PreviousResponseID != "" {
		request["previous_response_id"] = options.PreviousResponseID
	}
}

// addRequestOptions merges provider options without overriding protected request fields.
func addRequestOptions(request map[string]any, defaults, overrides map[string]any) {
	// Protect runner-owned fields while allowing runtime options to override defaults.
	protected := make(map[string]bool, len(request)+1)
	for key := range request {
		protected[key] = true
	}
	protected["previous_response_id"] = true
	for key, value := range defaults {
		if !protected[key] {
			request[key] = value
		}
	}
	for key, value := range overrides {
		if !protected[key] {
			request[key] = value
		}
	}
}

// runMetadataJSON encodes identifying agent metadata for the run log.
func runMetadataJSON(agent Agent) string {
	metadata := map[string]string{}
	if agent.Key != "" {
		metadata["agent_key"] = agent.Key
	}
	if agent.Version != "" {
		metadata["agent_version"] = agent.Version
	}
	encoded, _ := json.Marshal(metadata)
	return string(encoded)
}

// saveRunLog records the outcome and usage of an agent run.
func saveRunLog(ctx context.Context, logger RunLogger, record *RunLogRecord, result *Result, runErr *error, options LoggingOptions) {
	if record == nil || logger == nil {
		return
	}
	record.EndedAt = time.Now().UTC()
	if responseIDs, err := json.Marshal(result.ResponseIDs); err != nil {
		*runErr = errors.Join(*runErr, fmt.Errorf("agent run response ids serialisieren: %w", err))
	} else {
		record.ResponseIDsJSON = string(responseIDs)
	}
	record.InputTokens = result.Usage.InputTokens
	record.CachedTokens = result.Usage.CachedTokens
	record.CacheWriteTokens = result.Usage.CacheWriteTokens
	record.OutputTokens = result.Usage.OutputTokens
	record.ReasoningTokens = result.Usage.ReasoningTokens
	record.InputAudioTokens = result.Usage.InputAudioTokens
	record.OutputAudioTokens = result.Usage.OutputAudioTokens
	record.AcceptedPredictionTokens = result.Usage.AcceptedPredictionTokens
	record.RejectedPredictionTokens = result.Usage.RejectedPredictionTokens
	record.TotalTokens = result.Usage.TotalTokens
	if options.ResponseLog {
		responseJSON, err := json.Marshal(struct {
			Text   string  `json:"text,omitempty"`
			Images []Image `json:"images,omitempty"`
		}{Text: result.Text, Images: result.Images})
		if err != nil {
			*runErr = errors.Join(*runErr, fmt.Errorf("agent run response-log serialisieren: %w", err))
		} else {
			record.ResponseJSON = string(responseJSON)
		}
	}
	if *runErr != nil {
		record.ErrorMessage = (*runErr).Error()
	}
	if err := logger.SaveRun(ctx, *record); err != nil {
		*runErr = errors.Join(*runErr, fmt.Errorf("agent run log speichern: %w", err))
	}
}

// collectImages collects image inputs from an input value.
func collectImages(value reflect.Value) []ImageInput {
	if !value.IsValid() {
		return nil
	}
	if value.Kind() == reflect.Interface || value.Kind() == reflect.Pointer {
		if value.IsNil() {
			return nil
		}
		return collectImages(value.Elem())
	}
	if value.CanInterface() {
		if image, ok := value.Interface().(ImageInput); ok {
			return []ImageInput{image}
		}
	}
	var found []ImageInput
	switch value.Kind() {
	case reflect.Map:
		iter := value.MapRange()
		for iter.Next() {
			found = append(found, collectImages(iter.Value())...)
		}
	case reflect.Slice, reflect.Array:
		for i := 0; i < value.Len(); i++ {
			found = append(found, collectImages(value.Index(i))...)
		}
	case reflect.Struct:
		for i := 0; i < value.NumField(); i++ {
			if value.Field(i).CanInterface() {
				found = append(found, collectImages(value.Field(i))...)
			}
		}
	}
	return found
}
