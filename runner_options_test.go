package agents

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

type testRunLogger struct{ record RunLogRecord }

func (l *testRunLogger) SaveRun(_ context.Context, record RunLogRecord) error {
	l.record = record
	return nil
}

// RoundTrip executes the configured HTTP transport function.
func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestEmptyTextResponsePreservesUsage(t *testing.T) {
	for _, mode := range []ConversationMode{ConversationModeChatCompletions, ConversationModeResponses} {
		t.Run(string(mode), func(t *testing.T) {
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				body := `{"id":"response-id","choices":[{"message":{"content":""}}],"usage":{"prompt_tokens":12,"prompt_tokens_details":{"cached_tokens":5,"cache_write_tokens":4,"audio_tokens":3},"completion_tokens":9,"completion_tokens_details":{"reasoning_tokens":2,"audio_tokens":3,"accepted_prediction_tokens":1,"rejected_prediction_tokens":2},"total_tokens":21}}`
				if mode == ConversationModeResponses {
					body = `{"id":"response-id","output":[],"usage":{"input_tokens":12,"input_tokens_details":{"cached_tokens":5,"cache_write_tokens":4},"output_tokens":9,"output_tokens_details":{"reasoning_tokens":2},"total_tokens":21}}`
				}
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
			})}
			logger := &testRunLogger{}
			runner := NewRunner(RunnerConfig{APIKey: "test", BaseURL: "http://mock/v1", HTTPClient: client, Logger: logger})
			result, err := runner.Run(context.Background(), Agent{Key: "test", Model: "model", InputTemplate: "input", LoggingOptions: LoggingOptions{RunLog: true}}, nil, RunOptions{ConversationMode: mode})
			if err != nil {
				t.Fatal(err)
			}
			want := TokenUsage{InputTokens: 12, CachedTokens: 5, CacheWriteTokens: 4, OutputTokens: 9, ReasoningTokens: 2, TotalTokens: 21}
			if mode == ConversationModeChatCompletions {
				want.InputAudioTokens = 3
				want.OutputAudioTokens = 3
				want.AcceptedPredictionTokens = 1
				want.RejectedPredictionTokens = 2
			}
			if result.Text != "" || result.ResponseID != "response-id" || result.Usage != want || len(result.Responses) != 1 || result.Responses[0].Usage != want {
				t.Fatalf("unexpected result: %+v", result)
			}
			if logger.record.CachedTokens != want.CachedTokens || logger.record.CacheWriteTokens != want.CacheWriteTokens || logger.record.ReasoningTokens != want.ReasoningTokens || logger.record.InputAudioTokens != want.InputAudioTokens || logger.record.OutputAudioTokens != want.OutputAudioTokens || logger.record.AcceptedPredictionTokens != want.AcceptedPredictionTokens || logger.record.RejectedPredictionTokens != want.RejectedPredictionTokens {
				t.Fatalf("unexpected usage in run log: %+v", logger.record)
			}
		})
	}
}

func TestReasoningResponse(t *testing.T) {
	for _, tc := range []struct {
		name    string
		mode    ConversationMode
		body    string
		summary string
	}{
		{"chat reasoning_content", ConversationModeChatCompletions, `{"id":"id","choices":[{"message":{"content":"","reasoning_content":"thinking"}}]}`, ""},
		{"chat reasoning", ConversationModeChatCompletions, `{"id":"id","choices":[{"message":{"content":"","reasoning":"thinking"}}]}`, ""},
		{"responses", ConversationModeResponses, `{"id":"id","output":[{"id":"r","type":"reasoning","content":[{"type":"reasoning_text","text":"thinking"}],"summary":[{"type":"summary_text","text":"summary"}]}]}`, "summary"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(tc.body)), Request: r}, nil
			})}
			runner := NewRunner(RunnerConfig{APIKey: "test", BaseURL: "http://mock/v1", HTTPClient: client})
			result, err := runner.Run(context.Background(), Agent{Key: "test", Model: "model", InputTemplate: "input"}, nil, RunOptions{ConversationMode: tc.mode})
			if err != nil {
				t.Fatal(err)
			}
			if result.Text != "" || result.ReasoningText != "thinking" || result.ReasoningSummary != tc.summary || len(result.Responses) != 1 || result.Responses[0].ReasoningText != result.ReasoningText || result.Responses[0].ReasoningSummary != result.ReasoningSummary {
				t.Fatalf("unexpected result: %+v", result)
			}
		})
	}
}

// TestImageInputSentToTextProvider checks that image data reaches both text APIs.
func TestImageInputSentToTextProvider(t *testing.T) {
	for _, mode := range []ConversationMode{ConversationModeChatCompletions, ConversationModeResponses} {
		t.Run(string(mode), func(t *testing.T) {
			var request map[string]any
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Fatal(err)
				}
				body := `{"id":"chat","choices":[{"message":{"content":"description"}}]}`
				if mode == ConversationModeResponses {
					body = `{"id":"response","output":[{"type":"message","content":[{"type":"output_text","text":"description"}]}]}`
				}
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
			})}
			runner := NewRunner(RunnerConfig{APIKey: "test", BaseURL: "http://mock/v1", HTTPClient: client})
			agent := Agent{Key: "photo", Model: "vision", SystemPrompt: "Describe the image.", InputTemplate: "Task: {{.Purpose}}"}
			input := struct {
				Purpose string
				Photo   ImageInput
			}{Purpose: "describe", Photo: ImageInput{MIMEType: "image/jpeg", Data: []byte("photo")}}
			if _, err := runner.Run(context.Background(), agent, input, RunOptions{ConversationMode: mode}); err != nil {
				t.Fatal(err)
			}
			var content []any
			if mode == ConversationModeResponses {
				content = request["input"].([]any)[0].(map[string]any)["content"].([]any)
			} else {
				content = request["messages"].([]any)[1].(map[string]any)["content"].([]any)
			}
			image := content[1].(map[string]any)
			if mode == ConversationModeResponses {
				if image["type"] != "input_image" || image["image_url"] != "data:image/jpeg;base64,cGhvdG8=" {
					t.Fatalf("unexpected image content: %#v", image)
				}
			} else if image["type"] != "image_url" || image["image_url"].(map[string]any)["url"] != "data:image/jpeg;base64,cGhvdG8=" {
				t.Fatalf("unexpected image content: %#v", image)
			}
		})
	}
}

// TestRequestOptionsSentToProviders checks that provider requests include the correct options.
func TestRequestOptionsSentToProviders(t *testing.T) {
	for _, mode := range []ConversationMode{ConversationModeChatCompletions, ConversationModeResponses} {
		t.Run(string(mode), func(t *testing.T) {
			var request map[string]any
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
				}
				body := `{"id":"chat","choices":[{"message":{"content":"ok"}}]}`
				if mode == ConversationModeResponses {
					body = `{"id":"resp","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`
				}
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
			})}
			runner := NewRunner(RunnerConfig{APIKey: "test", BaseURL: "http://example.com", HTTPClient: client})
			agent := Agent{Key: "test", Model: "model", ReasoningEffort: "medium", SystemPrompt: "system", InputTemplate: "input", Options: map[string]any{"custom_provider_field": map[string]any{"enabled": true}, "model": "bad", "temperature": 0.2}}
			_, err := runner.Run(context.Background(), agent, nil, RunOptions{ConversationMode: mode, RequestOptions: map[string]any{"model": "bad2", "temperature": 0.8, "messages": "bad", "input": "bad"}})
			if err != nil {
				t.Fatal(err)
			}
			if request["model"] != "model" || request["temperature"] != 0.8 || request["custom_provider_field"] == nil {
				t.Fatalf("unexpected request: %#v", request)
			}
			if mode == ConversationModeChatCompletions && request["reasoning_effort"] != "medium" {
				t.Fatalf("missing chat reasoning effort: %#v", request)
			}
			if mode == ConversationModeResponses {
				reasoning, ok := request["reasoning"].(map[string]any)
				if !ok || reasoning["effort"] != "medium" {
					t.Fatalf("missing responses reasoning effort: %#v", request)
				}
			}
			if _, ok := request["metadata"]; ok {
				t.Fatalf("unexpected metadata: %#v", request)
			}
			if _, ok := request["prompt_cache_key"]; ok {
				t.Fatalf("unexpected cache key: %#v", request)
			}
			if mode == ConversationModeChatCompletions && request["messages"] == "bad" {
				t.Fatal("messages overwritten")
			}
			if mode == ConversationModeResponses && request["input"] == "bad" {
				t.Fatal("input overwritten")
			}
		})
	}
}

// TestFrontmatterOptionsAndConversationEndToEnd checks frontmatter options and conversation modes end to end.
func TestFrontmatterOptionsAndConversationEndToEnd(t *testing.T) {
	const bundle = `---
key: bundle-agent
model: yaml-model
options:
  temperature: 0.25
  vendor_config:
    mode: precise
  model: forbidden
  previous_response_id: forbidden
---
'''system-prompt
Be helpful.
'''
'''input-template
Hello {{.Name}}
'''
'''output-schema
Text
'''
`
	for _, tc := range []struct {
		name           string
		opts           RunOptions
		path, previous string
	}{
		{name: "default chat", path: "/chat/completions"},
		{name: "responses initial", opts: RunOptions{ConversationMode: ConversationModeResponses}, path: "/responses"},
		{name: "responses continuation", opts: RunOptions{PreviousResponseID: "resp_before", ModelOverride: "override-model", RequestOptions: map[string]any{"temperature": 0.8, "previous_response_id": "wrong", "store": true}}, path: "/responses", previous: "resp_before"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var request map[string]any
			var path string
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				path = r.URL.Path
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Fatal(err)
				}
				body := `{"id":"chat-id","choices":[{"message":{"content":"answer"}}]}`
				if strings.HasSuffix(path, "/responses") {
					body = `{"id":"response-id","output":[{"type":"message","content":[{"type":"output_text","text":"answer"}]}]}`
				}
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
			})}
			runner := NewRunner(RunnerConfig{APIKey: "test", BaseURL: "http://mock/v1", HTTPClient: client})
			result, err := runner.Run(context.Background(), Agent{PromptFiles: &PromptFiles{BundleContent: bundle}}, map[string]any{"Name": "Ada"}, tc.opts)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasSuffix(path, tc.path) || result.Text != "answer" {
				t.Fatalf("path=%q result=%+v", path, result)
			}
			if result.RenderedPrompt[RenderedPromptSystem] != "Be helpful." || result.RenderedPrompt[RenderedPromptOutputFormat] != "Text" || result.RenderedPrompt[RenderedPromptUserInput] != "Hello Ada" {
				t.Fatalf("unexpected rendered prompts: %+v", result)
			}
			expectedModel := "yaml-model"
			expectedTemp := 0.25
			if tc.previous != "" {
				expectedModel = "override-model"
				expectedTemp = 0.8
			}
			if request["model"] != expectedModel || request["temperature"] != expectedTemp {
				t.Fatalf("wrong options: %#v", request)
			}
			var metadata map[string]any
			if err := json.Unmarshal(result.AgentMetadata, &metadata); err != nil {
				t.Fatal(err)
			}
			if metadata["key"] != "bundle-agent" || metadata["model"] != expectedModel || metadata["provider"] != "openai" || metadata["output"] != "text" {
				t.Fatalf("unexpected agent metadata: %#v", metadata)
			}
			providerOptions, ok := metadata["options"].(map[string]any)
			if !ok || providerOptions["temperature"] != 0.25 || providerOptions["vendor_config"] == nil {
				t.Fatalf("missing provider options: %#v", metadata)
			}
			if tc.previous != "" {
				requestOptions, ok := metadata["request_options"].(map[string]any)
				if !ok || requestOptions["temperature"] != 0.8 {
					t.Fatalf("missing request options: %#v", metadata)
				}
			}
			vendor, ok := request["vendor_config"].(map[string]any)
			if !ok || vendor["mode"] != "precise" {
				t.Fatalf("missing provider option: %#v", request)
			}
			previous, present := request["previous_response_id"]
			if (tc.previous == "" && present) || (tc.previous != "" && previous != tc.previous) {
				t.Fatalf("wrong previous response: %#v", request)
			}
			if tc.path == "/responses" && request["store"] != false {
				t.Fatalf("store overwritten: %#v", request)
			}
			for _, key := range []string{"metadata", "prompt_cache_key", "dashboard_correlation"} {
				if _, ok := request[key]; ok {
					t.Fatalf("unexpected %s: %#v", key, request)
				}
			}
		})
	}
}

// TestImageRequestOptionsEndToEnd checks image request options end to end.
func TestImageRequestOptionsEndToEnd(t *testing.T) {
	var request map[string]any
	var host string
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		host = r.URL.Host
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		body := `{"id":"image-response","usage":{"input_tokens":12,"output_tokens":3,"total_tokens":15},"output":[{"type":"image_generation_call","id":"call","result":"aGVsbG8="}]}`
		return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
	})}
	runner := NewRunner(RunnerConfig{APIKey: "test", BaseURL: "http://mock/v1", HTTPClient: client})
	if err := runner.RegisterLLMProvider("alternate", LLMProviderConfig{APIKey: "alternate-key", BaseURL: "http://alternate/v1"}); err != nil {
		t.Fatal(err)
	}
	if err := runner.RegisterImageProvider("openai", OpenAIImageProvider{}); err != nil {
		t.Fatal(err)
	}
	agent := Agent{Key: "image", Model: "text-model", ReasoningEffort: "medium", SystemPrompt: "draw", InputTemplate: "cat", Output: OutputImage, Options: map[string]any{"vendor_option": true}, Image: ImageOptions{Model: "image-model", Options: map[string]any{"background": "transparent", "size": "1024x1536", "model": "wrong"}}}
	result, err := runner.Run(context.Background(), agent, nil, RunOptions{Provider: "alternate", PreviousResponseID: "previous", RequestOptions: map[string]any{"tools": "forbidden", "store": true, "model": "wrong", "vendor_option": "override"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Images) != 1 || string(result.Images[0].Data) != "hello" {
		t.Fatalf("unexpected result: %+v", result)
	}
	if host != "alternate" || result.Usage.TotalTokens != 15 {
		t.Fatalf("wrong provider or usage: host=%q result=%+v", host, result)
	}
	if request["model"] != "text-model" || request["store"] != false || request["previous_response_id"] != "previous" || request["vendor_option"] != "override" {
		t.Fatalf("unexpected request: %#v", request)
	}
	if toolList, ok := request["tools"].([]any); !ok {
		t.Fatalf("tools overwritten: %#v", request)
	} else if tool := toolList[0].(map[string]any); tool["background"] != "transparent" || tool["size"] != "1024x1536" || tool["model"] != "image-model" {
		t.Fatalf("incorrect image options: %#v", tool)
	}
	if reasoning, ok := request["reasoning"].(map[string]any); !ok || reasoning["effort"] != "medium" {
		t.Fatalf("missing image reasoning effort: %#v", request)
	}
}

// TestReasoningEffortOverrides checks that explicit provider options take precedence.
func TestReasoningEffortOverrides(t *testing.T) {
	for _, responsesAPI := range []bool{false, true} {
		key := "reasoning_effort"
		var value any = "high"
		if responsesAPI {
			key = "reasoning"
			value = map[string]any{"effort": "high", "summary": "auto"}
		}
		request := map[string]any{}
		addRequestOptions(request, map[string]any{key: value}, nil)
		addReasoningEffort(request, "low", responsesAPI)
		if responsesAPI {
			if reasoning := request[key].(map[string]any); reasoning["effort"] != "high" || reasoning["summary"] != "auto" {
				t.Fatalf("responses options overwritten: %#v", request)
			}
		} else if request[key] != "high" {
			t.Fatalf("chat option overwritten: %#v", request)
		}
	}
}

// TestProviderOverrideEndToEnd checks provider overrides end to end.
func TestProviderOverrideEndToEnd(t *testing.T) {
	var host, authorization string
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		host = r.URL.Host
		authorization = r.Header.Get("Authorization")
		return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(`{"id":"chat","choices":[{"message":{"content":"ok"}}]}`)), Request: r}, nil
	})}
	runner := NewRunner(RunnerConfig{APIKey: "default-key", BaseURL: "http://default.example/v1", HTTPClient: client})
	if err := runner.RegisterLLMProvider("other", LLMProviderConfig{APIKey: "other-key", BaseURL: "http://other.example/v1"}); err != nil {
		t.Fatal(err)
	}
	agent := Agent{Key: "test", Model: "model", Provider: "openai", SystemPrompt: "system", InputTemplate: "input"}
	result, err := runner.Run(context.Background(), agent, nil, RunOptions{Provider: "other"})
	if err != nil {
		t.Fatal(err)
	}
	if result.Text != "ok" || host != "other.example" || authorization != "Bearer other-key" {
		t.Fatalf("provider override failed: host=%q authorization=%q result=%+v", host, authorization, result)
	}
}
