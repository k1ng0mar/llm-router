package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"llm-router/internal/catalog"
	"llm-router/internal/config"
	"llm-router/internal/provider"
	"llm-router/internal/route"
	"llm-router/internal/store"
)

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestAnthropicToOpenAIRequestShape(t *testing.T) {
	raw := `{
		"model": "media",
		"max_tokens": 1024,
		"system": [{"type": "text", "text": "Be terse."}],
		"messages": [
			{"role": "user", "content": [
				{"type": "text", "text": "look at this"},
				{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
			]},
			{"role": "assistant", "content": [
				{"type": "text", "text": "checking"},
				{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}
			]},
			{"role": "user", "content": [
				{"type": "tool_result", "tool_use_id": "toolu_1", "content": "result-text"}
			]}
		],
		"tools": [{"name": "lookup", "description": "find things", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}],
		"tool_choice": {"type": "any"},
		"stream": true
	}`

	out, stream, err := anthropicToOpenAIRequest([]byte(raw))
	if err != nil {
		t.Fatal(err)
	}
	if !stream {
		t.Fatal("expected stream=true")
	}
	if out["model"] != "media" {
		t.Fatalf("model = %v", out["model"])
	}
	if out["tool_choice"] != "required" {
		t.Fatalf("tool_choice = %v", out["tool_choice"])
	}
	tools, _ := out["tools"].([]any)
	if len(tools) != 1 {
		t.Fatalf("tools = %v", out["tools"])
	}
	fn := tools[0].(map[string]any)["function"].(map[string]any)
	if fn["name"] != "lookup" {
		t.Fatalf("tool name = %v", fn["name"])
	}

	msgs, _ := out["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("messages = %d: %v", len(msgs), msgs)
	}
	if msgs[0].(map[string]any)["role"] != "system" {
		t.Fatalf("first message should be system: %v", msgs[0])
	}
	userParts, _ := msgs[1].(map[string]any)["content"].([]any)
	if len(userParts) != 2 {
		t.Fatalf("user parts = %v", userParts)
	}
	img := userParts[1].(map[string]any)
	if img["type"] != "image_url" {
		t.Fatalf("image part = %v", img)
	}
	assistant := msgs[2].(map[string]any)
	tcs, _ := assistant["tool_calls"].([]any)
	if len(tcs) != 1 {
		t.Fatalf("tool_calls = %v", assistant)
	}
	toolMsg := msgs[3].(map[string]any)
	if toolMsg["role"] != "tool" || toolMsg["tool_call_id"] != "toolu_1" || toolMsg["content"] != "result-text" {
		t.Fatalf("tool message = %v", toolMsg)
	}
}

func TestConvertOpenAIResponseToAnthropic(t *testing.T) {
	body := []byte(`{
		"id": "chatcmpl-9", "model": "cm",
		"choices": [{"message": {"role": "assistant", "content": "hi", "tool_calls": [
			{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": \"x\"}"}}
		]}, "finish_reason": "tool_calls"}],
		"usage": {"prompt_tokens": 11, "completion_tokens": 7}
	}`)
	var out map[string]any
	if err := json.Unmarshal(convertOpenAIResponseToAnthropic(body), &out); err != nil {
		t.Fatal(err)
	}
	if out["type"] != "message" || out["stop_reason"] != "tool_use" {
		t.Fatalf("out = %v", out)
	}
	content, _ := out["content"].([]any)
	if len(content) != 2 {
		t.Fatalf("content = %v", content)
	}
	usage := out["usage"].(map[string]any)
	if usage["input_tokens"] != float64(11) || usage["output_tokens"] != float64(7) {
		t.Fatalf("usage = %v", usage)
	}
}

func anthropicHarness(t *testing.T, upstream http.HandlerFunc) *httptest.Server {
	t.Helper()
	up := httptest.NewServer(upstream)
	t.Cleanup(up.Close)

	cfg := &config.Config{
		Default:        "chat",
		RouterKey:      "testkey",
		InsecureNoAuth: false,
		Pools:          map[string][]string{"chat": {"chatp:cm"}},
		Providers:      config.Providers{Custom: map[string]*config.Provider{"chatp": {BaseURL: up.URL, Keys: []string{"ck"}}}},
		Fallback:       config.FallbackCfg{TimeoutS: 30, Strategy: "round_robin", KeyCooldownS: 60},
	}
	g := catalog.NewGate(map[string]catalog.ModelInfo{
		"chatp:cm": {ContextWindow: 100000, Vision: true},
	})
	st, err := store.Open(filepath.Join(t.TempDir(), "anthropic.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	r := route.NewRouter(cfg, g, &provider.Client{HTTP: http.DefaultClient})
	s := New(cfg, st, r, g)
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return ts
}

func postJSON(t *testing.T, url, body string, headers map[string]string) (int, string) {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b)
}

func TestAnthropicMessagesEndToEnd(t *testing.T) {
	ts := anthropicHarness(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		io.WriteString(w, `{"id":"chatcmpl-1","model":"cm","choices":[{"message":{"role":"assistant","content":"chat-response"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}`)
	})

	status, body := postJSON(t, ts.URL+"/v1/messages", `{
		"model": "chat", "max_tokens": 100,
		"messages": [{"role": "user", "content": "hi"}]
	}`, map[string]string{"x-api-key": "testkey"})

	if status != 200 {
		t.Fatalf("status = %d, body = %s", status, body)
	}
	var out map[string]any
	if err := json.Unmarshal([]byte(body), &out); err != nil {
		t.Fatal(err)
	}
	if out["type"] != "message" {
		t.Fatalf("out = %v", out)
	}
	content, _ := out["content"].([]any)
	if len(content) != 1 || content[0].(map[string]any)["text"] != "chat-response" {
		t.Fatalf("content = %v", content)
	}
}

func TestAnthropicMessagesTextBlocksOnly(t *testing.T) {
	// Claude Code sends text as content blocks, not bare strings. The
	// text-only flush path used to panic on the block maps, Go dropped
	// the connection, and Cloudflare answered 502 for every turn.
	ts := anthropicHarness(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		io.WriteString(w, `{"id":"chatcmpl-1","model":"cm","choices":[{"message":{"role":"assistant","content":"chat-response"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}`)
	})

	status, body := postJSON(t, ts.URL+"/v1/messages", `{
		"model": "chat", "max_tokens": 100,
		"system": [{"type": "text", "text": "You are a tester."}],
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": " there"}]}
		]
	}`, map[string]string{"x-api-key": "testkey"})

	if status != 200 {
		t.Fatalf("status = %d, body = %s", status, body)
	}
	if !strings.Contains(body, "chat-response") {
		t.Fatalf("body = %s", body)
	}
}

func TestAnthropicMessagesRejectsMissingKey(t *testing.T) {
	ts := anthropicHarness(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})

	status, body := postJSON(t, ts.URL+"/v1/messages", `{
		"model": "chat", "max_tokens": 10,
		"messages": [{"role": "user", "content": "hi"}]
	}`, nil)

	if status != http.StatusUnauthorized {
		t.Fatalf("status = %d, body = %s", status, body)
	}
	if !strings.Contains(body, "authentication_error") {
		t.Fatalf("expected anthropic error shape, got %s", body)
	}
}

func TestAnthropicStreamingTranslation(t *testing.T) {
	ts := anthropicHarness(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		io.WriteString(w, "data: {\"id\":\"chatcmpl-1\",\"model\":\"cm\",\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n")
		io.WriteString(w, "data: {\"id\":\"chatcmpl-1\",\"model\":\"cm\",\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n")
		io.WriteString(w, "data: [DONE]\n\n")
	})

	status, body := postJSON(t, ts.URL+"/v1/messages", `{
		"model": "chat", "max_tokens": 100, "stream": true,
		"messages": [{"role": "user", "content": "hi"}]
	}`, map[string]string{"x-api-key": "testkey"})

	if status != 200 {
		t.Fatalf("status = %d, body = %s", status, body)
	}
	for _, want := range []string{
		"event: message_start",
		"event: content_block_start",
		"\"Hello \"",
		"\"world\"",
		"event: content_block_stop",
		"event: message_delta",
		"\"stop_reason\":\"end_turn\"",
		"event: message_stop",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("missing %q in:\n%s", want, body)
		}
	}
}

func TestOpenAIPathUnchanged(t *testing.T) {
	ts := anthropicHarness(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(200)
		io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"chat-response"}}]}`)
	})

	status, body := postJSON(t, ts.URL+"/v1/chat/completions", `{
		"model": "chat",
		"messages": [{"role": "user", "content": "hi"}]
	}`, map[string]string{"Authorization": "Bearer testkey"})

	if status != 200 || !strings.Contains(body, "chat-response") {
		t.Fatalf("status = %d, body = %s", status, body)
	}
}

var _ = mustJSON
