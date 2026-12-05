package server

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Anthropic Messages API front door.
//
// The router's core contract is OpenAI-shaped (see provider/translate.go):
// inbound /v1/chat/completions, outbound translated per provider. This
// handler lets Anthropic-format clients (Claude Code and friends) use the
// same pipeline: the request is converted to the OpenAI shape, run through
// handleChat unchanged, and the response (buffered JSON or SSE stream) is
// translated back. The OpenAI path itself is not modified here beyond the
// shared authorized() helper accepting x-api-key.

func anthropicError(w http.ResponseWriter, status int, errType, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    errType,
			"message": message,
		},
	})
}

func anthropicErrorTypeForStatus(status int) string {
	switch {
	case status == http.StatusUnauthorized:
		return "authentication_error"
	case status == http.StatusForbidden:
		return "permission_error"
	case status == http.StatusNotFound:
		return "not_found_error"
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status >= 400 && status < 500:
		return "invalid_request_error"
	default:
		return "api_error"
	}
}

func (s *Server) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		anthropicError(w, http.StatusUnauthorized, "authentication_error", "unauthorized")
		return
	}

	raw, err := io.ReadAll(io.LimitReader(r.Body, 64<<20))
	if err != nil {
		anthropicError(w, http.StatusBadRequest, "invalid_request_error", "could not read request body")
		return
	}

	openAIReq, stream, err := anthropicToOpenAIRequest(raw)
	if err != nil {
		anthropicError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	bodyBytes, err := json.Marshal(openAIReq)
	if err != nil {
		anthropicError(w, http.StatusInternalServerError, "api_error", "request conversion failed")
		return
	}

	// Replay the converted request through the untouched OpenAI pipeline.
	synth := r.Clone(r.Context())
	synth.Body = io.NopCloser(bytes.NewReader(bodyBytes))
	synth.ContentLength = int64(len(bodyBytes))
	synth.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(bodyBytes)), nil
	}

	tw := newAnthropicWriter(w, stream)
	s.handleChat(tw, synth)
	tw.Finish()
}

// handleAnthropicCountTokens estimates input tokens so Anthropic clients
// that probe it for context budgeting get a sane number instead of a 404.
func (s *Server) handleAnthropicCountTokens(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		anthropicError(w, http.StatusUnauthorized, "authentication_error", "unauthorized")
		return
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 64<<20))
	if err != nil {
		anthropicError(w, http.StatusBadRequest, "invalid_request_error", "could not read request body")
		return
	}
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		anthropicError(w, http.StatusBadRequest, "invalid_request_error", "invalid json: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"input_tokens": estimateAnthropicTokens(payload)})
}

func estimateAnthropicTokens(payload map[string]any) int {
	chars := 0
	var walk func(v any)
	walk = func(v any) {
		switch t := v.(type) {
		case string:
			chars += len(t)
		case []any:
			for _, item := range t {
				walk(item)
			}
		case map[string]any:
			for _, item := range t {
				walk(item)
			}
		}
	}
	walk(payload["system"])
	walk(payload["messages"])
	walk(payload["tools"])
	if chars == 0 {
		return 0
	}
	// ~4 chars per token is the usual rough estimate; images count flat.
	n := (chars + 3) / 4
	if n < 1 {
		n = 1
	}
	return n
}

// anthropicToOpenAIRequest converts an Anthropic Messages request body into
// the OpenAI chat shape handleChat consumes. Only fields with an OpenAI
// equivalent are carried over; Anthropic-only knobs (top_k, thinking,
// metadata) are dropped rather than forwarded as unknown fields a strict
// upstream might reject.
func anthropicToOpenAIRequest(raw []byte) (map[string]any, bool, error) {
	var req map[string]any
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, false, fmt.Errorf("invalid json: %v", err)
	}

	out := make(map[string]any)
	stream, _ := req["stream"].(bool)
	if v, ok := req["model"]; ok {
		out["model"] = v
	}
	if v, ok := req["max_tokens"]; ok {
		out["max_tokens"] = v
	}
	if v, ok := req["temperature"]; ok {
		out["temperature"] = v
	}
	if v, ok := req["top_p"]; ok {
		out["top_p"] = v
	}
	if stops, ok := req["stop_sequences"].([]any); ok && len(stops) > 0 {
		out["stop"] = stops
	}
	if stream {
		out["stream"] = true
		out["stream_options"] = map[string]any{"include_usage": true}
	}

	var messages []any
	if sys := anthropicSystemText(req["system"]); sys != "" {
		messages = append(messages, map[string]any{"role": "system", "content": sys})
	}

	rawMessages, _ := req["messages"].([]any)
	for _, rm := range rawMessages {
		m, _ := rm.(map[string]any)
		if m == nil {
			continue
		}
		role, _ := m["role"].(string)
		converted, trailing := anthropicMessageToOpenAI(role, m["content"])
		messages = append(messages, converted...)
		messages = append(messages, trailing...)
	}
	out["messages"] = messages

	if tools, ok := req["tools"].([]any); ok && len(tools) > 0 {
		converted := make([]any, 0, len(tools))
		for _, t := range tools {
			tm, _ := t.(map[string]any)
			if tm == nil {
				continue
			}
			name, _ := tm["name"].(string)
			if name == "" {
				continue
			}
			params, _ := tm["input_schema"].(map[string]any)
			if params == nil {
				params = map[string]any{"type": "object", "properties": map[string]any{}}
			}
			fn := map[string]any{
				"name":       name,
				"parameters": params,
			}
			if desc, ok := tm["description"].(string); ok && desc != "" {
				fn["description"] = desc
			}
			converted = append(converted, map[string]any{
				"type":     "function",
				"function": fn,
			})
		}
		if len(converted) > 0 {
			out["tools"] = converted
		}
	}

	if tc, ok := req["tool_choice"].(map[string]any); ok {
		switch tc["type"] {
		case "auto":
			out["tool_choice"] = "auto"
		case "any":
			out["tool_choice"] = "required"
		case "none":
			out["tool_choice"] = "none"
		case "tool":
			if name, ok := tc["name"].(string); ok && name != "" {
				out["tool_choice"] = map[string]any{
					"type":     "function",
					"function": map[string]any{"name": name},
				}
			}
		}
	}

	return out, stream, nil
}

func anthropicSystemText(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case []any:
		var parts []string
		for _, item := range t {
			if m, ok := item.(map[string]any); ok {
				if s, ok := m["text"].(string); ok {
					parts = append(parts, s)
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

// anthropicMessageToOpenAI converts one Anthropic message. It returns the
// OpenAI messages for the turn plus any trailing user message carrying
// images that arrived inside tool_result blocks (OpenAI tool messages are
// text-only, so the pixels ride in a following user turn).
func anthropicMessageToOpenAI(role string, content any) ([]any, []any) {
	if s, ok := content.(string); ok {
		return []any{map[string]any{"role": role, "content": s}}, nil
	}
	blocks, _ := content.([]any)
	if blocks == nil {
		return nil, nil
	}

	if role == "assistant" {
		text := ""
		var toolCalls []any
		for _, b := range blocks {
			m, _ := b.(map[string]any)
			if m == nil {
				continue
			}
			switch m["type"] {
			case "text":
				if s, ok := m["text"].(string); ok {
					text += s
				}
			case "tool_use":
				id, _ := m["id"].(string)
				name, _ := m["name"].(string)
				argsJSON, _ := json.Marshal(m["input"])
				toolCalls = append(toolCalls, map[string]any{
					"id":   id,
					"type": "function",
					"function": map[string]any{
						"name":      name,
						"arguments": string(argsJSON),
					},
				})
			}
		}
		msg := map[string]any{"role": "assistant", "content": text}
		if len(toolCalls) > 0 {
			msg["tool_calls"] = toolCalls
		}
		return []any{msg}, nil
	}

	// user turn (+ tool_result mixed in, which is how Anthropic sends them)
	var out []any
	var trailingImages []any
	var textParts, imageParts []any
	flushUser := func() {
		if len(textParts) == 0 && len(imageParts) == 0 {
			return
		}
		if len(imageParts) == 0 {
			var sb strings.Builder
			for _, p := range textParts {
				if part, ok := p.(map[string]any); ok {
					if s, ok := part["text"].(string); ok {
						sb.WriteString(s)
					}
				}
			}
			out = append(out, map[string]any{"role": "user", "content": sb.String()})
		} else {
			parts := append([]any{}, textParts...)
			parts = append(parts, imageParts...)
			out = append(out, map[string]any{"role": "user", "content": parts})
		}
		textParts = nil
		imageParts = nil
	}

	for _, b := range blocks {
		m, _ := b.(map[string]any)
		if m == nil {
			continue
		}
		switch m["type"] {
		case "text":
			if s, ok := m["text"].(string); ok {
				textParts = append(textParts, map[string]any{"type": "text", "text": s})
			}
		case "image":
			if part := anthropicImagePart(m); part != nil {
				imageParts = append(imageParts, part)
			}
		case "tool_result":
			flushUser()
			id, _ := m["tool_use_id"].(string)
			toolText, toolImages := anthropicToolResultContent(m["content"])
			out = append(out, map[string]any{
				"role":         "tool",
				"tool_call_id": id,
				"content":      toolText,
			})
			trailingImages = append(trailingImages, toolImages...)
		case "document":
			textParts = append(textParts, map[string]any{"type": "text", "text": "[document]"})
		}
	}
	flushUser()

	var trailing []any
	if len(trailingImages) > 0 {
		trailing = append(trailing, map[string]any{"role": "user", "content": trailingImages})
	}
	return out, trailing
}

func anthropicImagePart(block map[string]any) map[string]any {
	src, _ := block["source"].(map[string]any)
	if src == nil {
		return nil
	}
	switch src["type"] {
	case "base64":
		mediaType, _ := src["media_type"].(string)
		data, _ := src["data"].(string)
		if mediaType == "" || data == "" {
			return nil
		}
		return map[string]any{
			"type":      "image_url",
			"image_url": map[string]any{"url": "data:" + mediaType + ";base64," + data},
		}
	case "url":
		url, _ := src["url"].(string)
		if url == "" {
			return nil
		}
		return map[string]any{
			"type":      "image_url",
			"image_url": map[string]any{"url": url},
		}
	}
	return nil
}

func anthropicToolResultContent(content any) (string, []any) {
	switch t := content.(type) {
	case string:
		return t, nil
	case []any:
		var textParts []string
		var images []any
		for _, item := range t {
			m, _ := item.(map[string]any)
			if m == nil {
				continue
			}
			switch m["type"] {
			case "text":
				if s, ok := m["text"].(string); ok {
					textParts = append(textParts, s)
				}
			case "image":
				if part := anthropicImagePart(m); part != nil {
					images = append(images, part)
				}
			}
		}
		return strings.Join(textParts, "\n"), images
	}
	return "", nil
}

// anthropicWriter translates an OpenAI chat-completions response written by
// handleChat into Anthropic Messages output on the real ResponseWriter.
// Non-streaming responses are buffered and converted whole; streaming SSE
// is translated line by line as it arrives.
type anthropicWriter struct {
	w      http.ResponseWriter
	stream bool

	header http.Header
	status int

	buf        bytes.Buffer // non-stream / pre-decision capture
	decided    bool         // headers already sent to the real writer
	lineBuf    []byte       // partial SSE line
	started    bool         // message_start emitted
	finished   bool         // message_delta emitted
	stopped    bool         // message_stop emitted
	model      string
	msgID      string
	inputTok   int
	outputTok  int
	nextBlock  int
	textIdx    int
	textOpen   bool
	toolBlocks map[int]int
	toolIDs    map[int]string
}

func newAnthropicWriter(w http.ResponseWriter, stream bool) *anthropicWriter {
	return &anthropicWriter{
		w:          w,
		stream:     stream,
		header:     make(http.Header),
		toolBlocks: make(map[int]int),
		toolIDs:    make(map[int]string),
	}
}

func (t *anthropicWriter) Header() http.Header { return t.header }

func (t *anthropicWriter) WriteHeader(status int) {
	if t.status == 0 {
		t.status = status
	}
}

func (t *anthropicWriter) Flush() {
	// Only forward flushes once streaming headers are on the wire. In
	// buffered mode a flush would implicitly send 200 + our captured
	// headers map before Finish gets to set the real status.
	if !t.decided {
		return
	}
	if f, ok := t.w.(http.Flusher); ok {
		f.Flush()
	}
}

func (t *anthropicWriter) Write(p []byte) (int, error) {
	if t.status == 0 {
		t.status = http.StatusOK
	}
	// Error responses (any mode) are buffered and translated whole at Finish.
	if t.status >= 400 {
		return t.buf.Write(p)
	}
	if !t.stream {
		return t.buf.Write(p)
	}
	if !t.decided {
		t.beginStream()
	}
	t.lineBuf = append(t.lineBuf, p...)
	for {
		i := bytes.IndexByte(t.lineBuf, '\n')
		if i < 0 {
			break
		}
		line := strings.TrimSpace(string(t.lineBuf[:i]))
		t.lineBuf = t.lineBuf[i+1:]
		t.feedSSELine(line)
	}
	return len(p), nil
}

func (t *anthropicWriter) beginStream() {
	t.decided = true
	for _, k := range []string{"X-Router-Request-Id", "X-Router-Pool", "X-Router-Rule"} {
		if v := t.header.Get(k); v != "" {
			t.w.Header().Set(k, v)
		}
	}
	t.w.Header().Set("Content-Type", "text/event-stream")
	t.w.Header().Set("Cache-Control", "no-cache")
	t.w.WriteHeader(t.status)
}

func (t *anthropicWriter) emit(event string, payload map[string]any) {
	data, _ := json.Marshal(payload)
	fmt.Fprintf(t.w, "event: %s\ndata: %s\n\n", event, data)
	t.Flush()
}

func (t *anthropicWriter) ensureStarted(model, id string) {
	if t.started {
		return
	}
	t.started = true
	if model != "" {
		t.model = model
	}
	t.msgID = id
	if t.msgID == "" {
		t.msgID = "msg_" + randomHex(8)
	}
	t.emit("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            t.msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         t.model,
			"content":       []any{},
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage":         map[string]any{"input_tokens": t.inputTok, "output_tokens": 0},
		},
	})
}

func (t *anthropicWriter) ensureTextBlock() {
	if t.textOpen {
		return
	}
	t.textIdx = t.nextBlock
	t.nextBlock++
	t.textOpen = true
	t.emit("content_block_start", map[string]any{
		"index":         t.textIdx,
		"content_block": map[string]any{"type": "text", "text": ""},
	})
}

func (t *anthropicWriter) closeTextBlock() {
	if !t.textOpen {
		return
	}
	t.textOpen = false
	t.emit("content_block_stop", map[string]any{"index": t.textIdx})
}

func (t *anthropicWriter) feedSSELine(line string) {
	if !strings.HasPrefix(line, "data:") {
		return
	}
	data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
	if data == "" {
		return
	}
	if data == "[DONE]" {
		t.finishStream()
		return
	}
	var chunk struct {
		ID      string `json:"id"`
		Model   string `json:"model"`
		Choices []struct {
			Delta struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					Index    *int   `json:"index"`
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
			FinishReason *string `json:"finish_reason"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return
	}
	if chunk.Usage != nil {
		if chunk.Usage.PromptTokens > 0 {
			t.inputTok = chunk.Usage.PromptTokens
		}
		if chunk.Usage.CompletionTokens > 0 {
			t.outputTok = chunk.Usage.CompletionTokens
		}
	}
	if len(chunk.Choices) == 0 {
		return
	}
	t.ensureStarted(chunk.Model, chunk.ID)
	choice := chunk.Choices[0]

	if choice.Delta.Content != "" {
		t.ensureTextBlock()
		t.emit("content_block_delta", map[string]any{
			"index": t.textIdx,
			"delta": map[string]any{"type": "text_delta", "text": choice.Delta.Content},
		})
	}

	for pos, tc := range choice.Delta.ToolCalls {
		oi := pos
		if tc.Index != nil {
			oi = *tc.Index
		}
		blockIdx, exists := t.toolBlocks[oi]
		if !exists {
			t.closeTextBlock()
			blockIdx = t.nextBlock
			t.nextBlock++
			t.toolBlocks[oi] = blockIdx
			toolID := tc.ID
			if toolID == "" {
				toolID = "toolu_" + randomHex(8)
			}
			t.toolIDs[oi] = toolID
			t.emit("content_block_start", map[string]any{
				"index": blockIdx,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    toolID,
					"name":  tc.Function.Name,
					"input": map[string]any{},
				},
			})
		}
		if tc.Function.Arguments != "" {
			t.emit("content_block_delta", map[string]any{
				"index": blockIdx,
				"delta": map[string]any{
					"type":         "input_json_delta",
					"partial_json": tc.Function.Arguments,
				},
			})
		}
	}

	if choice.FinishReason != nil {
		t.finishBlocks(*choice.FinishReason)
	}
}

func (t *anthropicWriter) finishBlocks(reason string) {
	if !t.started || t.finished {
		return
	}
	t.finished = true
	t.closeTextBlock()
	// close tool blocks in allocation order
	maxIdx := -1
	for _, idx := range t.toolBlocks {
		if idx > maxIdx {
			maxIdx = idx
		}
	}
	for i := 0; i <= maxIdx; i++ {
		for _, idx := range t.toolBlocks {
			if idx == i {
				t.emit("content_block_stop", map[string]any{"index": i})
			}
		}
	}
	stopReason := "end_turn"
	if reason == "length" {
		stopReason = "max_tokens"
	} else if reason == "tool_calls" || len(t.toolBlocks) > 0 {
		stopReason = "tool_use"
	}
	t.emit("message_delta", map[string]any{
		"delta": map[string]any{"stop_reason": stopReason},
		"usage": map[string]any{
			"input_tokens":  t.inputTok,
			"output_tokens": t.outputTok,
		},
	})
}

func (t *anthropicWriter) finishStream() {
	if t.stopped {
		return
	}
	if !t.started {
		// No valid chunks ever arrived (e.g. upstream died mid-stream).
		// Emit a minimal well-formed message so the client is not left
		// hanging on an open stream.
		t.ensureStarted("", "")
	}
	if !t.finished {
		t.finishBlocks("stop")
	}
	t.stopped = true
	t.emit("message_stop", map[string]any{"type": "message_stop"})
}

func (t *anthropicWriter) Finish() {
	if t.stream && t.status < 400 {
		if len(t.lineBuf) > 0 {
			t.feedSSELine(strings.TrimSpace(string(t.lineBuf)))
			t.lineBuf = nil
		}
		t.finishStream()
		return
	}
	// Buffered mode: translate the whole captured body now.
	status := t.status
	if status == 0 {
		status = http.StatusOK
	}
	for _, k := range []string{"X-Router-Request-Id", "X-Router-Pool", "X-Router-Rule"} {
		if v := t.header.Get(k); v != "" {
			t.w.Header().Set(k, v)
		}
	}
	t.w.Header().Set("Content-Type", "application/json")
	t.w.WriteHeader(status)
	body := t.buf.Bytes()
	if status >= 400 {
		t.w.Write(anthropicErrorBody(status, body))
		return
	}
	t.w.Write(convertOpenAIResponseToAnthropic(body))
}

func anthropicErrorBody(status int, body []byte) []byte {
	message := strings.TrimSpace(string(body))
	var parsed struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &parsed); err == nil && parsed.Error.Message != "" {
		message = parsed.Error.Message
	}
	out, _ := json.Marshal(map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    anthropicErrorTypeForStatus(status),
			"message": message,
		},
	})
	return out
}

func convertOpenAIResponseToAnthropic(body []byte) []byte {
	var resp struct {
		ID      string `json:"id"`
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	fallback := body
	if err := json.Unmarshal(body, &resp); err != nil || len(resp.Choices) == 0 {
		return fallback
	}
	choice := resp.Choices[0]
	var content []any
	if choice.Message.Content != "" {
		content = append(content, map[string]any{"type": "text", "text": choice.Message.Content})
	}
	for _, tc := range choice.Message.ToolCalls {
		var input any = map[string]any{}
		if tc.Function.Arguments != "" {
			var parsed any
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &parsed); err == nil {
				input = parsed
			}
		}
		id := tc.ID
		if id == "" {
			id = "toolu_" + randomHex(8)
		}
		content = append(content, map[string]any{
			"type":  "tool_use",
			"id":    id,
			"name":  tc.Function.Name,
			"input": input,
		})
	}
	stopReason := "end_turn"
	switch choice.FinishReason {
	case "length":
		stopReason = "max_tokens"
	case "tool_calls":
		stopReason = "tool_use"
	}
	if len(choice.Message.ToolCalls) > 0 && choice.FinishReason == "" {
		stopReason = "tool_use"
	}
	out, err := json.Marshal(map[string]any{
		"id":          resp.ID,
		"type":        "message",
		"role":        "assistant",
		"model":       resp.Model,
		"content":     content,
		"stop_reason": stopReason,
		"usage": map[string]any{
			"input_tokens":  resp.Usage.PromptTokens,
			"output_tokens": resp.Usage.CompletionTokens,
		},
	})
	if err != nil {
		return fallback
	}
	return out
}

func randomHex(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "0000000000000000"
	}
	return hex.EncodeToString(b)
}
