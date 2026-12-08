package gemini

import (
	"encoding/json"
	"strings"
)

// Vertex requires a separate user content for function responses. A user
// content containing results followed by text can be rejected as a model turn.
// Only adjacent results are batched, so new input extends the encoded history.
type geminiHistory struct {
	contents []any
	lastRole string
	results  []any
}

func (h *geminiHistory) flushResults() {
	if len(h.results) == 0 {
		return
	}
	h.contents = append(h.contents, geminiContent{Role: "user", Parts: h.results})
	h.lastRole = "user"
	h.results = nil
}

func (h *geminiHistory) appendContent(role string, content any) {
	h.flushResults()
	h.contents = append(h.contents, content)
	h.lastRole = role
}

func (h *geminiHistory) appendNative(items []json.RawMessage) bool {
	replayed := false
	for _, raw := range items {
		var item struct {
			Role  string            `json:"role"`
			Parts []json.RawMessage `json:"parts"`
		}
		if json.Unmarshal(raw, &item) != nil || len(item.Parts) == 0 {
			continue
		}
		switch item.Role {
		case "model":
			h.appendContent(item.Role, raw)
			replayed = true
		case "user":
			if h.appendNativeUser(raw, item.Parts) {
				replayed = true
			}
		}
	}
	return replayed
}

func (h *geminiHistory) appendNativeUser(raw json.RawMessage, parts []json.RawMessage) bool {
	var input, results []any
	for _, part := range parts {
		var fields map[string]json.RawMessage
		if json.Unmarshal(part, &fields) != nil || len(fields) == 0 {
			continue
		}
		if fields["functionResponse"] != nil || fields["function_response"] != nil {
			results = append(results, part)
			continue
		}
		if len(fields) == 1 && fields["text"] != nil {
			var value string
			if json.Unmarshal(fields["text"], &value) != nil || strings.TrimSpace(value) == "" {
				continue
			}
		}
		input = append(input, part)
	}
	h.results = append(h.results, results...)
	if len(input) == len(parts) {
		h.appendContent("user", raw)
	} else if len(input) != 0 {
		h.appendContent("user", geminiContent{Role: "user", Parts: input})
	}
	return len(input)+len(results) != 0
}

func (h *geminiHistory) finish() []any {
	h.flushResults()
	if h.lastRole == "model" {
		// A resume without new input can end on durable model output. Keep
		// that output intact and make the continuation request-local.
		h.appendContent("user", geminiContent{
			Role:  "user",
			Parts: []any{map[string]any{"text": "Please continue."}},
		})
	}
	return h.contents
}
