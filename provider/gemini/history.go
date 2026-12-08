package gemini

import (
	"cmp"
	"encoding/json"
	"slices"
	"strings"
)

type geminiContent struct {
	Role  string `json:"role"`
	Parts []any  `json:"parts"`

	native  json.RawMessage
	results []geminiResult
}

type geminiResult struct {
	part  any
	order int
}

type geminiHistory []geminiContent

func (h *geminiHistory) appendMessage(contents []geminiContent) {
	if len(contents) != 0 && contents[0].Role == "model" {
		// Recreate the same continuation if a later replay includes the model
		// reply it prompted. Native shards in one message are a single reply.
		h.ensureUserTurn()
	}
	for _, content := range contents {
		// Parallel responses belong in one user content. Other inputs
		// extend the history without rewriting an already sent content.
		if n := len(*h); n != 0 && len(content.results) != 0 && len((*h)[n-1].results) != 0 {
			prev := &(*h)[n-1]
			prev.results = append(prev.results, content.results...)
			prev.native = nil
			continue
		}
		*h = append(*h, content)
	}
}

func (h *geminiHistory) ensureUserTurn() {
	if n := len(*h); n != 0 && (*h)[n-1].Role == "model" {
		*h = append(*h, geminiContent{
			Role:  "user",
			Parts: []any{map[string]string{"text": "Please continue."}},
		})
	}
}

func (h geminiHistory) wireContents() []any {
	contents := make([]any, 0, len(h))
	for _, content := range h {
		if content.native != nil {
			contents = append(contents, content.native)
			continue
		}
		if len(content.results) != 0 {
			content.Parts = geminiResultParts(content.results)
		}
		contents = append(contents, content)
	}
	return contents
}

func geminiResultParts(results []geminiResult) []any {
	// Recovery can append a missing result after a later result was saved.
	// Restore the call order when every result has a known call position.
	if len(results) > 1 && !slices.ContainsFunc(results, func(r geminiResult) bool { return r.order == 0 }) {
		slices.SortStableFunc(results, func(a, b geminiResult) int { return cmp.Compare(a.order, b.order) })
	}
	parts := make([]any, 0, len(results))
	for _, result := range results {
		parts = append(parts, result.part)
	}
	return parts
}

func nativeGeminiContents(items []json.RawMessage, calls map[string]geminiCall) []geminiContent {
	var contents []geminiContent
	for _, raw := range items {
		var content struct {
			Role  string            `json:"role"`
			Parts []json.RawMessage `json:"parts"`
		}
		if json.Unmarshal(raw, &content) != nil || len(content.Parts) == 0 {
			continue
		}
		switch content.Role {
		case "model":
			contents = append(contents, geminiContent{Role: "model", native: raw})
		case "user":
			input, results := splitNativeGeminiUser(content.Parts, calls)
			if len(results) != 0 {
				contents = append(contents, geminiContent{Role: "user", results: results})
			}
			if len(input) != 0 {
				contents = append(contents, geminiContent{Role: "user", Parts: input})
			}
			if len(results) == len(content.Parts) || len(input) == len(content.Parts) {
				contents[len(contents)-1].native = raw
			}
		}
	}
	return contents
}

func splitNativeGeminiUser(parts []json.RawMessage, calls map[string]geminiCall) (input []any, results []geminiResult) {
	for _, part := range parts {
		var fields map[string]json.RawMessage
		if json.Unmarshal(part, &fields) != nil || len(fields) == 0 {
			continue
		}
		response := fields["functionResponse"]
		if response == nil {
			response = fields["function_response"]
		}
		if response != nil {
			var ref struct {
				ID string `json:"id"`
			}
			_ = json.Unmarshal(response, &ref)
			results = append(results, geminiResult{part: part, order: calls[ref.ID].order})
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
	return input, results
}

// The stored long-decode shards retain segment boundaries. GenerateContent
// expects their ordered parts in one model turn on subsequent requests.
func joinGeminiModelFragments(parts []geminiContent) []geminiContent {
	if len(parts) < 2 {
		return parts
	}
	merged := geminiContent{Role: "model"}
	for _, part := range parts {
		if part.Role != "model" || part.native == nil {
			return parts
		}
		var raw struct {
			Parts []json.RawMessage `json:"parts"`
		}
		if err := json.Unmarshal(part.native, &raw); err != nil {
			return parts
		}
		for _, p := range raw.Parts {
			merged.Parts = append(merged.Parts, p)
		}
	}
	return []geminiContent{merged}
}
