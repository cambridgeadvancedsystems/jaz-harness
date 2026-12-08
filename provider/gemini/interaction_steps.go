package gemini

import (
	"encoding/json"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func (s *interactionStepAcc) wireStep() json.RawMessage {
	step := s.stepMap
	if step == nil {
		return nil
	}
	if s.signature != "" {
		step["signature"] = s.signature
	}
	switch s.stepType {
	case "thought":
		appendStepText(step, "summary", s.thoughtBuf.String())
	case "model_output":
		appendStepText(step, "content", s.textBuf.String())
	case "function_call":
		if args := s.argsBuf.String(); args != "" {
			step["arguments"] = json.RawMessage(provider.SanitizeToolArgsJSON([]byte(args)))
		}
	}
	raw, _ := json.Marshal(step)
	return raw
}

func appendStepText(step map[string]any, field, delta string) {
	if delta == "" {
		return
	}
	content, _ := step[field].([]any)
	if len(content) > 0 {
		if last, ok := content[len(content)-1].(map[string]any); ok && last["type"] == "text" {
			value, _ := last["text"].(string)
			last["text"] = value + delta
			return
		}
	}
	step[field] = append(content, map[string]any{"type": "text", "text": delta})
}

func projectInteractionStep(raw json.RawMessage, callScope string, index int, fallbackID string) (json.RawMessage, []schema.ContentBlock) {
	var st struct {
		Type      string          `json:"type"`
		ID        string          `json:"id"`
		CallID    string          `json:"call_id"`
		Name      string          `json:"name"`
		Signature string          `json:"signature"`
		Arguments json.RawMessage `json:"arguments"`
		Summary   []struct {
			Text string `json:"text"`
		} `json:"summary"`
		Content []struct {
			Type     string `json:"type"`
			Text     string `json:"text"`
			Data     string `json:"data"`
			URI      string `json:"uri"`
			MimeType string `json:"mime_type"`
		} `json:"content"`
	}
	if json.Unmarshal(raw, &st) != nil || st.Type == "" {
		return nil, nil
	}
	var blocks []schema.ContentBlock
	switch st.Type {
	case "user_input", "function_result":
		return nil, nil
	case "thought":
		var thought strings.Builder
		for _, part := range st.Summary {
			thought.WriteString(part.Text)
		}
		blocks = append(blocks, schema.ContentBlock{
			Type: schema.BlockThinking, Thinking: thought.String(), ThoughtSignBlob: st.Signature, ProviderOpaque: raw,
		})
	case "model_output":
		if len(st.Content) == 0 {
			return nil, nil
		}
		for _, part := range st.Content {
			switch part.Type {
			case "text":
				if part.Text != "" {
					blocks = append(blocks, schema.ContentBlock{Type: schema.BlockText, Text: part.Text})
				}
			case "image":
				blocks = append(blocks, schema.ContentBlock{
					Type: schema.BlockImage, Image: &schema.ImageSource{URL: part.URI, Base64: part.Data, MediaType: part.MimeType},
				})
			}
		}
	case "function_call":
		cid := st.ID
		if cid == "" {
			cid = st.CallID
		}
		if cid == "" {
			cid = fallbackID
		}
		if cid == "" {
			cid = provider.MissingCallID("icall_", callScope, index, raw)
		}
		if st.ID == "" {
			raw = withPartField(raw, "", "id", cid)
		}
		blocks = append(blocks, schema.ContentBlock{
			Type: schema.BlockToolCall, CallID: cid, Name: st.Name,
			Arguments: json.RawMessage(provider.SanitizeToolArgsJSON(st.Arguments)), ThoughtSignBlob: st.Signature,
		})
	case "google_search_call", "url_context_call", "code_execution_call":
		blocks = append(blocks, schema.ContentBlock{
			Type: schema.BlockHostedToolCall, CallID: st.ID, Name: st.Type, ProviderOpaque: raw,
		})
	case "google_search_result", "url_context_result", "code_execution_result":
		blocks = append(blocks, schema.ContentBlock{
			Type: schema.BlockHostedToolResult, CallID: st.ID, Name: st.Type, ProviderOpaque: raw,
		})
	}
	return raw, blocks
}
