package gemini

import (
	"encoding/json"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

type generationPart struct {
	Text       string `json:"text"`
	Thought    bool   `json:"thought"`
	Signature  string `json:"thoughtSignature"`
	InlineData *struct {
		MimeType string `json:"mimeType"`
		Data     string `json:"data"`
	} `json:"inlineData"`
	FunctionCall *struct {
		ID   string          `json:"id"`
		Name string          `json:"name"`
		Args json.RawMessage `json:"args"`
	} `json:"functionCall"`
	ToolCall     *hostedPart `json:"toolCall"`
	ToolResponse *hostedPart `json:"toolResponse"`
}

type hostedPart struct {
	ID   string `json:"id"`
	Type string `json:"toolType"`
}

type generationParts struct {
	emit      provider.StreamCallback
	raw       []json.RawMessage
	blocks    []schema.ContentBlock
	text      strings.Builder
	thought   bool
	signature string
}

func (a *generationParts) add(raw json.RawMessage, callScope string) {
	var part generationPart
	if json.Unmarshal(raw, &part) != nil {
		a.flush()
		a.raw = append(a.raw, raw)
		return
	}
	switch {
	case part.FunctionCall != nil:
		a.flush()
		call := part.FunctionCall
		if call.ID == "" {
			call.ID = provider.MissingCallID("gcall_", callScope, len(a.raw), raw)
			raw = withPartField(raw, "functionCall", "id", call.ID)
		}
		args := provider.SanitizeToolArgsJSON(call.Args)
		a.emitChunk(provider.StreamChunk{
			Kind: provider.DeltaToolCallStart, CallID: call.ID, ToolName: call.Name, Arguments: args,
		})
		a.append(raw, schema.ContentBlock{
			Type: schema.BlockToolCall, CallID: call.ID, Name: call.Name,
			Arguments: json.RawMessage(args), ThoughtSignBlob: part.Signature,
		})
	case part.ToolCall != nil:
		a.hosted(raw, part.ToolCall, part.Signature, schema.BlockHostedToolCall, provider.DeltaHostedToolStart)
	case part.ToolResponse != nil:
		a.hosted(raw, part.ToolResponse, part.Signature, schema.BlockHostedToolResult, provider.DeltaHostedToolComplete)
	case part.InlineData != nil && part.InlineData.Data != "":
		data := part.InlineData
		if data.MimeType == "" {
			data.MimeType = schema.DetectBase64ImageMediaType(data.Data)
		}
		a.append(raw, schema.ContentBlock{
			Type: schema.BlockImage, ThoughtSignBlob: part.Signature, ProviderOpaque: raw,
			Image: &schema.ImageSource{MediaType: data.MimeType, Base64: data.Data},
		})
	case part.Text != "":
		a.addText(raw, part)
	case part.Signature != "":
		a.addSignature(raw, part)
	default:
		a.flush()
		a.raw = append(a.raw, raw)
	}
}

func (a *generationParts) addText(raw json.RawMessage, part generationPart) {
	kind := provider.DeltaText
	if part.Thought {
		kind = provider.DeltaThinking
	}
	a.emitChunk(provider.StreamChunk{Kind: kind, Text: part.Text})
	if part.Thought != a.thought || a.signature != "" {
		a.flush()
	}
	var fields map[string]json.RawMessage
	_ = json.Unmarshal(raw, &fields)
	delete(fields, "text")
	delete(fields, "thought")
	delete(fields, "thoughtSignature")
	if len(fields) != 0 {
		// Structured text can carry provider-native metadata. Preserve its
		// boundary instead of rebuilding it from a text buffer.
		a.append(raw, part.textBlock())
		return
	}
	a.thought = part.Thought
	a.text.WriteString(part.Text)
	a.signature = part.Signature
}

func (a *generationParts) addSignature(raw json.RawMessage, part generationPart) {
	if a.text.Len() > 0 && a.signature == "" && (!part.Thought || a.thought) {
		a.signature = part.Signature
		return
	}
	a.flush()
	if last := len(a.raw) - 1; last >= 0 {
		var target generationPart
		if json.Unmarshal(a.raw[last], &target) == nil && target.Signature == "" && (!part.Thought || target.Thought) {
			updated := withPartField(a.raw[last], "", "thoughtSignature", part.Signature)
			a.raw[last] = updated
			if target.hasCanonicalBlock() {
				block := &a.blocks[len(a.blocks)-1]
				block.ThoughtSignBlob = part.Signature
				if block.ProviderOpaque != nil {
					block.ProviderOpaque = updated
				}
			}
			return
		}
	}
	// Preserve both opaque signatures when a separate signature has no
	// unsigned part to attach to.
	a.raw = append(a.raw, raw)
}

func (a *generationParts) hosted(raw json.RawMessage, part *hostedPart, signature string, blockType schema.BlockType, delta provider.StreamDeltaKind) {
	a.emitChunk(provider.StreamChunk{Kind: delta, CallID: part.ID, ToolName: part.Type})
	a.append(raw, schema.ContentBlock{
		Type: blockType, CallID: part.ID, Name: part.Type, ThoughtSignBlob: signature, ProviderOpaque: raw,
	})
}

func (a *generationParts) append(raw json.RawMessage, block schema.ContentBlock) {
	a.flush()
	a.raw = append(a.raw, raw)
	a.blocks = append(a.blocks, block)
}

func (a *generationParts) emitChunk(chunk provider.StreamChunk) {
	if a.emit != nil {
		a.emit(chunk)
	}
}

func (a *generationParts) flush() {
	if a.text.Len() == 0 {
		return
	}
	part := generationPart{Text: a.text.String(), Thought: a.thought, Signature: a.signature}
	wire := map[string]any{"text": part.Text}
	if part.Thought {
		wire["thought"] = true
	}
	if part.Signature != "" {
		wire["thoughtSignature"] = part.Signature
	}
	raw, _ := json.Marshal(wire)
	a.raw = append(a.raw, raw)
	a.blocks = append(a.blocks, part.textBlock())
	a.text.Reset()
	a.signature = ""
}

func (p generationPart) hasCanonicalBlock() bool {
	return p.Text != "" || p.FunctionCall != nil || p.ToolCall != nil || p.ToolResponse != nil ||
		(p.InlineData != nil && p.InlineData.Data != "")
}

func (p generationPart) textBlock() schema.ContentBlock {
	if p.Thought {
		return schema.ContentBlock{Type: schema.BlockThinking, Thinking: p.Text, ThoughtSignBlob: p.Signature}
	}
	return schema.ContentBlock{Type: schema.BlockText, Text: p.Text, ThoughtSignBlob: p.Signature}
}

func (a *generationParts) nativeContents() []json.RawMessage {
	if len(a.raw) == 0 {
		return nil
	}
	raw, _ := json.Marshal(map[string]any{"role": "model", "parts": a.raw})
	return []json.RawMessage{raw}
}

func withPartField(raw json.RawMessage, nested, field, value string) json.RawMessage {
	var part map[string]json.RawMessage
	if json.Unmarshal(raw, &part) != nil || part == nil {
		return raw
	}
	target := part
	if nested != "" {
		target = nil
		if json.Unmarshal(part[nested], &target) != nil || target == nil {
			return raw
		}
	}
	target[field], _ = json.Marshal(value)
	if nested != "" {
		part[nested], _ = json.Marshal(target)
	}
	out, _ := json.Marshal(part)
	return out
}
