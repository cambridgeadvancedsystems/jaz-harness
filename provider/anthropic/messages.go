package anthropic

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

type anthropicMessage struct {
	seq     int64
	Role    string           `json:"role"`
	Content []map[string]any `json:"content"`
}

func buildAnthropicMessages(msgs []schema.Message, wireFormat string) []anthropicMessage {
	var out []anthropicMessage

	for _, m := range msgs {
		// Keep durable message boundaries even when adjacent roles match.
		// The API groups same-role messages after loading the wire input.
		start := len(out)
		appendBlocks := func(role string, blocks []map[string]any) {
			if len(blocks) == 0 {
				return
			}
			if len(out) > start && out[len(out)-1].Role == role {
				out[len(out)-1].Content = append(out[len(out)-1].Content, blocks...)
				return
			}
			out = append(out, anthropicMessage{seq: m.Seq, Role: role, Content: blocks})
		}
		if m.Native != nil && m.Native.WireFormat == wireFormat && len(m.Native.RawItems) > 0 {
			var nativeBlocks []map[string]any
			for _, raw := range m.Native.RawItems {
				var obj map[string]any
				decoder := json.NewDecoder(bytes.NewReader(raw))
				decoder.UseNumber()
				if decoder.Decode(&obj) == nil && obj != nil {
					delete(obj, "cache_control")
					nativeBlocks = append(nativeBlocks, obj)
				}
			}
			role := "assistant"
			if m.Role == schema.RoleUser || m.Role == schema.RoleTool {
				role = "user"
			}
			appendBlocks(role, nativeBlocks)
			continue
		}

		for _, b := range m.Blocks {
			switch b.Type {
			case schema.BlockCompaction:
				if len(b.ProviderOpaque) > 0 && m.Native != nil && m.Native.WireFormat == wireFormat {
					var obj map[string]any
					if json.Unmarshal(b.ProviderOpaque, &obj) == nil && obj != nil {
						appendBlocks("assistant", []map[string]any{obj})
						continue
					}
				}
				if b.Text != "" {
					appendBlocks("user", []map[string]any{{"type": "text", "text": b.Text}})
				}
			case schema.BlockText:
				if b.Text == "" {
					continue
				}
				role := "user"
				if m.Role == schema.RoleAssistant {
					role = "assistant"
				}
				appendBlocks(role, []map[string]any{{"type": "text", "text": b.Text}})
			case schema.BlockImage:
				if b.Image == nil {
					continue
				}
				if imgBlk := buildAnthropicImageBlock(*b.Image); imgBlk != nil {
					var blocks []map[string]any
					if b.Text != "" && m.Role == schema.RoleAssistant {
						blocks = append(blocks, map[string]any{
							"type": "text",
							"text": "[Generated image prompt: " + b.Text + "]",
						})
					}
					blocks = append(blocks, imgBlk)
					appendBlocks("user", blocks)
				}
			case schema.BlockThinking:
				// Only replay thinking blocks carrying a genuine Anthropic signature.
				if b.Signature != "" && m.Native != nil && m.Native.WireFormat == wireFormat {
					appendBlocks("assistant", []map[string]any{
						{"type": "thinking", "thinking": b.Thinking, "signature": b.Signature},
					})
				}
			case schema.BlockRedactedThinking:
				if b.RedactedData != "" {
					appendBlocks("assistant", []map[string]any{
						{"type": "redacted_thinking", "data": b.RedactedData},
					})
				}
			case schema.BlockToolCall:
				appendBlocks("assistant", []map[string]any{
					{
						"type":  "tool_use",
						"id":    b.CallID,
						"name":  b.Name,
						"input": provider.DecodeToolArgsObject(b.Arguments),
					},
				})
			case schema.BlockToolResult:
				blk := map[string]any{
					"type":        "tool_result",
					"tool_use_id": b.CallID,
				}
				if len(b.Images) > 0 {
					parts := make([]map[string]any, 0, len(b.Images)+1)
					if b.Output != "" {
						parts = append(parts, map[string]any{"type": "text", "text": b.Output})
					}
					for _, img := range b.Images {
						if imgBlk := buildAnthropicImageBlock(img); imgBlk != nil {
							parts = append(parts, imgBlk)
						}
					}
					if len(parts) > 0 {
						blk["content"] = parts
					} else {
						blk["content"] = b.Output
					}
				} else {
					blk["content"] = b.Output
				}
				if b.IsError {
					blk["is_error"] = true
				}
				appendBlocks("user", []map[string]any{blk})
			case schema.BlockHostedToolCall, schema.BlockHostedToolResult:
				if len(b.ProviderOpaque) > 0 && m.Native != nil && m.Native.WireFormat == wireFormat {
					var obj map[string]any
					if json.Unmarshal(b.ProviderOpaque, &obj) == nil && obj != nil {
						appendBlocks("assistant", []map[string]any{obj})
					}
				}
			}
		}
	}
	if len(out) > 0 && out[0].Role == "assistant" {
		out = append([]anthropicMessage{{
			Role:    "user",
			Content: []map[string]any{{"type": "text", "text": "[Resumed from compaction checkpoint]"}},
		}}, out...)
	}
	return out
}

func buildAnthropicImageBlock(img schema.ImageSource) map[string]any {
	if img.Base64 != "" {
		return map[string]any{
			"type": "image",
			"source": map[string]any{
				"type":       "base64",
				"media_type": img.ResolvedMediaType(),
				"data":       img.Base64,
			},
		}
	}
	if img.URL != "" {
		return map[string]any{
			"type": "image",
			"source": map[string]any{
				"type": "url",
				"url":  img.URL,
			},
		}
	}
	return nil
}

// Mark the current tail and the preceding durable user/tool boundary. The
// explicit prior mark remains discoverable even when the new tail adds more
// than the provider's 20-block lookback.
func applyConversationCacheBreakpoints(messages []anthropicMessage, budget int, priorThrough int64) {
	if budget <= 0 {
		return
	}
	var tail, prior map[string]any
	for i := len(messages) - 1; i >= 0; i-- {
		message := messages[i]
		block := lastCacheableBlock(message.Content)
		if block == nil {
			continue
		}
		if tail == nil {
			tail = block
			if budget == 1 || (priorThrough > 0 && message.seq <= priorThrough) {
				break
			}
			continue
		}
		if priorThrough > 0 {
			if message.seq > 0 && message.seq <= priorThrough {
				prior = block
				break
			}
		} else if message.Role == "user" {
			prior = block
			break
		}
	}
	if budget > 0 && tail != nil {
		tail["cache_control"] = map[string]any{"type": "ephemeral"}
	}
	if budget > 1 && prior != nil {
		prior["cache_control"] = map[string]any{"type": "ephemeral"}
	}
}

func lastCacheableBlock(blocks []map[string]any) map[string]any {
	for i := len(blocks) - 1; i >= 0; i-- {
		if cacheEligible(blocks[i]) {
			return blocks[i]
		}
	}
	return nil
}

func cacheEligible(block map[string]any) bool {
	switch block["type"] {
	case "text":
		text, _ := block["text"].(string)
		return strings.TrimSpace(text) != ""
	case "image", "document", "tool_result", "tool_use", "compaction":
		return true
	default:
		return false
	}
}

func buildAnthropicTools(defs []schema.ToolDef, hosted []schema.HostedTool, nativeToolSearch bool) ([]map[string]any, bool, bool) {
	out := make([]map[string]any, 0, len(defs)+len(hosted)+1)
	hasWebFetch := false
	hasDeferred := false

	for _, t := range defs {
		schemaObj := map[string]any{"type": "object"}
		if len(bytes.TrimSpace(t.InputSchema)) > 0 {
			var parsed map[string]any
			if json.Unmarshal(t.InputSchema, &parsed) == nil && parsed != nil {
				if _, ok := parsed["type"]; !ok {
					parsed["type"] = "object"
				}
				schemaObj = parsed
			}
		}
		item := map[string]any{
			"name":         t.Name,
			"input_schema": schemaObj,
		}
		if t.Description != "" {
			item["description"] = t.Description
		}
		if nativeToolSearch && t.DeferLoading && !t.AlwaysLoad {
			item["defer_loading"] = true
			hasDeferred = true
		}
		out = append(out, item)
	}
	if hasDeferred {
		out = append([]map[string]any{{
			"type": "tool_search_tool_bm25_20251119",
			"name": "tool_search_tool_bm25",
		}}, out...)
	}

	seenHosted := map[string]bool{}
	appendHosted := func(slot, wireType, name string, cfg map[string]any, filterForeign bool) {
		if slot != "" {
			if seenHosted[slot] {
				return
			}
			seenHosted[slot] = true
		}
		obj := map[string]any{"type": wireType}
		if name != "" {
			obj["name"] = name
		}
		for k, v := range cfg {
			if filterForeign && isForeignAnthropicToolConfigKey(k) {
				continue
			}
			obj[k] = v
		}
		out = append(out, obj)
	}
	for _, h := range hosted {
		switch strings.TrimSpace(h.Type) {
		case "web_search", "web_search_20250305", "google_search", "googleSearch":
			appendHosted("web_search", "web_search_20250305", "web_search", h.Config, true)
		case "web_search_20260209":
			appendHosted("web_search", "web_search_20260209", "web_search", h.Config, true)
		case "web_fetch", "web_fetch_20250910", "url_context", "urlContext":
			if !seenHosted["web_fetch"] {
				hasWebFetch = true
			}
			appendHosted("web_fetch", "web_fetch_20250910", "web_fetch", h.Config, true)
		case "web_fetch_20260209":
			appendHosted("web_fetch", "web_fetch_20260209", "web_fetch", h.Config, true)
		case "x_search", "image_generation", "web_search_preview", "web_search_preview_2025_03_11":
			continue
		default:
			appendHosted("", h.Type, h.Name, h.Config, false)
		}
	}
	return out, hasWebFetch, hasDeferred
}

func isForeignAnthropicToolConfigKey(key string) bool {
	switch key {
	case "external_web_access", "search_context_size",
		"allowed_x_handles", "excluded_x_handles", "from_date", "to_date",
		"enable_image_understanding", "enable_video_understanding":
		return true
	default:
		return false
	}
}

func buildAnthropicToolChoice(tc *schema.ToolChoice) map[string]any {
	if tc == nil || tc.Mode == "" {
		return nil
	}
	switch tc.Mode {
	case "auto":
		return map[string]any{"type": "auto"}
	case "required":
		return map[string]any{"type": "any"}
	case "none":
		return map[string]any{"type": "none"}
	case "tool":
		if tc.Name != "" {
			return map[string]any{"type": "tool", "name": tc.Name}
		}
	}
	return nil
}

func mapThinkingBudget(effort string) int {
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "low":
		return 4096
	case "medium":
		return 10000
	case "high":
		return 16000
	case "xhigh", "max":
		return 32000
	default:
		return 0
	}
}

// mapOutputEffort maps canonical harness reasoning effort to Anthropic
// output_config.effort. Models with native xhigh support (Claude 4.7+/5+)
// receive "xhigh" directly; Claude 4.6 falls back from "xhigh" to "max".
func mapOutputEffort(effort string, supportsXHigh bool) string {
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "low":
		return "low"
	case "medium":
		return "medium"
	case "high":
		return "high"
	case "xhigh":
		if supportsXHigh {
			return "xhigh"
		}
		return "max"
	case "max":
		return "max"
	default:
		return ""
	}
}

type anthropicCaps struct {
	adaptiveThinking        bool
	supportsXHighEffort     bool
	manualThinking          bool
	interleavedThinkingBeta bool
	forbidsSamplingParams   bool
	rejectsForcedToolChoice bool
	defaultMaxTokens        int
	maxOutputTokensCap      int
}

func matchesModelPrefix(norm, prefix string) bool {
	if norm == prefix {
		return true
	}
	if !strings.HasPrefix(norm, prefix+"-") {
		return false
	}
	tail := strings.TrimPrefix(norm, prefix+"-")
	if tail == "latest" || tail == "preview" {
		return true
	}
	// Accept standard YYYYMMDD dated snapshots (e.g. 20260205) and Bedrock -vN tails.
	if len(tail) == 8 && isAllDigits(tail) && strings.HasPrefix(tail, "20") {
		return true
	}
	if strings.HasPrefix(tail, "v") && len(tail) > 1 && isAllDigits(tail[1:]) {
		return true
	}
	return false
}

func isAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func isDateAPIVersionAtLeast(version, cutoff string) bool {
	return len(version) == 10 && version[4] == '-' && version[7] == '-' && version >= cutoff
}

// anthropicModelCapabilities resolves model and route (Direct/Vertex/Bedrock)
// wire capabilities without applying undocumented thinking flags or unsafe
// token caps to legacy or opaque model identifiers.
func anthropicModelCapabilities(model string, mode Mode, apiVersion string) anthropicCaps {
	norm := schema.NormalizeModelSlug(model)
	if idx := strings.Index(norm, "@"); idx > 0 {
		norm = norm[:idx]
	}

	var caps anthropicCaps
	switch {
	case matchesModelPrefix(norm, "claude-opus-5-5"),
		matchesModelPrefix(norm, "claude-sonnet-5-5"),
		matchesModelPrefix(norm, "claude-haiku-5-5"),
		matchesModelPrefix(norm, "claude-fable-5"),
		matchesModelPrefix(norm, "claude-mythos-5"),
		matchesModelPrefix(norm, "claude-mythos-preview"):
		caps = anthropicCaps{
			adaptiveThinking:        true,
			supportsXHighEffort:     true,
			forbidsSamplingParams:   true,
			rejectsForcedToolChoice: true,
			defaultMaxTokens:        defaultMaxTokens,
			maxOutputTokensCap:      128_000,
		}
	case matchesModelPrefix(norm, "claude-opus-5"),
		matchesModelPrefix(norm, "claude-sonnet-5"),
		matchesModelPrefix(norm, "claude-haiku-5"):
		caps = anthropicCaps{
			adaptiveThinking:      true,
			supportsXHighEffort:   true,
			forbidsSamplingParams: true,
			defaultMaxTokens:      defaultMaxTokens,
			maxOutputTokensCap:    128_000,
		}
	case matchesModelPrefix(norm, "claude-opus-4-8"),
		matchesModelPrefix(norm, "claude-sonnet-4-8"),
		matchesModelPrefix(norm, "claude-opus-4-7"),
		matchesModelPrefix(norm, "claude-sonnet-4-7"):
		caps = anthropicCaps{
			adaptiveThinking:      true,
			supportsXHighEffort:   true,
			forbidsSamplingParams: true,
			defaultMaxTokens:      defaultMaxTokens,
			maxOutputTokensCap:    128_000,
		}
	case matchesModelPrefix(norm, "claude-opus-4-6"):
		caps = anthropicCaps{
			adaptiveThinking:   true,
			defaultMaxTokens:   defaultMaxTokens,
			maxOutputTokensCap: 128_000,
		}
	case matchesModelPrefix(norm, "claude-sonnet-4-6"):
		maxCap := 128_000
		defMax := defaultMaxTokens
		if mode == ModeBedrock {
			maxCap = 64_000
			defMax = 64_000
		}
		caps = anthropicCaps{
			adaptiveThinking:   true,
			defaultMaxTokens:   defMax,
			maxOutputTokensCap: maxCap,
		}
	case matchesModelPrefix(norm, "claude-haiku-4-6"):
		caps = anthropicCaps{
			adaptiveThinking:   true,
			defaultMaxTokens:   64_000,
			maxOutputTokensCap: 64_000,
		}
	case matchesModelPrefix(norm, "claude-opus-4-5"),
		matchesModelPrefix(norm, "claude-opus-4-1"),
		matchesModelPrefix(norm, "claude-opus-4-0"),
		matchesModelPrefix(norm, "claude-opus-4"):
		caps = anthropicCaps{
			manualThinking:          true,
			interleavedThinkingBeta: true,
			defaultMaxTokens:        legacyDefaultMaxTokens,
			maxOutputTokensCap:      32_000,
		}
	case matchesModelPrefix(norm, "claude-sonnet-4-5"),
		matchesModelPrefix(norm, "claude-sonnet-4-0"),
		matchesModelPrefix(norm, "claude-sonnet-4"),
		matchesModelPrefix(norm, "claude-haiku-4-5"):
		caps = anthropicCaps{
			manualThinking:          true,
			interleavedThinkingBeta: true,
			defaultMaxTokens:        legacyDefaultMaxTokens,
			maxOutputTokensCap:      64_000,
		}
	case matchesModelPrefix(norm, "claude-3-7-sonnet"):
		caps = anthropicCaps{
			manualThinking:          true,
			interleavedThinkingBeta: mode != ModeBedrock,
			defaultMaxTokens:        legacyDefaultMaxTokens,
			maxOutputTokensCap:      64_000,
		}
	case matchesModelPrefix(norm, "claude-3-5-sonnet"),
		matchesModelPrefix(norm, "claude-3-5-haiku"):
		caps = anthropicCaps{
			defaultMaxTokens:   8_192,
			maxOutputTokensCap: 8_192,
		}
	case matchesModelPrefix(norm, "claude-3-opus"),
		matchesModelPrefix(norm, "claude-3-sonnet"),
		matchesModelPrefix(norm, "claude-3-haiku"):
		caps = anthropicCaps{
			defaultMaxTokens:   4_096,
			maxOutputTokensCap: 4_096,
		}
	default:
		caps = anthropicCaps{
			defaultMaxTokens: legacyDefaultMaxTokens,
		}
	}

	if isDateAPIVersionAtLeast(apiVersion, "2026-10-21") {
		caps.forbidsSamplingParams = true
	}
	return caps
}
