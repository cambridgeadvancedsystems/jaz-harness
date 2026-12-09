package gemini

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"sort"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const WireFormatInteractions = "gemini_interactions"

func (c *Client) interactionsEndpoint() (string, error) {
	base := stripLegacyOpenAPISuffix(c.cfg.BaseURL)
	if c.cfg.RelayMode {
		return base + "/interactions", nil
	}
	if c.cfg.Mode == ModeAIStudio {
		return base + "/v1beta/interactions", nil
	}
	if strings.Contains(base, "/locations/") {
		return base + "/interactions", nil
	}
	if c.cfg.Project == "" {
		return "", errors.New("vertex interactions: Project is required")
	}
	loc := c.cfg.Location
	if loc == "" {
		loc = "global"
	}
	return fmt.Sprintf(
		"%s/v1beta1/projects/%s/locations/%s/interactions",
		base,
		url.PathEscape(c.cfg.Project),
		url.PathEscape(loc),
	), nil
}

func (c *Client) buildInteractionsRequestBody(req provider.Request) ([]byte, error) {
	req = req.ResolvePrefix()
	if strings.TrimSpace(req.Model) == "" {
		return nil, errors.New("gemini interactions: model is required")
	}
	cleanModel := strings.TrimPrefix(strings.TrimSpace(req.Model), "google/")

	steps := make([]any, 0, len(req.Messages)*2)
	callNames := make(map[string]string)

	for _, m := range req.Messages {
		for _, b := range m.Blocks {
			if b.Type == schema.BlockToolCall && b.CallID != "" && b.Name != "" {
				callNames[b.CallID] = b.Name
			}
		}
		if m.Native != nil && m.Native.WireFormat == WireFormatInteractions && len(m.Native.RawItems) > 0 {
			for _, raw := range m.Native.RawItems {
				steps = append(steps, raw)
			}
			continue
		}

		var textContent []map[string]any
		flushTextStep := func() {
			if len(textContent) == 0 {
				return
			}
			stepType := "user_input"
			if m.Role == schema.RoleAssistant {
				stepType = "model_output"
			}
			steps = append(steps, map[string]any{
				"type":    stepType,
				"content": textContent,
			})
			textContent = nil
		}

		for _, b := range m.Blocks {
			switch b.Type {
			case schema.BlockThinking:
				if b.ThoughtSignBlob != "" {
					flushTextStep()
					steps = append(steps, map[string]any{
						"type":      "thought",
						"signature": b.ThoughtSignBlob,
					})
				}
			case schema.BlockCompaction, schema.BlockText:
				if b.Text == "" {
					continue
				}
				textContent = append(textContent, map[string]any{
					"type": "text",
					"text": b.Text,
				})
			case schema.BlockImage:
				if b.Image != nil {
					if part := buildInteractionsImagePart(*b.Image); part != nil {
						textContent = append(textContent, part)
					}
				}
			case schema.BlockToolCall:
				flushTextStep()
				if b.ThoughtSignBlob != "" {
					steps = append(steps, map[string]any{
						"type":      "thought",
						"signature": b.ThoughtSignBlob,
					})
				}
				steps = append(steps, map[string]any{
					"type":      "function_call",
					"id":        b.CallID,
					"name":      b.Name,
					"arguments": provider.DecodeToolArgsObject(b.Arguments),
				})
			case schema.BlockToolResult:
				flushTextStep()
				name := b.Name
				if name == "" {
					name = callNames[b.CallID]
				}
				if name == "" {
					name = "tool"
				}
				var resultVal any = b.Output
				if len(b.Images) > 0 {
					items := make([]map[string]any, 0, len(b.Images)+1)
					if b.Output != "" {
						items = append(items, map[string]any{
							"type": "text",
							"text": b.Output,
						})
					}
					for _, img := range b.Images {
						if part := buildInteractionsImagePart(img); part != nil {
							items = append(items, part)
						}
					}
					if len(items) > 0 {
						resultVal = items
					}
				}
				steps = append(steps, map[string]any{
					"type":     "function_result",
					"call_id":  b.CallID,
					"name":     name,
					"result":   resultVal,
					"is_error": b.IsError,
				})
			case schema.BlockHostedToolCall, schema.BlockHostedToolResult:
				if len(b.ProviderOpaque) > 0 && m.Native != nil && m.Native.WireFormat == WireFormatInteractions {
					flushTextStep()
					steps = append(steps, b.ProviderOpaque)
				}
			}
		}
		flushTextStep()
	}

	var tools []map[string]any
	seenHosted := map[string]bool{}
	appendUnique := func(kind string) {
		if seenHosted[kind] {
			return
		}
		seenHosted[kind] = true
		tools = append(tools, map[string]any{"type": kind})
	}
	for _, h := range req.HostedTools {
		switch strings.TrimSpace(h.Type) {
		case "google_search", "googleSearch", "web_search", "web_search_20250305", "web_search_20260209":
			appendUnique("google_search")
		case "url_context", "urlContext", "web_fetch", "web_fetch_20250910", "web_fetch_20260209":
			appendUnique("url_context")
		case "code_execution", "codeExecution":
			appendUnique("code_execution")
		case "x_search", "image_generation", "web_search_preview", "web_search_preview_2025_03_11":
			continue
		default:
			obj := map[string]any{"type": h.Type}
			for k, v := range h.Config {
				obj[k] = v
			}
			if obj["type"] == "function" {
				raw, err := json.Marshal(obj["parameters"])
				delete(obj, "parameters")
				if err == nil {
					if parameters := cleanGeminiSchema(raw, SurfaceInteractions); parameters != nil {
						obj["parameters"] = parameters
					}
				}
			}
			tools = append(tools, obj)
		}
	}
	for _, def := range req.Tools {
		tools = append(tools, buildGeminiFunction(def, SurfaceInteractions))
	}

	genCfg := map[string]any{}
	if req.MaxOutputTokens > 0 {
		genCfg["max_output_tokens"] = req.MaxOutputTokens
	}
	if !isGemini4Model(cleanModel) {
		if req.Temperature != nil {
			genCfg["temperature"] = *req.Temperature
		}
		if req.TopP != nil {
			genCfg["top_p"] = *req.TopP
		}
	}
	if lvl := mapGeminiThinkingLevel(cleanModel, req.ReasoningEffort); lvl != "" {
		genCfg["thinking_level"] = strings.ToLower(lvl)
	}

	payload := map[string]any{
		"model":  cleanModel,
		"input":  steps,
		"store":  false,
		"stream": true,
	}
	if strings.TrimSpace(req.SystemPrompt) != "" {
		payload["system_instruction"] = req.SystemPrompt
	}
	if len(tools) > 0 {
		payload["tools"] = tools
	}
	if len(genCfg) > 0 {
		payload["generation_config"] = genCfg
	}
	if tok := strings.TrimSpace(req.Metadata["continuation_token"]); tok != "" {
		payload["continuation_token"] = tok
	}
	return json.Marshal(payload)
}

type interactionStepAcc struct {
	stepType   string
	id         string
	name       string
	signature  string
	textBuf    strings.Builder
	thoughtBuf strings.Builder
	argsBuf    strings.Builder
	stepMap    map[string]any
}

func parseInteractionsSSE(r io.Reader, providerID, fallbackModel, namespace string, emit provider.StreamCallback) (provider.Response, error) {
	var (
		interactionID     string
		model             = fallbackModel
		stopReason        = "completed"
		continuationToken string
		usage             schema.Usage
		input             geminiUsageInput
		sawDone               bool
		streamHasToolActivity bool
		steps                 = make(map[int]*interactionStepAcc)
		completedSteps        []json.RawMessage
	)

	err := provider.ScanLines(r, provider.DefaultMaxLineBytes, func(rawLine string) error {
		line := strings.TrimSpace(rawLine)
		if !strings.HasPrefix(line, "data:") {
			return nil
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			return nil
		}
		var ev struct {
			EventType   string          `json:"event_type"`
			Index       int             `json:"index"`
			Step        json.RawMessage `json:"step"`
			Interaction *struct {
				ID                string            `json:"id"`
				Model             string            `json:"model"`
				Status            string            `json:"status"`
				ContinuationToken string            `json:"continuation_token"`
				Steps             []json.RawMessage `json:"steps"`
				Outputs           []json.RawMessage `json:"outputs"`
				Usage             *struct {
					TotalInputTokens   *int64 `json:"total_input_tokens"`
					TotalCachedTokens  *int64 `json:"total_cached_tokens"`
					TotalOutputTokens  *int64 `json:"total_output_tokens"`
					TotalThoughtTokens *int64 `json:"total_thought_tokens"`
					TotalToolUseTokens *int64 `json:"total_tool_use_tokens"`
					TotalTokens        *int64 `json:"total_tokens"`
				} `json:"usage"`
			} `json:"interaction"`
			Delta *struct {
				Type      string          `json:"type"`
				Text      string          `json:"text"`
				Thought   string          `json:"thought"`
				Signature string          `json:"signature"`
				Arguments json.RawMessage `json:"arguments"`
				Result    json.RawMessage `json:"result"`
			} `json:"delta"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			return nil
		}

		if ev.Interaction != nil {
			if ev.Interaction.ID != "" {
				interactionID = ev.Interaction.ID
			}
			if ev.Interaction.Model != "" {
				model = ev.Interaction.Model
			}
			if u := ev.Interaction.Usage; u != nil {
				input.apply(&usage, u.TotalInputTokens, u.TotalToolUseTokens, u.TotalCachedTokens, u.TotalOutputTokens, u.TotalThoughtTokens, u.TotalTokens)
			}
		}
		switch ev.EventType {
		case "step.start":
			var st struct {
				Type      string `json:"type"`
				ID        string `json:"id"`
				CallID    string `json:"call_id"`
				Name      string `json:"name"`
				Signature string `json:"signature"`
			}
			if json.Unmarshal(ev.Step, &st) != nil {
				return nil
			}
			var stepMap map[string]any
			decoder := json.NewDecoder(bytes.NewReader(ev.Step))
			decoder.UseNumber()
			_ = decoder.Decode(&stepMap)
			id := st.ID
			if id == "" {
				id = st.CallID
			}
			if id == "" && st.Type == "function_call" {
				id = provider.MissingCallID("icall_", provider.ReplayScope(namespace, interactionID), ev.Index, ev.Step)
			}
			acc := &interactionStepAcc{
				stepType:  st.Type,
				id:        id,
				name:      st.Name,
				signature: st.Signature,
				stepMap:   stepMap,
			}
			steps[ev.Index] = acc
			if st.Type != "" && st.Type != "thought" && st.Type != "model_output" && st.Type != "text" {
				streamHasToolActivity = true
			}
			if emit != nil {
				switch st.Type {
				case "function_call":
					emit(provider.StreamChunk{Kind: provider.DeltaToolCallStart, CallID: id, ToolName: st.Name})
				case "google_search_call", "url_context_call", "code_execution_call":
					emit(provider.StreamChunk{Kind: provider.DeltaHostedToolStart, CallID: id, ToolName: st.Type})
				case "google_search_result", "url_context_result", "code_execution_result":
					emit(provider.StreamChunk{Kind: provider.DeltaHostedToolComplete, CallID: id, ToolName: st.Type})
				}
			}
		case "step.delta":
			acc := steps[ev.Index]
			if acc == nil || ev.Delta == nil {
				return nil
			}
			switch ev.Delta.Type {
			case "function_call", "google_search_call", "url_context_call", "code_execution_call":
				streamHasToolActivity = true
			}
			switch ev.Delta.Type {
			case "thought_signature":
				if ev.Delta.Signature != "" {
					acc.signature = ev.Delta.Signature
				}
			case "thought", "thought_summary":
				txt := ev.Delta.Text
				if txt == "" {
					txt = ev.Delta.Thought
				}
				if txt != "" {
					acc.thoughtBuf.WriteString(txt)
					if emit != nil {
						emit(provider.StreamChunk{Kind: provider.DeltaThinking, Text: txt})
					}
				}
			case "text":
				if ev.Delta.Text != "" {
					acc.textBuf.WriteString(ev.Delta.Text)
					if emit != nil {
						emit(provider.StreamChunk{Kind: provider.DeltaText, Text: ev.Delta.Text})
					}
				}
			case "arguments_delta":
				var frag string
				if json.Unmarshal(ev.Delta.Arguments, &frag) == nil && frag != "" {
					acc.argsBuf.WriteString(frag)
					if emit != nil {
						emit(provider.StreamChunk{Kind: provider.DeltaToolCallArgs, CallID: acc.id, Arguments: frag})
					}
				}
			case "google_search_call", "url_context_call", "code_execution_call":
				if acc.stepMap != nil && len(ev.Delta.Arguments) > 0 {
					var argObj any
					if json.Unmarshal(ev.Delta.Arguments, &argObj) == nil {
						acc.stepMap["arguments"] = argObj
					}
				}
			case "google_search_result", "url_context_result", "code_execution_result":
				if acc.stepMap != nil && len(ev.Delta.Result) > 0 {
					var resObj any
					if json.Unmarshal(ev.Delta.Result, &resObj) == nil {
						acc.stepMap["result"] = resObj
					}
				}
			}
		case "interaction.completed", "interaction.complete":
			sawDone = true
			if ev.Interaction != nil {
				if ev.Interaction.Status != "" {
					stopReason = ev.Interaction.Status
				}
				continuationToken = ev.Interaction.ContinuationToken
				completedSteps = ev.Interaction.Outputs
				if completedSteps == nil {
					completedSteps = ev.Interaction.Steps
				}
			}
		case "interaction.failed", "error":
			return errors.New(providerID + " interaction failed")
		}
		return nil
	})
	if err != nil {
		return provider.Response{ID: interactionID, Model: model, Usage: usage}, err
	}
	if !sawDone || stopReason == "failed" {
		return provider.Response{ID: interactionID, Model: model, Usage: usage}, errors.New(providerID + " interaction did not complete")
	}

	var (
		canonical []schema.ContentBlock
		rawItems  []json.RawMessage
	)
	callScope := provider.ReplayScope(namespace, interactionID)
	appendStep := func(raw json.RawMessage, ordinal int, fallbackID string) {
		step, blocks := projectInteractionStep(raw, callScope, ordinal, fallbackID)
		if step != nil {
			rawItems = append(rawItems, step)
			canonical = append(canonical, blocks...)
		}
	}
	if completedSteps != nil {
		for i, step := range completedSteps {
			var id string
			if st := steps[i]; st != nil {
				id = st.id
			}
			appendStep(step, i, id)
		}
	} else {
		indices := make([]int, 0, len(steps))
		for idx := range steps {
			indices = append(indices, idx)
		}
		sort.Ints(indices)
		for _, idx := range indices {
			st := steps[idx]
			appendStep(st.wireStep(), idx, st.id)
		}
	}
	attachInteractionsCitations(rawItems, canonical)

	hasToolActivity := streamHasToolActivity
	for _, b := range canonical {
		if b.Type == schema.BlockToolCall || b.Type == schema.BlockHostedToolCall || b.Type == schema.BlockHostedToolResult {
			hasToolActivity = true
			break
		}
	}
	incompleteReason := ""
	switch strings.ToLower(strings.TrimSpace(stopReason)) {
	case "max_tokens", "max_output_tokens", "finish_reason_max_tokens":
		incompleteReason = "max_tokens"
	}

	return provider.Response{
		ID:                interactionID,
		Model:             model,
		Blocks:            canonical,
		Usage:             usage,
		StopReason:        stopReason,
		IncompleteReason:  incompleteReason,
		HasToolActivity:   hasToolActivity,
		ContinuationToken: continuationToken,
		Native: &schema.NativeEnvelope{
			Provider:   providerID,
			WireFormat: WireFormatInteractions,
			Model:      model,
			ResponseID: interactionID,
			RawItems:   rawItems,
		},
	}, nil
}

func buildInteractionsImagePart(img schema.ImageSource) map[string]any {
	if img.Base64 != "" {
		return map[string]any{
			"type":      "image",
			"data":      img.Base64,
			"mime_type": img.ResolvedMediaType(),
		}
	}
	if img.URL != "" {
		return map[string]any{
			"type": "image",
			"uri":  img.URL,
		}
	}
	return nil
}

func attachInteractionsCitations(steps []json.RawMessage, canonical []schema.ContentBlock) {
	lastTextIdx := -1
	for i := range canonical {
		if canonical[i].Type == schema.BlockText {
			lastTextIdx = i
		}
	}
	if lastTextIdx < 0 {
		return
	}
	seen := map[string]bool{}
	for _, step := range steps {
		var result struct {
			Type   string `json:"type"`
			Result any    `json:"result"`
		}
		if json.Unmarshal(step, &result) != nil {
			continue
		}
		if result.Type == "google_search_result" || result.Type == "url_context_result" {
			collectCitationsFromAny(result.Result, seen, &canonical[lastTextIdx].Citations)
		}
	}
}

func collectCitationsFromAny(v any, seen map[string]bool, dst *[]schema.Citation) {
	switch cur := v.(type) {
	case []any:
		for _, item := range cur {
			collectCitationsFromAny(item, seen, dst)
		}
	case map[string]any:
		u, _ := cur["url"].(string)
		if u == "" {
			u, _ = cur["uri"].(string)
		}
		if u != "" && !seen[u] {
			seen[u] = true
			title, _ := cur["title"].(string)
			*dst = append(*dst, schema.Citation{
				Type:  "url_citation",
				URL:   u,
				Title: title,
			})
		}
		for _, nested := range cur {
			if _, ok := nested.([]any); ok {
				collectCitationsFromAny(nested, seen, dst)
			} else if _, ok := nested.(map[string]any); ok {
				collectCitationsFromAny(nested, seen, dst)
			}
		}
	}
}
