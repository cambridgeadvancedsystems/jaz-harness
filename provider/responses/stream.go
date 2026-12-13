package responses

import (
	"encoding/json"
	"errors"
	"io"
	"sort"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// ErrStreamBeforeOutput identifies disconnects before any output or tool activity.
var ErrStreamBeforeOutput = errors.New("responses stream ended before output")

var errTerminalResponse = errors.New("terminal response")

type hostedActivity struct {
	callID string
	name   string
	detail string
}

func ParseSSE(r io.Reader, d Dialect, fallbackModel string, emit provider.StreamCallback) (provider.Response, error) {
	var (
		respID         string
		model          = fallbackModel
		usage          schema.Usage
		stopReason     = "completed"
		refused        bool
		toolActivity   bool
		rawItems       []json.RawMessage
		indexedItems   []streamOutputItem
		respCitations  []schema.Citation
		started        bool
		eventName      string
		startedHosted  = map[string]bool{}
		assistant      = assistantItems{emit: emit}
		streamCallIDs  = map[string]string{}
		emitHostedOnce = func(callID, name, detail string) {
			if emit == nil {
				return
			}
			key := callID + ":" + name
			if startedHosted[key] {
				return
			}
			startedHosted[key] = true
			emit(provider.StreamChunk{
				Kind:     provider.DeltaHostedToolStart,
				CallID:   callID,
				ToolName: name,
				Detail:   detail,
			})
		}
	)

	if d.AssistantPhases && emit != nil {
		assistant.items = make(map[string]*assistantItem)
	}

	isHosted := func(callID, name string) bool {
		return d.IsHostedCall != nil && d.IsHostedCall(callID, name)
	}

	err := provider.ScanLines(r, provider.DefaultMaxLineBytes, func(rawLine string) error {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			eventName = ""
			return nil
		}
		if strings.HasPrefix(line, "event:") {
			eventName = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
			return nil
		}
		if !strings.HasPrefix(line, "data:") {
			return nil
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			return nil
		}

		var ev struct {
			Type         string          `json:"type"`
			OutputIndex  *int            `json:"output_index"`
			ContentIndex int             `json:"content_index"`
			SummaryIndex int             `json:"summary_index"`
			Delta        string          `json:"delta"`
			CallID       string          `json:"call_id"`
			ItemID       string          `json:"item_id"`
			Item         json.RawMessage `json:"item"`
			Response     *struct {
				ID                string `json:"id"`
				Model             string `json:"model"`
				Status            string `json:"status"`
				IncompleteDetails struct {
					Reason string `json:"reason"`
				} `json:"incomplete_details"`
				Output    []json.RawMessage `json:"output"`
				Citations []json.RawMessage `json:"citations"`
				Usage     *UsagePayload     `json:"usage"`
				Error     *struct {
					Message string `json:"message"`
				} `json:"error"`
			} `json:"response"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			started = true
			return nil
		}
		evType := ev.Type
		if evType == "" {
			evType = eventName
		}

		if evType != "response.created" && evType != "response.in_progress" {
			started = true
		}
		if ev.Response != nil {
			if ev.Response.ID != "" {
				respID = ev.Response.ID
			}
			if ev.Response.Model != "" {
				model = ev.Response.Model
			}
			if len(ev.Response.Output) != 0 || ev.Response.Usage != nil {
				started = true
			}
			if ev.Response.Usage != nil {
				ev.Response.Usage.ApplyTo(&usage)
			}
		}

		switch evType {
		case "response.refusal.delta", "response.refusal.done":
			refused = true
		case "response.output_text.delta":
			assistant.delta(ev.ItemID, ev.ContentIndex, ev.Delta)
		case "response.reasoning_summary_text.delta":
			if emit != nil && ev.Delta != "" {
				emit(provider.StreamChunk{Kind: provider.DeltaThinking, Text: ev.Delta, TextRunID: partID(ev.ItemID, ev.SummaryIndex)})
			}
		case "response.reasoning_text.delta":
			if emit != nil && ev.Delta != "" {
				emit(provider.StreamChunk{
					Kind: provider.DeltaThinking, Text: ev.Delta, TextRunID: partID(ev.ItemID, ev.ContentIndex),
					RawReasoning: !d.ReasoningTextIsSummary,
				})
			}
		case "response.image_generation_call.in_progress", "response.image_generation_call.generating":
			toolActivity = true
			emitHostedOnce(firstNonEmpty(ev.ItemID, ev.CallID), "image_generation", "")
		case "response.output_item.added", "response.output_item.done":
			var item outputItem
			if err := json.Unmarshal(ev.Item, &item); err != nil {
				return err
			}
			toolActivity = toolActivity || item.isTool()
			refused = refused || item.refused()
			if evType == "response.output_item.done" {
				assistant.complete(item)
				indexedItems = addStreamOutput(indexedItems, ev.OutputIndex, item.ID, ev.Item)
				if emit != nil && item.isTool() {
					_, activity := item.blocks(ev.Item, isHosted)
					if activity != nil {
						emit(provider.StreamChunk{
							Kind:   provider.DeltaHostedToolComplete,
							CallID: activity.callID, ToolName: activity.name, Detail: activity.detail,
						})
					}
				}
				break
			}
			if item.Type == "message" {
				assistant.start(item.ID, item.Phase)
			}
			if item.Type == "function_call" && item.CallID == "" && item.ID != "" {
				item.CallID = provider.MissingCallID("call_", provider.ReplayScope(d.CallNamespace, respID), 0, []byte(item.ID))
				streamCallIDs[item.ID] = item.CallID
			}
			if item.Type == "function_call" && !isHosted(item.CallID, item.Name) {
				if emit != nil {
					emit(provider.StreamChunk{Kind: provider.DeltaToolCallStart, CallID: item.CallID, ToolName: item.Name})
				}
			} else if item.isTool() {
				emitHostedOnce(firstNonEmpty(item.CallID, item.ID), hostedDisplayName(item.Type, item.Name), "")
			}
		case "response.function_call_arguments.delta":
			toolActivity = true
			if emit != nil && ev.Delta != "" {
				emit(provider.StreamChunk{Kind: provider.DeltaToolCallArgs, CallID: firstNonEmpty(ev.CallID, streamCallIDs[ev.ItemID]), Arguments: ev.Delta})
			}
		case "response.completed", "response.incomplete":
			if evType == "response.incomplete" {
				stopReason = "incomplete"
			}
			if ev.Response != nil {
				if evType == "response.completed" && ev.Response.Status != "" {
					stopReason = ev.Response.Status
				}
				if stopReason == "incomplete" && ev.Response.IncompleteDetails.Reason == "max_output_tokens" {
					stopReason = "max_output_tokens"
				}
				rawItems = ev.Response.Output
				respCitations = parseTopLevelCitations(ev.Response.Citations)
			}
			return errTerminalResponse
		case "response.failed", "error":
			msg := d.ProviderID + " response failed"
			if ev.Response != nil && ev.Response.Error != nil && ev.Response.Error.Message != "" {
				msg = ev.Response.Error.Message
			}
			return errors.New(msg)
		}
		return nil
	})
	result := provider.Response{ID: respID, Model: model, Usage: usage, StopReason: stopReason}
	switch {
	case err == errTerminalResponse:
		// The terminal event owns the result, even if the transport later fails.
	case !started && (err == nil || errors.Is(err, io.ErrUnexpectedEOF)):
		return result, ErrStreamBeforeOutput
	case err != nil:
		return result, err
	default:
		return result, errors.New(d.ProviderID + " stream ended before response.completed")
	}

	if len(rawItems) == 0 {
		sort.SliceStable(indexedItems, func(i, j int) bool {
			a, b := indexedItems[i].index, indexedItems[j].index
			return a != nil && (b == nil || *a < *b)
		})
		for _, item := range indexedItems {
			rawItems = append(rawItems, item.raw)
		}
	}
	namespace := provider.ReplayScope(d.CallNamespace, respID)
	for i, raw := range rawItems {
		var item outputItem
		if err := json.Unmarshal(raw, &item); err != nil {
			return result, err
		}
		if isCompactionItemType(item.Type) && item.EncryptedContent == "" {
			return result, errors.New("responses stream returned an empty encrypted compaction item")
		}
		assistant.complete(item)
		refused = refused || item.refused()
		toolActivity = toolActivity || item.isTool()
		rawItems[i] = item.ensureCallID(raw, namespace, i)
		decoded, _ := item.blocks(rawItems[i], isHosted)
		result.Blocks = append(result.Blocks, decoded...)
	}
	switch {
	case refused:
		result.StopReason = "refusal"
	case toolActivity && result.StopReason == "max_output_tokens":
		result.StopReason = "incomplete"
	}
	mergeCitationsIntoLastTextBlock(result.Blocks, respCitations)
	result.Native = &schema.NativeEnvelope{
		Provider: d.ProviderID, WireFormat: d.WireFormat, Model: model, ResponseID: respID, RawItems: rawItems,
	}
	return result, nil
}

type streamOutputItem struct {
	index *int
	id    string
	raw   json.RawMessage
}

func addStreamOutput(items []streamOutputItem, index *int, id string, raw json.RawMessage) []streamOutputItem {
	for i, item := range items {
		sameIndex := index != nil && item.index != nil && *index == *item.index
		if sameIndex || (id != "" && id == item.id) {
			if index == nil {
				index = item.index
			}
			items[i] = streamOutputItem{index: index, id: id, raw: raw}
			return items
		}
	}
	return append(items, streamOutputItem{index: index, id: id, raw: raw})
}

func (meta *outputItem) ensureCallID(raw json.RawMessage, responseID string, ordinal int) json.RawMessage {
	if meta.Type != "function_call" || meta.CallID != "" {
		return raw
	}
	var item map[string]json.RawMessage
	_ = json.Unmarshal(raw, &item)
	id := provider.MissingCallID("call_", responseID, ordinal, raw)
	if meta.ID != "" {
		id = provider.MissingCallID("call_", responseID, 0, []byte(meta.ID))
	}
	meta.CallID = id
	item["call_id"], _ = json.Marshal(id)
	normalized, _ := json.Marshal(item)
	return normalized
}

func isHostedOutputItemType(t string) bool {
	switch t {
	case "web_search_call", "x_search_call", "image_generation_call", "custom_tool_call", "code_interpreter_call":
		return true
	default:
		return false
	}
}

func hostedDisplayName(itemType, itemName string) string {
	if itemName != "" {
		return itemName
	}
	if itemType == "image_generation_call" {
		return "image_generation"
	}
	return itemType
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func parseTopLevelCitations(rawList []json.RawMessage) []schema.Citation {
	var out []schema.Citation
	seen := map[string]bool{}
	for _, raw := range rawList {
		var u string
		if json.Unmarshal(raw, &u) == nil && u != "" {
			if !seen[u] {
				seen[u] = true
				out = append(out, schema.Citation{Type: "url_citation", URL: u})
			}
			continue
		}
		var obj struct {
			Type  string `json:"type"`
			URL   string `json:"url"`
			Title string `json:"title"`
		}
		if json.Unmarshal(raw, &obj) == nil && obj.URL != "" && !seen[obj.URL] {
			seen[obj.URL] = true
			ct := obj.Type
			if ct == "" {
				ct = "url_citation"
			}
			out = append(out, schema.Citation{Type: ct, URL: obj.URL, Title: obj.Title})
		}
	}
	return out
}

func mergeCitationsIntoLastTextBlock(blocks []schema.ContentBlock, extra []schema.Citation) {
	lastTextIdx := -1
	for i := range blocks {
		if blocks[i].Type == schema.BlockText {
			lastTextIdx = i
		}
	}
	if lastTextIdx < 0 {
		return
	}
	seen := map[string]bool{}
	for _, c := range blocks[lastTextIdx].Citations {
		if c.URL != "" {
			seen[c.URL] = true
		}
	}
	for _, c := range extra {
		if c.URL != "" && !seen[c.URL] {
			seen[c.URL] = true
			blocks[lastTextIdx].Citations = append(blocks[lastTextIdx].Citations, c)
		}
	}
}

type outputItem struct {
	Phase            string `json:"phase"`
	Type             string `json:"type"`
	ID               string `json:"id"`
	CallID           string `json:"call_id"`
	Name             string `json:"name"`
	Arguments        string `json:"arguments"`
	RevisedPrompt    string `json:"revised_prompt"`
	Result           string `json:"result"`
	EncryptedContent string `json:"encrypted_content"`
	Action           *struct {
		Type    string   `json:"type"`
		Query   string   `json:"query"`
		Queries []string `json:"queries"`
		URL     string   `json:"url"`
		Pattern string   `json:"pattern"`
	} `json:"action"`
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary"`
	Content []struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		Annotations []struct {
			Type  string `json:"type"`
			URL   string `json:"url"`
			Title string `json:"title"`
		} `json:"annotations"`
	} `json:"content"`
}

func (item outputItem) isTool() bool {
	return item.Type == "function_call" || isHostedOutputItemType(item.Type)
}

func (item outputItem) refused() bool {
	for _, part := range item.Content {
		if part.Type == "refusal" {
			return true
		}
	}
	return false
}

func (item outputItem) blocks(raw json.RawMessage, isHosted func(callID, name string) bool) ([]schema.ContentBlock, *hostedActivity) {
	switch item.Type {
	case "message":
		var out []schema.ContentBlock
		for _, p := range item.Content {
			if p.Type == "output_text" || p.Type == "text" {
				var cits []schema.Citation
				for _, ann := range p.Annotations {
					if ann.URL != "" {
						cits = append(cits, schema.Citation{
							Type:  ann.Type,
							URL:   ann.URL,
							Title: ann.Title,
						})
					}
				}
				out = append(out, schema.ContentBlock{
					Type:      schema.BlockText,
					Text:      p.Text,
					Citations: cits,
				})
			}
		}
		return out, nil
	case "reasoning":
		var parts []string
		for _, s := range item.Summary {
			if s.Text != "" {
				parts = append(parts, s.Text)
			}
		}
		return []schema.ContentBlock{{
			Type:           schema.BlockThinking,
			Thinking:       strings.Join(parts, "\n"),
			Signature:      item.EncryptedContent,
			ProviderOpaque: append(json.RawMessage(nil), raw...),
		}}, nil
	case "function_call":
		if isHosted(item.CallID, item.Name) {
			return []schema.ContentBlock{{
				Type:           schema.BlockHostedToolCall,
				CallID:         item.CallID,
				Name:           item.Name,
				ProviderOpaque: append(json.RawMessage(nil), raw...),
			}}, &hostedActivity{callID: item.CallID, name: item.Name}
		}
		return []schema.ContentBlock{{
			Type:      schema.BlockToolCall,
			CallID:    item.CallID,
			Name:      item.Name,
			Arguments: json.RawMessage(provider.SanitizeToolArgsJSON([]byte(item.Arguments))),
		}}, nil
	case "image_generation_call":
		cid := firstNonEmpty(item.CallID, item.ID)
		cp := append(json.RawMessage(nil), raw...)
		act := &hostedActivity{
			callID: cid,
			name:   "image_generation",
			detail: item.RevisedPrompt,
		}
		if b64 := strings.TrimSpace(item.Result); b64 != "" {
			return []schema.ContentBlock{{
				Type:   schema.BlockImage,
				CallID: cid,
				Name:   "image_generation",
				Text:   item.RevisedPrompt,
				Image: &schema.ImageSource{
					MediaType: schema.DetectBase64ImageMediaType(b64),
					Base64:    b64,
				},
				ProviderOpaque: cp,
			}}, act
		}
		return []schema.ContentBlock{{
			Type:           schema.BlockHostedToolResult,
			CallID:         cid,
			Name:           "image_generation",
			Text:           item.RevisedPrompt,
			ProviderOpaque: cp,
		}}, act
	case "web_search_call", "x_search_call", "custom_tool_call", "code_interpreter_call":
		cid := firstNonEmpty(item.CallID, item.ID)
		name := hostedDisplayName(item.Type, item.Name)
		detail := ""
		if item.Action != nil {
			detail = firstNonEmpty(item.Action.Query, item.Action.URL, item.Action.Pattern)
			if detail == "" && len(item.Action.Queries) > 0 {
				detail = strings.Join(item.Action.Queries, ", ")
			}
		}
		return []schema.ContentBlock{{
			Type:           schema.BlockHostedToolCall,
			CallID:         cid,
			Name:           name,
			Text:           detail,
			ProviderOpaque: append(json.RawMessage(nil), raw...),
		}}, &hostedActivity{callID: cid, name: name, detail: detail}
	case "compaction", "compaction_summary", "context_compaction":
		return []schema.ContentBlock{{
			Type:           schema.BlockCompaction,
			ProviderOpaque: append(json.RawMessage(nil), raw...),
		}}, nil
	}
	return nil, nil
}
