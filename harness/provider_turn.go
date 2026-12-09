package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// streamTurnStep keeps the original request intact throughout a Gemini
// continuation chain. Only the final logical response can start local tools.
func streamTurnStep(ctx context.Context, p provider.Provider, req provider.Request, emit provider.StreamCallback, meter *turnMeter, nextStep func() error) (provider.Response, error) {
	send := func(kind string) (provider.Response, error) {
		req.Diagnostics = meter.next(kind)
		resp, err := p.Stream(ctx, req, emit)
		resp.Usage = meter.record(ctx, resp.Requests, resp.Usage)
		return resp, err
	}
	resp, err := send("generation")
	if err != nil {
		return resp, err
	}
	if resp.ContextInputTokens == 0 {
		resp.ContextInputTokens = resp.Usage.InputTokens
	}

	if resp.ContinuationToken != "" {
		if resp.Native != nil {
			req.ContinuationScope = resp.Native.ReplayScope
		}
		req.Metadata = maps.Clone(req.Metadata)
		if req.Metadata == nil {
			req.Metadata = make(map[string]string, 1)
		}
	}
	for token := strings.TrimSpace(resp.ContinuationToken); token != ""; token = strings.TrimSpace(resp.ContinuationToken) {
		if err := nextStep(); err != nil {
			return resp, err
		}
		req.Metadata["continuation_token"] = token
		next, err := send("continuation")
		if err != nil {
			return next, err
		}
		if prior, current := resp.Native, next.Native; prior != nil && current != nil && prior.ReplayScope != current.ReplayScope {
			return next, fmt.Errorf("provider replay affinity changed during continuation")
		}
		resp = combineContinuation(resp, next)
	}
	return resp, nil
}

func combineContinuation(prior, next provider.Response) provider.Response {
	next.Blocks = append(prior.Blocks, next.Blocks...)
	next.Usage.Add(prior.Usage)
	next.ContextInputTokens = prior.ContextInputTokens
	next.HasToolActivity = prior.HasToolActivity || next.HasToolActivity
	switch {
	case next.Native == nil:
		next.Native = prior.Native
	case prior.Native != nil:
		native := *next.Native
		native.Continued = true
		native.RawItems = make([]json.RawMessage, 0, len(prior.Native.RawItems)+len(native.RawItems))
		native.RawItems = append(native.RawItems, prior.Native.RawItems...)
		native.RawItems = append(native.RawItems, next.Native.RawItems...)
		next.Native = &native
	}
	return next
}

func (e *Engine) persistServerCompaction(ctx context.Context, th schema.Thread, journal *turnJournal, prevSeq int64, resp provider.Response, visibleBefore []schema.Message) ([]schema.ContentBlock, *schema.NativeEnvelope, bool, error) {
	// Select the newest valid compaction block. Declined (content: null) or
	// empty compaction blocks are skipped and never replace live history.
	for i := len(resp.Blocks) - 1; i >= 0; i-- {
		block := resp.Blocks[i]
		if block.Type != schema.BlockCompaction || !isCommittableCompactionBlock(block) {
			continue
		}
		checkpoint := schema.CompactionCheckpoint{
			ThreadID: th.ID, ReplacesUpToSeq: prevSeq, Provider: th.Provider, WireFormat: journal.wireFormat,
			SummaryText: strings.TrimSpace(block.Text), OpaqueItem: block.ProviderOpaque, TokensBefore: resp.Usage.InputTokens,
		}
		if checkpoint.SummaryText == "" {
			checkpoint.SummaryText = compact.BuildFallbackSummary(visibleBefore)
		}
		if resp.Native != nil {
			checkpoint.ReplayScope = resp.Native.ReplayScope
		}
		saved, err := journal.commit(ctx, checkpoint)
		if err != nil {
			return nil, nil, false, fmt.Errorf("save provider compaction checkpoint: %w", err)
		}
		e.publishEvent(ctx, th.ID, th.TurnEpoch, schema.EventCompacted, map[string]any{
			"compaction_id": saved.ID, "replaces_up_to_seq": saved.ReplacesUpToSeq, "provider_native": true,
		})
		return stripInvalidCompactionBlocks(resp.Blocks[i+1:]), stripInvalidCompactionNative(postCompactionNative(resp.Native, block.ProviderOpaque)), true, nil
	}
	return stripInvalidCompactionBlocks(resp.Blocks), stripInvalidCompactionNative(resp.Native), false, nil
}

func isCompactionOpaqueType(typ string) bool {
	switch strings.ToLower(strings.TrimSpace(typ)) {
	case "compaction", "compaction_summary", "context_compaction":
		return true
	default:
		return false
	}
}

func isCommittableCompactionBlock(b schema.ContentBlock) bool {
	if b.Type != schema.BlockCompaction {
		return false
	}
	if len(b.ProviderOpaque) == 0 {
		return strings.TrimSpace(b.Text) != ""
	}
	var obj map[string]any
	if err := json.Unmarshal(b.ProviderOpaque, &obj); err != nil || obj == nil {
		return strings.TrimSpace(b.Text) != ""
	}
	if typ, _ := obj["type"].(string); isCompactionOpaqueType(typ) {
		if enc, hasEnc := obj["encrypted_content"]; hasEnc {
			s, _ := enc.(string)
			return strings.TrimSpace(s) != ""
		}
		if content, hasContent := obj["content"]; hasContent {
			s, ok := content.(string)
			return ok && strings.TrimSpace(s) != ""
		}
		return strings.TrimSpace(b.Text) != ""
	}
	return strings.TrimSpace(b.Text) != ""
}

func stripInvalidCompactionBlocks(blocks []schema.ContentBlock) []schema.ContentBlock {
	var out []schema.ContentBlock
	for _, b := range blocks {
		if b.Type == schema.BlockCompaction && !isCommittableCompactionBlock(b) {
			continue
		}
		out = append(out, b)
	}
	return out
}

func stripInvalidCompactionNative(native *schema.NativeEnvelope) *schema.NativeEnvelope {
	if native == nil || len(native.RawItems) == 0 {
		return native
	}
	filtered := make([]json.RawMessage, 0, len(native.RawItems))
	changed := false
	for _, raw := range native.RawItems {
		var obj map[string]any
		if json.Unmarshal(raw, &obj) == nil && obj != nil {
			if typ, _ := obj["type"].(string); isCompactionOpaqueType(typ) {
				if !isCommittableCompactionBlock(schema.ContentBlock{Type: schema.BlockCompaction, ProviderOpaque: raw}) {
					changed = true
					continue
				}
			}
		}
		filtered = append(filtered, raw)
	}
	if !changed {
		return native
	}
	if len(filtered) == 0 {
		return nil
	}
	cp := *native
	cp.RawItems = filtered
	return &cp
}

func postCompactionNative(native *schema.NativeEnvelope, marker json.RawMessage) *schema.NativeEnvelope {
	if native == nil || len(marker) == 0 {
		return nil
	}
	for i := len(native.RawItems) - 1; i >= 0; i-- {
		if bytes.Equal(native.RawItems[i], marker) {
			if i+1 == len(native.RawItems) {
				return nil
			}
			tail := *native
			tail.RawItems = native.RawItems[i+1:]
			return &tail
		}
	}
	return nil
}

const maxTruncationContinuations = 2

func hasAnyToolActivity(resp provider.Response) bool {
	if resp.HasToolActivity {
		return true
	}
	for _, b := range resp.Blocks {
		if b.Type == schema.BlockToolCall || b.Type == schema.BlockHostedToolCall || b.Type == schema.BlockHostedToolResult {
			return true
		}
	}
	if resp.Native != nil {
		for _, raw := range resp.Native.RawItems {
			var meta struct {
				Type  string            `json:"type"`
				Parts []json.RawMessage `json:"parts"`
			}
			if json.Unmarshal(raw, &meta) != nil {
				continue
			}
			switch meta.Type {
			case "function_call", "tool_use", "server_tool_use",
				"web_search_call", "x_search_call", "image_generation_call",
				"custom_tool_call", "code_interpreter_call",
				"web_search_tool_result", "web_fetch_tool_result", "tool_search_tool_result",
				"google_search_call", "url_context_call":
				return true
			}
			for _, part := range meta.Parts {
				var p map[string]json.RawMessage
				if json.Unmarshal(part, &p) == nil {
					if _, ok := p["functionCall"]; ok {
						return true
					}
					if _, ok := p["toolCall"]; ok {
						return true
					}
				}
			}
		}
	}
	return false
}

func isExplicitOutputLimitTruncation(resp provider.Response) bool {
	reason := strings.ToLower(strings.TrimSpace(resp.IncompleteReason))
	if reason != "" {
		switch reason {
		case "max_tokens", "max_output_tokens", "length", "finish_reason_max_tokens":
			return true
		default:
			return false
		}
	}
	switch strings.ToLower(strings.TrimSpace(resp.StopReason)) {
	case "max_tokens", "max_output_tokens", "length", "finish_reason_max_tokens":
		return true
	default:
		return false
	}
}

func hasNonBlankText(blocks []schema.ContentBlock) bool {
	for _, b := range blocks {
		if b.Type == schema.BlockText && strings.TrimSpace(b.Text) != "" {
			return true
		}
	}
	return false
}

func joinTextBlocks(blocks []schema.ContentBlock) string {
	var b strings.Builder
	for _, blk := range blocks {
		if blk.Type == schema.BlockText && blk.Text != "" {
			b.WriteString(blk.Text)
		}
	}
	return b.String()
}

func partialAssistantBlocks(blocks []schema.ContentBlock) []schema.ContentBlock {
	// A token-limited response may include incomplete tool JSON that a codec
	// sanitized into valid arguments. Persist only safely replayable content.
	var safe []schema.ContentBlock
	for _, b := range blocks {
		if b.Type == schema.BlockText || b.Type == schema.BlockImage {
			safe = append(safe, b)
		}
	}
	return safe
}
