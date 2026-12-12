package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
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
	// A failed threshold compaction can pause without a summary. Retry
	// exactly the same history once, without the edit or any synthetic input.
	if resp.StopReason == "compaction" && req.Compaction != nil && p.WireFormat() == "anthropic_messages" && !hasCompactionSummary(resp) {
		if err := nextStep(); err != nil {
			return resp, err
		}
		req.Compaction = nil
		resp, err = send("compaction_resume")
		if err != nil {
			return resp, err
		}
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

func hasCompactionSummary(resp provider.Response) bool {
	return slices.ContainsFunc(resp.Blocks, func(block schema.ContentBlock) bool {
		return block.Type == schema.BlockCompaction && strings.TrimSpace(block.Text) != ""
	})
}

func combineContinuation(prior, next provider.Response) provider.Response {
	next.Blocks = append(prior.Blocks, next.Blocks...)
	next.Usage.Add(prior.Usage)
	next.ContextInputTokens = prior.ContextInputTokens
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
	// The latest checkpoint covers everything before it, including items
	// produced earlier in the same provider response.
	for i := len(resp.Blocks) - 1; i >= 0; i-- {
		block := resp.Blocks[i]
		if block.Type != schema.BlockCompaction {
			continue
		}
		if journal.wireFormat == "anthropic_messages" && strings.TrimSpace(block.Text) == "" {
			return nil, nil, false, fmt.Errorf("empty Anthropic compaction summary")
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
		return resp.Blocks[i+1:], postCompactionNative(resp.Native, block.ProviderOpaque), true, nil
	}
	return resp.Blocks, resp.Native, false, nil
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

func partialAssistantResponse(resp provider.Response) provider.Response {
	// A token-limited response may include incomplete tool JSON that a codec
	// sanitized into valid arguments. Persist only safely replayable content.
	var blocks []schema.ContentBlock
	for _, b := range resp.Blocks {
		if b.Type == schema.BlockText || b.Type == schema.BlockImage {
			blocks = append(blocks, b)
		}
	}
	resp.Blocks = blocks
	resp.Native = nil
	return resp
}

func canContinueText(resp provider.Response) bool {
	switch strings.ToLower(resp.StopReason) {
	case "max_tokens", "max_output_tokens", "finish_reason_max_tokens", "length":
	default:
		return false
	}
	text := false
	for _, block := range resp.Blocks {
		switch block.Type {
		case schema.BlockText:
			text = text || strings.TrimSpace(block.Text) != ""
		case schema.BlockThinking, schema.BlockRedactedThinking:
		default:
			return false
		}
	}
	return text
}
