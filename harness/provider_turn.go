package harness

import (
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

func (e *Engine) persistServerCompaction(ctx context.Context, th schema.Thread, epoch int64, wireFormat, scope string, prevSeq int64, resp provider.Response, visibleBefore []schema.Message) ([]schema.ContentBlock, *schema.NativeEnvelope, bool, error) {
	var compacted, remaining []schema.ContentBlock
	for _, block := range resp.Blocks {
		if block.Type == schema.BlockCompaction {
			compacted = append(compacted, block)
		} else {
			remaining = append(remaining, block)
		}
	}
	if len(compacted) == 0 {
		return resp.Blocks, resp.Native, false, nil
	}

	var opaque []json.RawMessage
	var summaries []string
	for _, block := range compacted {
		if summary := strings.TrimSpace(block.Text); summary != "" {
			summaries = append(summaries, summary)
		}
		if len(block.ProviderOpaque) > 0 {
			opaque = append(opaque, block.ProviderOpaque)
		}
	}
	summary := strings.Join(summaries, "\n\n")
	if summary == "" {
		summary = compact.BuildFallbackSummary(visibleBefore)
	}
	checkpoint := schema.CompactionCheckpoint{
		ThreadID:        th.ID,
		HistoryScope:    scope,
		ReplacesUpToSeq: prevSeq,
		Provider:        th.Provider,
		WireFormat:      wireFormat,
		SummaryText:     summary,
		OpaqueItems:     opaque,
		TokensBefore:    resp.Usage.InputTokens,
	}
	if resp.Native != nil {
		checkpoint.ReplayScope = resp.Native.ReplayScope
	}
	if len(opaque) > 0 {
		checkpoint.OpaqueItem = opaque[0]
	}
	saved, err := e.store.SaveCompaction(ctx, checkpoint)
	if err != nil {
		return nil, nil, false, fmt.Errorf("save provider compaction checkpoint: %w", err)
	}
	e.publishEvent(ctx, th.ID, epoch, schema.EventCompacted, map[string]any{
		"compaction_id":      saved.ID,
		"replaces_up_to_seq": saved.ReplacesUpToSeq,
		"provider_native":    true,
	})

	var trimmedNative *schema.NativeEnvelope
	if resp.Native != nil {
		var keptRaw []json.RawMessage
		for _, raw := range resp.Native.RawItems {
			var meta struct {
				Type string `json:"type"`
			}
			if json.Unmarshal(raw, &meta) == nil && meta.Type == "compaction" {
				continue
			}
			keptRaw = append(keptRaw, raw)
		}
		if len(keptRaw) > 0 {
			cp := *resp.Native
			cp.RawItems = keptRaw
			trimmedNative = &cp
		}
	}
	return remaining, trimmedNative, true, nil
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
