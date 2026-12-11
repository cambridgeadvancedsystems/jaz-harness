package harness

import (
	"context"
	"fmt"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// CompactThread runs an explicit provider-aware compaction checkpoint.
func (e *Engine) CompactThread(ctx context.Context, threadID string) (schema.CompactionCheckpoint, bool, error) {
	cp, did, _, err := e.CompactThreadMeasured(ctx, threadID, "", provider.Diagnostics{})
	return cp, did, err
}

// CompactThreadMeasured also returns individual provider requests if the
// compaction fails, falls back to a summary, or cannot commit its checkpoint.
func (e *Engine) CompactThreadMeasured(ctx context.Context, threadID, authorizationScope string, diagnostics provider.Diagnostics) (schema.CompactionCheckpoint, bool, []provider.RequestUsage, error) {
	ctx, cancel := context.WithCancel(ctx)
	release, err := e.claimThread(threadID, &activeRun{cancel: cancel, closed: true})
	if err != nil {
		cancel()
		return schema.CompactionCheckpoint{}, false, nil, err
	}
	defer release()
	defer cancel()

	th, err := e.store.GetThread(ctx, threadID)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, nil, err
	}
	p, ok := e.providers.Get(th.Provider)
	if !ok {
		return schema.CompactionCheckpoint{}, false, nil, fmt.Errorf("provider %q not registered", th.Provider)
	}
	journal, err := e.openJournal(ctx, th, p.WireFormat(), authorizationScope)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, nil, err
	}
	active := journal.visible()

	policy := threadPolicy(e.stablePolicy(), th.SystemPrompt, authorizationScope)
	tokensBefore := compact.EstimateTokens(policy.Instructions, active)
	diagnostics.TurnEpoch = th.TurnEpoch
	meter := turnMeter{engine: e, thread: th, spec: schema.LookupModel(th.Provider, th.Model), diagnostics: diagnostics}
	cp, did, err := meter.compact(ctx, p, provider.CompactRequest{
		Model: th.Model, Policy: policy, Messages: active, CacheKey: threadID,
		AuthorizationScope: authorizationScope,
	}, tokensBefore, journal.compactedThrough())
	if err != nil || !did {
		return cp, did, meter.requests, err
	}
	saved, err := journal.commit(ctx, cp)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, meter.requests, err
	}
	e.publishEvent(ctx, threadID, th.TurnEpoch, schema.EventCompacted, map[string]any{
		"compaction_id": saved.ID, "replaces_up_to_seq": saved.ReplacesUpToSeq,
		"tokens_before": saved.TokensBefore, "tokens_after": saved.TokensAfter,
	})
	return saved, true, meter.requests, nil
}

func (m *turnMeter) compact(ctx context.Context, p provider.Provider, req provider.CompactRequest, tokensBefore, coveredThrough int64) (schema.CompactionCheckpoint, bool, error) {
	req.Diagnostics = m.diagnostics
	req.Diagnostics.Kind = "remote_compaction"
	req.Diagnostics.Sequence++
	return m.engine.compactor.CompactAfter(ctx, p, req, tokensBefore, coveredThrough, func(requests []provider.RequestUsage, usage schema.Usage) {
		m.diagnostics.Sequence++
		m.record(ctx, requests, usage)
	})
}
