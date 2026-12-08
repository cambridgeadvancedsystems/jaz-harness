package harness

import (
	"context"
	"fmt"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func (e *Engine) latestCompaction(ctx context.Context, threadID string) (*schema.CompactionCheckpoint, error) {
	cp, found, err := e.store.LatestCompaction(ctx, threadID)
	if err != nil {
		return nil, fmt.Errorf("read latest compaction checkpoint: %w", err)
	}
	if !found {
		return nil, nil
	}
	return &cp, nil
}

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
	latest, err := e.latestCompaction(ctx, threadID)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, nil, err
	}
	msgs, err := e.store.ListMessages(ctx, threadID, 0)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, nil, err
	}
	scope := historyScope(threadID, authorizationScope)
	msgs, excluded := authorizedHistory(msgs, scope)
	active := compact.ApplyCheckpoint(authorizedCheckpoint(latest, scope, excluded), msgs, p.WireFormat())
	policy := e.stablePolicy()
	tokensBefore := compact.EstimateTokens(policy.Instructions, active)
	diagnostics.TurnEpoch = th.TurnEpoch
	meter := turnMeter{engine: e, thread: th, spec: schema.LookupModel(th.Provider, th.Model), diagnostics: diagnostics}
	cp, did, err := e.compactor.CompactRequest(ctx, p, provider.CompactRequest{
		Model: th.Model, Policy: policy, Messages: active, CacheKey: threadID,
		AuthorizationScope: authorizationScope, Diagnostics: meter.next("remote_compaction"),
	}, tokensBefore, meter.compactionObserver(ctx))
	if err != nil || !did {
		return cp, did, meter.requests, err
	}
	cp.HistoryScope = scope
	saved, err := e.store.SaveCompaction(ctx, cp)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, meter.requests, err
	}
	e.publishEvent(ctx, threadID, th.TurnEpoch, schema.EventCompacted, map[string]any{
		"compaction_id": saved.ID, "replaces_up_to_seq": saved.ReplacesUpToSeq,
		"tokens_before": saved.TokensBefore, "tokens_after": saved.TokensAfter,
	})
	return saved, true, meter.requests, nil
}
