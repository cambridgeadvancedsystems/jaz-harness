package harness

import (
	"context"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

type turnMeter struct {
	engine      *Engine
	thread      schema.Thread
	spec        schema.ModelSpec
	diagnostics provider.Diagnostics
	total       schema.Usage
	requests    []provider.RequestUsage
}

func (m *turnMeter) next(kind string) provider.Diagnostics {
	m.diagnostics.Sequence++
	m.diagnostics.Kind = kind
	return m.diagnostics
}

func (m *turnMeter) compactionObserver(ctx context.Context) func([]provider.RequestUsage, schema.Usage) {
	sequence := m.diagnostics.Sequence - 1
	return func(requests []provider.RequestUsage, fallback schema.Usage) {
		sequence++
		m.diagnostics.Sequence = max(m.diagnostics.Sequence, sequence)
		m.record(ctx, requests, fallback)
	}
}

func (m *turnMeter) record(ctx context.Context, requests []provider.RequestUsage, fallback schema.Usage) schema.Usage {
	if len(requests) == 0 {
		if fallback == (schema.Usage{}) {
			return fallback
		}
		return m.recordUsage(ctx, fallback)
	}
	var total schema.Usage
	for _, attempt := range requests {
		attempt.Usage = m.recordUsage(ctx, attempt.Usage)
		m.requests = append(m.requests, attempt)
		total.Add(attempt.Usage)
	}
	return total
}

func (m *turnMeter) recordUsage(ctx context.Context, usage schema.Usage) schema.Usage {
	if usage == (schema.Usage{}) {
		return usage
	}
	if usage.CostUSD == 0 {
		usage.CostUSD = m.spec.EstimateCostUSD(usage)
	}
	m.total.Add(usage)
	saveCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	_ = m.engine.publishEvent(saveCtx, m.thread.ID, m.thread.TurnEpoch, schema.EventUsageUpdated, map[string]any{
		"input_tokens": usage.InputTokens, "cached_input_tokens": usage.CachedInputTokens,
		"cache_creation_tokens": usage.CacheCreationTokens, "cache_creation_5m_tokens": usage.CacheCreation5mTokens,
		"cache_creation_1h_tokens": usage.CacheCreation1hTokens, "output_tokens": usage.OutputTokens,
		"reasoning_tokens": usage.ReasoningTokens, "total_tokens": usage.TotalTokens,
		"reported": usage.Reported, "cost_usd": usage.CostUSD,
	})
	return usage
}
