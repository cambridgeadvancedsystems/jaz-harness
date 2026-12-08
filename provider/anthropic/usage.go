package anthropic

import "github.com/cambridgeadvancedsystems/jaz-harness/schema"

type anthropicCounters struct {
	Input  *int64 `json:"input_tokens"`
	Write  *int64 `json:"cache_creation_input_tokens"`
	Read   *int64 `json:"cache_read_input_tokens"`
	Output *int64 `json:"output_tokens"`
	Tiers  *struct {
		FiveMinutes *int64 `json:"ephemeral_5m_input_tokens"`
		OneHour     *int64 `json:"ephemeral_1h_input_tokens"`
	} `json:"cache_creation"`
}

type anthropicUsagePayload struct {
	anthropicCounters
	Iterations []anthropicCounters `json:"iterations"`
}

type anthropicUsage struct {
	counts     schema.Usage
	uncached   int64
	iterations []anthropicCounters
}

func (a *anthropicUsage) apply(u *anthropicUsagePayload) {
	if u == nil {
		return
	}
	a.applyCounters(u.anthropicCounters)
	if u.Iterations != nil {
		a.iterations = u.Iterations
	}
}

func (a *anthropicUsage) applyCounters(c anthropicCounters) {
	u := &a.counts
	u.SetReported(schema.UsageInput, &a.uncached, c.Input)
	u.SetReported(schema.UsageCacheRead, &u.CachedInputTokens, c.Read)
	u.SetReported(schema.UsageCacheWrite, &u.CacheCreationTokens, c.Write)
	u.SetReported(schema.UsageOutput, &u.OutputTokens, c.Output)
	if c.Tiers != nil {
		u.SetReported(schema.UsageCacheWrite5m, &u.CacheCreation5mTokens, c.Tiers.FiveMinutes)
		u.SetReported(schema.UsageCacheWrite1h, &u.CacheCreation1hTokens, c.Tiers.OneHour)
	}
}

func (a *anthropicUsage) result() schema.Usage {
	if len(a.iterations) == 0 {
		return a.totals()
	}
	var total schema.Usage
	for _, iteration := range a.iterations {
		var part anthropicUsage
		part.applyCounters(iteration)
		total.Add(part.totals())
	}
	return total
}

func (a *anthropicUsage) totals() schema.Usage {
	u := a.counts
	if u.Reported&schema.UsageCacheWrite == 0 {
		u.CacheCreationTokens = u.CacheCreation5mTokens + u.CacheCreation1hTokens
	}
	u.CacheCreation1hTokens = min(u.CacheCreation1hTokens, u.CacheCreationTokens)
	u.CacheCreation5mTokens = min(u.CacheCreation5mTokens, u.CacheCreationTokens-u.CacheCreation1hTokens)
	u.InputTokens = a.uncached + u.CachedInputTokens + u.CacheCreationTokens
	u.TotalTokens = u.InputTokens + u.OutputTokens
	return u
}

func (a *anthropicUsage) contextInputTokens() int64 {
	if n := len(a.iterations); n > 0 {
		var last anthropicUsage
		last.applyCounters(a.iterations[n-1])
		return last.totals().InputTokens
	}
	return a.totals().InputTokens
}
