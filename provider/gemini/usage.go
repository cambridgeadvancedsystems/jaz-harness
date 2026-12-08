package gemini

import "github.com/cambridgeadvancedsystems/jaz-harness/schema"

type geminiUsageInput struct {
	prompt int64
	tools  int64
}

func (i *geminiUsageInput) apply(u *schema.Usage, prompt, tools, cached, output, thoughts, total *int64) {
	u.SetReported(schema.UsageInput, &i.prompt, prompt)
	u.SetReported(schema.UsageInput, &i.tools, tools)
	u.InputTokens = i.prompt + i.tools
	u.SetReported(schema.UsageCacheRead, &u.CachedInputTokens, cached)
	u.SetReported(schema.UsageOutput, &u.OutputTokens, output)
	u.SetReported(schema.UsageReasoning, &u.ReasoningTokens, thoughts)
	u.SetReported(schema.UsageTotal, &u.TotalTokens, total)
	if u.Reported&schema.UsageTotal == 0 {
		u.TotalTokens = u.InputTokens + u.OutputTokens + u.ReasoningTokens
	}
}
