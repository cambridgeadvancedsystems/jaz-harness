package anthropic

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestAnthropicCapabilitiesAndOutputCaps(t *testing.T) {
	client := New(Config{})
	for _, tc := range []struct {
		model, effort, thinking string
		limit, expected         int
		search, budget          bool
	}{
		{"claude-opus-5-5", "xhigh", "adaptive", 500000, 128000, true, true},
		{"claude-sonnet-4-6", "high", "adaptive", 4096, 4096, true, false},
		{"claude-opus-4-1", "high", "enabled", 2048, 2048, false, false},
		{"claude-sonnet-4-5", "high", "", 512, 512, true, false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			body, betas, err := client.buildRequestBody(provider.Request{
				Model: tc.model, ReasoningEffort: tc.effort, MaxOutputTokens: tc.limit, TaskBudgetTokens: 50000, NativeToolSearch: true,
				Tools: []schema.ToolDef{{Name: "lookup", DeferLoading: true}, {Name: "call_tool", AlwaysLoad: true}},
			})
			if err != nil {
				t.Fatal(err)
			}
			var got struct {
				Max      int `json:"max_tokens"`
				Thinking struct {
					Type   string
					Budget int `json:"budget_tokens"`
				}
				Output struct {
					Effort string
					Task   json.RawMessage `json:"task_budget"`
				} `json:"output_config"`
			}
			if err := json.Unmarshal(body, &got); err != nil {
				t.Fatal(err)
			}
			if got.Max != tc.expected || got.Thinking.Type != tc.thinking || got.Thinking.Budget >= got.Max ||
				(got.Output.Task != nil) != tc.budget || slices.Contains(betas, "task-budgets-2026-03-13") != tc.budget ||
				slices.Contains(betas, BetaInterleavedThink) != (tc.thinking == "enabled") ||
				strings.Contains(string(body), "tool_search_tool_bm25") != tc.search ||
				(tc.thinking == "adaptive" && (got.Output.Effort != tc.effort || got.Thinking.Budget != 0)) {
				t.Fatalf("unexpected request %s, betas %v", body, betas)
			}
		})
	}
}

func TestNullNativeCompactionCannotShadowCanonicalSummary(t *testing.T) {
	raw := json.RawMessage(`{"type":"compaction","content":null}`)
	messages := buildAnthropicMessages([]schema.Message{{
		Role:   schema.RoleAssistant,
		Blocks: []schema.ContentBlock{{Type: schema.BlockCompaction, ProviderOpaque: raw, Text: "readable summary"}},
		Native: &schema.NativeEnvelope{WireFormat: WireFormat, RawItems: []json.RawMessage{raw}},
	}}, WireFormat)
	if len(messages) != 1 || messages[0].Role != "user" || messages[0].Content[0]["text"] != "readable summary" {
		t.Fatalf("invalid replay: %+v", messages)
	}
}
