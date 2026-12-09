package anthropic

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestAdaptiveThinkingAndOutputConfigEffort(t *testing.T) {
	client := New(Config{})
	temp := 0.4

	adaptiveModels := []string{
		"claude-opus-4-6",
		"claude-sonnet-4-6",
		"claude-opus-4-7",
		"claude-opus-4-8",
		"claude-opus-5",
		"claude-opus-5-5",
		"claude-sonnet-5-5",
		"claude-fable-5",
		"us.anthropic.claude-opus-4-6-v1:0",
		"claude-sonnet-4-6@20260217",
	}
	for _, model := range adaptiveModels {
		if !supportsAdaptiveThinking(model) {
			t.Fatalf("expected supportsAdaptiveThinking(%q) = true", model)
		}
	}

	legacyModels := []string{
		"claude-opus-4-5",
		"claude-sonnet-4-5",
		"claude-haiku-4-5",
		"claude-opus-4-1",
		"claude-opus-4-20250514",
		"claude-3-7-sonnet-20250219",
		"claude-3-5-sonnet-20241022",
		"us.anthropic.claude-sonnet-4-5-v1:0",
	}
	for _, model := range legacyModels {
		if supportsAdaptiveThinking(model) {
			t.Fatalf("expected supportsAdaptiveThinking(%q) = false", model)
		}
	}

	effortCases := []struct {
		input string
		want  string
	}{
		{"low", "low"},
		{"medium", "medium"},
		{"high", "high"},
		{"xhigh", "max"},
		{"max", "max"},
	}
	for _, tc := range effortCases {
		t.Run("adaptive_"+tc.input, func(t *testing.T) {
			wire, betas, err := client.buildRequestBody(provider.Request{
				Model:           "claude-opus-4-6",
				ReasoningEffort: tc.input,
				Temperature:     &temp,
				Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if slices.Contains(betas, BetaInterleavedThink) {
				t.Fatalf("adaptive thinking must not send %s beta: %v", BetaInterleavedThink, betas)
			}
			var payload map[string]any
			if err := json.Unmarshal(wire, &payload); err != nil {
				t.Fatal(err)
			}
			if got := int(payload["max_tokens"].(float64)); got != 65536 {
				t.Fatalf("default max_tokens = %d, want 65536", got)
			}
			thinking, ok := payload["thinking"].(map[string]any)
			if !ok || thinking["type"] != "adaptive" {
				t.Fatalf("thinking = %#v, want type=adaptive", payload["thinking"])
			}
			if _, hasBudget := thinking["budget_tokens"]; hasBudget {
				t.Fatalf("adaptive thinking must not include budget_tokens: %#v", thinking)
			}
			oc, ok := payload["output_config"].(map[string]any)
			if !ok || oc["effort"] != tc.want {
				t.Fatalf("output_config = %#v, want effort=%q", payload["output_config"], tc.want)
			}
			if _, hasTemp := payload["temperature"]; hasTemp {
				t.Fatalf("temperature must be omitted when thinking is enabled: %#v", payload)
			}
		})
	}

	t.Run("adaptive_forced_tool_disables_thinking", func(t *testing.T) {
		for _, mode := range []string{"required", "tool"} {
			tc := &schema.ToolChoice{Mode: mode, Name: "lookup"}
			wire, betas, err := client.buildRequestBody(provider.Request{
				Model:           "claude-opus-4-7",
				ReasoningEffort: "high",
				Temperature:     &temp,
				ToolChoice:      tc,
				Tools:           []schema.ToolDef{{Name: "lookup"}},
				Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if slices.Contains(betas, BetaInterleavedThink) {
				t.Fatalf("unexpected interleaved beta on forced tool: %v", betas)
			}
			var payload map[string]any
			if err := json.Unmarshal(wire, &payload); err != nil {
				t.Fatal(err)
			}
			if _, hasThinking := payload["thinking"]; hasThinking {
				t.Fatalf("forced tool mode %q must disable thinking: %#v", mode, payload["thinking"])
			}
			if _, hasTemp := payload["temperature"]; !hasTemp {
				t.Fatalf("temperature should be allowed when thinking is disabled")
			}
		}
	})

	t.Run("legacy_keeps_budget_tokens_and_interleaved_beta", func(t *testing.T) {
		wire, betas, err := client.buildRequestBody(provider.Request{
			Model:           "claude-sonnet-4-5",
			ReasoningEffort: "high",
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Contains(betas, BetaInterleavedThink) {
			t.Fatalf("legacy thinking must include %s beta: %v", BetaInterleavedThink, betas)
		}
		var payload map[string]any
		if err := json.Unmarshal(wire, &payload); err != nil {
			t.Fatal(err)
		}
		thinking, ok := payload["thinking"].(map[string]any)
		if !ok || thinking["type"] != "enabled" || int(thinking["budget_tokens"].(float64)) != 16000 {
			t.Fatalf("legacy thinking = %#v", payload["thinking"])
		}
		if _, hasOC := payload["output_config"]; hasOC {
			t.Fatalf("legacy model must not send output_config: %#v", payload["output_config"])
		}
	})

	t.Run("unknown_model_fallback_max_output_tokens", func(t *testing.T) {
		for _, pair := range [][2]string{
			{"anthropic", "claude-unknown-future-9"},
			{"openai", "gpt-unknown-future-9"},
			{"meta", "llama-unknown-future-9"},
		} {
			spec := schema.LookupModel(pair[0], pair[1])
			if spec.MaxOutputTokens != 65_536 {
				t.Fatalf("LookupModel(%q, %q).MaxOutputTokens = %d, want 65536", pair[0], pair[1], spec.MaxOutputTokens)
			}
		}
	})
}
