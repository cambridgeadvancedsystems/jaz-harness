package anthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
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
		"claude-mythos-preview",
		"us.anthropic.claude-opus-4-6-v1:0",
		"ap.anthropic.claude-sonnet-4-6-v1:0",
		"apac.anthropic.claude-opus-4-6-v1:0",
		"claude-sonnet-4-6@20260217",
	}
	for _, model := range adaptiveModels {
		caps := anthropicModelCapabilities(model, ModeDirect, DefaultAPIVersion)
		if !caps.adaptiveThinking {
			t.Fatalf("expected adaptiveThinking(%q) = true", model)
		}
	}

	legacyManualModels := []string{
		"claude-opus-4-5",
		"claude-sonnet-4-5",
		"claude-haiku-4-5",
		"claude-opus-4-1",
		"claude-opus-4-20250514",
		"claude-sonnet-4-20250514",
		"claude-3-7-sonnet-20250219",
		"us.anthropic.claude-sonnet-4-5-v1:0",
	}
	for _, model := range legacyManualModels {
		caps := anthropicModelCapabilities(model, ModeDirect, DefaultAPIVersion)
		if caps.adaptiveThinking || !caps.manualThinking {
			t.Fatalf("expected manual-only thinking for %q, got %+v", model, caps)
		}
	}

	nonThinkingModels := []string{
		"claude-3-5-sonnet-20241022",
		"claude-3-5-haiku-20241022",
		"claude-3-haiku-20240307",
		"claude-opus-4-6-99",
		"opaque-custom-model-id",
	}
	for _, model := range nonThinkingModels {
		caps := anthropicModelCapabilities(model, ModeDirect, DefaultAPIVersion)
		if caps.adaptiveThinking || caps.manualThinking {
			t.Fatalf("expected no automatic thinking for %q, got %+v", model, caps)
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

	t.Run("sampling_params_gated_by_model_and_api_version", func(t *testing.T) {
		wire46, _, err := client.buildRequestBody(provider.Request{
			Model:       "claude-opus-4-6",
			Temperature: &temp,
			Messages:    []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var p46 map[string]any
		_ = json.Unmarshal(wire46, &p46)
		if _, ok := p46["temperature"]; !ok {
			t.Fatalf("expected temperature on claude-opus-4-6 with thinking off: %#v", p46)
		}

		for _, mode := range []string{"", "required", "tool"} {
			var tc *schema.ToolChoice
			if mode != "" {
				tc = &schema.ToolChoice{Mode: mode, Name: "lookup"}
			}
			wire47, betas, err := client.buildRequestBody(provider.Request{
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
				t.Fatalf("unexpected interleaved beta: %v", betas)
			}
			var payload map[string]any
			_ = json.Unmarshal(wire47, &payload)
			if _, hasTemp := payload["temperature"]; hasTemp {
				t.Fatalf("claude-opus-4-7 must never send temperature (mode=%q): %#v", mode, payload)
			}
			if mode != "" {
				if _, hasThinking := payload["thinking"]; hasThinking {
					t.Fatalf("forced tool mode %q must disable thinking: %#v", mode, payload["thinking"])
				}
			}
		}

		futureClient := New(Config{APIVersion: "2026-10-21"})
		wireFuture, _, err := futureClient.buildRequestBody(provider.Request{
			Model:       "claude-opus-4-6",
			Temperature: &temp,
			Messages:    []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var pf map[string]any
		_ = json.Unmarshal(wireFuture, &pf)
		if _, hasTemp := pf["temperature"]; hasTemp {
			t.Fatalf("api version 2026-10-21 must omit temperature: %#v", pf)
		}
	})

	t.Run("claude_5_5_and_mythos_reject_forced_tool_choice_locally", func(t *testing.T) {
		for _, model := range []string{"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5", "claude-mythos-preview"} {
			for _, mode := range []string{"required", "tool"} {
				_, _, err := client.buildRequestBody(provider.Request{
					Model:      model,
					ToolChoice: &schema.ToolChoice{Mode: mode, Name: "lookup"},
					Tools:      []schema.ToolDef{{Name: "lookup"}},
					Messages:   []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
				})
				if err == nil || !strings.Contains(err.Error(), "forced tool_choice") {
					t.Fatalf("expected local error for %s with tool_choice=%s, got %v", model, mode, err)
				}
			}
		}
	})

	t.Run("legacy_clamps_to_model_cap_and_respects_explicit_caller_max_tokens", func(t *testing.T) {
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
		_ = json.Unmarshal(wire, &payload)
		thinking, ok := payload["thinking"].(map[string]any)
		if !ok || thinking["type"] != "enabled" || int(thinking["budget_tokens"].(float64)) != 16000 {
			t.Fatalf("legacy thinking = %#v", payload["thinking"])
		}
		if _, hasOC := payload["output_config"]; hasOC {
			t.Fatalf("legacy model must not send output_config: %#v", payload["output_config"])
		}

		// Explicit small caller MaxOutputTokens must NEVER be inflated; downshift or disable thinking instead.
		wireSmall, _, err := client.buildRequestBody(provider.Request{
			Model:           "claude-sonnet-4-5",
			ReasoningEffort: "high",
			MaxOutputTokens: 2048,
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var pSmall map[string]any
		_ = json.Unmarshal(wireSmall, &pSmall)
		if got := int(pSmall["max_tokens"].(float64)); got != 2048 {
			t.Fatalf("explicit MaxOutputTokens=2048 was inflated to %d", got)
		}
		if b := int(pSmall["thinking"].(map[string]any)["budget_tokens"].(float64)); b != 1024 {
			t.Fatalf("expected downshifted budget_tokens=1024, got %d", b)
		}

		wireTiny, tinyBetas, err := client.buildRequestBody(provider.Request{
			Model:           "claude-sonnet-4-5",
			ReasoningEffort: "high",
			MaxOutputTokens: 768,
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var pTiny map[string]any
		_ = json.Unmarshal(wireTiny, &pTiny)
		if got := int(pTiny["max_tokens"].(float64)); got != 768 {
			t.Fatalf("explicit MaxOutputTokens=768 was inflated to %d", got)
		}
		if _, hasThink := pTiny["thinking"]; hasThink || slices.Contains(tinyBetas, BetaInterleavedThink) {
			t.Fatalf("tiny MaxOutputTokens=768 must disable manual thinking: %#v / %v", pTiny["thinking"], tinyBetas)
		}

		// Opus 4.1 default cap is 32k: xhigh must not inflate max_tokens past 32000.
		wire41, _, err := client.buildRequestBody(provider.Request{
			Model:           "claude-opus-4-1",
			ReasoningEffort: "xhigh",
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var p41 map[string]any
		_ = json.Unmarshal(wire41, &p41)
		maxTok := int(p41["max_tokens"].(float64))
		bTok := int(p41["thinking"].(map[string]any)["budget_tokens"].(float64))
		if maxTok > 32_000 || bTok >= maxTok {
			t.Fatalf("opus-4-1 cap violated: max_tokens=%d budget_tokens=%d", maxTok, bTok)
		}

		// Bedrock Claude 3.7 omits interleaved-thinking beta.
		bedrockClient := New(Config{Mode: ModeBedrock})
		_, b37Betas, err := bedrockClient.buildRequestBody(provider.Request{
			Model:           "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
			ReasoningEffort: "medium",
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if slices.Contains(b37Betas, BetaInterleavedThink) {
			t.Fatalf("bedrock claude-3-7 must not send interleaved beta: %v", b37Betas)
		}

		// Claude 3 Haiku is capped at 4096 output tokens.
		wire3h, _, err := bedrockClient.buildRequestBody(provider.Request{
			Model:    "us.anthropic.claude-3-haiku-20240307-v1:0",
			Messages: []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		var p3h map[string]any
		_ = json.Unmarshal(wire3h, &p3h)
		if got := int(p3h["max_tokens"].(float64)); got != 4096 {
			t.Fatalf("claude-3-haiku max_tokens = %d, want 4096", got)
		}
	})

	t.Run("native_xhigh_on_4_7_plus_and_fallback_to_max_on_4_6", func(t *testing.T) {
		for _, tc := range []struct {
			model string
			want  string
		}{
			{"claude-opus-4-6", "max"},
			{"claude-sonnet-4-6", "max"},
			{"claude-opus-4-7", "xhigh"},
			{"claude-opus-4-8", "xhigh"},
			{"claude-opus-5-5", "xhigh"},
			{"claude-fable-5", "xhigh"},
			{"claude-mythos-preview", "xhigh"},
		} {
			wire, _, err := client.buildRequestBody(provider.Request{
				Model:           tc.model,
				ReasoningEffort: "xhigh",
				Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
			})
			if err != nil {
				t.Fatalf("%s: %v", tc.model, err)
			}
			var payload map[string]any
			_ = json.Unmarshal(wire, &payload)
			oc, _ := payload["output_config"].(map[string]any)
			if oc["effort"] != tc.want {
				t.Fatalf("%s xhigh output_config.effort = %v, want %q", tc.model, oc["effort"], tc.want)
			}
		}
	})

	t.Run("model_spec_caps_and_fallbacks", func(t *testing.T) {
		cases := []struct {
			provider string
			model    string
			want     int
		}{
			{"openai", "gpt-4.1", 32_768},
			{"openai", "gpt-4o", 16_384},
			{"anthropic", "claude-3-5-sonnet-20241022", 8_192},
			{"bedrock_anthropic", "us.anthropic.claude-3-haiku-20240307-v1:0", 4_096},
			{"bedrock_anthropic", "ap.anthropic.claude-sonnet-4-6-v1:0", 64_000},
			{"anthropic", "claude-sonnet-4-6", 128_000},
			{"anthropic", "claude-unknown-future-9", 16_384},
			{"openai", "gpt-unknown-future-9", 16_384},
			{"meta", "llama-unknown-future-9", 16_384},
			{"openaicompat", "custom-compat-model", 16_384},
		}
		for _, tc := range cases {
			spec := schema.LookupModel(tc.provider, tc.model)
			if spec.MaxOutputTokens != tc.want {
				t.Fatalf("LookupModel(%q, %q).MaxOutputTokens = %d, want %d", tc.provider, tc.model, spec.MaxOutputTokens, tc.want)
			}
		}
	})
}

func TestAnthropicAdaptiveThinkingHTTPDirectVertexBedrock(t *testing.T) {
	type capturedHTTP struct {
		path string
		beta string
		body string
	}

	t.Run("direct", func(t *testing.T) {
		ch := make(chan capturedHTTP, 1)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			ch <- capturedHTTP{path: r.URL.Path, beta: r.Header.Get("anthropic-beta"), body: string(raw)}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"ok\"}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n")
		}))
		defer srv.Close()

		c := New(Config{BaseURL: srv.URL, APIKey: "k", HTTPClient: srv.Client()})
		_, err := c.Stream(t.Context(), provider.Request{
			Model:           "claude-opus-4-6",
			ReasoningEffort: "xhigh",
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := <-ch
		if got.path != "/v1/messages" || strings.Contains(got.beta, BetaInterleavedThink) ||
			!strings.Contains(got.body, `"thinking":{"type":"adaptive"}`) ||
			!strings.Contains(got.body, `"output_config":{"effort":"max"}`) ||
			strings.Contains(got.body, `"budget_tokens"`) {
			t.Fatalf("direct adaptive request mismatch: %+v", got)
		}
	})

	t.Run("vertex", func(t *testing.T) {
		ch := make(chan capturedHTTP, 1)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			ch <- capturedHTTP{path: r.URL.Path, beta: r.Header.Get("anthropic-beta"), body: string(raw)}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"ok\"}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n")
		}))
		defer srv.Close()

		c := New(Config{
			Mode:           ModeVertex,
			BaseURL:        srv.URL,
			VertexProject:  "proj",
			VertexLocation: "us-east5",
			VertexToken:    func(context.Context) (string, error) { return "tok", nil },
			HTTPClient:     srv.Client(),
		})
		_, err := c.Stream(t.Context(), provider.Request{
			Model:           "claude-sonnet-4-6@20260217",
			ReasoningEffort: "high",
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := <-ch
		if !strings.Contains(got.path, ":streamRawPredict") || strings.Contains(got.beta, BetaInterleavedThink) ||
			!strings.Contains(got.body, `"thinking":{"type":"adaptive"}`) ||
			!strings.Contains(got.body, `"output_config":{"effort":"high"}`) {
			t.Fatalf("vertex adaptive request mismatch: %+v", got)
		}
	})

	t.Run("bedrock_sonnet_4_6_caps_at_64k", func(t *testing.T) {
		ch := make(chan capturedHTTP, 1)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			ch <- capturedHTTP{path: r.URL.Path, body: string(raw)}
			w.WriteHeader(http.StatusBadRequest)
		}))
		defer srv.Close()

		c := New(Config{
			Mode:       ModeBedrock,
			BaseURL:    srv.URL,
			AWS:        auth.AWSCredentials{AccessKeyID: "AK", SecretAccessKey: "SK", Region: "us-east-1"},
			HTTPClient: srv.Client(),
		})
		_, _ = c.Stream(t.Context(), provider.Request{
			Model:           "ap.anthropic.claude-sonnet-4-6-v1:0",
			ReasoningEffort: "medium",
			MaxOutputTokens: 128_000,
			Messages:        []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		}, nil)
		got := <-ch
		if !strings.Contains(got.path, "/invoke-with-response-stream") ||
			!strings.Contains(got.body, `"max_tokens":64000`) ||
			!strings.Contains(got.body, `"thinking":{"type":"adaptive"}`) ||
			!strings.Contains(got.body, `"output_config":{"effort":"medium"}`) ||
			strings.Contains(got.body, BetaInterleavedThink) {
			t.Fatalf("bedrock adaptive request mismatch: %+v", got)
		}
	})
}
