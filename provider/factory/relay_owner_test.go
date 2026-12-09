package factory_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/anthropic"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/factory"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestRelayOwnerScopeHelper(t *testing.T) {
	a, okA := provider.RelayOwnerScope(true, "org:o1:profile:p1", map[string]string{
		"X-Jaz-LLM-Token": "jwt-1",
		"Authorization":   "Bearer secret-1",
		"x-api-key":       "k1",
		"X-Route-Tier":    "prod",
	})
	b, okB := provider.RelayOwnerScope(true, " org:o1:profile:p1 ", map[string]string{
		"x-jaz-llm-token":     "jwt-2",
		"Proxy-Authorization": "Bearer secret-2",
		"X-Goog-Api-Key":      "g2",
		"X-Route-Tier":        "prod",
	})
	if !okA || !okB || a == "" || a != b {
		t.Fatalf("rotating auth headers must not alter RelayOwnerScope: a=%q (%v) b=%q (%v)", a, okA, b, okB)
	}

	c1, _ := provider.RelayOwnerScope(true, "org:o1:profile:p1", nil)
	c2, _ := provider.RelayOwnerScope(true, "org:o1:profile:p1", map[string]string{"X-Jaz-LLM-Token": "jwt-3"})
	if c1 != c2 {
		t.Fatalf("auth-only ExtraHeaders diverged from nil ExtraHeaders: %q vs %q", c1, c2)
	}

	diffHeader, _ := provider.RelayOwnerScope(true, "org:o1:profile:p1", map[string]string{"X-Route-Tier": "staging"})
	diffOwner, _ := provider.RelayOwnerScope(true, "org:o1:user:u2:profile:p1", map[string]string{"X-Route-Tier": "prod"})
	if diffHeader == a || diffOwner == a {
		t.Fatalf("expected distinct scope for different header/owner: a=%q diffHeader=%q diffOwner=%q", a, diffHeader, diffOwner)
	}

	if _, ok := provider.RelayOwnerScope(false, "org:o1:profile:p1", nil); ok {
		t.Fatal("RelayOwnerScope must be inactive when RelayMode is false")
	}
	if _, ok := provider.RelayOwnerScope(true, "   ", nil); ok {
		t.Fatal("RelayOwnerScope must be inactive when RelayOwner is blank")
	}
}

func TestRelayOwnerPreservesNativeReplayAcrossRotatingTokensAndIsolatesOwners(t *testing.T) {
	t.Run("vertex_gemini", func(t *testing.T) {
		bodies := make(chan string, 4)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			bodies <- string(raw)
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Signed reply\",\"thoughtSignature\":\"GEM_TEXT_SIG_1\"}]},\"finishReason\":\"STOP\"}]}\n\n")
		}))
		defer srv.Close()

		makeClient := func(apiKey, owner string) provider.Provider {
			p, err := factory.New(factory.ProfileConfig{
				Provider:   "vertex",
				BaseURL:    srv.URL,
				APIKey:     apiKey,
				RelayMode:  true,
				RelayOwner: owner,
				HTTPClient: srv.Client(),
			})
			if err != nil {
				t.Fatal(err)
			}
			return p
		}

		req := provider.Request{
			ThreadID: "thr_gem",
			Model:    "gemini-2.5-pro",
			Messages: []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		}
		res1, err := makeClient("jwt-turn-1", "org:o1:profile:p1").Stream(t.Context(), req, nil)
		if err != nil || res1.Native == nil || res1.Native.ReplayScope == "" {
			t.Fatalf("turn 1 = %+v, %v", res1, err)
		}

		req2 := req
		req2.Messages = append(req2.Messages,
			schema.Message{Role: schema.RoleAssistant, Blocks: res1.Blocks, Native: res1.Native},
			schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "next"}}},
		)

		res2, err := makeClient("jwt-turn-2", "org:o1:profile:p1").Stream(t.Context(), req2, nil)
		if err != nil || res2.Native.ReplayScope != res1.Native.ReplayScope {
			t.Fatalf("rotated JWT with same RelayOwner changed ReplayScope: %q vs %q (%v)", res2.Native.ReplayScope, res1.Native.ReplayScope, err)
		}
		res3, err := makeClient("jwt-turn-3", "org:o1:user:u2:profile:p1").Stream(t.Context(), req2, nil)
		if err != nil || res3.Native.ReplayScope == res1.Native.ReplayScope {
			t.Fatalf("different RelayOwner must change ReplayScope: %q vs %q (%v)", res3.Native.ReplayScope, res1.Native.ReplayScope, err)
		}
		res4, err := makeClient("jwt-turn-4", "").Stream(t.Context(), req2, nil)
		if err != nil || res4.Native.ReplayScope == res1.Native.ReplayScope {
			t.Fatalf("empty RelayOwner should not match RelayOwner scope: %q (%v)", res4.Native.ReplayScope, err)
		}
		srv.Close()

		<-bodies // turn 1
		bodySameOwner := <-bodies
		bodyDiffOwner := <-bodies
		bodyLegacy := <-bodies
		if !strings.Contains(bodySameOwner, "GEM_TEXT_SIG_1") {
			t.Fatalf("same RelayOwner + rotated JWT dropped thoughtSignature: %s", bodySameOwner)
		}
		if strings.Contains(bodyDiffOwner, "GEM_TEXT_SIG_1") || !strings.Contains(bodyDiffOwner, "Signed reply") {
			t.Fatalf("different RelayOwner must strip thoughtSignature while keeping canonical text: %s", bodyDiffOwner)
		}
		if strings.Contains(bodyLegacy, "GEM_TEXT_SIG_1") {
			t.Fatalf("empty RelayOwner must strip thoughtSignature across rotated token: %s", bodyLegacy)
		}
	})

	t.Run("anthropic_direct_and_bedrock_x_jaz_llm_token", func(t *testing.T) {
		bodies := make(chan string, 6)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			bodies <- string(raw)
			if strings.Contains(r.URL.Path, "/invoke-with-response-stream") {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"usage\":{\"input_tokens\":10}}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"plan\"}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"ANTH_SIG_1\"}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"answer\"}}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n")
			fmt.Fprint(w, "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n")
		}))
		defer srv.Close()

		req := provider.Request{
			ThreadID: "thr_anth",
			Model:    "claude-sonnet-4-6",
			Messages: []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
		}
		p1, err := factory.New(factory.ProfileConfig{
			Provider: "anthropic", BaseURL: srv.URL, APIKey: "jwt-1", BearerAuth: true, RelayMode: true,
			RelayOwner: "org:o1:profile:anth", HTTPClient: srv.Client(),
		})
		if err != nil {
			t.Fatal(err)
		}
		res1, err := p1.Stream(t.Context(), req, nil)
		if err != nil || res1.Native == nil {
			t.Fatalf("anthropic turn 1 = %+v, %v", res1, err)
		}
		req2 := req
		req2.Messages = append(req2.Messages,
			schema.Message{Role: schema.RoleAssistant, Blocks: res1.Blocks, Native: res1.Native},
			schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "follow-up"}}},
		)
		p2, _ := factory.New(factory.ProfileConfig{
			Provider: "anthropic", BaseURL: srv.URL, APIKey: "jwt-2", BearerAuth: true, RelayMode: true,
			RelayOwner: "org:o1:profile:anth", HTTPClient: srv.Client(),
		})
		res2, err := p2.Stream(t.Context(), req2, nil)
		if err != nil || res2.Native.ReplayScope != res1.Native.ReplayScope {
			t.Fatalf("anthropic rotated JWT changed ReplayScope: %q vs %q (%v)", res2.Native.ReplayScope, res1.Native.ReplayScope, err)
		}
		p3, _ := factory.New(factory.ProfileConfig{
			Provider: "anthropic", BaseURL: srv.URL, APIKey: "jwt-3", BearerAuth: true, RelayMode: true,
			RelayOwner: "org:o1:user:u2:profile:anth", HTTPClient: srv.Client(),
		})
		if _, err := p3.Stream(t.Context(), req2, nil); err != nil {
			t.Fatal(err)
		}

		// Bedrock Anthropic uses X-Jaz-LLM-Token in ExtraHeaders and BedrockAPIVersion in route hashing:
		// verify same owner replays signed thinking across rotating tokens while a different owner strips it.
		bedOwner, _ := provider.RelayOwnerScope(true, "org:o1:profile:bed", map[string]string{"X-Jaz-LLM-Token": "bed-jwt-1"}, "")
		bedRoute := provider.ReplayScope(srv.URL+"/model/claude-sonnet-4-6/invoke-with-response-stream", string(anthropic.ModeBedrock), anthropic.BedrockAPIVersion)
		bedScope := req.ReplayScope("bedrock_anthropic", anthropic.WireFormat, bedRoute, bedOwner)
		bedReq := provider.Request{
			ThreadID: "thr_anth",
			Model:    "claude-sonnet-4-6",
			Messages: []schema.Message{
				{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}},
				{
					Role: schema.RoleAssistant,
					Blocks: []schema.ContentBlock{
						{Type: schema.BlockThinking, Thinking: "plan", Signature: "BED_SIG_1"},
						{Type: schema.BlockText, Text: "bed answer"},
					},
					Native: &schema.NativeEnvelope{
						Provider:    "bedrock_anthropic",
						WireFormat:  anthropic.WireFormat,
						ReplayScope: bedScope,
						RawItems: []json.RawMessage{
							json.RawMessage(`{"type":"thinking","thinking":"plan","signature":"BED_SIG_1"}`),
							json.RawMessage(`{"type":"text","text":"bed answer"}`),
						},
					},
				},
				{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "next"}}},
			},
		}
		b1, _ := factory.New(factory.ProfileConfig{
			Provider: "bedrock_anthropic", BaseURL: srv.URL, RelayMode: true, RelayOwner: "org:o1:profile:bed",
			ExtraHeaders: map[string]string{"X-Jaz-LLM-Token": "bed-jwt-1"}, HTTPClient: srv.Client(),
		})
		b2, _ := factory.New(factory.ProfileConfig{
			Provider: "bedrock_anthropic", BaseURL: srv.URL, RelayMode: true, RelayOwner: "org:o1:profile:bed",
			ExtraHeaders: map[string]string{"X-Jaz-LLM-Token": "bed-jwt-2"}, HTTPClient: srv.Client(),
		})
		b3, _ := factory.New(factory.ProfileConfig{
			Provider: "bedrock_anthropic", BaseURL: srv.URL, RelayMode: true, RelayOwner: "org:o2:profile:bed",
			ExtraHeaders: map[string]string{"X-Jaz-LLM-Token": "bed-jwt-3"}, HTTPClient: srv.Client(),
		})
		for idx, bc := range []provider.Provider{b1, b2, b3} {
			if _, err := bc.Stream(t.Context(), bedReq, nil); err == nil {
				t.Fatalf("expected mock HTTP 400 error for bedrock client %d", idx+1)
			}
		}
		srv.Close()
		close(bodies)
		var gotBodies []string
		for b := range bodies {
			gotBodies = append(gotBodies, b)
		}
		if len(gotBodies) != 6 {
			t.Fatalf("expected 6 captured Anthropic/Bedrock requests, got %d", len(gotBodies))
		}
		directSame, directDiff := gotBodies[1], gotBodies[2]
		bedBody1, bedBody2, bedBody3 := gotBodies[3], gotBodies[4], gotBodies[5]
		if !strings.Contains(directSame, "ANTH_SIG_1") {
			t.Fatalf("same RelayOwner dropped Anthropic thinking signature: %s", directSame)
		}
		if strings.Contains(directDiff, "ANTH_SIG_1") {
			t.Fatalf("different RelayOwner must strip Anthropic thinking signature: %s", directDiff)
		}
		if !strings.Contains(bedBody1, "BED_SIG_1") || !strings.Contains(bedBody2, "BED_SIG_1") {
			t.Fatalf("bedrock_anthropic rotated X-Jaz-LLM-Token dropped BED_SIG_1: b1=%s b2=%s", bedBody1, bedBody2)
		}
		if strings.Contains(bedBody3, "BED_SIG_1") {
			t.Fatalf("bedrock_anthropic different RelayOwner must strip BED_SIG_1: %s", bedBody3)
		}
	})

	t.Run("openai_codex_relay_grok_and_openaicompat", func(t *testing.T) {
		for _, tc := range []struct {
			kind   string
			model  string
			extra  bool
			compat bool
		}{
			{"openai", "gpt-5.4", false, false},
			{"codex_oauth", "gpt-5.4", false, false},
			{"grok", "grok-4", false, false},
			{"openrouter", "openai/gpt-4o", false, true},
			{"bedrock_openai", "openai.gpt-oss-120b-1:0", true, true},
		} {
			t.Run(tc.kind, func(t *testing.T) {
				bodies := make(chan string, 3)
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					raw, _ := io.ReadAll(r.Body)
					bodies <- string(raw)
					w.Header().Set("Content-Type", "text/event-stream")
					if tc.compat {
						fmt.Fprint(w, "data: {\"id\":\"cmpl_1\",\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
						return
					}
					fmt.Fprint(w, "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"output\":[{\"type\":\"reasoning\",\"encrypted_content\":\"ENC_REASON_1\"},{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}}\n\n")
				}))
				defer srv.Close()

				makeCfg := func(tok, owner string) factory.ProfileConfig {
					cfg := factory.ProfileConfig{
						Provider:   tc.kind,
						BaseURL:    srv.URL,
						APIKey:     tok,
						RelayMode:  true,
						RelayOwner: owner,
						HTTPClient: srv.Client(),
					}
					if tc.extra {
						cfg.ExtraHeaders = map[string]string{"X-Jaz-LLM-Token": tok}
					}
					return cfg
				}

				req := provider.Request{
					ThreadID: "thr_" + tc.kind,
					Model:    tc.model,
					Messages: []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "hi"}}}},
				}
				p1, err := factory.New(makeCfg("jwt-1", "org:o1:profile:p"))
				if err != nil {
					t.Fatal(err)
				}
				p2, _ := factory.New(makeCfg("jwt-2", "org:o1:profile:p"))
				p3, _ := factory.New(makeCfg("jwt-3", "org:o2:profile:p"))

				res1, err := p1.Stream(t.Context(), req, nil)
				if err != nil || res1.Native == nil || res1.Native.ReplayScope == "" {
					t.Fatalf("%s turn 1 = %+v, %v", tc.kind, res1, err)
				}
				req2 := req
				req2.Messages = append(req2.Messages,
					schema.Message{Role: schema.RoleAssistant, Blocks: res1.Blocks, Native: res1.Native},
					schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "next"}}},
				)
				res2, err := p2.Stream(t.Context(), req2, nil)
				if err != nil || res2.Native == nil || res2.Native.ReplayScope != res1.Native.ReplayScope {
					t.Fatalf("%s rotated token with same RelayOwner changed ReplayScope: %+v vs %+v (%v)", tc.kind, res2.Native, res1.Native, err)
				}
				res3, err := p3.Stream(t.Context(), req2, nil)
				if err != nil || res3.Native == nil || res3.Native.ReplayScope == res1.Native.ReplayScope {
					t.Fatalf("%s different RelayOwner collided ReplayScope: %+v (%v)", tc.kind, res3.Native, err)
				}
				srv.Close()
				<-bodies
				sameBody := <-bodies
				diffBody := <-bodies
				if !tc.compat {
					if !strings.Contains(sameBody, "ENC_REASON_1") {
						t.Fatalf("%s same RelayOwner dropped encrypted reasoning: %s", tc.kind, sameBody)
					}
					if strings.Contains(diffBody, "ENC_REASON_1") {
						t.Fatalf("%s different RelayOwner must strip encrypted reasoning: %s", tc.kind, diffBody)
					}
				}
			})
		}
	})
}
