package anthropic

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestCacheBreakpointsRespectDurableAnchorsAndEligibility(t *testing.T) {
	for _, count := range []int{0, 1, 19, 20, 21, 45} {
		t.Run(fmt.Sprint(count), func(t *testing.T) {
			prior := schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "prior"}}}
			fresh := schema.Message{Role: schema.RoleUser}
			for i := range count {
				fresh.Blocks = append(fresh.Blocks, schema.ContentBlock{Type: schema.BlockText, Text: fmt.Sprintf("fresh-%d", i)})
			}
			req := provider.Request{
				Model: DefaultModel, EnableNativeCache: true, SystemPrompt: "fixed policy",
				Tools: []schema.ToolDef{{Name: "tool"}}, Messages: []schema.Message{prior, fresh},
			}
			client := New(Config{})
			wire, _, err := client.buildRequestBody(req)
			if err != nil {
				t.Fatal(err)
			}
			var payload struct {
				System   []map[string]any   `json:"system"`
				Tools    []map[string]any   `json:"tools"`
				Messages []anthropicMessage `json:"messages"`
			}
			if err := json.Unmarshal(wire, &payload); err != nil {
				t.Fatal(err)
			}
			if payload.System[0]["cache_control"] == nil || payload.Tools[0]["cache_control"] == nil {
				t.Fatal("missing policy or tool breakpoint")
			}
			var marked []string
			for _, message := range payload.Messages {
				for _, block := range message.Content {
					if block["cache_control"] != nil {
						marked = append(marked, block["text"].(string))
					}
				}
			}
			want := []string{"prior"}
			if count > 0 {
				want = append(want, fmt.Sprintf("fresh-%d", count-1))
			}
			if !slices.Equal(marked, want) {
				t.Fatalf("marked %v, want %v", marked, want)
			}
		})
	}

	messages := []anthropicMessage{
		{Role: "user", Content: []map[string]any{{"type": "text", "text": "text"}}},
		{Role: "assistant", Content: []map[string]any{{"type": "thinking", "signature": "s"}, {"type": "redacted_thinking"}}},
		{Role: "user", Content: []map[string]any{{"type": "tool_result", "tool_use_id": "t"}, {"type": "text", "text": ""}}},
	}
	applyConversationCacheBreakpoints(messages, 2, 0)
	if messages[0].Content[0]["cache_control"] == nil || messages[2].Content[0]["cache_control"] == nil ||
		messages[1].Content[0]["cache_control"] != nil || messages[2].Content[1]["cache_control"] != nil {
		t.Fatalf("ineligible breakpoint selected: %+v", messages)
	}
	applyConversationCacheBreakpoints(nil, 2, 0)
}

func TestClaudeUsageSnapshotsAndCompactionIterations(t *testing.T) {
	var acc anthropicUsage
	apply := func(raw string) {
		t.Helper()
		var event anthropicUsagePayload
		if err := json.Unmarshal([]byte(raw), &event); err != nil {
			t.Fatal(err)
		}
		acc.apply(&event)
	}
	apply(`{"input_tokens":100,"cache_creation_input_tokens":20,"cache_read_input_tokens":30,"output_tokens":4}`)
	apply(`{"output_tokens":0,"cache_read_input_tokens":0}`)
	usage := acc.result()
	if usage.InputTokens != 120 || usage.OutputTokens != 0 || usage.CachedInputTokens != 0 || usage.CacheCreationTokens != 20 ||
		usage.Reported&schema.UsageCacheRead == 0 || usage.Reported&schema.UsageCacheWrite1h != 0 {
		t.Fatalf("snapshot zero/missing changed cumulative counters: %+v", usage)
	}
	apply(`{"input_tokens":9999,"output_tokens":9999,"iterations":[
		{"type":"compaction","input_tokens":100,"cache_read_input_tokens":50,"cache_creation_input_tokens":20,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":20},"output_tokens":10},
		{"type":"message","input_tokens":80,"cache_read_input_tokens":0,"cache_creation_input_tokens":10,"cache_creation":{"ephemeral_5m_input_tokens":10},"output_tokens":20}
	]}`)
	usage = acc.result()
	if usage.InputTokens != 260 || usage.OutputTokens != 30 || usage.CachedInputTokens != 50 || usage.CacheCreationTokens != 30 ||
		usage.CacheCreation1hTokens != 20 || usage.CacheCreation5mTokens != 10 || acc.contextInputTokens() != 90 {
		t.Fatalf("iteration usage or context size: %+v / %d", usage, acc.contextInputTokens())
	}
	spec := schema.ModelSpec{InputCostPerMillion: 3, CachedCostPerMillion: 0.3, OutputCostPerMillion: 15}
	const expectedCost = (180*3 + 50*0.3 + 10*3*1.25 + 20*3*2 + 30*15) / 1e6
	if cost := spec.EstimateCostUSD(usage); math.Abs(cost-expectedCost) > 1e-12 {
		t.Fatalf("cost %.12f, want %.12f", cost, expectedCost)
	}
}

func TestClaudeFailedStreamAccountingAndReplayScope(t *testing.T) {
	captures := make(chan string, 3)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		wire, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		captures <- string(wire)
		fmt.Fprint(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"unlogged-response\",\"usage\":{\"input_tokens\":8,\"cache_read_input_tokens\":0}}}\n\n")
		if r.Header.Get("x-api-key") == "revoked" {
			fmt.Fprint(w, "data: {\"type\":\"error\",\"error\":{\"message\":\"interrupted\"},\"usage\":{\"output_tokens\":2}}\n\n")
			return
		}
		fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"redacted_thinking\",\"data\":\"private-redacted\"}}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"canonical response\"}}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"message_stop\"}\n\n")
	}))
	defer server.Close()
	req := provider.Request{Model: DefaultModel, ThreadID: "thread", CredentialScope: "same-untrusted-label"}
	original := New(Config{BaseURL: server.URL, APIKey: "original", HTTPClient: server.Client()})
	first, err := original.Stream(t.Context(), req, nil)
	if err != nil {
		t.Fatal(err)
	}
	<-captures
	req.Messages = []schema.Message{{Role: schema.RoleAssistant, Blocks: first.Blocks, Native: first.Native}}
	if _, err := original.Stream(t.Context(), req, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(<-captures, "private-redacted") {
		t.Fatal("same owner lost native redacted thinking")
	}
	failed, err := New(Config{BaseURL: server.URL, APIKey: "revoked", HTTPClient: server.Client()}).Stream(t.Context(), req, nil)
	if err == nil || len(failed.Requests) != 1 || failed.Requests[0].Outcome != "stream_error" ||
		failed.Requests[0].Usage.InputTokens != 8 || failed.Requests[0].Usage.OutputTokens != 2 ||
		failed.Requests[0].Usage.Reported&schema.UsageCacheRead == 0 {
		t.Fatalf("failed stream lost usage: %+v / %v", failed, err)
	}
	if replay := <-captures; strings.Contains(replay, "private-redacted") || !strings.Contains(replay, "canonical response") {
		t.Fatalf("changed owner received incompatible replay: %s", replay)
	}
}
