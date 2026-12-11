package harness_test

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/factory"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestScopedWirePrefixSurvivesTurnsAndMidTurnCompaction(t *testing.T) {
	const responsesCall = `{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10000},"output":[{"type":"function_call","name":"read","arguments":"{}","call_id":"call-1"}]}}`
	const claudeLarge = `{"type":"message_start","message":{"id":"claude","usage":{"input_tokens":10000}}}`
	const claudeCall = `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call-1","name":"read","input":{}}}`
	const claudeToolEnd = `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}`
	const geminiCall = `{"candidates":[{"content":{"role":"model","parts":[` + signedCall + `]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10000}}`
	const interactionsCall = `{"event_type":"interaction.completed","interaction":{"id":"tool","status":"completed","steps":[{"type":"function_call","id":"call-1","name":"read","arguments":{}}],"usage":{"total_input_tokens":10000}}}`

	for _, tc := range []struct {
		name, policy, history string
		reply, toolCall       []string
	}{
		{"openai", "instructions", "input", []string{responseDone}, []string{responsesCall}},
		{"grok", "instructions", "input", []string{responseDone}, []string{responsesCall}},
		{"anthropic", "system", "messages", []string{claudeStart, claudeText, claudeEnd}, []string{claudeLarge, claudeCall, claudeToolEnd}},
		{"vertex", "systemInstruction", "contents", []string{geminiDone}, []string{geminiCall}},
		{"vertex_interactions", "system_instruction", "input", []string{interactionsDone}, []string{interactionsCall}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			type wireBody = map[string]json.RawMessage
			generations := make(chan wireBody, 6)
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/responses/compact" {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"output":[{"type":"compaction","encrypted_content":"opaque-checkpoint"}]}`))
					return
				}
				var body wireBody
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				if bytes.Contains(body[tc.history], []byte("Summarize the conversation history")) {
					writeEvents(w, tc.reply...)
					return
				}
				generations <- body
				if calls.Add(1) == 2 {
					writeEvents(w, tc.toolCall...)
					return
				}
				writeEvents(w, tc.reply...)
			}))
			defer server.Close()
			client, err := factory.New(factory.ProfileConfig{
				Provider: tc.name, RelayMode: true, APIKey: "fixture", BaseURL: server.URL, HTTPClient: server.Client(),
			})
			if err != nil {
				t.Fatal(err)
			}
			ps := provider.NewRegistry()
			ps.Register(tc.name, client)
			journal := store.NewMemoryStore()
			reg := tools.NewRegistry(nil, nil)
			reg.Register(schema.ToolDef{Name: "read", AlwaysLoad: true}, dummyTool)
			engine := func() *harness.Engine {
				return harness.New(harness.Config{
					AutoCompact: true, EnableNativeCache: true,
					CompactionConfig: compact.Config{TailMessages: 2, AutoCompactTokenLimit: 2000},
				}, journal, ps, reg, nil, nil)
			}
			e := engine()
			th, err := e.CreateThread(t.Context(), schema.Thread{Provider: tc.name})
			if err != nil {
				t.Fatal(err)
			}
			const snapshot = "unchanged authorized instruction snapshot"
			for i, text := range []string{"first turn", "middle turn", "turn after compaction"} {
				// Reopen the engine against the same journal between turns.
				e = engine()
				res, err := e.RunTurn(t.Context(), harness.TurnRequest{
					ThreadID: th.ID, Prompt: text, AuthorizationScope: "shared project",
					Policy:  &provider.StablePolicy{Revision: "fixture/v1", Instructions: "stable policy"},
					Context: []harness.TurnContext{{Text: snapshot}},
				})
				if err != nil || res.Status != "completed" || res.Compacted != (i == 1) {
					t.Fatalf("turn %d: status=%s compacted=%t err=%v", i+1, res.Status, res.Compacted, err)
				}
			}
			if calls.Load() != 4 {
				t.Fatalf("got %d generation requests, want 4", calls.Load())
			}
			first, before, compacted, next := <-generations, <-generations, <-generations, <-generations
			for _, current := range []wireBody{before, compacted, next} {
				for _, field := range []string{tc.policy, "tools", "toolConfig", "prompt_cache_key"} {
					if !bytes.Equal(first[field], current[field]) {
						t.Fatalf("%s changed: %s / %s", field, first[field], current[field])
					}
				}
			}
			assertWireHistoryPrefix(t, first[tc.history], before[tc.history])
			assertWireHistoryPrefix(t, compacted[tc.history], next[tc.history])
			if !bytes.Contains(compacted[tc.policy], []byte(snapshot)) && !bytes.Contains(compacted[tc.history], []byte(snapshot)) {
				t.Fatal("mid-turn compaction lost the exact instruction snapshot")
			}
			if bytes.Contains(compacted[tc.history], []byte("middle turn")) || !bytes.Contains(compacted[tc.history], []byte("tool output")) {
				t.Fatalf("checkpoint did not replace the opening user input and keep the tool batch: %s", compacted[tc.history])
			}
			cp, found, err := journal.LatestCompaction(t.Context(), th.ID)
			if err != nil || !found || cp.ReplacesUpToSeq != 3 {
				t.Fatalf("checkpoint must cover the mid-turn opening input: %+v / %v / %v", cp, found, err)
			}
		})
	}
}

func assertWireHistoryPrefix(t *testing.T, prefix, full json.RawMessage) {
	t.Helper()
	before, after := wireItems(t, prefix), wireItems(t, full)
	// Anthropic's movable breakpoint markers do not contribute model input bytes.
	for _, list := range [][][]byte{before, after} {
		for i := range list {
			list[i] = bytes.ReplaceAll(list[i], []byte(`"cache_control":{"type":"ephemeral"},`), nil)
		}
	}
	if len(after) <= len(before) || !slices.EqualFunc(before, after[:len(before)], bytes.Equal) {
		t.Fatalf("prior wire history is no longer an exact prefix: %s / %s", before, after)
	}
}
