package harness_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/factory"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/skills"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

const responseDone = `{"type":"response.completed","response":{"id":"private-response-id","status":"completed","usage":{"input_tokens":10,"output_tokens":2,"input_tokens_details":{"cached_tokens":0}},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}]}}`
const claudeStart = `{"type":"message_start","message":{"id":"private-response-id","usage":{"input_tokens":10,"cache_read_input_tokens":0}}}`
const claudeText = `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"answer"}}`
const claudeEnd = `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`
const geminiDone = `{"responseId":"private-response-id","candidates":[{"content":{"role":"model","parts":[{"text":"answer","thoughtSignature":"signed-private-text"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"cachedContentTokenCount":0,"candidatesTokenCount":2}}`
const interactionsDone = `{"event_type":"interaction.completed","interaction":{"id":"private-response-id","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"answer"}]}],"usage":{"total_input_tokens":10,"total_cached_tokens":0,"total_output_tokens":2}}}`

func TestStaticPrefixWireInvariance(t *testing.T) {
	for _, tt := range []struct {
		name, policy, history, contextRole string
		replies                            []string
	}{
		{"openai", "instructions", "input", "developer", []string{responseDone}},
		{"codex_oauth", "instructions", "input", "developer", []string{responseDone}},
		{"grok", "instructions", "input", "system", []string{responseDone}},
		{"anthropic", "system", "messages", "", []string{claudeStart, claudeText, claudeEnd}},
		{"vertex", "systemInstruction", "contents", "", []string{geminiDone}},
		{"vertex_interactions", "system_instruction", "input", "", []string{interactionsDone}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			requests := make(chan map[string]json.RawMessage, 4)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]json.RawMessage
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				requests <- body
				w.Header().Set("x-request-id", "raw-private-request")
				writeEvents(w, tt.replies...)
			}))
			defer server.Close()
			p, err := factory.New(factory.ProfileConfig{
				Provider: tt.name, RelayMode: true, APIKey: "private-credential",
				BaseURL: server.URL, HTTPClient: server.Client(),
			})
			if err != nil {
				t.Fatal(err)
			}
			ps := provider.NewRegistry()
			ps.Register(tt.name, p)
			st := store.NewMemoryStore()
			makeEngine := func(order []string, scope string) *harness.Engine {
				sk := skills.NewCatalog()
				sk.Register(&skills.Skill{Name: "same name", URI: "skill://" + scope, MainResource: scope, PromptVisible: true})
				reg := tools.NewRegistry(sk, nil)
				for _, name := range order {
					reg.Register(schema.ToolDef{Name: name, DeferLoading: name == "lookup"}, dummyTool)
				}
				reg.RegisterPluginTool(scope, schema.ToolDef{Name: "new_" + scope}, dummyTool)
				reg.RegisterPluginTool(scope, schema.ToolDef{Name: "skills_read"}, dummyTool)
				return harness.New(harness.Config{
					EnableNativeCache: true, NativeToolSearch: true, DefaultHostedTools: true,
					Policy: provider.StablePolicy{Revision: "role/chat/v1", Instructions: "code-owned policy"},
				}, st, ps, reg, sk, nil)
			}
			e := makeEngine([]string{"lookup", "zeta", "alpha"}, "old-skill")
			th, err := e.CreateThread(t.Context(), schema.Thread{Provider: tt.name, SystemPrompt: "static thread policy"})
			if err != nil {
				t.Fatal(err)
			}
			req := harness.TurnRequest{
				ThreadID: th.ID, Prompt: "first private prompt",
				Context:       []harness.TurnContext{{Text: "clock 23:59:59"}, {Text: "old private memory"}, {Text: "old device / old task"}},
				DiagnosticKey: []byte("wire-fixture-key"),
				Images:        []schema.ImageSource{{Base64: "aW1hZ2U=", MediaType: "image/png"}},
			}
			first, err := e.RunTurn(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			before := <-requests
			if len(first.Requests) != 1 || first.Requests[0].Usage.Reported&schema.UsageCacheRead == 0 {
				t.Fatalf("first request lost explicit zero cache reads: %+v", first.Requests)
			}
			e = makeEngine([]string{"alpha", "zeta", "lookup"}, "new-skill")
			req.Prompt = "second private prompt"
			req.Context = []harness.TurnContext{{Text: "clock 00:00:00"}, {Text: "new private memory"}, {Text: "new device / new task"}}
			req.Images = nil
			second, err := e.RunTurn(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			after := <-requests
			if !bytes.Contains(after[tt.policy], []byte("static thread policy")) || bytes.Contains(after[tt.history], []byte("static thread policy")) {
				t.Fatal("thread system prompt escaped the system prefix")
			}
			for _, field := range []string{"tools", "toolConfig", "tool_choice", "parallel_tool_calls"} {
				if !bytes.Equal(before[field], after[field]) {
					t.Fatalf("%s mutated\nbefore %s\nafter  %s", field, before[field], after[field])
				}
			}
			beforeItems := wireItems(t, before[tt.history])
			afterItems := wireItems(t, after[tt.history])
			if len(afterItems) <= len(beforeItems) || !slices.EqualFunc(beforeItems, afterItems[:len(beforeItems)], bytes.Equal) {
				t.Fatalf("replay changed previously sent items\nbefore %s\nafter  %s", beforeItems, afterItems)
			}
			prefixBefore, prefixAfter := first.Requests[0].Prefix, second.Requests[0].Prefix
			if prefixBefore.Manifest != prefixAfter.Manifest ||
				!slices.Equal(prefixBefore.History, prefixAfter.History[:len(prefixBefore.History)]) {
				t.Fatalf("serializer digests did not match captured prefixes: %+v / %+v", prefixBefore, prefixAfter)
			}
			contextWire := after[tt.policy]
			if tt.contextRole != "" {
				if !bytes.Equal(before[tt.policy], after[tt.policy]) || prefixBefore.Policy != prefixAfter.Policy {
					t.Fatal("inline turn context mutated stable policy")
				}
				contextWire = nil
				for _, raw := range afterItems {
					var item struct{ Role string }
					if err := json.Unmarshal(raw, &item); err != nil {
						t.Fatal(err)
					}
					if item.Role == tt.contextRole {
						contextWire = append(contextWire, raw...)
					} else if bytes.Contains(raw, []byte("private memory")) {
						t.Fatalf("context escaped into a message: %s", raw)
					}
				}
			} else {
				if bytes.Contains(after[tt.history], []byte("private memory")) {
					t.Fatalf("system context escaped into history: %s", after[tt.history])
				}
				if bytes.Contains(contextWire, []byte("old private memory")) {
					t.Fatalf("old turn context was promoted into current system instructions: %s", contextWire)
				}
			}
			if !bytes.Contains(contextWire, []byte("new private memory")) || !bytes.Contains(contextWire, []byte("new-skill")) ||
				!bytes.Contains(contextWire, []byte("clock 00:00:00")) || !bytes.Contains(after[tt.history], []byte("aW1hZ2U=")) ||
				!bytes.Contains(after[tt.history], []byte("second private prompt")) {
				t.Fatalf("wire lost authorized context, media, or user input: %s / %s", contextWire, after[tt.history])
			}
			diagnostics, err := json.Marshal(second.Requests)
			if err != nil {
				t.Fatal(err)
			}
			for _, secret := range []string{th.ID, "private-credential", "raw-private-request", "private-response-id", "signed-private-text", "second private prompt", "new private memory", "clock 00:00:00", "owner+profile"} {
				if bytes.Contains(diagnostics, []byte(secret)) {
					t.Fatalf("request diagnostics expose %q", secret)
				}
			}

			req.Policy = &provider.StablePolicy{Revision: "role/setup/v2", Instructions: "new code-owned policy"}
			third, err := e.RunTurn(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
			transition := <-requests
			if bytes.Equal(transition[tt.policy], after[tt.policy]) || third.Requests[0].Prefix.Policy == prefixAfter.Policy ||
				third.Requests[0].Prefix.Manifest != prefixAfter.Manifest {
				t.Fatal("explicit policy transition was not isolated")
			}
		})
	}
}

func TestExplicitManifestFreezesNestedInputAndSurvivesHandoff(t *testing.T) {
	schemaBytes := json.RawMessage(`{"properties":{"n":{"type":"number"}},"type":"object"}`)
	domains := []string{"example.test"}
	choice := &schema.ToolChoice{Mode: "tool", Name: "a"}
	manifest, err := provider.FreezeToolManifest("mode/v1",
		[]schema.ToolDef{{Name: "b"}, {Name: "a", InputSchema: schemaBytes}},
		[]schema.HostedTool{{Type: "web_search", Config: map[string]any{"allowed_domains": domains}}}, true, choice)
	if err != nil {
		t.Fatal(err)
	}
	choice.Name = "mutable"
	schemaBytes[0] = '['
	domains[0] = "mutable.test"
	prefix := provider.PromptPrefix{Manifest: manifest}
	wire, err := json.Marshal(prefix)
	if err != nil {
		t.Fatal(err)
	}
	var restored provider.PromptPrefix
	if err := json.Unmarshal(wire, &restored); err != nil {
		t.Fatal(err)
	}
	one := (provider.Request{Prefix: &prefix}).ResolvePrefix()
	two := (provider.Request{Prefix: &restored}).ResolvePrefix()
	if !reflect.DeepEqual(one.Tools, two.Tools) || !reflect.DeepEqual(one.HostedTools, two.HostedTools) ||
		one.Tools[0].Name != "a" || one.ToolChoice.Name != "a" || bytes.Contains(wire, []byte("mutable")) {
		t.Fatalf("frozen manifest changed: %s", wire)
	}
}

func dummyTool(context.Context, json.RawMessage) (string, error) {
	return "tool output", nil
}

func writeEvents(w io.Writer, events ...string) {
	for _, event := range events {
		fmt.Fprintf(w, "data: %s\n\n", event)
	}
}

func wireItems(t *testing.T, raw json.RawMessage) [][]byte {
	t.Helper()
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil {
		t.Fatal(err)
	}
	out := make([][]byte, len(items))
	for i, item := range items {
		out[i] = item
	}
	return out
}

func stringsPresent(b []byte, tokens ...string) bool {
	for _, token := range tokens {
		if !strings.Contains(string(b), token) {
			return false
		}
	}
	return true
}

func TestYieldResumePreservesManifestAndTurnRouting(t *testing.T) {
	type captured struct {
		body  map[string]json.RawMessage
		token string
	}
	requests := make(chan captured, 3)
	var call atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]json.RawMessage
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		requests <- captured{body, r.Header.Get("x-codex-turn-state")}
		w.Header().Set("x-codex-turn-state", "turn-token")
		if call.Add(1) == 1 {
			writeEvents(w, `{"type":"response.completed","response":{"output":[{"type":"function_call","name":"alpha","arguments":"{}","call_id":"a"}]}}`)
			return
		}
		writeEvents(w, responseDone)
	}))
	defer server.Close()
	st := store.NewMemoryStore()
	engine := func(revision, instruction string, names ...string) *harness.Engine {
		ps := provider.NewRegistry()
		client, err := factory.New(factory.ProfileConfig{Provider: "codex_oauth", RelayMode: true, APIKey: "relay", BaseURL: server.URL})
		if err != nil {
			t.Fatal(err)
		}
		ps.Register("codex_oauth", client)
		reg := tools.NewRegistry(nil, nil)
		for _, name := range names {
			reg.Register(schema.ToolDef{Name: name}, dummyTool)
		}
		return harness.New(harness.Config{Policy: provider.StablePolicy{Revision: revision, Instructions: instruction}}, st, ps, reg, nil, nil)
	}
	first := engine("v1", "original code policy", "alpha")
	th, err := first.CreateThread(t.Context(), schema.Thread{Provider: "codex_oauth"})
	if err != nil {
		t.Fatal(err)
	}
	yield, err := first.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID, Prompt: "start", AuthorizationScope: "initial grant", ShouldYield: func() bool { return true },
	})
	if err != nil || yield.Continuation == nil || len(yield.Continuation.RoutingCheckpoint) == 0 {
		t.Fatalf("yield did not return continuation state: %+v / %v", yield, err)
	}
	encoded, err := json.Marshal(yield.Continuation)
	if err != nil || bytes.Contains(encoded, []byte("turn-token")) {
		t.Fatalf("continuation serialized sensitive routing token: %s / %v", encoded, err)
	}
	var restored harness.TurnContinuation
	if err := json.Unmarshal(encoded, &restored); err != nil {
		t.Fatal(err)
	}
	restored.RoutingCheckpoint = yield.Continuation.RoutingCheckpoint
	second := engine("v2", "changed code policy", "alpha", "beta")
	if _, err := second.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID, AuthorizationScope: "revoked grant", Resume: &restored,
	}); err == nil || call.Load() != 1 {
		t.Fatal("resume reused a frozen prefix across an authorization boundary")
	}
	result, err := second.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID, AuthorizationScope: "initial grant", Resume: &restored,
	})
	if err != nil || result.TurnEpoch != yield.TurnEpoch || len(result.Requests) != 1 || result.Requests[0].Sequence != 2 {
		t.Fatalf("resumed turn: %+v / %v", result, err)
	}
	before, after := <-requests, <-requests
	if before.token != "" || after.token != "turn-token" ||
		!bytes.Equal(before.body["instructions"], after.body["instructions"]) || !bytes.Equal(before.body["tools"], after.body["tools"]) ||
		!bytes.Contains(after.body["input"], []byte("tool output")) {
		t.Fatalf("worker resume changed policy, tools, routing, or tool history: %+v / %+v", before, after)
	}
}
