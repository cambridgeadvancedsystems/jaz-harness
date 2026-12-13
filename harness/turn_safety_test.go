package harness_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/anthropic"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestFailedCompactionPreservesHistoryAndResumesOnce(t *testing.T) {
	for _, test := range []struct {
		name, content  string
		closed, repeat bool
	}{
		{"null", "null", true, false},
		{"blank", `"  "`, true, false},
		{"unfinished", `"partial"`, false, false},
		{"second pause", "null", true, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			var calls atomic.Int32
			wires := make(chan string, 3)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				wires <- string(body)
				switch calls.Add(1) {
				case 1:
					writeEvents(w, claudeStart, `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"lookup","id":"tool-1","input":{}}}`, `{"type":"message_delta","delta":{"stop_reason":"tool_use"}}`)
					return
				case 3:
					if !test.repeat {
						writeEvents(w, claudeStart, claudeText, claudeEnd)
						return
					}
				}
				writeEvents(w, claudeStart, `{"type":"content_block_start","index":0,"content_block":{"type":"compaction","content":`+test.content+`}}`)
				if test.closed {
					writeEvents(w, `{"type":"content_block_stop","index":0}`)
				}
				writeEvents(w, `{"type":"message_delta","delta":{"stop_reason":"compaction"}}`, `{"type":"message_stop"}`)
			}))
			defer srv.Close()
			ps := provider.NewRegistry()
			ps.Register("anthropic", anthropic.New(anthropic.Config{BaseURL: srv.URL}))
			reg := tools.NewRegistry(nil, nil)
			reg.Register(schema.ToolDef{Name: "lookup"}, dummyTool)
			st := store.NewMemoryStore()
			e := harness.New(harness.Config{NativeServerCompaction: true}, st, ps, reg, nil, nil)
			th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "anthropic"})
			if err != nil {
				t.Fatal(err)
			}
			result, err := e.RunTurn(t.Context(), harness.TurnRequest{
				ThreadID: th.ID, Prompt: "original task", Context: []harness.TurnContext{{Text: "standing instruction"}},
			})
			if (err != nil) != test.repeat || calls.Load() != 3 || result.Compacted || len(result.Requests) != 3 {
				t.Fatalf("compaction recovery: %+v %v", result, err)
			}
			if _, ok, err := st.LatestCompaction(t.Context(), th.ID); err != nil || ok {
				t.Fatalf("committed invalid summary: %v", err)
			}
			<-wires
			before, after := <-wires, <-wires
			if !strings.Contains(before, "context_management") || strings.Contains(after, "context_management") ||
				!stringsPresent([]byte(after), "standing instruction", "original task", "tool_use", "tool_result", "tool output") {
				t.Fatalf("lost tool pair or context: %s", after)
			}
			var a, b map[string]json.RawMessage
			if json.Unmarshal([]byte(before), &a) != nil || json.Unmarshal([]byte(after), &b) != nil || string(a["messages"]) != string(b["messages"]) {
				t.Fatal("failed compaction changed history")
			}
		})
	}
}

func TestOutputContinuationIsBoundedAcrossHandoffs(t *testing.T) {
	limited := provider.Response{StopReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("cut off")}}
	p := &scriptedProvider{id: "openai", responses: []provider.Response{limited, limited}}
	e, th := codingEngine(t, p, nil, 0)
	first, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "write", ShouldYield: func() bool { return true }})
	if err != nil || first.Continuation == nil || !first.Continuation.OutputContinued {
		t.Fatalf("did not checkpoint continuation: %+v %v", first, err)
	}
	for _, change := range []func(*harness.TurnRequest){
		func(r *harness.TurnRequest) { r.CredentialScope = "other" },
		func(r *harness.TurnRequest) { r.ReasoningEffort = "low" },
		func(r *harness.TurnRequest) { r.Resume.Binding = "" },
		func(r *harness.TurnRequest) { r.MaxOutputTokens = 1 },
		func(r *harness.TurnRequest) { r.Resume.RequestSequence = 0 },
		func(r *harness.TurnRequest) { r.Resume.LastInputTokens = -1 },
		func(r *harness.TurnRequest) { r.Resume.Prefix = nil },
		func(r *harness.TurnRequest) {
			prefix := *r.Resume.Prefix
			prefix.Policy.Instructions = "tampered"
			r.Resume.Prefix = &prefix
		},
	} {
		cp := *first.Continuation
		req := harness.TurnRequest{ThreadID: th.ID, Resume: &cp}
		change(&req)
		if _, err := e.RunTurn(t.Context(), req); err == nil || len(p.calls) != 1 {
			t.Fatal("invalid continuation reached provider")
		}
	}
	last, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Resume: first.Continuation})
	if err == nil || last.Status != "failed" || len(p.calls) != 2 || len(p.calls[1].Messages) != 3 {
		t.Fatalf("second output limit must stop: %+v %v", last, err)
	}
}

func TestOutputContinuationRejectsAmbiguousStopsAndToolActivity(t *testing.T) {
	for _, resp := range []provider.Response{
		{StopReason: "incomplete", Blocks: []schema.ContentBlock{modelText("partial")}},
		{StopReason: "model_context_window_exceeded", Blocks: []schema.ContentBlock{modelText("partial")}},
		{StopReason: "max_tokens", Blocks: []schema.ContentBlock{modelText(" ")}},
		{StopReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("partial"), {Type: schema.BlockHostedToolCall}}},
		{StopReason: "length", Blocks: []schema.ContentBlock{modelText("partial"), modelTool("id", "read_file", "{}")}},
		{StopReason: "refusal", Blocks: []schema.ContentBlock{modelText("declined")}},
	} {
		p := &scriptedProvider{id: "openai", responses: []provider.Response{resp}}
		e, th := codingEngine(t, p, nil, 0)
		result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "test"})
		if len(p.calls) != 1 || (err == nil && resp.StopReason != "refusal") {
			t.Fatalf("unexpected continuation: %+v %v", result, err)
		}
	}
}
