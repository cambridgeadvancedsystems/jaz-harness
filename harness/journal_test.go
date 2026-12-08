package harness_test

import (
	"encoding/json"
	"fmt"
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

func TestInterruptedToolRepairRespectsCompaction(t *testing.T) {
	requests := make(chan string, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		requests <- string(raw)
		writeEvents(w, responseDone)
	}))
	defer server.Close()
	st := store.NewMemoryStore()
	e, th := openAIHarness(t, st, server, harness.Config{}, nil)
	assistant, err := st.AppendMessage(t.Context(), th.ID, schema.Message{
		Role: schema.RoleAssistant, Blocks: []schema.ContentBlock{modelTool("replaced-call", "lookup", "{}")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.SaveCompaction(t.Context(), schema.CompactionCheckpoint{
		ThreadID: th.ID, ReplacesUpToSeq: assistant.Seq, SummaryText: "durable summary",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "continue"}); err != nil {
		t.Fatal(err)
	}
	wire := <-requests
	if strings.Contains(wire, "replaced-call") || !strings.Contains(wire, "durable summary") {
		t.Fatalf("compaction recovery added an orphaned tool result: %s", wire)
	}
	msgs, err := st.ListMessages(t.Context(), th.ID, 0)
	if err != nil || len(msgs) != 3 {
		t.Fatalf("repair mutated compacted history: %+v / %v", msgs, err)
	}
}

func TestClaudePriorAnchorSurvivesToolBatchAndSteer(t *testing.T) {
	type content struct {
		Text    string          `json:"text"`
		Type    string          `json:"type"`
		Control json.RawMessage `json:"cache_control"`
	}
	type request struct {
		Messages []struct {
			Content []content `json:"content"`
		} `json:"messages"`
	}
	body := make(chan request, 2)
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var fresh request
		if err := json.NewDecoder(r.Body).Decode(&fresh); err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		body <- fresh
		if requests.Add(1) == 1 {
			writeEvents(w, claudeStart)
			for i := range 25 {
				writeEvents(w, fmt.Sprintf(`{"type":"content_block_start","index":%d,"content_block":{"type":"text","text":"assistant block %d"}}`, i, i))
			}
			writeEvents(w,
				`{"type":"content_block_start","index":25,"content_block":{"type":"tool_use","id":"read","name":"lookup","input":{}}}`,
				`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}`)
			return
		}
		writeEvents(w, claudeStart, claudeText, claudeEnd)
	}))
	defer server.Close()

	ps := provider.NewRegistry()
	ps.Register("anthropic", anthropic.New(anthropic.Config{BaseURL: server.URL, HTTPClient: server.Client()}))
	reg := tools.NewRegistry(nil, nil)
	reg.Register(schema.ToolDef{Name: "lookup"}, dummyTool)
	e := harness.New(harness.Config{EnableNativeCache: true}, store.NewMemoryStore(), ps, reg, nil, nil)
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "anthropic"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = e.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID, Prompt: "known cache write",
		ShouldYield: func() bool {
			if err := e.Steer(th.ID, "new steer"); err != nil {
				t.Fatal(err)
			}
			return false
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	before, after := <-body, <-body
	if len(before.Messages) != 1 || before.Messages[0].Content[0].Control == nil || len(after.Messages) != 4 {
		t.Fatalf("unexpected decoded requests: %+v / %+v", before, after)
	}
	anchor, result, tail := after.Messages[0].Content[0], after.Messages[2].Content[0], after.Messages[3].Content[0]
	if anchor.Text != "known cache write" || anchor.Control == nil || result.Type != "tool_result" ||
		result.Control != nil || tail.Text != "new steer" || tail.Control == nil {
		t.Fatalf("prior marker moved to unsampled tool results: %+v / %+v / %+v", anchor, result, tail)
	}
}

func TestInlineCompactionRetainsLatestWindowAndRawOnlyContinuation(t *testing.T) {
	requests := make(chan string, 2)
	var count atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		requests <- string(raw)
		if count.Add(1) == 1 {
			writeEvents(w, `{"type":"response.completed","response":{"usage":{"input_tokens":20},"output":[{"type":"compaction","encrypted_content":"older-window"},{"type":"reasoning","encrypted_content":"replaced-reasoning"},{"type":"compaction","encrypted_content":"current-window"},{"type":"configuration_update","reasoning":{"effort":"high"}}]}}`)
			return
		}
		writeEvents(w, responseDone)
	}))
	defer server.Close()
	e, th := openAIHarness(t, store.NewMemoryStore(), server, harness.Config{NativeServerCompaction: true}, nil)
	first, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "replaced input"})
	if err != nil || !first.Compacted {
		t.Fatalf("provider checkpoint: %+v / %v", first, err)
	}
	<-requests
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "new input"}); err != nil {
		t.Fatal(err)
	}
	wire := <-requests
	compacted, config := strings.Index(wire, "current-window"), strings.Index(wire, "configuration_update")
	if compacted < 0 || config <= compacted || strings.Contains(wire, "older-window") ||
		strings.Contains(wire, "replaced-reasoning") || strings.Contains(wire, "replaced input") {
		t.Fatalf("invalid post-compaction prefix: %s", wire)
	}
}

func TestMissingKnownCheckpointDoesNotExpandHistory(t *testing.T) {
	var count atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		writeEvents(w, `{"type":"response.completed","response":{"output":[{"type":"function_call","name":"lookup","arguments":"{}","call_id":"call"}]}}`)
	}))
	defer server.Close()
	st := &faultCheckpointStore{Store: store.NewMemoryStore(), hideAfterFirst: true}
	reg := tools.NewRegistry(nil, nil)
	reg.Register(schema.ToolDef{Name: "lookup"}, dummyTool)
	e, th := openAIHarness(t, st, server, harness.Config{}, reg)
	msg, err := st.AppendMessage(t.Context(), th.ID, schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{modelText("replaced input")}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.SaveCompaction(t.Context(), schema.CompactionCheckpoint{
		ThreadID: th.ID, ReplacesUpToSeq: msg.Seq, SummaryText: "committed summary",
	}); err != nil {
		t.Fatal(err)
	}
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "continue"})
	if err == nil || !strings.Contains(err.Error(), "checkpoint moved backward") || result.Status != "failed" || count.Load() != 1 {
		t.Fatalf("checkpoint disappearance silently expanded replay: %+v / %v / requests %d", result, err, count.Load())
	}
}
