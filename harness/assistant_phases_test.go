package harness_test

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/openai"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
)

func TestAssistantPhasesStreamWithoutChangingNativeReplay(t *testing.T) {
	const response = `data: {"type":"response.output_text.delta","item_id":"intro","content_index":0,"delta":"Checking."}

data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","role":"assistant","id":"intro","phase":"commentary","content":[{"type":"output_text","text":"Checking."}]}}

data: {"type":"response.reasoning_summary_text.delta","item_id":"rs","summary_index":0,"delta":"Public summary"}

data: {"type":"response.reasoning_text.delta","item_id":"rs","content_index":0,"delta":"Private reasoning"}

data: {"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","id":"rs","encrypted_content":"opaque","summary":[{"type":"summary_text","text":"Public summary"}]}}

data: {"type":"response.output_item.added","output_index":2,"item":{"type":"message","role":"assistant","id":"finding","phase":"partial_answer","content":[]}}

data: {"type":"response.output_text.delta","item_id":"finding","content_index":0,"delta":"One result. "}

data: {"type":"response.output_item.done","output_index":2,"item":{"type":"message","role":"assistant","id":"finding","phase":"partial_answer","content":[{"type":"output_text","text":"One result. "}]}}

data: {"type":"response.output_item.added","output_index":3,"item":{"type":"message","role":"assistant","id":"answer","phase":"final_answer","content":[]}}

data: {"type":"response.output_text.delta","item_id":"answer","content_index":0,"delta":"Finished."}

data: {"type":"response.output_item.done","output_index":3,"item":{"type":"message","role":"assistant","id":"answer","phase":"final_answer","content":[{"type":"output_text","text":"Finished."}]}}

data: {"type":"response.completed","response":{"id":"resp","status":"completed"}}

`
	requests := make(chan []byte, 4)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read request", http.StatusBadRequest)
			return
		}
		requests <- body
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, response)
	}))
	defer server.Close()

	run := func(typed bool) ([]schema.SessionEvent, *schema.NativeEnvelope, string) {
		t.Helper()
		journal := store.NewMemoryStore()
		providers := provider.NewRegistry()
		providers.Register("openai", openai.New(openai.Config{BaseURL: server.URL, APIKey: "test"}))
		engine := harness.New(harness.Config{EnableNativeCache: true}, journal, providers, nil, nil, nil)
		if _, err := engine.CreateThread(t.Context(), schema.Thread{ID: "thread", Provider: "openai", Model: "gpt-5.4"}); err != nil {
			t.Fatal(err)
		}
		request := harness.TurnRequest{
			ThreadID: "thread", Prompt: "Find it", Model: "gpt-5.4", Provider: "openai",
			ReasoningEffort: "medium", AssistantPhases: typed,
		}
		out, err := engine.RunTurn(t.Context(), request)
		if err != nil {
			t.Fatal(err)
		}
		events, err := journal.ListEventsAfter(t.Context(), "thread", 0)
		if err != nil {
			t.Fatal(err)
		}
		messages, err := journal.ListMessages(t.Context(), "thread", 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(messages) != 2 || messages[1].Native == nil {
			t.Fatalf("missing response replay data: %+v", messages)
		}
		request.Prompt = "Continue"
		if _, err := engine.RunTurn(t.Context(), request); err != nil {
			t.Fatal(err)
		}
		return events, messages[1].Native, out.AssistantText
	}

	legacyEvents, legacyReplay, legacyText := run(false)
	typedEvents, typedReplay, typedText := run(true)
	if legacyText != "Checking.One result. Finished." || typedText != "One result. Finished." {
		t.Fatalf("result text: legacy=%q typed=%q", legacyText, typedText)
	}
	legacyFirst, legacyNext, typedFirst, typedNext := <-requests, <-requests, <-requests, <-requests
	if !bytes.Equal(legacyFirst, typedFirst) || !bytes.Equal(legacyNext, typedNext) || !reflect.DeepEqual(legacyReplay, typedReplay) {
		t.Fatal("display mode changed provider requests or native replay")
	}
	if !bytes.Contains(typedNext, []byte(`"encrypted_content":"opaque"`)) || !bytes.Contains(typedNext, []byte(`"phase":"partial_answer"`)) {
		t.Fatal("continuation lost original reasoning or assistant phase")
	}

	var legacyThought, typedThought []any
	for _, event := range legacyEvents {
		if event.Type == schema.EventThinkingDelta {
			legacyThought = append(legacyThought, event.Payload["delta"])
		}
	}
	var phaseEvents []string
	for _, event := range typedEvents {
		switch event.Type {
		case schema.EventThinkingDelta:
			typedThought = append(typedThought, event.Payload["delta"])
		case schema.EventAssistantDelta:
			if phase, _ := event.Payload["assistant_phase"].(string); phase != "" {
				phaseEvents = append(phaseEvents, phase)
			}
			if event.Payload["assistant_phase"] == "commentary" && (event.Payload["projection_op"] != "replace" || event.Payload["text_run_id"] != "intro:0") {
				t.Fatalf("late commentary failed to replace its provisional item: %+v", event)
			}
		}
	}
	if !reflect.DeepEqual(phaseEvents, []string{"commentary", "partial_answer", "final_answer"}) ||
		!reflect.DeepEqual(typedThought, []any{"Public summary"}) ||
		!reflect.DeepEqual(legacyThought, []any{"Public summary", "Private reasoning"}) {
		t.Fatalf("incorrect display events: phases=%v typed=%v legacy=%v", phaseEvents, typedThought, legacyThought)
	}
}
