package openai

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestResponsesInterruptedStream(t *testing.T) {
	const created = "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\n"
	for _, tc := range []struct {
		name, first string
		noRetry     bool
		attempts    int32
		success     bool
	}{
		{"empty", created, false, 2, true},
		{"exhausted", created, false, 2, false},
		{"usage", "data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":10}}}\n\n", false, 1, false},
		{"refused", created, true, 1, false},
		{"output", created + "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n", false, 1, false},
		{"hosted", created + "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"web_search_call\"}}\n\n", false, 1, false},
		{"terminal", codexDone, false, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var count atomic.Int32
			payloads := make(chan []byte, 4)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Error(err)
				}
				payloads <- body
				if count.Add(1) == 1 || tc.name == "exhausted" {
					w.Header().Set(turnStateHeaderKey, "route")
					if tc.noRetry {
						w.Header().Set("x-should-retry", "false")
					}
					w.Header().Set("Content-Length", fmt.Sprint(len(tc.first)+100))
					fmt.Fprint(w, tc.first)
					return
				}
				if r.Header.Get(turnStateHeaderKey) != "route" || r.Header.Get("session_id") != "thread" {
					t.Error("lost routing affinity")
				}
				fmt.Fprint(w, codexDone)
			}))
			defer srv.Close()
			c := New(Config{BaseURL: srv.URL, ProviderID: "codex_oauth", RelayMode: true})
			req := provider.Request{
				Model: DefaultModel, ThreadID: "thread", CacheKey: "thread",
				TurnState:    provider.NewTurnState("thread", 1),
				SystemPrompt: "keep",
				Tools:        []schema.ToolDef{{Name: "lookup"}},
				Messages:     []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "question"}}}},
			}
			got, err := c.Stream(t.Context(), req, nil)
			if (err == nil) != tc.success || count.Load() != tc.attempts || len(got.Requests) != int(tc.attempts) {
				t.Fatalf("requests=%d trace=%d err=%v", count.Load(), len(got.Requests), err)
			}
			if tc.success && (got.Native == nil || len(got.Native.RawItems) != 2 || !strings.Contains(string(got.Native.RawItems[1]), "visible output")) {
				t.Fatal("lost terminal output")
			}
			if tc.attempts == 2 && (!bytes.Equal(<-payloads, <-payloads) || got.Requests[0].Outcome != "stream_error") {
				t.Fatal("retry changed body or misreported attempts")
			}
		})
	}
}
