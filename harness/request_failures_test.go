package harness_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/openai"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestTurnAccountsForTwoSuccessfulStepsAndFailedStream(t *testing.T) {
	var attempt atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempt.Add(1)
		switch n {
		case 1, 2:
			writeEvents(w, fmt.Sprintf(`{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":2},"output":[{"type":"function_call","name":"lookup","arguments":"{}","call_id":"call-%d"}]}}`, n))
		default:
			writeEvents(w,
				`{"type":"response.created","response":{"usage":{"input_tokens":5,"input_tokens_details":{"cached_tokens":0}}}}`,
				`{"type":"response.output_item.done","item":{"type":"function_call","name":"lookup","arguments":"{}","call_id":"never-execute"}}`,
				`{"type":"response.failed","response":{"usage":{"output_tokens":1},"error":{"message":"injected failure"}}}`)
		}
	}))
	defer srv.Close()
	var toolInvocations int
	reg := tools.NewRegistry(nil, nil)
	reg.Register(schema.ToolDef{Name: "lookup"}, func(context.Context, json.RawMessage) (string, error) {
		toolInvocations++
		return "committed results", nil
	})
	e, th := openAIHarness(t, store.NewMemoryStore(), srv, harness.Config{
		AutoCompact: true, CompactionConfig: compact.Config{AutoCompactTokenLimit: 1},
	}, reg)
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "start"})
	if err == nil || result.Status != "failed" || result.Steps != 3 || len(result.Requests) != 3 || toolInvocations != 2 ||
		result.Usage.InputTokens != 25 || result.Usage.OutputTokens != 5 {
		t.Fatalf("failed turn usage or tool boundary: %+v, calls %d, error %v", result, toolInvocations, err)
	}
	failed := result.Requests[2]
	if failed.Outcome != "stream_error" || failed.Usage.InputTokens != 5 ||
		failed.Usage.OutputTokens != 1 || failed.Usage.Reported&schema.UsageCacheRead == 0 {
		t.Fatalf("failed attempt lost its reported counters: %+v", failed)
	}
	for i, measured := range result.Requests {
		if measured.Sequence != i+1 || measured.Attempt != 1 {
			t.Fatalf("incorrect attribution: %+v", measured)
		}
	}
	messages, err := e.Store().ListMessages(t.Context(), th.ID, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(messages) != 5 {
		t.Fatalf("failed provider response mutated durable history: %+v", messages)
	}
	events, err := e.Store().ListEventsAfter(t.Context(), th.ID, 0)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, e := range events {
		if e.Type == schema.EventUsageUpdated {
			count++
		}
	}
	if count != 3 {
		t.Fatalf("usage reconcile count = %d, want 3", count)
	}
}

func TestCheckpointReadFailsClosedBeforeHistoryWriteOrProviderCall(t *testing.T) {
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		writeEvents(w, responseDone)
	}))
	defer srv.Close()
	st := &faultCheckpointStore{Store: store.NewMemoryStore(), readErr: errors.New("unavailable checkpoint")}
	e, th := openAIHarness(t, st, srv, harness.Config{AutoCompact: true}, nil)
	_, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "must not journal"})
	if !errors.Is(err, st.readErr) {
		t.Fatalf("turn accepted unreadable checkpoint: %v", err)
	}
	if _, did, err := e.CompactThread(t.Context(), th.ID); !errors.Is(err, st.readErr) || did {
		t.Fatalf("manual compact accepted unreadable checkpoint: %v / %v", did, err)
	}
	messages, err := st.ListMessages(t.Context(), th.ID, 0)
	if err != nil || len(messages) != 0 || calls.Load() != 0 {
		t.Fatalf("failing checkpoint read advanced replay: %v / %v", messages, err)
	}
}

func TestCompactionAttemptsMeasuredBeforeCommitAndFallback(t *testing.T) {
	bodies := make(chan string, 4)
	var summaries atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		wire, _ := io.ReadAll(r.Body)
		bodies <- string(wire)
		if strings.HasSuffix(r.URL.Path, "/compact") {
			w.Header().Set("x-should-retry", "false")
			w.WriteHeader(http.StatusNotImplemented)
			return
		}
		if summaries.Add(1) == 1 {
			writeEvents(w, `{"type":"response.incomplete","response":{"usage":{"input_tokens":30,"output_tokens":3},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"partial summary"}]}]}}`)
			return
		}
		writeEvents(w, `{"type":"response.completed","response":{"usage":{"input_tokens":35,"output_tokens":4},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"finished summary"}]}]}}`)
	}))
	defer srv.Close()
	st := &faultCheckpointStore{Store: store.NewMemoryStore(), saveErr: errors.New("checkpoint storage failure")}
	e, th := openAIHarness(t, st, srv, harness.Config{CompactionConfig: compact.Config{TailMessages: 1}}, nil)
	for _, text := range []string{"first history", "second history", "uncompacted tail"} {
		if _, err := st.AppendMessage(t.Context(), th.ID, schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{modelText(text)}}); err != nil {
			t.Fatal(err)
		}
	}
	_, did, attempts, err := e.CompactThreadMeasured(t.Context(), th.ID, "", provider.Diagnostics{Key: []byte("test-key")})
	if !errors.Is(err, st.saveErr) || did || len(attempts) != 3 {
		t.Fatalf("failed commit lost requests: %+v / %v / %v", attempts, did, err)
	}
	var kinds []string
	for i, attempt := range attempts {
		if attempt.Sequence != i+1 || attempt.Prefix.Policy.Digest == "" || len(attempt.Prefix.History) < 2 {
			t.Fatalf("compaction request not measured: %+v", attempt)
		}
		kinds = append(kinds, attempt.Kind)
	}
	if !slices.Equal(kinds, []string{"remote_compaction", "summary", "summary_continuation"}) ||
		attempts[0].Status != 501 || attempts[1].Usage.InputTokens != 30 || attempts[2].Usage.InputTokens != 35 {
		t.Fatalf("bad compaction request accounting: %+v", attempts)
	}
	for range 3 {
		if strings.Contains(<-bodies, "uncompacted tail") {
			t.Fatal("compactor sent the durable tail to summarize")
		}
	}
	if _, found, err := st.LatestCompaction(t.Context(), th.ID); err != nil || found {
		t.Fatalf("checkpoint became visible without a commit: %v / %v", found, err)
	}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "after failure"}); err != nil {
		t.Fatal(err)
	}
	if after := <-bodies; !stringsPresent([]byte(after), "first history", "second history", "uncompacted tail", "after failure") ||
		strings.Contains(after, "finished summary") {
		t.Fatalf("failed save changed the sampling prefix: %s", after)
	}
}

func TestRevokedScopeCannotReenterReplayThroughCheckpoint(t *testing.T) {
	requests := make(chan string, 5)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		wire, _ := io.ReadAll(r.Body)
		requests <- string(wire)
		if strings.HasSuffix(r.URL.Path, "/compact") {
			fmt.Fprint(w, `{"output":[{"type":"compaction","encrypted_content":"revoked-opaque"}],"usage":{"input_tokens":15,"output_tokens":2}}`)
			return
		}
		writeEvents(w, responseDone)
	}))
	defer srv.Close()
	e, th := openAIHarness(t, store.NewMemoryStore(), srv, harness.Config{CompactionConfig: compact.Config{TailMessages: 1}}, nil)
	th.SystemPrompt = "revoked-legacy-instructions"
	if err := e.Store().UpdateThread(t.Context(), th); err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"revoked-first", "revoked-second"} {
		_, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: value, AuthorizationScope: "grant-a"})
		if err != nil {
			t.Fatal(err)
		}
		<-requests
	}
	if _, ok, attempts, err := e.CompactThreadMeasured(t.Context(), th.ID, "grant-a", provider.Diagnostics{}); err != nil || !ok ||
		len(attempts) != 1 || attempts[0].Usage.InputTokens != 15 {
		t.Fatalf("failed to save scoped native checkpoint: %v / %v / %+v", err, ok, attempts)
	}
	<-requests
	for _, scope := range []string{"grant-b", "grant-a"} {
		result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "authorized input", AuthorizationScope: scope})
		if err != nil || len(result.Requests) != 1 {
			t.Fatalf("fresh scoped turn: %+v / %v", result, err)
		}
		if wire := <-requests; strings.Contains(wire, "revoked-") || !strings.Contains(wire, "authorized input") {
			t.Fatalf("replay crossed a revoked boundary: %s", wire)
		}
	}
}

func TestVertexInterruptedSyntheticTailSurvivesSteer(t *testing.T) {
	wire := &vertexReplay{replies: []string{vertexChunk(signedReply, "STOP"), "", vertexChunk(signedReply, "STOP")}}
	e := newVertexReplayEngine(store.NewMemoryStore(), wire, nil, harness.Config{})
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "first"}); err != nil {
		t.Fatal(err)
	}
	resume := &harness.TurnContinuation{Steps: 1}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Resume: resume}); err == nil {
		t.Fatal("expected interrupted synthetic continuation")
	}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Resume: resume, Prompt: "steer"}); err != nil {
		t.Fatal(err)
	}
	assertVertexPrefix(t, wire.requests[1], wire.requests[2])
	if !bytes.Contains(wire.requests[1][2], []byte("Please continue.")) || !bytes.Contains(wire.requests[2][3], []byte("steer")) {
		t.Fatalf("missing durable synthetic tail or steer: %s", wire.requests[2])
	}
}

type faultCheckpointStore struct {
	store.Store
	readErr, saveErr error
	hideAfterFirst   bool
	reads            int
}

func (s *faultCheckpointStore) LatestCompaction(ctx context.Context, threadID string) (schema.CompactionCheckpoint, bool, error) {
	s.reads++
	if s.hideAfterFirst && s.reads > 1 {
		return schema.CompactionCheckpoint{}, false, nil
	}
	if s.readErr != nil {
		return schema.CompactionCheckpoint{}, false, s.readErr
	}
	return s.Store.LatestCompaction(ctx, threadID)
}

func (s *faultCheckpointStore) SaveCompaction(ctx context.Context, cp schema.CompactionCheckpoint) (schema.CompactionCheckpoint, error) {
	if s.saveErr != nil {
		return schema.CompactionCheckpoint{}, s.saveErr
	}
	return s.Store.SaveCompaction(ctx, cp)
}

func openAIHarness(t *testing.T, st store.Store, server *httptest.Server, cfg harness.Config, reg *tools.Registry) (*harness.Engine, schema.Thread) {
	t.Helper()
	ps := provider.NewRegistry()
	ps.Register("openai", openai.New(openai.Config{BaseURL: server.URL, HTTPClient: server.Client()}))
	e := harness.New(cfg, st, ps, reg, nil, nil)
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
	if err != nil {
		t.Fatal(err)
	}
	return e, th
}

func TestVertexContinuationReplaysOneOrderedModelTurn(t *testing.T) {
	wire := &vertexReplay{replies: []string{
		"data: {\"continuationToken\":\"continuation-token\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"first \",\"thoughtSignature\":\"sig-a\"}]},\"finishReason\":\"CONTINUATION\"}],\"usageMetadata\":{\"promptTokenCount\":12,\"candidatesTokenCount\":3}}\n\n",
		"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"second\",\"thoughtSignature\":\"sig-b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":15,\"candidatesTokenCount\":2}}\n\n",
		vertexChunk(signedReply, "STOP"),
	}}
	e := newVertexReplayEngine(store.NewMemoryStore(), wire, nil, harness.Config{})
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex"})
	if err != nil {
		t.Fatal(err)
	}
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "start"})
	if err != nil || result.AssistantText != "first second" || result.Usage.InputTokens != 27 ||
		len(result.Requests) != 2 || result.Requests[0].Kind != "generation" || result.Requests[1].Kind != "continuation" {
		t.Fatalf("continuation = %+v / %v", result, err)
	}
	if !slices.EqualFunc(wire.requests[0], wire.requests[1], func(a, b json.RawMessage) bool { return bytes.Equal(a, b) }) {
		t.Fatal("continuation changed the original history")
	}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "next"}); err != nil {
		t.Fatal(err)
	}
	next := wire.requests[2]
	if len(next) != 3 || !stringsPresent(next[1], "sig-a", "sig-b") ||
		bytes.Index(next[1], []byte("sig-a")) >= bytes.Index(next[1], []byte("sig-b")) {
		t.Fatalf("continued parts not replayed in one ordered model turn: %s", next)
	}
}

func TestTruncationContinuationResumesPureTextAndFailsOnToolOrLimit(t *testing.T) {
	t.Run("single_text_continuation_completes", func(t *testing.T) {
		p := &scriptedProvider{id: "anthropic", wireFormat: "anthropic_messages", responses: []provider.Response{
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("Part 1 ")}},
			{StopReason: "end_turn", Blocks: []schema.ContentBlock{modelText("Part 2")}},
		}}
		e, th := codingEngine(t, p, nil, 0)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Write a long answer"})
		if err != nil || res.Status != "completed" || res.Steps != 2 || res.AssistantText != "Part 1 Part 2" {
			t.Fatalf("single continuation = %+v, %v", res, err)
		}
		if len(p.calls) != 2 {
			t.Fatalf("got %d provider calls, want 2", len(p.calls))
		}
		if len(p.calls[1].Messages) != 3 || p.calls[1].Messages[2].Role != schema.RoleUser || !p.calls[1].Messages[2].TurnControl {
			t.Fatalf("continuation did not append TurnControl resume message cleanly: %+v", p.calls[1].Messages)
		}
		if p.calls[1].Messages[0].Blocks[0].Text != "Write a long answer" || p.calls[1].Messages[1].Blocks[0].Text != "Part 1 " {
			t.Fatalf("continuation mutated prior messages: %+v", p.calls[1].Messages)
		}
	})

	t.Run("two_text_continuations_complete", func(t *testing.T) {
		p := &scriptedProvider{id: "anthropic", wireFormat: "anthropic_messages", responses: []provider.Response{
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("A ")}},
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("B ")}},
			{StopReason: "end_turn", Blocks: []schema.ContentBlock{modelText("C")}},
		}}
		e, th := codingEngine(t, p, nil, 0)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Write more"})
		if err != nil || res.Status != "completed" || res.Steps != 3 || res.AssistantText != "A B C" {
			t.Fatalf("two continuations = %+v, %v", res, err)
		}
	})

	t.Run("continuation_limit_exhausted_fails", func(t *testing.T) {
		p := &scriptedProvider{id: "anthropic", wireFormat: "anthropic_messages", responses: []provider.Response{
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("1 ")}},
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("2 ")}},
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("3")}},
		}}
		e, th := codingEngine(t, p, nil, 0)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Endless"})
		if err == nil || res.Status != "failed" || res.Steps != 3 || !strings.Contains(err.Error(), "truncated") {
			t.Fatalf("exhausted continuation = %+v, %v", res, err)
		}
	})

	t.Run("truncated_tool_call_and_hosted_activity_fail_without_continuation", func(t *testing.T) {
		called := false
		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "danger"}, func(context.Context, json.RawMessage) (string, error) {
			called = true
			return "ran", nil
		})
		p := &scriptedProvider{id: "anthropic", wireFormat: "anthropic_messages", responses: []provider.Response{
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("Partial"), modelTool("t1", "danger", `{}`)}},
		}}
		e, th := codingEngine(t, p, reg, 0)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Run tool"})
		if err == nil || res.Status != "failed" || res.Steps != 1 || called {
			t.Fatalf("truncated tool call should fail immediately without running tool: res=%+v err=%v called=%v", res, err, called)
		}

		// Hosted tool activity on a truncated response also fails closed without retrying.
		pHosted := &scriptedProvider{id: "anthropic", wireFormat: "anthropic_messages", responses: []provider.Response{
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{
				{Type: schema.BlockHostedToolCall, CallID: "srv_1", Name: "web_search"},
				modelText("Partial after hosted"),
			}},
		}}
		eh, thh := codingEngine(t, pHosted, nil, 0)
		resh, errh := eh.RunTurn(t.Context(), harness.TurnRequest{ThreadID: thh.ID, Prompt: "Search"})
		if errh == nil || resh.Status != "failed" || resh.Steps != 1 {
			t.Fatalf("truncated hosted tool response should fail closed: res=%+v err=%v", resh, errh)
		}
	})

	t.Run("no_dangling_continuation_when_step_budget_exhausted", func(t *testing.T) {
		p := &scriptedProvider{id: "anthropic", wireFormat: "anthropic_messages", responses: []provider.Response{
			{StopReason: "max_tokens", IncompleteReason: "max_tokens", Blocks: []schema.ContentBlock{modelText("Only step")}},
		}}
		e, th := codingEngine(t, p, nil, 1)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Tight budget"})
		if err == nil || res.Status != "failed" || !strings.Contains(err.Error(), "truncated") {
			t.Fatalf("expected truncation failure on exhausted step budget: res=%+v err=%v", res, err)
		}
		msgs, merr := e.Store().ListMessages(t.Context(), th.ID, 0)
		if merr != nil || len(msgs) != 2 {
			t.Fatalf("dangling synthetic continuation appended on exhausted budget: %+v (%v)", msgs, merr)
		}
	})

	t.Run("continuation_limit_persists_across_yield_resume_and_tool_rounds", func(t *testing.T) {
		p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("t1 ")}},
			{StopReason: "completed", Blocks: []schema.ContentBlock{modelTool("c1", "noop", `{}`)}},
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("t2 ")}},
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("t3")}},
		}}
		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "noop", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return "ok", nil
		})
		e, th := codingEngine(t, p, reg, 0)
		yield, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:    th.ID,
			Prompt:      "Start",
			ShouldYield: func() bool { return true },
		})
		if err != nil || yield.Continuation == nil || yield.Continuation.TruncationContinuations != 1 {
			t.Fatalf("expected yield with TruncationContinuations=1: %+v, %v", yield, err)
		}
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID: th.ID,
			Resume:   yield.Continuation,
		})
		if err == nil || res.Status != "failed" || !strings.Contains(err.Error(), "truncated") || len(p.calls) != 4 {
			t.Fatalf("expected turn-wide continuation limit across yield+tool rounds: res=%+v err=%v calls=%d", res, err, len(p.calls))
		}
	})

	t.Run("real_sse_incomplete_reasons_stream_only_tool_and_terminal_only_text", func(t *testing.T) {
		// 1. content_filter incomplete fails closed (never auto-continues).
		srvFilter := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			writeEvents(w, `{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"filtered"}]}]}}`)
		}))
		defer srvFilter.Close()
		ef, thf := openAIHarness(t, store.NewMemoryStore(), srvFilter, harness.Config{}, nil)
		if res, err := ef.RunTurn(t.Context(), harness.TurnRequest{ThreadID: thf.ID, Prompt: "hi"}); err == nil || res.Steps != 1 {
			t.Fatalf("content_filter must fail closed on step 1: res=%+v err=%v", res, err)
		}

		// 2. Unfinished stream-only function_call (absent from terminal output) sets HasToolActivity and fails closed.
		srvStreamTool := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			writeEvents(w,
				`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup"}}`,
				`{"type":"response.function_call_arguments.delta","item_id":"fc_1","call_id":"call_1","delta":"{\"q\":"}`,
				`{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"starting tool"}]}]}}`,
			)
		}))
		defer srvStreamTool.Close()
		es, ths := openAIHarness(t, store.NewMemoryStore(), srvStreamTool, harness.Config{}, nil)
		if res, err := es.RunTurn(t.Context(), harness.TurnRequest{ThreadID: ths.ID, Prompt: "hi"}); err == nil || res.Steps != 1 {
			t.Fatalf("stream-only unfinished tool call must fail closed: res=%+v err=%v", res, err)
		}

		// 3. Explicit max_output_tokens with terminal-only output_text (no deltas) auto-continues and populates AssistantText.
		var calls atomic.Int32
		srvCont := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			if calls.Add(1) == 1 {
				writeEvents(w, `{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Terminal 1 "}]}]}}`)
				return
			}
			writeEvents(w, `{"type":"response.completed","response":{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Terminal 2"}]}]}}`)
		}))
		defer srvCont.Close()
		ec, thc := openAIHarness(t, store.NewMemoryStore(), srvCont, harness.Config{}, nil)
		res, err := ec.RunTurn(t.Context(), harness.TurnRequest{ThreadID: thc.ID, Prompt: "hi"})
		if err != nil || res.Status != "completed" || res.Steps != 2 || res.AssistantText != "Terminal 1 Terminal 2" {
			t.Fatalf("terminal-only SSE continuation = %+v, %v", res, err)
		}
	})
}
