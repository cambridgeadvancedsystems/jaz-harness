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
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/anthropic"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/gemini"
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

		// 3. Explicit max_output_tokens with streamed prefix + terminal-only suffix auto-continues, reconciles full text, and publishes missing delta events.
		var calls atomic.Int32
		srvCont := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			if calls.Add(1) == 1 {
				writeEvents(w,
					`{"type":"response.output_text.delta","delta":"Part "}`,
					`{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Part 1 "}]}]}}`,
				)
				return
			}
			writeEvents(w, `{"type":"response.completed","response":{"status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Part 2"}]}]}}`)
		}))
		defer srvCont.Close()
		ec, thc := openAIHarness(t, store.NewMemoryStore(), srvCont, harness.Config{}, nil)
		res, err := ec.RunTurn(t.Context(), harness.TurnRequest{ThreadID: thc.ID, Prompt: "hi"})
		if err != nil || res.Status != "completed" || res.Steps != 2 || res.AssistantText != "Part 1 Part 2" {
			t.Fatalf("mixed streamed+terminal SSE continuation = %+v, %v", res, err)
		}
		evs, err := ec.Store().ListEventsAfter(t.Context(), thc.ID, 0)
		if err != nil {
			t.Fatal(err)
		}
		var deltaJoined strings.Builder
		for _, ev := range evs {
			if ev.Type == schema.EventAssistantDelta {
				if s, ok := ev.Payload["delta"].(string); ok {
					deltaJoined.WriteString(s)
				}
			}
		}
		if deltaJoined.String() != "Part 1 Part 2" {
			t.Fatalf("published assistant deltas = %q, want %q", deltaJoined.String(), "Part 1 Part 2")
		}

		// 4. Responses mcp_call / file_search_call on a truncated stream fails closed.
		srvMCP := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			writeEvents(w,
				`{"type":"response.output_item.added","item":{"type":"mcp_call","id":"mc_1","name":"jira_list"}}`,
				`{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"checking jira"}]}]}}`,
			)
		}))
		defer srvMCP.Close()
		em, thm := openAIHarness(t, store.NewMemoryStore(), srvMCP, harness.Config{}, nil)
		if res, err := em.RunTurn(t.Context(), harness.TurnRequest{ThreadID: thm.ID, Prompt: "hi"}); err == nil || res.Steps != 1 {
			t.Fatalf("mcp_call stream activity must fail closed: res=%+v err=%v", res, err)
		}

		// 5. Responses compaction aliases (compaction_summary, context_compaction) persist durable checkpoints cleanly.
		for _, alias := range []string{"compaction_summary", "context_compaction"} {
			srvAlias := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				writeEvents(w, fmt.Sprintf(`{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":40},"output":[{"type":"%s","encrypted_content":"enc_%s"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"after %s"}]}]}}`, alias, alias, alias))
			}))
			ea, tha := openAIHarness(t, store.NewMemoryStore(), srvAlias, harness.Config{}, nil)
			resA, errA := ea.RunTurn(t.Context(), harness.TurnRequest{ThreadID: tha.ID, Prompt: "keep alias"})
			srvAlias.Close()
			if errA != nil || !resA.Compacted || resA.AssistantText != "after "+alias {
				t.Fatalf("responses alias %q turn = %+v, %v", alias, resA, errA)
			}
			cpA, foundA, errA := ea.Store().LatestCompaction(t.Context(), tha.ID)
			if errA != nil || !foundA || !strings.Contains(string(cpA.OpaqueItem), "enc_"+alias) || strings.TrimSpace(cpA.SummaryText) == "" {
				t.Fatalf("responses alias %q checkpoint invalid: %+v found=%v err=%v", alias, cpA, foundA, errA)
			}
		}
	})

	t.Run("anthropic_sse_interrupted_and_null_compaction_preserve_history_while_completed_compaction_commits", func(t *testing.T) {
		runAnthropicSSE := func(t *testing.T, replies []string) (*harness.Engine, schema.Thread, harness.TurnResult, error) {
			t.Helper()
			var n atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				idx := int(n.Add(1)) - 1
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, replies[idx])
			}))
			t.Cleanup(srv.Close)
			ps := provider.NewRegistry()
			ps.Register("anthropic", anthropic.New(anthropic.Config{BaseURL: srv.URL, APIKey: "k", HTTPClient: srv.Client()}))
			st := store.NewMemoryStore()
			e := harness.New(harness.Config{NativeServerCompaction: true}, st, ps, nil, nil, nil)
			th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "anthropic", Model: "claude-sonnet-4-6"})
			if err != nil {
				t.Fatal(err)
			}
			res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "keep history"})
			return e, th, res, err
		}

		// Interrupted compaction (no content_block_stop) + max_tokens must NOT commit checkpoint.
		e1, th1, _, err1 := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"half summary\"}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":5}}\n\n",
		})
		if err1 == nil {
			t.Fatal("expected truncation error for interrupted compaction")
		}
		if _, found, err := e1.Store().LatestCompaction(t.Context(), th1.ID); err != nil || found {
			t.Fatalf("interrupted compaction must not commit checkpoint: found=%v err=%v", found, err)
		}

		// Explicit null compaction + max_tokens must NOT commit checkpoint.
		e2, th2, _, err2 := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m2\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\",\"content\":null}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":5}}\n\n",
		})
		if err2 == nil {
			t.Fatal("expected truncation error for null compaction")
		}
		if _, found, err := e2.Store().LatestCompaction(t.Context(), th2.ID); err != nil || found {
			t.Fatalf("null compaction must not commit checkpoint: found=%v err=%v", found, err)
		}

		// Completed compaction (content_block_stop + non-empty) + truncated text commits checkpoint AND auto-continues cleanly.
		e3, th3, res3, err3 := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m3\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"Valid summary.\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"After compact \"}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":10}}\n\n",
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m4\",\"usage\":{\"input_tokens\":20}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"done.\"}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n",
		})
		if err3 != nil || !res3.Compacted || res3.AssistantText != "After compact done." {
			t.Fatalf("completed compaction + truncated text = %+v, %v", res3, err3)
		}
		if cp, found, err := e3.Store().LatestCompaction(t.Context(), th3.ID); err != nil || !found || cp.SummaryText != "Valid summary." {
			t.Fatalf("completed compaction checkpoint missing: %+v found=%v err=%v", cp, found, err)
		}

		// Valid compaction followed by an incomplete second compaction on max_tokens commits ONLY the valid earlier block.
		e4, th4, res4, err4 := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m5\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"Valid first.\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Mid \"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":1}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"Half second\"}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":10}}\n\n",
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m6\",\"usage\":{\"input_tokens\":20}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"done.\"}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n",
		})
		if err4 != nil || !res4.Compacted || res4.AssistantText != "Mid done." {
			t.Fatalf("valid-then-incomplete compaction = %+v, %v", res4, err4)
		}
		if cp, found, err := e4.Store().LatestCompaction(t.Context(), th4.ID); err != nil || !found || cp.SummaryText != "Valid first." {
			t.Fatalf("valid-then-incomplete committed wrong checkpoint: %+v found=%v err=%v", cp, found, err)
		}

		// Valid compaction followed by a null compaction on end_turn commits ONLY the valid earlier block.
		e5, th5, res5, err5 := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m7\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"Valid before null.\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"compaction\",\"content\":null}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":1}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"text\",\"text\":\"Kept text.\"}}\n\n" +
				"data: {\"type\":\"content_block_stop\",\"index\":2}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":10}}\n\n",
		})
		if err5 != nil || !res5.Compacted || res5.AssistantText != "Kept text." {
			t.Fatalf("valid-then-null compaction = %+v, %v", res5, err5)
		}
		if cp, found, err := e5.Store().LatestCompaction(t.Context(), th5.ID); err != nil || !found || cp.SummaryText != "Valid before null." {
			t.Fatalf("valid-then-null committed wrong checkpoint: %+v found=%v err=%v", cp, found, err)
		}

		// Lone content:null with stop_reason:compaction retains original history and resumes cleanly with compaction disabled.
		reqBodies := make(chan string, 2)
		var callCount atomic.Int32
		srvNullPause := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			reqBodies <- string(raw)
			w.Header().Set("Content-Type", "text/event-stream")
			if callCount.Add(1) == 1 {
				fmt.Fprint(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m8\",\"usage\":{\"input_tokens\":50}}}\n\n"+
					"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\",\"content\":null}}\n\n"+
					"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
					"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"compaction\"},\"usage\":{\"output_tokens\":2}}\n\n")
				return
			}
			fmt.Fprint(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m9\",\"usage\":{\"input_tokens\":50}}}\n\n"+
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Resumed with original history.\"}}\n\n"+
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n")
		}))
		defer srvNullPause.Close()
		psNP := provider.NewRegistry()
		psNP.Register("anthropic", anthropic.New(anthropic.Config{BaseURL: srvNullPause.URL, APIKey: "k", HTTPClient: srvNullPause.Client()}))
		eNP := harness.New(harness.Config{NativeServerCompaction: true}, store.NewMemoryStore(), psNP, nil, nil, nil)
		thNP, err := eNP.CreateThread(t.Context(), schema.Thread{Provider: "anthropic", Model: "claude-sonnet-4-6"})
		if err != nil {
			t.Fatal(err)
		}
		resNP, errNP := eNP.RunTurn(t.Context(), harness.TurnRequest{ThreadID: thNP.ID, Prompt: "keep original history"})
		srvNullPause.Close()
		if errNP != nil || resNP.Status != "completed" || resNP.Compacted || resNP.AssistantText != "Resumed with original history." {
			t.Fatalf("null-only compaction pause = %+v, %v", resNP, errNP)
		}
		if _, found, err := eNP.Store().LatestCompaction(t.Context(), thNP.ID); err != nil || found {
			t.Fatalf("null-only compaction pause must not commit checkpoint: found=%v err=%v", found, err)
		}
		<-reqBodies // first request
		secondReq := <-reqBodies
		if !strings.Contains(secondReq, "keep original history") || strings.Contains(secondReq, "context_management") {
			t.Fatalf("null-only compaction resume did not retain original history with compaction disabled: %s", secondReq)
		}

		// Non-max_tokens (end_turn) and implicit-incomplete (message_stop without stop_reason) unstopped compaction blocks NEVER commit checkpoints.
		eUnstoppedEnd, thUnstoppedEnd, resUE, errUE := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m10\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"unstopped end_turn summary\"}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"normal reply\"}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
		})
		if errUE != nil || resUE.Compacted || resUE.AssistantText != "normal reply" {
			t.Fatalf("unstopped end_turn compaction = %+v, %v", resUE, errUE)
		}
		if _, found, err := eUnstoppedEnd.Store().LatestCompaction(t.Context(), thUnstoppedEnd.ID); err != nil || found {
			t.Fatalf("unstopped end_turn compaction must not commit checkpoint: found=%v err=%v", found, err)
		}

		eImplicitInc, thImplicitInc, _, errII := runAnthropicSSE(t, []string{
			"data: {\"type\":\"message_start\",\"message\":{\"id\":\"m11\",\"usage\":{\"input_tokens\":50}}}\n\n" +
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\"}}\n\n" +
				"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"compaction_delta\",\"content\":\"implicit incomplete summary\"}}\n\n" +
				"data: {\"type\":\"message_stop\"}\n\n",
		})
		if errII == nil {
			t.Fatal("expected truncation error for implicit incomplete stream")
		}
		if _, found, err := eImplicitInc.Store().LatestCompaction(t.Context(), thImplicitInc.ID); err != nil || found {
			t.Fatalf("implicit incomplete unstopped compaction must not commit checkpoint: found=%v err=%v", found, err)
		}

		// Repeated null-only compaction pause across a yield boundary fails closed on the 2nd call (no checkpoint, no 3rd call).
		var repeatCalls atomic.Int32
		srvRepeatNull := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			repeatCalls.Add(1)
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m12\",\"usage\":{\"input_tokens\":50}}}\n\n"+
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"compaction\",\"content\":null}}\n\n"+
				"data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"compaction\"},\"usage\":{\"output_tokens\":2}}\n\n")
		}))
		defer srvRepeatNull.Close()
		psRN := provider.NewRegistry()
		psRN.Register("anthropic", anthropic.New(anthropic.Config{BaseURL: srvRepeatNull.URL, APIKey: "k", HTTPClient: srvRepeatNull.Client()}))
		eRN := harness.New(harness.Config{NativeServerCompaction: true}, store.NewMemoryStore(), psRN, nil, nil, nil)
		thRN, err := eRN.CreateThread(t.Context(), schema.Thread{Provider: "anthropic", Model: "claude-sonnet-4-6"})
		if err != nil {
			t.Fatal(err)
		}
		yRN, err := eRN.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:    thRN.ID,
			Prompt:      "repeat null pause",
			ShouldYield: func() bool { return true },
		})
		if err != nil || yRN.Continuation == nil || !yRN.Continuation.DeclinedServerCompaction {
			t.Fatalf("expected yield carrying DeclinedServerCompaction=true: %+v, %v", yRN, err)
		}
		resRN, errRN := eRN.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID: thRN.ID,
			Resume:   yRN.Continuation,
		})
		srvRepeatNull.Close()
		if errRN == nil || resRN.Status != "failed" || repeatCalls.Load() != 2 {
			t.Fatalf("repeated null compaction pause across yield must fail closed on 2nd call: res=%+v err=%v calls=%d", resRN, errRN, repeatCalls.Load())
		}
		if _, found, err := eRN.Store().LatestCompaction(t.Context(), thRN.ID); err != nil || found {
			t.Fatalf("repeated null pause must not commit checkpoint: found=%v err=%v", found, err)
		}
	})

	t.Run("gemini_interactions_stream_only_tool_call_omitted_from_terminal_steps_fails_closed", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"name\":\"lookup\"}}\n\n")
			fmt.Fprint(w, "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"int_1\",\"model\":\"gemini-4-neon\",\"status\":\"max_tokens\",\"steps\":[{\"type\":\"model_output\",\"content\":[{\"type\":\"text\",\"text\":\"partial\"}]}]}}\n\n")
		}))
		defer srv.Close()

		ps := provider.NewRegistry()
		ps.Register("vertex", gemini.New(gemini.Config{
			ProviderID: "vertex",
			Mode:       gemini.ModeVertex,
			Surface:    gemini.SurfaceInteractions,
			BaseURL:    srv.URL,
			APIKey:     "relay",
			RelayMode:  true,
			HTTPClient: srv.Client(),
		}))
		e := harness.New(harness.Config{}, store.NewMemoryStore(), ps, nil, nil, nil)
		th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex", Model: "gemini-4-neon"})
		if err != nil {
			t.Fatal(err)
		}
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "hi"})
		if err == nil || res.Steps != 1 {
			t.Fatalf("interactions stream-only tool call must fail closed: res=%+v err=%v", res, err)
		}
	})

	t.Run("yield_plus_auto_compact_tail_1_preserves_partial_text_and_steps_only_fallback_enforces_cap", func(t *testing.T) {
		p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("Partial 1 ")}, Usage: schema.Usage{InputTokens: 5000}},
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("Partial 2 ")}, Usage: schema.Usage{InputTokens: 5000}},
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("Partial 3")}, Usage: schema.Usage{InputTokens: 5000}},
		}}
		providers := provider.NewRegistry()
		providers.Register("openai", p)
		st := store.NewMemoryStore()
		e := harness.New(harness.Config{
			AutoCompact:      true,
			CompactionConfig: compact.Config{AutoCompactTokenLimit: 1, TailMessages: 1},
		}, st, providers, nil, nil, nil)
		th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		// Yield immediately after first truncation continuation is queued.
		y1, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:    th.ID,
			Prompt:      "Start",
			ShouldYield: func() bool { return true },
		})
		if err != nil || y1.Continuation == nil {
			t.Fatalf("first yield = %+v, %v", y1, err)
		}
		// Resume with Steps-only continuation (simulating lease crash / Cloud fallback dropping TruncationContinuations).
		y2, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:    th.ID,
			Resume:      &harness.TurnContinuation{Steps: y1.Continuation.Steps, LastInputTokens: 5000},
			ShouldYield: func() bool { return true },
		})
		if err != nil || y2.Continuation == nil || y2.Compacted {
			t.Fatalf("second yield should skip AutoCompact on pending truncation resume: %+v, %v", y2, err)
		}
		// Partial 1 must still be visible verbatim in step 2 (not summarized away by AutoCompact!).
		if !strings.Contains(p.calls[1].Messages[1].Blocks[0].Text, "Partial 1 ") {
			t.Fatalf("AutoCompact destroyed partial text before resume: %+v", p.calls[1].Messages)
		}
		// Third truncation with Steps-only fallback must still hit durable epoch limit of 2 and fail closed!
		res3, err3 := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID: th.ID,
			Resume:   &harness.TurnContinuation{Steps: y2.Continuation.Steps},
		})
		if err3 == nil || res3.Status != "failed" || len(p.calls) != 3 {
			t.Fatalf("durable epoch truncation cap did not hold across Steps-only fallback: res=%+v err=%v calls=%d", res3, err3, len(p.calls))
		}

		// Queued steer appended on Resume must NOT mask an unsampled truncation_resume marker before AutoCompact(TailMessages=1).
		pSteer := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{StopReason: "max_output_tokens", IncompleteReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("Steer partial ")}, Usage: schema.Usage{InputTokens: 5000}},
			{StopReason: "completed", Blocks: []schema.ContentBlock{modelText("and concluded.")}, Usage: schema.Usage{InputTokens: 5000}},
		}}
		psSteer := provider.NewRegistry()
		psSteer.Register("openai", pSteer)
		eSteer := harness.New(harness.Config{
			AutoCompact:      true,
			CompactionConfig: compact.Config{AutoCompactTokenLimit: 1, TailMessages: 1},
		}, store.NewMemoryStore(), psSteer, nil, nil, nil)
		thSteer, err := eSteer.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		ys, err := eSteer.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:    thSteer.ID,
			Prompt:      "Begin",
			ShouldYield: func() bool { return true },
		})
		if err != nil || ys.Continuation == nil {
			t.Fatalf("steer yield = %+v, %v", ys, err)
		}
		finalSteer, err := eSteer.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID: thSteer.ID,
			Prompt:   "Also add conclusion",
			Resume:   &harness.TurnContinuation{Steps: ys.Continuation.Steps, LastInputTokens: 5000},
		})
		if err != nil || finalSteer.Compacted || finalSteer.Status != "completed" {
			t.Fatalf("steered resume should skip AutoCompact until truncation_resume is sampled: %+v, %v", finalSteer, err)
		}
		if len(pSteer.calls[1].Messages) < 4 ||
			!strings.Contains(pSteer.calls[1].Messages[1].Blocks[0].Text, "Steer partial ") ||
			pSteer.calls[1].Messages[len(pSteer.calls[1].Messages)-1].Blocks[0].Text != "Also add conclusion" {
			t.Fatalf("steered resume lost partial text or steer input: %+v", pSteer.calls[1].Messages)
		}

		// Authoritative non-zero SampledThroughSeq preceding a truncation_resume marker is NOT overridden by msg.Seq > markerSeq.
		pCursor := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{StopReason: "completed", Blocks: []schema.ContentBlock{modelText("finished")}},
		}}
		psCursor := provider.NewRegistry()
		psCursor.Register("openai", pCursor)
		stCursor := store.NewMemoryStore()
		eCursor := harness.New(harness.Config{
			AutoCompact:      true,
			CompactionConfig: compact.Config{AutoCompactTokenLimit: 1, TailMessages: 1},
		}, stCursor, psCursor, nil, nil, nil)
		thCursor, err := eCursor.CreateThread(t.Context(), schema.Thread{Provider: "openai", TurnEpoch: 1})
		if err != nil {
			t.Fatal(err)
		}
		m1, _ := stCursor.AppendMessage(t.Context(), thCursor.ID, schema.Message{TurnEpoch: 1, Role: schema.RoleUser, Blocks: []schema.ContentBlock{modelText("Goal")}})
		_, _ = stCursor.AppendMessage(t.Context(), thCursor.ID, schema.Message{TurnEpoch: 1, Role: schema.RoleAssistant, SampledThroughSeq: m1.Seq, Blocks: []schema.ContentBlock{modelText("Partial A ")}})
		_, _ = stCursor.AppendMessage(t.Context(), thCursor.ID, schema.Message{TurnEpoch: 1, Role: schema.RoleUser, TurnControl: true, TurnControlKind: "truncation_resume", Blocks: []schema.ContentBlock{modelText("continue")}})
		// Later assistant message whose explicit SampledThroughSeq still precedes the marker (m1.Seq < marker.Seq).
		_, _ = stCursor.AppendMessage(t.Context(), thCursor.ID, schema.Message{TurnEpoch: 1, Role: schema.RoleAssistant, SampledThroughSeq: m1.Seq, Blocks: []schema.ContentBlock{modelText("Earlier cursor shard")}})
		resCursor, errCursor := eCursor.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID: thCursor.ID,
			Resume:   &harness.TurnContinuation{Steps: 1, LastInputTokens: 5000},
		})
		if errCursor != nil || resCursor.Compacted {
			t.Fatalf("assistant with SampledThroughSeq preceding marker must keep pendingResume=true: %+v, %v", resCursor, errCursor)
		}
	})
}
