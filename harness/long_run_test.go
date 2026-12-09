package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestLongTurnStepBudgetIsOptIn(t *testing.T) {
	const rounds = 130
	for _, test := range []struct {
		name     string
		maxSteps int
		cancelAt int
		yieldAt  int
	}{
		{name: "default"},
		{name: "configured", maxSteps: 47},
		{name: "cancel", cancelAt: 53},
		{name: "resume", yieldAt: 65},
	} {
		t.Run(test.name, func(t *testing.T) {
			p := &scriptedProvider{id: "openai"}
			for i := range rounds {
				p.responses = append(p.responses, provider.Response{
					Blocks: []schema.ContentBlock{modelTool(fmt.Sprint(i), "check", "{}")},
				})
			}
			p.responses = append(p.responses, provider.Response{Blocks: []schema.ContentBlock{modelText("done")}})
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			executed := 0
			reg := tools.NewRegistry(nil, nil)
			reg.Register(schema.ToolDef{Name: "check", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
				executed++
				if executed == test.cancelAt {
					cancel()
				}
				return "verified", nil
			})
			e, th := codingEngine(t, p, reg, test.maxSteps)
			req := harness.TurnRequest{ThreadID: th.ID, Prompt: "verify"}
			if test.yieldAt > 0 {
				req.ShouldYield = func() bool { return executed >= test.yieldAt }
			}
			got, err := e.RunTurn(ctx, req)
			switch {
			case test.maxSteps > 0:
				if err == nil || !strings.Contains(err.Error(), "maximum step budget (47)") || executed != 47 {
					t.Fatalf("configured budget: result=%+v executed=%d err=%v", got, executed, err)
				}
				return
			case test.cancelAt > 0:
				if !errors.Is(err, context.Canceled) || got.Status != "interrupted" || executed != test.cancelAt {
					t.Fatalf("cancelled: result=%+v executed=%d err=%v", got, executed, err)
				}
				return
			case test.yieldAt > 0:
				if err != nil || got.Continuation == nil || executed != test.yieldAt {
					t.Fatalf("yielded: result=%+v executed=%d err=%v", got, executed, err)
				}
				epoch := got.TurnEpoch
				got, err = e.RunTurn(ctx, harness.TurnRequest{ThreadID: th.ID, Resume: got.Continuation})
				if got.TurnEpoch != epoch {
					t.Fatalf("resume changed epoch from %d to %d", epoch, got.TurnEpoch)
				}
			}
			if err != nil || got.Status != "completed" || got.AssistantText != "done" || executed != rounds {
				t.Fatalf("completed: result=%+v executed=%d err=%v", got, executed, err)
			}
			last := p.calls[rounds].Messages
			if len(last) != 1+2*rounds || last[len(last)-1].Blocks[0].Output != "verified" {
				t.Fatalf("final provider request did not include all %d tool results", rounds)
			}
			events, err := e.Store().ListEventsAfter(t.Context(), th.ID, 0)
			if err != nil {
				t.Fatal(err)
			}
			starts := 0
			for _, event := range events {
				if event.Type == schema.EventTurnStarted {
					starts++
				}
			}
			if starts != 1 {
				t.Fatalf("got %d turn-start events, want one", starts)
			}
		})
	}
}

func TestRenewalPreservesTheNativeCompactionReset(t *testing.T) {
	p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
		{Blocks: []schema.ContentBlock{modelTool("tool", "search_tools", `{"query":"read"}`)}},
		{
			Blocks: []schema.ContentBlock{{Type: schema.BlockCompaction, Text: "Durable summary"}},
			Usage:  schema.Usage{InputTokens: 4000}, StopReason: "compaction",
		},
		{Blocks: []schema.ContentBlock{modelText("resumed")}},
	}}
	e, th := codingEngine(t, p, nil, 0)
	first, err := e.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID, Prompt: "Compact this turn",
		ShouldYield: func() bool { return len(p.calls) == 2 },
	})
	if err != nil || first.Continuation == nil || first.Continuation.Steps != 2 || first.Continuation.LastInputTokens != 0 {
		t.Fatalf("checkpoint did not carry the compaction reset: %+v, %v", first, err)
	}
	final, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Resume: first.Continuation})
	if err != nil || final.AssistantText != "resumed" || len(p.calls) != 3 {
		t.Fatalf("did not resume from the compaction boundary: %+v, %v", final, err)
	}
	last := p.calls[2].Messages
	if len(last) < 2 || last[0].Blocks[0].Type != schema.BlockCompaction || last[1].Blocks[0].Text != "Continue." {
		t.Fatalf("resumed without the persisted summary and continuation: %+v", last)
	}
}

func TestSteerAcceptedAtYieldBoundaryReachesTheProvider(t *testing.T) {
	p := &scriptedProvider{id: "openai", responses: []provider.Response{
		{Blocks: []schema.ContentBlock{modelTool("tool", "search_tools", `{"query":"read"}`)}},
		{Blocks: []schema.ContentBlock{modelText("done")}},
	}}
	e, th := codingEngine(t, p, nil, 0)
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID, Prompt: "Start",
		ShouldYield: func() bool {
			if err := e.Steer(th.ID, "Keep working"); err != nil {
				t.Fatal(err)
			}
			return true
		},
	})
	if err != nil || result.Status != "completed" {
		t.Fatalf("accepted steer was not completed: %+v, %v", result, err)
	}
	messages := p.calls[1].Messages
	if got := messages[len(messages)-1].Blocks[0].Text; got != "Keep working" {
		t.Fatalf("provider got %q for the accepted steer", got)
	}
}

type childCompactionProbe struct {
	root                string
	compacting          chan string
	requestsAfterCancel atomic.Int32
}

func (*childCompactionProbe) ID() string         { return "openai" }
func (*childCompactionProbe) WireFormat() string { return "openai_responses" }

func (p *childCompactionProbe) Stream(ctx context.Context, req provider.Request, _ provider.StreamCallback) (provider.Response, error) {
	if err := ctx.Err(); err != nil {
		p.requestsAfterCancel.Add(1)
		return provider.Response{}, err
	}
	if req.ThreadID == p.root {
		var calls []schema.ContentBlock
		for i := range 6 {
			calls = append(calls, modelTool(fmt.Sprintf("child-%d", i), tools.SubagentTool, `{"prompt":"Inspect"}`))
		}
		return provider.Response{Blocks: calls}, nil
	}
	return provider.Response{Blocks: []schema.ContentBlock{modelTool("search", "search_tools", `{"query":"read"}`)}}, nil
}

func (p *childCompactionProbe) Compact(ctx context.Context, req provider.CompactRequest) (provider.CompactResponse, error) {
	p.compacting <- req.CacheKey
	<-ctx.Done()
	return provider.CompactResponse{}, ctx.Err()
}

func TestCancelParentWhileChildrenCompact(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	p := &childCompactionProbe{compacting: make(chan string, 6)}
	providers := provider.NewRegistry()
	providers.Register(p.ID(), p)
	e := harness.New(harness.Config{
		MaxConcurrentSubagents: 4,
		AutoCompact:            true,
		CompactionConfig:       compact.Config{AutoCompactTokenLimit: 1, TailMessages: 1},
	}, store.NewMemoryStore(), providers, nil, nil, nil)
	thread, err := e.CreateThread(ctx, schema.Thread{Provider: p.ID(), Model: "gpt-6.1-sol"})
	if err != nil {
		t.Fatal(err)
	}
	p.root = thread.ID
	type outcome struct {
		result harness.TurnResult
		err    error
	}
	done := make(chan outcome, 1)
	go func() {
		result, err := e.RunTurn(ctx, harness.TurnRequest{ThreadID: thread.ID, Prompt: "Delegate"})
		done <- outcome{result, err}
	}()
	for range 4 {
		select {
		case id := <-p.compacting:
			if id == thread.ID {
				t.Fatal("parent compacted before child work")
			}
		case <-ctx.Done():
			t.Fatal("four child slots did not reach compaction")
		}
	}
	cancel()
	select {
	case got := <-done:
		if got.result.Status != "interrupted" || !errors.Is(got.err, context.Canceled) {
			t.Fatalf("parent interruption = %+v, %v", got.result, got.err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancellation did not release the child batch")
	}
	if len(p.compacting) != 0 || p.requestsAfterCancel.Load() != 0 {
		t.Fatal("a queued child started or compaction made a fallback request after cancellation")
	}
}

func TestLongTurnRunsMoreThanFourChildrenAndChildSteps(t *testing.T) {
	const children = 6
	const rounds = 36
	p := &scriptedProvider{id: "openai"}
	for i := range children {
		args := `{"prompt":"Inspect"}`
		if i%2 == 0 {
			args = `{"prompt":"Inspect","max_steps":37}`
		}
		p.responses = append(p.responses, provider.Response{
			Blocks: []schema.ContentBlock{modelTool(fmt.Sprintf("child-%d", i), tools.SubagentTool, args)},
		})
		for j := range rounds {
			p.responses = append(p.responses, provider.Response{
				Blocks: []schema.ContentBlock{modelTool(fmt.Sprint(j), "search_tools", `{"query":"search"}`)},
			})
		}
		p.responses = append(p.responses, provider.Response{Blocks: []schema.ContentBlock{modelText("child done")}})
	}
	p.responses = append(p.responses, provider.Response{Blocks: []schema.ContentBlock{modelText("parent done")}})
	e, th := codingEngine(t, p, nil, 0)
	got, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Delegate"})
	if err != nil || got.AssistantText != "parent done" || len(p.calls) != len(p.responses) {
		t.Fatalf("result=%+v calls=%d err=%v", got, len(p.calls), err)
	}
	for _, msg := range p.calls[len(p.calls)-1].Messages {
		if msg.Role != schema.RoleTool {
			continue
		}
		var result struct {
			Status string `json:"status"`
			Steps  int    `json:"steps"`
		}
		out := msg.Blocks[0].Output
		if err := json.Unmarshal([]byte(out), &result); err != nil || result.Status != "completed" || result.Steps != rounds+1 {
			t.Fatalf("child result: %s (%v)", out, err)
		}
	}
}

func TestLongProviderContinuationHonorsOnlyAnExplicitStepBudget(t *testing.T) {
	const rounds = 96
	for _, limit := range []int{0, 51} {
		t.Run(fmt.Sprint(limit), func(t *testing.T) {
			p := &scriptedProvider{id: "vertex", wireFormat: "gemini_interactions"}
			for i := 1; i < rounds; i++ {
				p.responses = append(p.responses, provider.Response{
					StopReason:        "requires_continuation",
					ContinuationToken: fmt.Sprintf("resume-%d", i),
				})
			}
			p.responses = append(p.responses, provider.Response{Blocks: []schema.ContentBlock{modelText("done")}})
			e, th := codingEngine(t, p, nil, limit)
			got, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Generate"})
			if limit > 0 {
				if err == nil || !strings.Contains(err.Error(), "maximum step budget (51)") || got.Steps != limit {
					t.Fatalf("configured continuation budget: result=%+v err=%v", got, err)
				}
				return
			}
			if err != nil || got.Status != "completed" || got.Steps != rounds || got.AssistantText != "done" {
				t.Fatalf("long continuation: result=%+v err=%v", got, err)
			}
			if p.calls[rounds-1].Metadata["continuation_token"] != "resume-95" {
				t.Fatalf("final continuation used unexpected metadata: %v", p.calls[rounds-1].Metadata)
			}
		})
	}
}
