package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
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
				if err != nil || !got.Yielded || executed != test.yieldAt {
					t.Fatalf("yielded: result=%+v executed=%d err=%v", got, executed, err)
				}
				epoch := got.TurnEpoch
				got, err = e.RunTurn(ctx, harness.TurnRequest{ThreadID: th.ID, Resume: true})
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
