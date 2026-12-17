package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gluonfield/jaz-harness/executor"
	"github.com/gluonfield/jaz-harness/harness"
	"github.com/gluonfield/jaz-harness/provider"
	"github.com/gluonfield/jaz-harness/schema"
	"github.com/gluonfield/jaz-harness/tools"
)

type workspaceDenied struct{ error }

func (workspaceDenied) ExecutionBlocked() {}

func TestExecutionBlocked(t *testing.T) {
	for _, blocked := range []bool{true, false} {
		t.Run(fmt.Sprint(blocked), func(t *testing.T) {
			ctx := t.Context()
			p := &scriptedProvider{id: "openai", wireFormat: "responses", responses: []provider.Response{
				{Blocks: []schema.ContentBlock{modelTool("1", "checkout", "{}")}},
				{Blocks: []schema.ContentBlock{modelText("I could not check out the source.")}},
			}}
			reg := tools.NewRegistry(nil, nil)
			reason := errors.New("Reconnect GitHub to access org/repo")
			reg.Register(schema.ToolDef{Name: "checkout"}, func(context.Context, json.RawMessage) (string, error) {
				if blocked {
					return "", fmt.Errorf("checkout: %w", workspaceDenied{reason})
				}
				return "", reason
			})
			eng, th := codingEngine(t, p, reg, 0)
			first, err := eng.RunTurn(ctx, harness.TurnRequest{ThreadID: th.ID, Prompt: "make a change", ShouldYield: func() bool { return true }})
			if err != nil || first.Continuation == nil {
				t.Fatalf("expected yield: %+v %v", first, err)
			}
			if blocked {
				next := first.Continuation.TurnProgress
				next.Steps++
				next.RequestSequence++
				next.BlockedReason = ""
				if next.CanFollow(&first.Continuation.TurnProgress) {
					t.Fatal("accepted a checkpoint that lost the blocker")
				}
			}
			result, err := eng.RunTurn(ctx, harness.TurnRequest{ThreadID: th.ID, Resume: first.Continuation})
			if len(p.calls) != 2 {
				t.Fatalf("requests = %d", len(p.calls))
			}
			msgs := p.calls[1].Messages
			last := msgs[len(msgs)-1].Blocks[0]
			if !last.IsError || last.Type != schema.BlockToolResult {
				t.Fatalf("missing tool failure: %+v", last)
			}
			if blocked {
				if err == nil || result.Status != "failed" || result.ErrorMessage != "checkout: "+reason.Error() || result.AssistantText == "" {
					t.Fatalf("lost execution blocker: %+v %v", result, err)
				}
			} else if err != nil || result.Status != "completed" {
				t.Fatalf("ordinary error: %+v %v", result, err)
			}
		})
	}
}

func TestDelegatedExecutionBlockReachesParent(t *testing.T) {
	reg := tools.NewRegistry(nil, nil)
	ws := tools.NewWorkspaceToolset(func(context.Context) (executor.Executor, error) {
		return nil, workspaceDenied{errors.New("reconnect to read org/code")}
	})
	defer ws.Close()
	ws.RegisterInto(reg)
	p := &scriptedProvider{id: "openai", responses: []provider.Response{
		{Blocks: []schema.ContentBlock{modelTool("inspect", "subagent", `{"prompt":"Check source","path":"pkg","max_steps":2}`)}},
		{Blocks: []schema.ContentBlock{modelTool("read", "read_file", `{"path":"input"}`)}},
		{Blocks: []schema.ContentBlock{modelText("Cannot read source")}, Usage: schema.Usage{OutputTokens: 3}},
		{Blocks: []schema.ContentBlock{modelText("I could not inspect the code.")}},
	}}
	e, th := codingEngine(t, p, reg, 4)
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Inspect"})
	var block harness.ExecutionBlocker
	if !errors.As(err, &block) || result.Status != "failed" || !strings.Contains(result.ErrorMessage, "org/code") || result.Usage.OutputTokens != 3 {
		t.Fatalf("delegation lost the blocker or usage: %+v, %v", result, err)
	}
}

func TestParallelBlockSurvivesStepLimit(t *testing.T) {
	reg := tools.NewRegistry(nil, nil)
	done := make(chan struct{})
	reg.Register(schema.ToolDef{Name: "first"}, func(ctx context.Context, _ json.RawMessage) (string, error) {
		select {
		case <-done:
		case <-ctx.Done():
			return "", ctx.Err()
		}
		return "", workspaceDenied{errors.New("first denied")}
	})
	reg.Register(schema.ToolDef{Name: "second"}, func(context.Context, json.RawMessage) (string, error) {
		close(done)
		return "", workspaceDenied{errors.New("second denied")}
	})
	p := &scriptedProvider{id: "openai", responses: []provider.Response{
		{Blocks: []schema.ContentBlock{modelTool("a", "first", "{}"), modelTool("b", "second", "{}")}},
	}}
	e, th := codingEngine(t, p, reg, 1)
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Run"})
	var block harness.ExecutionBlocker
	if !errors.As(err, &block) || block.Error() != "first denied" || !strings.Contains(result.ErrorMessage, "step budget") {
		t.Fatalf("lost ordered cause or step limit: %+v, %v", result, err)
	}
}
