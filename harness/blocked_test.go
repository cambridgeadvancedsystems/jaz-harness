package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/gluonfield/jaz-harness/harness"
	"github.com/gluonfield/jaz-harness/provider"
	"github.com/gluonfield/jaz-harness/schema"
	"github.com/gluonfield/jaz-harness/store"
	"github.com/gluonfield/jaz-harness/tools"
)

type workspaceDenied struct{ error }

func (workspaceDenied) ExecutionBlocked() {}

func TestExecutionBlocked(t *testing.T) {
	for _, blocked := range []bool{true, false} {
		t.Run(fmt.Sprint(blocked), func(t *testing.T) {
			ctx := t.Context()
			p := &scriptedProvider{id: "openai", wireFormat: "responses", responses: []provider.Response{
				{Blocks: []schema.ContentBlock{{Type: schema.BlockToolCall, CallID: "1", Name: "checkout", Arguments: json.RawMessage("{}")}}},
				{Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "I could not check out the source."}}},
			}}
			ps := provider.NewRegistry()
			ps.Register(p.id, p)
			reg := tools.NewRegistry(nil, nil)
			reason := errors.New("Reconnect GitHub to access org/repo")
			reg.Register(schema.ToolDef{Name: "checkout"}, func(context.Context, json.RawMessage) (string, error) {
				if blocked {
					return "", fmt.Errorf("checkout: %w", workspaceDenied{reason})
				}
				return "", reason
			})
			st := store.NewMemoryStore()
			eng := harness.New(harness.Config{}, st, ps, reg, nil, nil)
			th, err := eng.CreateThread(ctx, schema.Thread{Provider: p.id, Model: "gpt-5.4"})
			if err != nil {
				t.Fatal(err)
			}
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
