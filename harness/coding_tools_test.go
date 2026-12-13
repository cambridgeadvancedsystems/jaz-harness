package harness_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func modelTool(id, name, args string) schema.ContentBlock {
	return schema.ContentBlock{Type: schema.BlockToolCall, CallID: id, Name: name, Arguments: json.RawMessage(args)}
}

func modelText(text string) schema.ContentBlock {
	return schema.ContentBlock{Type: schema.BlockText, Text: text}
}

func TestPlanUpdatesUseChecklistEventAndModelOrder(t *testing.T) {
	p := &scriptedProvider{id: "openai", responses: []provider.Response{
		{Blocks: []schema.ContentBlock{
			modelTool("one", "update_plan", `{"explanation":"Starting","plan":[{"step":"Read the inputs","status":"in_progress"}]}`),
			modelTool("bad", "update_plan", `{"plan":[{"step":"- list","status":"pending"}]}`),
			modelTool("tab", "update_plan", `{"plan":[{"step":"1)\tlist","status":"pending"}]}`),
			modelTool("blank", "update_plan", `{"plan":[{"step":"line\u2028break","status":"pending"}]}`),
			modelTool("two", "call_tool", `{"name":"update_plan","arguments":{"plan":[{"step":"Read the inputs","status":"completed"}]}}`),
		}},
		{Blocks: []schema.ContentBlock{modelText("Done")}},
	}}
	e, th := codingEngine(t, p, nil, 4)
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Work"}); err != nil {
		t.Fatal(err)
	}
	events, err := e.Store().ListEventsAfter(t.Context(), th.ID, 0)
	if err != nil {
		t.Fatal(err)
	}
	var statuses []schema.PlanStatus
	for _, ev := range events {
		if ev.Type != schema.EventPlanUpdate {
			continue
		}
		raw, err := json.Marshal(ev.Payload)
		if err != nil {
			t.Fatal(err)
		}
		var plan schema.PlanUpdate
		if err := json.Unmarshal(raw, &plan); err != nil || len(plan.Plan) != 1 || plan.Plan[0].Content != "Read the inputs" {
			t.Fatalf("invalid UI plan event: %s (%v)", raw, err)
		}
		statuses = append(statuses, plan.Plan[0].Status)
	}
	if !reflect.DeepEqual(statuses, []schema.PlanStatus{schema.PlanInProgress, schema.PlanCompleted}) {
		t.Fatalf("statuses: %v", statuses)
	}
}

func TestSubagentScopeIsolationAndSharedStepBudget(t *testing.T) {
	for _, writable := range []bool{false, true} {
		name := "read_only"
		if writable {
			name = "scoped_write"
		}
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			if err := os.Mkdir(filepath.Join(root, "pkg"), 0o750); err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"outside.txt", "pkg/input.txt"} {
				if err := os.WriteFile(filepath.Join(root, name), []byte("original"), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			reg := tools.NewRegistry(nil, nil)
			ws := tools.NewWorkspaceToolset(func(context.Context) (executor.Executor, error) {
				return executor.NewLocal(root)
			})
			defer ws.Close()
			ws.RegisterInto(reg)
			if reg.ChildWorkspace("pkg", true).Has("edit_file") {
				t.Fatal("child received edit access without live authorization")
			}
			ws.AuthorizeChildWrite = func(_ context.Context, ex executor.Executor, scope string) error {
				if !writable || ex.WorkspaceDir() != root || scope != "pkg" {
					return fmt.Errorf("unexpected child grant %q", scope)
				}
				return nil
			}
			p := &scriptedProvider{id: "openai", responses: []provider.Response{
				{Blocks: []schema.ContentBlock{modelTool("child", "subagent", `{"prompt":"Inspect this directory","path":"pkg","mode":"`+name+`","max_steps":4}`)}},
				{Blocks: []schema.ContentBlock{
					modelTool("safe", "read_file", `{"path":"input.txt","scope":"."}`),
					modelTool("escape", "read_file", `{"path":"../outside.txt"}`),
					modelTool("exec", "exec_command", `{"command":"true"}`),
					modelTool("write", "edit_file", `{"path":"input.txt","old_text":"original","new_text":"edited"}`),
					modelTool("nested", "invoke_subagent", `{"prompt":"recursive"}`),
				}},
				{Blocks: []schema.ContentBlock{modelText("Child report")}, Usage: schema.Usage{InputTokens: 12, OutputTokens: 3}},
				{Blocks: []schema.ContentBlock{modelText("Parent report")}, Usage: schema.Usage{OutputTokens: 2}},
			}}
			e, th := codingEngine(t, p, reg, 4)
			req := harness.TurnRequest{ThreadID: th.ID, Prompt: "Parent-only transcript", MaxOutputTokens: 768,
				Policy: &provider.StablePolicy{Revision: "test", Instructions: "Parent-only policy"}}
			if writable {
				req.SubagentWritablePaths = []string{"pkg"}
			}
			r, err := e.RunTurn(t.Context(), req)
			if err != nil || r.Steps != 2 || r.Usage.OutputTokens != 5 || r.Usage.InputTokens != 12 {
				t.Fatalf("parent result = %+v, %v", r, err)
			}
			child := p.calls[1]
			if child.ThreadID == th.ID || child.CacheKey == p.calls[0].CacheKey || child.MaxOutputTokens != 768 || len(child.Messages) != 1 || child.Messages[0].Blocks[0].Text != "Inspect this directory" {
				t.Fatalf("child request not isolated: %+v", child)
			}
			if strings.Contains(child.SystemPrompt, "Parent-only") || !strings.Contains(child.SystemPrompt, "read_file") ||
				strings.Contains(child.SystemPrompt, "edit_file") != writable || strings.Contains(child.SystemPrompt, "exec_command") {
				t.Fatalf("child policy does not match granted tools: %q", child.SystemPrompt)
			}
			toolResults := p.calls[2].Messages[2].Blocks
			if toolResults[0].Output != "original" && !writable {
				t.Fatalf("scoped read = %+v", toolResults[0])
			}
			for i, result := range toolResults {
				wantErr := i != 0 && !(i == 3 && writable)
				if result.IsError != wantErr {
					t.Fatalf("unexpected child result %d: %+v", i, result)
				}
			}
			blocks := p.calls[3].Messages[2].Blocks
			if len(blocks) != 1 || !strings.Contains(blocks[0].Output, `"output":"Child report"`) || !strings.Contains(blocks[0].Output, `"steps":2`) {
				t.Fatalf("parent lacks structured child result: %+v", blocks)
			}
			disk, err := os.ReadFile(filepath.Join(root, "pkg/input.txt"))
			want := "original"
			if writable {
				want = "edited"
			}
			if err != nil || string(disk) != want {
				t.Fatalf("scoped file = %q, %v; want %q", disk, err, want)
			}
		})
	}
}

func TestRecoverToolBatchAndDiscardTruncatedToolCalls(t *testing.T) {
	p := &scriptedProvider{id: "openai", responses: []provider.Response{
		{StopReason: "max_output_tokens", Blocks: []schema.ContentBlock{modelText("Partial"), modelTool("cut", "side_effect", `{}`)}},
		{Blocks: []schema.ContentBlock{modelText("Recovered")}},
	}}
	reg := tools.NewRegistry(nil, nil)
	reg.Register(schema.ToolDef{Name: "side_effect"}, func(context.Context, json.RawMessage) (string, error) {
		t.Error("unexpected replay or truncated tool execution")
		return "", nil
	})
	e, th := codingEngine(t, p, reg, 4)
	st := e.Store()
	_, err := st.AppendMessage(t.Context(), th.ID, schema.Message{Role: schema.RoleAssistant, Blocks: []schema.ContentBlock{modelTool("interrupted", "side_effect", `{}`)}})
	if err != nil {
		t.Fatal(err)
	}
	res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Continue"})
	if err == nil || res.Status != "failed" || res.AssistantText != "Partial" {
		t.Fatalf("truncated turn = %+v, %v", res, err)
	}
	visible := p.calls[0].Messages
	if len(visible) != 3 || visible[1].Role != schema.RoleTool || !visible[1].Blocks[0].IsError || visible[1].Blocks[0].CallID != "interrupted" || visible[2].Role != schema.RoleUser {
		t.Fatalf("recovery failed to close outstanding tool call: %+v", visible)
	}
	if _, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Try again"}); err != nil {
		t.Fatal(err)
	}
	visible = p.calls[1].Messages
	if blocks := visible[3].Blocks; len(blocks) != 1 || blocks[0].Text != "Partial" {
		t.Fatalf("truncated tool call leaked into replay: %+v", blocks)
	}
}

type cancellableChildProvider struct {
	started chan struct{}
}

func (*cancellableChildProvider) ID() string         { return "openai" }
func (*cancellableChildProvider) WireFormat() string { return "openai_responses" }

func (p *cancellableChildProvider) Stream(ctx context.Context, req provider.Request, _ provider.StreamCallback) (provider.Response, error) {
	if req.Messages[0].Blocks[0].Text == "Parent task" {
		return provider.Response{Blocks: []schema.ContentBlock{
			modelTool("delegate", "invoke_subagent", `{"prompt":"Child task"}`),
		}}, nil
	}
	close(p.started)
	<-ctx.Done()
	return provider.Response{}, ctx.Err()
}

func TestParentCancellationStopsSubagentAndRecordsResult(t *testing.T) {
	p := &cancellableChildProvider{started: make(chan struct{})}
	e, th := codingEngine(t, p, nil, 4)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	done := make(chan harness.TurnResult, 1)
	go func() {
		result, _ := e.RunTurn(ctx, harness.TurnRequest{ThreadID: th.ID, Prompt: "Parent task"})
		done <- result
	}()
	select {
	case <-p.started:
	case <-ctx.Done():
		t.Fatal("delegated child did not start")
	}
	if !e.Cancel(th.ID) {
		t.Fatal("could not cancel active parent")
	}
	select {
	case result := <-done:
		if result.Status != "interrupted" {
			t.Fatalf("turn status = %q", result.Status)
		}
	case <-ctx.Done():
		t.Fatal("parent cancellation did not stop child")
	}
	msgs, err := e.Store().ListMessages(t.Context(), th.ID, 0)
	if err != nil || len(msgs) != 3 || !strings.Contains(msgs[2].Blocks[0].Output, `"status":"interrupted"`) {
		t.Fatalf("missing durable child cancellation result: %+v, %v", msgs, err)
	}
}

func codingEngine(t *testing.T, p provider.Provider, reg *tools.Registry, maxSteps int) (*harness.Engine, schema.Thread) {
	t.Helper()
	providers := provider.NewRegistry()
	providers.Register(p.ID(), p)
	e := harness.New(harness.Config{MaxStepsPerTurn: maxSteps}, store.NewMemoryStore(), providers, reg, nil, nil)
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: p.ID()})
	if err != nil {
		t.Fatal(err)
	}
	return e, th
}
