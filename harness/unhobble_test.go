package harness_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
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

func TestTurnBudgetResourceSignalsAndKVPrefixStability(t *testing.T) {
	t.Run("step_budget_warning_appended_only_when_low_and_kv_prefix_stays_identical", func(t *testing.T) {
		p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c1", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelTool("c2", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelTool("c3", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("wrapped up cleanly")}},
		}}
		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "ping", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return "pong", nil
		})
		e, th := codingEngine(t, p, reg, 6)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Work"})
		if err != nil || res.Status != "completed" || res.AssistantText != "wrapped up cleanly" {
			t.Fatalf("turn failed: res=%+v err=%v", res, err)
		}
		// MaxSteps=6 => threshold = max(3, 6/4) = 3.
		// Step 1 (rem=5) and Step 2 (rem=4): no footer. Step 3 (rem=3): footer present.
		out1 := p.calls[1].Messages[len(p.calls[1].Messages)-1].Blocks[0].Output
		out2 := p.calls[2].Messages[len(p.calls[2].Messages)-1].Blocks[0].Output
		out3 := p.calls[3].Messages[len(p.calls[3].Messages)-1].Blocks[0].Output
		if strings.Contains(out1, "<turn_budget") || strings.Contains(out2, "<turn_budget") {
			t.Fatalf("unexpected early turn_budget warning: out1=%q out2=%q", out1, out2)
		}
		if !strings.Contains(out3, `<turn_budget `) || !strings.Contains(out3, `steps_remaining="3"`) || !strings.Contains(out3, `max_steps="6"`) {
			t.Fatalf("expected step budget warning on step 3, got %q", out3)
		}
		// System prompt, tools, and prior messages must stay byte-identical across steps.
		sys0 := p.calls[0].SystemPrompt
		tools0, _ := json.Marshal(p.calls[0].Tools)
		for i := 1; i < len(p.calls); i++ {
			if p.calls[i].SystemPrompt != sys0 {
				t.Fatalf("system prompt mutated at step %d", i)
			}
			toolsI, _ := json.Marshal(p.calls[i].Tools)
			if string(tools0) != string(toolsI) {
				t.Fatalf("tools mutated at step %d", i)
			}
			prev, _ := json.Marshal(p.calls[i-1].Messages)
			prefix, _ := json.Marshal(p.calls[i].Messages[:len(p.calls[i-1].Messages)])
			if string(prev) != string(prefix) {
				t.Fatalf("KV prefix mutated between step %d and %d", i-1, i)
			}
		}
	})

	t.Run("deadline_signal_triggers_when_remaining_low_or_half_elapsed", func(t *testing.T) {
		p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c1", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
		}}
		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "ping", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return "pong", nil
		})
		e, th := codingEngine(t, p, reg, 0)
		now := time.Now()
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:      th.ID,
			Prompt:        "Work",
			TurnStartedAt: now.Add(-15 * time.Minute),
			TurnDeadline:  now.Add(5 * time.Minute),
		})
		if err != nil || res.Status != "completed" {
			t.Fatalf("turn failed: res=%+v err=%v", res, err)
		}
		toolOut := p.calls[1].Messages[len(p.calls[1].Messages)-1].Blocks[0].Output
		if !strings.Contains(toolOut, `<turn_budget `) || !strings.Contains(toolOut, `elapsed="`) || !strings.Contains(toolOut, `remaining="`) {
			t.Fatalf("expected deadline turn_budget footer, got %q", toolOut)
		}
	})

	t.Run("deadline_stays_quiet_when_plenty_of_time_remains", func(t *testing.T) {
		p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c1", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
		}}
		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "ping", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return "pong", nil
		})
		e, th := codingEngine(t, p, reg, 0)
		now := time.Now()
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:      th.ID,
			Prompt:        "Work",
			TurnStartedAt: now.Add(-1 * time.Minute),
			TurnDeadline:  now.Add(30 * time.Minute),
		})
		if err != nil || res.Status != "completed" {
			t.Fatalf("turn failed: res=%+v err=%v", res, err)
		}
		toolOut := p.calls[1].Messages[len(p.calls[1].Messages)-1].Blocks[0].Output
		if strings.Contains(toolOut, "<turn_budget") {
			t.Fatalf("did not expect turn_budget footer with 30m remaining, got %q", toolOut)
		}
	})
}

func TestSubagentCleanPolicyOutputCapDeadlineAndOptInCapabilities(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "pkg"), 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "pkg/hello.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "pkg/static.txt"), []byte("static-data"), 0o600); err != nil {
		t.Fatal(err)
	}

	makeReg := func() (*tools.Registry, *tools.WorkspaceToolset) {
		reg := tools.NewRegistry(nil, nil)
		ws := tools.NewWorkspaceToolset(func(context.Context) (executor.Executor, error) {
			return executor.NewLocal(root)
		})
		ws.RegisterInto(reg)
		reg.Register(schema.ToolDef{
			Name:        "custom_lookup",
			Description: "Safe read-only lookup",
			AlwaysLoad:  true,
		}, func(context.Context, json.RawMessage) (string, error) {
			return "lookup-ok", nil
		})
		return reg, ws
	}

	t.Run("clean_child_policy_no_parent_prompt_leak_and_clear_scoped_write_error", func(t *testing.T) {
		reg, ws := makeReg()
		defer ws.Close()
		p := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{
				modelTool("ro", "invoke_subagent", `{"prompt":"Read hello","path":"pkg","max_steps":3}`),
				modelTool("denied", "invoke_subagent", `{"prompt":"Edit hello","path":"pkg","mode":"scoped_write"}`),
			}},
			{Blocks: []schema.ContentBlock{modelText("Child done")}},
			{Blocks: []schema.ContentBlock{modelText("Parent done")}},
		}}
		providers := provider.NewRegistry()
		providers.Register("openai", p)
		e := harness.New(harness.Config{
			Policy: provider.StablePolicy{
				Revision:     "parent/v1",
				Instructions: "Parent system policy advertising show_artifact and memory_search.",
			},
		}, store.NewMemoryStore(), providers, reg, nil, nil)
		th, err := e.CreateThread(t.Context(), schema.Thread{
			Provider:     "openai",
			SystemPrompt: "SECRET_PARENT_THREAD_PROMPT",
		})
		if err != nil {
			t.Fatal(err)
		}
		now := time.Now()
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:      th.ID,
			Prompt:        "Delegate",
			TurnStartedAt: now.Add(-2 * time.Minute),
			TurnDeadline:  now.Add(25 * time.Minute),
		})
		if err != nil || res.Status != "completed" {
			t.Fatalf("parent turn = %+v, %v", res, err)
		}
		childReq := p.calls[1]
		for _, forbidden := range []string{"show_artifact", "memory_search", "SECRET_PARENT_THREAD_PROMPT", "exec_command"} {
			if strings.Contains(childReq.SystemPrompt, forbidden) {
				t.Fatalf("child system prompt leaked parent instruction %q:\n%s", forbidden, childReq.SystemPrompt)
			}
		}
		for _, required := range []string{"12288 bytes", "Step budget: at most 3", "Time budget:", "Available tools: glob, grep, list_dir, read_file"} {
			if !strings.Contains(childReq.SystemPrompt, required) {
				t.Fatalf("child system prompt missing %q:\n%s", required, childReq.SystemPrompt)
			}
		}
		if len(childReq.Messages) != 1 || len(childReq.Messages[0].Blocks) != 1 || childReq.Messages[0].Blocks[0].Text != "Read hello" {
			t.Fatalf("child message leaked parent thread SystemPrompt: %+v", childReq.Messages)
		}
		parentToolResults := p.calls[2].Messages[2].Blocks
		if !parentToolResults[1].IsError || !strings.Contains(parentToolResults[1].Output, "SubagentWritablePaths") || !strings.Contains(parentToolResults[1].Output, "SubagentAllowScopedWrite") {
			t.Fatalf("expected clear scoped_write error, got %+v", parentToolResults[1])
		}
		if !strings.Contains(parentToolResults[1].Output, `<turn_budget elapsed="`) {
			t.Fatalf("expected deadline turn_budget footer on subagent batch, got %q", parentToolResults[1].Output)
		}
	})

	t.Run("opt_in_exec_extra_tools_and_scoped_write", func(t *testing.T) {
		reg, ws := makeReg()
		defer ws.Close()
		p := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{
				modelTool("child1", "invoke_subagent", `{"prompt":"Run command and lookup","path":"pkg","mode":"scoped_write"}`),
			}},
			{Blocks: []schema.ContentBlock{
				modelTool("exec_ok", "exec_command", `{"command":"cat static.txt"}`),
				modelTool("exec_escape", "exec_command", `{"command":"pwd","cwd":".."}`),
				modelTool("extra_ok", "custom_lookup", `{}`),
				modelTool("nested_blocked", "invoke_subagent", `{"prompt":"nope"}`),
				modelTool("edit_ok", "edit_file", `{"path":"hello.txt","old_text":"hello","new_text":"updated"}`),
			}},
			{Blocks: []schema.ContentBlock{modelText("Child finished")}},
			{Blocks: []schema.ContentBlock{modelText("Parent finished")}},
		}}
		providers := provider.NewRegistry()
		providers.Register("openai", p)
		e := harness.New(harness.Config{
			SubagentAllowExec:        true,
			SubagentAllowScopedWrite: true,
			SubagentExtraTools:       []string{"custom_lookup", "invoke_subagent", "write_file"},
		}, store.NewMemoryStore(), providers, reg, nil, nil)
		th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Run delegated ops"})
		if err != nil || res.Status != "completed" {
			t.Fatalf("turn = %+v, %v", res, err)
		}
		childResults := p.calls[2].Messages[2].Blocks
		if childResults[0].IsError || !strings.Contains(childResults[0].Output, "static-data") {
			t.Fatalf("scoped exec_command failed: %+v", childResults[0])
		}
		if !childResults[1].IsError {
			t.Fatalf("exec_command cwd escape should fail: %+v", childResults[1])
		}
		if childResults[2].IsError || childResults[2].Output != "lookup-ok" {
			t.Fatalf("extra tool custom_lookup failed: %+v", childResults[2])
		}
		if !childResults[3].IsError {
			t.Fatalf("recursive invoke_subagent must remain blocked: %+v", childResults[3])
		}
		if childResults[4].IsError {
			t.Fatalf("SubagentAllowScopedWrite edit_file failed: %+v", childResults[4])
		}
		got, err := os.ReadFile(filepath.Join(root, "pkg/hello.txt"))
		if err != nil || string(got) != "updated" {
			t.Fatalf("file content = %q, %v", got, err)
		}
	})
}

type concurrentSubagentProvider struct {
	root    string
	entered chan struct{}
	release chan struct{}
}

func (*concurrentSubagentProvider) ID() string         { return "openai" }
func (*concurrentSubagentProvider) WireFormat() string { return "openai_responses" }

func (p *concurrentSubagentProvider) Stream(ctx context.Context, req provider.Request, _ provider.StreamCallback) (provider.Response, error) {
	if req.ThreadID == p.root {
		if len(req.Messages) > 1 {
			return provider.Response{Blocks: []schema.ContentBlock{modelText("all 8 done")}}, nil
		}
		calls := make([]schema.ContentBlock, 8)
		for i := range 8 {
			calls[i] = modelTool(fmt.Sprintf("c-%d", i), tools.SubagentTool, fmt.Sprintf(`{"prompt":"child %d"}`, i))
		}
		return provider.Response{Blocks: calls}, nil
	}
	p.entered <- struct{}{}
	select {
	case <-p.release:
		return provider.Response{Blocks: []schema.ContentBlock{modelText("ok")}}, nil
	case <-ctx.Done():
		return provider.Response{}, ctx.Err()
	}
}

func TestDefaultMaxConcurrentSubagentsIsEight(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	p := &concurrentSubagentProvider{
		entered: make(chan struct{}, 8),
		release: make(chan struct{}),
	}
	providers := provider.NewRegistry()
	providers.Register("openai", p)
	e := harness.New(harness.Config{}, store.NewMemoryStore(), providers, nil, nil, nil)
	th, err := e.CreateThread(ctx, schema.Thread{Provider: "openai"})
	if err != nil {
		t.Fatal(err)
	}
	p.root = th.ID

	done := make(chan error, 1)
	go func() {
		_, err := e.RunTurn(ctx, harness.TurnRequest{ThreadID: th.ID, Prompt: "fan out 8"})
		done <- err
	}()

	for i := range 8 {
		select {
		case <-p.entered:
		case <-ctx.Done():
			t.Fatalf("only %d of 8 concurrent subagents entered before timeout", i)
		}
	}
	close(p.release)
	if err := <-done; err != nil {
		t.Fatalf("turn failed: %v", err)
	}
}
