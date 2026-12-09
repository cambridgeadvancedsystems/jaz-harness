package harness_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/openai"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/skills"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestTurnBudgetResourceSignalsAndKVPrefixStability(t *testing.T) {
	t.Run("step_budget_warning_is_separate_turn_control_message_and_preserves_tool_json", func(t *testing.T) {
		p := &scriptedProvider{id: "openai", wireFormat: "openai_responses", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c1", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelTool("c2", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelTool("c3", "ping", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("wrapped up cleanly")}},
		}}
		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "ping", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return `{"ok":true}`, nil
		})
		e, th := codingEngine(t, p, reg, 6)
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Work"})
		if err != nil || res.Status != "completed" || res.AssistantText != "wrapped up cleanly" {
			t.Fatalf("turn failed: res=%+v err=%v", res, err)
		}
		// MaxSteps=6 => threshold = max(3, 6/4) = 3.
		// Step 1 (rem=5) and Step 2 (rem=4): no TurnControl message. Step 3 (rem=3): separate TurnControl message.
		if p.calls[1].Messages[len(p.calls[1].Messages)-1].Role != schema.RoleTool ||
			p.calls[2].Messages[len(p.calls[2].Messages)-1].Role != schema.RoleTool {
			t.Fatalf("unexpected early turn_budget message before threshold")
		}
		msgs3 := p.calls[3].Messages
		toolMsg := msgs3[len(msgs3)-2]
		ctrlMsg := msgs3[len(msgs3)-1]
		if toolMsg.Role != schema.RoleTool || toolMsg.Blocks[0].Output != `{"ok":true}` {
			t.Fatalf("tool JSON output was corrupted: %+v", toolMsg)
		}
		if ctrlMsg.Role != schema.RoleUser || !ctrlMsg.TurnControl ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `<turn_budget `) ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `steps_remaining="3"`) ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `max_steps="6"`) {
			t.Fatalf("expected separate TurnControl step budget message, got %+v", ctrlMsg)
		}
		// Fallback compaction digest must exclude TurnControl messages.
		digest := compact.BuildFallbackSummary(msgs3)
		if strings.Contains(digest, "<turn_budget") {
			t.Fatalf("compaction fallback digest leaked TurnControl warning: %s", digest)
		}
	})

	t.Run("real_wire_prefix_invariance_and_clock_preserved_across_resume", func(t *testing.T) {
		var bodies []map[string]json.RawMessage
		var call atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]json.RawMessage
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Error(err)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			bodies = append(bodies, body)
			switch call.Add(1) {
			case 1:
				writeEvents(w, `{"type":"response.completed","response":{"status":"completed","output":[{"type":"function_call","name":"ping","arguments":"{}","call_id":"call_1"}]}}`)
			case 2:
				writeEvents(w, `{"type":"response.completed","response":{"status":"completed","output":[{"type":"function_call","name":"ping","arguments":"{}","call_id":"call_2"}]}}`)
			default:
				writeEvents(w, responseDone)
			}
		}))
		defer srv.Close()

		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "ping", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return `{"status":"ok"}`, nil
		})
		ps := provider.NewRegistry()
		ps.Register("openai", openai.New(openai.Config{BaseURL: srv.URL, HTTPClient: srv.Client()}))
		e := harness.New(harness.Config{
			Policy: provider.StablePolicy{Revision: "v1", Instructions: "fixed policy"},
		}, store.NewMemoryStore(), ps, reg, nil, nil)
		th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}

		// Yield after step 1 with a past deadline; resume WITHOUT passing clock fields again.
		now := time.Now()
		yield, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:      th.ID,
			Prompt:        "Work",
			TurnStartedAt: now.Add(-20 * time.Minute),
			TurnDeadline:  now.Add(-1 * time.Minute),
			ShouldYield:   func() bool { return true },
		})
		if err != nil || yield.Continuation == nil || yield.Continuation.TurnDeadline.IsZero() || yield.Continuation.TurnStartedAt.IsZero() {
			t.Fatalf("yield lost clock state: %+v, %v", yield, err)
		}
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID: th.ID,
			Resume:   yield.Continuation,
		})
		if err != nil || res.Status != "completed" {
			t.Fatalf("resumed turn failed: %+v, %v", res, err)
		}
		if len(bodies) != 3 {
			t.Fatalf("expected 3 wire requests, got %d", len(bodies))
		}
		// Policy, tools, and prior wire items remain byte-identical across all 3 requests.
		for i := 1; i < len(bodies); i++ {
			if !bytes.Equal(bodies[0]["instructions"], bodies[i]["instructions"]) ||
				!bytes.Equal(bodies[0]["tools"], bodies[i]["tools"]) {
				t.Fatalf("policy or tools mutated at request %d", i)
			}
			prevItems := wireItems(t, bodies[i-1]["input"])
			currItems := wireItems(t, bodies[i]["input"])
			if len(currItems) <= len(prevItems) || !slices.EqualFunc(prevItems, currItems[:len(prevItems)], bytes.Equal) {
				t.Fatalf("wire prefix mutated between request %d and %d", i-1, i)
			}
		}
		// Past deadline emits "expired" wording on both pre-yield and post-resume tool rounds.
		if !bytes.Contains(bodies[2]["input"], []byte("Turn deadline has expired")) {
			t.Fatalf("resumed turn did not preserve expired deadline signal: %s", bodies[2]["input"])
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
		lastMsg := p.calls[1].Messages[len(p.calls[1].Messages)-1]
		if lastMsg.Role != schema.RoleTool || strings.Contains(lastMsg.Blocks[0].Output, "<turn_budget") {
			t.Fatalf("did not expect turn_budget with 30m remaining, got %+v", lastMsg)
		}
	})
}

func TestSubagentCleanPolicyHostPolicyAndStrictExtraToolIsolation(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "pkg"), 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "pkg/hello.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}

	makeReg := func() (*tools.Registry, *tools.WorkspaceToolset) {
		cat := skills.NewCatalog()
		cat.Register(&skills.Skill{Name: "guide", URI: "skill://local/guide", MainResource: "Read carefully."})
		reg := tools.NewRegistry(cat, nil)
		ws := tools.NewWorkspaceToolset(func(context.Context) (executor.Executor, error) {
			return executor.NewLocal(root)
		})
		ws.RegisterInto(reg)
		reg.Register(schema.ToolDef{
			Name:         "safe_lookup",
			Description:  "Explicitly SubagentSafe read-only lookup",
			AlwaysLoad:   true,
			SubagentSafe: true,
		}, func(context.Context, json.RawMessage) (string, error) {
			return "lookup-ok", nil
		})
		reg.Register(schema.ToolDef{
			Name:        "unsafe_mutator",
			Description: "Not marked SubagentSafe",
			AlwaysLoad:  true,
		}, func(context.Context, json.RawMessage) (string, error) {
			return "mutated", nil
		})
		reg.RegisterPluginTool("ext", schema.ToolDef{
			Name:         "ext_tool",
			Description:  "External plugin tool",
			SubagentSafe: true, // external plugin tools must STILL be blocked
		}, func(context.Context, json.RawMessage) (string, error) {
			return "ext-ran", nil
		})
		return reg, ws
	}

	t.Run("clean_child_policy_host_policy_valid_subagent_json_and_scoped_write_denials", func(t *testing.T) {
		reg, ws := makeReg()
		defer ws.Close()
		p := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{
				modelTool("ro", "invoke_subagent", `{"prompt":"Read hello","path":"pkg","max_steps":3}`),
				modelTool("denied_empty", "invoke_subagent", `{"prompt":"Edit hello","path":"pkg","mode":"scoped_write"}`),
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
			SubagentPolicy: "Tenant constraint: never disclose internal credentials.",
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
		for _, required := range []string{
			"12288 bytes",
			"Step budget: at most 3",
			"Time budget:",
			"Available tools: glob, grep, list_dir, read_file",
			"Tenant constraint: never disclose internal credentials.",
		} {
			if !strings.Contains(childReq.SystemPrompt, required) {
				t.Fatalf("child system prompt missing %q:\n%s", required, childReq.SystemPrompt)
			}
		}
		if len(childReq.Messages) != 1 || len(childReq.Messages[0].Blocks) != 1 || childReq.Messages[0].Blocks[0].Text != "Read hello" {
			t.Fatalf("child message leaked parent thread SystemPrompt: %+v", childReq.Messages)
		}
		// Parent's invoke_subagent tool result must remain pure valid JSON, with <turn_budget> in separate TurnControl message.
		parentMsgs := p.calls[2].Messages
		parentToolMsg := parentMsgs[len(parentMsgs)-2]
		parentCtrlMsg := parentMsgs[len(parentMsgs)-1]
		var parsedChild struct {
			Status string `json:"status"`
			Output string `json:"output"`
		}
		if err := json.Unmarshal([]byte(parentToolMsg.Blocks[0].Output), &parsedChild); err != nil || parsedChild.Output != "Child done" {
			t.Fatalf("subagent JSON output corrupted: %q (%v)", parentToolMsg.Blocks[0].Output, err)
		}
		if !parentToolMsg.Blocks[1].IsError || !strings.Contains(parentToolMsg.Blocks[1].Output, "SubagentWritablePaths") {
			t.Fatalf("expected clear scoped_write error, got %+v", parentToolMsg.Blocks[1])
		}
		if parentCtrlMsg.Role != schema.RoleUser || !parentCtrlMsg.TurnControl || !strings.Contains(parentCtrlMsg.Blocks[0].Text, `<turn_budget elapsed="`) {
			t.Fatalf("expected separate TurnControl deadline message on subagent batch, got %+v", parentCtrlMsg)
		}
	})

	t.Run("subagent_extra_tools_enforces_positive_subagent_safe_and_turn_revocation", func(t *testing.T) {
		reg, ws := makeReg()
		defer ws.Close()
		p := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{
				modelTool("child1", "invoke_subagent", `{"prompt":"Test tools","path":"pkg"}`),
			}},
			{Blocks: []schema.ContentBlock{
				modelTool("safe_ok", "safe_lookup", `{}`),
				modelTool("skill_ok", "skills_read", `{"target":"guide"}`),
				modelTool("unsafe_blocked", "unsafe_mutator", `{}`),
				modelTool("gw_blocked", "call_tool", `{"name":"unsafe_mutator","arguments":{}}`),
				modelTool("view_blocked", "view_image", `{"path":"pkg/hello.txt"}`),
				modelTool("exec_blocked", "exec_command", `{"command":"pwd"}`),
				modelTool("ext_blocked", "ext_tool", `{}`),
			}},
			{Blocks: []schema.ContentBlock{modelText("Child finished")}},
			{Blocks: []schema.ContentBlock{modelText("Parent finished")}},
		}}
		providers := provider.NewRegistry()
		providers.Register("openai", p)
		e := harness.New(harness.Config{
			SubagentExtraTools: []string{
				"safe_lookup", "skills_read", "unsafe_mutator",
				"call_tool", "search_tools", "view_image", "exec_command", "ext_tool", "invoke_subagent",
			},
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
		if childResults[0].IsError || childResults[0].Output != "lookup-ok" {
			t.Fatalf("SubagentSafe safe_lookup failed: %+v", childResults[0])
		}
		if childResults[1].IsError || !strings.Contains(childResults[1].Output, "Read carefully.") {
			t.Fatalf("built-in SubagentSafe skills_read failed: %+v", childResults[1])
		}
		for i := 2; i < len(childResults); i++ {
			if !childResults[i].IsError {
				t.Fatalf("restricted/unsafe tool index %d must be blocked: %+v", i, childResults[i])
			}
		}

		// Empty non-nil per-turn SubagentExtraTools revokes global Config.SubagentExtraTools.
		p2 := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c", "invoke_subagent", `{"prompt":"Revoked","path":"pkg"}`)}},
			{Blocks: []schema.ContentBlock{modelTool("safe_revoked", "safe_lookup", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
			{Blocks: []schema.ContentBlock{modelText("parent done")}},
		}}
		ps2 := provider.NewRegistry()
		ps2.Register("openai", p2)
		e2 := harness.New(harness.Config{
			SubagentExtraTools: []string{"safe_lookup"},
		}, store.NewMemoryStore(), ps2, reg, nil, nil)
		th2, err := e2.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e2.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:           th2.ID,
			Prompt:             "Revoke extras",
			SubagentExtraTools: []string{},
		}); err != nil {
			t.Fatal(err)
		}
		if !p2.calls[2].Messages[2].Blocks[0].IsError {
			t.Fatalf("non-nil empty TurnRequest.SubagentExtraTools did not revoke global extras")
		}
	})

	t.Run("scoped_write_rejects_root_dot_even_when_listed", func(t *testing.T) {
		reg, ws := makeReg()
		defer ws.Close()
		p := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("dot", "invoke_subagent", `{"prompt":"Edit root","path":".","mode":"scoped_write"}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
		}}
		e, th := codingEngine(t, p, reg, 0)
		if _, err := e.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:              th.ID,
			Prompt:                "Root write",
			SubagentWritablePaths: []string{"."},
		}); err != nil {
			t.Fatal(err)
		}
		if !p.calls[1].Messages[2].Blocks[0].IsError {
			t.Fatalf("scoped_write to '.' must always be rejected")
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
