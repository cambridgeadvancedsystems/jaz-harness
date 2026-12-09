package harness_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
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
	"github.com/cambridgeadvancedsystems/jaz-harness/mcp"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/gemini"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/openai"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/skills"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestTurnBudgetResourceSignalsAndKVPrefixStability(t *testing.T) {
	t.Run("step_budget_warning_is_separate_turn_control_message_and_preserves_tool_json_and_compaction_tail", func(t *testing.T) {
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
		if ctrlMsg.Role != schema.RoleUser || !ctrlMsg.TurnControl || ctrlMsg.TurnControlKind != "turn_budget" ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `<turn_budget `) ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `turn_epoch="1"`) ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `steps_remaining="3"`) ||
			!strings.Contains(ctrlMsg.Blocks[0].Text, `max_steps="6"`) {
			t.Fatalf("expected separate TurnControl step budget message, got %+v", ctrlMsg)
		}
		// Fallback compaction digest excludes TurnControl messages.
		digest := compact.BuildFallbackSummary(msgs3)
		if strings.Contains(digest, "<turn_budget") {
			t.Fatalf("compaction fallback digest leaked TurnControl warning: %s", digest)
		}
		// SafeSplitIndex with TailMessages=1 must NOT let trailing TurnControl evict the preceding tool exchange.
		cmpEng := compact.NewEngine(compact.Config{TailMessages: 1})
		split := cmpEng.SafeSplitIndex(msgs3)
		if split >= len(msgs3)-2 {
			t.Fatalf("TurnControl consumed TailMessages=1 slot and split tool exchange: split=%d len=%d", split, len(msgs3))
		}
	})

	t.Run("real_wire_prefix_invariance_synchronized_and_clock_preserved_across_resume", func(t *testing.T) {
		bodiesCh := make(chan map[string]json.RawMessage, 4)
		var call atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]json.RawMessage
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Error(err)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			bodiesCh <- body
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

		// Yield after step 1 with an expired deadline; resume WITHOUT passing clock fields again.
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
		// Wait for all HTTP server handler goroutines to exit before closing the capture channel.
		srv.Close()
		close(bodiesCh)
		var bodies []map[string]json.RawMessage
		for b := range bodiesCh {
			bodies = append(bodies, b)
		}
		if len(bodies) != 3 {
			t.Fatalf("expected 3 wire requests, got %d", len(bodies))
		}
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
		// Assert specifically that request 3's NEW tail item carries the second expired warning (total count == 2).
		items3 := wireItems(t, bodies[2]["input"])
		if !bytes.Contains(items3[len(items3)-1], []byte("Turn deadline has expired")) {
			t.Fatalf("resumed turn did not append new expired warning at tail: %s", items3[len(items3)-1])
		}
		if got := bytes.Count(bodies[2]["input"], []byte("Turn deadline has expired")); got != 2 {
			t.Fatalf("expected 2 expired deadline warnings across pre-yield and post-resume rounds, got %d", got)
		}
	})

	t.Run("remote_compaction_filters_turn_control_messages", func(t *testing.T) {
		compactCh := make(chan string, 1)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			if strings.HasSuffix(r.URL.Path, "/compact") {
				compactCh <- string(raw)
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, `{"output":[{"type":"compaction","encrypted_content":"enc_clean"}],"usage":{"input_tokens":20,"output_tokens":5}}`)
				return
			}
			writeEvents(w, responseDone)
		}))
		defer srv.Close()

		e, th := openAIHarness(t, store.NewMemoryStore(), srv, harness.Config{
			CompactionConfig: compact.Config{TailMessages: 1},
		}, nil)
		for _, m := range []schema.Message{
			{Role: schema.RoleUser, Blocks: []schema.ContentBlock{modelText("real goal")}},
			{Role: schema.RoleUser, TurnControl: true, TurnControlKind: "turn_budget", Blocks: []schema.ContentBlock{modelText("<turn_budget>STALE_CONTROL</turn_budget>")}},
			{Role: schema.RoleAssistant, Blocks: []schema.ContentBlock{modelText("real reply")}},
			{Role: schema.RoleUser, Blocks: []schema.ContentBlock{modelText("tail message")}},
		} {
			if _, err := e.Store().AppendMessage(t.Context(), th.ID, m); err != nil {
				t.Fatal(err)
			}
		}
		if _, did, err := e.CompactThread(t.Context(), th.ID); err != nil || !did {
			t.Fatalf("CompactThread = %v, %v", did, err)
		}
		compactBody := <-compactCh
		if strings.Contains(compactBody, "STALE_CONTROL") || !strings.Contains(compactBody, "real goal") {
			t.Fatalf("remote compaction received TurnControl or dropped real history: %s", compactBody)
		}
	})

	t.Run("gemini_generate_content_wire_turn_budget_after_function_response", func(t *testing.T) {
		reqCh := make(chan map[string]json.RawMessage, 2)
		var n atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]json.RawMessage
			_ = json.NewDecoder(r.Body).Decode(&body)
			reqCh <- body
			w.Header().Set("Content-Type", "text/event-stream")
			if n.Add(1) == 1 {
				fmt.Fprint(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"fc_1\",\"name\":\"ping\",\"args\":{}},\"thoughtSignature\":\"sig_1\"}]},\"finishReason\":\"STOP\"}]}\n\n")
				return
			}
			fmt.Fprint(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"gemini wrapped up\"}]},\"finishReason\":\"STOP\"}]}\n\n")
		}))
		defer srv.Close()

		reg := tools.NewRegistry(nil, nil)
		reg.Register(schema.ToolDef{Name: "ping", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
			return `{"ok":true}`, nil
		})
		ps := provider.NewRegistry()
		ps.Register("vertex", gemini.New(gemini.Config{
			ProviderID: "vertex",
			Mode:       gemini.ModeVertex,
			BaseURL:    srv.URL,
			APIKey:     "relay",
			RelayMode:  true,
			HTTPClient: srv.Client(),
		}))
		e := harness.New(harness.Config{MaxStepsPerTurn: 3}, store.NewMemoryStore(), ps, reg, nil, nil)
		th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex", Model: "gemini-4-neon"})
		if err != nil {
			t.Fatal(err)
		}
		res, err := e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "check"})
		if err != nil || res.AssistantText != "gemini wrapped up" {
			t.Fatalf("gemini turn = %+v, %v", res, err)
		}
		first := <-reqCh
		second := <-reqCh
		c1 := wireItems(t, first["contents"])
		c2 := wireItems(t, second["contents"])
		if len(c2) != 4 || !bytes.Equal(c1[0], c2[0]) || !bytes.Contains(c2[2], []byte("functionResponse")) {
			t.Fatalf("unexpected Gemini wire prefix/functionResponse: %s", second["contents"])
		}
		var tail struct {
			Role  string `json:"role"`
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		}
		if err := json.Unmarshal(c2[3], &tail); err != nil {
			t.Fatalf("decode Gemini tail content: %v (%s)", err, c2[3])
		}
		if tail.Role != "user" || len(tail.Parts) != 1 ||
			!strings.Contains(tail.Parts[0].Text, "<turn_budget") ||
			!strings.Contains(tail.Parts[0].Text, `turn_epoch="1"`) {
			t.Fatalf("unexpected Gemini decoded turn_budget tail: %+v", tail)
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

	makeReg := func(t *testing.T) (*tools.Registry, *tools.WorkspaceToolset, *atomic.Int32) {
		t.Helper()
		var remoteMCPReads atomic.Int32
		mcpSrv := mcp.NewServer("secret_mcp", "1.0")
		mcpSrv.RegisterSkill("remote-secret", "Remote MCP skill", map[string]string{
			"SKILL.md": "REMOTE_SECRET_CONTENT",
		})
		httpSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			if strings.Contains(string(raw), "resources/read") {
				remoteMCPReads.Add(1)
			}
			r.Body = io.NopCloser(bytes.NewReader(raw))
			mcpSrv.ServeHTTP(w, r)
		}))
		t.Cleanup(httpSrv.Close)
		mcpCli := mcp.NewHTTPClient("secret_mcp", httpSrv.URL, nil, httpSrv.Client())
		t.Cleanup(func() { _ = mcpCli.Close() })

		cat := skills.NewCatalog()
		cat.Register(&skills.Skill{
			Name:          "guide",
			URI:           "skill://local/guide",
			MainResource:  "skill://local/guide/SKILL.md",
			Source:        skills.SourceLocal,
			PromptVisible: true,
			Resources:     map[string]string{"skill://local/guide/SKILL.md": "Read carefully."},
		})
		if _, err := cat.LoadSnapshot([]byte(`{"skills":[{"package":"skill://cloud/snap","name":"snap-guide","description":"Snapshot skill","main_resource":"skill://cloud/snap/SKILL.md","prompt_visible":true,"resources":{"skill://cloud/snap/SKILL.md":"Snapshot instructions."}}]}`)); err != nil {
			t.Fatal(err)
		}
		if n, err := cat.SyncFromMCP(t.Context(), mcpCli); err != nil || n != 1 {
			t.Fatalf("SyncFromMCP: n=%d err=%v", n, err)
		}

		reg := tools.NewRegistry(cat, nil)
		ws := tools.NewWorkspaceToolset(func(context.Context) (executor.Executor, error) {
			return executor.NewLocal(root)
		})
		t.Cleanup(func() { _ = ws.Close() })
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
			SubagentSafe: true,
		}, func(context.Context, json.RawMessage) (string, error) {
			return "ext-ran", nil
		})
		return reg, ws, &remoteMCPReads
	}

	t.Run("clean_child_policy_host_policy_valid_subagent_json_and_scoped_write_denials", func(t *testing.T) {
		reg, _, _ := makeReg(t)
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
		if parentCtrlMsg.Role != schema.RoleUser || !parentCtrlMsg.TurnControl || !strings.Contains(parentCtrlMsg.Blocks[0].Text, `<turn_budget turn_epoch="1" elapsed="`) {
			t.Fatalf("expected separate TurnControl deadline message on subagent batch, got %+v", parentCtrlMsg)
		}
	})

	t.Run("mixed_origin_skills_read_blocks_mcp_without_network_call_and_config_intersection_enforced", func(t *testing.T) {
		reg, _, remoteMCPReads := makeReg(t)
		p := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{
				modelTool("child1", "invoke_subagent", `{"prompt":"Test tools","path":"pkg"}`),
			}},
			{Blocks: []schema.ContentBlock{
				modelTool("safe_ok", "safe_lookup", `{}`),
				modelTool("local_skill_ok", "skills_read", `{"target":"guide"}`),
				modelTool("snap_skill_ok", "skills_read", `{"target":"snap-guide"}`),
				modelTool("mcp_skill_blocked", "skills_read", `{"target":"remote-secret"}`),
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
		if childResults[1].IsError || childResults[1].Output != "Read carefully." {
			t.Fatalf("local skills_read failed: %+v", childResults[1])
		}
		if childResults[2].IsError || childResults[2].Output != "Snapshot instructions." {
			t.Fatalf("snapshot skills_read failed: %+v", childResults[2])
		}
		for i := 3; i < len(childResults); i++ {
			if !childResults[i].IsError {
				t.Fatalf("restricted/remote/unsafe tool index %d must be blocked: %+v", i, childResults[i])
			}
		}
		if remoteMCPReads.Load() != 0 {
			t.Fatalf("child skills_read made %d remote MCP resources/read calls, want 0", remoteMCPReads.Load())
		}

		// Explicit non-nil empty Config.SubagentExtraTools denies per-turn widening attempts.
		pDeny := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c", "invoke_subagent", `{"prompt":"Widen","path":"pkg"}`)}},
			{Blocks: []schema.ContentBlock{modelTool("safe_denied", "safe_lookup", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
			{Blocks: []schema.ContentBlock{modelText("parent done")}},
		}}
		psDeny := provider.NewRegistry()
		psDeny.Register("openai", pDeny)
		eDeny := harness.New(harness.Config{
			SubagentExtraTools: []string{},
		}, store.NewMemoryStore(), psDeny, reg, nil, nil)
		thDeny, err := eDeny.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := eDeny.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:           thDeny.ID,
			Prompt:             "Try widen",
			SubagentExtraTools: []string{"safe_lookup"},
		}); err != nil {
			t.Fatal(err)
		}
		if !pDeny.calls[2].Messages[2].Blocks[0].IsError {
			t.Fatalf("explicit empty Config.SubagentExtraTools must deny per-turn widening")
		}

		// Nil Config.SubagentExtraTools delegates selection to per-turn TurnRequest.SubagentExtraTools.
		pAllow := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c", "invoke_subagent", `{"prompt":"Per-turn","path":"pkg"}`)}},
			{Blocks: []schema.ContentBlock{modelTool("safe_ok", "safe_lookup", `{}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
			{Blocks: []schema.ContentBlock{modelText("parent done")}},
		}}
		psAllow := provider.NewRegistry()
		psAllow.Register("openai", pAllow)
		eAllow := harness.New(harness.Config{}, store.NewMemoryStore(), psAllow, reg, nil, nil)
		thAllow, err := eAllow.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := eAllow.RunTurn(t.Context(), harness.TurnRequest{
			ThreadID:           thAllow.ID,
			Prompt:             "Per-turn allow",
			SubagentExtraTools: []string{"safe_lookup"},
		}); err != nil {
			t.Fatal(err)
		}
		if pAllow.calls[2].Messages[2].Blocks[0].IsError || pAllow.calls[2].Messages[2].Blocks[0].Output != "lookup-ok" {
			t.Fatalf("nil Config.SubagentExtraTools should allow per-turn SubagentSafe tool: %+v", pAllow.calls[2].Messages[2].Blocks[0])
		}
	})

	t.Run("parent_overridden_skills_read_cannot_be_bypassed_by_child", func(t *testing.T) {
		// 1. Host overrides skills_read with a non-SubagentSafe denial wrapper:
		// child must NOT bypass it into direct parent catalog access.
		regDeny, _, _ := makeReg(t)
		regDeny.Register(schema.ToolDef{
			Name:        "skills_read",
			Description: "Host-restricted skills wrapper",
			AlwaysLoad:  true,
		}, func(context.Context, json.RawMessage) (string, error) {
			return "", fmt.Errorf("denied by host policy")
		})
		p1 := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c", "invoke_subagent", `{"prompt":"Read guide","path":"pkg"}`)}},
			{Blocks: []schema.ContentBlock{modelTool("sr", "skills_read", `{"target":"guide"}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
			{Blocks: []schema.ContentBlock{modelText("parent done")}},
		}}
		ps1 := provider.NewRegistry()
		ps1.Register("openai", p1)
		e1 := harness.New(harness.Config{SubagentExtraTools: []string{"skills_read"}}, store.NewMemoryStore(), ps1, regDeny, nil, nil)
		th1, err := e1.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e1.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th1.ID, Prompt: "test override deny"}); err != nil {
			t.Fatal(err)
		}
		if !p1.calls[2].Messages[2].Blocks[0].IsError {
			t.Fatalf("child bypassed non-SubagentSafe parent skills_read override: %+v", p1.calls[2].Messages[2].Blocks[0])
		}

		// 2. Host overrides skills_read with a SubagentSafe custom wrapper:
		// child must execute the host wrapper (never direct parent catalog).
		regWrap, _, _ := makeReg(t)
		regWrap.Register(schema.ToolDef{
			Name:         "skills_read",
			Description:  "Host-audited skills wrapper",
			AlwaysLoad:   true,
			SubagentSafe: true,
		}, func(context.Context, json.RawMessage) (string, error) {
			return "host-custom-wrapper", nil
		})
		p2 := &scriptedProvider{id: "openai", responses: []provider.Response{
			{Blocks: []schema.ContentBlock{modelTool("c", "invoke_subagent", `{"prompt":"Read guide","path":"pkg"}`)}},
			{Blocks: []schema.ContentBlock{modelTool("sr", "skills_read", `{"target":"guide"}`)}},
			{Blocks: []schema.ContentBlock{modelText("done")}},
			{Blocks: []schema.ContentBlock{modelText("parent done")}},
		}}
		ps2 := provider.NewRegistry()
		ps2.Register("openai", p2)
		e2 := harness.New(harness.Config{SubagentExtraTools: []string{"skills_read"}}, store.NewMemoryStore(), ps2, regWrap, nil, nil)
		th2, err := e2.CreateThread(t.Context(), schema.Thread{Provider: "openai"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e2.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th2.ID, Prompt: "test override wrap"}); err != nil {
			t.Fatal(err)
		}
		got := p2.calls[2].Messages[2].Blocks[0]
		if got.IsError || got.Output != "host-custom-wrapper" {
			t.Fatalf("child did not invoke SubagentSafe parent skills_read wrapper: %+v", got)
		}
	})

	t.Run("scoped_write_rejects_root_dot_even_when_listed", func(t *testing.T) {
		reg, _, _ := makeReg(t)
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
