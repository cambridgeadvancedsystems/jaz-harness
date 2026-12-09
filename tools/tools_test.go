package tools_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"unicode/utf8"

	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/mcp"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/skills"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

func TestDeferredBM25AndMCPSkillsAndLazyWorkspace(t *testing.T) {
	// 1. Skills catalog: local dir + compiled snapshot + remote SEP-2640 MCP server!
	skillDir := t.TempDir()
	localSkill := filepath.Join(skillDir, "deploy-prod")
	if err := os.MkdirAll(localSkill, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(localSkill, "SKILL.md"), []byte("---\nname: deploy-prod\ndescription: Production release checklist\n---\nRun canary first."), 0o644)

	cat := skills.NewCatalog()
	if n, err := cat.LoadDir(skillDir, ""); err != nil || n != 1 {
		t.Fatalf("LoadDir: n=%d err=%v", n, err)
	}
	snapJSON := []byte(`{"skills":[{"package":"skill://cloud/tender-review","name":"tender-review","description":"Diesel generator tender review","alias_root":"skill://cloud","main_resource":"skill://cloud/tender-review/SKILL.md","prompt_visible":true,"resources":{"skill://cloud/tender-review/SKILL.md":"Check prime vs standby rating."}}]}`)
	if n, err := cat.LoadSnapshot(snapJSON); err != nil || n != 1 {
		t.Fatalf("LoadSnapshot: n=%d err=%v", n, err)
	}

	mcpSrv := mcp.NewServer("crm", "1.0")
	mcpSrv.RegisterTool(mcp.Tool{
		Name:        "search_deals",
		Description: "Find active sales deals in CRM",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}}}`),
	}, func(_ context.Context, args json.RawMessage) (mcp.CallToolResult, error) {
		return mcp.CallToolResult{Content: []mcp.ToolContent{{Type: "text", Text: "Deal #42 matches " + string(args)}}}, nil
	})
	mcpSrv.RegisterSkill("crm-triage", "Inbound email triage workflow", map[string]string{
		"SKILL.md": "---\nname: crm-triage\ndescription: Inbound email triage workflow\n---\nSkip newsletters.",
	})
	ts := httptest.NewServer(mcpSrv)
	defer ts.Close()
	mcpCli := mcp.NewHTTPClient("crm", ts.URL, nil, ts.Client())
	defer mcpCli.Close()

	plugs := skills.NewPluginRegistry()
	plugs.Register(skills.Plugin{
		ID:          "salesforce",
		Name:        "Salesforce",
		Description: "CRM integration",
		Status:      skills.PluginDisconnected,
		Enabled:     true,
	})

	reg := tools.NewRegistry(cat, plugs)
	tc, sc, err := reg.RegisterMCPServer(context.Background(), mcpCli)
	if err != nil || tc != 1 || sc != 1 {
		t.Fatalf("RegisterMCPServer: tools=%d skills=%d err=%v", tc, sc, err)
	}
	for i := range 30 {
		name := fmt.Sprintf("erp_tool_%02d", i)
		reg.Register(schema.ToolDef{
			Name:         name,
			Description:  "Unrelated ERP action",
			DeferLoading: true,
		}, func(_ context.Context, _ json.RawMessage) (string, error) { return "ok", nil })
	}

	// Universal mode keeps active tool list tiny (gateway only, no 31 deferred tools).
	universalDefs := reg.ActiveToolDefs(false)
	for _, d := range universalDefs {
		if d.Name == "crm_search_deals" {
			t.Fatal("deferred tool must not be sent upfront in universal mode")
		}
	}
	// Anthropic native mode sends deferred tools with DeferLoading=true and omits search_tools/call_tool.
	nativeDefs := reg.ActiveToolDefs(true)
	foundDeferredCRM := false
	for _, d := range nativeDefs {
		if d.Name == "search_tools" || d.Name == "call_tool" {
			t.Fatalf("gateway tool %s should be omitted in native tool search mode", d.Name)
		}
		if d.Name == "crm_search_deals" && d.DeferLoading {
			foundDeferredCRM = true
		}
	}
	if !foundDeferredCRM {
		t.Fatal("expected crm_search_deals with DeferLoading=true in native mode")
	}

	// BM25 search finds crm_search_deals first, and call_tool invokes it.
	searchOut, err := reg.Execute(context.Background(), "search_tools", json.RawMessage(`{"query":"sales deals crm","limit":3}`))
	if err != nil || !strings.Contains(searchOut, "crm_search_deals") {
		t.Fatalf("search_tools failed: err=%v out=%s", err, searchOut)
	}
	callOut, err := reg.Execute(context.Background(), "call_tool", json.RawMessage(`{"name":"crm_search_deals","arguments":{"query":"ACME"}}`))
	if err != nil || !strings.Contains(callOut, "Deal #42") {
		t.Fatalf("call_tool failed: err=%v out=%s", err, callOut)
	}

	// skills_read serves all 3 sources and frames MCP skills as untrusted.
	mcpSkillText, err := reg.Execute(context.Background(), "skills_read", json.RawMessage(`{"target":"crm-triage"}`))
	if err != nil || !strings.Contains(mcpSkillText, `<untrusted_mcp_skill server="crm"`) || !strings.Contains(mcpSkillText, "Skip newsletters.") {
		t.Fatalf("MCP skill read failed: err=%v out=%s", err, mcpSkillText)
	}
	snapSkillText, err := reg.Execute(context.Background(), "skills_read", json.RawMessage(`{"target":"tender-review"}`))
	if err != nil || !strings.Contains(snapSkillText, "prime vs standby") {
		t.Fatalf("snapshot skill read failed: err=%v out=%s", err, snapSkillText)
	}

	// Plugins search returns jaz://plugin/salesforce/connect card link.
	plugOut, err := reg.Execute(context.Background(), "plugins_search", json.RawMessage(`{"query":"salesforce"}`))
	if err != nil || !strings.Contains(plugOut, "jaz://plugin/salesforce/connect") {
		t.Fatalf("plugins_search failed: err=%v out=%s", err, plugOut)
	}

	// Lazy workspace: 0 claims until a workspace tool is actually invoked!
	wsRoot := t.TempDir()
	_ = os.WriteFile(filepath.Join(wsRoot, "AGENTS.md"), []byte("Always run go test."), 0o644)
	var claims atomic.Int32
	wsTools := tools.NewWorkspaceToolset(func(_ context.Context) (executor.Executor, error) {
		claims.Add(1)
		return executor.NewLocal(wsRoot)
	})
	wsTools.RegisterInto(reg)
	if claims.Load() != 0 || wsTools.Attached() {
		t.Fatal("sandbox must not be claimed at registration time")
	}

	writeOut, err := reg.Execute(context.Background(), "write_file", json.RawMessage(`{"path":"hello.txt","content":"hello world"}`))
	if err != nil || claims.Load() != 1 || !strings.Contains(writeOut, "Always run go test.") {
		t.Fatalf("first workspace call should claim once and prepend AGENTS.md: err=%v claims=%d out=%s", err, claims.Load(), writeOut)
	}
	if _, err := reg.Execute(context.Background(), "edit_file", json.RawMessage(`{"path":"hello.txt","old_text":"world","new_text":"jaz"}`)); err != nil {
		t.Fatalf("edit_file failed: %v", err)
	}
	execOut, err := reg.Execute(context.Background(), "exec_command", json.RawMessage(`{"command":"cat hello.txt"}`))
	if err != nil || !strings.Contains(execOut, "hello jaz") || claims.Load() != 1 {
		t.Fatalf("exec_command failed: err=%v claims=%d out=%s", err, claims.Load(), execOut)
	}
}

func TestEagerCoreImmutableAndExternalToolsStrictlyDeferred(t *testing.T) {
	cat := skills.NewCatalog()
	plugs := skills.NewPluginRegistry()
	reg := tools.NewRegistry(cat, plugs)

	wsRoot := t.TempDir()
	ws := tools.NewWorkspaceToolset(func(_ context.Context) (executor.Executor, error) {
		return executor.NewLocal(wsRoot)
	})
	ws.RegisterInto(reg)

	beforeRaw, _ := json.Marshal(reg.ActiveToolDefs(false))

	// Register external MCP server (even passing deferLoading=false) and plugin tools mid-thread.
	mcpSrv := mcp.NewServer("jira", "1.0")
	mcpSrv.RegisterTool(mcp.Tool{
		Name:        "create_issue",
		Description: "Create Jira issue",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"title":{"type":"string"}}}`),
	}, func(_ context.Context, _ json.RawMessage) (mcp.CallToolResult, error) {
		return mcp.CallToolResult{Content: []mcp.ToolContent{{Type: "text", Text: "JIRA-1"}}}, nil
	})
	ts := httptest.NewServer(mcpSrv)
	defer ts.Close()
	mcpCli := mcp.NewHTTPClient("jira", ts.URL, nil, ts.Client())
	defer mcpCli.Close()

	if n, _, err := reg.RegisterMCPServer(context.Background(), mcpCli); err != nil || n != 1 {
		t.Fatalf("RegisterMCPServer failed: n=%d err=%v", n, err)
	}
	reg.RegisterPluginTool("slack", schema.ToolDef{
		Name:        "slack_post",
		Description: "Post message to Slack",
		AlwaysLoad:  true, // must be forced deferred!
	}, func(_ context.Context, _ json.RawMessage) (string, error) { return "posted", nil })

	// Search & invoke deferred tools via gateway.
	if _, err := reg.Execute(context.Background(), "search_tools", json.RawMessage(`{"query":"jira slack"}`)); err != nil {
		t.Fatal(err)
	}
	if out, err := reg.Execute(context.Background(), "call_tool", json.RawMessage(`{"name":"jira_create_issue","arguments":{"title":"bug"}}`)); err != nil || out != "JIRA-1" {
		t.Fatalf("call_tool failed: err=%v out=%q", err, out)
	}

	// Universal eager core schema MUST remain 100% byte-identical!
	afterRaw, _ := json.Marshal(reg.ActiveToolDefs(false))
	if string(beforeRaw) != string(afterRaw) {
		t.Fatalf("eager core mutated mid-thread!\nbefore=%s\nafter=%s", beforeRaw, afterRaw)
	}

	// Anthropic native tool search mode marks both external MCP & plugin tools DeferLoading=true.
	nativeDefs := reg.ActiveToolDefs(true)
	seen := map[string]bool{}
	for _, d := range nativeDefs {
		if d.Name == "jira_create_issue" || d.Name == "slack_post" {
			if !d.DeferLoading || d.AlwaysLoad {
				t.Fatalf("external tool %s must be strictly deferred in native mode: %+v", d.Name, d)
			}
			seen[d.Name] = true
		}
	}
	if !seen["jira_create_issue"] || !seen["slack_post"] {
		t.Fatalf("expected external deferred tools in native mode, saw=%v", seen)
	}

	// UTF-8 rune-safe truncation must never produce invalid UTF-8.
	multiByte := strings.Repeat("🔥界", 400)
	trimmed := tools.TruncateUTF8(multiByte, 120)
	if !strings.Contains(trimmed, "[truncated") {
		t.Fatalf("expected explicit truncation marker, got %q", trimmed)
	}
	if len(trimmed) > 120 || !utf8.ValidString(trimmed) {
		t.Fatalf("TruncateUTF8 corrupted UTF-8: %q", trimmed)
	}
}

func TestUpdatePlanSanitizesPrefixesAndRejectsInvalidMarkdown(t *testing.T) {
	reg := tools.NewRegistry(nil, nil)
	var captured schema.PlanUpdate
	ctx := tools.WithRunControl(context.Background(), tools.RunControl{
		UpdatePlan: func(_ context.Context, plan schema.PlanUpdate) error {
			captured = plan
			return nil
		},
	})

	validArgs := `{"explanation":"Progress","plan":[
		{"step":"- Read inputs","status":"completed"},
		{"step":"*\tRun tests","status":"in_progress"},
		{"step":"+ Build binary","status":"pending"},
		{"step":"1. Inspect code","status":"pending"},
		{"step":"12) Verify output","status":"pending"},
		{"step":"  3.\t  Trimmed step  ","status":"pending"},
		{"step":"- 1. Nested prefix","status":"pending"},
		{"step":"-flag value","status":"pending"},
		{"step":"1999 release notes","status":"pending"},
		{"step":"3.14 approximation","status":"pending"},
		{"step":"` + strings.Repeat("界", 240) + `","status":"pending"}
	]}`
	if out, err := reg.Execute(ctx, tools.PlanTool, json.RawMessage(validArgs)); err != nil || out != "Plan updated" {
		t.Fatalf("update_plan rejected valid sanitized steps: out=%q err=%v", out, err)
	}
	want := []string{
		"Read inputs",
		"Run tests",
		"Build binary",
		"Inspect code",
		"Verify output",
		"Trimmed step",
		"Nested prefix",
		"-flag value",
		"1999 release notes",
		"3.14 approximation",
		strings.Repeat("界", 240),
	}
	if len(captured.Plan) != len(want) {
		t.Fatalf("got %d plan items, want %d: %+v", len(captured.Plan), len(want), captured.Plan)
	}
	for i, w := range want {
		if captured.Plan[i].Content != w {
			t.Fatalf("step %d = %q, want %q", i, captured.Plan[i].Content, w)
		}
	}

	invalidSteps := []string{
		"",
		"   ",
		"-",
		"- ",
		" - \t ",
		"- - ",
		"1.",
		"1. ",
		"2)",
		"2) ",
		"1. - 2) ",
		"# Heading",
		"#\tTab heading",
		"## Subheading",
		"- # Nested heading",
		"#",
		"```go",
		"~~~go",
		">",
		"> blockquote",
		">\ttab quote",
		"| col1 | col2 |",
		"line one\n",
		"\nline one",
		"line one\nline two",
		"- line one\r\nline two",
		"line one\u2028line two",
		"line one\u2029line two",
		strings.Repeat("x", 241),
		strings.Repeat("界", 241),
		strings.Repeat(" ", 600) + "padded",
	}
	for _, bad := range invalidSteps {
		payload, _ := json.Marshal(map[string]any{
			"plan": []map[string]any{{"step": bad, "status": "pending"}},
		})
		if _, err := reg.Execute(ctx, tools.PlanTool, payload); err == nil {
			t.Fatalf("expected update_plan to reject invalid step %q", bad)
		}
	}
}
