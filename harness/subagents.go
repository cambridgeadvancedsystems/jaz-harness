package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

const (
	defaultMaxConcurrentSubagents = 8
	maxConcurrentSubagentsCap     = 32
	maxSubagentResultBytes        = 12 << 10
	subagentPolicyRevision        = "harness/subagent/v1"
)

type turnBudget struct {
	steps       atomic.Int64
	maxSteps    int
	children    chan struct{}
	heartbeatMu sync.Mutex
}

func (b *turnBudget) acquireStep(reserve int64) bool {
	if b.maxSteps <= 0 {
		return true
	}
	for remaining := b.steps.Load(); remaining > reserve; remaining = b.steps.Load() {
		if b.steps.CompareAndSwap(remaining, remaining-1) {
			return true
		}
	}
	return false
}

type subagentResult struct {
	ID     string       `json:"id"`
	Status string       `json:"status"`
	Path   string       `json:"path"`
	Mode   string       `json:"mode"`
	Output string       `json:"output"`
	Error  string       `json:"error,omitempty"`
	Steps  int          `json:"steps"`
	Usage  schema.Usage `json:"usage"`
}

func (e *Engine) invokeSubagent(ctx context.Context, th schema.Thread, parent TurnRequest, budget *turnBudget, req tools.SubagentRequest) (tools.Result, error) {
	scope, err := executor.WorkspacePath(req.Path)
	if err != nil {
		return tools.Result{}, err
	}
	writable := req.Mode == "scoped_write"
	if writable {
		allowAll := e.cfg.SubagentAllowScopedWrite || parent.SubagentAllowScopedWrite
		switch {
		case len(parent.SubagentWritablePaths) > 0:
			if !canDelegateWrite(scope, parent.SubagentWritablePaths) {
				return tools.Result{}, fmt.Errorf("scoped_write is not authorized for directory %q (authorized paths: %s)", scope, strings.Join(parent.SubagentWritablePaths, ", "))
			}
		case allowAll:
			// Explicitly authorized via SubagentAllowScopedWrite.
		default:
			return tools.Result{}, fmt.Errorf("scoped_write is not authorized for directory %q: no SubagentWritablePaths were configured for this turn (use read_only mode, or configure TurnRequest.SubagentWritablePaths or SubagentAllowScopedWrite)", scope)
		}
	}
	select {
	case budget.children <- struct{}{}:
		defer func() { <-budget.children }()
	case <-ctx.Done():
		return tools.Result{}, ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return tools.Result{}, err
	}
	if budget.maxSteps > 0 && budget.steps.Load() <= 1 {
		return tools.Result{}, fmt.Errorf("insufficient remaining turn steps for delegation")
	}

	childTools := e.buildSubagentTools(parent, scope, writable)
	policy := buildSubagentPolicy(scope, req.Mode, childTools, req, parent, budget)
	cfg := Config{
		MaxStepsPerTurn:        req.MaxSteps,
		EnableNativeCache:      e.cfg.EnableNativeCache,
		AutoCompact:            e.cfg.AutoCompact,
		NativeServerCompaction: e.cfg.NativeServerCompaction,
		CompactionConfig:       e.cfg.CompactionConfig,
		Policy:                 policy,
	}
	child := New(cfg, store.NewMemoryStore(), e.providers, childTools, nil, nil)
	childThread, err := child.CreateThread(ctx, schema.Thread{
		Provider:        th.Provider,
		Model:           th.Model,
		ReasoningEffort: th.ReasoningEffort,
		SystemPrompt:    "",
	})
	if err != nil {
		return tools.Result{}, err
	}
	maxOut := parent.MaxOutputTokens
	if modelLimit := schema.LookupModel(th.Provider, th.Model).MaxOutputTokens; maxOut > 0 && modelLimit > 0 {
		maxOut = min(maxOut, modelLimit)
	}
	res, runErr := child.runTurn(ctx, TurnRequest{
		ThreadID:           childThread.ID,
		Prompt:             req.Prompt,
		MaxOutputTokens:    maxOut,
		TurnDeadline:       parent.TurnDeadline,
		TurnStartedAt:      parent.TurnStartedAt,
		AuthorizationScope: parent.AuthorizationScope,
		DiagnosticKey:      parent.DiagnosticKey,
		Heartbeat: func(detail string) {
			if parent.Heartbeat != nil {
				budget.heartbeatMu.Lock()
				defer budget.heartbeatMu.Unlock()
				parent.Heartbeat("subagent:" + detail)
			}
		},
	}, budget, true)
	out := subagentResult{
		ID:     childThread.ID,
		Status: res.Status,
		Path:   scope,
		Mode:   req.Mode,
		Output: tools.TruncateUTF8(res.AssistantText, maxSubagentResultBytes),
		Steps:  res.Steps,
		Usage:  res.Usage,
	}
	if runErr != nil {
		if out.Status == "" {
			out.Status = "failed"
		}
		out.Error = tools.TruncateUTF8(runErr.Error(), 1024)
	}
	raw, err := json.Marshal(out)
	if err != nil {
		return tools.Result{}, err
	}
	return tools.Result{Text: string(raw), Usage: res.Usage, Metadata: map[string]any{
		"subagent_id":     out.ID,
		"subagent_status": out.Status,
	}}, nil
}

func (e *Engine) buildSubagentTools(parent TurnRequest, scope string, writable bool) *tools.Registry {
	hook := parent.SubagentTools
	if hook == nil {
		hook = e.cfg.SubagentTools
	}
	if hook != nil {
		if custom := hook(e.tools, scope, writable); custom != nil {
			return custom
		}
	}
	allowExec := e.cfg.SubagentAllowExec || parent.SubagentAllowExec
	var extra []string
	if len(e.cfg.SubagentExtraTools) > 0 {
		extra = append(extra, e.cfg.SubagentExtraTools...)
	}
	if len(parent.SubagentExtraTools) > 0 {
		extra = append(extra, parent.SubagentExtraTools...)
	}
	if !allowExec && len(extra) == 0 {
		return e.tools.ChildWorkspace(scope, writable)
	}
	return e.tools.ChildWorkspaceWithOptions(scope, writable, tools.ChildWorkspaceOptions{
		AllowExec:  allowExec,
		ExtraTools: extra,
	})
}

func buildSubagentPolicy(scope, mode string, childTools *tools.Registry, req tools.SubagentRequest, parent TurnRequest, budget *turnBudget) provider.StablePolicy {
	var b strings.Builder
	b.WriteString("You are a delegated subagent executing a focused task in an isolated context.\n")
	b.WriteString("Complete the delegated task using only the tools available in this session and report findings or edits concisely.\n")
	fmt.Fprintf(&b, "- Workspace scope: %q (mode: %s). All workspace paths are relative to the delegated directory.\n", scope, mode)

	defs := childTools.AllToolDefs()
	if len(defs) > 0 {
		names := make([]string, 0, len(defs))
		for _, d := range defs {
			names = append(names, d.Name)
		}
		fmt.Fprintf(&b, "- Available tools: %s.\n", strings.Join(names, ", "))
	} else {
		b.WriteString("- Available tools: none. Answer directly from the delegated prompt.\n")
	}

	fmt.Fprintf(&b, "- Output limit: your final response is truncated at %d bytes (~%d KiB). Keep your summary concise and structured.\n", maxSubagentResultBytes, maxSubagentResultBytes/1024)

	effSteps := req.MaxSteps
	if budget != nil && budget.maxSteps > 0 {
		sharedRem := int(max(budget.steps.Load()-1, 0))
		if effSteps <= 0 || sharedRem < effSteps {
			effSteps = sharedRem
		}
	}
	if effSteps > 0 {
		fmt.Fprintf(&b, "- Step budget: at most %d model steps. Plan tool calls efficiently and leave your final step to summarize.\n", effSteps)
	}

	if !parent.TurnDeadline.IsZero() {
		rem := max(time.Until(parent.TurnDeadline), 0)
		fmt.Fprintf(&b, "- Time budget: approximately %s remaining before the parent turn deadline. Finish and return your summary before time runs out.\n", formatCompactDuration(rem))
	}

	return provider.StablePolicy{
		Revision:     subagentPolicyRevision,
		Instructions: strings.TrimSpace(b.String()),
	}
}

func canDelegateWrite(scope string, allowed []string) bool {
	if scope == "." {
		return false
	}
	for _, raw := range allowed {
		candidate, err := executor.WorkspacePath(raw)
		if err == nil && candidate != "." && (scope == candidate || strings.HasPrefix(scope, candidate+"/")) {
			return true
		}
	}
	return false
}
