package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

const (
	maxConcurrentSubagents = 4
	maxSubagentResultBytes = 12 << 10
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
	if writable && !canDelegateWrite(scope, parent.SubagentWritablePaths) {
		return tools.Result{}, fmt.Errorf("scoped_write is not authorized for directory %q", scope)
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
	policy := e.stablePolicy()
	if parent.Resume != nil && parent.Resume.Prefix != nil {
		policy = parent.Resume.Prefix.Policy
	} else if parent.Policy != nil {
		policy = *parent.Policy
	}
	policy.Revision += "/delegate/v1"
	policy.Instructions += "\n\nComplete the delegated task and report findings or edits concisely. Workspace paths are relative to the delegated directory."
	cfg := Config{
		MaxStepsPerTurn:        req.MaxSteps,
		EnableNativeCache:      e.cfg.EnableNativeCache,
		AutoCompact:            e.cfg.AutoCompact,
		NativeServerCompaction: e.cfg.NativeServerCompaction,
		CompactionConfig:       e.cfg.CompactionConfig,
		Policy:                 policy,
	}
	child := New(cfg, store.NewMemoryStore(), e.providers, e.tools.ChildWorkspace(scope, writable), nil, nil)
	childThread, err := child.CreateThread(ctx, schema.Thread{
		Provider:        th.Provider,
		Model:           th.Model,
		ReasoningEffort: th.ReasoningEffort,
		SystemPrompt:    th.SystemPrompt,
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
