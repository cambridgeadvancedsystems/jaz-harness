package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/executor"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

type workspaceTool struct {
	op          executor.WorkspaceOperation
	description string
	input       string
}

var searchTools = []workspaceTool{
	{executor.WorkspaceGrep, "Search workspace text with a regular expression and return path:line:text matches. Use literal for exact search and glob to filter files.", `{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"glob":{"type":"string"},"literal":{"type":"boolean"},"ignore_case":{"type":"boolean"},"limit":{"type":"integer","minimum":1,"maximum":1000}},"required":["pattern"]}`},
	{executor.WorkspaceGlob, "Find workspace files by glob pattern, including ** for any number of directories.", `{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":1000}},"required":["pattern"]}`},
}

var editTools = []workspaceTool{
	{executor.WorkspaceEdit, "Replace a unique exact string in a UTF-8 workspace file. Use replace_all to replace every nonoverlapping match.", `{"type":"object","properties":{"path":{"type":"string"},"old_text":{"type":"string"},"new_text":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["path","old_text","new_text"]}`},
	{executor.WorkspacePatch, "Apply a multi-file patch with exact context. Use *** Begin Patch, *** Add File: path, *** Delete File: path, or *** Update File: path (optionally *** Move to: path), then @@ hunks with space/+/- lines and optional *** End of File, then *** End Patch.", `{"type":"object","properties":{"patch":{"type":"string"}},"required":["patch"]}`},
}

var inspectionTools = []workspaceTool{
	{executor.WorkspaceRead, "Read a UTF-8 file relative to the delegated directory.", `{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`},
	{executor.WorkspaceList, "List files in a directory relative to the delegated directory.", `{"type":"object","properties":{"path":{"type":"string"}}}`},
}

func (w *WorkspaceToolset) registerStructured(reg *Registry, specs []workspaceTool, scope string, parent *Registry) {
	for _, spec := range specs {
		name := string(spec.op)
		if parent != nil && !parent.Has(name) {
			continue
		}
		reg.RegisterRich(schema.ToolDef{
			Name:        name,
			Description: spec.description,
			InputSchema: json.RawMessage(spec.input),
			AlwaysLoad:  true,
			Category:    "workspace",
		}, func(ctx context.Context, args json.RawMessage) (Result, error) {
			var p executor.WorkspaceRequest
			if err := json.Unmarshal(args, &p); err != nil {
				return Result{}, err
			}
			p.Scope = scope
			p.Operation = spec.op
			return w.runStructured(ctx, p, parent == nil)
		})
	}
}

func (w *WorkspaceToolset) runStructured(ctx context.Context, p executor.WorkspaceRequest, showRules bool) (Result, error) {
	ex, prefix, err := w.attach(ctx, showRules)
	if err != nil {
		return Result{}, err
	}
	if wrapper, ok := ex.(executor.AttachedExecutor); ok {
		ex, err = wrapper.EnsureAttached(ctx)
		if err != nil {
			return Result{}, err
		}
	}

	// Preserve edit_file's existing absolute path input for workspace files.
	// Scoped tools and multi-file patches always take relative paths.
	if showRules && p.Operation == executor.WorkspaceEdit {
		p.Path, err = executor.RelativeWorkspacePath(ex.WorkspaceDir(), p.Path)
		if err != nil {
			return Result{}, err
		}
	}

	advanced, ok := ex.(executor.WorkspaceExecutor)
	if !ok {
		return Result{}, errors.New("executor does not support rooted workspace operations")
	}
	res, err := advanced.RunWorkspace(ctx, p)
	if err != nil {
		return Result{}, fmt.Errorf("%s: %w", p.Operation, err)
	}
	out := Result{Text: TruncateUTF8(prefix+res.Text, w.outputLimit()), Diffs: res.Diffs}
	if len(res.Diffs) != 0 {
		out.Kind = "edit"
	}
	return out, nil
}

// ChildWorkspaceOptions configures optional extra read-only tools for a
// delegated subagent's tool registry. Only host-owned tools explicitly marked
// SubagentSafe (and never parent gateways, workspace/image tools, run-control
// tools, or external MCP/plugin tools) can be exposed via ExtraTools.
type ChildWorkspaceOptions struct {
	ExtraTools []string
}

// ChildWorkspace exposes only bounded filesystem operations already available
// on the parent. Child tool arguments cannot override the delegated directory.
func (r *Registry) ChildWorkspace(scope string, writable bool) *Registry {
	return r.ChildWorkspaceWithOptions(scope, writable, ChildWorkspaceOptions{})
}

// ChildWorkspaceWithOptions builds a scoped child tool registry with optional
// positively-declared host-owned SubagentSafe extra tools.
func (r *Registry) ChildWorkspaceWithOptions(scope string, writable bool, opts ChildWorkspaceOptions) *Registry {
	child := newRegistry(nil, nil)
	r.mu.RLock()
	workspace := r.workspace
	r.mu.RUnlock()
	if workspace != nil {
		parent := workspace
		scopedWS := NewWorkspaceToolset(func(ctx context.Context) (executor.Executor, error) {
			ex, _, err := parent.attach(ctx, false)
			if err != nil {
				return nil, err
			}
			if wrapper, ok := ex.(executor.AttachedExecutor); ok {
				return wrapper.EnsureAttached(ctx)
			}
			return ex, nil
		})
		scopedWS.SetMaxOutputBytes(parent.outputLimit())
		scopedWS.registerStructured(child, inspectionTools, scope, r)
		scopedWS.registerStructured(child, searchTools, scope, r)
		if writable {
			scopedWS.registerStructured(child, editTools, scope, r)
		}
	}
	if len(opts.ExtraTools) > 0 {
		r.mu.RLock()
		catalog := r.skills
		for _, rawName := range opts.ExtraTools {
			name := strings.TrimSpace(rawName)
			if name == "" || isSubagentRestrictedExtraTool(name) || child.Has(name) {
				continue
			}
			ent, ok := r.entries[name]
			if !ok {
				continue
			}
			// Built-in skills_read in a child subagent must NEVER invoke
			// parent MCP clients and must NEVER bypass a host-overridden
			// skills_read registration; expose the local/snapshot-only reader
			// ONLY when the unmodified built-in entry is active.
			if name == "skills_read" && ent.builtin && catalog != nil {
				child.Register(schema.ToolDef{
					Name:        "skills_read",
					Description: "Read a local or snapshot skill's SKILL.md instructions or reference document by skill name or skill:// URI.",
					InputSchema: json.RawMessage(`{"type":"object","properties":{"target":{"type":"string","description":"Skill name or skill:// URI"}},"required":["target"]}`),
					AlwaysLoad:  true,
					Category:    "core",
				}, func(_ context.Context, args json.RawMessage) (string, error) {
					var p struct {
						Target string `json:"target"`
					}
					if err := json.Unmarshal(args, &p); err != nil {
						return "", err
					}
					return catalog.ReadLocal(p.Target)
				})
				continue
			}
			// Require positive host-owned delegability; never promote external
			// MCP/plugin handlers or raw workspace tools into a child registry.
			if !ent.def.SubagentSafe || ent.def.ServerID != "" || ent.def.PluginID != "" || ent.def.Category == "workspace" {
				continue
			}
			def := ent.def
			def.DeferLoading = false
			def.AlwaysLoad = true
			child.RegisterRich(def, ent.handler)
		}
		r.mu.RUnlock()
	}
	return child
}

func isSubagentRestrictedExtraTool(name string) bool {
	switch name {
	case SubagentTool, "subagent", PlanTool,
		"call_tool", "search_tools", "plugins_search",
		"exec_command", "write_file", "edit_file", "apply_patch",
		"read_file", "list_dir", "grep", "glob",
		"view_image", "generate_image":
		return true
	default:
		return false
	}
}
