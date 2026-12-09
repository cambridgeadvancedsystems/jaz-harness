package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const (
	PlanTool     = "update_plan"
	SubagentTool = "invoke_subagent"
)

type gatewayCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

// IsPlanUpdate reports whether a direct or gateway call replaces the current
// plan. Multiple replacements in one model response must run in model order.
func IsPlanUpdate(name string, args json.RawMessage) bool {
	if name == "call_tool" {
		var call gatewayCall
		return json.Unmarshal(args, &call) == nil && call.Name == PlanTool
	}
	return name == PlanTool
}

// IsSubagentCall reports whether a direct or gateway call invokes a subagent.
func IsSubagentCall(name string, args json.RawMessage) bool {
	if name == "call_tool" {
		var call gatewayCall
		if json.Unmarshal(args, &call) == nil {
			return call.Name == SubagentTool || call.Name == "subagent"
		}
		return false
	}
	return name == SubagentTool || name == "subagent"
}

type RunControl struct {
	UpdatePlan     func(context.Context, schema.PlanUpdate) error
	InvokeSubagent func(context.Context, SubagentRequest) (Result, error)
}

type SubagentRequest struct {
	Prompt   string `json:"prompt"`
	Path     string `json:"path,omitempty"`
	Mode     string `json:"mode,omitempty"`
	MaxSteps int    `json:"max_steps,omitempty"`
}

type runControlKey struct{}

func WithRunControl(ctx context.Context, control RunControl) context.Context {
	return context.WithValue(ctx, runControlKey{}, control)
}

func runControl(ctx context.Context) RunControl {
	control, _ := ctx.Value(runControlKey{}).(RunControl)
	return control
}

func (r *Registry) registerRunControl() {
	r.Register(schema.ToolDef{
		Name:        PlanTool,
		Description: "Replace the live progress checklist. Keep steps short, with at most one in_progress step.",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"explanation":{"type":"string","maxLength":500},"plan":{"type":"array","maxItems":30,"items":{"type":"object","properties":{"step":{"type":"string","maxLength":240},"status":{"type":"string","enum":["pending","in_progress","completed"]}},"required":["step","status"],"additionalProperties":false}}},"required":["plan"],"additionalProperties":false}`),
		AlwaysLoad:  true,
		Category:    "core",
	}, updatePlan)
	r.RegisterRich(schema.ToolDef{
		Name:        SubagentTool,
		Description: "Delegate a task to a child with its own context. Provide relevant context in prompt. Workspace paths are relative. Read-only is the default; scoped edits require host authorization. Omit max_steps unless a step limit is needed.",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"prompt":{"type":"string","maxLength":8000},"path":{"type":"string"},"mode":{"type":"string","enum":["read_only","scoped_write"]},"max_steps":{"type":"integer","minimum":1}},"required":["prompt"],"additionalProperties":false}`),
		AlwaysLoad:  true,
		Category:    "core",
	}, invokeSubagent)
}

func updatePlan(ctx context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		Explanation string `json:"explanation"`
		Plan        []struct {
			Step   string            `json:"step"`
			Status schema.PlanStatus `json:"status"`
		} `json:"plan"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", err
	}
	if args.Plan == nil || len(args.Plan) > 30 {
		return "", errors.New("plan must be an array of up to 30 steps")
	}
	if utf8.RuneCountInString(args.Explanation) > 500 {
		return "", errors.New("explanation must be at most 500 characters")
	}
	update := schema.PlanUpdate{
		Explanation: strings.TrimSpace(args.Explanation),
		Plan:        make([]schema.PlanEntry, 0, len(args.Plan)),
	}
	active := false
	for i, step := range args.Plan {
		if utf8.RuneCountInString(step.Step) > maxRawPlanStepRunes || hasVerticalSeparator(step.Step) {
			return "", fmt.Errorf("plan step %d must be a plain-text line of 1–240 characters", i+1)
		}
		content := sanitizePlanStep(step.Step)
		if !plainPlanStep(content) {
			return "", fmt.Errorf("plan step %d must be a plain-text line of 1–240 characters", i+1)
		}
		switch step.Status {
		case schema.PlanPending, schema.PlanCompleted:
		case schema.PlanInProgress:
			if active {
				return "", errors.New("only one plan step can be in_progress")
			}
			active = true
		default:
			return "", fmt.Errorf("plan step %d has invalid status %q", i+1, step.Status)
		}
		update.Plan = append(update.Plan, schema.PlanEntry{Content: content, Status: step.Status})
	}
	publish := runControl(ctx).UpdatePlan
	if publish == nil {
		return "", errors.New("update_plan requires an active turn")
	}
	if err := publish(ctx, update); err != nil {
		return "", err
	}
	return "Plan updated", nil
}

const maxRawPlanStepRunes = 512

func hasVerticalSeparator(s string) bool {
	for _, r := range s {
		switch r {
		case '\r', '\n', '\v', '\f', '\u0085', '\u2028', '\u2029':
			return true
		}
	}
	return false
}

func isHorizontalSpace(r rune) bool {
	return r == ' ' || r == '\t'
}

func sanitizePlanStep(raw string) string {
	text := strings.TrimLeftFunc(raw, isHorizontalSpace)
	for {
		next, stripped := stripPlanStepPrefix(text)
		if !stripped {
			break
		}
		text = strings.TrimLeftFunc(next, isHorizontalSpace)
	}
	return strings.TrimFunc(text, isHorizontalSpace)
}

func stripPlanStepPrefix(text string) (string, bool) {
	if text == "" {
		return "", false
	}
	if first := text[0]; first == '-' || first == '*' || first == '+' {
		rest := text[1:]
		if rest == "" {
			return "", true
		}
		r, _ := utf8.DecodeRuneInString(rest)
		if isHorizontalSpace(r) {
			return rest, true
		}
	}
	digitsEnd := 0
	for digitsEnd < len(text) && text[digitsEnd] >= '0' && text[digitsEnd] <= '9' {
		digitsEnd++
	}
	if digitsEnd > 0 && digitsEnd < len(text) && (text[digitsEnd] == '.' || text[digitsEnd] == ')') {
		rest := text[digitsEnd+1:]
		if rest == "" {
			return "", true
		}
		r, _ := utf8.DecodeRuneInString(rest)
		if isHorizontalSpace(r) {
			return rest, true
		}
	}
	return text, false
}

func plainPlanStep(text string) bool {
	if text == "" || utf8.RuneCountInString(text) > 240 || hasVerticalSeparator(text) {
		return false
	}
	if text == "#" || text == ">" {
		return false
	}
	for _, prefix := range []string{"# ", "#\t", "##", "> ", ">\t", "```", "~~~", "|"} {
		if strings.HasPrefix(text, prefix) {
			return false
		}
	}
	return true
}

func invokeSubagent(ctx context.Context, raw json.RawMessage) (Result, error) {
	var args SubagentRequest
	if err := json.Unmarshal(raw, &args); err != nil {
		return Result{}, err
	}
	args.Prompt = strings.TrimSpace(args.Prompt)
	if args.Prompt == "" || utf8.RuneCountInString(args.Prompt) > 8000 {
		return Result{}, errors.New("prompt must be 1–8000 characters")
	}
	if args.Mode == "" {
		args.Mode = "read_only"
	}
	if args.Mode != "read_only" && args.Mode != "scoped_write" {
		return Result{}, errors.New("mode must be read_only or scoped_write")
	}
	if args.MaxSteps < 0 {
		return Result{}, errors.New("max_steps must be positive when configured")
	}
	invoke := runControl(ctx).InvokeSubagent
	if invoke == nil {
		return Result{}, errors.New("subagent delegation is unavailable for this turn")
	}
	return invoke(ctx, args)
}
