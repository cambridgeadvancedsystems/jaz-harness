package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/skills"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

type Config struct {
	MaxStepsPerTurn             int // positive values opt in to a shared model-step budget
	EnableNativeCache           bool
	DefaultHostedTools          bool
	EnableNativeImageGeneration bool // opt-in OpenAI/Azure Responses native hosted image_generation tool
	NativeToolSearch            bool // use Anthropic native defer_loading + tool_search_tool_bm25 when on Anthropic
	AutoCompact                 bool // automatically commit durable checkpoints near context window
	NativeServerCompaction      bool // enable provider-native server compaction (Anthropic compact-2026-01-12 / OpenAI context_management)
	CompactionConfig            compact.Config
	ImageGenerator              provider.ImageGenerator // optional fallback image generator for providers without native imagegen
	BaseSystemPrompt            string                  // legacy stable policy
	Policy                      provider.StablePolicy
}

type TurnRequest struct {
	Policy           *provider.StablePolicy
	Manifest         *provider.ToolManifest
	Context          []TurnContext
	CredentialScope  string
	TaskBudgetTokens int
	// Checkpoint saves the frozen turn before sampling and at complete round boundaries.
	Checkpoint            func(context.Context, TurnContinuation) error
	AuthorizationScope    string           // current host authorization; supply scoped context in Context
	ReplayTranscript      TranscriptReplay `json:"-"`
	DiagnosticKey         []byte
	ThreadID              string
	InputID               string // idempotency key for hosts that retry durable input
	Prompt                string
	Images                []schema.ImageSource
	Provider              string // optional per-turn override (supports mid-thread switching!)
	Model                 string // optional per-turn override
	ReasoningEffort       string // optional per-turn override
	HostedTools           []schema.HostedTool
	AssistantPhases       bool
	EnableWebSearch       *bool
	EnableImageGeneration *bool // optional per-turn override for native hosted image_generation (OpenAI/Azure)
	MaxOutputTokens       int
	CachedContent         string // optional Gemini 2.5/3 cachedContent name
	// SubagentWritablePaths authorizes scoped writes under these workspace-relative directories.
	SubagentWritablePaths []string
	Heartbeat             func(detail string) // optional liveness callback (e.g. Temporal activity heartbeat)
	// Resume uses the existing epoch and skips the turn-start event.
	// A host can supply new input, or leave Prompt and Images empty to resume from durable history.
	Resume *TurnContinuation
	// ShouldYield lets a host rotate a worker lease after a complete provider/tool round.
	// The host must resume with the same epoch. It cannot be combined with a step budget.
	ShouldYield func() bool
}

// TurnContinuation carries model-loop counters that cannot be recovered
// from history alone, such as the input-token reset after compaction.
type TurnContinuation struct {
	Binding             string // identifies the same epoch, provider, model, and authorization scope
	Prefix              *provider.PromptPrefix
	RequestSequence     int
	RoutingCheckpoint   []byte `json:"-"` // sensitive; persist separately in protected storage
	Steps               int
	LastInputTokens     int64
	OutputContinuations int
}

type TurnResult struct {
	Requests          []provider.RequestUsage
	RoutingCheckpoint []byte `json:"-"` // same-epoch recovery, including after a failed stream
	ThreadID          string
	TurnEpoch         int64
	Status            string // completed | failed | interrupted
	AssistantText     string
	Usage             schema.Usage
	Steps             int
	Compacted         bool
	Continuation      *TurnContinuation
	ErrorMessage      string
}

type activeRun struct {
	cancel  context.CancelFunc
	steerMu sync.Mutex
	steers  []string
	closed  bool
}

func (a *activeRun) pushSteer(text string) bool {
	a.steerMu.Lock()
	defer a.steerMu.Unlock()
	if a.closed {
		return false
	}
	a.steers = append(a.steers, text)
	return true
}

func (a *activeRun) closeSteeringIfEmpty() bool {
	a.steerMu.Lock()
	defer a.steerMu.Unlock()
	if len(a.steers) != 0 {
		return false
	}
	a.closed = true
	return true
}

func (a *activeRun) drainSteers() []string {
	a.steerMu.Lock()
	defer a.steerMu.Unlock()
	if len(a.steers) == 0 {
		return nil
	}
	out := a.steers
	a.steers = nil
	return out
}

// Engine is Jaz's lightweight, pure-Go multi-provider agent runtime.
// Hosted turns run as goroutines with 0 subprocesses and 0 sandbox pods;
// workspace tools attach a sandbox lazily without mutating the tool schema.
type Engine struct {
	cfg       Config
	store     store.Store
	providers *provider.Registry
	tools     *tools.Registry
	skills    *skills.Catalog
	plugins   *skills.PluginRegistry
	compactor *compact.Engine

	runsMu sync.Mutex
	runs   map[string]*activeRun

	subMu       sync.RWMutex
	subscribers map[string]map[chan schema.SessionEvent]struct{}
}

func New(
	cfg Config,
	st store.Store,
	providers *provider.Registry,
	toolReg *tools.Registry,
	skillCat *skills.Catalog,
	pluginReg *skills.PluginRegistry,
) *Engine {
	if st == nil {
		st = store.NewMemoryStore()
	}
	if providers == nil {
		providers = provider.NewRegistry()
	}
	if skillCat == nil {
		skillCat = skills.NewCatalog()
	}
	if pluginReg == nil {
		pluginReg = skills.NewPluginRegistry()
	}
	if toolReg == nil {
		toolReg = tools.NewRegistry(skillCat, pluginReg)
	}
	if cfg.ImageGenerator != nil && !toolReg.Has("generate_image") {
		tools.RegisterImageGenerationTool(toolReg, tools.ImageGenerationConfig{
			Fallback: cfg.ImageGenerator,
		})
	}
	return &Engine{
		cfg:         cfg,
		store:       st,
		providers:   providers,
		tools:       toolReg,
		skills:      skillCat,
		plugins:     pluginReg,
		compactor:   compact.NewEngine(cfg.CompactionConfig),
		runs:        make(map[string]*activeRun),
		subscribers: make(map[string]map[chan schema.SessionEvent]struct{}),
	}
}

func (e *Engine) Store() store.Store              { return e.store }
func (e *Engine) Providers() *provider.Registry   { return e.providers }
func (e *Engine) Tools() *tools.Registry          { return e.tools }
func (e *Engine) Skills() *skills.Catalog         { return e.skills }
func (e *Engine) Plugins() *skills.PluginRegistry { return e.plugins }

// RunTurn executes a complete multi-step agent turn synchronously on threadID.
func (e *Engine) RunTurn(ctx context.Context, req TurnRequest) (TurnResult, error) {
	if e.cfg.MaxStepsPerTurn > 0 && (req.ShouldYield != nil || req.Resume != nil) {
		return TurnResult{}, fmt.Errorf("turn cannot yield or resume with a configured step budget")
	}
	budget := &turnBudget{
		maxSteps: e.cfg.MaxStepsPerTurn,
		children: make(chan struct{}, maxConcurrentSubagents),
	}
	budget.steps.Store(int64(e.cfg.MaxStepsPerTurn))
	return e.runTurn(ctx, req, budget, false)
}

func (e *Engine) runTurn(ctx context.Context, req TurnRequest, budget *turnBudget, child bool) (TurnResult, error) {
	if err := ctx.Err(); err != nil {
		return TurnResult{Status: "interrupted", ErrorMessage: err.Error()}, err
	}
	runCtx, cancel := context.WithCancel(ctx)
	active := &activeRun{cancel: cancel}

	release, err := e.claimThread(req.ThreadID, active)
	if err != nil {
		cancel()
		return TurnResult{}, err
	}
	defer release()
	defer cancel()

	th, err := e.store.GetThread(ctx, req.ThreadID)
	if err != nil {
		return TurnResult{}, err
	}

	if strings.TrimSpace(req.Provider) != "" {
		th.Provider = strings.TrimSpace(req.Provider)
	}
	if strings.TrimSpace(req.Model) != "" {
		th.Model = strings.TrimSpace(req.Model)
	}
	if strings.TrimSpace(th.Model) == "" && strings.TrimSpace(th.Provider) != "" {
		th.Model = schema.DefaultModelForProvider(th.Provider)
	}
	if strings.TrimSpace(req.ReasoningEffort) != "" {
		th.ReasoningEffort = strings.TrimSpace(req.ReasoningEffort)
	}

	p, ok := e.providers.Get(th.Provider)
	if !ok {
		return TurnResult{}, fmt.Errorf("provider %q not registered", th.Provider)
	}

	modelSpec := schema.LookupModel(th.Provider, th.Model)
	prefix, err := e.turnPrefix(th, req, p, modelSpec)
	if err != nil {
		return TurnResult{}, err
	}

	if req.Resume == nil {
		prefix.Compaction = e.buildProviderCompaction(th.Provider, modelSpec)
		th.TurnEpoch++
		th.Status = "running"
		if err := e.store.UpdateThread(ctx, th); err != nil {
			return TurnResult{}, err
		}
		e.publishEvent(ctx, th.ID, th.TurnEpoch, schema.EventTurnStarted, map[string]any{
			"provider": th.Provider,
			"model":    th.Model,
			"epoch":    th.TurnEpoch,
		})
	}
	epoch := th.TurnEpoch
	wire, err := json.Marshal(prefix)
	if err != nil {
		return TurnResult{}, err
	}
	binding := provider.ReplayScope("resume/v2", th.ID, strconv.FormatInt(epoch, 10), th.Provider, p.WireFormat(), th.Model,
		th.ReasoningEffort, req.AuthorizationScope, req.CredentialScope, string(wire),
		strconv.Itoa(req.MaxOutputTokens), strconv.Itoa(req.TaskBudgetTokens), req.CachedContent)
	if req.Resume != nil && (req.Resume.Binding != binding || req.Resume.Prefix == nil) {
		return TurnResult{}, fmt.Errorf("turn continuation does not match the current epoch, model, or authorization scope")
	}

	routeState := provider.NewTurnState(th.ID, epoch)
	meter := turnMeter{engine: e, thread: th, spec: modelSpec, diagnostics: provider.Diagnostics{Key: req.DiagnosticKey, TurnEpoch: epoch}}

	var (
		lastInputTokens     int64
		assistantText       assistantStream
		compacted           bool
		steps               int
		previousSteps       int
		outputContinuations int
	)
	if req.Resume != nil {
		outputContinuations = req.Resume.OutputContinuations
		lastInputTokens = req.Resume.LastInputTokens
		previousSteps = req.Resume.Steps
		meter.diagnostics.Sequence = max(req.Resume.RequestSequence, previousSteps)
		routeState, err = provider.RestoreTurnState(th.ID, epoch, req.Resume.RoutingCheckpoint)
		if err != nil {
			return TurnResult{}, fmt.Errorf("restore provider turn state: %w", err)
		}
	}
	heartbeat := func(detail string) {
		if req.Heartbeat != nil {
			req.Heartbeat(detail)
		}
	}

	finishErr := func(runErr error) (TurnResult, error) {
		status := "failed"
		if err := runCtx.Err(); err != nil {
			status = "interrupted"
			runErr = err
		}
		th.Status = status
		saveCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		_ = e.store.UpdateThread(saveCtx, th)
		evType := schema.EventTurnFailed
		if status == "interrupted" {
			evType = schema.EventTurnInterrupted
		}
		e.publishEvent(saveCtx, th.ID, epoch, evType, map[string]any{
			"status": status,
			"error":  runErr.Error(),
		})
		return TurnResult{
			ThreadID:          th.ID,
			TurnEpoch:         epoch,
			Status:            status,
			AssistantText:     assistantText.String(),
			Usage:             meter.total,
			Requests:          meter.requests,
			RoutingCheckpoint: routeState.MarshalCheckpoint(),
			Steps:             steps,
			Compacted:         compacted,
			ErrorMessage:      runErr.Error(),
		}, runErr
	}

	journal, err := e.openJournal(runCtx, th, p.WireFormat(), req.AuthorizationScope)
	if err != nil {
		return finishErr(err)
	}
	if err := journal.restoreTurn(runCtx, req, e.compactor.ResolveAutoCompactThreshold(modelSpec)); err != nil {
		return finishErr(err)
	}
	if err := journal.repairInterruptedTools(runCtx); err != nil {
		return finishErr(err)
	}
	if input := e.turnInput(req); len(input.Blocks) > 0 || input.TurnContext != "" {
		if req.InputID != "" {
			input.ID = req.InputID + "_" + journal.scope
		}
		if err := journal.append(runCtx, input); err != nil {
			return finishErr(err)
		}
	}

	control := tools.RunControl{
		UpdatePlan: func(callCtx context.Context, plan schema.PlanUpdate) error {
			return e.publishEvent(callCtx, th.ID, epoch, schema.EventPlanUpdate, map[string]any{
				"explanation": plan.Explanation,
				"plan":        plan.Plan,
			})
		},
	}
	var reserve int64
	if child {
		reserve = 1 // Leave the parent a model step to process the child result.
	} else {
		control.InvokeSubagent = func(callCtx context.Context, request tools.SubagentRequest) (tools.Result, error) {
			return e.invokeSubagent(callCtx, th, req, budget, request)
		}
	}

	nextStep := func() error {
		if err := runCtx.Err(); err != nil {
			return err
		}
		if limit := e.cfg.MaxStepsPerTurn; limit > 0 && steps >= limit {
			return exceededSteps(limit)
		}
		if !budget.acquireStep(reserve) {
			return exceededSteps(budget.maxSteps)
		}
		steps++
		return nil
	}

	for {
		wantYield := steps > 0 && req.ShouldYield != nil && req.ShouldYield()
		if err := runCtx.Err(); err != nil {
			return finishErr(err)
		}
		checkpoint := TurnContinuation{
			Steps: previousSteps + steps, Binding: binding, LastInputTokens: lastInputTokens,
			Prefix: &prefix, RoutingCheckpoint: routeState.MarshalCheckpoint(),
			RequestSequence: meter.diagnostics.Sequence, OutputContinuations: outputContinuations,
		}
		if req.Checkpoint != nil && (steps > 0 || req.Resume == nil) {
			if err := req.Checkpoint(runCtx, checkpoint); err != nil {
				return finishErr(fmt.Errorf("checkpoint turn: %w", err))
			}
		}
		if wantYield && active.closeSteeringIfEmpty() {
			return TurnResult{
				ThreadID:          th.ID,
				TurnEpoch:         epoch,
				AssistantText:     assistantText.String(),
				Usage:             meter.total,
				Requests:          meter.requests,
				RoutingCheckpoint: routeState.MarshalCheckpoint(),
				Steps:             steps,
				Compacted:         compacted,
				Continuation:      &checkpoint,
			}, nil
		}
		if steps > 0 {
			if err := journal.refresh(runCtx); err != nil {
				return finishErr(err)
			}
			steers := active.drainSteers()
			if err := journal.appendUser(runCtx, strings.Join(steers, "\n")); err != nil {
				return finishErr(err)
			}
		}
		if err := nextStep(); err != nil {
			return finishErr(err)
		}
		heartbeat(fmt.Sprintf("step:%d", steps))
		// Never mutate old messages in-place; prefixes remain byte-identical
		// until a durable compaction checkpoint is committed.
		visible := journal.visible()

		if e.cfg.AutoCompact && e.compactor.ShouldCompact(modelSpec, lastInputTokens, prefix.Policy.Instructions, visible) {
			cp, did, cerr := meter.compact(runCtx, p, provider.CompactRequest{
				Model: th.Model, Policy: prefix.Policy, Messages: visible, CacheKey: th.ID,
				AuthorizationScope: req.AuthorizationScope, CredentialScope: req.CredentialScope,
			}, lastInputTokens, journal.compactedThrough())
			if err := runCtx.Err(); err != nil {
				return finishErr(err)
			}
			if cerr == nil && did {
				saved, serr := journal.commit(runCtx, cp)
				if serr == nil {
					compacted = true
					lastInputTokens = 0
					visible = journal.visible()
					e.publishEvent(runCtx, th.ID, epoch, schema.EventCompacted, map[string]any{
						"compaction_id":      saved.ID,
						"replaces_up_to_seq": saved.ReplacesUpToSeq,
						"tokens_before":      saved.TokensBefore,
						"tokens_after":       saved.TokensAfter,
					})
				}
			}
		}

		if needsUserTail(p.WireFormat(), visible) {
			if err := journal.appendUser(runCtx, "Please continue."); err != nil {
				return finishErr(err)
			}
			visible = journal.visible()
		}
		prevSeq := journal.lastSeq()

		provReq := (provider.Request{
			ThreadID: th.ID, Model: th.Model, Prefix: &prefix, Messages: visible,
			ReasoningEffort: th.ReasoningEffort, MaxOutputTokens: modelSpec.OutputLimit(req.MaxOutputTokens), TaskBudgetTokens: req.TaskBudgetTokens,
			CacheKey: th.ID, CachedContentName: req.CachedContent, EnableNativeCache: e.cfg.EnableNativeCache,
			Compaction: prefix.Compaction, AuthorizationScope: req.AuthorizationScope, CredentialScope: req.CredentialScope, TurnState: routeState,
			PriorCacheThroughSeq: journal.priorSampledThrough(),
		}).ResolvePrefix()

		var replayBoundarySent, toolActivity bool
		emit := func(ch provider.StreamChunk) {
			if ch.Kind == provider.DeltaTextReplace && !req.AssistantPhases {
				return
			}
			heartbeat("stream:" + string(ch.Kind))
			switch ch.Kind {
			case provider.DeltaToolCallStart, provider.DeltaToolCallArgs, provider.DeltaHostedToolStart, provider.DeltaHostedToolComplete:
				toolActivity = true
			}
			if ch.Kind != provider.DeltaThinking || !ch.RawReasoning {
				replayBoundarySent = false
			}
			switch ch.Kind {
			case provider.DeltaText, provider.DeltaTextReplace:
				payload := assistantText.apply(ch, req.AssistantPhases)
				e.publishEvent(runCtx, th.ID, epoch, schema.EventAssistantDelta, payload)
			case provider.DeltaThinking:
				if req.AssistantPhases && ch.RawReasoning {
					if !replayBoundarySent {
						e.publishEvent(runCtx, th.ID, epoch, schema.EventThinkingDelta, map[string]any{"replay_boundary": true})
						replayBoundarySent = true
					}
					break
				}
				payload := map[string]any{"delta": ch.Text}
				if req.AssistantPhases && ch.TextRunID != "" {
					payload["text_run_id"] = ch.TextRunID
				}
				e.publishEvent(runCtx, th.ID, epoch, schema.EventThinkingDelta, payload)
			case provider.DeltaHostedToolStart:
				e.publishHostedToolEvent(runCtx, th.ID, epoch, ch, "running")
			case provider.DeltaHostedToolComplete:
				e.publishHostedToolEvent(runCtx, th.ID, epoch, ch, "completed")
			}
		}
		if err := runCtx.Err(); err != nil {
			return finishErr(err)
		}
		resp, err := streamTurnStep(runCtx, p, provReq, emit, &meter, func() error {
			if err := nextStep(); err != nil {
				return err
			}
			heartbeat("continuation")
			return nil
		})
		if runCtx.Err() != nil {
			return finishErr(runCtx.Err())
		}
		if err != nil {
			return finishErr(err)
		}
		if resp.ContextInputTokens > 0 {
			lastInputTokens = resp.ContextInputTokens
		}
		truncated := provider.IsTruncatedStopReason(resp.StopReason)
		retryOutput := !toolActivity && outputContinuations == 0 && canContinueText(resp)
		if truncated || resp.StopReason == "refusal" {
			resp = partialAssistantResponse(resp)
		}

		// If the provider performed server-side compaction (e.g. Anthropic
		// compact-2026-01-12 or OpenAI context_management), persist a durable
		// checkpoint covering everything prior to this response so future turns
		// and cross-provider switches remain consistent.
		savedBlocks, savedNative, serverCompacted, err := e.persistServerCompaction(runCtx, th, journal, prevSeq, resp, visible)
		if err != nil {
			return finishErr(err)
		}
		if resp.StopReason == "compaction" && !serverCompacted {
			return finishErr(fmt.Errorf("provider paused for compaction without returning a checkpoint"))
		}
		if serverCompacted {
			compacted = true
			lastInputTokens = 0
		}

		if len(savedBlocks) > 0 || (savedNative != nil && len(savedNative.RawItems) > 0) {
			usageCopy := resp.Usage
			if err := journal.append(runCtx, schema.Message{
				SampledThroughSeq: prevSeq,
				Role:              schema.RoleAssistant,
				Blocks:            savedBlocks,
				Native:            savedNative,
				Usage:             &usageCopy,
			}); err != nil {
				return finishErr(err)
			}
		}

		if retryOutput {
			outputContinuations++
			if err := journal.appendUser(runCtx, "Continue from the cutoff without repeating previous text."); err != nil {
				return finishErr(err)
			}
			continue
		}
		if truncated {
			return finishErr(fmt.Errorf("provider output was truncated (%s)", resp.StopReason))
		}

		// Collect local tool calls (hosted tools were already executed server-side by the LLM provider).
		var calls []schema.ContentBlock
		for _, b := range savedBlocks {
			if b.Type == schema.BlockToolCall {
				calls = append(calls, b)
			}
		}

		if len(calls) > 0 {
			heartbeat(fmt.Sprintf("tools:%d", len(calls)))
			toolCtx := tools.WithRunControl(runCtx, control)
			toolCtx = tools.WithConversationImages(toolCtx, collectConversationImages(visible, savedBlocks))
			if nativeGen, ok := p.(provider.ImageGenerator); ok {
				toolCtx = tools.WithActiveImageGenerator(toolCtx, nativeGen)
			}
			if e.cfg.ImageGenerator != nil {
				toolCtx = tools.WithFallbackImageGenerator(toolCtx, e.cfg.ImageGenerator)
			}
			results, toolUsage := e.executeToolCalls(toolCtx, th.ID, epoch, calls)
			meter.total.Add(toolUsage)
			// Finish recording any side effects even if the turn was cancelled in the tool batch.
			saveCtx, stopSaving := context.WithTimeout(context.WithoutCancel(runCtx), 5*time.Second)
			err := journal.append(saveCtx, schema.Message{
				Role:   schema.RoleTool,
				Blocks: results,
			})
			stopSaving()
			if runCtx.Err() != nil {
				return finishErr(runCtx.Err())
			}
			if err != nil {
				return finishErr(err)
			}
			continue
		}

		switch strings.ToLower(strings.TrimSpace(resp.StopReason)) {
		case "compaction":
			if err := journal.appendUser(runCtx, "Continue."); err != nil {
				return finishErr(err)
			}
			heartbeat("compaction_resume")
			continue
		case "pause_turn":
			heartbeat("provider_resume")
			continue
		}

		// If the user steered just as the model finished text output, run one more step.
		if !active.closeSteeringIfEmpty() {
			continue
		}

		th.Status = "idle"
		if err := e.store.UpdateThread(runCtx, th); err != nil {
			return finishErr(err)
		}
		e.publishEvent(runCtx, th.ID, epoch, schema.EventTurnCompleted, map[string]any{
			"status": "completed",
			"steps":  previousSteps + steps,
		})
		return TurnResult{
			ThreadID:          th.ID,
			TurnEpoch:         epoch,
			Status:            "completed",
			AssistantText:     assistantText.String(),
			Usage:             meter.total,
			Requests:          meter.requests,
			RoutingCheckpoint: routeState.MarshalCheckpoint(),
			Steps:             steps,
			Compacted:         compacted,
		}, nil
	}
}

func exceededSteps(maxSteps int) error {
	return fmt.Errorf("turn exceeded maximum step budget (%d)", maxSteps)
}
