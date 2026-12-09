package harness

import (
	"context"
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
	MaxConcurrentSubagents      int // max parallel subagents per turn (default 8, max 32)
	SubagentExtraTools          []string
	SubagentPolicy              string // optional host-supplied child-safe instructions appended to delegated subagent policy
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
	Policy                *provider.StablePolicy
	Manifest              *provider.ToolManifest
	Context               []TurnContext
	AuthorizationScope    string // current host authorization; supply scoped context in Context
	DiagnosticKey         []byte
	ThreadID              string
	Prompt                string
	Images                []schema.ImageSource
	Provider              string // optional per-turn override (supports mid-thread switching!)
	Model                 string // optional per-turn override
	ReasoningEffort       string // optional per-turn override
	HostedTools           []schema.HostedTool
	EnableWebSearch       *bool
	EnableImageGeneration *bool // optional per-turn override for native hosted image_generation (OpenAI/Azure)
	MaxOutputTokens       int
	CachedContent         string // optional Gemini 2.5/3 cachedContent name
	// TurnDeadline is an optional advisory wall-clock deadline used for KV-safe
	// <turn_budget> resource signals (use context.WithDeadline for hard enforcement).
	TurnDeadline time.Time
	// TurnStartedAt is the optional turn start time; defaults once to time.Now()
	// when TurnDeadline is set and is preserved across Resume continuations.
	TurnStartedAt time.Time
	// SubagentWritablePaths authorizes scoped writes under these workspace-relative directories.
	// Explicit non-root paths are required per turn; empty disables scoped_write.
	SubagentWritablePaths []string
	// SubagentExtraTools optionally selects host-owned SubagentSafe extra tools for subagents.
	// A non-nil slice restricts (intersects) Config.SubagentExtraTools; an empty non-nil slice revokes them.
	SubagentExtraTools []string
	// SubagentPolicy appends optional host-supplied child-safe constraints to delegated subagent instructions.
	SubagentPolicy string
	Heartbeat      func(detail string) // optional liveness callback (e.g. Temporal activity heartbeat)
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
	Binding                 string // identifies the same epoch, provider, model, and authorization scope
	Prefix                  *provider.PromptPrefix
	RequestSequence         int
	RoutingCheckpoint       []byte `json:"-"` // sensitive; persist separately in protected storage
	Steps                   int
	LastInputTokens         int64
	TruncationContinuations  int
	DeclinedServerCompaction bool
	TurnStartedAt            time.Time
	TurnDeadline             time.Time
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
	maxChildren := e.cfg.MaxConcurrentSubagents
	if maxChildren <= 0 {
		maxChildren = defaultMaxConcurrentSubagents
	}
	if maxChildren > maxConcurrentSubagentsCap {
		maxChildren = maxConcurrentSubagentsCap
	}
	budget := &turnBudget{
		maxSteps: e.cfg.MaxStepsPerTurn,
		children: make(chan struct{}, maxChildren),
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
	binding := provider.ReplayScope("resume/v1", th.ID, strconv.FormatInt(epoch, 10), th.Provider, p.WireFormat(), th.Model, req.AuthorizationScope)
	if req.Resume != nil && req.Resume.Binding != "" && req.Resume.Binding != binding {
		return TurnResult{}, fmt.Errorf("turn continuation does not match the current epoch, model, or authorization scope")
	}

	provCompaction := e.buildProviderCompaction(th.Provider, modelSpec)
	routeState := provider.NewTurnState(th.ID, epoch)
	meter := turnMeter{engine: e, thread: th, spec: modelSpec, diagnostics: provider.Diagnostics{Key: req.DiagnosticKey, TurnEpoch: epoch}}

	var (
		lastInputTokens         int64
		assistantText           strings.Builder
		compacted               bool
		steps                   int
		previousSteps           int
		truncationContinuations int
		stepReserved            bool
		declinedCompactionPause bool
	)
	turnDeadline := req.TurnDeadline
	turnStartedAt := req.TurnStartedAt
	if req.Resume != nil {
		lastInputTokens = req.Resume.LastInputTokens
		previousSteps = req.Resume.Steps
		truncationContinuations = req.Resume.TruncationContinuations
		declinedCompactionPause = req.Resume.DeclinedServerCompaction
		if declinedCompactionPause {
			provCompaction = nil
		}
		if turnDeadline.IsZero() {
			turnDeadline = req.Resume.TurnDeadline
		}
		if turnStartedAt.IsZero() {
			turnStartedAt = req.Resume.TurnStartedAt
		}
		meter.diagnostics.Sequence = max(req.Resume.RequestSequence, previousSteps)
		routeState, err = provider.RestoreTurnState(th.ID, epoch, req.Resume.RoutingCheckpoint)
		if err != nil {
			return TurnResult{}, fmt.Errorf("restore provider turn state: %w", err)
		}
	}
	if !turnDeadline.IsZero() && turnStartedAt.IsZero() {
		turnStartedAt = time.Now()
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
	if err := journal.repairInterruptedTools(runCtx); err != nil {
		return finishErr(err)
	}
	if err := journal.appendUser(runCtx, e.turnInput(th, req)); err != nil {
		return finishErr(err)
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
			return e.invokeSubagent(callCtx, th, req, turnStartedAt, turnDeadline, budget, request)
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
				Continuation: &TurnContinuation{
					Steps:                   previousSteps + steps,
					Binding:                 binding,
					LastInputTokens:         lastInputTokens,
					Prefix:                  &prefix,
					RoutingCheckpoint:       routeState.MarshalCheckpoint(),
					RequestSequence:          meter.diagnostics.Sequence,
					TruncationContinuations:  truncationContinuations,
					DeclinedServerCompaction: declinedCompactionPause,
					TurnStartedAt:            turnStartedAt,
					TurnDeadline:             turnDeadline,
				},
			}, nil
		}
		if steps > 0 {
			if err := journal.refresh(runCtx); err != nil {
				return finishErr(err)
			}
			steers := active.drainSteers()
			if err := journal.appendUser(runCtx, buildUserBlocks(strings.Join(steers, "\n"), nil)); err != nil {
				return finishErr(err)
			}
		}
		if stepReserved {
			stepReserved = false
		} else if err := nextStep(); err != nil {
			return finishErr(err)
		}
		heartbeat(fmt.Sprintf("step:%d", steps))
		// Never mutate old messages in-place; prefixes remain byte-identical
		// until a durable compaction checkpoint is committed.
		visible := journal.visible()
		journalTruncCount, pendingTruncationResume := journal.epochTruncationState()
		truncationContinuations = max(truncationContinuations, journalTruncCount)

		if e.cfg.AutoCompact && !pendingTruncationResume && e.compactor.ShouldCompact(modelSpec, lastInputTokens, prefix.Policy.Instructions, visible) {
			cp, did, cerr := meter.compact(runCtx, p, provider.CompactRequest{
				Model: th.Model, Policy: prefix.Policy, Messages: visible, CacheKey: th.ID,
				AuthorizationScope: req.AuthorizationScope,
			}, lastInputTokens)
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
			if err := journal.appendUser(runCtx, buildUserBlocks("Please continue.", nil)); err != nil {
				return finishErr(err)
			}
			visible = journal.visible()
		}
		prevSeq := journal.lastSeq()

		maxOut := req.MaxOutputTokens
		if maxOut <= 0 {
			maxOut = modelSpec.MaxOutputTokens
		}

		provReq := (provider.Request{
			ThreadID: th.ID, Model: th.Model, Prefix: &prefix, Messages: visible,
			ReasoningEffort: th.ReasoningEffort, MaxOutputTokens: maxOut,
			CacheKey: th.ID, CachedContentName: req.CachedContent, EnableNativeCache: e.cfg.EnableNativeCache,
			Compaction: provCompaction, AuthorizationScope: req.AuthorizationScope, TurnState: routeState,
			PriorCacheThroughSeq: journal.priorSampledThrough(),
		}).ResolvePrefix()

		stepStartLen := assistantText.Len()
		var stepStreamed strings.Builder
		emit := func(ch provider.StreamChunk) {
			heartbeat("stream:" + string(ch.Kind))
			switch ch.Kind {
			case provider.DeltaText:
				if ch.Text != "" {
					stepStreamed.WriteString(ch.Text)
					assistantText.WriteString(ch.Text)
				}
				e.publishEvent(runCtx, th.ID, epoch, schema.EventAssistantDelta, map[string]any{
					"delta": ch.Text,
				})
			case provider.DeltaThinking:
				e.publishEvent(runCtx, th.ID, epoch, schema.EventThinkingDelta, map[string]any{
					"delta": ch.Text,
				})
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
		hadToolActivity := false
		if truncated {
			hadToolActivity = hasAnyToolActivity(resp)
		}

		// Persist any codec-validated server compaction checkpoints (per-block
		// validation omits declined content:null or interrupted compaction blocks
		// on both truncated and non-truncated responses).
		savedBlocks, savedNative, serverCompacted, err := e.persistServerCompaction(runCtx, th, journal, prevSeq, resp, visible)
		if err != nil {
			return finishErr(err)
		}
		if serverCompacted {
			compacted = true
			lastInputTokens = 0
		}
		if truncated {
			savedBlocks = partialAssistantBlocks(savedBlocks)
			savedNative = nil
		}
		// Reconcile authoritative terminal text against streamed deltas so
		// terminal-only responses or mixed streamed+terminal shards never lose
		// AssistantText or drop missing delta events.
		if terminalText := joinTextBlocks(savedBlocks); terminalText != "" {
			streamed := stepStreamed.String()
			if terminalText != streamed {
				if strings.HasPrefix(terminalText, streamed) {
					missing := terminalText[len(streamed):]
					assistantText.WriteString(missing)
					e.publishEvent(runCtx, th.ID, epoch, schema.EventAssistantDelta, map[string]any{
						"delta": missing,
					})
				} else {
					prior := assistantText.String()[:stepStartLen]
					assistantText.Reset()
					assistantText.WriteString(prior)
					assistantText.WriteString(terminalText)
				}
			}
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

		if truncated {
			if !hadToolActivity &&
				hasNonBlankText(savedBlocks) &&
				isExplicitOutputLimitTruncation(resp) &&
				truncationContinuations < maxTruncationContinuations {
				// Atomically reserve the continuation step when a step budget is
				// active so concurrent sibling steps cannot leave an orphan
				// truncation_resume control message in durable history.
				if e.cfg.MaxStepsPerTurn > 0 || (budget != nil && budget.maxSteps > 0) {
					if err := nextStep(); err != nil {
						return finishErr(fmt.Errorf("provider output was truncated (%s)", resp.StopReason))
					}
					stepReserved = true
				}
				truncationContinuations++
				contText := "Your previous response hit the output token limit and was truncated. Continue directly from where you left off without repeating earlier text."
				if footer := formatTurnBudgetFooter(turnBudgetSignal{
					epoch:         epoch,
					startedAt:     turnStartedAt,
					deadline:      turnDeadline,
					steps:         steps,
					epochSteps:    previousSteps + steps,
					localMaxSteps: e.cfg.MaxStepsPerTurn,
					budget:        budget,
					reserve:       reserve,
				}); footer != "" {
					contText += "\n" + footer
				}
				if err := journal.append(runCtx, schema.Message{
					Role:            schema.RoleUser,
					TurnControl:     true,
					TurnControlKind: "truncation_resume",
					Blocks:          buildUserBlocks(contText, nil),
				}); err != nil {
					return finishErr(err)
				}
				heartbeat("truncation_resume")
				continue
			}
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
			if footer := formatTurnBudgetFooter(turnBudgetSignal{
				epoch:         epoch,
				startedAt:     turnStartedAt,
				deadline:      turnDeadline,
				steps:         steps,
				epochSteps:    previousSteps + steps,
				localMaxSteps: e.cfg.MaxStepsPerTurn,
				budget:        budget,
				reserve:       reserve,
				usedSubagent:  batchIncludesSubagent(calls),
			}); footer != "" {
				if err := journal.append(runCtx, schema.Message{
					Role:            schema.RoleUser,
					TurnControl:     true,
					TurnControlKind: "turn_budget",
					Blocks:          buildUserBlocks(footer, nil),
				}); err != nil {
					return finishErr(err)
				}
			}
			continue
		}

		switch strings.ToLower(strings.TrimSpace(resp.StopReason)) {
		case "compaction":
			if !serverCompacted {
				// Official Anthropic behavior: a declined/null compaction pause
				// keeps original history untouched. Resume once from the retained
				// history with server compaction disabled for the remainder of the
				// turn; fail closed if the server pauses without a checkpoint again.
				if declinedCompactionPause {
					return finishErr(fmt.Errorf("provider paused for compaction without returning a checkpoint"))
				}
				declinedCompactionPause = true
				provCompaction = nil
				heartbeat("compaction_declined_resume")
				continue
			}
			if err := journal.appendUser(runCtx, buildUserBlocks("Continue.", nil)); err != nil {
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
