package harness

import (
	"context"
	"fmt"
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
	BaseSystemPrompt            string
}

type TurnRequest struct {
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
	Steps           int
	LastInputTokens int64
}

type TurnResult struct {
	ThreadID      string
	TurnEpoch     int64
	Status        string // completed | failed | interrupted
	AssistantText string
	Usage         schema.Usage
	Steps         int
	Compacted     bool
	Continuation  *TurnContinuation
	ErrorMessage  string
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

// CompactThread runs an explicit provider-aware compaction checkpoint on threadID.
func (e *Engine) CompactThread(ctx context.Context, threadID string) (schema.CompactionCheckpoint, bool, error) {
	th, err := e.store.GetThread(ctx, threadID)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, err
	}
	p, ok := e.providers.Get(th.Provider)
	if !ok {
		return schema.CompactionCheckpoint{}, false, fmt.Errorf("provider %q not registered", th.Provider)
	}
	msgs, err := e.store.ListMessages(ctx, threadID, 0)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, err
	}
	var latestPtr *schema.CompactionCheckpoint
	if cp, found, _ := e.store.LatestCompaction(ctx, threadID); found {
		latestPtr = &cp
	}
	active := compact.ApplyCheckpoint(latestPtr, msgs, p.WireFormat())
	sysPrompt := e.assembleSystemPrompt(th)
	tokensBefore := compact.EstimateTokens(sysPrompt, active)
	cp, didCompact, err := e.compactor.Compact(ctx, p, threadID, th.Model, sysPrompt, active, tokensBefore)
	if err != nil || !didCompact {
		return cp, didCompact, err
	}
	saved, err := e.store.SaveCompaction(ctx, cp)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, err
	}
	e.publishEvent(ctx, threadID, th.TurnEpoch, schema.EventCompacted, map[string]any{
		"compaction_id":      saved.ID,
		"replaces_up_to_seq": saved.ReplacesUpToSeq,
		"tokens_before":      saved.TokensBefore,
		"tokens_after":       saved.TokensAfter,
	})
	return saved, true, nil
}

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

	e.runsMu.Lock()
	if _, busy := e.runs[req.ThreadID]; busy {
		e.runsMu.Unlock()
		cancel()
		return TurnResult{}, fmt.Errorf("thread %s already has an active turn", req.ThreadID)
	}
	e.runs[req.ThreadID] = active
	e.runsMu.Unlock()

	defer func() {
		cancel()
		e.runsMu.Lock()
		delete(e.runs, req.ThreadID)
		e.runsMu.Unlock()
	}()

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

	sysPrompt := e.assembleSystemPrompt(th)
	modelSpec := schema.LookupModel(th.Provider, th.Model)
	useNativeToolSearch := e.cfg.NativeToolSearch && modelSpec.SupportsNativeToolSearch && p.WireFormat() == "anthropic_messages"
	hostedTools := e.resolveHostedTools(th.Provider, req)
	activeTools := e.tools.ActiveToolDefs(useNativeToolSearch)
	if usesHostedImageGeneration(th.Provider, p.WireFormat(), hostedTools) {
		activeTools = omitToolByName(activeTools, "generate_image")
	}
	provCompaction := e.buildProviderCompaction(th.Provider, modelSpec)

	var (
		totalUsage      schema.Usage
		lastInputTokens int64
		assistantText   strings.Builder
		compacted       bool
		steps           int
		previousSteps   int
	)
	if req.Resume != nil {
		lastInputTokens = req.Resume.LastInputTokens
		previousSteps = req.Resume.Steps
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
			ThreadID:      th.ID,
			TurnEpoch:     epoch,
			Status:        status,
			AssistantText: assistantText.String(),
			Usage:         totalUsage,
			Steps:         steps,
			Compacted:     compacted,
			ErrorMessage:  runErr.Error(),
		}, runErr
	}

	history, err := e.loadTurnHistory(runCtx, th.ID, epoch)
	if err != nil {
		return finishErr(err)
	}

	userBlocks := buildUserBlocks(req.Prompt, req.Images)
	if len(userBlocks) > 0 {
		msg, err := e.store.AppendMessage(runCtx, th.ID, schema.Message{
			TurnEpoch: epoch,
			Role:      schema.RoleUser,
			Blocks:    userBlocks,
		})
		if err != nil {
			return finishErr(err)
		}
		history = append(history, msg)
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
	appendUserText := func(text string) error {
		_, err := e.store.AppendMessage(runCtx, th.ID, schema.Message{
			TurnEpoch: epoch,
			Role:      schema.RoleUser,
			Blocks:    []schema.ContentBlock{{Type: schema.BlockText, Text: text}},
		})
		return err
	}
	for {
		wantYield := steps > 0 && req.ShouldYield != nil && req.ShouldYield()
		if err := runCtx.Err(); err != nil {
			return finishErr(err)
		}
		if wantYield && active.closeSteeringIfEmpty() {
			return TurnResult{
				ThreadID:      th.ID,
				TurnEpoch:     epoch,
				AssistantText: assistantText.String(),
				Usage:         totalUsage,
				Steps:         steps,
				Compacted:     compacted,
				Continuation: &TurnContinuation{
					Steps:           previousSteps + steps,
					LastInputTokens: lastInputTokens,
				},
			}, nil
		}
		if steps > 0 {
			if steers := active.drainSteers(); len(steers) > 0 {
				if err := appendUserText(strings.Join(steers, "\n")); err != nil {
					return finishErr(err)
				}
			}
			var afterSeq int64
			if len(history) > 0 {
				afterSeq = history[len(history)-1].Seq
			}
			appended, err := e.store.ListMessages(runCtx, th.ID, afterSeq)
			if err != nil {
				return finishErr(err)
			}
			history = append(history, appended...)
		}
		if err := nextStep(); err != nil {
			return finishErr(err)
		}
		heartbeat(fmt.Sprintf("step:%d", steps))
		var latestCP *schema.CompactionCheckpoint
		if cp, found, _ := e.store.LatestCompaction(runCtx, th.ID); found {
			latestCP = &cp
		}
		// Never mutate old messages in-place; prefixes remain byte-identical
		// until a durable compaction checkpoint is committed.
		visible := compact.ApplyCheckpoint(latestCP, history, p.WireFormat())

		if e.cfg.AutoCompact && e.compactor.ShouldCompact(modelSpec, lastInputTokens, sysPrompt, visible) {
			cp, did, cerr := e.compactor.Compact(runCtx, p, th.ID, th.Model, sysPrompt, visible, lastInputTokens)
			if err := runCtx.Err(); err != nil {
				return finishErr(err)
			}
			if cerr == nil && did {
				saved, serr := e.store.SaveCompaction(runCtx, cp)
				if serr == nil {
					compacted = true
					lastInputTokens = 0
					visible = compact.ApplyCheckpoint(&saved, history, p.WireFormat())
					e.publishEvent(runCtx, th.ID, epoch, schema.EventCompacted, map[string]any{
						"compaction_id":      saved.ID,
						"replaces_up_to_seq": saved.ReplacesUpToSeq,
						"tokens_before":      saved.TokensBefore,
						"tokens_after":       saved.TokensAfter,
					})
				}
			}
		}

		var prevSeq int64
		if len(history) > 0 {
			prevSeq = history[len(history)-1].Seq
		}

		maxOut := req.MaxOutputTokens
		if maxOut <= 0 {
			maxOut = modelSpec.MaxOutputTokens
		}

		provReq := provider.Request{
			ThreadID:          th.ID,
			Model:             th.Model,
			SystemPrompt:      sysPrompt,
			Messages:          visible,
			Tools:             activeTools,
			HostedTools:       hostedTools,
			ReasoningEffort:   th.ReasoningEffort,
			MaxOutputTokens:   maxOut,
			CacheKey:          th.ID,
			CachedContentName: req.CachedContent,
			EnableNativeCache: e.cfg.EnableNativeCache,
			NativeToolSearch:  useNativeToolSearch,
			Compaction:        provCompaction,
		}

		emit := func(ch provider.StreamChunk) {
			heartbeat("stream:" + string(ch.Kind))
			switch ch.Kind {
			case provider.DeltaText:
				assistantText.WriteString(ch.Text)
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
		recordUsage := func(usage schema.Usage) schema.Usage {
			if usage.CostUSD == 0 && (usage.InputTokens > 0 || usage.OutputTokens > 0) {
				usage.CostUSD = modelSpec.EstimateCostUSD(usage)
			}
			totalUsage.Add(usage)
			if usage.InputTokens > 0 {
				lastInputTokens = usage.InputTokens
			}
			e.publishEvent(runCtx, th.ID, epoch, schema.EventUsageUpdated, map[string]any{
				"input_tokens":          usage.InputTokens,
				"cached_input_tokens":   usage.CachedInputTokens,
				"cache_creation_tokens": usage.CacheCreationTokens,
				"output_tokens":         usage.OutputTokens,
				"reasoning_tokens":      usage.ReasoningTokens,
				"cost_usd":              usage.CostUSD,
			})
			return usage
		}
		if err := runCtx.Err(); err != nil {
			return finishErr(err)
		}
		resp, err := streamTurnStep(runCtx, p, provReq, emit, recordUsage, func() error {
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
		truncated := provider.IsTruncatedStopReason(resp.StopReason)
		if truncated {
			resp = partialAssistantResponse(resp)
		}

		// If the provider performed server-side compaction (e.g. Anthropic
		// compact-2026-01-12 or OpenAI context_management), persist a durable
		// checkpoint covering everything prior to this response so future turns
		// and cross-provider switches remain consistent.
		savedBlocks, savedNative, serverCompacted, err := e.persistServerCompaction(runCtx, th, epoch, p.WireFormat(), prevSeq, resp, visible)
		if err != nil {
			return finishErr(err)
		}
		if serverCompacted {
			compacted = true
			lastInputTokens = 0
		}

		if len(savedBlocks) > 0 {
			usageCopy := resp.Usage
			if _, err := e.store.AppendMessage(runCtx, th.ID, schema.Message{
				TurnEpoch: epoch,
				Role:      schema.RoleAssistant,
				Blocks:    savedBlocks,
				Native:    savedNative,
				Usage:     &usageCopy,
			}); err != nil {
				return finishErr(err)
			}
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
			totalUsage.Add(toolUsage)
			// Finish recording any side effects even if the turn was cancelled in the tool batch.
			saveCtx, stopSaving := context.WithTimeout(context.WithoutCancel(runCtx), 5*time.Second)
			_, err := e.store.AppendMessage(saveCtx, th.ID, schema.Message{
				TurnEpoch: epoch,
				Role:      schema.RoleTool,
				Blocks:    results,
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
			if !serverCompacted {
				return finishErr(fmt.Errorf("provider paused for compaction without returning a checkpoint"))
			}
			if err := appendUserText("Continue."); err != nil {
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
			ThreadID:      th.ID,
			TurnEpoch:     epoch,
			Status:        "completed",
			AssistantText: assistantText.String(),
			Usage:         totalUsage,
			Steps:         steps,
			Compacted:     compacted,
		}, nil
	}
}

func exceededSteps(maxSteps int) error {
	return fmt.Errorf("turn exceeded maximum step budget (%d)", maxSteps)
}
