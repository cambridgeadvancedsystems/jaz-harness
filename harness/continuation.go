package harness

import (
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/gluonfield/jaz-harness/provider"
	"github.com/gluonfield/jaz-harness/schema"
)

// TurnContinuation freezes the input prefix once. Hosts can store the much
// smaller TurnProgress independently at each completed round.
type TurnContinuation struct {
	TurnProgress
	Prefix            *provider.PromptPrefix
	RoutingCheckpoint []byte `json:"-"` // sensitive; persist separately in protected storage
}

type TurnProgress struct {
	Binding         string
	Steps           int
	RequestSequence int
	LastInputTokens int64
	OutputContinued bool
	BlockedReason   string `json:",omitempty"`
}

func (p TurnProgress) valid() bool {
	if p.Binding == "" || p.Steps < 0 || p.RequestSequence < p.Steps || p.LastInputTokens < 0 {
		return false
	}
	return p.Steps > 0 || (p.RequestSequence == 0 && p.LastInputTokens == 0 && !p.OutputContinued && p.BlockedReason == "")
}

// CanFollow admits an identical retry or a later complete round. Extra
// requests (such as summarization) never count as model steps.
func (p TurnProgress) CanFollow(previous *TurnProgress) bool {
	if !p.valid() {
		return false
	}
	if previous == nil {
		return p.Steps == 0
	}
	if p.Binding != previous.Binding || (previous.OutputContinued && !p.OutputContinued) {
		return false
	}
	if previous.BlockedReason != "" && p.BlockedReason != previous.BlockedReason {
		return false
	}
	if p.Steps == previous.Steps {
		return p == *previous
	}
	steps := p.Steps - previous.Steps
	return steps > 0 && p.RequestSequence-previous.RequestSequence >= steps
}

func (e *Engine) turnContinuation(th schema.Thread, req TurnRequest, p provider.Provider, spec schema.ModelSpec) (TurnContinuation, error) {
	var cp TurnContinuation
	if req.Resume != nil {
		cp = *req.Resume
		if cp.Prefix == nil || !cp.valid() {
			return TurnContinuation{}, fmt.Errorf("invalid turn continuation")
		}
	} else {
		prefix, err := e.turnPrefix(th, req, p, spec)
		if err != nil {
			return TurnContinuation{}, err
		}
		prefix.Compaction = e.buildProviderCompaction(th.Provider, spec)
		cp.Prefix = &prefix
		if req.ShouldYield == nil && req.Checkpoint == nil {
			return cp, nil
		}
	}

	wire, err := json.Marshal(cp.Prefix)
	if err != nil {
		return TurnContinuation{}, err
	}
	binding := provider.ReplayScope("resume/v2", th.ID, strconv.FormatInt(th.TurnEpoch, 10), th.Provider, p.WireFormat(), th.Model,
		th.ReasoningEffort, req.AuthorizationScope, req.CredentialScope, string(wire),
		strconv.Itoa(spec.OutputLimit(req.MaxOutputTokens)), strconv.Itoa(req.TaskBudgetTokens),
		req.CachedContent, strconv.FormatBool(e.cfg.EnableNativeCache))
	if req.Resume != nil && cp.Binding != binding {
		return TurnContinuation{}, fmt.Errorf("turn continuation does not match the current epoch, model, or authorization scope")
	}
	cp.Binding = binding
	return cp, nil
}
