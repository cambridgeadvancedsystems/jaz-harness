package harness

import (
	"context"
	"fmt"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// TranscriptReplay loads visible conversation text before the given epoch.
// Hosts should preserve chronological order and respect the total text budget.
type TranscriptReplay func(ctx context.Context, beforeEpoch, maxTextBytes int64) ([]TranscriptMessage, error)

type TranscriptMessage struct {
	Role schema.Role `json:"role"`
	Text string      `json:"text"`
}

func (j *turnJournal) restoreTurn(ctx context.Context, req TurnRequest, tokenBudget int64) error {
	if j.excludedSeq == 0 {
		return nil
	}
	if req.Resume != nil && (len(j.messages) == 0 || j.messages[len(j.messages)-1].TurnEpoch != j.epoch) {
		return fmt.Errorf("cannot resume a turn without authorized active history")
	}
	if req.ReplayTranscript == nil || j.scope == "" || j.checkpoint != nil {
		return nil
	}
	beforeEpoch := j.epoch
	if len(j.messages) > 0 {
		beforeEpoch = j.messages[0].TurnEpoch
	}
	// Use the compactor's text estimate and a fixed per-model budget. The
	// projected prefix stays stable as the authorized journal grows.
	transcript, err := req.ReplayTranscript(ctx, beforeEpoch, tokenBudget*4)
	if err != nil {
		return fmt.Errorf("replay authorized transcript: %w", err)
	}
	for _, msg := range transcript {
		if msg.Text != "" && (msg.Role == schema.RoleUser || msg.Role == schema.RoleAssistant) {
			j.transcript = append(j.transcript, schema.Message{
				Role: msg.Role, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: msg.Text}},
			})
		}
	}
	return nil
}
