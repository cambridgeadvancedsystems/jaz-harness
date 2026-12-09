package harness

import (
	"context"
	"fmt"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
)

// turnJournal owns the authorized history cursor and the committed
// checkpoint. Every provider-facing append goes through this boundary.
type turnJournal struct {
	store       store.Store
	threadID    string
	epoch       int64
	scope       string
	wireFormat  string
	messages    []schema.Message
	excludedSeq int64
	checkpoint  *schema.CompactionCheckpoint
}

func (e *Engine) openJournal(ctx context.Context, th schema.Thread, wireFormat, authorizationScope string) (*turnJournal, error) {
	j := &turnJournal{
		store: e.store, threadID: th.ID, epoch: th.TurnEpoch,
		scope: historyScope(th.ID, authorizationScope), wireFormat: wireFormat,
	}
	msgs, err := j.store.ListMessages(ctx, j.threadID, 0)
	if err != nil {
		return nil, err
	}
	j.messages, j.excludedSeq = authorizedHistory(msgs, j.scope)
	if err := j.refreshCheckpoint(ctx); err != nil {
		return nil, err
	}
	return j, nil
}

func (j *turnJournal) refreshCheckpoint(ctx context.Context) error {
	cp, found, err := j.store.LatestCompaction(ctx, j.threadID)
	if err != nil {
		return fmt.Errorf("read latest compaction checkpoint: %w", err)
	}
	var visible *schema.CompactionCheckpoint
	if found {
		visible = authorizedCheckpoint(&cp, j.scope, j.excludedSeq)
	}
	if prior := j.checkpoint; prior != nil && (visible == nil ||
		visible.CompactionSeq < prior.CompactionSeq || visible.ReplacesUpToSeq < prior.ReplacesUpToSeq) {
		return fmt.Errorf("committed compaction checkpoint moved backward")
	}
	j.checkpoint = visible
	return nil
}

func (j *turnJournal) lastSeq() int64 {
	if len(j.messages) == 0 {
		return j.excludedSeq
	}
	return j.messages[len(j.messages)-1].Seq
}

func (j *turnJournal) visible() []schema.Message {
	return compact.ApplyCheckpoint(j.checkpoint, j.messages, j.wireFormat)
}

func (j *turnJournal) refresh(ctx context.Context) error {
	if err := j.refreshCheckpoint(ctx); err != nil {
		return err
	}
	return j.refreshMessages(ctx)
}

func (j *turnJournal) refreshMessages(ctx context.Context) error {
	appended, err := j.store.ListMessages(ctx, j.threadID, j.lastSeq())
	if err != nil {
		return err
	}
	for _, msg := range appended {
		if msg.HistoryScope != j.scope {
			return fmt.Errorf("history authorization scope changed during the turn")
		}
	}
	j.messages = append(j.messages, appended...)
	return nil
}

func (j *turnJournal) append(ctx context.Context, msg schema.Message) error {
	msg.TurnEpoch, msg.HistoryScope = j.epoch, j.scope
	saved, err := j.store.AppendMessage(ctx, j.threadID, msg)
	if err != nil {
		return err
	}
	if saved.HistoryScope != j.scope {
		return fmt.Errorf("store did not preserve the history authorization scope")
	}
	if saved.Seq > j.lastSeq()+1 {
		return j.refreshMessages(ctx)
	}
	if saved.Seq > j.lastSeq() {
		j.messages = append(j.messages, saved)
	}
	return nil
}

func (j *turnJournal) appendUser(ctx context.Context, blocks []schema.ContentBlock) error {
	if len(blocks) == 0 {
		return nil
	}
	return j.append(ctx, schema.Message{Role: schema.RoleUser, Blocks: blocks})
}

// Recovery closes only a pending batch in the visible, uncompacted history.
func (j *turnJournal) repairInterruptedTools(ctx context.Context) error {
	missing := missingToolResults(j.visible())
	if len(missing) == 0 {
		return nil
	}
	return j.append(ctx, schema.Message{Role: schema.RoleTool, Blocks: missing})
}

func (j *turnJournal) commit(ctx context.Context, cp schema.CompactionCheckpoint) (schema.CompactionCheckpoint, error) {
	cp.HistoryScope = j.scope
	saved, err := j.store.SaveCompaction(ctx, cp)
	if err != nil {
		return schema.CompactionCheckpoint{}, err
	}
	if saved.HistoryScope != j.scope || saved.ReplacesUpToSeq != cp.ReplacesUpToSeq {
		return schema.CompactionCheckpoint{}, fmt.Errorf("store returned a different compaction boundary")
	}
	j.checkpoint = &saved
	return saved, nil
}

func (j *turnJournal) priorSampledThrough() int64 {
	for i := len(j.messages) - 1; i >= 0; i-- {
		msg := j.messages[i]
		if j.checkpoint != nil && msg.Seq <= j.checkpoint.ReplacesUpToSeq {
			break
		}
		if msg.Role == schema.RoleAssistant {
			return msg.SampledThroughSeq
		}
	}
	return 0
}

// epochTruncationState recovers the durable per-epoch truncation continuation
// count and whether any truncation resume control message in the current epoch
// has not yet been sampled by a subsequent assistant response (surviving lease
// yields, crash recovery, and queued steers/user inputs appended after the
// truncation_resume marker).
func (j *turnJournal) epochTruncationState() (count int, pendingResume bool) {
	var lastMarkerSeq int64
	var lastAssistantSampledSeq int64
	for _, msg := range j.messages {
		if msg.TurnEpoch != j.epoch {
			continue
		}
		if msg.TurnControl && msg.TurnControlKind == "truncation_resume" {
			count++
			if msg.Seq > lastMarkerSeq {
				lastMarkerSeq = msg.Seq
			}
		}
		if msg.Role == schema.RoleAssistant {
			if msg.SampledThroughSeq > lastAssistantSampledSeq {
				lastAssistantSampledSeq = msg.SampledThroughSeq
			} else if msg.SampledThroughSeq == 0 && lastMarkerSeq > 0 && msg.Seq > lastMarkerSeq && msg.Seq > lastAssistantSampledSeq {
				// Fallback ONLY for synthetic/legacy assistant messages that did not record SampledThroughSeq.
				lastAssistantSampledSeq = msg.Seq
			}
		}
	}
	if lastMarkerSeq > 0 && lastMarkerSeq > lastAssistantSampledSeq {
		// Ensure the marker is still inside the active visible window (not already
		// replaced by a committed compaction checkpoint).
		for _, msg := range j.visible() {
			if msg.Seq == lastMarkerSeq {
				pendingResume = true
				break
			}
		}
	}
	return count, pendingResume
}

// A revised authorization scope starts a new history boundary. Only the
// contiguous authorized suffix is replayed, even if a prior scope is reused.
func authorizedHistory(messages []schema.Message, scope string) ([]schema.Message, int64) {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].HistoryScope != scope {
			return messages[i+1:], messages[i].Seq
		}
	}
	return messages, 0
}

func historyScope(threadID, authorizationScope string) string {
	if authorizationScope == "" {
		return ""
	}
	return provider.ReplayScope("history/v1", threadID, authorizationScope)
}

func authorizedCheckpoint(cp *schema.CompactionCheckpoint, scope string, excluded int64) *schema.CompactionCheckpoint {
	if cp == nil || cp.HistoryScope != scope || (excluded > 0 && cp.ReplacesUpToSeq <= excluded) {
		return nil
	}
	return cp
}

func missingToolResults(messages []schema.Message) []schema.ContentBlock {
	seen := make(map[string]bool)
	for i := len(messages) - 1; i >= 0; i-- {
		msg := messages[i]
		if msg.Role == schema.RoleTool {
			for _, block := range msg.Blocks {
				if block.Type == schema.BlockToolResult {
					seen[block.CallID] = true
				}
			}
			continue
		}
		if msg.Role != schema.RoleAssistant {
			return nil
		}
		var missing []schema.ContentBlock
		for _, call := range msg.Blocks {
			if call.Type != schema.BlockToolCall || seen[call.CallID] {
				continue
			}
			missing = append(missing, schema.ContentBlock{
				Type:    schema.BlockToolResult,
				CallID:  call.CallID,
				Name:    call.Name,
				IsError: true,
				Output:  "Interrupted before a durable result was saved. Check the current state before retrying this operation.",
			})
		}
		return missing
	}
	return nil
}

// Journal synthetic Gemini input before sampling so interruption followed by
// a real steer extends the exact request that already reached the provider.
func needsUserTail(wireFormat string, messages []schema.Message) bool {
	switch wireFormat {
	case "gemini_generate_content", "gemini_interactions":
		return len(messages) > 0 && messages[len(messages)-1].Role == schema.RoleAssistant
	default:
		return false
	}
}
