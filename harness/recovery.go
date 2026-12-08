package harness

import (
	"context"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// loadTurnHistory closes an interrupted tool batch before a new user message
// is appended. Recovery records missing results without replaying side effects.
func (e *Engine) loadTurnHistory(ctx context.Context, threadID string, epoch int64, scope string) ([]schema.Message, int64, error) {
	messages, err := e.store.ListMessages(ctx, threadID, 0)
	if err != nil {
		return nil, 0, err
	}
	messages, excluded := authorizedHistory(messages, scope)
	missing := missingToolResults(messages)
	if len(missing) == 0 {
		return messages, excluded, nil
	}
	repaired, err := e.store.AppendMessage(ctx, threadID, schema.Message{
		TurnEpoch:    epoch,
		HistoryScope: scope,
		Role:         schema.RoleTool,
		Blocks:       missing,
	})
	if err != nil {
		return nil, 0, err
	}
	return append(messages, repaired), excluded, nil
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
	if cp == nil || cp.HistoryScope != scope || cp.ReplacesUpToSeq < excluded {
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
