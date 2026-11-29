package harness

import (
	"context"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// loadTurnHistory closes an interrupted tool batch before a new user message
// is appended. Recovery records missing results without replaying side effects.
func (e *Engine) loadTurnHistory(ctx context.Context, threadID string, epoch int64) ([]schema.Message, error) {
	messages, err := e.store.ListMessages(ctx, threadID, 0)
	if err != nil {
		return nil, err
	}
	missing := missingToolResults(messages)
	if len(missing) == 0 {
		return messages, nil
	}
	repaired, err := e.store.AppendMessage(ctx, threadID, schema.Message{
		TurnEpoch: epoch,
		Role:      schema.RoleTool,
		Blocks:    missing,
	})
	if err != nil {
		return nil, err
	}
	return append(messages, repaired), nil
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
