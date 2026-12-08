package harness

import (
	"context"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func (e *Engine) Subscribe(threadID string) (<-chan schema.SessionEvent, func()) {
	ch := make(chan schema.SessionEvent, 128)
	e.subMu.Lock()
	if e.subscribers[threadID] == nil {
		e.subscribers[threadID] = make(map[chan schema.SessionEvent]struct{})
	}
	e.subscribers[threadID][ch] = struct{}{}
	e.subMu.Unlock()

	unsub := func() {
		e.subMu.Lock()
		if set := e.subscribers[threadID]; set != nil {
			delete(set, ch)
			if len(set) == 0 {
				delete(e.subscribers, threadID)
			}
		}
		e.subMu.Unlock()
		close(ch)
	}
	return ch, unsub
}

func (e *Engine) publishEvent(ctx context.Context, threadID string, epoch int64, evType schema.EventType, payload map[string]any) error {
	saved, err := e.store.AppendEvent(ctx, schema.SessionEvent{
		ThreadID:  threadID,
		TurnEpoch: epoch,
		Type:      evType,
		Payload:   payload,
		CreatedAt: time.Now().UTC(),
	})
	if err != nil {
		return err
	}
	e.subMu.RLock()
	for ch := range e.subscribers[threadID] {
		select {
		case ch <- saved:
		default:
		}
	}
	e.subMu.RUnlock()
	return nil
}

func (e *Engine) publishHostedToolEvent(ctx context.Context, threadID string, epoch int64, ch provider.StreamChunk, status string) {
	evPayload := map[string]any{
		"call_id": ch.CallID,
		"tool":    ch.ToolName,
		"status":  status,
	}
	if ch.Detail != "" {
		evPayload["detail"] = ch.Detail
	}
	e.publishEvent(ctx, threadID, epoch, schema.EventHostedToolActivity, evPayload)
}
