package harness

import (
	"context"
	"encoding/json"
	"errors"
	"sync"

	"github.com/gluonfield/jaz-harness/schema"
	"github.com/gluonfield/jaz-harness/tools"
)

// ExecutionBlocker marks an unrecoverable prerequisite failure. The model
// still sees the tool result and can explain the failure to the user.
type ExecutionBlocker interface {
	error
	ExecutionBlocked()
}

// The marker must survive serialization of a continuation and the return
// from a delegated turn, even when the original tool error is no longer live.
type blockedExecution string

func (b blockedExecution) Error() string   { return string(b) }
func (blockedExecution) ExecutionBlocked() {}

func (e *Engine) executeToolCalls(ctx context.Context, threadID string, epoch int64, calls []schema.ContentBlock, progress *TurnProgress) ([]schema.ContentBlock, schema.Usage) {
	results := make([]schema.ContentBlock, len(calls))
	outcomes := make([]struct {
		usage   schema.Usage
		blocked bool
	}, len(calls))
	var wg sync.WaitGroup
	execute := func(i int, call schema.ContentBlock) {
		var argsAny any
		_ = json.Unmarshal(call.Arguments, &argsAny)
		e.publishEvent(ctx, threadID, epoch, schema.EventToolCallStarted, map[string]any{
			"call_id":   call.CallID,
			"tool":      call.Name,
			"arguments": argsAny,
			"status":    "running",
		})
		callCtx := tools.WithToolCallID(ctx, call.CallID)
		res, err := e.tools.ExecuteResult(callCtx, call.Name, call.Arguments)
		out := res.Text
		status := "completed"
		if err != nil {
			status = "failed"
			out = err.Error()
			_, outcomes[i].blocked = errors.AsType[ExecutionBlocker](err)
		}
		outcomes[i].usage = res.Usage
		evPayload := map[string]any{
			"call_id":  call.CallID,
			"tool":     call.Name,
			"status":   status,
			"output":   out,
			"is_error": err != nil,
		}
		if len(res.Images) > 0 {
			evPayload["image_count"] = len(res.Images)
		}
		if res.Kind != "" {
			evPayload["kind"] = res.Kind
		}
		if len(res.Diffs) > 0 {
			evPayload["diffs"] = res.Diffs
		}
		if len(res.Metadata) > 0 {
			evPayload["metadata"] = res.Metadata
		}
		e.publishEvent(ctx, threadID, epoch, schema.EventToolCallResult, evPayload)
		results[i] = schema.ContentBlock{
			Type:    schema.BlockToolResult,
			CallID:  call.CallID,
			Name:    call.Name,
			Output:  out,
			Images:  res.Images,
			IsError: err != nil,
		}
	}
	for i, call := range calls {
		if tools.IsPlanUpdate(call.Name, call.Arguments) {
			execute(i, call)
			continue
		}
		wg.Go(func() {
			execute(i, call)
		})
	}
	wg.Wait()
	var combined schema.Usage
	// Aggregate in call order after all writes, regardless of scheduling.
	for i, outcome := range outcomes {
		combined.Add(outcome.usage)
		if outcome.blocked && progress.BlockedReason == "" {
			progress.BlockedReason = results[i].Output
		}
	}
	return results, combined
}

func collectConversationImages(msgs []schema.Message, currentStepBlocks []schema.ContentBlock) []schema.ImageSource {
	var imgs []schema.ImageSource
	appendFromBlocks := func(blocks []schema.ContentBlock) {
		for _, b := range blocks {
			if b.Type == schema.BlockImage && b.Image != nil && b.Image.DataURL() != "" {
				imgs = append(imgs, *b.Image)
			}
			for _, img := range b.Images {
				if img.DataURL() != "" {
					imgs = append(imgs, img)
				}
			}
		}
	}
	for _, m := range msgs {
		appendFromBlocks(m.Blocks)
	}
	appendFromBlocks(currentStepBlocks)
	return imgs
}
