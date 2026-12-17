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

func (e *Engine) executeToolCalls(ctx context.Context, threadID string, epoch int64, calls []schema.ContentBlock) ([]schema.ContentBlock, schema.Usage, string) {
	results := make([]schema.ContentBlock, len(calls))
	usage := make([]schema.Usage, len(calls))
	blocked := make([]string, len(calls))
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
			var blocker ExecutionBlocker
			if errors.As(err, &blocker) {
				blocked[i] = out
			}
		}
		usage[i] = res.Usage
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
	for _, cost := range usage {
		combined.Add(cost)
	}
	// Choose in request order, independent of goroutine scheduling.
	for _, reason := range blocked {
		if reason != "" {
			return results, combined, reason
		}
	}
	return results, combined, ""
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
