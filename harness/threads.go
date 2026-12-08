package harness

import (
	"context"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func (e *Engine) CreateThread(ctx context.Context, th schema.Thread) (schema.Thread, error) {
	if strings.TrimSpace(th.Model) == "" && strings.TrimSpace(th.Provider) != "" {
		th.Model = schema.DefaultModelForProvider(th.Provider)
	}
	return e.store.CreateThread(ctx, th)
}

func (e *Engine) GetThread(ctx context.Context, threadID string) (schema.Thread, error) {
	return e.store.GetThread(ctx, threadID)
}

func (e *Engine) ListThreads(ctx context.Context) ([]schema.Thread, error) {
	return e.store.ListThreads(ctx)
}

func (e *Engine) UpdateThreadModel(ctx context.Context, threadID, providerName, model, effort string) (schema.Thread, error) {
	th, err := e.store.GetThread(ctx, threadID)
	if err != nil {
		return schema.Thread{}, err
	}
	if strings.TrimSpace(providerName) != "" {
		th.Provider = strings.TrimSpace(providerName)
	}
	if strings.TrimSpace(model) != "" {
		th.Model = strings.TrimSpace(model)
	}
	if effort != "" {
		th.ReasoningEffort = strings.TrimSpace(effort)
	}
	if err := e.store.UpdateThread(ctx, th); err != nil {
		return schema.Thread{}, err
	}
	return th, nil
}
