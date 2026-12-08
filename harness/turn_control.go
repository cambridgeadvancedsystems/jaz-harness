package harness

import (
	"errors"
	"fmt"
	"strings"
)

// Steer queues a live user steering message into an active turn (delivered
// between model steps without aborting in-flight tool work).
func (e *Engine) Steer(threadID, text string) error {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return errors.New("steer text is required")
	}
	e.runsMu.Lock()
	run, ok := e.runs[threadID]
	e.runsMu.Unlock()
	if !ok || !run.pushSteer(trimmed) {
		return errors.New("no active turn running on thread")
	}
	return nil
}

// Cancel interrupts an active turn cleanly.
func (e *Engine) Cancel(threadID string) bool {
	e.runsMu.Lock()
	run, ok := e.runs[threadID]
	e.runsMu.Unlock()
	if !ok {
		return false
	}
	run.cancel()
	return true
}

func (e *Engine) claimThread(threadID string, run *activeRun) (func(), error) {
	e.runsMu.Lock()
	defer e.runsMu.Unlock()
	if _, busy := e.runs[threadID]; busy {
		return nil, fmt.Errorf("thread %s already has active work", threadID)
	}
	e.runs[threadID] = run
	return func() {
		e.runsMu.Lock()
		defer e.runsMu.Unlock()
		delete(e.runs, threadID)
	}, nil
}
