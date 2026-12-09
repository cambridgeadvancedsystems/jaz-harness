package harness

import (
	"fmt"
	"strings"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

const (
	turnDeadlineWarnRemaining = 10 * time.Minute
	turnDeadlinePeriodicSteps = 10
)

type turnBudgetSignal struct {
	now           time.Time
	startedAt     time.Time
	deadline      time.Time
	steps         int
	epochSteps    int
	localMaxSteps int
	budget        *turnBudget
	reserve       int64
	usedSubagent  bool
}

func formatTurnBudgetFooter(sig turnBudgetSignal) string {
	now := sig.now
	if now.IsZero() {
		now = time.Now()
	}

	var attrs []string
	timeUrgent := false
	timeExpired := false
	if !sig.deadline.IsZero() {
		started := sig.startedAt
		if started.IsZero() {
			started = now
		}
		elapsed := max(now.Sub(started), 0)
		remaining := max(sig.deadline.Sub(now), 0)
		total := sig.deadline.Sub(started)

		includeTime := false
		if !now.Before(sig.deadline) {
			includeTime = true
			timeUrgent = true
			timeExpired = true
		} else if remaining <= turnDeadlineWarnRemaining || (total > 0 && elapsed*2 >= total) {
			includeTime = true
			timeUrgent = true
		} else if sig.usedSubagent || (sig.epochSteps > 0 && sig.epochSteps%turnDeadlinePeriodicSteps == 0) {
			includeTime = true
		}
		if includeTime {
			attrs = append(attrs,
				fmt.Sprintf("elapsed=%q", formatCompactDuration(elapsed)),
				fmt.Sprintf("remaining=%q", formatCompactDuration(remaining)),
			)
		}
	}

	stepUrgent := false
	effRemaining, effMax, sharedConstrained := effectiveStepBudget(sig.steps, sig.localMaxSteps, sig.budget, sig.reserve)
	if effMax > 0 {
		threshold := max(3, effMax/4)
		if effRemaining <= threshold {
			stepUrgent = true
			if sharedConstrained {
				attrs = append(attrs,
					fmt.Sprintf("shared_steps_remaining=%q", fmt.Sprintf("%d", effRemaining)),
					fmt.Sprintf("shared_max_steps=%q", fmt.Sprintf("%d", effMax)),
				)
			} else {
				stepsUsed := max(effMax-effRemaining, 0)
				attrs = append(attrs,
					fmt.Sprintf("steps_used=%q", fmt.Sprintf("%d", stepsUsed)),
					fmt.Sprintf("steps_remaining=%q", fmt.Sprintf("%d", effRemaining)),
					fmt.Sprintf("max_steps=%q", fmt.Sprintf("%d", effMax)),
				)
			}
		}
	}

	if len(attrs) == 0 {
		return ""
	}

	var note string
	switch {
	case timeExpired && stepUrgent:
		note = "Turn deadline has expired and step budget is running low; wrap up immediately and present your final response."
	case timeExpired:
		note = "Turn deadline has expired; wrap up immediately and present your final response."
	case timeUrgent && stepUrgent:
		note = "Turn time and step budget are running low; wrap up and present your final response."
	case timeUrgent:
		note = "Turn deadline is approaching; wrap up and present your final response before time runs out."
	case stepUrgent:
		note = "Step budget is running low; wrap up and present your final response."
	default:
		note = "Pace remaining work within the turn deadline."
	}
	return fmt.Sprintf("<turn_budget %s>%s</turn_budget>", strings.Join(attrs, " "), note)
}

func effectiveStepBudget(steps, localMax int, budget *turnBudget, reserve int64) (remaining, maxSteps int, sharedConstrained bool) {
	if localMax > 0 {
		remaining = max(localMax-steps, 0)
		maxSteps = localMax
	}
	if budget != nil && budget.maxSteps > 0 {
		sharedRem := int(max(budget.steps.Load()-reserve, 0))
		if maxSteps == 0 || sharedRem < remaining {
			remaining = sharedRem
			maxSteps = budget.maxSteps
			sharedConstrained = true
		}
	}
	return remaining, maxSteps, sharedConstrained
}

func canAcquireNextStep(steps, localMax int, budget *turnBudget, reserve int64) bool {
	if localMax > 0 && steps >= localMax {
		return false
	}
	if budget != nil && budget.maxSteps > 0 && budget.steps.Load() <= reserve {
		return false
	}
	return true
}

func formatCompactDuration(d time.Duration) string {
	if d <= 0 {
		return "0s"
	}
	if d < time.Second {
		return d.Round(time.Millisecond).String()
	}
	return d.Truncate(time.Second).String()
}

func batchIncludesSubagent(calls []schema.ContentBlock) bool {
	for _, call := range calls {
		if tools.IsSubagentCall(call.Name, call.Arguments) {
			return true
		}
	}
	return false
}
