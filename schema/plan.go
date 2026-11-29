package schema

type PlanStatus string

const (
	PlanPending    PlanStatus = "pending"
	PlanInProgress PlanStatus = "in_progress"
	PlanCompleted  PlanStatus = "completed"
)

// PlanUpdate is the payload of the plan_update session event.
type PlanUpdate struct {
	Explanation string      `json:"explanation,omitempty"`
	Plan        []PlanEntry `json:"plan"`
}

type PlanEntry struct {
	Content string     `json:"content"`
	Status  PlanStatus `json:"status"`
}
