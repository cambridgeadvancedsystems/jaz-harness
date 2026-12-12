package provider

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"slices"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// StablePolicy contains versioned instructions supplied by the host's static
// renderer. Turn-specific instructions and data belong in Request.Messages.
type StablePolicy struct {
	Revision     string
	Instructions string
}

// ToolManifest holds a defensive snapshot of the ordered tool declarations.
// Hosted tool order is part of the selected manifest. Function definitions are
// ordered by name independently of registry enumeration.
type ToolManifest struct {
	revision string
	wire     []byte
}

type manifestTools struct {
	Tools        []schema.ToolDef
	Hosted       []schema.HostedTool
	NativeSearch bool
	Choice       *schema.ToolChoice
}

func FreezeToolManifest(revision string, defs []schema.ToolDef, hosted []schema.HostedTool, nativeSearch bool, choice *schema.ToolChoice) (ToolManifest, error) {
	if revision == "" {
		return ToolManifest{}, errors.New("tool manifest revision is required")
	}
	defs = slices.Clone(defs)
	slices.SortFunc(defs, func(a, b schema.ToolDef) int { return cmp.Compare(a.Name, b.Name) })
	for i := 1; i < len(defs); i++ {
		if defs[i].Name == defs[i-1].Name {
			return ToolManifest{}, errors.New("duplicate function in tool manifest")
		}
	}
	wire, err := json.Marshal(manifestTools{Tools: defs, Hosted: hosted, NativeSearch: nativeSearch, Choice: choice})
	return ToolManifest{revision: revision, wire: wire}, err
}

// MarshalJSON carries the frozen declaration snapshot across a worker handoff.
func (m ToolManifest) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Revision string          `json:"revision"`
		Manifest json.RawMessage `json:"manifest"`
	}{m.revision, m.wire})
}

func (m *ToolManifest) UnmarshalJSON(wire []byte) error {
	var snapshot struct {
		Revision string          `json:"revision"`
		Manifest json.RawMessage `json:"manifest"`
	}
	if err := json.Unmarshal(wire, &snapshot); err != nil {
		return err
	}
	if snapshot.Revision == "" && bytes.Equal(snapshot.Manifest, []byte("null")) {
		*m = ToolManifest{}
		return nil
	}
	var tools manifestTools
	decoder := json.NewDecoder(bytes.NewReader(snapshot.Manifest))
	decoder.UseNumber()
	if err := decoder.Decode(&tools); err != nil {
		return err
	}
	frozen, err := FreezeToolManifest(snapshot.Revision, tools.Tools, tools.Hosted, tools.NativeSearch, tools.Choice)
	if err != nil {
		return err
	}
	*m = frozen
	return nil
}

type PromptPrefix struct {
	Compaction *CompactionConfig
	Policy     StablePolicy
	Manifest   ToolManifest
}

// ResolvePrefix also supports callers that still use the original flat fields.
// An explicit prefix is authoritative, including an intentionally empty policy
// or tool set.
func (r Request) ResolvePrefix() Request {
	if r.Prefix == nil {
		return r
	}
	var tools manifestTools
	if len(r.Prefix.Manifest.wire) != 0 {
		decoder := json.NewDecoder(bytes.NewReader(r.Prefix.Manifest.wire))
		decoder.UseNumber()
		_ = decoder.Decode(&tools) // The manifest is constructed by FreezeToolManifest.
	}
	r.SystemPrompt = r.Prefix.Policy.Instructions
	r.Tools = tools.Tools
	r.HostedTools = tools.Hosted
	r.NativeToolSearch = tools.NativeSearch
	r.ToolChoice = tools.Choice
	return r
}

func (r Request) SystemInstructions() []string {
	var instructions []string
	if strings.TrimSpace(r.SystemPrompt) != "" {
		instructions = append(instructions, r.SystemPrompt)
	}
	var activeEpoch int64
	for _, message := range slices.Backward(r.Messages) {
		if message.TurnEpoch != 0 {
			activeEpoch = message.TurnEpoch
			break
		}
	}
	for _, message := range r.Messages {
		if message.TurnEpoch == activeEpoch && message.TurnContext != "" {
			instructions = append(instructions, message.TurnContext)
		}
	}
	return instructions
}
