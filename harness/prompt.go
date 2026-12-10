package harness

import (
	"fmt"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const defaultPolicyRevision = "harness/policy/v1"
const defaultManifestRevision = "harness/tools/v1"

// TurnContext is an ordered, authorized section of the provider-facing turn.
type TurnContext struct {
	Text string
}

func (e *Engine) stablePolicy() provider.StablePolicy {
	if e.cfg.Policy.Revision != "" {
		return e.cfg.Policy
	}
	return provider.StablePolicy{
		Revision: defaultPolicyRevision, Instructions: strings.TrimSpace(e.cfg.BaseSystemPrompt),
	}
}

func (e *Engine) turnPrefix(th schema.Thread, req TurnRequest, p provider.Provider, spec schema.ModelSpec) (provider.PromptPrefix, error) {
	if req.Resume != nil && req.Resume.Prefix != nil {
		return *req.Resume.Prefix, nil
	}
	policy := e.stablePolicy()
	if req.Policy != nil {
		if strings.TrimSpace(req.Policy.Revision) == "" {
			return provider.PromptPrefix{}, fmt.Errorf("stable policy revision is required")
		}
		policy = *req.Policy
	}
	policy = threadPolicy(policy, th.SystemPrompt, req.AuthorizationScope)
	if req.Manifest != nil {
		return provider.PromptPrefix{Policy: policy, Manifest: *req.Manifest}, nil
	}
	nativeSearch := e.cfg.NativeToolSearch && spec.SupportsNativeToolSearch && p.WireFormat() == "anthropic_messages"
	hosted := e.resolveHostedTools(th.Provider, req)
	defs := e.tools.ManifestToolDefs(nativeSearch)
	if usesHostedImageGeneration(th.Provider, p.WireFormat(), hosted) {
		defs = omitToolByName(defs, "generate_image")
	}
	manifest, err := provider.FreezeToolManifest(defaultManifestRevision, defs, hosted, nativeSearch, nil)
	return provider.PromptPrefix{Policy: policy, Manifest: manifest}, err
}

// The host supplies its own authorized instructions for scoped turns.
func threadPolicy(policy provider.StablePolicy, instructions, authorizationScope string) provider.StablePolicy {
	if authorizationScope != "" {
		return policy
	}
	instructions = strings.TrimSpace(instructions)
	if instructions == "" {
		return policy
	}
	if policy.Instructions != "" {
		policy.Instructions += "\n\n"
	}
	policy.Instructions += instructions
	return policy
}

func (e *Engine) turnInput(req TurnRequest) schema.Message {
	var context []string
	// Legacy unscoped callers still snapshot the dynamic skill list.
	if req.Resume == nil && req.AuthorizationScope == "" {
		if index := e.skills.RenderPromptIndex(); index != "" {
			context = append(context, index)
		}
	}
	for _, section := range req.Context {
		if section.Text != "" {
			context = append(context, section.Text)
		}
	}
	input := schema.Message{
		Role:        schema.RoleUser,
		Blocks:      buildUserBlocks(req.Prompt, req.Images),
		TurnContext: strings.Join(context, "\n\n"),
	}
	if len(input.Blocks) == 0 {
		input.Role = schema.RoleDeveloper
	}
	return input
}

func (e *Engine) resolveHostedTools(providerName string, req TurnRequest) []schema.HostedTool {
	if len(req.HostedTools) > 0 {
		return req.HostedTools
	}
	enableSearch := e.cfg.DefaultHostedTools
	if req.EnableWebSearch != nil {
		enableSearch = *req.EnableWebSearch
	}
	enableImgGen := e.cfg.EnableNativeImageGeneration
	if req.EnableImageGeneration != nil {
		enableImgGen = *req.EnableImageGeneration
	}

	norm := strings.ToLower(strings.TrimSpace(providerName))
	var out []schema.HostedTool
	if enableSearch {
		switch norm {
		case "openai", "codex_oauth", "azure_openai":
			out = append(out, schema.HostedTool{Type: "web_search"})
		case "anthropic":
			out = append(out,
				schema.HostedTool{Type: "web_search_20250305", Name: "web_search"},
				schema.HostedTool{Type: "web_fetch_20250910", Name: "web_fetch"},
			)
		case "vertex_anthropic", "bedrock_anthropic":
			out = append(out, schema.HostedTool{Type: "web_search_20250305", Name: "web_search"})
		case "grok", "xai":
			out = append(out,
				schema.HostedTool{Type: "x_search", Config: map[string]any{"enable_image_understanding": true}},
				schema.HostedTool{Type: "web_search"},
			)
		case "gemini", "vertex", "vertex_gemini", "vertex_interactions":
			out = append(out,
				schema.HostedTool{Type: "google_search"},
				schema.HostedTool{Type: "url_context"},
			)
		}
	}
	if enableImgGen {
		switch norm {
		case "openai", "azure_openai":
			out = append(out, schema.HostedTool{Type: "image_generation"})
		}
	}
	return out
}

func usesHostedImageGeneration(providerName, wireFormat string, hosted []schema.HostedTool) bool {
	if wireFormat != "openai_responses" {
		return false
	}
	if strings.EqualFold(strings.TrimSpace(providerName), "codex_oauth") {
		return false
	}
	for _, h := range hosted {
		if strings.TrimSpace(h.Type) == "image_generation" {
			return true
		}
	}
	return false
}

func omitToolByName(defs []schema.ToolDef, name string) []schema.ToolDef {
	out := make([]schema.ToolDef, 0, len(defs))
	for _, d := range defs {
		if d.Name == name {
			continue
		}
		out = append(out, d)
	}
	return out
}

func (e *Engine) buildProviderCompaction(providerName string, spec schema.ModelSpec) *provider.CompactionConfig {
	if !e.cfg.NativeServerCompaction || !spec.SupportsRemoteCompaction {
		return nil
	}
	switch strings.ToLower(strings.TrimSpace(providerName)) {
	case "anthropic", "vertex_anthropic", "bedrock_anthropic", "openai", "azure_openai":
		return &provider.CompactionConfig{
			Enabled:       true,
			TriggerTokens: e.compactor.ResolveAutoCompactThreshold(spec),
		}
	default:
		return nil
	}
}

func buildUserBlocks(prompt string, images []schema.ImageSource) []schema.ContentBlock {
	userBlocks := make([]schema.ContentBlock, 0, 1+len(images))
	if strings.TrimSpace(prompt) != "" {
		userBlocks = append(userBlocks, schema.ContentBlock{
			Type: schema.BlockText,
			Text: prompt,
		})
	}
	for _, img := range images {
		cp := img
		userBlocks = append(userBlocks, schema.ContentBlock{
			Type:  schema.BlockImage,
			Image: &cp,
		})
	}
	return userBlocks
}
