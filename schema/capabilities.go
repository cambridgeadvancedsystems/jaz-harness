package schema

import "strings"

// forRoute resolves only catalogued models. Gate native extensions on a
// verified wire protocol, including when a gateway uses a vendor model ID.
func (m ModelSpec) forRoute(route string) ModelSpec {
	route = strings.ToLower(strings.TrimSpace(route))
	if route == "" {
		route = m.Provider
	}
	switch route {
	case "openai", "azure_openai", "codex_oauth":
		if m.Provider == "openai" {
			m.ReasoningEfforts = []string{"low", "medium", "high", "xhigh"}
			if m.ID == OpenAIAstra63Model {
				m.ReasoningEfforts = append(m.ReasoningEfforts, "max")
			}
		}
	case "anthropic", "vertex_anthropic", "bedrock_anthropic", "claude_oauth":
		if m.Provider != "anthropic" {
			break
		}
		m.ReasoningEfforts = []string{"low", "medium", "high"}
		switch m.ID {
		case "claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-4-5":
			// Manual budgets only.
		case "claude-sonnet-4-6":
			m.AdaptiveThinking = true
		case "claude-opus-4-6", "claude-sonnet-5":
			m.AdaptiveThinking = true
			m.ReasoningEfforts = append(m.ReasoningEfforts, "max")
		case "claude-opus-4-7", "claude-opus-4-8", "claude-fable-5", "claude-opus-5",
			"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5":
			m.AdaptiveThinking = true
			m.SupportsTaskBudget = route == "anthropic"
			m.ReasoningEfforts = append(m.ReasoningEfforts, "xhigh", "max")
		default:
			return m
		}
		m.SupportsNativeToolSearch = route != "claude_oauth"
	case "gemini", "vertex", "vertex_gemini", "vertex_interactions", "antigravity_oauth":
		if m.Provider == "gemini" {
			m.ReasoningEfforts = []string{"low", "medium", "high"}
			if strings.HasPrefix(m.ID, "gemini-4-") {
				m.ReasoningEfforts = append(m.ReasoningEfforts, "xhigh")
			}
		}
	case "grok", "xai":
		if m.Provider == "grok" {
			m.ReasoningEfforts = []string{"low", "high"}
		}
	}
	return m
}

func (m ModelSpec) OutputLimit(requested int) int {
	if requested <= 0 {
		return m.MaxOutputTokens
	}
	if m.MaxOutputTokens > 0 {
		return min(requested, m.MaxOutputTokens)
	}
	return requested
}
