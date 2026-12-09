package factory

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/anthropic"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/gemini"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/grok"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/openai"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/openaicompat"
)

type ProfileConfig struct {
	Provider       string // openai | codex_oauth | azure_openai | anthropic | vertex_anthropic | bedrock_anthropic | grok | xai | gemini | vertex | vertex_gemini | vertex_interactions | meta | llama | openrouter | bedrock_openai | openai_compat
	BaseURL        string
	APIKey         string
	BearerAuth     bool              // Use Authorization: Bearer on Anthropic direct (e.g. OAuth or LLM relays)
	RelayMode      bool              // Route through a native LLM relay using Bearer auth without cloud project metadata
	RelayOwner     string            // Stable credential-owner identity for native replay & KV cache affinity across rotating relay tokens
	GeminiSurface  gemini.APISurface // "generate_content" (default) | "interactions"
	CodexOAuth     *auth.CodexOAuthManager
	VertexProject  string
	VertexLocation string
	GCPTokenSource anthropic.TokenSource
	AWS            auth.AWSCredentials
	HTTPReferer    string
	AppTitle       string
	ExtraHeaders   map[string]string
	HTTPClient     *http.Client
}

// New instantiates the exact native wire-protocol provider for ProfileConfig.
func New(cfg ProfileConfig) (provider.Provider, error) {
	kind := strings.ToLower(strings.TrimSpace(cfg.Provider))
	switch kind {
	case "openai", "azure_openai":
		return openai.New(openai.Config{
			ProviderID:   kind,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "codex_oauth", "codex":
		mgr := cfg.CodexOAuth
		if mgr == nil && !cfg.RelayMode {
			mgr = auth.NewCodexOAuthManager(auth.CodexOAuthConfig{
				AuthPath: auth.DefaultCodexAuthPath(),
			})
		}
		return openai.New(openai.Config{
			ProviderID:   "codex_oauth",
			BaseURL:      cfg.BaseURL,
			CodexOAuth:   mgr,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			APIKey:       cfg.APIKey,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "anthropic":
		return anthropic.New(anthropic.Config{
			ProviderID:   "anthropic",
			Mode:         anthropic.ModeDirect,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			BearerAuth:   cfg.BearerAuth,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "vertex_anthropic":
		return anthropic.New(anthropic.Config{
			ProviderID:     "vertex_anthropic",
			Mode:           anthropic.ModeVertex,
			BaseURL:        cfg.BaseURL,
			APIKey:         cfg.APIKey,
			RelayMode:      cfg.RelayMode,
			RelayOwner:     cfg.RelayOwner,
			VertexProject:  cfg.VertexProject,
			VertexLocation: cfg.VertexLocation,
			VertexToken:    cfg.GCPTokenSource,
			ExtraHeaders:   cfg.ExtraHeaders,
			HTTPClient:     cfg.HTTPClient,
		}), nil
	case "bedrock_anthropic":
		return anthropic.New(anthropic.Config{
			ProviderID:   "bedrock_anthropic",
			Mode:         anthropic.ModeBedrock,
			BaseURL:      cfg.BaseURL,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			AWS:          cfg.AWS,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "grok", "xai":
		return grok.New(grok.Config{
			ProviderID:   "grok",
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "gemini":
		return gemini.New(gemini.Config{
			ProviderID:   "gemini",
			Mode:         gemini.ModeAIStudio,
			Surface:      cfg.GeminiSurface,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "vertex", "vertex_gemini", "vertex_interactions":
		var ts gemini.TokenSource
		if cfg.GCPTokenSource != nil {
			ts = gemini.TokenSource(cfg.GCPTokenSource)
		}
		surface := cfg.GeminiSurface
		if kind == "vertex_interactions" && surface == "" {
			surface = gemini.SurfaceInteractions
		}
		return gemini.New(gemini.Config{
			ProviderID:   "vertex",
			Mode:         gemini.ModeVertex,
			Surface:      surface,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			Project:      cfg.VertexProject,
			Location:     cfg.VertexLocation,
			TokenSource:  ts,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "meta", "llama":
		return openaicompat.New(openaicompat.Config{
			ProviderID:   "meta",
			Flavor:       openaicompat.FlavorMeta,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "openrouter":
		return openaicompat.New(openaicompat.Config{
			ProviderID:   "openrouter",
			Flavor:       openaicompat.FlavorOpenRouter,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			HTTPReferer:  cfg.HTTPReferer,
			AppTitle:     cfg.AppTitle,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "bedrock_openai", "bedrock":
		awsCopy := cfg.AWS
		return openaicompat.New(openaicompat.Config{
			ProviderID:   "bedrock_openai",
			Flavor:       openaicompat.FlavorBedrock,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			AWS:          &awsCopy,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	case "openai_compat":
		return openaicompat.New(openaicompat.Config{
			ProviderID:   "openai_compat",
			Flavor:       openaicompat.FlavorGeneric,
			BaseURL:      cfg.BaseURL,
			APIKey:       cfg.APIKey,
			RelayMode:    cfg.RelayMode,
			RelayOwner:   cfg.RelayOwner,
			ExtraHeaders: cfg.ExtraHeaders,
			HTTPClient:   cfg.HTTPClient,
		}), nil
	default:
		return nil, fmt.Errorf("unsupported provider %q", cfg.Provider)
	}
}
