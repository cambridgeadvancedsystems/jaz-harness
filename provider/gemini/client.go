package gemini

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const (
	DefaultAIStudioURL = "https://generativelanguage.googleapis.com"
	DefaultModel       = schema.DefaultGeminiModel
	WireFormat         = "gemini_generate_content"
)

type Mode string

const (
	ModeVertex   Mode = "vertex"
	ModeAIStudio Mode = "ai_studio"
)

type APISurface string

const (
	SurfaceGenerateContent APISurface = "generate_content" // Vertex v1beta1 streamGenerateContent (default)
	SurfaceInteractions    APISurface = "interactions"     // Stateless Vertex v1beta1 Interactions API (store=false)
)

type TokenSource func(ctx context.Context) (string, error)

// VertexCredentials pairs an access token with the authenticated principal that
// owns it. Principal must be stable across refresh and change on account switch.
type VertexCredentials struct {
	AccessToken string
	Principal   string
}

type VertexCredentialSource func(context.Context) (VertexCredentials, error)

type Config struct {
	ProviderID        string // "vertex" | "gemini"
	Mode              Mode
	Surface           APISurface
	BaseURL           string
	APIKey            string                 // AI Studio key or relay Bearer token when RelayMode=true
	Project           string                 // Vertex project
	Location          string                 // Vertex location ("global" | "us-central1" ...)
	TokenSource       TokenSource            // Legacy bearer-only source, or a relay token source
	VertexCredentials VertexCredentialSource // Preferred direct Vertex OAuth / Workload Identity source
	RelayMode         bool                   // Route through a native LLM relay using Bearer auth without requiring Project
	ExtraHeaders      map[string]string
	HTTPClient        *http.Client
}

// Client speaks Google Gemini's native Vertex v1beta1 API (streamGenerateContent
// with toolConfig.includeServerSideToolInvocations, or stateless Interactions API
// with store=false), preserving thought parts and thoughtSignature verbatim.
type Client struct {
	cfg        Config
	httpClient *http.Client
}

func New(cfg Config) *Client {
	if cfg.Mode == "" {
		if cfg.APIKey != "" && cfg.Project == "" && !cfg.RelayMode {
			cfg.Mode = ModeAIStudio
		} else {
			cfg.Mode = ModeVertex
		}
	}
	if cfg.Surface == "" {
		cfg.Surface = SurfaceGenerateContent
	}
	if cfg.ProviderID == "" {
		if cfg.Mode == ModeVertex {
			cfg.ProviderID = "vertex"
		} else {
			cfg.ProviderID = "gemini"
		}
	}
	if cfg.BaseURL == "" {
		if cfg.Mode == ModeAIStudio {
			cfg.BaseURL = DefaultAIStudioURL
		} else {
			loc := cfg.Location
			if loc == "" {
				loc = "global"
			}
			if loc == "global" {
				cfg.BaseURL = "https://aiplatform.googleapis.com"
			} else {
				cfg.BaseURL = fmt.Sprintf("https://%s-aiplatform.googleapis.com", loc)
			}
		}
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	cfg.ExtraHeaders = maps.Clone(cfg.ExtraHeaders)
	hc := cfg.HTTPClient
	if hc == nil {
		hc = &http.Client{Timeout: 5 * time.Minute}
	}
	return &Client{
		cfg:        cfg,
		httpClient: hc,
	}
}

func (c *Client) ID() string { return c.cfg.ProviderID }

func (c *Client) WireFormat() string {
	if c.cfg.Surface == SurfaceInteractions {
		return WireFormatInteractions
	}
	return WireFormat
}

func stripLegacyOpenAPISuffix(raw string) string {
	trimmed := strings.TrimRight(strings.TrimSpace(raw), "/")
	return strings.TrimSuffix(trimmed, "/endpoints/openapi")
}

func (c *Client) buildRequestBody(req provider.Request) ([]byte, error) {
	req = req.ResolvePrefix()
	if strings.TrimSpace(req.Model) == "" {
		return nil, errors.New("gemini: model is required")
	}

	gem4 := isGemini4Model(req.Model)
	contents := buildGeminiContents(req.Messages, WireFormat)
	payload := map[string]any{
		"contents": contents,
	}
	if strings.TrimSpace(req.SystemPrompt) != "" {
		payload["systemInstruction"] = map[string]any{
			"parts": []map[string]any{{"text": req.SystemPrompt}},
		}
	}
	// Explicit cachedContent is supported on Gemini 2.5/3 regional only;
	// Gemini 4 uses implicit/durable prefix caching and rejects explicit handles.
	if !gem4 && strings.TrimSpace(req.CachedContentName) != "" {
		payload["cachedContent"] = strings.TrimSpace(req.CachedContentName)
	}

	genCfg := map[string]any{}
	if req.MaxOutputTokens > 0 {
		genCfg["maxOutputTokens"] = req.MaxOutputTokens
	}
	// Gemini 4 recommends omitting temperature and topP for thinking models.
	if !gem4 {
		if req.Temperature != nil {
			genCfg["temperature"] = *req.Temperature
		}
		if req.TopP != nil {
			genCfg["topP"] = *req.TopP
		}
	}
	thinkingCfg := map[string]any{"includeThoughts": true}
	if level := mapGeminiThinkingLevel(req.Model, req.ReasoningEffort); level != "" {
		thinkingCfg["thinkingLevel"] = level
	}
	genCfg["thinkingConfig"] = thinkingCfg
	payload["generationConfig"] = genCfg

	tools, hasFunctions, hasHosted := buildGeminiTools(req.Tools, req.HostedTools)
	if len(tools) > 0 {
		payload["tools"] = tools
	}
	if tc := buildGeminiToolConfig(req.ToolChoice, hasFunctions && hasHosted); tc != nil {
		payload["toolConfig"] = tc
	}
	if tok := strings.TrimSpace(req.Metadata["continuation_token"]); tok != "" {
		payload["continuationToken"] = tok
	}
	return json.Marshal(payload)
}

func (c *Client) endpointForModelAction(model, action string) (string, error) {
	cleanModel := strings.TrimPrefix(strings.TrimSpace(model), "google/")
	base := stripLegacyOpenAPISuffix(c.cfg.BaseURL)
	if c.cfg.RelayMode {
		return fmt.Sprintf("%s/models/%s:%s", base, url.PathEscape(cleanModel), action), nil
	}
	if c.cfg.Mode == ModeAIStudio {
		return fmt.Sprintf("%s/v1beta/models/%s:%s", base, url.PathEscape(cleanModel), action), nil
	}
	if strings.Contains(base, "/publishers/google") {
		return fmt.Sprintf("%s/models/%s:%s", base, url.PathEscape(cleanModel), action), nil
	}
	if c.cfg.Project == "" {
		return "", errors.New("vertex gemini: Project is required")
	}
	loc := c.cfg.Location
	if loc == "" {
		loc = "global"
	}
	return fmt.Sprintf(
		"%s/v1beta1/projects/%s/locations/%s/publishers/google/models/%s:%s",
		base,
		url.PathEscape(c.cfg.Project),
		url.PathEscape(loc),
		url.PathEscape(cleanModel),
		action,
	), nil
}

func (c *Client) endpointForModel(model string) (string, error) {
	return c.endpointForModelAction(model, "streamGenerateContent?alt=sse")
}

func (c *Client) doHTTP(ctx context.Context, endpoint string, body []byte) (*http.Response, error) {
	return c.doHTTPWithAccept(ctx, endpoint, body, "text/event-stream")
}

func (c *Client) doHTTPWithAccept(ctx context.Context, endpoint string, body []byte, accept string) (*http.Response, error) {
	return provider.DoWithRetry(ctx, 3, func(_ int) (*http.Response, error) {
		httpReq, rerr := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
		if rerr != nil {
			return nil, rerr
		}
		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Accept", accept)
		for k, v := range c.cfg.ExtraHeaders {
			httpReq.Header.Set(k, v)
		}
		switch {
		case c.cfg.RelayMode:
			if c.cfg.APIKey != "" {
				httpReq.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
			} else if c.cfg.TokenSource != nil {
				tok, terr := c.token(ctx)
				if terr != nil {
					return nil, terr
				}
				httpReq.Header.Set("Authorization", "Bearer "+tok)
			}
		case c.cfg.Mode == ModeAIStudio:
			if c.cfg.APIKey != "" {
				httpReq.Header.Set("x-goog-api-key", c.cfg.APIKey)
			}
		default:
			tok, terr := c.token(ctx)
			if terr != nil {
				return nil, terr
			}
			httpReq.Header.Set("Authorization", "Bearer "+tok)
		}
		return provider.DoHTTP(c.httpClient, httpReq)
	})
}

type pinnedTokenKey struct{}

func (c *Client) token(ctx context.Context) (string, error) {
	if token, ok := ctx.Value(pinnedTokenKey{}).(string); ok {
		return token, nil
	}
	credentials, err := c.credentials(ctx)
	return credentials.AccessToken, err
}

func (c *Client) credentials(ctx context.Context) (VertexCredentials, error) {
	if c.cfg.Mode == ModeVertex && !c.cfg.RelayMode && c.cfg.VertexCredentials != nil {
		credentials, err := c.cfg.VertexCredentials(ctx)
		if err == nil && (strings.TrimSpace(credentials.Principal) == "" || strings.TrimSpace(credentials.AccessToken) == "") {
			return VertexCredentials{}, errors.New("vertex gemini: access token and authenticated principal are required")
		}
		return credentials, err
	}
	if c.cfg.TokenSource == nil {
		return VertexCredentials{}, errors.New("vertex gemini: TokenSource not configured")
	}
	token, err := c.cfg.TokenSource(ctx)
	return VertexCredentials{AccessToken: token}, err
}

func (c *Client) Stream(ctx context.Context, req provider.Request, emit provider.StreamCallback) (out provider.Response, err error) {
	build, parse := c.buildRequestBody, parseGeminiSSE
	wire := provider.WirePrefix{Policy: "systemInstruction", Tools: []string{"tools", "toolConfig"}, History: "contents"}
	var endpoint string
	if c.cfg.Surface == SurfaceInteractions {
		build, parse = c.buildInteractionsRequestBody, parseInteractionsSSE
		wire = provider.WirePrefix{Policy: "system_instruction", Tools: []string{"tools"}, History: "input"}
		endpoint, err = c.interactionsEndpoint()
	} else {
		endpoint, err = c.endpointForModel(req.Model)
	}
	if err != nil {
		return out, err
	}
	credentials := VertexCredentials{AccessToken: c.cfg.APIKey}
	if c.cfg.Mode == ModeVertex && !c.cfg.RelayMode || c.cfg.RelayMode && c.cfg.APIKey == "" && c.cfg.TokenSource != nil {
		credentials, err = c.credentials(ctx)
		if err != nil {
			return out, err
		}
		ctx = context.WithValue(ctx, pinnedTokenKey{}, credentials.AccessToken)
	}
	headers, _ := json.Marshal(c.cfg.ExtraHeaders)
	if c.cfg.RelayMode && req.AuthorizationScope != "" {
		credentials.AccessToken = ""
	}
	var owner string
	if credentials.Principal != "" {
		owner = provider.ReplayScope("vertex-principal/v1", c.cfg.Project, credentials.Principal, string(headers))
	} else {
		// Bearer-only sources retain token-bound isolation until they supply a principal.
		owner = provider.ReplayScope(credentials.AccessToken, string(headers))
	}
	scope := req.ReplayScope(c.ID(), c.WireFormat(), endpoint, owner)
	if req.ContinuationScope != "" && req.ContinuationScope != scope {
		return out, errors.New("gemini continuation authorization scope changed")
	}
	wireReq := req
	wireReq.Messages = provider.ScopeHistory(req.Messages, scope)
	if c.cfg.Surface == SurfaceGenerateContent {
		addCanonicalCallSignatures(req.Model, wireReq.Messages)
	}
	body, err := build(wireReq)
	if err != nil {
		return out, err
	}
	ctx = provider.TraceRequest(ctx, req, c.ID(), scope, body, wire)
	defer func() { out.Requests = provider.FinishRequest(ctx, out.Usage, out.ID, err) }()

	resp, err := c.doHTTP(ctx, endpoint, body)
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		rawErr, _ := io.ReadAll(io.LimitReader(resp.Body, provider.DefaultMaxErrorBodyBytes))
		return out, &provider.APIError{
			Provider: c.ID(), StatusCode: resp.StatusCode,
			Body: strings.TrimSpace(string(rawErr)), RetryAfter: provider.ParseRetryAfter(resp.Header),
		}
	}
	out, err = parse(resp.Body, c.ID(), req.Model, provider.CallNamespace(scope, body), emit)
	if out.Native != nil {
		out.Native.ReplayScope = scope
	}
	return out, err
}

func parseGeminiSSE(r io.Reader, providerID, fallbackModel, namespace string, emit provider.StreamCallback) (provider.Response, error) {
	var (
		responseID        string
		model             = fallbackModel
		stopReason        string
		continuationToken string
		usage             schema.Usage
		input             geminiUsageInput
		citations         []schema.Citation
		seenCits          = map[string]bool{}
	)
	parts := generationParts{emit: emit}

	err := provider.ScanLines(r, provider.DefaultMaxLineBytes, func(rawLine string) error {
		line := strings.TrimSpace(rawLine)
		if !strings.HasPrefix(line, "data:") {
			return nil
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			return nil
		}
		var chunk struct {
			ModelVersion string `json:"modelVersion"`
			ResponseID   string `json:"responseId"`
			Error        *struct {
				Message string `json:"message"`
			} `json:"error"`
			ContinuationToken string `json:"continuationToken"`
			Candidates        []struct {
				Content *struct {
					Role  string            `json:"role"`
					Parts []json.RawMessage `json:"parts"`
				} `json:"content"`
				FinishReason      string `json:"finishReason"`
				GroundingMetadata *struct {
					WebSearchQueries []string `json:"webSearchQueries"`
					GroundingChunks  []struct {
						Web *struct {
							URI   string `json:"uri"`
							Title string `json:"title"`
						} `json:"web"`
					} `json:"groundingChunks"`
				} `json:"groundingMetadata"`
				URLContextMetadata *struct {
					URLMetadata []struct {
						RetrievedURL string `json:"retrievedUrl"`
					} `json:"urlMetadata"`
				} `json:"urlContextMetadata"`
			} `json:"candidates"`
			UsageMetadata *struct {
				PromptTokenCount        *int64 `json:"promptTokenCount"`
				ToolUsePromptTokenCount *int64 `json:"toolUsePromptTokenCount"`
				CachedContentTokenCount *int64 `json:"cachedContentTokenCount"`
				CandidatesTokenCount    *int64 `json:"candidatesTokenCount"`
				ThoughtsTokenCount      *int64 `json:"thoughtsTokenCount"`
				TotalTokenCount         *int64 `json:"totalTokenCount"`
			} `json:"usageMetadata"`
		}
		if json.Unmarshal([]byte(data), &chunk) != nil {
			return nil
		}
		if chunk.ResponseID != "" {
			responseID = chunk.ResponseID
		}
		if chunk.ModelVersion != "" {
			model = chunk.ModelVersion
		}
		if chunk.ContinuationToken != "" {
			continuationToken = chunk.ContinuationToken
		}
		if chunk.UsageMetadata != nil {
			u := chunk.UsageMetadata
			input.apply(&usage, u.PromptTokenCount, u.ToolUsePromptTokenCount, u.CachedContentTokenCount, u.CandidatesTokenCount, u.ThoughtsTokenCount, u.TotalTokenCount)
		}
		if chunk.Error != nil {
			return errors.New(chunk.Error.Message)
		}

		for _, cand := range chunk.Candidates {
			if cand.FinishReason != "" {
				stopReason = cand.FinishReason
			}
			if cand.GroundingMetadata != nil {
				for _, gc := range cand.GroundingMetadata.GroundingChunks {
					if gc.Web != nil && gc.Web.URI != "" && !seenCits[gc.Web.URI] {
						seenCits[gc.Web.URI] = true
						citations = append(citations, schema.Citation{
							Type:  "url_citation",
							URL:   gc.Web.URI,
							Title: gc.Web.Title,
						})
					}
				}
			}
			if cand.URLContextMetadata != nil {
				for _, um := range cand.URLContextMetadata.URLMetadata {
					if um.RetrievedURL != "" && !seenCits[um.RetrievedURL] {
						seenCits[um.RetrievedURL] = true
						citations = append(citations, schema.Citation{
							Type: "url_citation",
							URL:  um.RetrievedURL,
						})
					}
				}
			}
			if cand.Content == nil {
				continue
			}
			callScope := provider.ReplayScope(namespace, responseID)
			for _, rawPart := range cand.Content.Parts {
				parts.add(rawPart, callScope)
			}
		}
		return nil
	})
	if err != nil {
		return provider.Response{ID: responseID, Model: model, Usage: usage}, err
	}
	if stopReason == "" && continuationToken == "" {
		return provider.Response{ID: responseID, Model: model, Usage: usage}, errors.New(providerID + " stream ended without a finish reason")
	}
	parts.flush()
	for i := len(parts.blocks) - 1; i >= 0; i-- {
		if parts.blocks[i].Type == schema.BlockText {
			parts.blocks[i].Citations = citations
			break
		}
	}

	return provider.Response{
		ID:                responseID,
		Model:             model,
		Blocks:            parts.blocks,
		Usage:             usage,
		StopReason:        stopReason,
		ContinuationToken: continuationToken,
		Native: &schema.NativeEnvelope{
			Provider:   providerID,
			WireFormat: WireFormat,
			Model:      model,
			ResponseID: responseID,
			RawItems:   parts.nativeContents(),
		},
	}, nil
}
