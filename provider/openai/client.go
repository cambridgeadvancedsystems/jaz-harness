package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/responses"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const (
	DefaultBaseURL     = "https://api.openai.com/v1"
	DefaultModel       = schema.DefaultOpenAIModel
	WireFormat         = "openai_responses"
	turnStateHeaderKey = "x-codex-turn-state"
)

type Config struct {
	ProviderID   string // "openai" | "codex_oauth" | "azure_openai"
	BaseURL      string
	APIKey       string
	RelayMode    bool
	CodexOAuth   *auth.CodexOAuthManager
	ExtraHeaders map[string]string
	HTTPClient   *http.Client
	Originator   string
}

type Client struct {
	cfg        Config
	httpClient *http.Client
}

func New(cfg Config) *Client {
	if strings.TrimSpace(cfg.ProviderID) == "" {
		if cfg.CodexOAuth != nil {
			cfg.ProviderID = "codex_oauth"
		} else {
			cfg.ProviderID = "openai"
		}
	}
	if strings.TrimSpace(cfg.BaseURL) == "" {
		if cfg.CodexOAuth != nil {
			cfg.BaseURL = auth.CodexDefaultBackendURL
		} else {
			cfg.BaseURL = DefaultBaseURL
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

func (c *Client) ID() string         { return c.cfg.ProviderID }
func (c *Client) WireFormat() string { return WireFormat }
func (c *Client) isCodexOAuth() bool { return c.cfg.CodexOAuth != nil }
func (c *Client) isCodexRoute() bool { return c.isCodexOAuth() || c.ID() == "codex_oauth" }

func (c *Client) dialect() responses.Dialect {
	return responses.Dialect{
		ProviderID:               c.ID(),
		WireFormat:               WireFormat,
		AllowImageGenerationTool: !c.isCodexRoute(),
		AllowXSearchTool:         false,
		AllowOriginalDetail:      true,
		AssistantPhases:          true,
	}
}

func (c *Client) buildRequestBody(req provider.Request, stream bool) ([]byte, error) {
	req = req.ResolvePrefix()
	if strings.TrimSpace(req.Model) == "" {
		return nil, errors.New("openai: model is required")
	}

	d := c.dialect()
	payload := map[string]any{
		"model":  req.Model,
		"input":  responses.BuildInputItemsWithDialect(req.Messages, d),
		"stream": stream,
		"store":  false,
	}
	if strings.TrimSpace(req.SystemPrompt) != "" {
		payload["instructions"] = req.SystemPrompt
	} else if c.isCodexRoute() {
		payload["instructions"] = "You are a helpful assistant."
	}
	if req.CacheKey != "" {
		payload["prompt_cache_key"] = req.CacheKey
	}
	if req.MaxOutputTokens > 0 && !c.isCodexRoute() {
		payload["max_output_tokens"] = req.MaxOutputTokens
	}
	if req.Temperature != nil && req.ReasoningEffort == "" {
		payload["temperature"] = *req.Temperature
	}
	if req.TopP != nil && req.ReasoningEffort == "" {
		payload["top_p"] = *req.TopP
	}

	effort, err := normalizeEffort(req.Model, req.ReasoningEffort)
	if err != nil {
		return nil, err
	}
	if effort != "" {
		payload["reasoning"] = map[string]any{"effort": effort, "summary": "auto"}
		payload["include"] = []string{"reasoning.encrypted_content"}
	}
	if tools := responses.BuildToolsForDialect(req.Tools, req.HostedTools, d); len(tools) > 0 {
		payload["tools"] = tools
		payload["parallel_tool_calls"] = true
	}
	if tc := responses.BuildToolChoice(req.ToolChoice); tc != nil {
		payload["tool_choice"] = tc
	}
	if req.Compaction != nil && req.Compaction.Enabled && !c.isCodexRoute() {
		cm := map[string]any{"type": "compaction"}
		if req.Compaction.TriggerTokens > 0 {
			cm["compact_threshold"] = req.Compaction.TriggerTokens
		}
		payload["context_management"] = []map[string]any{cm}
	}
	return json.Marshal(payload)
}

func (c *Client) credentials(ctx context.Context) (auth.CodexCredentials, error) {
	if c.isCodexOAuth() {
		return c.cfg.CodexOAuth.Credentials(ctx)
	}
	return auth.CodexCredentials{AccessToken: c.cfg.APIKey}, nil
}

func (c *Client) owner(creds auth.CodexCredentials, scope string) string {
	if c.isCodexOAuth() && (creds.AccountID != "" || creds.Subject != "") {
		return provider.ReplayScope(creds.AccountID, creds.Subject)
	}
	headers, _ := json.Marshal(c.cfg.ExtraHeaders)
	credential := creds.AccessToken
	if c.cfg.RelayMode && scope != "" {
		credential = ""
	}
	return provider.ReplayScope(credential, string(headers))
}

func (c *Client) Stream(ctx context.Context, req provider.Request, emit provider.StreamCallback) (out provider.Response, err error) {
	creds, err := c.credentials(ctx)
	if err != nil {
		return out, err
	}
	scope := req.ReplayScope(c.ID(), WireFormat, c.cfg.BaseURL, c.owner(creds, req.AuthorizationScope))
	wireReq := req
	wireReq.Messages = provider.ScopeHistory(req.Messages, scope)
	body, err := c.buildRequestBody(wireReq, true)
	if err != nil {
		return out, err
	}
	ctx = provider.TraceRequest(ctx, req, c.ID(), scope, body, responsesPrefix)
	defer func() { out.Requests = provider.FinishRequest(ctx, out.Usage, out.ID, err) }()
	sessionKey := req.ThreadID
	if sessionKey == "" {
		sessionKey = req.CacheKey
	}
	dialect := c.dialect()
	dialect.CallNamespace = provider.CallNamespace(scope, body)
	wire := wireRequest{
		endpoint: c.cfg.BaseURL + "/responses", body: body, contentType: "application/json", accept: "text/event-stream",
		sessionKey: sessionKey, scope: scope, state: req.TurnState, creds: creds,
	}
	resp, err := c.send(ctx, &wire)
	if err != nil {
		return out, err
	}
	out, err = c.parseStream(resp, dialect, req.Model, emit)
	if errors.Is(err, responses.ErrStreamBeforeOutput) && ctx.Err() == nil && !provider.RetryDisabled(resp.Header) {
		// Restart once without resetting the transport or OAuth retry budget.
		provider.FinishRequest(ctx, out.Usage, out.ID, err)
		resp, err = c.sendOnce(ctx, &wire)
		if err != nil {
			return provider.Response{}, err
		}
		out, err = c.parseStream(resp, dialect, req.Model, emit)
	}
	if out.Native != nil {
		out.Native.ReplayScope = scope
	}
	return out, err
}

func (c *Client) parseStream(resp *http.Response, dialect responses.Dialect, model string, emit provider.StreamCallback) (provider.Response, error) {
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		return provider.Response{}, c.apiError(resp)
	}
	return responses.ParseSSE(resp.Body, dialect, model, emit)
}

var responsesPrefix = provider.WirePrefix{
	Policy:  "instructions",
	Tools:   []string{"tools", "parallel_tool_calls", "tool_choice"},
	History: "input",
}

func (c *Client) apiError(resp *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, provider.DefaultMaxErrorBodyBytes))
	return &provider.APIError{Provider: c.ID(), StatusCode: resp.StatusCode,
		Body: strings.TrimSpace(string(raw)), RetryAfter: provider.ParseRetryAfter(resp.Header)}
}

func (c *Client) Compact(ctx context.Context, req provider.CompactRequest) (out provider.CompactResponse, err error) {
	creds, err := c.credentials(ctx)
	if err != nil {
		return out, err
	}
	measure := provider.Request{
		ThreadID: req.CacheKey, CacheKey: req.CacheKey, Model: req.Model,
		AuthorizationScope: req.AuthorizationScope, Diagnostics: req.Diagnostics,
		Messages: req.Messages,
	}
	measure.Diagnostics.Kind = "remote_compaction"
	scope := measure.ReplayScope(c.ID(), WireFormat, c.cfg.BaseURL, c.owner(creds, req.AuthorizationScope))
	inputItems := responses.BuildInputItemsWithDialect(provider.ScopeHistory(req.Messages, scope), c.dialect())
	if c.isCodexRoute() {
		inputItems = stripConfigurationUpdateItems(inputItems)
	}
	payload := map[string]any{
		"model": req.Model,
		"input": inputItems,
	}
	instructions := req.SystemPrompt
	if req.Policy.Revision != "" {
		instructions = req.Policy.Instructions
		measure.Prefix = &provider.PromptPrefix{Policy: req.Policy}
	}
	if strings.TrimSpace(instructions) != "" {
		payload["instructions"] = instructions
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return provider.CompactResponse{}, err
	}
	ctx = provider.TraceRequest(ctx, measure, c.ID(), scope, body, responsesPrefix)
	defer func() { out.Requests = provider.FinishRequest(ctx, out.Usage, "", err) }()
	resp, err := c.send(ctx, &wireRequest{
		endpoint: c.cfg.BaseURL + "/responses/compact", body: body, contentType: "application/json", accept: "application/json",
		sessionKey: req.CacheKey, scope: scope, creds: creds,
	})
	if err != nil {
		return provider.CompactResponse{}, err
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, provider.DefaultMaxBodyBytes))
	if err != nil {
		return provider.CompactResponse{}, err
	}
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusNotImplemented {
		return provider.CompactResponse{}, provider.ErrCompactionUnsupported
	}
	if resp.StatusCode >= 300 {
		return provider.CompactResponse{}, &provider.APIError{
			Provider:   c.ID(),
			StatusCode: resp.StatusCode,
			Body:       strings.TrimSpace(string(raw)),
		}
	}

	var parsed struct {
		Output []json.RawMessage       `json:"output"`
		Usage  *responses.UsagePayload `json:"usage"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return provider.CompactResponse{}, fmt.Errorf("decode responses/compact: %w", err)
	}
	out.ReplayScope = scope
	if parsed.Usage != nil {
		out.Usage = parsed.Usage.ToSchema()
	}
	for _, item := range parsed.Output {
		if c.isCodexRoute() && responses.RawItemType(item) == "configuration_update" {
			continue
		}
		out.OpaqueItems = append(out.OpaqueItems, item)
		if responses.HasOpaqueCompaction(item) {
			out.OpaqueItem = item
		}
	}
	if len(out.OpaqueItem) == 0 {
		out.OpaqueItems = nil
		return out, errors.New("responses/compact returned no encrypted compaction item")
	}
	return out, nil
}

func stripConfigurationUpdateItems(items []any) []any {
	out := make([]any, 0, len(items))
	for _, it := range items {
		switch v := it.(type) {
		case json.RawMessage:
			if responses.RawItemType(v) == "configuration_update" {
				continue
			}
		case map[string]any:
			if t, _ := v["type"].(string); t == "configuration_update" {
				continue
			}
		}
		out = append(out, it)
	}
	return out
}

// FixedReasoningEfforts returns the known fixed-effort contract for a model.
func FixedReasoningEfforts(model string) []string {
	if schema.NormalizeModelSlug(model) == schema.OpenAIAstra63Model {
		return []string{"low", "medium", "high", "xhigh", "max"}
	}
	return nil
}

func normalizeEffort(model, effort string) (string, error) {
	effort = strings.ToLower(strings.TrimSpace(effort))
	if effort == "" || effort == "none" {
		return "", nil
	}
	if allowed := FixedReasoningEfforts(model); len(allowed) != 0 {
		if !slices.Contains(allowed, effort) {
			return "", fmt.Errorf("openai: reasoning effort %q is unavailable for %s", effort, model)
		}
		return effort, nil
	}
	switch effort {
	case "low", "medium", "high", "xhigh":
		return effort, nil
	case "max":
		return "xhigh", nil
	default:
		return "", nil
	}
}
