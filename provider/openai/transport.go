package openai

import (
	"bytes"
	"context"
	"net/http"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
)

// All attempts for one serialized request share credentials and routing state.
type wireRequest struct {
	endpoint, contentType, accept string
	body                          []byte
	sessionKey, scope             string
	state                         *provider.TurnState
	creds                         auth.CodexCredentials
	refreshed                     bool
}

func (c *Client) send(ctx context.Context, r *wireRequest) (*http.Response, error) {
	return provider.DoWithRetry(ctx, 3, func(_ int) (*http.Response, error) {
		return c.sendOnce(ctx, r)
	})
}

func (c *Client) sendOnce(ctx context.Context, r *wireRequest) (*http.Response, error) {
	do := func() (*http.Response, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, r.endpoint, bytes.NewReader(r.body))
		if err != nil {
			return nil, err
		}
		for k, v := range c.cfg.ExtraHeaders {
			req.Header.Set(k, v)
		}
		req.Header.Set("Content-Type", r.contentType)
		req.Header.Set("Accept", r.accept)
		if r.sessionKey != "" {
			req.Header.Set("session_id", r.sessionKey)
		}
		req.Header.Del(turnStateHeaderKey)
		if token := r.state.RouteToken(r.sessionKey, r.scope); token != "" {
			req.Header.Set(turnStateHeaderKey, token)
		}
		if r.creds.AccessToken != "" {
			req.Header.Set("Authorization", "Bearer "+r.creds.AccessToken)
		}
		if c.isCodexOAuth() {
			req.Header.Del("chatgpt-account-id")
			if r.creds.AccountID != "" {
				req.Header.Set("chatgpt-account-id", r.creds.AccountID)
			}
			originator := c.cfg.Originator
			if originator == "" {
				originator = "codex_cli_rs"
			}
			req.Header.Set("originator", originator)
		}
		resp, err := provider.DoHTTP(c.httpClient, req)
		if err == nil && resp.StatusCode < 300 {
			r.state.CaptureRouteToken(r.sessionKey, r.scope, resp.Header.Get(turnStateHeaderKey))
		}
		return resp, err
	}

	resp, err := do()
	if err != nil || resp.StatusCode != http.StatusUnauthorized || r.refreshed || !c.isCodexOAuth() {
		return resp, err
	}
	r.refreshed = true
	next, err := c.cfg.CodexOAuth.ForceRefresh(ctx)
	if err != nil {
		resp.Body.Close()
		return nil, err
	}
	if c.owner(r.creds, "") != c.owner(next, "") {
		// The serialized history was authorized for the original owner.
		r.state.Clear()
		return resp, nil
	}
	resp.Body.Close()
	r.creds = next
	return do()
}
