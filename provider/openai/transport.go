package openai

import (
	"bytes"
	"context"
	"net/http"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
)

func (c *Client) send(ctx context.Context, endpoint string, body []byte, contentType, accept, sessionKey string, creds auth.CodexCredentials, state *provider.TurnState, scope string) (*http.Response, error) {
	do := func() (*http.Response, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		for k, v := range c.cfg.ExtraHeaders {
			req.Header.Set(k, v)
		}
		req.Header.Set("Content-Type", contentType)
		req.Header.Set("Accept", accept)
		if sessionKey != "" {
			req.Header.Set("session_id", sessionKey)
		}
		req.Header.Del(turnStateHeaderKey)
		if token := state.RouteToken(sessionKey, scope); token != "" {
			req.Header.Set(turnStateHeaderKey, token)
		}
		if creds.AccessToken != "" {
			req.Header.Set("Authorization", "Bearer "+creds.AccessToken)
		}
		if c.isCodexOAuth() {
			req.Header.Del("chatgpt-account-id")
			if creds.AccountID != "" {
				req.Header.Set("chatgpt-account-id", creds.AccountID)
			}
			originator := c.cfg.Originator
			if originator == "" {
				originator = "codex_cli_rs"
			}
			req.Header.Set("originator", originator)
		}
		resp, err := provider.DoHTTP(c.httpClient, req)
		if err == nil && resp.StatusCode < 300 {
			state.CaptureRouteToken(sessionKey, scope, resp.Header.Get(turnStateHeaderKey))
		}
		return resp, err
	}

	refreshed := false
	return provider.DoWithRetry(ctx, 3, func(_ int) (*http.Response, error) {
		resp, err := do()
		if err != nil || resp.StatusCode != http.StatusUnauthorized || refreshed || !c.isCodexOAuth() {
			return resp, err
		}
		refreshed = true
		next, err := c.cfg.CodexOAuth.ForceRefresh(ctx)
		if err != nil {
			resp.Body.Close()
			return nil, err
		}
		if c.owner(creds, "") != c.owner(next, "") {
			// The serialized history was authorized for the original owner.
			state.Clear()
			return resp, nil
		}
		resp.Body.Close()
		creds = next
		return do()
	})
}
