package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
)

type TokenSource func(ctx context.Context) (string, error)

// VertexCredentials pairs an access token with the authenticated principal that
// owns it. Principal must be stable across refresh and change on account switch.
type VertexCredentials struct {
	AccessToken string
	Principal   string
}

type VertexCredentialSource func(context.Context) (VertexCredentials, error)

type requestCredentials struct {
	secret    string
	principal string
	bearer    bool
}

func (c *Client) credentials(ctx context.Context) (requestCredentials, error) {
	switch {
	case c.cfg.RelayMode:
		if c.cfg.APIKey != "" || c.cfg.TokenSource == nil {
			return requestCredentials{secret: c.cfg.APIKey, bearer: c.cfg.APIKey != ""}, nil
		}
	case c.cfg.Mode == ModeAIStudio:
		return requestCredentials{secret: c.cfg.APIKey}, nil
	case c.cfg.VertexCredentials != nil:
		creds, err := c.cfg.VertexCredentials(ctx)
		if err != nil {
			return requestCredentials{}, err
		}
		if strings.TrimSpace(creds.Principal) == "" || strings.TrimSpace(creds.AccessToken) == "" {
			return requestCredentials{}, errors.New("vertex gemini: access token and authenticated principal are required")
		}
		return requestCredentials{secret: creds.AccessToken, principal: creds.Principal, bearer: true}, nil
	}
	if c.cfg.TokenSource == nil {
		return requestCredentials{}, errors.New("vertex gemini: TokenSource not configured")
	}
	token, err := c.cfg.TokenSource(ctx)
	return requestCredentials{secret: token, bearer: true}, err
}

func (creds requestCredentials) apply(headers http.Header) {
	if creds.bearer {
		headers.Set("Authorization", "Bearer "+creds.secret)
	} else if creds.secret != "" {
		headers.Set("x-goog-api-key", creds.secret)
	}
}

func (c *Client) replayOwner(creds requestCredentials, authorizationScope string) string {
	headers, _ := json.Marshal(c.cfg.ExtraHeaders)
	if creds.principal != "" {
		return provider.ReplayScope("vertex-principal/v1", c.cfg.Project, creds.principal, string(headers))
	}
	if c.cfg.RelayMode && authorizationScope != "" {
		return provider.ReplayScope("", string(headers))
	}
	// Bearer-only Vertex sources retain token-bound isolation.
	return provider.ReplayScope(creds.secret, string(headers))
}
