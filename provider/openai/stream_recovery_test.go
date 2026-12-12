package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestResponsesInterruptedStream(t *testing.T) {
	const created = "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\"}}\n\n"
	for _, tc := range []struct {
		name, first string
		noRetry     bool
		attempts    int32
		success     bool
	}{
		{"empty", created, false, 2, true},
		{"exhausted", created, false, 2, false},
		{"usage", "data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":10}}}\n\n", false, 1, false},
		{"refused", created, true, 1, false},
		{"output", created + "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n", false, 1, false},
		{"hosted", created + "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"web_search_call\"}}\n\n", false, 1, false},
		{"terminal", codexDone, false, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var count atomic.Int32
			payloads := make(chan []byte, 4)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Error(err)
				}
				payloads <- body
				if count.Add(1) == 1 || !tc.success {
					w.Header().Set(turnStateHeaderKey, "route")
					if tc.noRetry {
						w.Header().Set("x-should-retry", "false")
					}
					w.Header().Set("Content-Length", fmt.Sprint(len(tc.first)+100))
					fmt.Fprint(w, tc.first)
					return
				}
				if r.Header.Get(turnStateHeaderKey) != "route" || r.Header.Get("session_id") != "thread" {
					t.Error("lost routing affinity")
				}
				fmt.Fprint(w, codexDone)
			}))
			defer srv.Close()
			c := New(Config{BaseURL: srv.URL, ProviderID: "codex_oauth", RelayMode: true})
			req := provider.Request{
				Model: DefaultModel, ThreadID: "thread", CacheKey: "thread",
				TurnState:    provider.NewTurnState("thread", 1),
				SystemPrompt: "keep",
				Tools:        []schema.ToolDef{{Name: "lookup"}},
				Messages:     []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "question"}}}},
			}
			got, err := c.Stream(t.Context(), req, nil)
			if (err == nil) != tc.success || count.Load() != tc.attempts || len(got.Requests) != int(tc.attempts) {
				t.Fatalf("requests=%d trace=%d err=%v", count.Load(), len(got.Requests), err)
			}
			if tc.success && (got.Native == nil || len(got.Native.RawItems) != 2 || !strings.Contains(string(got.Native.RawItems[1]), "visible output")) {
				t.Fatal("lost terminal output")
			}
			if tc.attempts == 2 && (!bytes.Equal(<-payloads, <-payloads) || got.Requests[0].Outcome != "stream_error") {
				t.Fatal("retry changed body or misreported attempts")
			}
		})
	}
}

func TestStreamRetryKeepsRefreshedCredentials(t *testing.T) {
	original := fakeCodexJWT("owner", "old")
	fresh := fakeCodexJWT("owner", "fresh")
	path := filepath.Join(t.TempDir(), "auth.json")
	writeCodexAuth(t, path, original)
	var requests, refreshes atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/oauth/token" {
			refreshes.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]string{"access_token": fresh, "refresh_token": "new"})
			return
		}
		n := requests.Add(1)
		if r.Header.Get("Authorization") != "Bearer "+fresh {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		if n == 2 {
			w.Header().Set("Content-Length", "100")
			fmt.Fprint(w, "data: {\"type\":\"response.created\"}\n\n")
			return
		}
		fmt.Fprint(w, codexDone)
	}))
	defer server.Close()
	manager := auth.NewCodexOAuthManager(auth.CodexOAuthConfig{AuthPath: path, Issuer: server.URL, HTTPClient: server.Client()})
	c := New(Config{BaseURL: server.URL, CodexOAuth: manager, HTTPClient: server.Client()})
	out, err := c.Stream(t.Context(), provider.Request{Model: DefaultModel}, nil)
	if err != nil || refreshes.Load() != 1 || requests.Load() != 3 || len(out.Requests) != 3 {
		t.Fatalf("refreshes=%d requests=%d attempts=%d err=%v", refreshes.Load(), requests.Load(), len(out.Requests), err)
	}
}

func TestInterruptedStreamDoesNotRestartHTTPRetries(t *testing.T) {
	var attempts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if attempts.Add(1) > 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()
	client := New(Config{BaseURL: server.URL})
	got, err := client.Stream(t.Context(), provider.Request{Model: DefaultModel}, nil)
	var apiErr *provider.APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusServiceUnavailable || attempts.Load() != 2 || len(got.Requests) != 2 {
		t.Fatalf("attempts=%d trace=%d err=%v", attempts.Load(), len(got.Requests), err)
	}
}
