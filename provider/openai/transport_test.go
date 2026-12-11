package openai

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/auth"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const codexDone = "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"response-private\",\"output\":[{\"type\":\"reasoning\",\"encrypted_content\":\"private-reasoning\"},{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"visible output\"}]}]}}\n\n"

func TestCodexStickyStateAcrossRestartAndCredentialRefresh(t *testing.T) {
	for _, nextOwner := range []string{"owner-a", "owner-b"} {
		t.Run(nextOwner, func(t *testing.T) {
			type request struct {
				body, sticky, session, auth string
			}
			requests := make(chan request, 8)
			firstJWT, nextJWT := fakeCodexJWT("owner-a", "first"), fakeCodexJWT(nextOwner, "next")
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/oauth/token" {
					_ = json.NewEncoder(w).Encode(map[string]string{"access_token": nextJWT, "refresh_token": "refresh-next"})
					return
				}
				body, _ := io.ReadAll(r.Body)
				in := request{string(body), r.Header.Get(turnStateHeaderKey), r.Header.Get("session_id"), r.Header.Get("Authorization")}
				requests <- in
				if in.sticky != "" && in.auth == "Bearer "+firstJWT {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				token := "first-token"
				if in.auth == "Bearer "+nextJWT {
					token = "replacement-token"
				}
				w.Header().Set(turnStateHeaderKey, token)
				fmt.Fprint(w, codexDone)
			}))
			defer srv.Close()
			path := filepath.Join(t.TempDir(), "auth.json")
			writeCodexAuth(t, path, firstJWT)
			client := func() *Client {
				manager := auth.NewCodexOAuthManager(auth.CodexOAuthConfig{
					AuthPath: path, Issuer: srv.URL, HTTPClient: srv.Client(),
				})
				return New(Config{BaseURL: srv.URL, CodexOAuth: manager, HTTPClient: srv.Client()})
			}
			req := provider.Request{
				ThreadID: "private-thread", Model: DefaultModel, CacheKey: "private-thread",
				TurnState: provider.NewTurnState("private-thread", 17),
				Messages:  []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "visible input"}}}},
			}
			first, err := client().Stream(t.Context(), req, nil)
			if err != nil {
				t.Fatal(err)
			}
			if initial := <-requests; initial.sticky != "" || initial.session != req.ThreadID {
				t.Fatalf("first request inherited turn state: %+v", initial)
			}
			checkpoint := req.TurnState.MarshalCheckpoint()
			if len(checkpoint) == 0 {
				t.Fatal("provider failed to capture routing state")
			}
			req.TurnState, err = provider.RestoreTurnState(req.ThreadID, 17, checkpoint)
			if err != nil {
				t.Fatal(err)
			}
			req.Messages = append(req.Messages, schema.Message{Role: schema.RoleAssistant, Blocks: first.Blocks, Native: first.Native})
			second, err := client().Stream(t.Context(), req, nil)
			unauthorized := <-requests
			if unauthorized.sticky != "first-token" || !strings.Contains(unauthorized.body, "private-reasoning") {
				t.Fatalf("same turn did not replay scoped state: %+v", unauthorized)
			}
			if nextOwner == "owner-a" {
				if err != nil || len(second.Requests) != 2 {
					t.Fatalf("same-owner refresh: %+v / %v", second.Requests, err)
				}
				retry := <-requests
				if retry.body != unauthorized.body || retry.sticky != "first-token" ||
					!slices.Equal([]int{second.Requests[0].Status, second.Requests[1].Status}, []int{401, 200}) {
					t.Fatalf("retry rewrote same-owner request: %+v", retry)
				}
				if got := string(req.TurnState.MarshalCheckpoint()); !strings.Contains(got, "first-token") || strings.Contains(got, "replacement-token") {
					t.Fatal("provider replaced the first route token")
				}
			} else {
				if err == nil || len(second.Requests) != 1 || len(req.TurnState.MarshalCheckpoint()) != 0 || len(requests) != 0 {
					t.Fatalf("changed-owner request was retried or kept sticky state: %+v / %v", second.Requests, err)
				}
			}

			req.TurnState, err = provider.RestoreTurnState(req.ThreadID, 18, checkpoint)
			if err != nil {
				t.Fatal(err)
			}
			third, err := client().Stream(t.Context(), req, nil)
			if err != nil {
				t.Fatal(err)
			}
			later := <-requests
			if later.sticky != "" || later.session != req.ThreadID {
				t.Fatalf("fresh epoch inherited a route token: %+v", later)
			}
			if strings.Contains(later.body, "private-reasoning") != (nextOwner == "owner-a") {
				t.Fatalf("native replay did not follow owner scope: %s", later.body)
			}
			if nextOwner == "owner-b" && (third.Requests[0].Reset == "" || !strings.Contains(later.body, "visible output")) {
				t.Fatal("authorization transition lost the canonical handoff or its diagnostic")
			}
		})
	}
}

func fakeCodexJWT(owner, nonce string) string {
	body, _ := json.Marshal(map[string]any{
		"sub": owner, "nonce": nonce,
		"https://api.openai.com/auth": map[string]string{"chatgpt_account_id": "workspace"},
	})
	return "e30." + base64.RawURLEncoding.EncodeToString(body) + ".sig"
}

func writeCodexAuth(t *testing.T, path, token string) {
	t.Helper()
	wire, err := json.Marshal(map[string]any{"tokens": map[string]string{
		"access_token": token, "refresh_token": "refresh-first", "account_id": "workspace",
	}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, wire, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestResponsesAffinityAcrossRoutesAndModels(t *testing.T) {
	app := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, codexDone)
	}))
	defer app.Close()
	receipts := make(chan []byte, 5)
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		wire, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		receipts <- wire
		fmt.Fprint(w, codexDone)
	}))
	defer other.Close()
	req := provider.Request{ThreadID: "thread-a", Model: DefaultModel}
	first, err := New(Config{BaseURL: app.URL, APIKey: "original"}).Stream(t.Context(), req, nil)
	if err != nil {
		t.Fatal(err)
	}
	req.Messages = []schema.Message{{Role: schema.RoleAssistant, Blocks: first.Blocks, Native: first.Native}}
	routeReplay, err := New(Config{BaseURL: other.URL, APIKey: "original"}).Stream(t.Context(), req, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := string(<-receipts); strings.Contains(got, "private-reasoning") || !strings.Contains(got, "visible output") || routeReplay.Requests[0].Reset == "" {
		t.Fatalf("route replay was not scoped: %s", got)
	}

	client := New(Config{BaseURL: other.URL, APIKey: "original"})
	req.Messages = []schema.Message{{Role: schema.RoleAssistant, Blocks: routeReplay.Blocks, Native: routeReplay.Native}}
	for _, change := range []struct {
		thread, model, auth string
		wantNative          bool
	}{
		{req.ThreadID, req.Model, "", true},
		{"thread-b", req.Model, "", false},
		{req.ThreadID, "alternate-model", "", false},
		{req.ThreadID, req.Model, "revoked-scope", false},
	} {
		changed := req
		changed.ThreadID, changed.Model, changed.AuthorizationScope = change.thread, change.model, change.auth
		if _, err := client.Stream(t.Context(), changed, nil); err != nil {
			t.Fatal(err)
		}
		if got := string(<-receipts); strings.Contains(got, "private-reasoning") != change.wantNative || !strings.Contains(got, "visible output") {
			t.Fatalf("incorrect native replay for %+v: %s", change, got)
		}
	}
}

func TestAstraMaxReachesResponses(t *testing.T) {
	var requests atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		var body struct {
			Model     string `json:"model"`
			Reasoning struct {
				Effort string `json:"effort"`
			} `json:"reasoning"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Model != "gpt-6.3-astra" || body.Reasoning.Effort != "max" {
			t.Errorf("unexpected request: %+v, error: %v", body, err)
		}
		fmt.Fprint(w, codexDone)
	}))
	defer srv.Close()
	client := New(Config{BaseURL: srv.URL, APIKey: "test"})
	req := provider.Request{Model: "gpt-6.3-astra", ReasoningEffort: "max"}
	if _, err := client.Stream(t.Context(), req, nil); err != nil {
		t.Fatal(err)
	}
	req.ReasoningEffort = "persistent"
	if _, err := client.Stream(t.Context(), req, nil); err == nil || requests.Load() != 1 {
		t.Fatalf("persistent request reached the fixed-effort transport: calls=%d error=%v", requests.Load(), err)
	}
}

func TestCompactRejectsAWindowWithoutAnEncryptedCheckpoint(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"usage":{"input_tokens":30,"output_tokens":1},"output":[
			{"type":"message","role":"user","content":[{"type":"input_text","text":"retained input"}]},
			{"type":"compaction","encrypted_content":""}
		]}`)
	}))
	defer server.Close()
	client := New(Config{BaseURL: server.URL, HTTPClient: server.Client()})
	result, err := client.Compact(t.Context(), provider.CompactRequest{Model: DefaultModel})
	if err == nil || len(result.OpaqueItems) != 0 || len(result.OpaqueItem) != 0 ||
		len(result.Requests) != 1 || result.Requests[0].Usage.InputTokens != 30 {
		t.Fatalf("invalid remote compact response accepted or unmetered: %+v / %v", result, err)
	}
}
