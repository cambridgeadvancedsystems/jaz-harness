package factory_test

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/factory"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestBedrockRelayGrantRotationDoesNotChangeOwner(t *testing.T) {
	frames := makeBedrockEventFrame(t, `{"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"opaque-value"}}`)
	frames = append(frames, makeBedrockEventFrame(t, `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"public answer"}}`)...)
	frames = append(frames, makeBedrockEventFrame(t, `{"type":"message_delta","delta":{"stop_reason":"end_turn"}}`)...)
	wires := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Jaz-LLM-Token") == "" || r.Header.Get("Authorization") != "" {
			t.Error("relay worker must send only the grant")
		}
		raw, _ := io.ReadAll(r.Body)
		wires <- string(raw)
		_, _ = w.Write(frames)
	}))
	defer srv.Close()
	run := func(grant, actor, credential string, history []schema.Message) provider.Response {
		t.Helper()
		p, err := factory.New(factory.ProfileConfig{
			Provider: "bedrock_anthropic", RelayMode: true, BaseURL: srv.URL, ExtraHeaders: map[string]string{"X-Jaz-LLM-Token": grant},
		})
		if err != nil {
			t.Fatal(err)
		}
		response, err := p.Stream(t.Context(), provider.Request{Model: "claude-opus-5-5", ThreadID: "thread", Messages: history, AuthorizationScope: actor, CredentialScope: credential}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return response
	}
	first := run("initial", "a", "generation-1", nil)
	<-wires
	history := []schema.Message{{Role: schema.RoleAssistant, Blocks: first.Blocks, Native: first.Native}}
	for _, tc := range []struct {
		actor, credential string
		native            bool
	}{{"a", "generation-1", true}, {"b", "generation-1", false}, {"a", "generation-2", false}} {
		next := run("renewed", tc.actor, tc.credential, history)
		body := <-wires
		if !strings.Contains(body, "public answer") || strings.Contains(body, "opaque-value") != tc.native ||
			(first.Native.ReplayScope == next.Native.ReplayScope) != tc.native {
			t.Fatalf("incorrect replay scope %v: %s", tc, body)
		}
	}
}

func TestBedrockChatRelayOnlySendsGrant(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Jaz-LLM-Token") == "" || r.Header.Get("Authorization") != "" {
			t.Error("unexpected Bedrock relay authentication")
		}
		io.WriteString(w, "data: "+`{"id":"chat","choices":[{"delta":{"content":"answer"}}]}`+"\n\ndata: [DONE]\n\n")
	}))
	defer server.Close()
	var owner string
	for _, grant := range []string{"initial", "renewed"} {
		p, err := factory.New(factory.ProfileConfig{
			Provider: "bedrock_openai", RelayMode: true, BaseURL: server.URL, APIKey: grant,
			ExtraHeaders: map[string]string{"X-Jaz-LLM-Token": grant},
		})
		if err != nil {
			t.Fatal(err)
		}
		resp, err := p.Stream(t.Context(), provider.Request{Model: "openai.gpt-oss-120b", ThreadID: "thread", CredentialScope: "generation"}, nil)
		if err != nil || resp.Native == nil || resp.Native.ReplayScope == "" {
			t.Fatalf("missing Bedrock replay scope: %v", err)
		}
		if owner != "" && owner != resp.Native.ReplayScope {
			t.Fatal("renewal changed Bedrock account identity")
		}
		owner = resp.Native.ReplayScope
	}
}
