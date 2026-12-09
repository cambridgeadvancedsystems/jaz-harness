package gemini

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestContinuationWireTokenAndUsage(t *testing.T) {
	for _, tt := range []struct {
		surface  APISurface
		tokenKey string
		first    string
		second   string
	}{
		{SurfaceGenerateContent, "continuationToken",
			`{"responseId":"first","continuationToken":"protected-token","candidates":[{"content":{"role":"model","parts":[{"text":"part"}]},"finishReason":"CONTINUATION"}],"usageMetadata":{"promptTokenCount":12,"cachedContentTokenCount":0,"candidatesTokenCount":3}}`,
			`{"responseId":"second","usageMetadata":{"promptTokenCount":15,"cachedContentTokenCount":12}}`},
		{SurfaceInteractions, "continuation_token",
			`{"event_type":"interaction.completed","interaction":{"id":"first","status":"requires_continuation","continuation_token":"protected-token","usage":{"total_input_tokens":12,"total_cached_tokens":0,"total_output_tokens":3}}}`,
			`{"event_type":"interaction.failed","interaction":{"id":"second","usage":{"total_input_tokens":15,"total_cached_tokens":12}}}`},
	} {
		t.Run(string(tt.surface), func(t *testing.T) {
			bodies := make(chan map[string]json.RawMessage, 3)
			bearers := make(chan string, 3)
			var calls atomic.Int64
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var sent map[string]json.RawMessage
				if err := json.NewDecoder(r.Body).Decode(&sent); err != nil {
					t.Error(err)
					w.WriteHeader(400)
					return
				}
				bodies <- sent
				bearers <- r.Header.Get("Authorization")
				msg := tt.first
				if calls.Add(1) > 1 {
					msg = tt.second
				}
				fmt.Fprintf(w, "data: %s\n\n", msg)
			}))
			defer srv.Close()
			credentials := VertexCredentials{AccessToken: "first-token", Principal: "principal-a"}
			client := New(Config{
				Mode: ModeVertex, Surface: tt.surface, Project: "project", BaseURL: srv.URL,
				VertexCredentials: func(context.Context) (VertexCredentials, error) { return credentials, nil },
				HTTPClient:        srv.Client(),
			})
			req := provider.Request{
				ThreadID: "thread", Model: DefaultModel,
				SystemPrompt: "fixed instructions", Tools: []schema.ToolDef{{Name: "tool"}},
				Messages: []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: "input"}}}},
			}
			first, err := client.Stream(t.Context(), req, nil)
			if err != nil || first.ContinuationToken == "" || first.Usage.InputTokens != 12 {
				t.Fatalf("first segment = %+v / %v", first, err)
			}
			req.Metadata = map[string]string{"continuation_token": first.ContinuationToken}
			req.ContinuationScope = first.Native.ReplayScope
			req.Diagnostics.Kind = "continuation"
			credentials = VertexCredentials{AccessToken: "other-token", Principal: "principal-b"}
			if _, err := client.Stream(t.Context(), req, nil); err == nil || calls.Load() != 1 {
				t.Fatal("continuation token reached a different authenticated scope")
			}
			credentials = VertexCredentials{AccessToken: "refreshed-token", Principal: "principal-a"}
			second, err := client.Stream(t.Context(), req, nil)
			if err == nil || second.Usage.InputTokens != 15 || second.Usage.CachedInputTokens != 12 ||
				len(second.Requests) != 1 || second.Requests[0].Outcome != "stream_error" ||
				second.Requests[0].Kind != "continuation" || second.Requests[0].Usage.Reported&schema.UsageOutput != 0 {
				t.Fatalf("failed segment lost partial usage: %+v / %v", second, err)
			}
			original, continued := <-bodies, <-bodies
			if a, b := <-bearers, <-bearers; a != "Bearer first-token" || b != "Bearer refreshed-token" {
				t.Fatalf("continuation request used unexpected Authorization headers: %q, %q", a, b)
			}
			if got := string(continued[tt.tokenKey]); got != `"protected-token"` {
				t.Fatalf("continuation token = %s", got)
			}
			delete(continued, tt.tokenKey)
			if !reflect.DeepEqual(original, continued) || !reflect.DeepEqual(first.Requests[0].Prefix, second.Requests[0].Prefix) {
				t.Fatalf("continuation rewrote the prefix:\n%v\n%v", original, continued)
			}
		})
	}
}

func TestGeminiMissingIDsAndNativePartOrder(t *testing.T) {
	generate := `{"responseId":"r","candidates":[{"content":{"role":"model","parts":[
		{"text":"thought ","thought":true},
		{"thought":true,"thoughtSignature":"thought-signature"},
		{"functionCall":{"name":"same","args":{}},"thoughtSignature":"first-call"},
		{"functionCall":{"name":"same","args":{}}},
		{"inlineData":{"mimeType":"image/png","data":"aW1hZ2U="}},
		{"toolCall":{"id":"call-hosted","toolType":"google_search"}},
		{"toolResponse":{"id":"call-hosted","toolType":"google_search"}},
		{"text":"tail"},
		{"thoughtSignature":"tail-signature"}]},"finishReason":"STOP"}]}`
	generate = strings.Join(strings.Fields(generate), " ")
	interaction := `{"event_type":"interaction.completed","interaction":{"id":"r","status":"completed","steps":[{"type":"thought","signature":"thought-signature"},{"type":"function_call","name":"same","arguments":{}},{"type":"function_call","name":"same","arguments":{}},{"type":"model_output","content":[{"type":"image","mime_type":"image/png","data":"aW1hZ2U="}]},{"type":"google_search_call","id":"call-hosted"},{"type":"google_search_result","id":"call-hosted"},{"type":"model_output","content":[{"type":"text","text":"tail"}]}]}}`
	for _, tt := range []struct {
		name, wire string
		parse      func(io.Reader, string, string, string, provider.StreamCallback) (provider.Response, error)
	}{
		{"generate", generate, parseGeminiSSE}, {"interactions", interaction, parseInteractionsSSE},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var prior []string
			for range 2 {
				out, err := tt.parse(strings.NewReader("data: "+tt.wire+"\n\n"), "vertex", DefaultModel, "request", nil)
				if err != nil {
					t.Fatal(err)
				}
				if len(out.Blocks) != 7 || out.Blocks[0].Type != schema.BlockThinking ||
					out.Blocks[3].Type != schema.BlockImage || out.Blocks[4].Type != schema.BlockHostedToolCall ||
					out.Blocks[5].Type != schema.BlockHostedToolResult || out.Blocks[6].Text != "tail" {
					t.Fatalf("native parts projected out of order: %+v", out.Blocks)
				}
				ids := []string{out.Blocks[1].CallID, out.Blocks[2].CallID}
				raw, _ := json.Marshal(out.Native.RawItems)
				if ids[0] == "" || ids[0] == ids[1] || !bytes.Contains(raw, []byte(ids[0])) || !bytes.Contains(raw, []byte(ids[1])) ||
					(prior != nil && !slices.Equal(ids, prior)) {
					t.Fatalf("unstable native call IDs: %q / %s", ids, raw)
				}
				if tt.name == "generate" && (!bytes.Contains(raw, []byte(`"text":"tail","thoughtSignature":"tail-signature"`)) ||
					bytes.Contains(raw, []byte(`"text":""`))) {
					t.Fatalf("trailing signature lost its native part: %s", raw)
				}
				prior = ids
			}
		})
	}
}

func TestGenerateContentKeepsDistinctSignedTextParts(t *testing.T) {
	first := `{"candidates":[{"content":{"parts":[{"text":"first ","thought":true}]}}]}`
	second := `{"candidates":[{"content":{"parts":[{"text":"thought","thought":true,"thoughtSignature":"one"}]}}]}`
	third := `{"candidates":[{"content":{"parts":[{"text":"next thought","thought":true,"thoughtSignature":"two"},{"text":"answer","partMetadata":{"origin":"replay"}},{"thoughtSignature":"three"}]},"finishReason":"STOP"}]}`
	wire := "data: " + first + "\n\ndata: " + second + "\n\ndata: " + third + "\n\n"
	out, err := parseGeminiSSE(strings.NewReader(wire), "vertex", DefaultModel, "request", nil)
	if err != nil || len(out.Native.RawItems) != 1 {
		t.Fatalf("native stream: %+v / %v", out, err)
	}
	var model struct {
		Parts []json.RawMessage `json:"parts"`
	}
	if err := json.Unmarshal(out.Native.RawItems[0], &model); err != nil {
		t.Fatal(err)
	}
	if len(out.Blocks) != 3 || out.Blocks[2].ThoughtSignBlob != "three" ||
		len(model.Parts) != 3 || !bytes.Contains(model.Parts[0], []byte(`"text":"first thought"`)) ||
		!bytes.Contains(model.Parts[0], []byte(`"thoughtSignature":"one"`)) ||
		!bytes.Contains(model.Parts[1], []byte(`"thoughtSignature":"two"`)) ||
		!bytes.Contains(model.Parts[2], []byte(`"partMetadata":{"origin":"replay"}`)) ||
		!bytes.Contains(model.Parts[2], []byte(`"thoughtSignature":"three"`)) {
		t.Fatalf("signed parts collapsed or lost native fields: %s", model.Parts)
	}
}
