package harness_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/compact"
	"github.com/cambridgeadvancedsystems/jaz-harness/harness"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/provider/gemini"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
	"github.com/cambridgeadvancedsystems/jaz-harness/store"
	"github.com/cambridgeadvancedsystems/jaz-harness/tools"
)

const signedCall = `{"functionCall":{"name":"read","args":{},"id":"call-1"},"thoughtSignature":"signed-call"}`
const signedReply = `{"text":"Done","thoughtSignature":"signed-reply"}`

func TestVertexReplayAfterCancelledModelStep(t *testing.T) {
	wire := &vertexReplay{
		replies: []string{
			vertexChunk(signedCall, "STOP"),
			vertexChunk(`{"text":"Visible but not committed"}`, ""),
			// Fail this restarted activity after it persists the steer. The next
			// two fresh epochs must replay it as separate input without reusing a worker.
			"",
			vertexChunk(signedReply, "STOP"),
			vertexChunk(signedReply, "STOP"),
		},
	}
	st := store.NewMemoryStore()
	toolInvocations := 0
	reg := tools.NewRegistry(nil, nil)
	reg.Register(schema.ToolDef{Name: "read", AlwaysLoad: true}, func(context.Context, json.RawMessage) (string, error) {
		toolInvocations++
		return "durable tool output", nil
	})
	newEngine := func() *harness.Engine {
		return newVertexReplayEngine(st, wire, reg, harness.Config{EnableNativeCache: true})
	}
	e := newEngine()
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex", Model: gemini.DefaultModel})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	interrupted, err := e.RunTurn(ctx, harness.TurnRequest{
		ThreadID: th.ID,
		Prompt:   "Start",
		Heartbeat: func(detail string) {
			if detail == "stream:"+string(provider.DeltaText) {
				cancel()
			}
		},
	})
	if !errors.Is(err, context.Canceled) || interrupted.AssistantText != "Visible but not committed" {
		t.Fatalf("cancelled step = %+v, %v", interrupted, err)
	}

	e = newEngine()
	_, err = e.RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Steer after cancellation"})
	var apiErr *provider.APIError
	if !errors.As(err, &apiErr) || !strings.Contains(apiErr.Body, "injected failure") {
		t.Fatalf("steered request should reach the injected failure, got %v", err)
	}
	for _, prompt := range []string{"Retry one", "Retry two"} {
		result, err := newEngine().RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: prompt})
		if err != nil || result.Status != "completed" {
			t.Fatalf("%s: %+v, %v", prompt, result, err)
		}
	}
	if toolInvocations != 1 || len(wire.requests) != 5 {
		t.Fatalf("tool invocations = %d, request count = %d", toolInvocations, len(wire.requests))
	}
	assertVertexPrefix(t, wire.requests[1], wire.requests[2])
	assertVertexPrefix(t, wire.requests[2], wire.requests[3])
	assertVertexPrefix(t, wire.requests[3], wire.requests[4])
	history := wire.requests[4]
	if !bytes.Contains(history[1], []byte(`"thoughtSignature":"signed-call"`)) ||
		!bytes.Contains(history[2], []byte(`"result":"durable tool output"`)) ||
		!bytes.Contains(history[3], []byte(`"text":"Steer after cancellation"`)) {
		t.Fatalf("last fresh epoch dropped the signature, result or steer: %s", history)
	}
	for _, content := range history {
		if bytes.Contains(content, []byte("Visible but not committed")) {
			t.Fatalf("cancelled model delta was replayed: %s", content)
		}
	}
}

func TestVertexSteerAtToolBoundary(t *testing.T) {
	wire := &vertexReplay{replies: []string{
		vertexChunk(signedCall, "STOP"),
		vertexChunk(signedReply, "STOP"),
	}}
	e := newVertexReplayEngine(store.NewMemoryStore(), wire, nil, harness.Config{})
	th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex"})
	if err != nil {
		t.Fatal(err)
	}
	result, err := e.RunTurn(t.Context(), harness.TurnRequest{
		ThreadID: th.ID,
		Prompt:   "Start",
		ShouldYield: func() bool {
			if err := e.Steer(th.ID, "Steered after results"); err != nil {
				t.Fatal(err)
			}
			return true
		},
	})
	if err != nil || result.Status != "completed" {
		t.Fatalf("steered tool round = %+v, %v", result, err)
	}
	contents := wire.requests[1]
	if len(contents) != 4 || !bytes.Contains(contents[2], []byte(`"id":"call-1"`)) ||
		string(contents[3]) != `{"role":"user","parts":[{"text":"Steered after results"}]}` {
		t.Fatalf("steered tool round contents = %s", contents)
	}
}

func TestVertexColdResumeAndCompaction(t *testing.T) {
	for _, phase := range []string{"after durable results", "after interrupted call", "after partial results", "after trailing signed text", "after compaction"} {
		t.Run(phase, func(t *testing.T) {
			wire := &vertexReplay{}
			st := store.NewMemoryStore()
			newEngine := func() *harness.Engine {
				return newVertexReplayEngine(st, wire, nil, harness.Config{
					EnableNativeCache: true,
					CompactionConfig:  compact.Config{TailMessages: 1},
				})
			}

			e := newEngine()
			th, err := e.CreateThread(t.Context(), schema.Thread{Provider: "vertex", TurnEpoch: 3})
			if err != nil {
				t.Fatal(err)
			}
			var checkpoint *harness.TurnContinuation
			_, err = e.RunTurn(t.Context(), harness.TurnRequest{
				ThreadID: th.ID, Prompt: "Original user input",
				Checkpoint: func(_ context.Context, cp harness.TurnContinuation) error {
					checkpoint = &cp
					return context.Canceled
				},
			})
			if err == nil || checkpoint == nil {
				t.Fatal("expected interruption before sampling")
			}
			th.TurnEpoch = 4
			appendMessage := func(role schema.Role, blocks []schema.ContentBlock, nativePart string) {
				t.Helper()
				msg := schema.Message{TurnEpoch: 4, Role: role, Blocks: blocks}
				if nativePart != "" {
					seed := &vertexReplay{replies: []string{vertexChunk(nativePart, "STOP")}}
					resp, err := newVertexReplayClient(seed).Stream(t.Context(), provider.Request{
						ThreadID: th.ID, Model: th.Model, Messages: []schema.Message{{
							Role: schema.RoleUser, Blocks: []schema.ContentBlock{modelText("seed")},
						}},
					}, nil)
					if err != nil {
						t.Fatal(err)
					}
					msg.Native = resp.Native
				}
				if _, err := e.Store().AppendMessage(t.Context(), th.ID, msg); err != nil {
					t.Fatal(err)
				}
			}

			wantTail := "Please continue."
			wantNative := signedReply
			if phase == "after trailing signed text" {
				appendMessage(schema.RoleAssistant, []schema.ContentBlock{modelText("Done")}, signedReply)
			} else {
				wantNative = signedCall
				calls := []schema.ContentBlock{modelTool("call-1", "read", "{}")}
				if phase == "after partial results" {
					calls = append(calls, modelTool("call-2", "read", "{}"))
					wantNative += `,{"functionCall":{"name":"read","args":{},"id":"call-2"}}`
				}
				appendMessage(schema.RoleAssistant, calls, wantNative)
				wantTail = "Interrupted before a durable result was saved."
				switch phase {
				case "after partial results":
					appendMessage(schema.RoleTool, []schema.ContentBlock{
						{Type: schema.BlockToolResult, CallID: "call-2", Name: "read", Output: "Second result saved"},
					}, "")
				case "after durable results", "after compaction":
					wantTail = "Saved tool result"
					appendMessage(schema.RoleTool, []schema.ContentBlock{
						{Type: schema.BlockToolResult, CallID: "call-1", Name: "read", Output: wantTail},
					}, "")
				}
			}
			if phase == "after compaction" {
				appendMessage(schema.RoleUser, []schema.ContentBlock{modelText("Steer retained after checkpoint")}, "")
				wire.replies = append(wire.replies, vertexChunk(`{"text":"Summary of the old context"}`, "STOP"))
				checkpoint, didCompact, err := e.CompactThread(t.Context(), th.ID)
				if err != nil || !didCompact || checkpoint.ReplacesUpToSeq != 3 {
					t.Fatalf("compaction = %+v, %v, %v", checkpoint, didCompact, err)
				}
				summaryRequest := wire.requests[0]
				if len(summaryRequest) != 4 || !bytes.Contains(summaryRequest[1], []byte(`"thoughtSignature":"signed-call"`)) ||
					!bytes.Contains(summaryRequest[2], []byte(wantTail)) ||
					!bytes.Contains(summaryRequest[3], []byte("Summarize the conversation")) {
					t.Fatalf("compaction request = %s", summaryRequest)
				}
				wantTail = "Steer retained after checkpoint"
				wantNative = ""
			}
			wire.replies = append(wire.replies, vertexChunk(`{"text":"Resumed"}`, "STOP"))
			e = newEngine()
			result, err := e.RunTurn(t.Context(), harness.TurnRequest{
				ThreadID: th.ID,
				Resume:   checkpoint,
			})
			if err != nil || result.AssistantText != "Resumed" || result.TurnEpoch != th.TurnEpoch {
				t.Fatalf("cold resume = %+v, %v", result, err)
			}
			last := wire.requests[len(wire.requests)-1]
			if !bytes.Contains(last[len(last)-1], []byte(wantTail)) {
				t.Fatalf("last content = %s, want %q", last[len(last)-1], wantTail)
			}
			if wantNative != "" && !bytes.Contains(last[1], []byte(`"thoughtSignature":"signed-`)) {
				t.Fatalf("cold resume lost native signature: %s", last[1])
			}
			if phase == "after partial results" {
				results := last[len(last)-1]
				first := bytes.Index(results, []byte(`"id":"call-1"`))
				second := bytes.Index(results, []byte(`"id":"call-2"`))
				if first < 0 || second <= first || !bytes.Contains(results, []byte("Second result saved")) {
					t.Fatalf("recovered tool batch is out of order: %s", results)
				}
			}
			if phase == "after compaction" && (len(last) != 2 || !bytes.Contains(last[0], []byte("Summary of the old context"))) {
				t.Fatalf("resume did not use the durable checkpoint: %s", last)
			}
			if phase == "after trailing signed text" {
				wire.replies = append(wire.replies, vertexChunk(signedReply, "STOP"))
				followup, err := newEngine().RunTurn(t.Context(), harness.TurnRequest{ThreadID: th.ID, Prompt: "Follow up"})
				if err != nil || followup.Status != "completed" {
					t.Fatalf("follow-up after recovery = %+v, %v", followup, err)
				}
				assertVertexPrefix(t, last, wire.requests[len(wire.requests)-1])
			}
		})
	}
}

type vertexReplay struct {
	replies  []string
	requests [][]json.RawMessage
}

func (v *vertexReplay) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	var payload struct {
		Contents []json.RawMessage
	}
	if err := json.NewDecoder(req.Body).Decode(&payload); err != nil {
		return nil, err
	}
	index := len(v.requests)
	v.requests = append(v.requests, payload.Contents)
	if index >= len(v.replies) {
		return nil, fmt.Errorf("unexpected model request %d", index+1)
	}
	for i, raw := range payload.Contents {
		var content struct {
			Role  string
			Parts []struct {
				FunctionResponse json.RawMessage
			}
		}
		if err := json.Unmarshal(raw, &content); err != nil {
			return nil, err
		}
		results := 0
		for _, part := range content.Parts {
			if part.FunctionResponse != nil {
				results++
			}
		}
		if (i == len(payload.Contents)-1 && (content.Role != "user" || len(content.Parts) == 0)) ||
			(results > 0 && (content.Role != "user" || results != len(content.Parts))) {
			return vertexHTTPResponse(400, `{"error":{"message":"Requests ending with a model turn are not supported.","status":"INVALID_ARGUMENT"}}`), nil
		}
	}
	if v.replies[index] == "" {
		return vertexHTTPResponse(400, `{"error":{"message":"injected failure"}}`), nil
	}
	return vertexHTTPResponse(200, v.replies[index]), nil
}

func vertexHTTPResponse(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Body: io.NopCloser(strings.NewReader(body))}
}

func vertexChunk(part, stop string) string {
	return fmt.Sprintf("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[%s]},\"finishReason\":%q}]}\n\n", part, stop)
}

func newVertexReplayEngine(st store.Store, wire *vertexReplay, registry *tools.Registry, cfg harness.Config) *harness.Engine {
	p := newVertexReplayClient(wire)
	providers := provider.NewRegistry()
	providers.Register(p.ID(), p)
	return harness.New(cfg, st, providers, registry, nil, nil)
}

func newVertexReplayClient(wire *vertexReplay) *gemini.Client {
	return gemini.New(gemini.Config{
		Mode:       gemini.ModeVertex,
		RelayMode:  true,
		BaseURL:    "https://vertex.test",
		HTTPClient: &http.Client{Transport: wire},
	})
}

func assertVertexPrefix(t *testing.T, before, after []json.RawMessage) {
	t.Helper()
	if len(after) <= len(before) || !slices.EqualFunc(before, after[:len(before)], func(a, b json.RawMessage) bool {
		return bytes.Equal(a, b)
	}) {
		t.Fatalf("retry rewrote the existing prefix\nbefore %s\nafter  %s", before, after)
	}
}
