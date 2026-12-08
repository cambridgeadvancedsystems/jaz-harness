package gemini

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestGeminiToolSchemaWirePayload(t *testing.T) {
	const input = `{
		"$schema":"https://json-schema.org/draft/2020-12/schema",
		"allOf":[
			{"type":"object","properties":{
				"filters":{"$ref":"#/$defs/Filters"},
				"limit":{"oneOf":[{"type":"integer"},{"const":"all"}]}
			}},
			{"required":["filters","removed"],"additionalProperties":false}
		],
		"$defs":{"Filters":{"type":["null","array"],"items":{
			"type":"object","properties":{"status":{"enum":["active","pending"]}},
			"required":["status","missing"]
		}}}
	}`
	const vertexParameters = `{"type":"OBJECT","required":["filters"],"properties":{
		"filters":{"type":"ARRAY","nullable":true,"items":{
			"type":"OBJECT","required":["status"],"properties":{"status":{"type":"STRING","enum":["active","pending"]}}
		}},
		"limit":{"anyOf":[{"type":"INTEGER"},{"type":"STRING","enum":["all"]}]}
	}}`
	const interactionsParameters = `{"type":"object","required":["filters"],"properties":{
		"filters":{"type":"array","nullable":true,"items":{
			"type":"object","required":["status"],"properties":{"status":{"type":"string","enum":["active","pending"]}}
		}},
		"limit":{"anyOf":[{"type":"integer"},{"type":"string","enum":["all"]}]}
	}}`
	tests := []struct {
		name      string
		mode      Mode
		surface   APISurface
		path      string
		wantTools string
	}{
		{
			name:    "Vertex GenerateContent",
			mode:    ModeVertex,
			surface: SurfaceGenerateContent,
			path:    "/v1beta1/projects/test-project/locations/global/publishers/google/models/" + DefaultModel + ":streamGenerateContent",
			wantTools: `[{"functionDeclarations":[
				{"name":"lookup","description":"Look up records","parameters":` + vertexParameters + `},
				{"name":"ping"},{"name":"invalid"}
			]},{"googleSearch":{}}]`,
		},
		{
			name:    "AI Studio GenerateContent",
			mode:    ModeAIStudio,
			surface: SurfaceGenerateContent,
			path:    "/v1beta/models/" + DefaultModel + ":streamGenerateContent",
			wantTools: `[{"functionDeclarations":[
				{"name":"lookup","description":"Look up records","parameters":` + vertexParameters + `},
				{"name":"ping"},{"name":"invalid"}
			]},{"googleSearch":{}}]`,
		},
		{
			name:    "Vertex Interactions",
			mode:    ModeVertex,
			surface: SurfaceInteractions,
			path:    "/v1beta1/projects/test-project/locations/global/interactions",
			wantTools: `[
				{"type":"google_search"},
				{"type":"function","name":"passthrough","parameters":` + interactionsParameters + `},
				{"type":"function","name":"lookup","description":"Look up records","parameters":` + interactionsParameters + `},
				{"type":"function","name":"ping"},{"type":"function","name":"invalid"}
			]`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			type payload struct {
				Tools json.RawMessage `json:"tools"`
			}
			requests := make(chan payload, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != tt.path {
					t.Errorf("request path = %q, want %q", r.URL.Path, tt.path)
				}
				var body payload
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode request: %v", err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				requests <- body
				w.Header().Set("Content-Type", "text/event-stream")
				if tt.surface == SurfaceInteractions {
					_, _ = io.WriteString(w, "data: {\"event_type\":\"interaction.completed\"}\n\n")
				} else {
					_, _ = io.WriteString(w, "data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\n")
				}
			}))
			defer server.Close()

			c := New(Config{
				Mode:        tt.mode,
				Surface:     tt.surface,
				BaseURL:     server.URL,
				Project:     "test-project",
				HTTPClient:  server.Client(),
				TokenSource: func(context.Context) (string, error) { return "test-token", nil },
			})
			hosted := []schema.HostedTool{{Type: "google_search"}}
			if tt.surface == SurfaceInteractions {
				hosted = append(hosted, schema.HostedTool{Type: "function", Config: map[string]any{
					"name": "passthrough", "parameters": json.RawMessage(input),
				}})
			} else {
				hosted = append(hosted, schema.HostedTool{Type: "functionDeclarations", Config: map[string]any{
					"name": "invalid_declaration_shape", "parameters": json.RawMessage(input),
				}})
			}
			_, err := c.Stream(t.Context(), provider.Request{
				Model: DefaultModel,
				Tools: []schema.ToolDef{
					{Name: "lookup", Description: "Look up records", InputSchema: json.RawMessage(input)},
					{Name: "ping"},
					{Name: "invalid", InputSchema: json.RawMessage(`[]`)},
				},
				HostedTools: hosted,
				Messages: []schema.Message{{Role: schema.RoleUser, Blocks: []schema.ContentBlock{
					{Type: schema.BlockText, Text: "Find records."},
				}}},
			}, nil)
			if err != nil {
				t.Fatal(err)
			}
			select {
			case body := <-requests:
				assertGeminiSchemaJSON(t, body.Tools, tt.wantTools)
			default:
				t.Fatal("no request received")
			}
		})
	}
}
