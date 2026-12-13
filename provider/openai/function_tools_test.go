package openai

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestResponsesPreserveOptionalFunctionArguments(t *testing.T) {
	for _, id := range []string{"openai", "codex_oauth", "azure_openai"} {
		t.Run(id, func(t *testing.T) {
			client := New(Config{ProviderID: id})
			body, err := client.buildRequestBody(provider.Request{
				Model: DefaultModel,
				Tools: []schema.ToolDef{{Name: "update", InputSchema: json.RawMessage(
					`{"type":"object","properties":{"id":{"type":"integer"},"note":{"type":"string"}},"required":["id"]}`)}},
				HostedTools: []schema.HostedTool{{Type: "web_search"}},
			}, true)
			if err != nil {
				t.Fatal(err)
			}
			var request struct {
				Tools []struct {
					Type       string
					Strict     *bool
					Parameters struct{ Required []string }
				}
			}
			if err := json.Unmarshal(body, &request); err != nil {
				t.Fatal(err)
			}
			if len(request.Tools) != 2 {
				t.Fatalf("unexpected tools: %+v", request.Tools)
			}
			fn, hosted := request.Tools[0], request.Tools[1]
			if fn.Type != "function" || fn.Strict == nil || *fn.Strict || !slices.Equal(fn.Parameters.Required, []string{"id"}) {
				t.Fatalf("optional argument may be forced by Responses: %+v", fn)
			}
			if hosted.Type != "web_search" || hosted.Strict != nil {
				t.Fatalf("unexpected hosted tool: %+v", hosted)
			}
		})
	}
}
