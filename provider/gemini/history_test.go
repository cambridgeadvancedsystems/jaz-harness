package gemini

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestGenerateContentReplay(t *testing.T) {
	const signed = `{"role":"model","parts":[{"thought":true,"text":"Read both","thoughtSignature":"thought"},{"functionCall":{"id":"first","name":"read","args":{}},"thoughtSignature":"call"},{"functionCall":{"id":"second","name":"read","args":{}}}]}`
	const first = `{"functionResponse":{"id":"first","name":"read","response":{"is_error":false,"result":"one"}}}`
	const second = `{"functionResponse":{"id":"second","name":"read","response":{"is_error":false,"result":"two"}}}`
	const start = `{"role":"user","parts":[{"text":"Start"}]}`
	const results = `{"role":"user","parts":[` + first + `,` + second + `]}`
	const steer = `{"role":"user","parts":[{"text":"Focus on tests"}]}`
	const nudge = `{"role":"user","parts":[{"text":"Please continue."}]}`
	const model = `{"role":"model","parts":[{"text":"Part one","thoughtSignature":"text-sig"}]}`
	user := func(s string) schema.Message {
		return schema.Message{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: s}}}
	}
	native := func(role schema.Role, items ...string) schema.Message {
		env := &schema.NativeEnvelope{WireFormat: WireFormat}
		for _, item := range items {
			env.RawItems = append(env.RawItems, json.RawMessage(item))
		}
		return schema.Message{Role: role, Native: env}
	}
	result := func(id, output string) schema.ContentBlock {
		return schema.ContentBlock{Type: schema.BlockToolResult, CallID: id, Name: "read", Output: output}
	}
	for _, tt := range []struct {
		name string
		tail []schema.Message
		want []string
	}{
		{
			name: "tool batch followed by a steer",
			tail: []schema.Message{
				native(schema.RoleAssistant, signed),
				{Role: schema.RoleTool, Blocks: []schema.ContentBlock{result("first", "one")}},
				{Role: schema.RoleTool, Blocks: []schema.ContentBlock{result("second", "two")}},
				user("Focus on tests"),
			},
			want: []string{signed, results, steer},
		},
		{
			name: "tool results and pending input in one canonical message",
			tail: []schema.Message{
				native(schema.RoleAssistant, signed),
				{Role: schema.RoleUser, Blocks: []schema.ContentBlock{
					result("first", "one"), result("second", "two"), {Type: schema.BlockText, Text: "Focus on tests"},
				}},
			},
			want: []string{signed, results, steer},
		},
		{
			name: "legacy mixed native input and tool results",
			tail: []schema.Message{
				native(schema.RoleAssistant, signed),
				native(schema.RoleUser, `{"role":"user","parts":[`+first+`,`+second+`,{"text":"Focus on tests"}]}`),
			},
			want: []string{signed, results, steer},
		},
		{
			name: "intact native results preserve their wire representation",
			tail: []schema.Message{
				native(schema.RoleAssistant, signed),
				native(schema.RoleTool, `{"parts":[`+first+`,`+second+`],"role":"user"}`),
				user("Focus on tests"),
			},
			want: []string{signed, `{"parts":[` + first + `,` + second + `],"role":"user"}`, steer},
		},
		{
			name: "image input after tool results",
			tail: []schema.Message{
				native(schema.RoleAssistant, signed),
				{Role: schema.RoleTool, Blocks: []schema.ContentBlock{result("first", "one"), result("second", "two")}},
				{Role: schema.RoleUser, Blocks: []schema.ContentBlock{
					{Type: schema.BlockImage, Image: &schema.ImageSource{MediaType: "image/png", Base64: "aW1hZ2U="}},
				}},
			},
			want: []string{signed, results, `{"role":"user","parts":[{"inlineData":{"data":"aW1hZ2U=","mimeType":"image/png"}}]}`},
		},
		{
			name: "cold resume ending with tool results",
			tail: []schema.Message{
				native(schema.RoleAssistant, signed),
				{Role: schema.RoleTool, Blocks: []schema.ContentBlock{result("first", "one"), result("second", "two")}},
			},
			want: []string{signed, results},
		},
		{
			name: "native model turn before unusable input",
			tail: []schema.Message{
				native(schema.RoleUser, model),
				native(schema.RoleUser, `{"role":"user","parts":[{"text":""}]}`, `{"role":"user","parts":[]}`),
				user("  "),
				{Role: schema.RoleUser, Blocks: []schema.ContentBlock{{Type: schema.BlockImage, Image: &schema.ImageSource{Path: "local-only.png"}}}},
			},
			want: []string{model, nudge},
		},
		{
			name: "canonical trailing model",
			tail: []schema.Message{{Role: schema.RoleAssistant, Blocks: []schema.ContentBlock{
				{Type: schema.BlockText, Text: "Part one", ThoughtSignBlob: "text-sig"},
			}}},
			want: []string{`{"role":"model","parts":[{"text":"Part one","thoughtSignature":"text-sig"}]}`, nudge},
		},
		{
			name: "native model shards followed by real input",
			tail: []schema.Message{
				native(schema.RoleAssistant,
					`{"role":"model","parts":[{"toolCall":{"id":"search","toolType":"google_search"},"thoughtSignature":"hosted"},{"toolResponse":{"id":"search","toolType":"google_search"}}]}`,
					model,
				),
				user("Focus on tests"),
			},
			want: []string{
				`{"role":"model","parts":[{"toolCall":{"id":"search","toolType":"google_search"},"thoughtSignature":"hosted"},{"toolResponse":{"id":"search","toolType":"google_search"}}]}`,
				model, steer,
			},
		},
		{
			name: "interrupted first response followed by user input",
			tail: []schema.Message{user("Focus on tests")},
			want: []string{steer},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			messages := append([]schema.Message{user("Start")}, tt.tail...)
			before, err := json.Marshal(messages)
			if err != nil {
				t.Fatal(err)
			}
			body, err := New(Config{}).buildRequestBody(provider.Request{Model: DefaultModel, Messages: messages})
			if err != nil {
				t.Fatal(err)
			}
			var req struct {
				Contents json.RawMessage
			}
			if err := json.Unmarshal(body, &req); err != nil {
				t.Fatal(err)
			}
			expected := append([]string{start}, tt.want...)
			if want := "[" + strings.Join(expected, ",") + "]"; string(req.Contents) != want {
				t.Fatalf("contents = %s\nwant         %s", req.Contents, want)
			}
			after, err := json.Marshal(messages)
			if err != nil {
				t.Fatal(err)
			}
			if string(before) != string(after) {
				t.Fatalf("request encoding mutated history\nbefore %s\nafter  %s", before, after)
			}
		})
	}
}
