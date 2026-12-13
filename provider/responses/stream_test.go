package responses

import (
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func TestParseSSERequiresATerminalResponse(t *testing.T) {
	const tool = "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"name\":\"edit_file\",\"call_id\":\"call_1\",\"arguments\":\"{}\"}}\n\n"
	dialect := Dialect{ProviderID: "openai"}
	if _, err := ParseSSE(strings.NewReader(tool), dialect, "", nil); err == nil {
		t.Fatal("EOF after an output item was accepted as a complete response")
	}
	resp, err := ParseSSE(strings.NewReader(tool+"data: {\"type\":\"response.incomplete\"}\n\n"), dialect, "", nil)
	if err != nil || !provider.IsTruncatedStopReason(resp.StopReason) {
		t.Fatalf("incomplete response = %+v, %v", resp, err)
	}
}

func TestTerminalOutputIsAuthoritativeAndMissingIDsAreStable(t *testing.T) {
	const prefix = `data: {"type":"response.created","response":{"id":"response","usage":{"input_tokens":19,"input_tokens_details":{"cached_tokens":0}}}}

data: {"type":"response.output_item.done","output_index":2,"item":{"type":"message","id":"answer","content":[{"type":"output_text","text":"stream draft"}]}}

data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"first","name":"a","arguments":"{}"}}

data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"first","name":"a","arguments":"{}"}}

data: {"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"second","name":"b","arguments":"{}"}}

`
	tests := []struct{ name, terminal, wantText string }{
		{"terminal", `{"type":"response.completed","response":{"usage":{"output_tokens":3},"output":[{"type":"function_call","id":"first","name":"a","arguments":"{}"},{"type":"function_call","id":"second","name":"b","arguments":"{}"},{"type":"message","id":"answer","content":[{"type":"output_text","text":"authoritative"}]}]}}`, "authoritative"},
		{"indexed fallback", `{"type":"response.completed","response":{"usage":{"output_tokens":3}}}`, "stream draft"},
		{"completed with empty output", `{"type":"response.completed","response":{"usage":{"output_tokens":3},"output":[]}}`, "stream draft"},
		{"incomplete with empty output", `{"type":"response.incomplete","response":{"usage":{"output_tokens":3},"output":[]}}`, "stream draft"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var ids []string
			for range 2 {
				out, err := ParseSSE(strings.NewReader(prefix+"data: "+tt.terminal+"\n\n"), Dialect{ProviderID: "openai"}, "model", nil)
				if err != nil || len(out.Blocks) != 3 || len(out.Native.RawItems) != 3 {
					t.Fatalf("unexpected output: %+v / %v", out, err)
				}
				if out.Blocks[0].Name != "a" || out.Blocks[1].Name != "b" || out.Blocks[2].Text != tt.wantText {
					t.Fatalf("misordered output: %+v", out.Blocks)
				}
				if out.Usage.InputTokens != 19 || out.Usage.OutputTokens != 3 || out.Usage.Reported&schema.UsageCacheRead == 0 {
					t.Fatalf("lost partial usage: %+v", out.Usage)
				}
				for i := range 2 {
					id := out.Blocks[i].CallID
					if id == "" || !strings.Contains(string(out.Native.RawItems[i]), id) {
						t.Fatalf("native and canonical calls disagree: %+v", out)
					}
					ids = append(ids, id)
				}
			}
			if ids[0] == ids[1] || ids[0] != ids[2] || ids[1] != ids[3] {
				t.Fatalf("unstable synthetic call identifiers: %v", ids)
			}
		})
	}
}

func TestIncompleteRequiresConfirmedOutputLimitWithoutRefusal(t *testing.T) {
	const limited = `data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"partial"}]}]}}`
	const refused = `data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"partial"},{"type":"refusal","refusal":"declined"}]}]}}`
	const tool = `data: {"type":"response.output_item.done","item":{"type":"function_call","name":"edit_file","call_id":"c","arguments":"{}"}}`
	for _, test := range []struct{ stream, want string }{
		{limited, "max_output_tokens"},
		{strings.Replace(limited, "max_output_tokens", "content_filter", 1), "incomplete"},
		{refused, "refusal"},
		{tool + "\n\n" + limited, "incomplete"},
		{strings.Replace(tool, ".done", ".added", 1) + "\n\n" + limited, "incomplete"},
		{"data: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{\"}\n\n" + limited, "incomplete"},
		{"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"refusal\"}]}}\n\n" + limited, "refusal"},
	} {
		resp, err := ParseSSE(strings.NewReader(test.stream+"\n\n"), Dialect{ProviderID: "openai"}, "", nil)
		if err != nil || resp.StopReason != test.want {
			t.Fatalf("expected %s, got %s, %v", test.want, resp.StopReason, err)
		}
	}
}
