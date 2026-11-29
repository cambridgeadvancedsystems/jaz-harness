package responses

import (
	"strings"
	"testing"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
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
