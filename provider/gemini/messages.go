package gemini

import (
	"encoding/json"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

func isGemini4Model(model string) bool {
	norm := strings.ToLower(strings.TrimPrefix(strings.TrimSpace(model), "google/"))
	return strings.HasPrefix(norm, "gemini-4")
}

// mapGeminiThinkingLevel enforces Gemini 4 API constraints:
//   - Gemini 4 returns HTTP 400 on thinkingLevel="MINIMAL"; clamp none/minimal -> "LOW".
//   - Gemini 4 Neon/Hydrogen support "XHIGH" for xhigh/max; earlier models cap at "HIGH".
func mapGeminiThinkingLevel(model, effort string) string {
	norm := strings.ToLower(strings.TrimSpace(effort))
	gem4 := isGemini4Model(model)
	switch norm {
	case "none", "minimal":
		if gem4 {
			return "LOW"
		}
		return "MINIMAL"
	case "low":
		return "LOW"
	case "medium":
		return "MEDIUM"
	case "high":
		return "HIGH"
	case "xhigh", "max":
		if gem4 {
			return "XHIGH"
		}
		return "HIGH"
	default:
		return ""
	}
}

// buildGeminiContents constructs Gemini generateContent `contents[]`.
// On same-provider turns, NativeEnvelope replays original `parts` verbatim
// (preserving thought, text, server-side toolCall/toolResponse, and exact
// thoughtSignature fields). On canonical fallback replay, thoughtSignature is
// placed ONLY on the first parallel functionCall part (duplicating onto sibling
// functionCall parts returns HTTP 400 on Gemini 4) and on text parts.
func buildGeminiContents(msgs []schema.Message, wireFormat string) []any {
	history := make(geminiHistory, 0, len(msgs))
	calls := make(map[string]geminiCall)

	for _, m := range msgs {
		for i, b := range m.Blocks {
			if b.Type == schema.BlockToolCall && b.CallID != "" {
				calls[b.CallID] = geminiCall{name: b.Name, order: i + 1}
			}
		}
		var contents []geminiContent
		if m.Native != nil && m.Native.WireFormat == wireFormat {
			contents = nativeGeminiContents(m.Native.RawItems, calls)
			if m.Native.Continued {
				contents = joinGeminiModelFragments(contents)
			}
		}
		if len(contents) == 0 {
			contents = canonicalGeminiContents(m, wireFormat, calls)
		}
		history.appendMessage(contents)
	}
	history.ensureUserTurn()
	return history.wireContents()
}

type geminiCall struct {
	name  string
	order int
}

func canonicalGeminiContents(m schema.Message, wireFormat string, calls map[string]geminiCall) []geminiContent {
	role := "user"
	if m.Role == schema.RoleAssistant {
		role = "model"
	}
	var parts []any
	var results []geminiResult
	attachedFirstFuncSig := false

	for _, b := range m.Blocks {
		switch b.Type {
		case schema.BlockCompaction:
			if strings.TrimSpace(b.Text) != "" {
				parts = append(parts, map[string]any{"text": b.Text})
			}
		case schema.BlockText:
			if b.Text == "" || (role == "user" && strings.TrimSpace(b.Text) == "") {
				continue
			}
			part := map[string]any{"text": b.Text}
			if b.ThoughtSignBlob != "" {
				part["thoughtSignature"] = b.ThoughtSignBlob
			}
			parts = append(parts, part)
		case schema.BlockImage:
			if b.Image != nil {
				if imgPart := buildGeminiImagePart(*b.Image); imgPart != nil {
					if b.Text != "" && m.Role == schema.RoleAssistant {
						parts = append(parts, map[string]any{"text": "[Generated image prompt: " + b.Text + "]"})
					}
					parts = append(parts, imgPart)
				}
			}
		case schema.BlockToolCall:
			fc := map[string]any{
				"name": b.Name,
				"args": provider.DecodeToolArgsObject(b.Arguments),
			}
			if b.CallID != "" {
				fc["id"] = b.CallID
			}
			part := map[string]any{"functionCall": fc}
			if b.ThoughtSignBlob != "" && !attachedFirstFuncSig {
				part["thoughtSignature"] = b.ThoughtSignBlob
				attachedFirstFuncSig = true
			}
			parts = append(parts, part)
		case schema.BlockToolResult:
			call := calls[b.CallID]
			name := b.Name
			if name == "" {
				name = call.name
			}
			if name == "" {
				name = "tool"
			}
			fr := map[string]any{
				"name":     name,
				"response": map[string]any{"result": b.Output, "is_error": b.IsError},
			}
			if b.CallID != "" {
				fr["id"] = b.CallID
			}
			if len(b.Images) > 0 {
				var frParts []map[string]any
				for _, img := range b.Images {
					if imgPart := buildGeminiImagePart(img); imgPart != nil {
						frParts = append(frParts, imgPart)
					}
				}
				if len(frParts) > 0 {
					fr["parts"] = frParts
				}
			}
			results = append(results, geminiResult{
				part:  map[string]any{"functionResponse": fr},
				order: call.order,
			})
		case schema.BlockHostedToolCall, schema.BlockHostedToolResult:
			if len(b.ProviderOpaque) > 0 && m.Native != nil && m.Native.WireFormat == wireFormat {
				var obj map[string]any
				if json.Unmarshal(b.ProviderOpaque, &obj) == nil && obj != nil {
					parts = append(parts, obj)
				}
			}
		}
	}
	var contents []geminiContent
	if len(results) != 0 {
		contents = append(contents, geminiContent{Role: "user", results: results})
	}
	if len(parts) != 0 {
		contents = append(contents, geminiContent{Role: role, Parts: parts})
	}
	return contents
}

func buildGeminiImagePart(img schema.ImageSource) map[string]any {
	if img.Base64 != "" {
		return map[string]any{
			"inlineData": map[string]any{
				"mimeType": img.ResolvedMediaType(),
				"data":     img.Base64,
			},
		}
	}
	if img.URL != "" {
		return map[string]any{
			"fileData": map[string]any{
				"mimeType": img.ResolvedMediaType(),
				"fileUri":  img.URL,
			},
		}
	}
	return nil
}

func buildGeminiFunction(def schema.ToolDef, surface APISurface) map[string]any {
	decl := map[string]any{"name": def.Name}
	if surface == SurfaceInteractions {
		decl["type"] = "function"
	}
	if def.Description != "" {
		decl["description"] = def.Description
	}
	if parameters := cleanGeminiSchema(def.InputSchema, surface); parameters != nil {
		decl["parameters"] = parameters
	}
	return decl
}

func buildGeminiTools(defs []schema.ToolDef, hosted []schema.HostedTool) ([]map[string]any, bool, bool) {
	var tools []map[string]any
	hasFunctions := false
	hasHosted := false

	if len(defs) > 0 {
		hasFunctions = true
		decls := make([]map[string]any, 0, len(defs))
		for _, def := range defs {
			decls = append(decls, buildGeminiFunction(def, SurfaceGenerateContent))
		}
		tools = append(tools, map[string]any{"functionDeclarations": decls})
	}
	seenHosted := map[string]bool{}
	appendHosted := func(key string, cfg map[string]any, dedupe bool) {
		if dedupe {
			if seenHosted[key] {
				return
			}
			seenHosted[key] = true
		}
		hasHosted = true
		if cfg == nil {
			cfg = map[string]any{}
		}
		tools = append(tools, map[string]any{key: cfg})
	}
	for _, h := range hosted {
		switch strings.TrimSpace(h.Type) {
		case "google_search", "googleSearch", "web_search", "web_search_20250305", "web_search_20260209":
			appendHosted("googleSearch", h.Config, true)
		case "url_context", "urlContext", "web_fetch", "web_fetch_20250910", "web_fetch_20260209":
			appendHosted("urlContext", h.Config, true)
		case "code_execution", "codeExecution":
			appendHosted("codeExecution", h.Config, true)
		case "x_search", "image_generation", "web_search_preview", "web_search_preview_2025_03_11":
			continue
		case "functionDeclarations", "function_declarations":
			// HostedTool.Config is an object. Function declarations use the ToolDef list.
			continue
		default:
			appendHosted(h.Type, h.Config, false)
		}
	}
	return tools, hasFunctions, hasHosted
}

// buildGeminiToolConfig sets functionCallingConfig and enables
// includeServerSideToolInvocations=true whenever built-in server tools
// (googleSearch / urlContext) are combined with custom functionDeclarations.
func buildGeminiToolConfig(tc *schema.ToolChoice, combineServerAndFunctions bool) map[string]any {
	out := map[string]any{}
	if combineServerAndFunctions {
		out["includeServerSideToolInvocations"] = true
	}
	if tc != nil && tc.Mode != "" {
		cfg := map[string]any{}
		switch tc.Mode {
		case "auto":
			cfg["mode"] = "AUTO"
		case "required":
			cfg["mode"] = "ANY"
		case "none":
			cfg["mode"] = "NONE"
		case "tool":
			cfg["mode"] = "ANY"
			if tc.Name != "" {
				cfg["allowedFunctionNames"] = []string{tc.Name}
			}
		}
		if len(cfg) > 0 {
			out["functionCallingConfig"] = cfg
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// Gemini 3+ validates the first call in an active parallel batch. Google
// defines this migration signature for imported calls with no usable signature.
func addCanonicalCallSignatures(model string, messages []schema.Message) {
	model = strings.ToLower(strings.TrimPrefix(strings.TrimSpace(model), "google/"))
	if !strings.HasPrefix(model, "gemini-3") && !strings.HasPrefix(model, "gemini-4") {
		return
	}
	for _, message := range messages {
		if message.Role != schema.RoleAssistant || message.Native != nil {
			continue
		}
		for i := range message.Blocks {
			if message.Blocks[i].Type == schema.BlockToolCall {
				message.Blocks[i].ThoughtSignBlob = "skip_thought_signature_validator"
				break
			}
		}
	}
}
