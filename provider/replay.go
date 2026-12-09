package provider

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// RelayOwnerScope returns a stable replay owner when relayMode is true and
// relayOwner is non-empty, replacing rotating per-turn relay credentials
// (APIKey and auth ExtraHeaders like X-Jaz-LLM-Token / Authorization /
// x-api-key) while retaining non-secret ExtraHeaders and extra identity parts.
// Returns ("", false) when RelayOwner is not active so callers preserve exact
// legacy credential hashing.
func RelayOwnerScope(relayMode bool, relayOwner string, extraHeaders map[string]string, extra ...string) (string, bool) {
	trimmed := strings.TrimSpace(relayOwner)
	if !relayMode || trimmed == "" {
		return "", false
	}
	var filtered map[string]string
	for k, v := range extraHeaders {
		if isRelayAuthHeader(k) {
			continue
		}
		if filtered == nil {
			filtered = make(map[string]string, len(extraHeaders))
		}
		filtered[k] = v
	}
	headers, _ := json.Marshal(filtered)
	parts := make([]string, 0, 3+len(extra))
	parts = append(parts, "relay_owner/v1", trimmed, string(headers))
	parts = append(parts, extra...)
	return ReplayScope(parts...), true
}

func isRelayAuthHeader(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "x-jaz-llm-token", "authorization", "x-api-key", "proxy-authorization", "x-goog-api-key":
		return true
	default:
		return false
	}
}

// ReplayScope binds native state to the provider route, logical model, thread,
// and authenticated owner. The returned value is internal replay metadata.
func ReplayScope(parts ...string) string {
	wire, _ := json.Marshal(parts)
	digest := sha256.Sum256(wire)
	return hex.EncodeToString(digest[:])
}

func (r Request) ReplayScope(providerID, wire, route, owner string) string {
	thread := r.ThreadID
	if thread == "" {
		thread = r.CacheKey
	}
	return ReplayScope("native/v1", providerID, wire, route, owner, r.AuthorizationScope, r.Model, thread)
}

// ScopeHistory leaves canonical conversation content intact and strips opaque
// state whose origin cannot be verified. A host must authorize canonical
// history before passing it to the adapter.
func ScopeHistory(messages []schema.Message, scope string) []schema.Message {
	if len(messages) == 0 {
		return messages
	}
	visible := make([]schema.Message, 0, len(messages))
	for _, message := range messages {
		if message.Native != nil && scope != "" && message.Native.ReplayScope == scope {
			native := *message.Native
			native.RawItems = make([]json.RawMessage, len(message.Native.RawItems))
			for j, raw := range message.Native.RawItems {
				native.RawItems[j] = canonicalNativeJSON(raw)
			}
			message.Native = &native
		} else {
			message = canonicalReplay(message)
		}
		visible = append(visible, message)
	}
	return visible
}

func canonicalReplay(message schema.Message) schema.Message {
	message.Native = nil
	blocks := make([]schema.ContentBlock, 0, len(message.Blocks))
	for _, block := range message.Blocks {
		switch block.Type {
		case schema.BlockThinking, schema.BlockRedactedThinking, schema.BlockHostedToolCall, schema.BlockHostedToolResult:
			continue
		case schema.BlockCompaction:
			message.Role = schema.RoleUser
		}
		block.ProviderOpaque = nil
		block.Signature = ""
		block.ThoughtSignBlob = ""
		block.RedactedData = ""
		blocks = append(blocks, block)
	}
	message.Blocks = blocks
	return message
}

// Normalize object ordering at the wire boundary so JSON-backed stores and
// byte-preserving stores replay the same item. Signed string values are intact.
func canonicalNativeJSON(raw json.RawMessage) json.RawMessage {
	var item any
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if err := decoder.Decode(&item); err != nil {
		return raw
	}
	out, err := json.Marshal(item)
	if err != nil {
		return raw
	}
	return out
}

// CallNamespace distinguishes identical tool requests generated at different
// history positions while matching retries of an identical wire request.
func CallNamespace(scope string, body []byte) string {
	wire := sha256.Sum256(body)
	return ReplayScope("call/v1", scope, hex.EncodeToString(wire[:]))
}

// MissingCallID derives an ID from immutable response data and the item ordinal.
func MissingCallID(prefix, responseID string, ordinal int, item []byte) string {
	return prefix + ReplayScope(responseID, strconv.Itoa(ordinal), string(canonicalNativeJSON(item)))[:32]
}
