package provider

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strconv"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// ReplayScope binds native state to the provider route, logical model, thread,
// and authenticated owner. The returned value is internal replay metadata.
func ReplayScope(parts ...string) string {
	wire, _ := json.Marshal(parts)
	digest := sha256.Sum256(wire)
	return hex.EncodeToString(digest[:])
}

func (r Request) ReplayScope(providerID, wire, route, owner string, relay bool) string {
	// Only an authenticated relay host supplies this identity. Direct
	// callers keep the adapter's credential-derived owner.
	if relay && r.CredentialScope != "" {
		owner = ReplayScope("relay/v1", r.CredentialScope)
	}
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
