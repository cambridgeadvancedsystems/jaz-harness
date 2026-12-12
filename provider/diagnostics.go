package provider

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"

	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

// Diagnostics controls request measurements. Supply a shared secret key for
// comparisons across processes. The default key is random per process.
type Diagnostics struct {
	Key       []byte
	TurnEpoch int64
	Sequence  int
	Kind      string // generation, continuation, compaction_resume, remote_compaction, summary, summary_continuation
}

type SegmentDigest struct {
	Bytes  int    `json:"bytes"`
	Digest string `json:"digest"`
}

type PrefixDigests struct {
	Version  int             `json:"version"`
	Policy   SegmentDigest   `json:"policy"`
	Settings SegmentDigest   `json:"settings"`
	Manifest SegmentDigest   `json:"manifest"`
	History  []SegmentDigest `json:"history"`
}

type RequestUsage struct {
	Provider  string        `json:"provider"`
	Model     string        `json:"model_digest"`
	Route     string        `json:"route_digest"`
	Turn      string        `json:"turn_digest"`
	Sequence  int           `json:"sequence"`
	Attempt   int           `json:"attempt"`
	Kind      string        `json:"kind"`
	Outcome   string        `json:"outcome"`
	Status    int           `json:"http_status,omitempty"`
	RequestID string        `json:"request_id_digest,omitempty"`
	Reset     string        `json:"reset,omitempty"`
	Prefix    PrefixDigests `json:"prefix"`
	Usage     schema.Usage  `json:"usage"`
}

type WirePrefix struct {
	PolicyAtHead bool // Chat Completions serializes policy as the first history item
	Policy       string
	Tools        []string
	History      string
}

type requestTrace struct {
	key      []byte
	base     RequestUsage
	attempts []RequestUsage
}

type traceKey struct{}

var processDigestKey = func() []byte {
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		panic("cannot generate a diagnostics key")
	}
	return key
}()

// TraceRequest reads the already-serialized wire body. Each history digest
// covers an exact array item, independent of the surrounding array delimiter.
func TraceRequest(ctx context.Context, req Request, providerID, scope string, body []byte, wire WirePrefix) context.Context {
	key := req.Diagnostics.Key
	if len(key) == 0 {
		key = processDigestKey
	}
	t := &requestTrace{key: key, base: RequestUsage{
		Provider: providerID,
		Model:    digestSegment(key, "model/v1", []byte(req.Model)).Digest,
		Route:    digestSegment(key, "route/v1", []byte(scope)).Digest,
		Turn:     digestSegment(key, "turn/v1", []byte(ReplayScope(req.ThreadID, req.CacheKey, strconv.FormatInt(req.Diagnostics.TurnEpoch, 10)))).Digest,
		Sequence: req.Diagnostics.Sequence,
		Kind:     req.Diagnostics.Kind,
	}}
	switch t.base.Kind {
	case "generation", "continuation", "remote_compaction", "summary", "summary_continuation":
	default:
		t.base.Kind = "generation"
		if req.Metadata["continuation_token"] != "" {
			t.base.Kind = "continuation"
		}
	}
	for _, message := range req.Messages {
		if message.Native != nil && message.Native.ReplayScope != scope {
			t.base.Reset = "native_affinity_changed"
			break
		}
	}
	t.base.Prefix = wireDigests(key, req.Prefix, body, wire)
	return context.WithValue(ctx, traceKey{}, t)
}

func wireDigests(key []byte, prefix *PromptPrefix, body []byte, wire WirePrefix) PrefixDigests {
	var policyRevision, manifestRevision string
	if prefix != nil {
		policyRevision = prefix.Policy.Revision
		manifestRevision = prefix.Manifest.revision
	}
	// The native serializer already validated the JSON. Walk the request
	// once, hashing each history item without copying the entire history.
	decoder := json.NewDecoder(bytes.NewReader(body))
	_, _ = decoder.Token()
	var policy json.RawMessage
	digests := PrefixDigests{Version: 1, History: make([]SegmentDigest, 0)}
	members := make(map[string]json.RawMessage)
	for decoder.More() {
		token, err := decoder.Token()
		if err != nil {
			break
		}
		name, _ := token.(string)
		if name == wire.History {
			head, history := measureWireHistory(decoder, key, wire.PolicyAtHead)
			if wire.PolicyAtHead {
				policy = head
			}
			digests.History = history
			continue
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			break
		}
		switch name {
		case wire.Policy:
			policy = raw
		case "continuationToken", "continuation_token", "prompt_cache_key":
		default:
			members[name] = raw
		}
	}
	tools := make([]json.RawMessage, 0, len(wire.Tools))
	for _, name := range wire.Tools {
		tools = append(tools, members[name])
		delete(members, name)
	}
	manifest, _ := json.Marshal(tools)
	settings, _ := json.Marshal(members)
	digests.Policy = digestSegment(key, "policy/v1/"+policyRevision, policy)
	digests.Manifest = digestSegment(key, "manifest/v1/"+manifestRevision, manifest)
	digests.Settings = digestSegment(key, "settings/v1", settings)
	return digests
}

func measureWireHistory(decoder *json.Decoder, key []byte, policyAtHead bool) (json.RawMessage, []SegmentDigest) {
	history := make([]SegmentDigest, 0)
	var policy json.RawMessage
	open, _ := decoder.Token()
	if open != json.Delim('[') {
		return nil, history
	}
	for decoder.More() {
		var item json.RawMessage
		if err := decoder.Decode(&item); err != nil {
			break
		}
		if policyAtHead {
			policy = item
			policyAtHead = false
			continue
		}
		history = append(history, digestSegment(key, "history/v1", item))
	}
	_, _ = decoder.Token()
	return policy, history
}

func digestSegment(key []byte, domain string, data []byte) SegmentDigest {
	mac := hmac.New(sha256.New, key)
	mac.Write([]byte(domain))
	mac.Write([]byte{0})
	mac.Write(data)
	return SegmentDigest{Bytes: len(data), Digest: hex.EncodeToString(mac.Sum(nil))}
}

// DoHTTP records each actual HTTP attempt, including transport retries.
func DoHTTP(client *http.Client, req *http.Request) (*http.Response, error) {
	resp, err := client.Do(req)
	t, _ := req.Context().Value(traceKey{}).(*requestTrace)
	if t == nil {
		return resp, err
	}
	attempt := t.base
	attempt.Attempt = len(t.attempts) + 1
	attempt.Outcome = "transport_error"
	if resp != nil {
		attempt.Status = resp.StatusCode
		attempt.Outcome = "http_error"
		if resp.StatusCode < 300 && err == nil {
			attempt.Outcome = "completed"
		}
		for _, name := range []string{"x-request-id", "request-id", "x-goog-request-id", "x-amzn-requestid"} {
			if id := resp.Header.Get(name); id != "" {
				attempt.RequestID = digestSegment(t.key, "request/v1", []byte(id)).Digest
				break
			}
		}
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		attempt.Outcome = "cancelled"
	}
	t.attempts = append(t.attempts, attempt)
	return resp, err
}

func FinishRequest(ctx context.Context, usage schema.Usage, responseID string, err error) []RequestUsage {
	t, _ := ctx.Value(traceKey{}).(*requestTrace)
	if t == nil || len(t.attempts) == 0 {
		return nil
	}
	last := &t.attempts[len(t.attempts)-1]
	if last.Outcome == "completed" {
		last.Usage = usage
		if err != nil {
			last.Outcome = "stream_error"
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				last.Outcome = "cancelled"
			}
		}
	}
	if last.RequestID == "" && responseID != "" {
		last.RequestID = digestSegment(t.key, "request/v1", []byte(responseID)).Digest
	}
	return t.attempts
}
