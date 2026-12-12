package compact

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/cambridgeadvancedsystems/jaz-harness/provider"
	"github.com/cambridgeadvancedsystems/jaz-harness/schema"
)

const (
	DefaultTailMessages           = 6
	DefaultSummaryMaxOutputTokens = 12288
	maxFallbackDigestBytes        = 24 * 1024
	maxFallbackEntryBytes         = 1200

	compactionPrompt = `Summarize the conversation history so far into a complete, high-signal continuation checkpoint.
Preserve:
- User goals, explicit constraints, and decisions made
- Key file paths, symbols, commands, URLs, and observed outputs/errors
- Unfinished tasks and next steps
Omit verbose raw tool dumps and chit-chat.`

	compactionContinuePrompt = `Your previous compaction summary was truncated before finishing. Continue from where it stopped and finish any remaining unfinished sections concisely without repeating earlier sections.`
)

var ErrSummaryTruncated = errors.New("compaction summary truncated at max_tokens")

type Config struct {
	TailMessages           int              // recent messages kept verbatim after compaction
	SummaryMaxOutputTokens int              // generous output cap for compaction summaries (default 12288)
	AutoCompactTokenLimit  int64            // optional global token threshold override (0 = use model default)
	AutoCompactFraction    float64          // optional global context fraction override in (0, 1)
	ModelTokenLimits       map[string]int64 // optional per-model/slug token threshold overrides
}

type Engine struct {
	cfg Config
}

func NewEngine(cfg Config) *Engine {
	if cfg.TailMessages <= 0 {
		cfg.TailMessages = DefaultTailMessages
	}
	if cfg.SummaryMaxOutputTokens <= 0 {
		cfg.SummaryMaxOutputTokens = DefaultSummaryMaxOutputTokens
	}
	return &Engine{cfg: cfg}
}

// ResolveAutoCompactThreshold computes the effective compaction trigger in
// tokens using precedence: ModelTokenLimits -> AutoCompactTokenLimit ->
// AutoCompactFraction -> spec.AutoCompactThreshold(), clamped to at most 90%
// of the model's context window so safety headroom is preserved.
func (e *Engine) ResolveAutoCompactThreshold(spec schema.ModelSpec) int64 {
	ceiling := int64(0)
	if spec.ContextWindow > 0 {
		ceiling = (spec.ContextWindow * 9) / 10
	}
	clamp := func(v int64) int64 {
		if ceiling > 0 && v > ceiling {
			return ceiling
		}
		return v
	}

	if len(e.cfg.ModelTokenLimits) > 0 {
		if v, ok := e.cfg.ModelTokenLimits[spec.ID]; ok && v > 0 {
			return clamp(v)
		}
		normTarget := schema.NormalizeModelSlug(spec.ID)
		bestLen := -1
		var bestVal int64
		for k, v := range e.cfg.ModelTokenLimits {
			if v <= 0 {
				continue
			}
			nk := schema.NormalizeModelSlug(k)
			if normTarget == nk || strings.HasPrefix(normTarget, nk+"-") || strings.HasPrefix(normTarget, nk+"@") {
				if len(nk) > bestLen {
					bestLen = len(nk)
					bestVal = v
				}
			}
		}
		if bestLen >= 0 {
			return clamp(bestVal)
		}
	}
	if e.cfg.AutoCompactTokenLimit > 0 {
		return clamp(e.cfg.AutoCompactTokenLimit)
	}
	if e.cfg.AutoCompactFraction > 0 && e.cfg.AutoCompactFraction < 1 && spec.ContextWindow > 0 {
		return clamp(int64(float64(spec.ContextWindow) * e.cfg.AutoCompactFraction))
	}
	return spec.AutoCompactThreshold()
}

// EstimateTokens provides a fast deterministic token estimate (~4 chars/token
// plus ~1,000 tokens per attached image) when provider-reported input tokens
// are not yet available.
func EstimateTokens(systemPrompt string, msgs []schema.Message) int64 {
	chars := len(systemPrompt)
	imageTokens := int64(0)
	for _, m := range msgs {
		chars += len(m.TurnContext)
		for _, b := range m.Blocks {
			chars += len(b.Text) + len(b.Thinking) + len(b.Output) + len(b.Arguments) + len(b.Name)
			if b.Type == schema.BlockImage && b.Image != nil {
				imageTokens += 1000
			}
			if len(b.Images) > 0 {
				imageTokens += int64(len(b.Images)) * 1000
			}
		}
	}
	return int64(chars/4) + imageTokens + 1
}

// ShouldCompact compares the reported and current estimated input against
// the threshold, including tool results appended since the last request.
func (e *Engine) ShouldCompact(spec schema.ModelSpec, lastInputTokens int64, systemPrompt string, msgs []schema.Message) bool {
	tokens := max(lastInputTokens, EstimateTokens(systemPrompt, msgs))
	return tokens >= e.ResolveAutoCompactThreshold(spec)
}

// SafeSplitIndex chooses a compaction boundary that keeps at least TailMessages
// and NEVER splits between an assistant tool_call and its matching tool_result.
func (e *Engine) SafeSplitIndex(msgs []schema.Message) int {
	if len(msgs) <= e.cfg.TailMessages {
		return 0
	}
	idx := len(msgs) - e.cfg.TailMessages
	// A checkpoint and its retained instructions share one sequence. Check
	// tool pairing again whenever moving the candidate boundary backward.
	for idx > 0 && (msgs[idx].Seq == msgs[idx-1].Seq || isToolResultMessage(msgs[idx]) || hasToolCalls(msgs[idx-1])) {
		idx--
	}
	return idx
}

func isToolResultMessage(m schema.Message) bool {
	if m.Role == schema.RoleTool {
		return true
	}
	for _, b := range m.Blocks {
		if b.Type == schema.BlockToolResult {
			return true
		}
	}
	return false
}

func hasToolCalls(m schema.Message) bool {
	for _, b := range m.Blocks {
		if b.Type == schema.BlockToolCall {
			return true
		}
	}
	return false
}

func (e *Engine) resolveSummaryMaxTokens(spec schema.ModelSpec) int {
	capTokens := e.cfg.SummaryMaxOutputTokens
	if capTokens <= 0 {
		capTokens = DefaultSummaryMaxOutputTokens
	}
	if spec.MaxOutputTokens > 0 && capTokens > spec.MaxOutputTokens {
		return spec.MaxOutputTokens
	}
	return capTokens
}

// Compact builds a durable CompactionCheckpoint replacing msgs[:splitIdx].
// It never mutates msgs in-place, preserving byte-identical KV prefixes until a
// checkpoint is durably committed. Native remote compaction (OpenAI
// /responses/compact) is preferred when supported and always accompanied by a
// readable fallback digest so mid-thread provider switches never lose context.
func (e *Engine) Compact(
	ctx context.Context,
	p provider.Provider,
	threadID, model, systemPrompt string,
	msgs []schema.Message,
	tokensBefore int64,
) (schema.CompactionCheckpoint, bool, error) {
	return e.CompactRequest(ctx, p, provider.CompactRequest{
		Model: model, SystemPrompt: systemPrompt, Messages: msgs, CacheKey: threadID,
	}, tokensBefore, nil)
}

// CompactRequest reports every measured remote or summary attempt, including
// unsuccessful attempts before fallback or a declined checkpoint.
func (e *Engine) CompactRequest(ctx context.Context, p provider.Provider, req provider.CompactRequest, tokensBefore int64, observe func([]provider.RequestUsage, schema.Usage)) (schema.CompactionCheckpoint, bool, error) {
	return e.CompactAfter(ctx, p, req, tokensBefore, 0, observe)
}

// CompactAfter advances the durable checkpoint beyond the journal's existing
// boundary. A transcript projection alone has no durable message sequence.
func (e *Engine) CompactAfter(ctx context.Context, p provider.Provider, req provider.CompactRequest, tokensBefore, coveredThrough int64, observe func([]provider.RequestUsage, schema.Usage)) (schema.CompactionCheckpoint, bool, error) {
	threadID, model, msgs := req.CacheKey, req.Model, req.Messages
	systemPrompt := req.SystemPrompt
	if req.Policy.Revision != "" {
		systemPrompt = req.Policy.Instructions
	}
	if err := ctx.Err(); err != nil {
		return schema.CompactionCheckpoint{}, false, err
	}
	splitIdx := e.SafeSplitIndex(msgs)
	if splitIdx <= 0 {
		return schema.CompactionCheckpoint{}, false, nil
	}
	prefix := msgs[:splitIdx]
	replacesUpTo := prefix[len(prefix)-1].Seq
	if replacesUpTo <= coveredThrough {
		return schema.CompactionCheckpoint{}, false, nil
	}
	tailTokens := EstimateTokens(systemPrompt, checkpointTail(msgs, splitIdx, replacesUpTo))
	modelSpec := schema.LookupModel(p.ID(), model)

	req.Messages = prefix
	if rc, ok := p.(provider.RemoteCompactor); ok {
		res, err := rc.Compact(ctx, req)
		if observe != nil {
			observe(res.Requests, res.Usage)
		}
		req.Diagnostics.Sequence++
		if err := ctx.Err(); err != nil {
			return schema.CompactionCheckpoint{}, false, err
		}
		if err == nil && (len(res.OpaqueItem) > 0 || len(res.OpaqueItems) > 0 || res.SummaryText != "") {
			summaryText := strings.TrimSpace(res.SummaryText)
			if summaryText == "" {
				// Guarantee a readable fallback summary so switching away from an
				// opaque compaction provider (e.g. OpenAI -> Anthropic/Gemini)
				// never silently drops compacted conversation history.
				summaryText = BuildFallbackSummary(prefix)
			}
			opaqueItem := res.OpaqueItem
			if len(opaqueItem) == 0 && len(res.OpaqueItems) > 0 {
				opaqueItem = res.OpaqueItems[0]
			}
			cp := schema.CompactionCheckpoint{
				ThreadID:        threadID,
				ReplacesUpToSeq: replacesUpTo,
				Provider:        p.ID(),
				WireFormat:      p.WireFormat(),
				SummaryText:     summaryText,
				OpaqueItem:      opaqueItem,
				OpaqueItems:     res.OpaqueItems,
				ReplayScope:     res.ReplayScope,
				TokensBefore:    tokensBefore,
				TokensAfter:     tailTokens,
			}
			return cp, true, nil
		}
	}

	maxSummaryTokens := e.resolveSummaryMaxTokens(modelSpec)
	summary, err := e.generateSummary(ctx, p, req, maxSummaryTokens, observe)
	if err != nil {
		return schema.CompactionCheckpoint{}, false, err
	}

	cp := schema.CompactionCheckpoint{
		ThreadID:        threadID,
		ReplacesUpToSeq: replacesUpTo,
		Provider:        p.ID(),
		WireFormat:      p.WireFormat(),
		SummaryText:     "[Compacted conversation summary]\n" + summary,
		TokensBefore:    tokensBefore,
		TokensAfter:     int64(len(summary)/4) + tailTokens,
	}
	return cp, true, nil
}

func (e *Engine) generateSummary(
	ctx context.Context,
	p provider.Provider,
	req provider.CompactRequest,
	maxTokens int,
	observe func([]provider.RequestUsage, schema.Usage),
) (string, error) {
	summaryMsgs := make([]schema.Message, 0, len(req.Messages)+3)
	summaryMsgs = append(summaryMsgs, req.Messages...)
	summaryMsgs = append(summaryMsgs, schema.Message{
		Role:   schema.RoleUser,
		Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: compactionPrompt}},
	})
	policy := req.Policy
	if policy.Revision == "" {
		policy.Instructions = req.SystemPrompt
	}
	policy.Revision += "/summary/v1"
	summaryReq := provider.Request{
		ThreadID: req.CacheKey, CacheKey: req.CacheKey, Model: req.Model,
		Prefix:       &provider.PromptPrefix{Policy: policy},
		SystemPrompt: policy.Instructions, Messages: summaryMsgs, MaxOutputTokens: maxTokens,
		EnableNativeCache: true, AuthorizationScope: req.AuthorizationScope, CredentialScope: req.CredentialScope, Diagnostics: req.Diagnostics,
	}
	summaryReq.Diagnostics.Kind = "summary"
	resp, err := p.Stream(ctx, summaryReq, nil)
	if observe != nil {
		observe(resp.Requests, resp.Usage)
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err != nil {
		return "", fmt.Errorf("compaction summary failed: %w", err)
	}
	firstPart := extractSummaryText(resp.Blocks)
	if firstPart == "" {
		return "", errors.New("compaction produced empty summary")
	}
	if !provider.IsTruncatedStopReason(resp.StopReason) {
		return firstPart, nil
	}

	// Single bounded continuation pass when a large summary hits max_tokens.
	contMsgs := append(summaryMsgs,
		schema.Message{
			Role:   schema.RoleAssistant,
			Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: firstPart}},
		},
		schema.Message{
			Role:   schema.RoleUser,
			Blocks: []schema.ContentBlock{{Type: schema.BlockText, Text: compactionContinuePrompt}},
		},
	)
	summaryReq.Messages = contMsgs
	summaryReq.Diagnostics.Kind = "summary_continuation"
	summaryReq.Diagnostics.Sequence++
	contResp, err := p.Stream(ctx, summaryReq, nil)
	if observe != nil {
		observe(contResp.Requests, contResp.Usage)
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err != nil {
		return "", fmt.Errorf("%w: continuation failed: %v", ErrSummaryTruncated, err)
	}
	if provider.IsTruncatedStopReason(contResp.StopReason) {
		return "", fmt.Errorf("%w (stop_reason=%s, max_output_tokens=%d)", ErrSummaryTruncated, contResp.StopReason, maxTokens)
	}
	secondPart := extractSummaryText(contResp.Blocks)
	if secondPart == "" {
		return "", fmt.Errorf("%w: continuation produced empty output", ErrSummaryTruncated)
	}
	return firstPart + "\n" + secondPart, nil
}

func extractSummaryText(blocks []schema.ContentBlock) string {
	var parts []string
	for _, b := range blocks {
		if (b.Type == schema.BlockText || b.Type == schema.BlockCompaction) && b.Text != "" {
			parts = append(parts, b.Text)
		}
	}
	return strings.TrimSpace(strings.Join(parts, "\n"))
}

// BuildFallbackSummary builds a deterministic, readable, UTF-8-safe digest of
// replaced messages so cross-provider handoffs away from opaque compaction
// checkpoints (e.g. OpenAI encrypted compaction -> Anthropic/Gemini/Grok)
// always preserve user goals, decisions, tool names, and key outcomes.
func BuildFallbackSummary(msgs []schema.Message) string {
	var b strings.Builder
	b.WriteString("[Compacted conversation summary — cross-provider fallback digest]\n")
	for _, m := range msgs {
		for _, blk := range m.Blocks {
			var line string
			switch blk.Type {
			case schema.BlockCompaction:
				if blk.Text != "" {
					line = "Prior summary: " + clipUTF8(strings.TrimSpace(blk.Text), maxFallbackEntryBytes)
				}
			case schema.BlockText:
				if t := strings.TrimSpace(blk.Text); t != "" {
					line = fmt.Sprintf("%s: %s", m.Role, clipUTF8(t, maxFallbackEntryBytes))
				}
			case schema.BlockImage:
				detail := ""
				if blk.Text != "" {
					detail = clipUTF8(strings.TrimSpace(blk.Text), 400)
				} else if blk.Image != nil && blk.Image.Path != "" {
					detail = blk.Image.Path
				}
				if detail != "" {
					line = fmt.Sprintf("%s image: %s", m.Role, detail)
				} else {
					line = fmt.Sprintf("%s image attached", m.Role)
				}
			case schema.BlockToolCall:
				line = fmt.Sprintf("tool_call(%s): %s", blk.Name, clipUTF8(strings.TrimSpace(string(blk.Arguments)), 400))
			case schema.BlockToolResult:
				status := "ok"
				if blk.IsError {
					status = "error"
				}
				suffix := ""
				if len(blk.Images) > 0 {
					suffix = fmt.Sprintf(" [%d image(s)]", len(blk.Images))
				}
				line = fmt.Sprintf("tool_result(%s, %s): %s%s", blk.Name, status, clipUTF8(strings.TrimSpace(blk.Output), 400), suffix)
			}
			if line == "" {
				continue
			}
			if b.Len()+len(line)+1 > maxFallbackDigestBytes {
				b.WriteString("... [earlier digest clipped to budget]")
				return b.String()
			}
			b.WriteString("- ")
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}
	return strings.TrimSpace(b.String())
}

func clipUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n] + "..."
}

// ApplyCheckpoint rebuilds the model-visible message slice from the latest
// committed compaction checkpoint plus subsequent messages. On cross-provider
// switches away from an opaque checkpoint, it guarantees a readable summary
// fallback (using cp.SummaryText or synthesizing a digest of replaced messages).
func ApplyCheckpoint(cp *schema.CompactionCheckpoint, allMsgs []schema.Message, activeWireFormat string) []schema.Message {
	if cp == nil {
		return allMsgs
	}
	split := sort.Search(len(allMsgs), func(i int) bool { return allMsgs[i].Seq > cp.ReplacesUpToSeq })
	var out []schema.Message
	nativeItems := cp.NativeRawItems()
	summaryText := strings.TrimSpace(cp.SummaryText)
	if summaryText == "" {
		summaryText = BuildFallbackSummary(allMsgs[:split])
	}
	if len(nativeItems) > 0 && cp.WireFormat == activeWireFormat {
		role := schema.RoleDeveloper
		if activeWireFormat == "anthropic_messages" {
			role = schema.RoleAssistant
		}
		out = append(out, schema.Message{
			Role: role,
			Seq:  cp.ReplacesUpToSeq,
			Blocks: []schema.ContentBlock{{
				Type:           schema.BlockCompaction,
				Text:           summaryText,
				ProviderOpaque: nativeItems[0],
			}},
			Native: &schema.NativeEnvelope{
				Provider:    cp.Provider,
				ReplayScope: cp.ReplayScope,
				WireFormat:  cp.WireFormat,
				RawItems:    nativeItems,
			},
		})
	} else {
		if summaryText != "" {
			out = append(out, schema.Message{
				Role: schema.RoleUser,
				Seq:  cp.ReplacesUpToSeq,
				Blocks: []schema.ContentBlock{{
					Type: schema.BlockCompaction,
					Text: summaryText,
				}},
			})
		}
	}
	return append(out, checkpointTail(allMsgs, split, cp.ReplacesUpToSeq)...)
}

// Keep the exact instructions of the turn crossing the checkpoint. Their
// position remains fixed as later turns append to the retained tail.
func checkpointTail(messages []schema.Message, split int, boundary int64) []schema.Message {
	if split == 0 {
		return messages
	}
	epoch := messages[split-1].TurnEpoch
	start := split - 1
	for start > 0 && messages[start-1].TurnEpoch == epoch {
		start--
	}
	var retained []schema.Message
	for _, msg := range messages[start:split] {
		if msg.TurnContext != "" {
			retained = append(retained, schema.Message{
				Seq: boundary, TurnEpoch: epoch, Role: schema.RoleDeveloper, TurnContext: msg.TurnContext,
			})
		}
	}
	if len(retained) == 0 {
		return messages[split:]
	}
	return append(retained, messages[split:]...)
}
