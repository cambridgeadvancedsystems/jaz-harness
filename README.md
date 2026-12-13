# jaz-harness

Multi-provider Go agent runtime and sandbox executor.

## Package Layout

Idiomatic Go root packages under `github.com/cambridgeadvancedsystems/jaz-harness`:

- `harness` — core multi-step agent loop, steering, cancellation, heartbeats, and server-compaction persistence
- `provider/...` — native wire-protocol clients (`openai`, `anthropic`, `grok`, `gemini`, `openaicompat`, `responses`, `factory`)
- `compact` — KV-cache-safe durable compaction, truncation-aware summarization, configurable thresholds, and cross-provider fallback digests
- `tools` — immutable eager core (`view_image`, `generate_image`, workspace tools) + strictly deferred MCP/plugin BM25 gateway + lazy workspace toolset
- `mcp` — MCP 2025-11-25 Streamable HTTP / SSE / stdio client + embeddable SEP-2640 Skills over MCP server
- `executor` — local rooted executor and pure-Go sandbox exec daemon/client (`executor/execserver`) with capped output buffers
- `schema` — canonical messages, lossless `NativeEnvelope`, multimodal tool results, and per-model specs / compaction defaults
- `store` — pluggable `Store` interface and an in-memory implementation
- `auth` — Codex OAuth device-code / refresh-token rotation + pure-Go AWS SigV4
- `skills` — local, cloud snapshot, and SEP-2640 MCP skills catalog + plugin registry
- `cmd/jaz-exec-server` — standalone pure-Go sandbox exec daemon (authenticated WebSocket JSON-RPC + `/healthz`)

## Native Provider Tool Matrix

OpenAI Responses function tools send `strict: false` to preserve optional arguments, including the distinction between an omitted value and an explicit clear.

All providers speak their vendor's native wire protocol directly. Universal image tools (`view_image` and `generate_image`) work across **every** provider: `view_image` injects validated workspace/local images into each provider's native multimodal tool-response format, and `generate_image` uses the active provider's native image backend when available or a configurable fallback `provider.ImageGenerator` otherwise (with full reference/input image support via `referenced_image_paths` and `num_last_images_to_include`).

| Provider ID | Wire Protocol | Native Web Search | Native Web Fetch / URL | Native X / Social Search | Image Generation (Native & Fallback) | Multimodal Tool Inputs (`view_image`) | Deferred Tool Search | Native Compaction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai`, `azure_openai` | OpenAI Responses (`/v1/responses`, `/v1/responses/compact`) | `web_search` (`external_web_access`, `search_context_size`, `user_location`) | — | — | Native hosted `image_generation` (`image_generation_call` SSE + scope-checked replay continuity) **and** native `/v1/images/generations` & `/v1/images/edits` (default `gpt-image-2.6-sunburst`, multipart + reference images) | Native `function_call_output` content array (`input_image` with `high`/`original` detail + `input_text`) | Static BM25 gateway (`search_tools`/`call_tool`) | `/v1/responses/compact` + `context_management` |
| `codex_oauth` | ChatGPT Codex Responses (`/backend-api/codex/responses`) | `web_search` (`x-codex-turn-state`, `session_id`, `chatgpt-account-id`) | — | — | Native `/images/generations` & JSON `/images/edits` (default `gpt-image-2` matching Codex, `images: [{image_url}]`) via `generate_image` + scope-checked `image_generation_call` replay continuity | Native `function_call_output` content array (`input_image` with `high`/`original` detail + `input_text`) | Static BM25 gateway (`search_tools`/`call_tool`) | `/responses/compact` (with `configuration_update` stripping) |
| `anthropic` | Anthropic Messages (`/v1/messages`) | `web_search_20250305` / `web_search_20260209` (full `server_tool_use` + `web_search_tool_result` replay with `tool_use_id`) | `web_fetch_20250910` (`web-fetch-2025-09-10` beta) / `web_fetch_20260209` | — | Universal `generate_image` via configurable fallback `provider.ImageGenerator` (supports reference/input images) | Native `tool_result` content array (`text` + `image` base64/URL blocks) | Native `defer_loading` + `tool_search_tool_bm25_20251119` for supported static declarations (`advanced-tool-use-2025-11-20` beta) | Native `compact_20260112` (`compact-2026-01-12` beta, `compaction_delta`, `stop_reason: "compaction"`, `usage.iterations`) |
| `vertex_anthropic` | Vertex Anthropic (`:streamRawPredict`) | `web_search_20250305` (default) / `web_search_20260209` | `web_fetch_20250910` / `web_fetch_20260209` (opt-in via `HostedTools` when enabled on endpoint) | — | Universal `generate_image` via configurable fallback `provider.ImageGenerator` | Native `tool_result` content array (`text` + `image` blocks) | Native `defer_loading` + `tool_search_tool_bm25_20251119` for supported static declarations | Native `compact_20260112` |
| `bedrock_anthropic` | AWS Bedrock (`invoke-with-response-stream`, SigV4 + binary eventstream) | `web_search_20250305` (default; pass-through when supported by region/account) | `web_fetch_20250910` (opt-in via `HostedTools` when supported) | — | Universal `generate_image` via configurable fallback `provider.ImageGenerator` | Native `tool_result` content array (`text` + `image` blocks) | Native `defer_loading` + `tool_search_tool_bm25_20251119` for supported static declarations | Native `compact_20260112` |
| `grok` (`xai`) | xAI Responses (`/v1/responses`, `x-grok-conv-id`) | `web_search` (`allowed_domains`, `excluded_domains`, `enable_image_understanding`; strips OpenAI-only fields) | — | `x_search` (`allowed_x_handles`, `excluded_x_handles`, `from_date`, `to_date`, `enable_image_understanding`, `enable_video_understanding`; preserves `xs_*`/`ws_*` & `response.citations`) | Native `/v1/images/generations` & `/v1/images/edits` (default `grok-imagine-image-2.0` + reference images) via `generate_image`, or configurable fallback | Native `function_call_output` content array (`input_image` + `input_text`, `original` normalized to `high`) | Static BM25 gateway (`search_tools`/`call_tool`) | Local KV-safe compaction |
| `gemini`, `vertex` | Google Gemini Vertex `v1beta1` / AI Studio `v1beta` (`:streamGenerateContent?alt=sse`) | `googleSearch` (combined with functions via `toolConfig.includeServerSideToolInvocations: true`; `groundingMetadata` citations) | `urlContext` (`urlContextMetadata` citations) | — | Native `:generateContent` (`responseModalities: ["TEXT", "IMAGE"]`, default `gemini-nano-banana-2.1` + reference images) via `generate_image`, plus inline `inlineData` SSE decoding | Native `functionResponse.parts` (`inlineData` / `fileData`) | Static BM25 gateway (`search_tools`/`call_tool`) | Local KV-safe compaction; continuation supports principal-scoped Vertex OAuth |
| `vertex_interactions` | Google Gemini Vertex `v1beta1` Stateless Interactions API (`store: false`, `step_list`) | `google_search` (`google_search_call` / `google_search_result` + citation extraction) | `url_context` (`url_context_call` / `url_context_result` + citation extraction) | — | Native `:generateContent` (default `gemini-nano-banana-2.1`) via `generate_image` (or configurable fallback) | Native `function_result.result` multimodal content array (`text` + `image` items) | Static BM25 gateway (`search_tools`/`call_tool`) | Local KV-safe compaction; continuation supports principal-scoped Vertex OAuth |

For direct Vertex Gemini, set `factory.ProfileConfig.VertexCredentials` to return the access token and its authenticated principal together. Use a stable account identifier from the credential provider. The legacy `GCPTokenSource` accepts only a bearer token, so its native replay and continuation scope expires when that token changes.
| `meta` (`llama`) | Meta Llama API (`/compat/v1/chat/completions`) | — | — | — | Universal `generate_image` via configurable fallback `provider.ImageGenerator` | `role: "tool"` + companion `role: "user"` multimodal `image_url` message | Static BM25 gateway (`search_tools`/`call_tool`) | Local KV-safe compaction |
| `openrouter`, `bedrock_openai`, `openai_compat` | `/chat/completions` (OpenRouter headers / optional AWS SigV4) | — | — | — | Universal `generate_image` via configurable fallback `provider.ImageGenerator` | `role: "tool"` + companion `role: "user"` multimodal `image_url` message | Static BM25 gateway (`search_tools`/`call_tool`) | Local KV-safe compaction |

Harness routes discovered MCP and plugin tools through the static `search_tools` and `call_tool` gateway. An explicit tool manifest can pin approved Claude deferred declarations.

Provider-independent coding tools run through the same tool loop on every provider. Workspace operations are registered lazily and work in-process or over `jaz-exec-server`.

Gemini GenerateContent and Interactions normalize custom function parameters to the Vertex `Schema` field subset. GenerateContent uses ProtoJSON enum names, and Interactions uses lowercase JSON Schema type names.

Gemini GenerateContent replays signed model content and sends parallel function responses together in their own user content. A steer or other user input starts a separate content, including after cancellation or compaction.

Turns continue until completion or cancellation. Hosts can opt into a model-step budget with a positive `harness.Config.MaxStepsPerTurn`. That budget includes provider continuations and delegated child steps.

Model and route capabilities come from `schema.LookupModel`. Adaptive Claude routes use effort. Manual thinking budgets always fit within the output cap. `TurnRequest.TaskBudgetTokens` opts into native budgeting on supported routes for real task limits. Native search requires host opt-in and model support. Dynamic MCP discovery stays behind the stable gateway.

## Prompt prefixes and request accounting

Supply a versioned `provider.StablePolicy` and a frozen `provider.ToolManifest` for the chosen role and mode. The harness journals ordered `TurnRequest.Context` with new input before sampling. The host sets `AuthorizationScope` from the actor and accessible project. A changed scope starts a new history boundary. Relay hosts supply `CredentialScope` for the upstream account generation. Keep it stable across short-lived grant renewals and rotate it on account replacement.

Persist the complete `TurnContinuation` from `TurnRequest.Checkpoint` before handing a turn to another worker. The binding covers the frozen policy, ordered tool manifest, native compaction settings, route identity, effort and limits. A missing or mismatched binding stops the turn before sampling. An explicit text output limit permits one continuation without tool activity. The counter survives handoff.

Native replay requires a matching thread, model, route, and owner scope. OpenAI validates an encrypted checkpoint before replacing history and preserves the ordered window returned by standalone compaction. Older records without affinity replay through their canonical conversation content. Gemini GenerateContent uses its documented migration signature for imported tool calls that have no authorized signature. Serializers normalize native JSON object ordering while preserving array order and signed values. Claude writes the rolling tail and the last sampled boundary alongside stable policy and tools, within its four-marker limit. Cache markers can move on older message blocks.

Pass `provider.TurnState` for Codex sticky routing. The harness creates one per epoch and exposes a protected checkpoint on yield or stream failure. Persist these bytes as credentials and restore them only for that epoch. A host relay must enforce the same owner scope when refreshing credentials.

`TurnResult.Requests` and `CompactThreadMeasured` expose attempt outcomes, token-field presence, and versioned HMAC digests of the serialized policy, tool manifest, settings and ordered history. A shared secret diagnostic key enables comparison across workers. The reports contain no prompt text, raw IDs, credentials, signatures, or routing tokens.

## Coding Tools

- `apply_patch` accepts [Codex patch syntax](https://github.com/openai/codex/blob/main/codex-rs/apply-patch/src/lib.rs) for adding, deleting, updating and moving files. It validates every path and hunk before writing, requires unique exact context, and stages writes with rollback on commit errors. Patch paths are workspace-relative. `edit_file` takes `path`, `old_text`, `new_text` and optional `replace_all`, following [Claude Code's exact-edit behavior](https://code.claude.com/docs/en/tools-reference#edit-tool-behavior). Both emit bounded diff previews on `tool_result`.
- `grep` searches text with RE2, optional literal and case-insensitive matching, and a file glob. `glob` finds files using `*`, `?`, character classes and recursive `**`. Both accept a relative file or directory and a result limit, skip hidden descendants and symlinks, and mark capped output. Search uses a bounded Go filesystem walk.
- `update_plan` accepts Codex-style `step` and `status` values and emits `plan_update` with a payload containing `plan: [{content, status}]` and optional `explanation`. Consumers can project that payload as the checklist on their session event.
- `invoke_subagent` (`subagent` alias) runs a foreground child with its own transcript and cache key. Children inherit the parent model and cancellation. Up to four children run concurrently. A caller can set `max_steps` on a child or opt into a shared parent budget. Read-only children can search and read within the delegated directory. Writes require both a directory grant in `TurnRequest.SubagentWritablePaths` and a live `WorkspaceToolset.AuthorizeChildWrite` check on the attached executor before every edit or patch. Child status, output, steps and usage return as structured JSON. [Codex subagents](https://developers.openai.com/codex/subagents) · [Claude Code subagents](https://code.claude.com/docs/en/sub-agents)
- Local and remote Jaz executors support these workspace tools. Deploy `jaz-exec-server` alongside a remote harness to use the rooted `fs/workspace` RPC.

## Model Defaults & Upstream Parity

`gpt-6.3-astra` is available for OpenAI and Codex OAuth with fixed efforts `low`, `medium`, `high`, `xhigh`, and `max`. The harness uses Codex 0.177.1's 272,000-token working window and 244,800-token compaction trigger. The public API has a 1,050,000-token context window, 922,000 max input tokens, and 128,000 max output tokens. Codex's Ultra and Persistent modes use the native runtime. API Persistent reasoning uses a separate background Responses workflow. [OpenAI model reference](https://developers.openai.com/api/docs/models/gpt-6.3-astra) · [Persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning)

Across chat, reasoning, compaction, and image generation, `jaz-harness` tracks the latest official vendor models or matches upstream coding harnesses (**Codex**, **Claude Code**, **Grok CLI**, and **Antigravity / Vertex Gemini**). Callers can always override the model per thread, per turn, or per image request, and compaction runs on the active thread model using the per-model threshold recipe in [AGENTS.md](AGENTS.md).

Canonical defaults are exported by each provider package (`DefaultModel`, `DefaultImageModel`, `openai.DefaultCodexImageModel`, `openaicompat.DefaultMetaModel`, `openaicompat.DefaultOpenRouterModel`) and unified in `schema.ProviderDefaults()` / `schema.DefaultModelForProvider()` / `schema.DefaultImageModelForProvider()` (verified November 2026):

| Provider ID | Default Chat / Reasoning Model | Default Image Model | Authoritative Source Basis |
| --- | --- | --- | --- |
| `openai`, `azure_openai` | `gpt-6.2-sol` (`openai.DefaultModel`) | `gpt-image-2.6-sunburst` (`openai.DefaultImageModel`) | Codex `models.json` priority 1 (`gpt-6.2-sol`) + OpenAI Images API 2.6 flagship (`gpt-image-2.6-sunburst`, Nov 2026) |
| `codex_oauth` (`codex`) | `gpt-6.2-sol` (`openai.DefaultModel`) | `gpt-image-2` (`openai.DefaultCodexImageModel`) | Codex `models.json` priority 1 (`gpt-6.2-sol`) + upstream `codex-rs/ext/image-generation` `IMAGE_MODEL` (`gpt-image-2`) |
| `anthropic`, `vertex_anthropic`, `bedrock_anthropic` | `claude-opus-5-5` (`anthropic.DefaultModel`) | Fallback `provider.ImageGenerator` | Claude Code `cc` catalog default & `provider_alias_targets.opus` + Anthropic API flagship (`claude-opus-5-5`) |
| `grok` (`xai`) | `grok-4.7` (`grok.DefaultModel`) | `grok-imagine-image-2.0` (`grok.DefaultImageModel`) | Grok CLI `default_model` (`grok-4.7`) + xAI Images API active model (`grok-imagine-image-2.0`) |
| `gemini`, `vertex`, `vertex_interactions` | `gemini-4-neon` (`gemini.DefaultModel`) | `gemini-nano-banana-2.1` (`gemini.DefaultImageModel`) | Antigravity / Vertex Gemini 4 balanced coding flagship (`gemini-4-neon`) + Google AI / Vertex AI GA image model (`gemini-nano-banana-2.1`, replacing deprecated `gemini-2.5-flash-image`) |
| `meta` (`llama`) | `Llama-4-Maverick-17B-128E-Instruct-FP8` (`openaicompat.DefaultMetaModel`) | Fallback `provider.ImageGenerator` | Meta Llama API latest official flagship (`Llama-4-Maverick-17B-128E-Instruct-FP8`) |
| `openrouter` | `openai/gpt-6.2-sol` (`openaicompat.DefaultOpenRouterModel`) | Fallback `provider.ImageGenerator` | Latest OpenAI flagship route on OpenRouter |
| `bedrock_openai` | `openai.gpt-oss-120b` (`openaicompat.DefaultBedrockOpenAIModel`) | Fallback `provider.ImageGenerator` | AWS Bedrock OpenAI-compatible open-weight default |

### Provider Wire Highlights

- **OpenAI & Codex OAuth (`openai`, `azure_openai`, `codex_oauth`):** `prompt_cache_key`, `session_id`, `x-codex-turn-state` sticky routing, encrypted reasoning replay, `~/.codex/auth.json` interop with serialized refresh-token rotation, hosted `web_search` & `image_generation` (`image_generation_call` continuity), and `/responses/compact` (`configuration_update` stripping).
- **Anthropic (`anthropic`, `vertex_anthropic`, `bedrock_anthropic`):** Verbatim signed `thinking` + `redacted_thinking` across tool loops, `<=4` `cache_control` breakpoints, `web_search` + `web_fetch` full replay preserving `tool_use_id`, native `defer_loading` + BM25 tool search, native `compact_20260112`, and Bearer/Relay mode.
- **Grok (`grok`, `xai`):** Native `/v1/responses` with `x_search` + `web_search` + `code_interpreter`, `x-grok-conv-id` KV cache affinity, verbatim `xs_*`/`ws_*`/`ci_*` hosted-call preservation, and top-level `response.citations` capture.
- **Google Gemini (`gemini`, `vertex`, `vertex_interactions`):** Vertex `v1beta1` `:streamGenerateContent` (`toolConfig.includeServerSideToolInvocations: true`) and stateless `Interactions API` (`store: false`), Gemini 4 `XHIGH` / safe `LOW` thinking (no `MINIMAL`, no `temperature`/`topP`/`cachedContent`), first-parallel `thoughtSignature` placement, multimodal `functionResponse.parts`, `continuation_token` loops, and Relay mode.

## Core Features

- **0-Pod Goroutine Runtime:** Hosted turns (chat, search, deferred MCP, `skills_read`, plugins) run as pure Go goroutines with zero child processes and zero sandbox pods.
- **Immutable Eager Core & Strictly Deferred External Tools:** Workspace, image generation, run control, and discovery tools form a small, immutable schema; all external MCP and plugin tools stay strictly deferred (zero mid-thread schema mutation) while preserving multimodal image results through `call_tool`.
- **KV-Cache-Safe Compaction & Cross-Provider Fallback:** Prefix bytes are never mutated in-place turn-by-turn before a committed checkpoint; quality-tuned thresholds compact 1M/2M models well below raw limits (see [AGENTS.md](AGENTS.md)) with per-model/global overrides, 12,288-token summary caps with truncation detection, native Anthropic/OpenAI server compaction, and guaranteed readable fallback digests when switching providers mid-thread.
- **Latest MCP + SEP-2640 Skills over MCP (`io.modelcontextprotocol/skills`):** Streamable HTTP, SSE, and stdio MCP client plus embeddable server supporting `skills/list`, `skills/get`, `skill://` URIs, `resources/read`, `resources/directory/read`, SHA-256 verification, multimodal tool outputs, and untrusted-origin framing.
- **Cloud-Ready Interfaces:** Pluggable `store.Store`, zero-secret `RelayMode` / `BearerAuth` for native LLM relays, configurable `provider.ImageGenerator`, and `TurnRequest.Heartbeat` hooks for durable workers.

## Sandbox Exec Daemon (`jaz-exec-server`)

`cmd/jaz-exec-server` and `executor/execserver` provide a tiny, zero-external-binary, pure-Go sandbox executor daemon and client implementing `executor.Executor` over authenticated WebSocket JSON-RPC 2.0:

- **Fail-Closed Capability-Token Auth + Health Probe:** WebSocket upgrades on `/` and `/ws` require an `Authorization: Bearer <token>` header verified in constant time against a SHA-256 digest (`--token-sha256`, `--token-file`, or `--token`, plus `JAZ_EXEC_TOKEN_SHA256` / `JAZ_EXEC_TOKEN_FILE` / `JAZ_EXEC_TOKEN`). Unauthenticated `GET /healthz` returns readiness metadata (`ok`, `protocol_version`, `workspace_dir`).
- **Filesystem RPCs (`fs/*`):** Clean POSIX paths (with optional `--restrict-workspace` symlink-aware containment), bounded reads (`--max-read-bytes`, default 32 MiB), atomic writes with automatic parent directory creation (`fs/writeFile`), `fs/readFile`, `fs/listDir`, `fs/stat`, `fs/mkdirAll`, `fs/remove`, and `fs/rename`.
- **Full Process Lifecycle (`process/*`):** One-shot `process/exec` (`Exec`) with hard timeouts capped by `--max-exec-timeout` (default 30 minutes), plus streaming interactive `process/start` (`ExecStart` with `PipeStdin`), `process/write` (`ExecWriteStdin` + optional EOF), `process/read` (`ExecRead` with `afterSeq` + long-poll `waitMs`), and `process/terminate` (`ExecTerminate`). Every process runs in its own Unix process group (`Setpgid`) with `SIGTERM` → grace → `SIGKILL` cleanup on timeout, cancellation, termination, disconnect, or shutdown so orphan child processes never leak.

```bash
# Run jaz-exec-server with SHA-256 bearer capability auth
TOKEN="replace-with-random-capability-token"
TOKEN_HASH="$(printf '%s' "$TOKEN" | shasum -a 256 | awk '{print $1}')"
go run ./cmd/jaz-exec-server \
  --listen :8080 \
  --workspace /workspace \
  --token-sha256 "$TOKEN_HASH"
```

## Quick Start

```bash
go test -race -count=1 ./...
go build ./...
```

## License

MIT — see [LICENSE](LICENSE).
