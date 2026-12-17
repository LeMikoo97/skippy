# skippy-inference-api

Reusable inference HTTP and WebSocket frontend primitives for standalone
Skippy and embedding runtimes. The router serves OpenAI-compatible routes,
Anthropic Messages, and SystemOne through one backend and lifecycle contract.

This crate owns the public API shapes and route machinery that should not be
duplicated inside `skippy-serving`. Stage server code should provide a thin
backend adapter that implements the frontend trait, while this crate handles
request/response JSON, OpenAI-style errors, model discovery, generation,
embedding, rerank, audio, streaming Server-Sent Events framing, and the
OpenResponses (`/v1/responses`) HTTP and WebSocket adapter. An embedding host
uses this as the shared inference frontend for embedded single-stage and
stage-split serving. Responses conversation state is opt-in: the front door a
client connects to owns the `ResponseStore`, and stateless backends only see
fully expanded turns.

Host-local compatibility wrappers should stay thin. Request normalization,
Responses API translation, stream-chunk parsing, stream usage conversion, and
upstream error mapping are owned here so the host binary and staged runtimes do
not grow separate OpenAI compatibility layers.

[`chat::identifiers`](src/chat/identifiers.rs) owns response and tool-call ID
normalization for HTTP and native chat adapters. Each stream retains the first
response ID and creation time across reasoning, text, tool calls, and usage.

The compatibility target is the mesh OpenAI surface, not llama-server process
compatibility. Request fields such as tools, structured-output shape,
logprobs, and `/v1/responses` are parsed and normalized here; backend support
is advertised or rejected explicitly by the runtime adapter.

## OpenAI Chat alignment

The Chat Completions and Completions wire shapes follow the recorded OpenAI
reference where it can be verified against a live response:

- Every Chat envelope carries `service_tier: "default"`; every choice carries
  `logprobs` (null unless the backend provides logprobs), and every assistant
  message carries `annotations: []` and `refusal: null`. Usage carries
  `prompt_tokens_details` and `completion_tokens_details` (zeroed here; the
  local runtime has no audio or cached-prefix accounting for them).
- Chat streams stamp one frontend-minted id and creation time across the role
  prelude, deltas, finish, and usage chunks, even when the backend mints its
  own per event. The role prelude delta is
  `{content: "", refusal: null, role: "assistant"}`. With
  `stream_options.include_usage`, every chunk emits `"usage": null` and one
  final usage chunk closes the stream before `[DONE]`; without it the `usage`
  key is absent. The finish chunk precedes the usage chunk.
- `n` up to 128 fans out. The backend generates one choice at a time; choice
  i uses `seed.wrapping_add(i)`. Non-streaming responses merge usage (prompt
  counted once) and keep the first backend call's id/created. Streaming
  repeats the role chunk per choice index, rewrites every chunk index, and
  emits one aggregated usage chunk when requested. `best_of` above 1 remains
  rejected. `/v1/completions` fans out prompt arrays the same way with
  prompt-major choice indexes (`p * n + i`).
- `GET /v1/models/{model_id}` retrieves one non-task model by exact id.
- Chat chunk payloads are padded to the 256-byte obfuscation profile by
  default, matching the Responses profile; `stream_options.include_obfuscation:
  false` opts out. Completions chunks are not padded. Mid-stream chat error
  events stay unpadded, and Responses SSE no longer appends a `data: [DONE]`
  sentinel.
- Unknown top-level request fields are still accepted deliberately: the
  internal surface (`top_k`, `min_p`, `grammar`, `thinking`, and roughly 40
  documented extensions) travels in the same object. Member-level rejection
  applies only to `stream_options`, where OpenAI rejects unknown members.

Deliberate exclusions: no completion store (so `GET /v1/chat/completions`
returns 405 and `metadata` with explicit `store: false` fails), no
`system_fingerprint` value, forced `tool_choice` is a backend-gated
constrained-decoding follow-up, and the legacy Completions envelope keeps its
shape because OpenAI's `/v1/completions` cannot be probed with chat models.

For the concrete benchy command and contract, see
[`docs/LLAMA_BENCHY.md`](../../docs/LLAMA_BENCHY.md).

## Generation boundary

[`generation`](src/generation.rs) owns the shared generation request, result, and
ordered event stream. OpenAI Chat Completions and Anthropic Messages adapt their
wire types at the frontend boundary. Backends, hooks, guardrails, and embedded
callers use `GenerationRequest`, `GenerationResponse`, and `GenerationEventStream`;
import these from `skippy_inference_api::generation`.

The generation envelopes deliberately do not implement Serde. HTTP object tags,
JSON field omission, and SSE framing belong to protocol adapters. The OpenAI
adapter provides explicit owned conversions to/from the existing `chat` wire
types. Anthropic translates directly to/from generation types. An embedding application's raw
OpenAI upstream adapter and native template inputs retain their existing wire
representations.

This boundary preserves existing controls and their precedence, ordered content,
tool-call/result identifiers, finish reasons, usage, and extension values.
Flexible roles, tool schemas/arguments, media payloads, and unknown fields retain
their existing representations and validation; introducing stricter enums or
rejecting ignored fields is outside this migration. The two token-limit controls
remain distinct because request defaults and hooks rely on their provenance.
SystemOne remains a separate `system_one` operation with its own request/response.
Cancellation, request identity, and lifecycle observation remain in
`InferenceRequestContext` and the existing wrappers.

Rust backend implementors must migrate their signatures and hooks to the new
owned types. HTTP clients require no changes. The recorded
[wire characterization](tests/fixtures/README.md) compares actual routes against
the pre-migration main, including ordered SSE output and backend context.

## Supported API Surface

`GET /v1/models` can include a `thinking` summary from the loaded template
probe. A binary template can report
`{"reasoning_parser":true,"efforts":["none","high"]}`. `reasoning_parser`
reports whether the native parser recognizes reasoning in the default render.
`null` means the probe had no evidence about the parser. `efforts` reports
controls observed in template renders. For a binary template, the probe
prefers `high` as the enabled value when that render succeeds. Clients send
their chosen value as `reasoning.effort`. An absent `thinking` object means
the model has yet to be probed.

Thinking is requested off by default. A reasoning model whose template ignores
that control may still emit `reasoning_content` before `content`. A response cut
off by `max_tokens` can therefore contain reasoning with no final answer.

### Reasoning controls

| Endpoint | Request fields |
| --- | --- |
| `POST /v1/responses` | `"reasoning": {"effort": "high"}`. Uses the [Open Responses](https://www.openresponses.org/reference) values `none`, `low`, `medium`, `high`, and `xhigh`. |
| `POST /v1/chat/completions` | `"reasoning_effort": "high"`. Also accepts the [OpenAI](https://developers.openai.com/api/docs/guides/reasoning) values `minimal` and `max`. |
| `POST /v1/messages` | `"thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "high"}`. Uses the [Claude](https://platform.claude.com/docs/en/build-with-claude/thinking) values `low`, `medium`, `high`, `xhigh`, and `max`. |

Use effort `none` on the OpenAI routes or `"thinking": {"type": "disabled"}`
on Messages to request that a model skip thinking. Canonical effort takes
precedence over template-specific thinking toggles and effort kwargs. Custom
template kwargs unrelated to those controls still pass through. The observed
capabilities in `GET /v1/models` describe template behavior and depend on the
loaded model. Effort levels are relative settings and can share a runtime
budget.

Messages also accepts manual thinking with
`"thinking": {"type": "enabled", "budget_tokens": 1024, "display": "omitted"}`.
The thinking budget must be at least 1,024 and smaller than the request's
`max_tokens`, which covers the entire output. In manual mode the explicit
budget applies alongside the requested effort. When the request omits
`output_config.effort`, manual thinking uses `high`. Token counting uses
the thinking configuration for the prompt and has no output limit.

The Responses endpoint can emit raw reasoning in typed reasoning items, and
Chat Completions exposes it through the Skippy `reasoning_content` extension.
With `thinking` type `enabled` or `adaptive`, Messages returns the model's
reasoning as a leading `thinking` block (streamed as `thinking_delta` then
`signature_delta`). Skippy has no verifiable signature, so `signature` is an
empty string; echoed thinking blocks are accepted and left out of the prompt.
Explicit `display: "omitted"`, a disabled or absent `thinking`, and the
OpenAI-upstream wire adapter return no thinking block. Messages does not support
the `between_tools` mode. Explicit requests for summaries return an error on both Messages and
Responses.

For Responses clients using a flat `reasoning_effort` or a legacy top-level
thinking toggle, send `reasoning.effort` instead. The Responses endpoint rejects
legacy reasoning object fields such as `enabled`, `max_tokens`, and `exclude`
and legacy flat reasoning budget fields. Chat Completions still accepts its
legacy extensions, including the internal bridge's reasoning object, for
existing callers. Send flat `reasoning_effort` in new Chat Completions clients.

### Endpoints and fields

| Surface | Status | Notes |
|---|---|---|
| `GET /v1/models` | Supported | Returns backend-provided model objects with opaque ids such as `org/repo:Q4_K_M`. |
| `GET /v1/models/{model_id}` | Supported | OpenAI-style retrieve by exact id. The wildcard path accepts repo-style ids containing `/`; unknown ids return the `model_not_found` envelope. |
| `POST /v1/chat/completions` | Supported | Handles streaming and non-streaming response shapes. |
| `POST /v1/completions` | Supported | Handles streaming and non-streaming response shapes. |
| `POST /v1/responses` | HTTP/SSE subset | Uses the shared Responses state machine described below; unsupported capabilities fail explicitly. |
| `GET /v1/responses` | Standalone WebSocket subset | Accepts sequential `response.create` turns and emits the same JSON event objects as Responses SSE, without SSE framing or `[DONE]`. |
| `POST /v1/responses/compact` | Supported subset | Produces process-local, model-bound encrypted compaction items for a later Responses request. |
| `POST /v1/messages` | Supported | Translates Anthropic Messages requests through the shared generation backend and returns Anthropic JSON or SSE. |
| `POST /v1/messages/count_tokens` | Supported | Uses the shared backend token counting operation. |
| `GET /v1/models/{id}` | Supported | One model object, or 404. Both model routes use the Anthropic shape (`type`, `display_name`, `created_at`, `has_more`) when the request carries `anthropic-version`; the Anthropic list also honours `limit` (1–1000, default 20), `after_id` and `before_id`. |
| `POST /v1/decisions` | Backend-gated | Scores text against predicate, choice, and score questions through the selected model's `system_one` operation. |
| `POST /v1/systemone` (canonical; legacy alias `POST /systemone`) | Backend-gated | Dispatches to the backend's `system_one` operation; the default implementation reports unsupported. |
| `POST /v1/embeddings` | Supported | String and token inputs, float or base64 vectors, usage accounting. Runtime support is model-gated. |
| `POST /v1/rerank` | Supported | Cross-encoder query/document scoring with optional document return. Runtime support is model-gated. |
| `POST /v1/audio/speech` | Supported | Binary response with format-specific content type. The native backend currently produces WAV or PCM and accepts only `voice: "default"`; speaker selection fails with a structured unsupported error. |
| `POST /v1/audio/transcriptions` | Supported | Bounded multipart audio upload with JSON or text response. Runtime support is model-gated. |
| `POST /v1/audio/translations` | Supported | Bounded multipart audio upload translated to English, with JSON or text response. Runtime support is model-gated. |
| `GET /health` / `GET /healthz` | Supported | Lightweight liveness probes for hosts and CI smoke tests. |
| `GET /readyz` | Supported | Backend readiness probe that verifies model discovery through `InferenceBackend::models`. |
| Server-Sent Events | Supported | Emits OpenAI-style JSON chunks and `[DONE]` on Chat and Completions streams. Chat chunks are padded to the 256-byte obfuscation profile by default (`stream_options.include_obfuscation: false` disables it); Completions chunks are unpadded. Responses SSE omits the `[DONE]` sentinel, matching OpenAI. |
| `model` | Supported | Opaque exact-match id; Hub refs such as `org/repo:Q4_K_M` pass through without frontend parsing. |
| `messages` | Supported | String and text-part content are parsed; stage backend applies the model chat template through llama.cpp `llama-common`. |
| `prompt` | Supported | String, string-array, and token prompts are accepted. Array prompts fan out to one backend generation per element; scalar token prompts keep their existing lossy join in the local runtime. |
| `max_tokens` / `max_completion_tokens` | Parsed | Chat/Completions behavior is unchanged; the backend decides enforcement. |
| Responses `max_output_tokens` | Frontend-validated | Accepts `null` or JSON integers from 16 through `u32::MAX`. For compatibility, Responses also accepts `max_tokens`, `max_completion_tokens`, and the legacy llama.cpp `n_predict`; canonical `max_output_tokens` wins by presence, including `null`, then `max_tokens`, `max_completion_tokens`, and `n_predict`. Only the effective value is validated; every losing alias is removed before capture and forwarding so mixed-version peers receive one `max_tokens` field. The effective value is echoed and inherited. The Open Responses schema has no upper bound; larger schema-valid integers fail explicitly as unsupported because the current Chat generation boundary is `u32`, and are never clamped. Ordinary Chat Completions handling of `n_predict` is unchanged. |
| `stop` | Parsed | Backend decides enforcement. |
| `n` / `best_of` | Parsed | `n` up to 128 fans out: non-streaming returns re-indexed choices from sequential backend calls (seed derived per choice); streaming repeats the role chunk per choice and aggregates usage into one final chunk when `include_usage` is set. `best_of` above 1 stays rejected. |
| `temperature`, `top_p`, `seed` | Supported | Stage backend passes supported sampling controls to llama.cpp sampling. |
| penalties / `logit_bias` | Supported | Presence/frequency/repeat penalties and token-id logit bias are passed to llama.cpp. |
| Chat `logprobs` / `top_logprobs` | Frontend-compatible | Parsed, validated, and preserved with the existing Chat contract. Backend decides whether logits/probability data can be produced. |
| Responses `top_logprobs` | Frontend-validated | Accepts `null` or integers from 0 through 20. Any non-null value, including zero, enables backend logprobs without requiring the non-schema `logprobs` field; `include: ["message.output_text.logprobs"]` also enables them. |
| `tools` / `tool_choice` | Responses-enforced; Chat backend-gated | Responses validates function identifiers and references at ingress. Its `allowed_tools` keeps the complete `tools` array visible to the backend, reduces only the backend choice to its effective mode, and rejects terminal calls outside the original allowed set. Chat Completions preserves tool settings; the backend decides generation support. |
| `max_tool_calls` | Responses-enforced | Accepts positive JSON integers through `u64::MAX` or `null`, inherits across continuations, and fails the whole response with `tool_call_limit_exceeded` when generated calls exceed the effective cap. The field is never forwarded to Chat backends. |
| `parallel_tool_calls` | Responses-enforced | `false` permits at most one function call generated for the current response. The backend still receives the hint, while the ingress rejects a backend that returns multiple calls. Omitted, `true`, and `null` permit multiple calls. |
| `response_format` | Frontend-compatible | Text and structured-output shapes are parsed and preserved. Backend decides whether constrained decoding is available. |
| OpenAI-style error envelope | Supported | Includes strict `type`, `param`, and `code` fields. Chat validation matches the recorded OpenAI envelopes for missing model, absent `messages` (`missing_required_parameter`), empty `messages` (`empty_array`), out-of-range `temperature`/`top_p`/penalties (`decimal_above_max_value`/`decimal_below_min_value`), `stream_options` without `stream`, and unknown `stream_options` members (`unknown_parameter`). Malformed JSON uses OpenAI's parse-error text without a machine-readable code. `metadata` requires `store` to be enabled. Top-level unknown request fields remain accepted as the internal extension surface (`top_k`, `grammar`, `thinking`, and others). |
| OpenAI-style HTTP fallbacks | Supported | Unknown routes, unsupported methods, invalid JSON, and oversized JSON return the shared error envelope. |
| Request body limit | Supported | Configurable via `InferenceFrontendConfig`; defaults to 4 MiB. |
| Request IDs | Supported | Reuses only a valid UUID `x-request-id`; missing or invalid values are replaced with a generated UUID. Every response returns the canonical hyphenated UUID and the frontend emits a tracing event with method, URI, status, and request ID. |
| Client nonce | Supported | Accepts `x-capsule-client-nonce` when it contains one valid UUIDv4; otherwise the frontend creates a fresh nonce. Responses echo it. A frontend-created nonce also carries `x-capsule-nonce-origin: frontend`; inbound origin markers are stripped. |
| Backend timeout | Supported | Configurable via `InferenceFrontendConfig` or `SKIPPY_OPENAI_BACKEND_TIMEOUT_SECS`; defaults to 600 seconds (`0` disables it) and maps timeouts to OpenAI-shaped 504 errors. The deadline covers the whole completion. |
| Agent session header | Supported | Set `SKIPPY_AGENT_SESSION_HEADER` to accept a trusted upstream header as the stable agent-session identity. |
| Vision input | Supported | Preserved through chat/Responses content parts and executed by projector-backed runtimes. |
| Non-chat staging | Fail closed | Embedding, rerank, encoder-decoder, and speech-synthesis models currently require an unsplit full-model runtime. |

### Responses lifecycle and continuation

The shared Responses adapter owns JSON and SSE lifecycle events, reasoning and
function-call output items, structured-output request translation, usage detail
objects, and terminal status mapping. A caller that supplies a
`ResponseContinuation` can store completed turns and restore the full input and
output transcript for `previous_response_id`. Effective generation controls
inherit when omitted and explicit child values override them. For
`max_output_tokens` and `top_logprobs`, explicit `null` clears an inherited
value; the response resource reports the effective configuration, including
the default `top_logprobs: 0` after a clear. Instructions are per-turn and never
inherit. Failed and incomplete turns are never retained. The store is bounded,
in-memory, and caller-scoped.

Conversation state lives only at the front door a client connects to.
`InferenceFrontendConfig::default()` holds no `ResponseStore`, so an embedded
backend that serves turns another ingress prepared stays stateless: responses
report `store: false` and every `previous_response_id` is not found.
Standalone `skippy serve` opts in with `with_configured_response_storage()`;
set `SKIPPY_RESPONSE_STORAGE=off` to turn that off. A stored turn is visible
only to the caller scope that created it. Plain HTTP and WebSocket clients get
the host-local scope only from a direct loopback connection without any proxy
header (`Forwarded`, `X-Forwarded-For`, `X-Real-IP`, `Via`,
`CF-Connecting-IP`, `True-Client-IP`); hosts with authenticated callers pass
their own `CallerScope`. Responses WebSocket upgrades that carry a browser
`Origin` are refused with 403 unless the origin is loopback or matches `Host`.

Streamed Responses use provider-profile payload padding by default. Omitted or
`null` `stream_options`, and an empty object, enable it;
`stream_options.include_obfuscation: false` disables it for HTTP/SSE. The
recognized member is captured by the ingress turn and removed before Chat
backend passthrough, while `include_usage` and unknown stream-option extensions
retain their existing behavior. WebSocket `response.create` continues to reject
`stream_options` by presence and therefore always uses the enabled default.

The implemented profile adds an `obfuscation` string only to output-text,
reasoning-text, reasoning-summary-text, and function-call-argument delta events.
It uses 1–256 operating-system-random URL-safe Base64-alphabet characters so
each event's compact JSON body is a multiple of 256 bytes; an already aligned
placeholder receives a full 256-character block. Padding is applied after the
final event type and sequence number are assigned and before bounded replay or
quarantine admission and storage commit. Response resources and stored output
remain unchanged. This 256-byte profile is an implementation choice, not a
mandatory Open Responses algorithm, and it provides no redaction, encryption,
privacy, or traffic-analysis guarantee.

Responses input is never silently compacted. An omitted or `null` `truncation`
field and explicit `"disabled"` all normalize to the internal
`mesh_compact: false` backend marker, overriding a conflicting caller extension;
`"auto"` remains unsupported and is rejected. This guarantee applies to HTTP,
SSE, and WebSocket turns. Ordinary Chat Completions keeps its existing
`mesh_compact` behavior, and `/v1/responses/compact` remains the separate,
explicit compaction operation.

The request boundary validates the schema shapes it consumes before response
capture, continuation lookup, or backend translation. `instructions` is a
string or `null`. `metadata` is `null` or an object of at most 16 string pairs;
keys are at most 64 Unicode characters and values at most 512. Both
`safety_identifier` and `prompt_cache_key` are `null` or strings of at most 64
Unicode characters. A safety identifier remains opaque correlation metadata:
it is echoed with the response and does not activate a monitoring or protection
service.

`text` and `reasoning` are each `null` or objects. Existing `text.format`
translation is supported, while a non-null `text.verbosity` is unsupported.
`reasoning.effort` accepts the schema values `none`, `low`, `medium`, `high`,
and `xhigh`, subject to the selected model's existing capability checks. A
non-null `reasoning.summary` is unsupported. See the reasoning controls above
for migration from legacy thinking fields.

Tool authorization belongs to that ingress-owned turn. Continuations inherit
the original `allowed_tools` object, including an omitted `mode` defaulting to
`auto`; response resources echo that effective mode while backend requests
retain every declared schema. JSON output is validated before storage. SSE and
WebSocket streams quarantine the bounded suffix beginning with the first tool
fragment, assemble the complete function name, ID, and string arguments, then
atomically replay only authorized calls. A rejection emits a gap-free failed
terminal, exposes no executable call event, and updates neither shared nor
connection-local continuation state. `required` is enforced on completed
responses; an incomplete response may end without a call. `none` rejects any
tool-call fragment. `max_tool_calls` counts every generated function call in
the current response, including repeated names. Reaching the cap completes;
exceeding it fails the entire response with empty output, and quarantined calls
are neither exposed nor retained. An omitted child value inherits the cap,
explicit `null` clears it, and every response starts a fresh count.

Enforcement is post-generation because the cap is not forwarded to Chat
backends. Values above 128 are accepted and echoed without clamping, but the
independent internal 128-call safety ceiling still applies. Parsing is exact
for positive JSON integers through `u64::MAX`; larger mathematical integers
are rejected. This layer executes no tools, so rejection creates no hidden tool
side effects here. `parallel_tool_calls: false` uses the same original-ingress
policy and quarantine boundary: it permits zero or one generated call for the
current response, does not count calls restored in input history, and fails a
two-call result with `tool_call_limit_exceeded`. The raw `false` hint remains in
the normalized Chat backend request, while ingress validation remains
authoritative if a backend or later transform returns multiple calls. Omitted
and `true` values permit multiple calls; `null` resets the effective value to
`true`. Continuations
inherit a prior raw value when omitted, while each response starts a fresh
count.

`GET /v1/responses` upgrades the standalone Axum frontend to the April 2026
Open Responses WebSocket transport. It processes exactly one turn at a time,
keeps a bounded pending queue, applies the ordinary request-body limit to both
messages and frames, and closes after an absolute 60-minute lifetime including
active generation. Each turn uses the same `ResponsesTurn`, backend request,
`ResponsesStream`, cancellation, usage, and lifecycle machinery as HTTP/SSE.
The wire carries the streaming JSON objects directly; it does not carry SSE
`event:`/`data:` lines or `[DONE]`.

The connection retains only its latest completed response, including
`store:false`, and charges the entire ancestor transcript against a byte cap.
A `store:true` turn may fall back to the caller-scoped process-memory store;
`store:false` never does. Failed continuations evict only the referenced local
entry. The reusable `ResponsesSession` prepares expanded, transport-neutral
turns so another ingress can route each turn independently rather than pinning
or tunnelling the socket to a worker.

`POST /v1/responses/compact` runs a non-streaming summary pass over explicit
input and, optionally, the transcript resolved from `previous_response_id`.
Its `response.compaction` output retains user messages and seals the summary
plus unresolved typed function calls in authenticated `encrypted_content`.
Restoration expands the summary and then those pending calls before any newly
appended `function_call_output`; calls already completed in a parallel group
are omitted.

The encryption key exists only in the ingress process. An item is accepted
only at that same process with the exact model ID; restart, another ingress,
model changes, tampering, malformed data, and size violations fail closed.
Compaction resources are not stored Responses turns and do not provide a
continuation `previous_response_id`: clients continue by resending the returned
`output` items, not by referencing the compaction resource ID. A compact
request may still consume a previously stored response ID as source history.

This is not a claim of full Open Responses conformance. Background execution,
automatic truncation, hosted tools, encrypted reasoning,
non-default service tiers, and verbosity are unsupported and are rejected.
Compaction is limited to the process-local contract above; it is not portable
provider state. A host that fronts other inference servers reuses this session
at its own ingress, keeps the `ResponseStore` there, and routes each prepared
turn independently; its backends keep the default stateless
`InferenceFrontendConfig` and never accept an already-upgraded Responses
session.

## Shape

```mermaid
flowchart TB
    C["OpenAI-compatible, Anthropic, and SystemOne clients"] --> R["skippy-inference-api<br/>Axum routes"]
    R --> Parse["request parsing<br/>validation<br/>protocol translation"]
    Parse --> B["InferenceBackend implementation"]
    B --> Local["embedded single-stage<br/>skippy runtime"]
    B --> Chain["mesh stage-0 route<br/>skippy-stage/2 chain"]
    Local --> Resp["protocol response JSON or SSE"]
    Chain --> Resp
    Resp --> R
    R --> C
```

The backend boundary below is a partial generation example. The complete
[`InferenceBackend` trait](src/backend.rs) also defines `embeddings`, `rerank`,
`audio_speech`, `audio_transcription`, and `audio_translation`; override their
default unsupported responses to serve the corresponding non-chat endpoints.
Non-streaming generation also has context-aware variants; their default
implementations delegate to the corresponding request-only methods.

```rust
#[async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>>;
    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse>;
    async fn chat_completion_with_context(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse>;
    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream>;
    async fn completion(
        &self,
        request: CompletionRequest,
    ) -> InferenceResult<CompletionResponse>;
    async fn completion_with_context(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionResponse>;
    async fn completion_stream(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream>;
}
```

## Model Identity

`skippy-inference-api` treats model ids as opaque OpenAI-facing strings. For
Host-owned routing, the expected user-facing form is a Hugging Face coordinate
plus artifact selector, for example `org/repo:Q4_K_M`. The suffix is an artifact
selector, not a stage-server topology or serving-backend variant.

Backends should advertise the exact ids they accept through `/v1/models` and
perform exact string matching on requests. Resolution to a concrete Hugging Face
revision, GGUF file, split-shard distribution, local runtime, or staged binary
chain remains backend-owned.

## Request Tiers

Every request carries an `InferenceRequestClass` with a tier (`local`,
`trusted` or `mesh`, highest first) and a private cache partition flag.
The public standalone router uses the default local class. An embedding
host behind a trusted upstream can enable
`InferenceFrontendConfig::with_trusted_request_class_headers` to read
`x-skippy-request-tier` and `x-skippy-cache-partition`. The upstream must
strip client-supplied values and stamp its own classification. The router
sets the class on `InferenceRequestContext`. Embedding hosts that call a
backend directly set it on the context. A backend reads the class from the context and stamps it on the
`GenerationRequest` (`request_class`) for its hooks; request bodies never set
it. `InferenceRequestClass::cache_namespace` turns the class into the cache
namespace prefix (`tier:<partition>:`) that keeps each tier's, and each side
of the private line's, cached prefixes apart; a `local`, non-private request
keeps the plain namespace.

## Backend Responsibility Matrix

| Area | Frontend responsibility | Backend responsibility | Status |
|---|---|---|---|
| `/v1/models` | Route shape and model-object serialization | Advertise exact full model refs accepted by the runtime | Supported |
| `/v1/chat/completions` | Parse common and advanced fields, stream/non-stream envelopes | Tokenization, sampling, stop handling, usage, feature execution | Supported with backend feature guards |
| `/v1/completions` | Prompt parsing and response envelopes | Token prompts, sampling, stop handling, usage | Supported with backend feature guards |
| `/v1/responses` | Own the shared HTTP/SSE and WebSocket lifecycle and continuation state at the front door (standalone Skippy or an embedding host ingress) | Execute the resulting chat/completion request | Partial; explicit gaps above |
| `/v1/responses/compact` | Resolve history, validate terminal summary/usage, and seal process-local state | Produce one complete summary with usage | Supported subset; non-streaming and ingress-bound |
| `/v1/embeddings` | Parse OpenAI input/encoding shapes and serialize vectors | Tokenize or accept token IDs, pool, normalize, and report usage | Supported for compatible local full models |
| `/v1/rerank` | Parse query/documents and serialize ranked results | Execute classifier scoring and report usage | Supported for compatible local full models |
| `/v1/audio/*` | Parse JSON or bounded multipart bodies; return JSON, text, or binary media | Execute TTS or projector-backed speech recognition | Supported for compatible local full models |
| HTTP operations | Health/readiness, fallbacks, payload limits, content-type handling | Model readiness and backend timeouts | Supported |
| Streaming | SSE chunks, `[DONE]`, cancellation context | Produce deltas, usage, and optional logprob/tool metadata | Supported with backend feature guards |
| Chat templates | Preserve OpenAI message shape | Apply model-aware chat templates through the skippy ABI | Backend-owned |
| Sampling | Parse OpenAI sampling fields | Apply supported llama sampling controls and reject unsupported knobs | Backend-owned |
| Stop handling | Preserve stop fields | Hold back streamed text enough to avoid leaking stop strings | Backend-owned |
| Context limits | Carry requested limits | Validate prompt plus generation against `ctx_size` | Backend-owned |
| Concurrency | Request timeout and cancellation | Runtime slots, batching, lane pools, and backpressure | Backend-owned |
| Cache behavior | Request IDs for correlation | Prefix/state cache policy and telemetry | Backend-owned |
| Errors | Shared OpenAI error envelope | Return precise unsupported/runtime errors | Supported |
| Usage accounting | Response field shape | Prompt/completion/total token counts | Backend-owned |
| Multi-choice generation | Parse `n` / `best_of`, fan out `n` and prompt arrays as sequential backend calls, merge usage and re-index choices | Generate each choice (per-call seed derived from the request seed) | Supported |
| Logprobs | Parse and preserve request/response shape | Expose logits/probabilities | Frontend ready; backend-gated |
| Tools/function calling | Parse and preserve tool schemas and tool-call response shape | Generate tool calls | Frontend ready; backend-gated |
| JSON schema/grammar | Parse and preserve `response_format` | Constrained decoding | Frontend ready; backend-gated |
| Non-chat workload gates | Preserve request/response contracts and structured errors | Probe the native model class and reject unsupported stage shapes | Supported |
| Metrics | Request IDs and tracing context | Stage/OpenAI telemetry emitted to `metrics-server` | Supported |

## Stage-Server Integration

`skippy-serving` and mesh use this crate by implementing `InferenceBackend` for a
small adapter:

- local text/runtime backend for single-stage smoke tests
- staged chain backend that connects to the first `serve-binary` endpoint

That keeps `serve-openai` and the embedded mesh path thin: parse or build the
runtime config, construct the backend, pass it to `skippy_inference_api::router`,
and serve the Axum app.

See [`docs/NON_CHAT_MODELS.md`](../../docs/NON_CHAT_MODELS.md) for endpoint
examples, execution boundaries, and certification policy.
