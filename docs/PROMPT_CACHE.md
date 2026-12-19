# Skippy OpenAI prompt cache

Skippy reuses exact token prefixes through a radix tree. A cache entry owns its
native continuation state independently of a request or an execution lane.
Recycling a lane releases the request's state; it does not discard cache-owned
prefixes.

## Shared attention and recurrent checkpoints

The loaded runtime admits complete cache representations from its graph and
memory capabilities. Serving does not choose a representation by model name.

For an admitted resident representation:

- Attention KV remains in the native memory pool. Cache sequence references
  share existing cells; retaining a prefix does not export those cells to RAM.
- A hybrid or recurrent prefix also owns an immutable recurrent checkpoint at
  a recorded token boundary. Restoring it copies the recurrent component into
  an execution lane and shares the corresponding attention cells.
- A request holds a lease while restoring an entry. Eviction cannot remove a
  leased source. Divergent continuations cannot mutate the saved checkpoint.
- Dense attention can reuse the common part of a longer stored prefix.
  Recurrent state can resume only at a saved checkpoint whose entire token
  path is a prefix of the request. A longer recurrent checkpoint cannot be
  truncated to an arbitrary common-prefix length.
- A recurrent prefill therefore exports up to three checkpoints, one per
  distinct boundary: the message history before the assistant turn, which the
  next turn of the same conversation shares; the leading system messages up to
  where the first user's text begins, which every conversation with those
  system messages shares, however long its first message; and the microbatch
  boundary at or below one to two strides before the prompt's end, for prompts
  that share an earlier part without a system message. That default
  (`--batch-checkpoint-align microbatch`) lets the prefill reach the boundary
  in whole microbatches rather than an extra short step, at the cost of up to
  one microbatch less to share; `--batch-checkpoint-align stride` keeps the
  stride-grid boundary itself. A boundary shorter than the cache's minimum prefix
  is neither split at nor recorded. Identical system messages map to one cached
  checkpoint.

A runtime without a resident tier records these checkpoints as serialized
exact-state payloads. The capture happens during the prefill, but a
background record worker publishes each payload to the in-process cache, and
for a long prompt that takes seconds: a full-state payload is hundreds of
MiB. The next request of a conversation, such as the next call of an agent's
tool loop, can arrive right after the previous response and before its
prompt-end checkpoint is published. With
`kv_cache.pending_record_wait = "bounded"` (the default;
`--prefix-cache-pending-record-wait`), the lookup waits for the longest
checkpoint still pending on the prompt's own token path that would restore
more than the longest published one, for at most the estimated time to
prefill the tokens it would save, and never past the request's remaining
prefill deadline. The estimate is what the saved prefill is expected to
cost, not what the wait is guaranteed to save: the lookup proceeds without
the checkpoint when it is still pending at the deadline. The selected
checkpoint's publication or drop ends the wait at once; another checkpoint's
does not. `off`, or `SKIPPY_KV_PENDING_RECORD_WAIT=off`, looks up published
checkpoints only. The worker stores a prompt's checkpoints ahead of waiting
post-decode continuations, which cover generated tokens a client usually
drops when it replays a reasoning model's turn. `skippy.kv.record_settled`
reports each record's time from capture to publication, and
`skippy.kv.pending_record_wait` each wait.

This follows SGLang's radix ownership model: token paths identify shared KV
blocks, while recurrent state has separate checkpoint ownership. It is an
adaptation to llama.cpp's native memory interfaces, rather than a dependency
on SGLang's Torch-based runtime. See the pinned upstream
[radix cache](https://github.com/sgl-project/sglang/blob/1f152be6c5e1a36f27f1800762f5e0131f127a41/python/sglang/srt/mem_cache/radix_cache.py)
and [Mamba cache component](https://github.com/sgl-project/sglang/blob/1f152be6c5e1a36f27f1800762f5e0131f127a41/python/sglang/srt/mem_cache/unified_cache/components/mamba.py).

## Identity and lifetime

A hit must match the model weights, layer range, runtime state layout,
position rules, namespace, and token prefix. The radix key describes these
inputs; serving does not discover common prefixes by hashing exported KV
payloads. An optional client `prompt_cache_key` separates namespaces. Requests
without a key share the default namespace.

Run and topology instance IDs do not fragment the namespace. Equivalent
placements can reuse state when the numerical model and state layout match.

Persistent reuse uses the model identity supplied by model resolution and artifact
admission: the source-model digest and, for packaged inputs, the manifest digest
and package reference. The cache does not reopen or rehash model files, inspect
filesystem timestamps, or create a second model identity. Changing admitted
weights changes the existing cache keys. Configurations without a source-model
or manifest digest keep their native in-memory cache but disable L3 and its
host-RAM tier.

Runtime compatibility remains part of the state key: native ABI, backend/device
placement, layer range, KV layout, context shape, payload and storage codec must
match before state can be reused. Run and topology instance labels do not change
model identity. Cache entries written with the former loaded-content wrapper
have different keys and are not reused; normal pruning can reclaim them.

A saved native prefix remains usable after the originating session is freed.
Eviction drops the cache's native attention references and recurrent checkpoint.
The attention pool releases cells once no cache entry or request references
them. Unloading the model releases its retained state.

## Capacity

Attention admission uses physical occupancy of the shared native pool. Adding
logical prefix lengths would count shared cells repeatedly and evict reusable
state prematurely. Active restore leases protect their source from eviction.

Retained attention cells also affect the physical span read by llama.cpp's
attention kernels. Masked idle cells can increase attention work even when a
request gets a cache hit. This ownership change does not port SGLang's paged
attention kernels; benchmark both reuse and attention cost as the retained
working set grows.

Recurrent checkpoints consume host RAM independently of the attention pool.
Their budget is bounded and does not require a disk cache. An entry that cannot
fit the checkpoint budget is not retained; it cannot remain indefinitely over
budget merely because it is the last entry. Set
`--prefix-cache-checkpoint-ram SIZE` to override the 1 GiB default.
`--prefix-cache-ram` controls the separate L2 host-RAM tier. Move an
existing native checkpoint override to the new flag to preserve its size.
Disable prefix caching itself to retain no entries.

## Admission

Prefix lookup and restore run as one cache operation under the runtime lock.
`kv_cache.prefill_admission` decides who prefills the rest of the prompt:

- `cooperative` (default): the operation restores the prefix only. The suffix
  is submitted as iteration batches, chunked at `n_ubatch`, which coalesce
  with other requests' prompt chunks and with decode rows in the same native
  step. Under the default `arrival_order` batch policy, four prompts arriving
  together prefill as one wave; `prompt_order` prefills the oldest first.
  Running requests keep decoding between chunks.
- `serialized`: the operation prefills the whole prompt itself. One prompt
  enters at a time and every other request's decode waits for it. This was
  the implicit behaviour for attention models before the policy existed; keep
  it for a runtime whose cache operation must capture state mid-prompt.

`SKIPPY_PREFILL_ADMISSION=serialized|cooperative` overrides the configured
policy for a benchmark or an incident without a replan. `skippy serve`
refuses `batch_prefill_chunk` and `batch_prefill_shared_tokens` under a
configured serialized policy, but the override stays an escape hatch:
`cooperative` lets them through a serialized plan, and `serialized` over a
cooperative plan starts the stage with a warning that the chunk setting goes
unread and prompts prefill one microbatch at a time. Whether a step mixed
prompt chunks with decode rows is visible per native batch on the
`stage.scheduler_feature_iteration` span (`skippy.scheduler.batch_size`,
`skippy.scheduler.token_count`).

## Persistence boundary

The resident path reclaims cells immediately when it evicts a prefix.
With L3 enabled, the scheduler can capture one retained prefix while the
runtime is idle and hand its owned payload to the disk writer. A prefix can
be evicted before capture or skipped when the export or writer queue exceeds
its byte limit. L3 verifies payload integrity on restore.

With `prefix_cache_record_format = "append-only-delta"` (the default), a capture that extends a
shorter durable record of the same prefix exports only the attention rows
beyond that record's last whole segment window, plus the whole recurrent
checkpoint, and L3 writes them as a chained manifest (format v5) that lists
the parent's segments ahead of the new ones. The chained record loads on its
own, so evicting the parent does not invalidate it; a write whose parent is
missing or changed is refused. Records written before chaining (format v4)
remain readable. Pages with a sliding-window attention component are always
captured whole, because their rows do not stay position-stable. Set
`prefix_cache_record_format = "full-snapshot"` to re-export whole prefixes.

By default a prefix is captured only while the runtime is idle between
requests (`prefix_cache_turn_persistence = "idle-only"`). A busy server can
evict a hot conversation's prefix before that capture runs. Set
`prefix_cache_turn_persistence = "turn-end"` to also offer the resident prefix
of each finished assistant turn at once, as work the step policy runs ahead of
idle captures and behind waiting prompts, so the next turn of the same
conversation can restore from disk. A standalone stage looks the record up
over the whole next prompt, however few tokens the next turn adds. A split
pipeline reopens every stage at the prompt's shared checkpoint, as described
under *Shared attention and recurrent checkpoints* above, so there a turn-end
record is restored once the next prompt's checkpoint covers it. The offer reads
nothing from disk: the capture's own ancestor probe finds whether a durable
record already covers the prefix (then nothing is written) or whether the new
tokens extend a shorter record as a delta. A prefix shorter than
`prefix_cache_min_tokens` is not offered. Only a turn that completed normally is offered; a turn the client
cancelled is left to the idle capture. Set
`prefix_cache_turn_persistence = "off"` to never capture a resident prefix,
the shutdown flush included; restore from existing records continues to work.
Each offer or refusal reaches the KV lifecycle observer as
`KvLifecycleEvent::TurnPersistOffered` or `KvLifecycleEvent::TurnPersistSkipped`.

An L3 fill restores the complete state after a resident miss and can warm the
native radix cache again. A fill is skipped when the scheduler's step cost
model predicts the restore slower than prefilling the tokens the record
covers; the record stays in place for a request it does help. Completed
durable records survive a process restart.
Entries still held only in native memory, and writes interrupted before their
manifest commits, do not. A refused or failed best-effort offload becomes a
cache miss and cold prefill, rather than an inference failure.

When the model unloads or the server stops, the scheduler flushes the retained
prefixes that are still hot before it releases the runtime. It first drops the
prefixes a durable record already covers and those shorter than the record
policy's minimum, then orders the rest the way the scheduler decides what to
evict, inverted: the highest retention priority first, then the most recompute
cost per token, then the most recently used. Only then does it measure each
candidate's export size, in that order, and it offers at most
`prefix_cache_flush_budget` (default 1 GiB) of those bytes; a smaller prefix
behind one that does not fit still may. The flush is bounded. Each capture
step runs under one hold of the runtime lock, offered to the step policy as
shutdown work ahead of any prompt still waiting, and the lock is released
between steps: nothing holds it across a disk read or while the writer's
queue is full. One deadline, `prefix_cache_flush_timeout` (default 5000 ms)
from the start of the stop, bounds the whole stop: the flush's steps, the
durable writer's drain of the queued records and the wait for the scheduler
to exit all end when it does, so a step already running finishes before the
flush stops and a write still running when the bound passes is left behind
with only its committed manifests surviving. The flush counts what it
captured, skipped as durable, too short, or over budget, and what failed.
The flush is on by default and inert without the disk tier;
`--prefix-cache-flush-on-shutdown=false` turns it off, and a prefix evicted or
superseded before its turn is still a cache miss.

Every model served from one cache root shares the node-wide
`--kv-cache-disk` budget. `--prefix-cache-disk-budget` additionally caps what
one model's own records occupy, and `--prefix-cache-disk-low-water` (default
75 percent) sets how far that model evicts its own records, cheapest to
recompute per byte first and a chain from its tip, once it reaches the cap. A
per-model cap never evicts another model's records, is inert without the disk
tier, and does not apply to writes that name no model.

Durable identity includes the native ABI and state layout. Older serialized
entries are not imported into the new runtime; they miss and are recomputed.
No migration of the superseded cache representation is required.

Portable state export/import also remains available for explicit transfer and
correctness checks. Runtimes without a complete resident representation use
their admitted serialized representation. See [the disk-tier
guide](KV_CACHE_DISK.md) for persistent store controls.

## Observing reuse

`usage.prompt_tokens_details.cached_tokens` reports cached input tokens in the
OpenAI response. Generation telemetry also reports cache status, matched prefix
length, suffix-prefill tokens, and hit kind. A match identifies reusable state;
it is not proof that generated tokens are correct.

A resident miss says why on its `stage.openai_kv_lookup_decision` event:
`skippy.kv.miss_reason` is `empty_cache`, `no_shared_prefix`,
`no_checkpoint_on_path` (stored prefixes share `skippy.kv.shared_prefix_tokens`
with the prompt, but no recurrent checkpoint is a whole prefix of it),
`below_min_tokens`, `not_restored` or `lookup_off`. Beside it are the prompt's
length, the cache's entry count, the length of the stored sequence that shares
the most tokens (`skippy.kv.stored_prefix_tokens`) and the longest checkpoint
on the prompt's path (`skippy.kv.checkpoint_prefix_tokens`). The lookup is also
the L1 `skippy.kv.lookup` event.

Each recurrent checkpoint reports a `stage.openai_kv_record_decision`:
`skippy.kv.decision` is the boundary (`chat_prefix_checkpoint`,
`system_prefix_checkpoint`, `shared_prefill_checkpoint`, `prompt_end_checkpoint`,
`final_prefill_state` or `post_decode_checkpoint`)
followed by `_recorded`, `_already_cached`, `_skipped` or `_error`, with
`skippy.kv.checkpoint_token_count`. A skip names its `skippy.kv.skip_reason`.
At debug level, a `checkpoint_boundary` decision shows the deferred prefill's
candidate boundaries (`skippy.kv.chat_checkpoint_tokens`,
`skippy.kv.system_checkpoint_tokens`, `skippy.kv.shared_checkpoint_tokens`) and
those it exports, in prompt order
(`skippy.kv.checkpoint_kinds`).

Validate cold, repeated, changed-tail, and lane-pressure requests separately.
Use uninterrupted continuations as the correctness reference for restored and
forked state, and compare cache reuse and timings against vanilla llama on the
same model, prompt tokens, output limits, and concurrency. Report actual native
and Rust binary provenance with the results.

## Restored output and batch shape

A restored request continues from the state that the run which filled the
cache left at that token. A resident restore shares the attention cells and
copies the recurrent checkpoint, so it recomputes and converts nothing. Its
next logits equal those of an uninterrupted continuation that runs the same
batches. They do not equal a fresh full prefill of the same prompt, and that
gap is not a restore defect.

`skippy-recurrent-retention` is the state-exactness check. A resident restore
must match an uninterrupted continuation within an absolute logit tolerance
of `1e-6` across the whole vocabulary, and so must an import that lands the
state in the same cells. On Inkling 2 Mini (200058 tokens) both differences
are zero on CPU and Metal. State that lands in another placement is judged
against recomputing the same tokens there, because the two are equal:
importing a checkpoint into an empty context gives the same logits as
prefilling the same tokens into an equally empty context, and overwriting
every attention cell a session does not own with a large finite value
changes none of its logits.

The gap comes from batching. A cache-off request prefills the whole prompt
as one request. On a cache-on server the same conversation arrived as
several requests, and each prefilled only its suffix from restored state.
Other microbatch row counts and other cached-cell spans round the same
arithmetic differently. On Inkling 2 Mini, recomputing a prefix in a
context that holds the state elsewhere moved logits by up to 1.24 on CPU
and 1.3e-3 on Metal over 32 steps.

The model turns that into token changes because many greedy steps sit
between `<|content_thinking|>` and `<|content_text|>` with a small logprob
margin. Through `skippy serve` on Apple M5 Max with Metal, greedy, 48
generated tokens per request:

- Cache off, only `--microbatch-size` changed: 4 to 5 of 15 prompts of 810
  to 842 tokens produced different tokens at sizes 32, 64, 128 and 256
  against the default 512. None differed at 1024 or 2048.
- Default settings: a restored request differed from the same prompt
  computed in full for 32 of 96 branch prompts. Computing those prompts in
  full at microbatch 256 instead of 512 differed for 25, and 19 of the 25
  were among the 32.
- Up to the first differing token, the chosen token's logprob moved by a
  median of 0.49 nats (maximum 1.74) for restored against full, and 0.52
  (maximum 1.68) for the microbatch change alone.
- One cold prompt on three fresh servers with the cache off and three with
  it on produced identical tokens every time, so the differences are
  systematic, not run-to-run noise.

Judge cache-on against cache-off output on this family over many prompts and
by logprob margin, not by token equality. A token flip alone is not a
restore failure. A restore that changes an uninterrupted continuation fails
`skippy-recurrent-retention`, which CTest runs on synthetic gemma, qwen35
and `inkling2` fixtures. The fixture generator cannot yet write a runnable
`inkling2_loop` model, the architecture of Inkling 2 Mini, so that geometry
is checked by running the harness on the real GGUF.
