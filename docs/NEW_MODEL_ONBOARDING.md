# New Model Split Onboarding

Use this checklist for new-model requests before adding a family to the
customer-facing Skippy support matrix. The goal is to make split onboarding
repeatable without accidentally advertising a model before the current
llama.cpp pin, package writer, staged runtime, cache policy, and serving path
have real evidence.

Issue #630, Cohere Command A+, is the first model tracked with this flow.

## Evidence Levels

| Level | Meaning | Promotion effect |
| --- | --- | --- |
| Candidate identified | A source model and at least one plausible GGUF or package artifact are known. | No support claim. |
| Artifact inspected | GGUF metadata or package manifest gives architecture, layer count, activation width, quant, shard layout, and tokenizer sidecars. | May plan a package job. |
| Package validated | `skippy-package-builder` writes, validates, and preflights a package with no unresolved manifest, artifact, sidecar, materialization, missing, duplicate, or checksum diagnostics. | May test staged serving. |
| Runtime smoke passed | A package-backed model starts and answers through the OpenAI-compatible surface. | May collect serving evidence. |
| Family certified | Split correctness, dtype matrix, state handoff/cache policy, required context capacity, and required multimodal sidebands pass. | May promote to reviewed support. |
| Reviewed support | `docs/FAMILY_STATUS.md` and the release-bound certification roster are updated from evidence. | User-visible support claim. |

Do not skip from candidate to reviewed support. A big or popular model is still
only a candidate until the evidence exists.

## Decision Tree

1. Start from the source model and record the exact Hugging Face repo, revision,
   license, architecture, model type, modality, and file layout.
2. If the source repo is safetensors-only, find or produce a GGUF before any
   Skippy split claim. The staged runtime cannot certify a safetensors source
   directly.
3. If the GGUF is sharded, inspect the first shard and keep the full shard set
   available for package writing or runtime loading.
4. If the model is MoE, recurrent, hybrid, multimodal, or uses custom
   llama.cpp support, treat it as high risk until the pinned llama.cpp tree can
   load and inspect it.
5. Run package validation before runtime certification for models too large for
   a local full-model parity pass.
6. Run the context-capacity lane at `min(native_context, 131072)`. For models
   whose native context is at least 131,072 tokens, a tiny-context runtime smoke
   is not promotion evidence: the live split must allocate 131,072 and complete
   a request with at least 120,000 prompt tokens plus a continuation.
7. Promote only after the evidence maps cleanly to
   `docs/FAMILY_STATUS.md` and the immutable qualification fixture registry
   at `ci/llama-canary/model-fixtures.json`. Review any exceptional topology
   rules in `crates/skippy-topology`.

## Standard Checks

Validate the parity manifest and current llama.cpp family inventory using the complete request schema in [NATIVE_PARITY.md](NATIVE_PARITY.md):

```bash
# Use the source-admitted inventory JSON with priorities: ["p0"].
cargo xtool automation replay-matrix parity-local --input /absolute/parity-local.json
```

List a candidate package job without spending HF Jobs credits:

```bash
cargo run -p skippy-model-package --bin queue-unsloth-layer-packages -- \
  --author DevQuasar \
  --search command-a-plus \
  --max-jobs 1 \
  --max-per-family 1 \
  --quant-preference Q4_K_M,Q3_K_M \
  --dry-run
```

For a selected GGUF repo and quant, use the normal package CLI in dry-run mode:

```bash
skippy models package DevQuasar/CohereLabs.command-a-plus-05-2026-bf16-GGUF:Q4_K_M --dry-run
```

After a package exists, validate the package and then run the certification
surface that matches the evidence you need:

```bash
skippy-package-builder verify-package-v2 /path/to/package --source /path/to/model.gguf
skippy models certify hf://namespace/repo@revision --package-only --report-out cert.json
skippy models certify hf://namespace/repo@revision --api-base http://127.0.0.1:9337 --json
```

Full family promotion still uses the family certification runbook:

```bash
just family-certify FAMILY /path/to/model.gguf ...
```

## Cohere Command A+ Starter Record

Current request:

- Issue: `#630`
- Source model: `CohereLabs/command-a-plus-05-2026-bf16`
- Current source shape: safetensors-only, `model_type=cohere2_vision`,
  `pipeline_tag=image-text-to-text`, 9 safetensors shards.
- Candidate GGUF: `DevQuasar/CohereLabs.command-a-plus-05-2026-bf16-GGUF`
- Candidate GGUF shape: third-party Q3_K_M and Q4_K_M sharded GGUF artifacts.
- Known risk: the candidate GGUF model card marks support as experimental and
  points at a custom llama.cpp branch for `cohere2-moe-support`.

Current certification status:

| Gate | Command A+ candidate status |
| --- | --- |
| Pinned mesh-llm llama.cpp inspect/load | Not run |
| Package write and `verify-package-v2` | Not run |
| `/v1/models` runtime smoke | Not run |
| `/v1/chat/completions` runtime smoke | Not run |
| `/v1/responses` runtime smoke | Not run |
| Text split evidence | Not run |
| Vision/projector/media sideband evidence | Not run |
| MoE and cache-policy review | Not run |

Treat this as a candidate, not support. Do not add Command A+ to
`FAMILY_STATUS.md`, the certification manifest, or the catalog until:

1. The pinned mesh-llm llama.cpp tree can inspect/load the selected GGUF.
2. Package writing and `verify-package-v2` pass for the selected quant.
3. The package-backed runtime smoke passes through `/v1/models`,
   `/v1/chat/completions`, and `/v1/responses`.
4. Text split evidence passes for the selected topology.
5. Vision/projector/media sideband evidence passes before any multimodal
   support claim.
6. MoE/cache policy is explicitly reviewed instead of inheriting the older
   Command-R7B `cohere2` evidence.

The existing `Cohere2` support row covers a Command-R7B-style text GGUF. It is
not proof that Command A+ / `cohere2_vision` / `cohere2_moe` can be split by
the current runtime.

## Strands Decider v2 Starter Record

Current request: run Strands Decider v2 — the five Gemma 4-based decision
models (`StrandsAgents/strands-decider-{E2B,E4B,12B,26B-A4B,31B}-gemma4-v2-2611`,
Apache-2.0, released 2026-11-23) — on Skippy's System One surface
(`POST /v1/systemone`, `POST /v1/decisions`).

- Source shape (inspected on the E4B checkpoint, 2026-12-05): safetensors-only.
  `model.safetensors` (Gemma 4 backbone, `Gemma4ForConditionalGeneration`) plus
  a separate `readout.safetensors` (the trained 255-row decision head),
  `decision_config.json`, `golden_vectors.jsonl` (the shipped parity oracle),
  and tokenizer sidecars. **No official GGUF exists**; the community GGUFs on
  the Hub cover the v1 2B Qwen3.5 checkpoints, not v2.
- Decision contract (`decision_config.json`): `attention_mode: prefix_bidir`,
  `pooling: last`, `final_logit_softcapping: 30.0`, calibration
  `temperature: 1.4052`, 255 choice codes (A…EZ) with explicit vocabulary token
  ids, `max_length_validated: 32768`, and image inputs. Inference is one
  prefill-only forward pass; the model never generates.
- Wire surface: the Strands Decider server follows the same Jev-shaped
  request/response contract Skippy already serves. The omitted-`model` form
  their published examples use is now accepted and resolved to the served
  model, pinned by wire smoke tests (`skippy-inference-api` router, model
  dispatch, and serving decision-lane tests).

Known gaps, in dependency order:

1. **No GGUF.** The staged runtime cannot certify a safetensors source. An
   exporter must carry the trained 255-row readout head — its rows differ from
   the base LM head rows, so the decider cannot ride the standard-vocabulary
   causal readout lane — plus the decision metadata (codes, token ids,
   temperature, softcap, attention mode, pooling).
2. **No native decision graph.** `prefix_bidir` attention over the Gemma 4
   graph with a custom readout head is not a causal model graph; the causal
   readout gate (`skippy_model_supports_causal_readout`) requires
   `causal_attn` and the standard head. This is upstream-shaped llama.cpp
   work (a graph/family patch in the model-support queue), gated on
   `golden_vectors.jsonl` parity — the mask must reproduce training exactly or
   the scores drift.
3. **Conversion risks.** Gemma 4 E-series per-layer inputs (token-id
   sideband) and the 26B-A4B routed-expert adaptation must survive export;
   E2B/12B/31B need their own family rows even after E4B/A4B machinery is
   proven.

Current certification status:

| Gate | Strands Decider v2 status |
| --- | --- |
| System One wire-contract smoke (Jev dialect, omitted `model`, null criteria) | Passed — router, dispatch, and serving tests |
| Pinned llama.cpp inspect/load of a decider GGUF | Not run — no GGUF exists |
| Golden-vector parity of the native decision read | Not run — no native graph |
| Package write and `verify-package-v2` | Not run |
| Runtime smoke (`/v1/models`, `/v1/systemone`) against a real checkpoint | Not run |
| Family certification (E2B/E4B/12B/26B-A4B/31B rows) | Not run |

Treat this as a candidate, not support. Do not add Strands Decider to
`docs/FAMILY_STATUS.md`, the certification manifest, or the catalog until:

1. A decider GGUF with the readout head and decision metadata exists and the
   pinned llama.cpp tree can inspect/load it.
2. The native prefix-bidirectional decision graph reproduces
   `golden_vectors.jsonl` within the family parity tolerance.
3. Package validation, runtime smoke, and family certification pass per the
   promotion rule below.

## Promotion Rule

Every promotion PR must state:

- exact source and package artifact refs;
- selected quant and shard layout;
- package validation result;
- runtime certification result;
- family certification result or explicit package-only rationale;
- cache/state policy decision;
- whether multimodal support was tested or intentionally left unsupported.

If any of those are unknown, keep the model in candidate/onboarding state.
