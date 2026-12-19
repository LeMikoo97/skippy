# Local native MTP composition

Use `skippy-quantize compose-mtp` (`crates/skippy-quantize/src/compose_mtp.rs`) to
splice a converted MTP draft GGUF onto the last shard of a sharded target GGUF,
and `skippy-quantize validate-mtp-attach`
(`crates/skippy-quantize/src/mtp_attach.rs`) to validate attachment against the
native runtime:

```sh
skippy-quantize compose-mtp \
  --target-shard /absolute/Target-00002-of-00002.gguf \
  --mtp-gguf /absolute/mtp.gguf \
  --output /absolute/Target-MTP-00002-of-00002.gguf \
  --mtp-block 88 \
  --metadata-shard /absolute/Target-00001-of-00002.gguf \
  --metadata-output /absolute/Target-MTP-00001-of-00002.gguf \
  --set-kv nemotron_h_moe.nextn_predict_layers=1 \
  --json
```

Verify the end-to-end compose + native runtime load contract locally (including
malformed `split.tensors.count` and per-layer metadata array rejection) with:

```sh
just test-compose-mtp-native
```

The historical `tools/xtask` / `just automation-run automation hf-mtp-compose`
wrapper was removed when Skippy split into its standalone repository; the
remaining notes below document the pinned-input publication invariants for
operators orchestrating composition externally.

```json
{
  "schema_version": 1,
  "binary": {"path": "/absolute/skippy-quantize", "sha256": "REPLACE_WITH_BINARY_SHA256"},
  "target_parts": [
    {"path": "/absolute/Target-00001-of-00002.gguf", "sha256": "REPLACE_WITH_FIRST_SHA256"},
    {"path": "/absolute/Target-00002-of-00002.gguf", "sha256": "REPLACE_WITH_LAST_SHA256"}
  ],
  "mtp_gguf": {"path": "/absolute/mtp.gguf", "sha256": "REPLACE_WITH_MTP_SHA256"},
  "target_basename": "Target",
  "composite_basename": "Target-MTP",
  "expected_parts": 2,
  "mtp_block": 88,
  "supplied_mesh_revision": "REPLACE_WITH_40_HEX_SOURCE_REVISION",
  "native_profile": "standalone-static-skippy-quantize-cpu",
  "timeout_secs": 1800,
  "composite_repo": "organization/model-repository"
}
```

Replace every illustrative pin before use. SHA256 pins are lowercase 64-digit hex. Supply the complete ordered target shard roster, with exact `BASENAME-00001-of-NNNNN.gguf` names; two through 1,024 shards are admitted. Paths must be absolute and unique. The supplied revision is provenance declared by the operator, not independent proof that the binary was built from it. Use a matching supplied standalone static CPU native tool; composition does not build one, acquire a runtime, or qualify tokenizer conversion.

Keep untouched middle shards at their original local paths alongside the patched first shard and composite last shard. Validate every input and output byte pin before publishing a composite model.

Local composition and native load checks (`just test-compose-mtp-native` in
`crates/skippy-quantize/tests/compose_mtp_native_load.rs`) prove the GGUF splice
and native runtime load contract; they grant no remote publication authority,
backend/build certification, or numerical inference claim.

See [default MTP Jobs](HF_DEFAULT_MTP_COMPOSITION_JOBS.md) and
[common Jobs delivery](HF_GENERIC_CONVERSION_JOBS.md) for hosted job delivery
conventions.
