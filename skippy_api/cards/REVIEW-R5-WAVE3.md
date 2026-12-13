# REVIEW CARD — Wave R5-3 (`Pro Wave R5-3 Code Reviewer`)

*Audited `431dff0e..24e26981` on `feat/skippy-api-r1-r2` (`W1-WorkspaceMove` `5477a66c`, `W2-Item5Polish` `24e26981`) and rebased Wave 1 stack branches `pr-stack/w1-pr{1,2,3}` on `origin/main` (`ac6e9e40`).*

## Summary
- **Blocking:** `0`
- **Important:** `3` (`2` code fixes landed below; `#3` is the known `release.yml` ordering constraint documented in `PR-STACK-PLAN.md` §2)
- **Minor:** `3` (`2` fixed below; `#3` one-shot `OnceLock` semantics noted for future `R1b` cleanup)

## Disposition

| ID | Severity | Location | Status | Fix |
|---|---|---|---|---|
| **I-1** | Important | `crates/skippy-runtime/src/native/{receipts,receipt_attention,receipt_glue}.rs` | **Fixed** | Extracted `validate_ubatch_header(u: &ReceiptUbatch)` in `receipts.rs` and called it at the entry of `view`, `deliver_rows`, and `collect`. |
| **I-2** | Important | `Justfile:397-399`, `scripts/check-dynamic-stubs.py:119-133` | **Fixed** | Updated `_select_build_dirs` to prefer `skippy-sys-*/out/build` carrying `*dynamic_stubs*.o` when scanning a Cargo target root, and honoured `${CARGO_TARGET_DIR:-target}` in `Justfile`. |
| **I-3** | Important | `pr-stack/w1-pr3-r1-single-closure` (`61b1f883`) | **Documented** | PR 3 must merge with the unified workspace + crates.io packaging follow-up (or gate `release.yml` until `publish = ["crates-io"]` is flipped). |
| **M-1** | Minor | `Justfile:262-266` | **Fixed** | `skippy-llama-api-tidy` now searches `${CARGO_TARGET_DIR:-target}` for `*/cxxbridge/include` first and selects by newest `mtime` (`ls -td`). |
| **M-2** | Minor | `AGENTS.md:4`, `SKIPPY_REPOSITORY_EXTRACTION_PLAN.md:412`, `skippy-api-rs/README.md:29-31` | **Fixed** | Updated stale nested-workspace prose/links and `cargo test -p skippy -p skippy-sys` command. |
| **M-3** | Minor | `crates/skippy-runtime/src/lib.rs:166-196` | **Deferred** | Non-atomic `OnceLock` bind on dynamic load failure; tracked with `R1b` dynamic-loader cleanup (`dynamic_stubs.cpp` remains fail-closed via `abort_unbound`). |
