# PR 01: server: use a secure RNG for generated IDs

## Summary

Replace `std::mt19937` (seeded from a single 32-bit `std::random_device` output) in `random_string()` with `std::uniform_int_distribution<size_t>` driven directly by `std::random_device`.

## Why

- `random_string()` generates 32-character completion, response, and tool-call identifiers, and completion IDs are looked up across clients by `/v1/chat/completions/control`.
- Seeding `mt19937` with one 32-bit `random_device()` value limits the entropy space to at most `2^32` strings rather than the ~190 bits suggested by a 32-character base-62 ID.
- Drawing from `std::uniform_int_distribution<size_t>(0, str.size() - 1)` with `std::random_device` also removes modulo bias.

## Files touched

- `tools/server/server-common.cpp` (`random_string`)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Compiled in full CPU build (`-DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON`).

## Risk

Low. Self-contained 2-line change in `tools/server/server-common.cpp`. On platforms where `std::random_device` falls back to a deterministic PRNG (uncommon on modern macOS/Linux/Windows), entropy would still match the underlying implementation.
