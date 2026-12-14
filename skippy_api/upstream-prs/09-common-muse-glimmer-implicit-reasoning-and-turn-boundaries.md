# PR 09: common: parse implicit muse-glimmer reasoning continuations and turn tokens

## Summary

Update `common_chat_params_init_muse_glimmer()` so checkpoints that continue directly into the reasoning body after `<|start|>assistant` are parsed as reasoning when `extract_reasoning` is enabled, while preserving token-aware PEG matching on `<|message|>`, `<|eom|>`, and `<|eot|>`.

## Why

- Some `muse-glimmer` checkpoints emit reasoning text directly after the assistant generation prompt without repeating ` to=self<|message|>`.
- Matching `<|message|>`, `<|eom|>`, and `<|eot|>` via `p.token(...)` (with `<|eot|>` in `data.preserved_tokens`) keeps token-boundary parsing intact across reasoning and final-answer turns (`final` terminated by `eom | eot` with optional trailing `eot`).

## Files touched

- `common/parsers/muse-glimmer.cpp` (`common_chat_params_init_muse_glimmer`)
- `tests/test-chat.cpp` (adds implicit reasoning continuation test case)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Compiled in full CPU build (`-DGGML_METAL=OFF -DLLAMA_BUILD_SERVER=ON`) and verified via `test-chat` (`[chat] All tests passed!`).

## Risk

Low. Scoped to `common/parsers/muse-glimmer.cpp` and `tests/test-chat.cpp`.
