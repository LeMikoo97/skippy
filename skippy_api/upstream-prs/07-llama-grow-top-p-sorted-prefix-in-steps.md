# PR 07: llama: grow top_p's sorted prefix in steps

## Summary

Grow `k` geometrically (`4 * k`, capped at `cur_p->size / 8`, then full sort) in `llama_sampler_top_p_apply()` instead of immediately falling back to sorting the entire vocabulary when the initial 256-entry partial sort falls short of `p`.

## Why

- `top_p` initially partial-sorts `k = 256` candidates.
- Previously, any token whose cumulative mass up to `p` needed 257+ candidates immediately triggered a full sort of the entire vocabulary (e.g. 262k tokens), even when 1,024 or 4,096 candidates would have sufficed.
- Stepping `k` by 4x (`256 -> 1024 -> 4096 -> ...`) while `4 * k <= cur_p->size / 8` avoids full-vocabulary sorts for mid-tail tokens while keeping the exact same kept token set and order.

## Files touched

- `src/llama-sampler.cpp` (`llama_sampler_top_p_apply`)
- `tests/CMakeLists.txt` (registers `test-top-p-growth.cpp`)
- `tests/test-top-p-growth.cpp` (new unit test covering 256 / 1024 / 4096 / 16384 / full-vocab regimes)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Compiled in full CPU build and verified via `test-top-p-growth`.

## Risk

Low. Each `llama_token_data_array_partial_sort` produces a longer prefix of the same descending-logit order; tokens that genuinely require most of the vocabulary pay only for the smaller prefix partial sorts along the way.
