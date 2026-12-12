# PR 02: grammar: match literal lazy triggers without regex

## Summary

Add an exact-substring fast path in `llama_grammar_trigger_pattern::find()` for plain printable ASCII triggers that use default `std::regex::ECMAScript` flags and contain no regex metacharacters, plus a dedicated unit test binary `test-grammar-trigger-patterns`.

## Why

- Lazy grammar triggers are commonly literal delimiters such as `<tool_call>`.
- Evaluating `std::regex_search` on a growing output buffer on every token imposes avoidable regex-engine overhead when `std::string::find()` has identical semantics.
- The fast path preserves matching across incremental token-piece buffers and embedded NUL bytes.

## Files touched

- `src/llama-grammar.cpp` (`llama_grammar_trigger_pattern::find`)
- `tests/CMakeLists.txt` (registers `test-grammar-trigger-patterns.cpp`)
- `tests/test-grammar-trigger-patterns.cpp` (new unit test)

## Verification

- Cleanly applies onto upstream `918fe468dbaae80bcdaf975c1b368023f2578ead` with zero fuzz.
- Verified with `test-grammar-trigger-patterns` comparing the literal fast path against `std::regex::ECMAScript | std::regex::optimize` across literals, metacharacters, UTF-8 fragments, NUL bytes, and `icase` flags.

## Risk

Low. Any non-ASCII byte, control character, metacharacter in `\ . ^ $ | ( ) [ ] { } * + ?`, empty pattern, or non-default regex flag (`icase`, `optimize`, etc.) falls straight through to the existing `std::regex_search` path.
