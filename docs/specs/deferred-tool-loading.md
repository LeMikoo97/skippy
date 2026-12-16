# Deferred tool loading

A chat template declares the request's tools at one place, usually the top of the prompt.
A client that discovers tools mid-conversation (it searches a catalog, then offers what the
search returned) therefore rewrites the first message on every discovery, and the prefix the
runtime cached for the earlier turns covers nothing of the new prompt. On a model whose
template declares tools first, the inference after a discovery in a conversation of about
1,500 tokens started with 0 cached prompt tokens, against the whole earlier conversation (799
tokens) when the discovered tools were declared after the first tool result
([measurement](#measurement-of-the-first-result-template)).

This is the request convention OpenAI's and Anthropic's tool search use, adapted to a prompt
that a chat template renders. The sampler is not involved.

## The convention it follows

Both APIs expose deferred tool loading through the same field on a tool entry, `defer_loading`:

- OpenAI, Responses API: "mark the ones you want to defer with `defer_loading: true`"; deferred
  tools are "loaded only when needed" and, when the model discovers them, "injected at the end
  of the context window"; tool search "is designed to preserve the model's cache"
  ([Tool search](https://platform.openai.com/docs/guides/tools-tool-search)).
- Anthropic, Messages API: `defer_loading: true` keeps a tool out of the context window until
  the Tool Search Tool finds it; "deferred tools are excluded from the initial prompt entirely
  ... so your system prompt and core tool definitions remain cacheable"
  ([Tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool),
  [Advanced tool use](https://www.anthropic.com/research/advanced-tool-use)).

In both, the tool is still sent in full on every request and stays callable: `defer_loading`
controls what enters the prompt, not what the sampler allows. Skippy keeps all of that. What it
cannot keep is who places the definition: those APIs expand it server-side. Skippy renders the
prompt with the model's chat template, so the server tells the template which tools are deferred
and the template declares them where it puts deferred tools. That is the one deliberate
divergence, and it makes the convention opt-in on both sides: a client defers a tool, and the
operator's template declares deferred tools late.

The client owns tool discovery and supplies the binding between each tool and the result that found it.

## The request defers a tool

An entry of `tools` may carry `"defer_loading": true`:

```json
{
  "model": "inkling-2-mini",
  "messages": [
    {"role": "user", "content": "Find the launch page and add a note to it."},
    {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
        "function": {"name": "tool_search", "arguments": "{\"query\":\"update a page\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "{\"tools\":[{\"name\":\"notion__notion-update-page\"}]}"}
  ],
  "tools": [
    {"type": "function", "function": {"name": "tool_search", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "notion__notion-update-page", "parameters": {"type": "object"}},
     "defer_loading": true, "deferred_tool_call_id": "c1"}
  ]
}
```

`/v1/chat/completions` and `/v1/responses` both accept it. The Responses API also accepts the
flat function shape, `{"type": "function", "name": ..., "parameters": ..., "defer_loading": true}`,
which is where OpenAI puts the field: the request normaliser moves the function's fields under
`function`, `defer_loading` with them. The field may sit on the entry or beside the function's
fields; where both carry it, the one beside the function's fields wins, as in llama.cpp's tool
parser, so the flat shape and the chat shape place a deferred tool alike.

`defer_loading` is a boolean. `true` defers the tool; `false` means what an absent field means.
Any other value in either location is a 400, as is a deferred tool without a non-empty name.
Every entry is validated before `tool_choice` narrows the list, so a malformed field is refused
whichever tool the request keeps in force.

Deferral is by name. Entries sharing a name must agree on whether the tool is deferred and on
`deferred_tool_call_id` when present; conflicting deferral states or bindings across duplicate
entries return 400. Duplicate names are already ambiguous in the OpenAI schema; the rule is
stated so a template author knows how they validate.

A deferred tool can specify `deferred_tool_call_id`. The ID must identify exactly one tool
result in the request's conversation. Use `tool_call_id` for Chat Completions and the
`call_id` of a `function_call_output` for Responses. Put the binding next to
`defer_loading` in either function shape (`null` is treated as absent in either place, so a
nested `null` does not shadow an entry-level binding). A binding requires `defer_loading: true`,
and conflicting non-null bindings on the same entry return 400.
The client keeps the binding and schema stable on later requests to reuse the rendered prefix.

When `tool_choice` names a tool that carries `defer_loading: true`, Skippy keeps `defer_loading`
untouched rather than clearing it, preserving the cached prefix if the tool was already revealed
in history (for example via `tool_reference`). A client forcing an unrevealed deferred tool via
`tool_choice` owns clearing `defer_loading` on that request.

## Template inputs

The chat template receives `tools_json` with `deferred_tool_call_id` removed,
`deferred_tool_names` in request order, and `deferred_tools_by_call_id` when any effective
tools are bound. Before the Jinja template runs, `llama.cpp`'s tool parser normalises effective
`defer_loading: true` onto `tool.function.defer_loading` and omits `false`, so templates that
read the field keep its placement (LFM3's template at the pinned llama.cpp keeps a deferred
tool out of its opening declaration). Templates that serialise `tool | tojson` without filtering
`"defer_loading"` emit `"defer_loading": true` in the rendered prompt; templates that pick
explicit keys (such as Inkling's stock template) ignore it. The last variable maps each tool
result ID to the names it discovered, sorted by name for stable ordering. A template can render
each definition immediately after that result. Adding a tool bound to a new result leaves
earlier declarations in place.

A template that ignores these variables keeps its usual tool placement. Skippy populates
the arguments from the effective deferred tools. If any tool in the original request is
marked deferred, explicit non-null values for these variables in `chat_template_kwargs`
return HTTP 400, even if `tool_choice` excludes every deferred tool. A request that marks no
tools may supply these variables directly.

## The sampler is unchanged

`tools` stays the sampler's contract. The allowed-tool list the chat parser filters generated
calls against is read from the request's `tools`, field or not, so a deferred tool is as callable
as any other, and a call to it parses as before. The same holds for the grammar a template
derives from its tool declaration: it sees the same `tools`.

## Measurement of the first-result template

A server built from this change, Inkling-2-Mini-IQ4_NL (Metal, Apple M5 Max), temperature 0,
seed 42, a fixture catalog searched through a tool the model calls. The template is a
first-result variant passed per request, one that declares every deferred tool after the first
tool message; the discovered tools carry `"defer_loading": true`. The measurement
predates the rename of the field from a Skippy-specific marker to the providers' `defer_loading`;
the rename changed the field's name and type and nothing on this path.

The same six-inference turn (the task, a provider listing, a search, a title lookup, a second
search, a write) replayed with one generated token per inference, four pairs, arms interleaved.
Every pair rendered the same numbers in its arm.

| Inference | Declared at the top: prompt / cached | Deferred: prompt / cached |
|---|---:|---:|
| The task | 734 / 0 | 734 / 0 |
| After the provider listing | 799 / 734 | 799 / 734 |
| After the first discovery | 1,528 / 0 | 1,535 / 799 |
| After the title lookup | 1,656 / 1,528 | 1,663 / 1,535 |
| After the second discovery | 2,113 / 0 | 2,120 / 1,280 |
| After the write | 2,276 / 2,113 | 2,283 / 2,120 |
| Uncached prompt tokens, whole turn | 4,731 | 2,666 (−43.6%) |

That variant, measured before the request carried a binding, declares every deferred tool
after the first tool message, so the second discovery rewrites that block and the prefix ends
there: 1,280 tokens, everything up to the first tool message. It could not say which result
found which tool ([#485](https://github.com/Mesh-LLM/skippy/issues/485)); `deferred_tool_call_id`
now does, and the template below declares each tool after the result that found it.

The model's stock template, which builds its spec from explicit keys and does not read
`deferred_tool_names` or `defer_loading`, rendered the same 1,463-token prompt with the field on
a discovered tool and without it, and the variant with nothing deferred rendered 1,463 as well
(stock templates that serialise `tool | tojson` without filtering `"defer_loading"` emit the
field when `defer_loading: true`).

Calling behaviour is a separate matter. The model-driven turn (search, call the discovered
search tool, search again, call the discovered update tool), three pairs, 1,024-token cap per
inference: declared at the top, 3 of 3 completed (6 inferences, 9,420 prompt tokens, 4,766
uncached); deferred, 0 of 3 (4 inferences, 5,215 prompt tokens, 2,855 uncached). With the
tools deferred the model searched again instead of calling the deferred tool, then emitted an
empty thinking block until the cap with two deferred tools declared. Each post-discovery
inference reused 813 of about 1,549 tokens instead of 0. A session of the same turn with the
names passed in `chat_template_kwargs` instead of the field gave 1 of 3 against 0 of 3: the
top arm varies between sessions, the deferred arm completed zero turns in those runs, and the cached-token
counts were identical either way. The mechanism reuses the prefix as described; whether a model
calls a tool declared after a search result is model behaviour
([#486](https://github.com/Mesh-LLM/skippy/issues/486)).

## Inkling 2 Mini template

Load [the example template](../../crates/skippy-serving/examples/chat-templates/inkling-2-mini-deferred.jinja)
using `skippy serve --chat-template @inkling-2-mini-deferred.jinja` or set
`chat_template = "@inkling-2-mini-deferred.jinja"` under `[chat]` in the serving settings.
Unbound tools stay in the example's standing declaration.

With the template loaded from serving settings, Inkling-2-Mini-IQ4_NL on an Apple M5 Max
completed all three runs of a fixture task that discovered a lookup tool and an update
tool. It called each with the expected arguments and confirmed the simulated update.
The inference after the second discovery reused 1,454 of 1,816 prompt tokens in every run.
The baseline with tools declared at the top also completed three of three runs and had
zero cached tokens after the second discovery each time. The requests used a 32,768-token
context, one generation lane, temperature 0, seed 42 and a 512-token cap per inference.

A six-step replay of the fixture used one generated token per step. Both interleaved
pairs gave the same counts. After the second discovery, the deferred arm reused all
1,526 tokens of the preceding prompt. Across the turn it processed 2,093 uncached prompt
tokens versus 4,164 with tools declared at the top.
