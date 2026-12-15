# Deferred tool loading

A chat template declares the request's tools at one place, usually the top of the prompt.
A client that discovers tools mid-conversation (it searches a catalog, then offers what the
search returned) therefore rewrites the first message on every discovery, and the prefix the
runtime cached for the earlier turns covers nothing of the new prompt. On a model whose
template declares tools first, the inference after a discovery in a conversation of about
1,500 tokens started with 0 cached prompt tokens, against the whole earlier conversation (799
tokens) when the discovered tools were declared after the first tool result
([measurement](#measurement)).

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

Two further differences are recorded so nobody looks for them: Skippy has no search tool of its
own, so a request may defer every tool (Anthropic requires the search tool to stay loaded), and
a deferred tool's definition is not bound to the tool result that found it
(see [Follow-ups](#follow-ups)).

## The request defers a tool

An entry of `tools` may carry `"defer_loading": true`:

```json
{
  "model": "inkling-2-mini",
  "messages": [
    {"role": "user", "content": "Find the launch page and add a note to it."},
    {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
        "function": {"name": "tool_search", "arguments": "{\"query\":\"update a page\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "{\"tools\":[{\"name\":\"notion__notion-update-page\", ...}]}"}
  ],
  "tools": [
    {"type": "function", "function": {"name": "tool_search", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "notion__notion-update-page", "parameters": {"type": "object"}},
     "defer_loading": true}
  ]
}
```

`/v1/chat/completions` and `/v1/responses` both accept it. The Responses API also accepts the
flat function shape, `{"type": "function", "name": ..., "parameters": ..., "defer_loading": true}`,
which is where OpenAI puts the field: the request normaliser moves the function's fields under
`function` and leaves `defer_loading` on the entry, where the chat shape reads it.

`defer_loading` is a boolean. `true` defers the tool; `false` means what an absent field means,
and the template is given the same bytes for either. Any other value is a 400, as is a deferred
tool without a name. Every entry is validated before `tool_choice` narrows the list, so a
malformed field is refused whichever tool the request keeps in force.

Deferral is by name. If two entries share a name and either defers, the name is in
`deferred_tool_names` and every entry is given to the template without the field, so a template
that filters by name declares both entries late. Duplicate names are already ambiguous in the
OpenAI schema; the rule is stated so a template author knows which way it resolves.

## The template is told, and decides

The template receives two things it did not before:

- `tools`: every tool in force for the request's `tool_choice`, as before, without the field;
- `deferred_tool_names`: the names of the deferred tools, in order, added to `chat_template_kwargs`.

A template that does not read `deferred_tool_names` declares the deferred tools at the top with
the others, exactly as before the field existed. A template that supports deferred loading keeps
them out of its top declaration and emits them where it chooses; the natural place is right
after the first tool result, where the discovery that found them ended, which is what OpenAI's
injection at the end of the context and Anthropic's expansion of a `tool_reference` block amount
to on this prompt. Everything before that point, the system prompt and the standing tools, then
stays byte-identical across discoveries and the runtime reuses its prefix. A template may also
keep a deferred tool's name and description at the top and defer only its parameter schema, as
OpenAI's hosted search does for an individual function; the variant below defers the whole
definition.

For Inkling 2 Mini's template, which emits every tool as the first message, the change is two
edits: sort the deferred tools into a second list, and emit that list after the first tool
message.

```jinja
{%- set deferred_tool_names = deferred_tool_names if deferred_tool_names is defined else [] -%}
{%- set tool_state = namespace(specs=[], deferred_specs=[]) -%}
{%- for tool in (tools if tools is defined else []) -%}
    {%- set fn = tool.function if tool.function is defined else tool -%}
    {%- set spec = {"name": fn.name, "description": fn.description, "parameters": fn.parameters} -%}
    {%- if fn.name in deferred_tool_names -%}
        {%- set tool_state.deferred_specs = tool_state.deferred_specs + [spec] -%}
    {%- else -%}
        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    {%- endif -%}
{%- endfor -%}
{{- "<|message_system|>tool_declare<|content_xml|>" -}}
{{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}
{{- "<|end_message|>" -}}

{%- set state = namespace(declared=false) -%}
{%- for message in messages -%}
    ...the model's own rendering of each message...
    {%- if message.role == "tool" and not state.declared -%}
        {%- set state.declared = true -%}
        {%- if tool_state.deferred_specs -%}
            {{- "<|message_system|>tool_declare<|content_xml|>" -}}
            {{- tool_state.deferred_specs | tojson(sort_keys=true, separators=(",", ":")) -}}
            {{- "<|end_message|>" -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
```

A request may not also set `deferred_tool_names` in `chat_template_kwargs` while deferring tools:
the two could disagree, so that is a 400. `null` means unset, so a client that fills every
optional field with a default is not refused. A request that defers nothing may still set the
list, so a template contract can be tried before any client defers a tool.

## The sampler is unchanged

`tools` stays the sampler's contract. The allowed-tool list the chat parser filters generated
calls against is read from the request's `tools`, field or not, so a deferred tool is as callable
as any other, and a call to it parses as before. The same holds for the grammar a template
derives from its tool declaration: it sees the same `tools`.

## Measurement

A server built from this change, Inkling-2-Mini-IQ4_NL (Metal, Apple M5 Max), temperature 0,
seed 42, a fixture catalog searched through a tool the model calls. The template is the variant
above, passed per request; the discovered tools carry `"defer_loading": true`. The measurement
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

The variant declares every deferred tool after the first tool message, so the second discovery
rewrites that block and the prefix ends there: 1,280 tokens, everything up to the first tool
message. A template that declared each tool after the tool result that found it would keep the
whole earlier conversation in the prefix; the request convention does not say which result
found which tool ([#485](https://github.com/Mesh-LLM/skippy/issues/485)).

The model's stock template, which does not read `deferred_tool_names`, rendered the same
1,463-token prompt with the field on a discovered tool and without it, and the variant with
nothing deferred rendered 1,463 as well.

Calling behaviour is a separate matter. The model-driven turn (search, call the discovered
search tool, search again, call the discovered update tool), three pairs, 1,024-token cap per
inference: declared at the top, 3 of 3 completed (6 inferences, 9,420 prompt tokens, 4,766
uncached); deferred, 0 of 3 (4 inferences, 5,215 prompt tokens, 2,855 uncached). With the
tools deferred the model searched again instead of calling the deferred tool, then emitted an
empty thinking block until the cap with two deferred tools declared. Each post-discovery
inference reused 813 of about 1,549 tokens instead of 0. A session of the same turn with the
names passed in `chat_template_kwargs` instead of the field gave 1 of 3 against 0 of 3: the
top arm varies between sessions, the deferred arm has not completed once, and the cached-token
counts were identical either way. The mechanism reuses the prefix as described; whether a model
calls a tool declared after a search result is model behaviour
([#486](https://github.com/Mesh-LLM/skippy/issues/486)), recorded so nobody expects this alone
to fix it, and so it does not become a client default without a companion change.

## Follow-ups

- [#485](https://github.com/Mesh-LLM/skippy/issues/485): bind each deferred tool to the tool
  result that found it, the way an OpenAI `tool_search_output` or an Anthropic
  `tool_reference` block carries the definition it loaded, so a template can declare each tool
  after its own discovery and keep the whole prefix past the second discovery.
- [#486](https://github.com/Mesh-LLM/skippy/issues/486): the calling-behaviour finding above.
  Deferred loading should not become a client default without a companion change that makes the
  model call a tool declared after a tool result.
