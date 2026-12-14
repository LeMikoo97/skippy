#!/usr/bin/python3
"""Round c8: build the candidate patch dspark-c8-layout.patch from the kept tree's builder (a builder-only change).

Reads sync-main/.deps/llama.cpp/src/models/inkling2.cpp (never written), applies the anchored edits below to a copy,
writes recovery-src/climb-c8/b/src/models/inkling2.cpp and the unified diff recovery-src/climb-c8/dspark-c8-layout.patch
(git form, paths a/ and b/). Every anchor must match exactly once. The switch is INKLING2_C8_LAYOUT.
Usage: mk_c8_patch.py [--write]
"""
import os, subprocess, sys, hashlib

S = '/Users/jdumay/skippy-fleet-hillclimb'
SRC = S + '/sync-main/.deps/llama.cpp/src/models/inkling2.cpp'
OUT = S + '/recovery-src/climb-c8'
W = '--write' in sys.argv
rel = 'src/models/inkling2.cpp'
# the kept-state copy of the builder written by this tool's first run (the tree is the gate harness's scratch tree: a gate
# run leaves it patched), else the tree itself
KEPT = OUT + '/a/src/models/inkling2.cpp'
text = open(KEPT if os.path.exists(KEPT) else SRC).read()
HDR = S + '/sync-main/.deps/llama.cpp/src/models/models.h'
KEPT_H = OUT + '/a/src/models/models.h'
htext = open(KEPT_H if os.path.exists(KEPT_H) else HDR).read()
A_H = '        ggml_tensor * mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query);\n'
assert htext.count(A_H) == 1, ('header anchor', htext.count(A_H))
hnew = htext.replace(A_H, '        ggml_tensor * mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query, bool channel_major = false);\n')

EDITS = [
 ('static void inkling2_repack_iq4_nl_soa(ggml_tensor * t) {',
  '''// Skippy round 34 c8: the layout class. INKLING2_C8_LAYOUT, read once per process; off unless set.
// a1 = copies of a mix slice not built because the view is already contiguous;
// a2 = strided slices served contiguous by the channel-major mix result. Counted for n_tokens 1 only.
static bool inkling2_c8_layout_enabled() {
    static const bool on = getenv("INKLING2_C8_LAYOUT") != nullptr;
    return on;
}
static long long inkling2_c8_a1 = 0;
static long long inkling2_c8_a2 = 0;

static void inkling2_repack_iq4_nl_soa(ggml_tensor * t) {'''),
 ('#include <cstring>\n', '#include <cstdio>\n#include <cstring>\n'),
 ('ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {',
  'ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query, bool channel_major) {'),
 ('''    return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states))); // [n_queries, n_embd, n_tokens]
}''',
  '''    ggml_tensor * states_t = ggml_cont(ctx0, ggml_transpose(ctx0, states));
    if (channel_major && query->ne[1] > 1) {
        // skippy c8: the same two operands in the other order: [n_embd, n_queries, n_tokens], channel-major
        return ggml_mul_mat(ctx0, states_t, scores);
    }
    return ggml_mul_mat(ctx0, scores, states_t); // [n_queries, n_embd, n_tokens]
}'''),
 ('''        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[0])), n_embd, n_tokens);
        }''',
  '''        // skippy c8 (INKLING2_C8_LAYOUT): with more than one query the mix result is channel-major, so every slice is contiguous
        const bool c8_on = inkling2_c8_layout_enabled();
        const bool c8_cm = c8_on && layer.attn_res_query->ne[1] > 1;
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query, c8_cm);
        for (int j = 0; j < 3; ++j) {
            ggml_tensor * slice = c8_cm
                ? ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[0], mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[1])
                : ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[0]);
            // a copy is built only where the view is not contiguous
            const bool no_copy = c8_on && ggml_is_contiguous(slice);
            if (no_copy && n_tokens == 1) {
                if (c8_cm) { inkling2_c8_a2++; } else { inkling2_c8_a1++; }
            }
            inputs[j] = ggml_reshape_2d(ctx0, no_copy ? slice : ggml_cont(ctx0, slice), n_embd, n_tokens);
        }'''),
 ('cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);',
  'cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query, false), n_embd, n_tokens);'),
 ('cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);',
  'cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query, false), n_embd, n_tokens);'),
 ('''    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;
''',
  '''    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    // skippy c8: the C8PROOF line of this graph build, once per decode graph (n_tokens 1); the counters restart
    if (inkling2_c8_layout_enabled() && n_tokens == 1) {
        fprintf(stderr, "C8PROOF a1=%lld a2=%lld n_tokens=%d\\n", inkling2_c8_a1, inkling2_c8_a2, (int) n_tokens);
        inkling2_c8_a1 = 0;
        inkling2_c8_a2 = 0;
    }
'''),
]
new = text
for a, b in EDITS:
    assert new.count(a) == 1, ('anchor', a[:50], new.count(a))
    new = new.replace(a, b)
assert (new.count('INKLING2_C8_LAYOUT'), new.count('C8PROOF')) == (3, 2), (new.count('INKLING2_C8_LAYOUT'), new.count('C8PROOF'))

os.makedirs(OUT + '/a/src/models', exist_ok=True)
os.makedirs(OUT + '/b/src/models', exist_ok=True)
open(OUT + '/a/' + rel, 'w').write(text)
os.makedirs(OUT + '/b/src/models', exist_ok=True)
open(OUT + '/a/src/models/models.h', 'w').write(htext)
open(OUT + '/b/src/models/models.h', 'w').write(hnew)
dh = subprocess.run(['diff', '-u', '--label', 'a/src/models/models.h', '--label', 'b/src/models/models.h', OUT + '/a/src/models/models.h', OUT + '/b/src/models/models.h'], capture_output=True, text=True)
assert dh.returncode == 1 and dh.stdout.startswith('--- a/'), dh.returncode
open(OUT + '/b/' + rel, 'w').write(new)
d = subprocess.run(['diff', '-u', '--label', 'a/' + rel, '--label', 'b/' + rel, OUT + '/a/' + rel, OUT + '/b/' + rel], capture_output=True, text=True)
assert d.returncode == 1 and d.stdout.startswith('--- a/'), d.returncode
patch = 'diff --git a/%s b/%s\n' % (rel, rel) + d.stdout
patch += 'diff --git a/src/models/models.h b/src/models/models.h\n' + dh.stdout
print('patch lines', patch.count('\n'), 'hunks', patch.count('\n@@'), 'sha256', hashlib.sha256(patch.encode()).hexdigest()[:16])
print('added', sum(1 for l in d.stdout.split('\n') if l.startswith('+') and not l.startswith('+++')),
      'removed', sum(1 for l in d.stdout.split('\n') if l.startswith('-') and not l.startswith('---')))
if W:
    open(OUT + '/dspark-c8-layout.patch', 'w').write(patch)
    print('WRITTEN', OUT + '/dspark-c8-layout.patch')
