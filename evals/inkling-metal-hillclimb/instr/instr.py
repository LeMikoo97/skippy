import sys,re,os
root=sys.argv[1]; hdr=open(sys.argv[2]).read()
p=root+'/ggml/src/ggml-metal/ggml-metal-context.m'; s=open(p).read()
k=s.index('#import <Metal/Metal.h>\n')+len('#import <Metal/Metal.h>\n'); s=s[:k]+hdr+s[k:]
m=re.search(r'const int n_main = MAX\(64, 0\.1\*gf->n_nodes\);',s)
s=s[:m.start()]+'const int gi_pct = getenv("GGML_METAL_N_MAIN_PCT") ? atoi(getenv("GGML_METAL_N_MAIN_PCT")) : 10;\n    const int n_main = MAX(64, (gi_pct*gf->n_nodes)/100);'+s[m.end():]
# instrument every command-buffer commit in the file
s=s.replace('[cmd_buf commit];','gi_track(cmd_buf); [cmd_buf commit];')
open(p,'w').write(s)
p=root+'/ggml/src/ggml-metal/ggml-metal.cpp'; s=open(p).read()
s=s.replace('ggml_backend_metal_set_n_cb(backend, 1);','ggml_backend_metal_set_n_cb(backend, getenv("GGML_METAL_N_CB") ? atoi(getenv("GGML_METAL_N_CB")) : 1);')
open(p,'w').write(s)
# llama-bench hardcodes a windowed sliding-window cache; GI_SWA_FULL=1 gives it the full-size one a server uses
p=root+'/tools/llama-bench/llama-bench.cpp'; s=open(p).read()
a='cparams.swa_full        = false;'
if a in s:
    s=s.replace(a,'cparams.swa_full        = getenv("GI_SWA_FULL") != nullptr && atoi(getenv("GI_SWA_FULL")) != 0;')
    open(p,'w').write(s)
# flash attention experiments for few-row batches (rows >= 2): GI_FA_VEC_Q / GI_FA_VEC_NE set the queries per
# threadgroup and the vector width of the small-batch kernel instead of the tuned table, GI_FA_VEC_MAX_ROWS the
# row count from which the batched kernels take over (20 by default)
p=root+'/ggml/src/ggml-metal/ggml-metal-tuning.cpp'; s=open(p).read()
a='    if (g_override_set) {\n        return g_override_cfg;\n    }\n'
if a in s:
    s=s.replace(a, a+'    if (ne01 >= 2 && getenv("GI_FA_VEC_Q")) {\n        return { (int8_t) atoi(getenv("GI_FA_VEC_Q")), (int8_t) (getenv("GI_FA_VEC_NE") ? atoi(getenv("GI_FA_VEC_NE")) : 4) };\n    }\n')
    s='#include <cstdlib>\n'+s
    open(p,'w').write(s)
p=root+'/ggml/src/ggml-metal/ggml-metal-ops.cpp'; s=open(p).read()
a='    return (ne01 < 20) && (ne00 % 32 == 0);'
if a in s:
    s=s.replace(a,'    return (ne01 < (getenv("GI_FA_VEC_MAX_ROWS") ? atoi(getenv("GI_FA_VEC_MAX_ROWS")) : 20)) && (ne00 % 32 == 0);')
    open(p,'w').write(s)
print("instrumented")
if len(sys.argv) > 3:
    p=root+'/ggml/src/ggml-metal/ggml-metal-context.m'; s=open(p).read()
    prof=open(sys.argv[3]).read()
    k=s.index('enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {')
    s=s[:k]+prof+'\n'+s[k:]
    anchor='''    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }
'''
    k=s.index(anchor, s.index('enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {'))+len(anchor)
    s=s[:k]+'    if (getenv("GI_OP_PROFILE")) { enum ggml_status gi_st = gi_profile_graph(ctx, gf, ggml_metal_device_get_queue(ctx->dev)); if ((int) gi_st != -100) return gi_st; }\n'+s[k:]
    open(p,'w').write(s); print("profiler added")
# llama-bench: GI_BENCH_RS_SEQ=n gives the context n recurrent rollback slots, as a speculative verify has
p=root+'/tools/llama-bench/llama-bench.cpp'; s=open(p).read()
a='cparams.swa_full        = false;'
if a not in s: a='cparams.swa_full        = getenv("GI_SWA_FULL") != nullptr && atoi(getenv("GI_SWA_FULL")) != 0;' # replaced above
assert a in s
s=s.replace(a, a+'\n        if (getenv("GI_BENCH_RS_SEQ")) { cparams.n_rs_seq = (uint32_t) atoi(getenv("GI_BENCH_RS_SEQ")); }\n        if (getenv("GI_BENCH_SWA_FULL")) { cparams.swa_full = true; }',1)
open(p,'w').write(s); print("llama-bench rollback switch added")
# llama-completion and the other common-params tools take the same rollback switch
p=root+'/common/common.cpp'; s=open(p).read()
a='cparams.n_rs_seq          = params.speculative.need_n_rs_seq();'
assert a in s
s=s.replace(a, a+'\n    if (getenv("GI_BENCH_RS_SEQ")) { cparams.n_rs_seq = (uint32_t) atoi(getenv("GI_BENCH_RS_SEQ")); }',1)
open(p,'w').write(s); print("common rollback switch added")
