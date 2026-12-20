
// ---- GI per-op GPU profiler (GI_OP_PROFILE=1) ----
#define GI_NK 4096
static char gi_k[GI_NK][160]; static double gi_t[GI_NK]; static long gi_c[GI_NK]; static long gi_graphs = 0;
static void gi_prof_dump(void) {
    int idx[GI_NK]; int n=0; double tot=0;
    for (int i=0;i<GI_NK;i++) if (gi_c[i]) { idx[n++]=i; tot+=gi_t[i]; }
    for (int a=1;a<n;a++){int v=idx[a],b=a-1; while(b>=0&&gi_t[idx[b]]<gi_t[v]){idx[b+1]=idx[b];b--;} idx[b+1]=v;}
    fprintf(stderr,"GI_PROF graphs=%ld total_gpu_ms_per_graph=%.3f\n", gi_graphs, gi_graphs? tot*1e3/gi_graphs:0);
    for (int a=0;a<n && a<(getenv("GI_PROF_TOP") ? atoi(getenv("GI_PROF_TOP")) : 60);a++){int i=idx[a]; fprintf(stderr,"GI_PROF %7.1fus/graph %5.1f%% n/graph=%5.1f  %s\n", gi_t[i]*1e6/gi_graphs, gi_t[i]/tot*100, (double)gi_c[i]/gi_graphs, gi_k[i]);}
    // raw totals per key, for runs that mix graph shapes (a prefill to depth, then decode steps)
    if (getenv("GI_OP_PROFILE_RAW")) for (int a=0;a<n;a++){int i=idx[a]; if (strstr(gi_k[i], getenv("GI_OP_PROFILE_RAW"))) fprintf(stderr,"GI_PROF_RAW calls=%ld total_ms=%.3f us_per_call=%.2f  %s\n", gi_c[i], gi_t[i]*1e3, gi_t[i]*1e6/gi_c[i], gi_k[i]);}
    if (getenv("GI_OP_PROFILE_RAW")) fprintf(stderr,"GI_PROF_RAW_ALL graphs=%ld total_ms=%.3f\n", gi_graphs, tot*1e3);
}
static void gi_prof_add(const char * key, double dt) {
    unsigned h=5381; for (const char*p=key;*p;p++) h=h*33+(unsigned char)*p;
    for (int j=0;j<GI_NK;j++){ int i=(h+j)%GI_NK; if (!gi_c[i]) { snprintf(gi_k[i],160,"%s",key); } if (!strcmp(gi_k[i],key)) { gi_t[i]+=dt; gi_c[i]++; return; } }
}
static enum ggml_status gi_profile_graph(ggml_metal_t ctx, struct ggml_cgraph * gf, id<MTLCommandQueue> queue) {
    static int inited=0; if (!inited){inited=1; atexit(gi_prof_dump);}
    // GI_PROF_ROWS=k: profile only graphs whose first MUL_MAT by a quantized weight yields k rows;
    // GI_PROF_SKIP=n: run the first n such graphs unprofiled (warm-up). Others take the normal path.
    if (getenv("GI_PROF_ROWS")) {
        static int skipped = 0; long long rows = -1;
        for (int j = 0; j < gf->n_nodes; j++) if (gf->nodes[j]->op == GGML_OP_MUL_MAT && ggml_is_quantized(gf->nodes[j]->src[0]->type)) { rows = gf->nodes[j]->ne[1]; break; }
        if (rows != atoll(getenv("GI_PROF_ROWS"))) return (enum ggml_status) -100;
        if (skipped < (getenv("GI_PROF_SKIP") ? atoi(getenv("GI_PROF_SKIP")) : 0)) { skipped++; return (enum ggml_status) -100; }
    }
    if (ctx->cmd_buf_last) { [ctx->cmd_buf_last waitUntilCompleted]; }
    gi_graphs++;
#define GI_EMPTY(n) (ggml_op_is_empty((n)->op) || ggml_is_empty(n))
    int i=0;
    while (i < gf->n_nodes && GI_EMPTY(gf->nodes[i])) i++;
    while (i < gf->n_nodes) {
        @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        ggml_metal_op_t op = ggml_metal_op_init(ctx->dev, cb, gf, ctx->finfo, i, gf->n_nodes, false, false, 0);
        int res = ggml_metal_op_encode(op, 0);
        ggml_metal_op_free(op);
        if (res <= 0) res = 1;
        [cb commit]; [cb waitUntilCompleted];
        struct ggml_tensor * t = gf->nodes[i];
        const struct ggml_tensor * s0 = t->src[0];
        char key[160];
        snprintf(key,sizeof key,"%s%s%s src0=[%lld,%lld,%lld] dst=[%lld,%lld] fused=%d", ggml_op_desc(t), s0?" ":"", s0?ggml_type_name(s0->type):"", s0?(long long)s0->ne[0]:0, s0?(long long)s0->ne[1]:0, s0?(long long)s0->ne[2]:0,(long long)t->ne[0],(long long)t->ne[1], res);
        if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1]) {
            // attention cost follows the K/V cells it walks: key by their count and type, by the bias bins and
            // by the layer kind (the sliding-window layers' bias indices are named for it)
            size_t kl = strlen(key);
            snprintf(key+kl,sizeof key-kl," kv=%lld %s bins=%lld swa=%d", (long long)t->src[1]->ne[1], ggml_type_name(t->src[1]->type), t->src[6]?(long long)t->src[6]->ne[0]:0LL, t->src[7] && strstr(t->src[7]->name, "swa") ? 1 : 0);
        }
        double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (dt > 0) gi_prof_add(key, dt);
        for (int c = 0; c < res && i < gf->n_nodes; ) { i++; while (i < gf->n_nodes && GI_EMPTY(gf->nodes[i])) i++; c++; }
        }
    }
    return GGML_STATUS_SUCCESS;
}
