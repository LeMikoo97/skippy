// The MoE expert matmuls of an Inkling 2 Mini verify batch, alone, on recorded routes: per visit (48 per token)
// gate_up = MUL_MAT_ID(2304 -> 2304), the SwiGLU of its halves, down = MUL_MAT_ID(1152 -> 2304), chained visit to visit.
// NVFP4 experts, Q5_K gate_up + Q8_0 down at the visits the route file marks 'q' (as in the UD-Q4_K_M file).
// Random weights (one quantized expert copied to all), LAYERS distinct weight sets reused round-robin over the visits
// so that the experts of a visit are not in the system cache.
//   moe-bench ROUTES.txt[.gz] [layers=8] [batches=32] [reps=5] [warmup=3]
// Prints MOE_BENCH lines: ms per graph (all 48 visits) median / mean over reps x batches.
// MOE_BENCH_ARMS="A:;B:NAME=1,OTHER=2;..." runs the arms interleaved graph by graph (the order rotating every batch), for
// switches the backend reads at encode time, and prints one MOE_BENCH line per arm with the median ratio to the first arm.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <map>
#include <vector>

static const int N_EMBD = 2304, N_FF = 1152, N_EXPERT = 128;

static std::vector<std::string> read_lines(const char * path) {
    std::string cmd = std::string(strstr(path, ".gz") ? "gzip -dc '" : "cat '") + path + "'";
    FILE * f = popen(cmd.c_str(), "r");
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    std::vector<std::string> lines; std::string cur; int c;
    while ((c = fgetc(f)) != EOF) { if (c == '\n') { lines.push_back(cur); cur.clear(); } else { cur += (char) c; } }
    if (!cur.empty()) lines.push_back(cur);
    pclose(f);
    return lines;
}

static int arg_int(int argc, char ** argv, const char * key, int def) {
    for (int i = 2; i < argc; i++) {
        if (strncmp(argv[i], key, strlen(key)) == 0 && argv[i][strlen(key)] == '=') return atoi(argv[i] + strlen(key) + 1);
    }
    return def;
}

// one expert of n_out rows of n_in weights, quantized, copied to every expert of the tensor
static void fill_experts(ggml_tensor * t, std::mt19937 & rng) {
    const int64_t n_in = t->ne[0], n_out = t->ne[1];
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> w(n_in*n_out);
    for (auto & x : w) x = nd(rng);
    std::vector<uint8_t> q(t->nb[2]);
    ggml_quantize_chunk(t->type, w.data(), q.data(), 0, n_out, n_in, nullptr);
    for (int64_t e = 0; e < t->ne[2]; e++) ggml_backend_tensor_set(t, q.data(), e*t->nb[2], t->nb[2]);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: moe-bench ROUTES.txt[.gz] [layers=8] [batches=32] [reps=5] [warmup=3]\n"); return 1; }
    const int n_layers = arg_int(argc, argv, "layers", 8), max_batches = arg_int(argc, argv, "batches", 32);
    const int reps = arg_int(argc, argv, "reps", 5), warmup = arg_int(argc, argv, "warmup", 3);

    auto lines = read_lines(argv[1]);
    int k = 0, visits = 0, used = 0; char types[256] = {0}, kind[32] = {0};
    if (lines.empty() || sscanf(lines[0].c_str(), "ROUTES k=%d kind=%31s visits=%d used=%d types=%255s", &k, kind, &visits, &used, types) != 5) {
        fprintf(stderr, "bad routes header\n"); return 1;
    }
    std::vector<std::vector<int32_t>> batches;
    for (size_t i = 1; i < lines.size() && (int) batches.size() < max_batches; i++) {
        std::vector<int32_t> b; const char * p = lines[i].c_str(); char * e;
        for (long v = strtol(p, &e, 10); p != e; p = e, v = strtol(p, &e, 10)) b.push_back((int32_t) v);
        if ((int) b.size() != visits*k*used) { fprintf(stderr, "bad batch %zu\n", i); return 1; }
        batches.push_back(b);
    }
    double uni = 0;
    for (auto & b : batches) for (int v = 0; v < visits; v++) {
        std::set<int> s(b.begin() + v*k*used, b.begin() + (v + 1)*k*used); uni += s.size();
    }
    uni /= batches.size()*visits;

    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) { fprintf(stderr, "no GPU backend\n"); return 1; }

    // weights: n_layers NVFP4 sets, up to 4 Q5_K/Q8_0 sets
    const int n_q = std::min(n_layers, 4);
    ggml_init_params wp = { ggml_tensor_overhead()*(2*(n_layers + n_q) + 1) + 1024, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    std::vector<ggml_tensor *> gu_n, dn_n, gu_q, dn_q;
    for (int l = 0; l < n_layers; l++) {
        gu_n.push_back(ggml_new_tensor_3d(wctx, GGML_TYPE_NVFP4, N_EMBD, 2*N_FF, N_EXPERT));
        dn_n.push_back(ggml_new_tensor_3d(wctx, GGML_TYPE_NVFP4, N_FF, N_EMBD, N_EXPERT));
    }
    for (int l = 0; l < n_q; l++) {
        gu_q.push_back(ggml_new_tensor_3d(wctx, GGML_TYPE_Q5_K, N_EMBD, 2*N_FF, N_EXPERT));
        dn_q.push_back(ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, N_FF, N_EMBD, N_EXPERT));
    }
    // NVFP4 experts carry a per-expert weight scale (1 here)
    ggml_tensor * scale = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, N_EXPERT);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
    if (!wbuf) { fprintf(stderr, "weight alloc failed\n"); return 1; }
    std::mt19937 rng(42);
    for (auto * t : gu_n) fill_experts(t, rng);
    for (auto * t : dn_n) fill_experts(t, rng);
    for (auto * t : gu_q) fill_experts(t, rng);
    for (auto * t : dn_q) fill_experts(t, rng);
    { std::vector<float> ones(N_EXPERT, 1.0f); ggml_backend_tensor_set(scale, ones.data(), 0, sizeof(float)*N_EXPERT); }

    // graph
    ggml_init_params gp = { ggml_tensor_overhead()*(16*visits + 64) + ggml_graph_overhead_custom(4096, false), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * x0 = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, N_EMBD, 1, k);
    ggml_set_input(x0);
    std::vector<ggml_tensor *> ids(visits);
    ggml_tensor * x = x0;
    int iq = 0;
    for (int v = 0; v < visits; v++) {
        ids[v] = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, used, k);
        ggml_set_input(ids[v]);
        const bool q = types[v] == 'q';
        ggml_tensor * wgu = q ? gu_q[iq % n_q] : gu_n[v % n_layers];
        ggml_tensor * wdn = q ? dn_q[iq % n_q] : dn_n[v % n_layers];
        iq += q;
        ggml_tensor * gu = ggml_mul_mat_id_ext(gctx, wgu, x, ids[v], q ? nullptr : scale, nullptr);                     // [2*n_ff, used, k]
        ggml_tensor * g  = ggml_view_3d(gctx, gu, N_FF, used, k, gu->nb[1], gu->nb[2], 0);
        ggml_tensor * u  = ggml_view_3d(gctx, gu, N_FF, used, k, gu->nb[1], gu->nb[2], N_FF*ggml_element_size(gu));
        ggml_tensor * h  = ggml_swiglu_split(gctx, g, u);                              // [n_ff, used, k]
        ggml_tensor * d  = ggml_mul_mat_id_ext(gctx, wdn, h, ids[v], q ? nullptr : scale, nullptr);                      // [n_embd, used, k]
        x = ggml_rms_norm(gctx, ggml_view_3d(gctx, d, N_EMBD, 1, k, d->nb[1], d->nb[2], 0), 1e-6f);
    }
    ggml_set_output(x);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
    ggml_build_forward_expand(gf, x);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "graph alloc failed\n"); return 1; }

    std::vector<float> xin(N_EMBD*k);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & f : xin) f = nd(rng);

    struct arm { std::string name; std::vector<std::pair<std::string, std::string>> env; std::vector<double> ms; double cs = 0; };
    std::vector<arm> arms;
    {
        const char * spec = getenv("MOE_BENCH_ARMS");
        std::string sp = spec ? spec : "default:";
        size_t p = 0;
        while (p <= sp.size()) {
            size_t q = sp.find(';', p); if (q == std::string::npos) q = sp.size();
            std::string a = sp.substr(p, q - p); p = q + 1;
            if (a.empty()) continue;
            arm ar; size_t c = a.find(':'); ar.name = a.substr(0, c);
            std::string rest = c == std::string::npos ? "" : a.substr(c + 1);
            size_t r = 0;
            while (r < rest.size()) {
                size_t e = rest.find(',', r); if (e == std::string::npos) e = rest.size();
                std::string kv = rest.substr(r, e - r); r = e + 1;
                size_t eq = kv.find('=');
                if (eq != std::string::npos) ar.env.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
            }
            arms.push_back(ar);
        }
    }
    auto use_arm = [&](const arm & a) {
        for (auto & o : arms) for (auto & kv : o.env) unsetenv(kv.first.c_str());
        for (auto & kv : a.env) setenv(kv.first.c_str(), kv.second.c_str(), 1);
    };

    auto run = [&](const std::vector<int32_t> & b) {
        for (int v = 0; v < visits; v++) ggml_backend_tensor_set(ids[v], b.data() + v*k*used, 0, sizeof(int32_t)*k*used);
        ggml_backend_tensor_set(x0, xin.data(), 0, sizeof(float)*xin.size());
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gf);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    for (auto & a : arms) { use_arm(a); for (int w = 0; w < warmup; w++) run(batches[w % batches.size()]); }
    const size_t na = arms.size();
    std::vector<std::vector<double>> ratio(na);
    size_t it = 0;
    for (int r = 0; r < reps; r++) for (auto & b : batches) {
        std::vector<double> t(na);
        for (size_t j = 0; j < na; j++) { const size_t i = (j + it) % na; use_arm(arms[i]); t[i] = run(b); arms[i].ms.push_back(t[i]); }
        for (size_t i = 0; i < na; i++) ratio[i].push_back(t[i]/t[0]);
        it++;
    }
    // a checksum of the last output, so that an arm that breaks the result shows up
    for (auto & a : arms) {
        use_arm(a);
        std::vector<float> out(N_EMBD*k);
        run(batches[0]);
        ggml_backend_tensor_get(x, out.data(), 0, sizeof(float)*out.size());
        for (size_t i = 0; i < out.size(); i++) a.cs += std::isfinite(out[i]) ? out[i]*std::sin(0.37*(double) i) : 1e9;
    }
    for (size_t i = 0; i < na; i++) {
        auto & a = arms[i]; auto ms = a.ms; auto rr = ratio[i];
        std::sort(ms.begin(), ms.end()); std::sort(rr.begin(), rr.end());
        double mean = 0; for (double m : ms) mean += m; mean /= ms.size();
        printf("MOE_BENCH arm=%s kind=%s k=%d batches=%zu union=%.2f layers=%d reps=%d ms_median=%.3f ms_mean=%.3f ms_p10=%.3f ms_p90=%.3f ratio_median=%.4f checksum=%.4f\n",
            a.name.c_str(), kind, k, batches.size(), uni, n_layers, reps, ms[ms.size()/2], mean, ms[ms.size()/10], ms[(ms.size()*9)/10], rr[rr.size()/2], a.cs);
    }

    ggml_gallocr_free(ga); ggml_free(gctx); ggml_backend_buffer_free(wbuf); ggml_free(wctx); ggml_backend_free(be);
    return 0;
}
