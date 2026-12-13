#!/usr/bin/python3
"""Rebuild the c3 node-profile diagnostic in pure C/ObjC (the v2 used C++ STL headers inside a .m file,
which does not compile: "fatal error: 'algorithm' file not found").

Reads r34-local/nodeprof/context.nodeprof2.m (the v2 source, C++), writes
r34-local/nodeprof/context.nodeprof3.m, reusing the v2 encode loop verbatim.
Usage: fix_nodeprof.py [--write]
"""
import sys

D = '/Users/jdumay/skippy-fleet-hillclimb/r34-local/nodeprof'
src = open(D + '/context.nodeprof2.m', encoding='utf-8').read()
WRITE = '--write' in sys.argv

INC_A = '#include <algorithm>\n#include <map>\n#include <mutex>\n#include <string>\n'
INC_B = '#include <pthread.h>\n#include <stdio.h>\n#include <string.h>\n'
assert src.count(INC_A) == 1
src = src.replace(INC_A, INC_B)

START = '// DIAGNOSTIC of round 34 c3 (never a default path)'
END = '\nstatic int ggml_metal_chunk_end('
i = src.find(START)
j = src.find(END)
assert i > 0 and j > i

region = src[i:j]

# the encode loop of the v2 function, reused verbatim
LOOP_A = '        ggml_metal_op_t ctx_op = ggml_metal_op_init('
LOOP_B = '        idx_start = idx_end;\n    }\n'
a = region.find(LOOP_A)
b = region.find(LOOP_B)
assert a > 0 and b > a
loop = region[a:b + len(LOOP_B)]

HEAD = r'''// DIAGNOSTIC of round 34 c3 (never a default path): with GGML_METAL_NODE_PROFILE=<first compute> a graph compute
// is one command buffer per fusion group, and the backend keeps, per node count and per group kind, the count, the
// summed and the maximum GPU time and the summed source bytes. Every NODEPROF_CADENCE computes it prints the node
// count seen most often as NODEPROF_DUMP, then one cumulative NODEPROF line per kind. Inactive unless set.
// Plain C only: this file is Objective-C, so no C++ containers.
enum {
    NODEPROF_CADENCE = 8,
    NODEPROF_BUCKETS = 16,
    NODEPROF_KINDS   = 512,
    NODEPROF_NAME    = 56,
};

struct ggml_metal_nodeprof_kind {
    int op; int grp; int ty; int s0op; int s0ty;
    int64_t ne[4];
    uint64_t n; uint64_t bytes;
    double us; double max_us;
    char name[NODEPROF_NAME];
};

struct ggml_metal_nodeprof_bucket {
    int nodes; int computes; int first; int last; int n_kinds; int overflow;
    uint64_t groups;
    double us;
    struct ggml_metal_nodeprof_kind kinds[NODEPROF_KINDS];
};

static pthread_mutex_t g_nodeprof_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct ggml_metal_nodeprof_bucket g_nodeprof_buckets[NODEPROF_BUCKETS];
static int g_nodeprof_computes = 0;

static const char * ggml_metal_nodeprof_op_name(int op) {
    return op >= 0 ? ggml_op_name((enum ggml_op) op) : "NA";
}

static const char * ggml_metal_nodeprof_type_name(int ty) {
    return ty >= 0 ? ggml_type_name((enum ggml_type) ty) : "NA";
}

// caller holds the mutex
static struct ggml_metal_nodeprof_bucket * ggml_metal_nodeprof_bucket_of(int nodes) {
    for (int i = 0; i < NODEPROF_BUCKETS; ++i) {
        if (g_nodeprof_buckets[i].nodes == nodes) {
            return &g_nodeprof_buckets[i];
        }
    }
    for (int i = 0; i < NODEPROF_BUCKETS; ++i) {
        struct ggml_metal_nodeprof_bucket * b = &g_nodeprof_buckets[i];
        if (b->nodes == 0) {
            b->nodes = nodes;
            b->first = -1;
            b->last = -1;
            return b;
        }
    }
    return NULL;
}

// caller holds the mutex
static struct ggml_metal_nodeprof_kind * ggml_metal_nodeprof_kind_of(struct ggml_metal_nodeprof_bucket * b,
        const struct ggml_tensor * head, int grp) {
    const int s0op = head->src[0] ? (int) head->src[0]->op   : -1;
    const int s0ty = head->src[0] ? (int) head->src[0]->type : -1;

    for (int i = 0; i < b->n_kinds; ++i) {
        struct ggml_metal_nodeprof_kind * k = &b->kinds[i];
        if (k->op != (int) head->op || k->grp != grp || k->ty != (int) head->type) {
            continue;
        }
        if (k->s0op != s0op || k->s0ty != s0ty) {
            continue;
        }
        int same = 1;
        for (int d = 0; d < 4; ++d) {
            if (k->ne[d] != head->ne[d]) {
                same = 0;
                break;
            }
        }
        if (same) {
            return k;
        }
    }

    if (b->n_kinds >= NODEPROF_KINDS) {
        b->overflow += 1;
        return NULL;
    }

    struct ggml_metal_nodeprof_kind * k = &b->kinds[b->n_kinds++];
    memset(k, 0, sizeof(*k));
    k->op   = (int) head->op;
    k->grp  = grp;
    k->ty   = (int) head->type;
    k->s0op = s0op;
    k->s0ty = s0ty;
    for (int d = 0; d < 4; ++d) {
        k->ne[d] = head->ne[d];
    }
    snprintf(k->name, sizeof(k->name), "%s", head->name);
    return k;
}

static void ggml_metal_nodeprof_dump(int compute) {
    pthread_mutex_lock(&g_nodeprof_mutex);

    struct ggml_metal_nodeprof_bucket * best = NULL;
    for (int i = 0; i < NODEPROF_BUCKETS; ++i) {
        struct ggml_metal_nodeprof_bucket * b = &g_nodeprof_buckets[i];
        if (b->nodes == 0 || b->computes == 0) {
            continue;
        }
        if (best == NULL || b->computes > best->computes) {
            best = b;
        }
    }
    if (best == NULL) {
        pthread_mutex_unlock(&g_nodeprof_mutex);
        return;
    }

    fprintf(stderr, "NODEPROF_DUMP compute=%d nodes=%d computes=%d from=%d to=%d groups_per_compute=%.1f us_per_compute=%.1f\n",
            compute, best->nodes, best->computes, best->first, best->last,
            (double) best->groups / best->computes, best->us / best->computes);
    if (best->overflow > 0) {
        fprintf(stderr, "NODEPROF_OVERFLOW nodes=%d kinds=%d dropped=%d\n", best->nodes, best->n_kinds, best->overflow);
    }
    for (int i = 0; i < best->n_kinds; ++i) {
        const struct ggml_metal_nodeprof_kind * k = &best->kinds[i];
        fprintf(stderr, "NODEPROF op=%s grp=%d ne=%lld,%lld,%lld,%lld ty=%s s0op=%s s0ty=%s n=%llu us=%.1f max_us=%.1f bytes=%llu name=%s\n",
                ggml_metal_nodeprof_op_name(k->op), k->grp,
                (long long) k->ne[0], (long long) k->ne[1], (long long) k->ne[2], (long long) k->ne[3],
                ggml_metal_nodeprof_type_name(k->ty),
                ggml_metal_nodeprof_op_name(k->s0op), ggml_metal_nodeprof_type_name(k->s0ty),
                (unsigned long long) k->n, k->us, k->max_us, (unsigned long long) k->bytes, k->name);
    }

    pthread_mutex_unlock(&g_nodeprof_mutex);
}

static enum ggml_status ggml_metal_graph_compute_by_node(ggml_metal_t ctx, struct ggml_cgraph * gf, id<MTLCommandQueue> queue, int first_compute) {
    const int n_nodes = gf->n_nodes;
    const int compute = g_nodeprof_computes++;
    const bool print = compute >= first_compute;
    int n_groups = 0;

    if (print && (compute - first_compute) % NODEPROF_CADENCE == 0) {
        ggml_metal_nodeprof_dump(compute);
    }

    struct ggml_metal_nodeprof_bucket * bucket = NULL;
    if (print) {
        pthread_mutex_lock(&g_nodeprof_mutex);
        bucket = ggml_metal_nodeprof_bucket_of(n_nodes);
        pthread_mutex_unlock(&g_nodeprof_mutex);
    }

    for (int idx_start = 0; idx_start < n_nodes; ) {
        const int idx_end = MIN(idx_start + ggml_metal_fusion_max(gf, idx_start), n_nodes);
        n_groups += 1;

        id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];

        if (print && bucket != NULL) {
            const struct ggml_tensor * head = gf->nodes[idx_start];

            uint64_t bytes = 0;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                bytes += head->src[s] ? ggml_nbytes(head->src[s]) : 0;
            }

            pthread_mutex_lock(&g_nodeprof_mutex);
            struct ggml_metal_nodeprof_kind * kind = ggml_metal_nodeprof_kind_of(bucket, head, idx_end - idx_start);
            pthread_mutex_unlock(&g_nodeprof_mutex);

            if (kind != NULL) {
                const uint64_t bytes_cap = bytes;
                struct ggml_metal_nodeprof_bucket * bucket_cap = bucket;
                [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    const double us = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
                    pthread_mutex_lock(&g_nodeprof_mutex);
                    kind->n += 1;
                    kind->us += us;
                    if (us > kind->max_us) {
                        kind->max_us = us;
                    }
                    kind->bytes += bytes_cap;
                    if (bucket_cap != NULL) {
                        bucket_cap->us += us;
                    }
                    pthread_mutex_unlock(&g_nodeprof_mutex);
                }];
            }
        }

'''

TAIL = '''
    if (print && bucket != NULL) {
        pthread_mutex_lock(&g_nodeprof_mutex);
        bucket->computes += 1;
        bucket->groups += (uint64_t) n_groups;
        if (bucket->first < 0) {
            bucket->first = compute;
        }
        bucket->last = compute;
        pthread_mutex_unlock(&g_nodeprof_mutex);
    }

    return GGML_STATUS_SUCCESS;
}
'''

new_region = HEAD + loop + TAIL
out = src[:i] + new_region + src[j:]

assert 'std::' not in out, 'a C++ construct is left'
assert 'string>' not in out and 'algorithm' not in out
last = [l for l in out.split('\n') if l.strip()][-1]
print('region', len(region.split('\n')), '->', len(new_region.split('\n')), 'lines; file', len(out.split('\n')), 'lines')
print('c++ std use:', out.count('std::'), '| mutex uses', out.count('pthread_mutex_lock'))
if WRITE:
    open(D + '/context.nodeprof3.m', 'w', encoding='utf-8').write(out)
    print('written context.nodeprof3.m')
