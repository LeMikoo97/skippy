// Stand-in for ggml's abort hook: the fixture tree carries no system headers.
void abort();

// The upstream assert wraps its condition in a single-iteration do/while, so
// the visit-count comparison is only reachable through a macro expansion. Its
// body runs once, which still decides the completed count.
#define FIXTURE_ASSERT(condition)                                              \
  do {                                                                         \
    if (!(condition)) {                                                        \
      abort();                                                                 \
    }                                                                          \
  } while (0)

struct ggml_tensor {};
struct model_type {
  ggml_tensor *tok_embd;
  int n_phys;
  int core_start;
  int core_end;
  int n_layer_core;
  int n_passes;
  int n_layer;
};

struct model_delegated_visits_assert_macro {
  struct graph {
    const model_type &model;
    int n_layer = 0;
    ggml_tensor *t_layer_inp[16];
    graph(const model_type &model);
    void begin_block(ggml_tensor *, int);
    void end_block(ggml_tensor *, int);
    ggml_tensor *build_inp_embd(ggml_tensor *);
    ggml_tensor *build_layer(ggml_tensor *cur, int il, int ip) const;
    ggml_tensor *build_core_pass(int pass, ggml_tensor *cur, int &visit);
  };
};

ggml_tensor *
model_delegated_visits_assert_macro::graph::build_core_pass(int pass,
                                                            ggml_tensor *cur,
                                                            int &visit) {
  for (int ip = model.core_start; ip < model.core_start + model.n_layer_core;
       ++ip) {
    const int il =
        pass == 0 ? ip : model.n_phys + (pass - 1) + (ip - model.core_start);
    t_layer_inp[visit++] = cur;
    if (pass == 0) {
      cur = build_layer(cur, il, ip);
      continue;
    }
    cur = build_layer(cur, il, ip);
  }
  return cur;
}

model_delegated_visits_assert_macro::graph::graph(const model_type &model)
    : model(model) {
  ggml_tensor *cur = build_inp_embd(model.tok_embd);
  int visit = 0;
  for (int il = 0; il < model.core_start; ++il) {
    t_layer_inp[visit++] = cur;
    cur = build_layer(cur, il, il);
  }
  for (int pass = 0; pass < model.n_passes; ++pass) {
    cur = build_core_pass(pass, cur, visit);
  }
  for (int il = model.core_end; il < model.n_phys; ++il) {
    t_layer_inp[visit++] = cur;
    cur = build_layer(cur, il, il);
  }
  FIXTURE_ASSERT(visit == n_layer);
}
