// Stand-in for ggml's abort hook: the fixture tree carries no system headers.
void abort();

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

// A whole-model builder whose repeating-layer domains are delegated to a
// helper that each pass invokes with the constructor's visit counter by
// reference. Every iteration snapshots one t_layer_inp slot, so the counter
// carries the boundary ordinals across all three domains.
struct model_delegated_visits_prelude {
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

ggml_tensor *model_delegated_visits_prelude::graph::build_core_pass(int pass,
                                                            ggml_tensor *cur,
                                                            int &visit) {
  for (int ip = model.core_start; ip < model.core_start + model.n_layer_core;
       ++ip) {
    begin_block(cur, visit);
    const int slot = ip;
    const int il =
        pass == 0 ? ip : model.n_phys + (pass - 1) + (ip - model.core_start);
    t_layer_inp[visit++] = cur;
    if (pass == 0) {
      cur = build_layer(cur, il, slot);
      end_block(cur, visit - 1);
      continue;
    }
    cur = build_layer(cur, il, slot);
    end_block(cur, visit - 1);
  }
  return cur;
}

model_delegated_visits_prelude::graph::graph(const model_type &model) : model(model) {
  ggml_tensor *cur = build_inp_embd(model.tok_embd);
  int visit = 0;
  for (int il = 0; il < model.core_start; ++il) {
    begin_block(cur, visit);
    const int slot = il;
    t_layer_inp[visit++] = cur;
    cur = build_layer(cur, il, slot);
    end_block(cur, visit - 1);
  }
  for (int pass = 0; pass < model.n_passes; ++pass) {
    cur = build_core_pass(pass, cur, visit);
  }
  for (int il = model.core_end; il < model.n_phys; ++il) {
    begin_block(cur, visit);
    const int slot = il;
    t_layer_inp[visit++] = cur;
    cur = build_layer(cur, il, slot);
    end_block(cur, visit - 1);
  }
  if (visit != n_layer) {
    // A visit-count mismatch must not return normally: the builder would
    // otherwise ship a graph missing layer slots.
    abort();
  }
}
