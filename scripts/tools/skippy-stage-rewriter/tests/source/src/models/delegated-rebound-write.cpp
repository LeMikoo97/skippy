struct ggml_tensor {};
struct layer_type {};
struct model_type {
  ggml_tensor *tok_embd;
  int n_layers_per_stack;
  int n_passes;
  layer_type *layers;
};

// A delegated whole-model builder whose pass boundary swaps in a distinct
// tensor through a pointer parameter: the callee's body replaces the
// pointee with a tensor the caller did not hold, so the next pass never
// starts from the previous pass's exit. That proven replacement — not the
// parameter's pointer type — is the rebind evidence.
struct model_delegated_rebound {
  struct graph {
    const model_type &model;
    graph(const model_type &model);
    ggml_tensor *build_inp_embd(ggml_tensor *);
    ggml_tensor *block(ggml_tensor *cur, int il) const;
    ggml_tensor *read_back(ggml_tensor **x) const;
    void build_pass(ggml_tensor *&cur, int pass) const;
  };
};

void model_delegated_rebound::graph::build_pass(ggml_tensor *&cur,
                                                int pass) const {
  for (int il = 0; il < model.n_layers_per_stack; ++il) {
    const layer_type &layer = model.layers[pass * model.n_layers_per_stack + il];
    (void)layer;
    cur = block(cur, pass * model.n_layers_per_stack + il);
  }
}

ggml_tensor *model_delegated_rebound::graph::read_back(ggml_tensor **x) const {
  // the pass boundary swaps in a distinct tensor: the next pass starts from
  // a tensor the previous pass never produced
  *x = model.tok_embd;
  return *x;
}

model_delegated_rebound::graph::graph(const model_type &model) : model(model) {
  ggml_tensor *inpL = build_inp_embd(model.tok_embd);
  for (int pass = 0; pass < model.n_passes; ++pass) {
    build_pass(inpL, pass);
    // the pass boundary blends a memory read into the carried activation
    ggml_tensor *retrieved = read_back(&inpL);
    (void)retrieved;
  }
}
