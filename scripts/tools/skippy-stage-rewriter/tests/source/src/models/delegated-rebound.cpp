struct ggml_tensor {};
struct layer_type {};
struct model_type {
  ggml_tensor *tok_embd;
  int n_layers_per_stack;
  int n_passes;
  layer_type *layers;
};

// A delegated whole-model builder with one pass invocation per loop
// iteration whose pass boundary rebinds the carried activation through a
// memory read. The next pass therefore never starts from the previous
// pass's exit, which is proven across the loop's back edge.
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
  *x = *x;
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
