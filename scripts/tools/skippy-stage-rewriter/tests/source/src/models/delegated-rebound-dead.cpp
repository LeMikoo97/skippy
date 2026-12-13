struct ggml_tensor {};
struct layer_type {};
struct model_type {
  ggml_tensor *tok_embd;
  int n_layers_per_stack;
  int n_passes;
  layer_type *layers;
};

// A delegated whole-model builder whose pass boundary carries a write to the
// carried activation that never executes: the write sits behind a
// constant-false condition, so the next pass still starts from the previous
// pass's exit. An unreachable write is not rebind evidence, so this builder
// stays unproven exactly like the self-assigning variant.
struct model_delegated_rebound_dead {
  struct graph {
    const model_type &model;
    graph(const model_type &model);
    ggml_tensor *build_inp_embd(ggml_tensor *);
    ggml_tensor *block(ggml_tensor *cur, int il) const;
    void build_pass(ggml_tensor *&cur, int pass) const;
  };
};

void model_delegated_rebound_dead::graph::build_pass(ggml_tensor *&cur,
                                                     int pass) const {
  for (int il = 0; il < model.n_layers_per_stack; ++il) {
    const layer_type &layer = model.layers[pass * model.n_layers_per_stack + il];
    (void)layer;
    cur = block(cur, pass * model.n_layers_per_stack + il);
  }
}

model_delegated_rebound_dead::graph::graph(const model_type &model) : model(model) {
  ggml_tensor *inpL = build_inp_embd(model.tok_embd);
  for (int pass = 0; pass < model.n_passes; ++pass) {
    build_pass(inpL, pass);
    // unreachable: the write never executes between the invocations, so the
    // handoff still chains and no boundary sequence is excluded
    if (false) {
      inpL = model.tok_embd;
    }
  }
}
