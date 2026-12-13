struct ggml_tensor {};
struct layer_type {};
struct model_type {
  ggml_tensor *tok_embd;
  ggml_tensor *state_init;
  int n_layers_per_stack;
  layer_type *layers;
};

ggml_tensor *ggml_add(ggml_tensor *, ggml_tensor *);

// A delegated whole-model builder whose consecutive stack invocations do not
// chain: each stack is re-entered on a tensor mixed after the previous stack
// exited, so no block boundary sequence can make every entry the previous
// exit. The rewriter must prove that intervention and report the builder as
// whole-model with the evidence, never as supported by default.
struct model_delegated_mixed {
  struct graph {
    const model_type &model;
    graph(const model_type &model);
    ggml_tensor *build_inp_embd(ggml_tensor *);
    ggml_tensor *block(ggml_tensor *cur, int il) const;
    ggml_tensor *build_stack(ggml_tensor *cur, int slot_base) const;
  };
};

ggml_tensor *model_delegated_mixed::graph::build_stack(ggml_tensor *cur,
                                                       int slot_base) const {
  for (int il = 0; il < model.n_layers_per_stack; ++il) {
    const layer_type &layer = model.layers[slot_base + il];
    (void)layer;
    cur = block(cur, slot_base + il);
  }
  return cur;
}

model_delegated_mixed::graph::graph(const model_type &model) : model(model) {
  ggml_tensor *zH = build_inp_embd(model.tok_embd);
  ggml_tensor *zL = model.state_init;
  for (int cycle = 0; cycle < 2; ++cycle) {
    zL = build_stack(ggml_add(zH, zL), cycle * model.n_layers_per_stack);
  }
}
