//! Emit the guarded decoder loop while preserving MIL binding order.

use super::*;

pub(super) struct DecoderLoop<'a, 'source> {
    pub body: &'a body::Body,
    pub ops: &'a [Op<'source>],
    pub cache: &'a [CachePort],
    pub growing: &'a [&'a CachePort],
    pub bank_outputs: &'a [&'a String],
    pub score: &'a str,
    pub width: usize,
    pub capacity: usize,
    pub recheck: Option<&'a rescore::Projection<'source>>,
    pub options: Options,
}

struct LoopRegisters {
    tokens: String,
    positions: String,
    ids: String,
    original_projection: Option<String>,
    zero: String,
    one: String,
    axis2: String,
    invalid: String,
    offsets: String,
    max_axis: String,
    row_shape: String,
    flag_shape: String,
    bias_shape: String,
    flag: String,
    no: String,
    positive_inf: String,
    negative_inf: String,
    half_zero: String,
    stop_gap: Option<String>,
    int_dtype: String,
    scatter_mode: String,
    allowed: String,
    scalar_bool: String,
    scalar_int: String,
    output_tokens: String,
    output_margins: String,
    results: Vec<String>,
    state: Vec<String>,
}

impl DecoderLoop<'_, '_> {
    pub(super) fn write(&self, lookups: [Blob; 3], output: impl Write) -> Result<()> {
        let mut writer = Writer::default();
        let registers = self.emit_header(&mut writer, lookups)?;
        self.emit_body(&mut writer, &registers)?;
        self.emit_results(&mut writer, &registers)?;
        writer.finish(output)
    }

    fn emit_header(&self, writer: &mut Writer, lookups: [Blob; 3]) -> Result<LoopRegisters> {
        let Self {
            body,
            cache,
            growing,
            width,
            ..
        } = self;
        let (cap, vocab, channel) = (self.capacity, body.vocabulary, body.token_table.columns);
        let width = *width;
        let score_trace = self.options.score_trace;
        let [tokens, positions, ids] = lookups.map(|(kind, dims, offset)| {
            let ty = tensor(kind, &dims);
            writer.literal(&ty, &format!("{ty}(BLOBFILE(path = string(\"@model_path/weights/lookup.bin\"), offset = uint64({offset})))"))
        });
        let original_projection = self.recheck.map(|projection| projection.literal(writer));
        let zero = writer.integer(0);
        let one = writer.integer(1);
        let axis2 = writer.integer(2);
        let invalid = writer.integer(-1);
        let capacity_bound = writer.integer(i32::try_from(cap)?);
        let vocabulary_bound = writer.integer(i32::try_from(vocab)?);
        let offsets = writer.vector(&(0..i32::try_from(cap)?).collect::<Vec<_>>());
        let empty = writer.vector(&vec![-1; cap]);
        let squeeze_axis = writer.vector(&[0]);
        let max_axis = writer.vector(&[-1]);
        let row_shape = writer.vector(&[1, 1, i32::try_from(channel)?]);
        let flag_shape = writer.vector(&[1]);
        let bias_shape = writer.vector(&[1, 1, i32::try_from(cap)?]);
        // After indexed cache-write lowering the temporary update tensor is dead.
        let flag = writer.bool(true);
        let no = writer.bool(false);
        let positive_inf = writer.literal("fp16", "fp16(inf)");
        let negative_inf = writer.literal("fp16", "fp16(-inf)");
        let half_zero = writer.literal("fp16", "fp16(0)");
        let stop_gap = self
            .options
            .stop_gap
            .map(|value| writer.literal("fp16", &format!("fp16({})", value.to_f32())));
        let half_dtype = writer.literal("string", "string(\"fp16\")");
        let bool_dtype = writer.literal("string", "string(\"bool\")");
        let int_dtype = writer.literal("string", "string(\"int32\")");
        let scatter_mode = writer.literal("string", "string(\"update\")");
        let allowed = writer.cast(CONTROLS[3], &tensor("bool", &[1, 1, vocab]), &bool_dtype);
        writer.operation(
            &tensor("fp16", &[1, 1, width]),
            "cast",
            &body.input_names[LOG_MULTIPLICITY],
            &[("dtype", &half_dtype), ("x", CONTROLS[4])],
        );
        for port in cache.iter().filter(|port| !port.grows) {
            writer.operation(
                &tensor("fp16", &port.shape),
                "identity",
                &port.body,
                &[("x", &port.native)],
            );
        }
        let scalar_bool = tensor("bool", &[1]);
        let scalar_int = tensor("int32", &[1]);
        let output_tokens = tensor("int32", &[cap]);
        let output_margins = tensor("fp16", &[cap]);
        let initial_margins = if score_trace {
            let shape = writer.vector(&[i32::try_from(cap)?]);
            Some(writer.emit(
                &output_margins,
                "fill",
                &[("shape", &shape), ("value", &half_zero)],
            ))
        } else {
            None
        };
        let state_types: Vec<_> = [
            scalar_int.clone(),
            scalar_int.clone(),
            output_tokens.clone(),
        ]
        .into_iter()
        .chain(growing.iter().map(|port| tensor("fp16", &port.shape)))
        .chain(score_trace.then(|| output_margins.clone()))
        .collect();
        let results: Vec<_> = state_types.iter().map(|_| writer.name()).collect();
        let header: Vec<_> = state_types.iter().map(|_| writer.name()).collect();
        let state: Vec<_> = state_types.iter().map(|_| writer.name()).collect();
        let binds = |names: &[String]| {
            state_types
                .iter()
                .zip(names)
                .map(|(ty, name)| format!("{ty} {name}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let initial: Vec<_> = [CONTROLS[0], CONTROLS[1], empty.as_str()]
            .into_iter()
            .chain(growing.iter().map(|port| port.native.as_str()))
            .chain(initial_margins.as_deref())
            .collect();
        writer.line(&format!(
            "{} = while_loop(loop_vars = ({}))[name = string(\"packed_generation\")]",
            binds(&results),
            initial.join(", ")
        ));
        writer.line(&format!("({}) {{", binds(&header)));
        let valid = writer.emit(
            &scalar_bool,
            "greater_equal",
            &[("x", &header[0]), ("y", &zero)],
        );
        let in_vocab = writer.emit(
            &scalar_bool,
            "less",
            &[("x", &header[0]), ("y", &vocabulary_bound)],
        );
        let in_cache = writer.emit(
            &scalar_bool,
            "less",
            &[("x", &header[1]), ("y", &capacity_bound)],
        );
        let unfinished = writer.emit(
            &scalar_bool,
            "not_equal",
            &[("x", &header[0]), ("y", CONTROLS[2])],
        );
        let valid_token = writer.emit(
            &scalar_bool,
            "logical_and",
            &[("x", &valid), ("y", &in_vocab)],
        );
        let can_run = writer.emit(
            &scalar_bool,
            "logical_and",
            &[("x", &valid_token), ("y", &in_cache)],
        );
        let condition = writer.emit(
            &scalar_bool,
            "logical_and",
            &[("x", &can_run), ("y", &unfinished)],
        );
        let condition = writer.emit(
            "bool",
            "squeeze",
            &[("axes", &squeeze_axis), ("x", &condition)],
        );
        writer.line(&format!("}} -> ({condition})"));
        writer.line(&format!("({}) {{", binds(&state)));

        Ok(LoopRegisters {
            tokens,
            positions,
            ids,
            original_projection,
            zero,
            one,
            axis2,
            invalid,
            offsets,
            max_axis,
            row_shape,
            flag_shape,
            bias_shape,
            flag,
            no,
            positive_inf,
            negative_inf,
            half_zero,
            stop_gap,
            int_dtype,
            scatter_mode,
            allowed,
            scalar_bool,
            scalar_int,
            output_tokens,
            output_margins,
            results,
            state,
        })
    }

    fn emit_body(&self, writer: &mut Writer, registers: &LoopRegisters) -> Result<()> {
        let Self {
            bank_outputs,
            score,
            ..
        } = self;
        let vocab = self.body.vocabulary;
        let score = *score;
        let score_trace = self.options.score_trace;
        let LoopRegisters {
            ids,
            original_projection,
            zero,
            one,
            invalid,
            max_axis,
            flag_shape,
            flag,
            no,
            positive_inf,
            negative_inf,
            stop_gap,
            scatter_mode,
            allowed,
            scalar_bool,
            scalar_int,
            output_tokens,
            output_margins,
            state,
            ..
        } = registers;
        self.bind_iteration_inputs(writer, registers)?;
        let scores = tensor("fp16", &[1, 1, vocab]);
        let eligible = tensor("bool", &[1, 1, vocab]);
        let abs = writer.emit(&scores, "abs", &[("x", score)]);
        let finite = writer.emit(&eligible, "less", &[("x", &abs), ("y", positive_inf)]);
        let permit = writer.emit(&eligible, "logical_and", &[("x", &finite), ("y", allowed)]);
        let filtered = writer.emit(
            &scores,
            "select",
            &[("cond", &permit), ("a", score), ("b", negative_inf)],
        );
        let best = writer.emit(
            &tensor("fp16", &[1, 1, 1]),
            "reduce_max",
            &[("axes", max_axis), ("keep_dims", flag), ("x", &filtered)],
        );
        let ties = writer.emit(&eligible, "equal", &[("x", score), ("y", &best)]);
        let winners = writer.emit(&eligible, "logical_and", &[("x", &ties), ("y", &permit)]);
        let eligible_ids = writer.emit(
            &tensor("int32", &[1, 1, vocab]),
            "select",
            &[("cond", &winners), ("a", ids), ("b", invalid)],
        );
        let chosen = writer.emit(
            &tensor("int32", &[1, 1]),
            "reduce_max",
            &[("axes", max_axis), ("keep_dims", no), ("x", &eligible_ids)],
        );
        let leading = writer.reshape(&chosen, "int32", &[1], flag_shape);
        let (next_token, projection_gap) = if let (Some(projection), Some(weights)) =
            (self.recheck, original_projection.as_ref())
        {
            projection.pick(
                writer,
                rescore::Choices {
                    table: weights,
                    scores: &filtered,
                    allowed: &permit,
                    ids,
                    leading: &leading,
                    best: &best,
                    negative_inf,
                    capture_gap: score_trace,
                },
            )?
        } else {
            (leading, None)
        };
        let write_at = writer.emit(scalar_int, "sub", &[("x", &state[1]), ("y", CONTROLS[1])]);
        let new_tokens = writer.emit(
            output_tokens,
            "scatter",
            &[
                ("axis", zero),
                ("data", &state[2]),
                ("indices", &write_at),
                ("mode", scatter_mode),
                ("updates", &next_token),
                ("validate_indices", flag),
            ],
        );
        let advanced = writer.emit(scalar_int, "add", &[("x", &state[1]), ("y", one)]);
        let mut loop_token = next_token.clone();
        let margins = if score_trace {
            let gap = projection_gap.unwrap_or_else(|| {
                let candidate =
                    writer.emit(&eligible, "not_equal", &[("x", ids), ("y", &next_token)]);
                let other = writer.emit(
                    &scores,
                    "select",
                    &[("cond", &candidate), ("a", &filtered), ("b", negative_inf)],
                );
                let second = writer.emit(
                    &tensor("fp16", &[1, 1, 1]),
                    "reduce_max",
                    &[("axes", max_axis), ("keep_dims", flag), ("x", &other)],
                );
                let gap = writer.emit(
                    &tensor("fp16", &[1, 1, 1]),
                    "sub",
                    &[("x", &best), ("y", &second)],
                );
                writer.reshape(&gap, "fp16", &[1], flag_shape)
            });
            if let Some(stop_gap) = stop_gap {
                let confident =
                    writer.emit(scalar_bool, "greater", &[("x", &gap), ("y", stop_gap)]);
                // Keep the emitted token and its margin for the host's check.
                // The invalid next input stops only the packed continuation.
                loop_token = writer.emit(
                    scalar_int,
                    "select",
                    &[("cond", &confident), ("a", &next_token), ("b", invalid)],
                );
            }
            let previous = state.last().context("missing packed score state")?;
            Some(writer.emit(
                output_margins,
                "scatter",
                &[
                    ("axis", zero),
                    ("data", previous),
                    ("indices", &write_at),
                    ("mode", scatter_mode),
                    ("updates", &gap),
                    ("validate_indices", flag),
                ],
            ))
        } else {
            None
        };
        let returns: Vec<_> = [loop_token.as_str(), advanced.as_str(), new_tokens.as_str()]
            .into_iter()
            .chain(bank_outputs.iter().map(|name| name.as_str()))
            .chain(margins.as_deref())
            .collect();
        writer.line(&format!("}} -> ({});", returns.join(", ")));
        Ok(())
    }

    fn bind_iteration_inputs(&self, writer: &mut Writer, registers: &LoopRegisters) -> Result<()> {
        let Self {
            body,
            growing,
            bank_outputs,
            ..
        } = self;
        let (cap, channel) = (self.capacity, body.token_table.columns);
        let LoopRegisters {
            tokens,
            positions,
            state,
            zero,
            flag,
            offsets,
            row_shape,
            half_zero,
            negative_inf,
            bias_shape,
            axis2,
            scatter_mode,
            ..
        } = registers;
        let gather = |writer: &mut Writer, table: &str, index: &str| {
            writer.emit(
                &tensor("fp16", &[1, channel]),
                "gather",
                &[
                    ("axis", zero),
                    ("batch_dims", zero),
                    ("indices", index),
                    ("validate_indices", flag),
                    ("x", table),
                ],
            )
        };
        let token = gather(writer, tokens, &state[0]);
        writer.operation(
            &tensor("fp16", &[1, 1, channel]),
            "reshape",
            &body.input_names[body::TOKEN_ROW],
            &[("shape", row_shape), ("x", &token)],
        );
        let position = gather(writer, positions, &state[1]);
        writer.operation(
            &tensor("fp16", &[1, channel]),
            "identity",
            &body.input_names[body::POSITION_ROW],
            &[("x", &position)],
        );
        let visible = writer.emit(
            &tensor("bool", &[cap]),
            "less_equal",
            &[("x", offsets), ("y", &state[1])],
        );
        let causal = writer.emit(
            &tensor("fp16", &[cap]),
            "select",
            &[("cond", &visible), ("a", half_zero), ("b", negative_inf)],
        );
        writer.operation(
            &tensor("fp16", &[1, 1, cap]),
            "reshape",
            &body.input_names[CAUSAL_BIAS],
            &[("shape", bias_shape), ("x", &causal)],
        );
        for (port, current) in growing.iter().zip(&state[3..]) {
            writer.operation(
                &tensor("fp16", &port.shape),
                "identity",
                &port.body,
                &[("x", current)],
            );
        }
        let rewrites = rewrite_body(self.ops, body, growing, bank_outputs)?;
        let carry = EmitOptimizations {
            axis: axis2,
            cursor: &state[1],
            mode: scatter_mode,
            validate: flag,
        };
        rewrites.emit(writer, &carry)?;

        Ok(())
    }

    fn emit_results(&self, writer: &mut Writer, registers: &LoopRegisters) -> Result<()> {
        let growing = self.growing;
        let score_trace = self.options.score_trace;
        let LoopRegisters {
            zero,
            flag,
            no,
            positive_inf,
            int_dtype,
            scalar_int,
            output_tokens,
            output_margins,
            results,
            ..
        } = registers;
        writer.operation(output_tokens, "identity", OUTPUTS[0], &[("x", &results[2])]);
        writer.operation(scalar_int, "identity", OUTPUTS[1], &[("x", &results[1])]);
        let mut healthy = Vec::new();
        for (bank, state) in growing.iter().zip(&results[3..]) {
            let abs = writer.emit(&tensor("fp16", &bank.shape), "abs", &[("x", state)]);
            let finite = writer.emit(
                &tensor("bool", &bank.shape),
                "less",
                &[("x", &abs), ("y", positive_inf)],
            );
            let bits = writer.cast(&finite, &tensor("int32", &bank.shape), int_dtype);
            healthy.push(writer.emit("int32", "reduce_min", &[("keep_dims", no), ("x", &bits)]));
        }
        let stacked = writer.emit(
            &tensor("int32", &[healthy.len()]),
            "stack",
            &[
                ("axis", zero),
                ("values", &format!("({})", healthy.join(", "))),
            ],
        );
        writer.operation(
            scalar_int,
            "reduce_min",
            OUTPUTS[2],
            &[("keep_dims", flag), ("x", &stacked)],
        );
        let mut output_names = OUTPUTS.to_vec();
        if score_trace {
            writer.operation(
                output_margins,
                "identity",
                MARGINS,
                &[("x", results.last().context("missing packed score result")?)],
            );
            output_names.push(MARGINS);
        }
        writer.line(&format!("}} -> ({});", output_names.join(", ")));
        writer.line("}");
        Ok(())
    }
}
