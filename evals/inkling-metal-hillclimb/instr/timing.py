"""Experiment only: env-gated host timers (SKIPPY_PHASE_TIMING=1) around Skippy's verify decode and
sampling (native) and the DFlash draft decode and readout (Rust). Aggregates print every 200 calls.
  python3 timing.py SKIPPY_REPO_ROOT"""
import sys, pathlib
root = pathlib.Path(sys.argv[1])
p = root / ".deps/llama.cpp/src/skippy/verification.cpp"; s = p.read_text()
hdr = '''#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace { struct gi_ph { double a = 0, b = 0; long n = 0; long rows = 0; }; static gi_ph gi_v;
static bool gi_on() { static int on = -1; if (on < 0) on = std::getenv("SKIPPY_PHASE_TIMING") ? 1 : 0; return on == 1; }
static double gi_now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); } }
'''
s = hdr + s
old = "    status = skippy_prepare_output_activation_frame("
assert old in s
s = s.replace(old, "    const double gi_t0 = gi_now();\n" + old, 1)
old2 = "    if (skippy_runtime_is_terminal_stage(&session->stage_model->config)) {\n        // Token-batch verification"
assert old2 in s
s = s.replace(old2, "    const double gi_t1 = gi_now();\n" + old2, 1)
old3 = "        // Draft from the last row whose input was confirmed"
assert old3 in s
s = s.replace(old3, '''        if (gi_on()) { const double gi_t2 = gi_now(); gi_v.a += gi_t1 - gi_t0; gi_v.b += gi_t2 - gi_t1; gi_v.n++; gi_v.rows += *out_token_count;
            if (gi_v.n % 200 == 0) { fprintf(stderr, "GI_PHASE verify n=%ld decode_ms=%.3f sample_ms=%.3f rows_sampled=%.2f\\n", gi_v.n, gi_v.a/gi_v.n/1000, gi_v.b/gi_v.n/1000, (double)gi_v.rows/gi_v.n); } }
''' + old3, 1)
p.write_text(s)
r = root / "crates/skippy-runtime/src/dflash.rs"; t = r.read_text()
old = "        let rc = unsafe { (self.api.decode)(ctx.as_ptr(), self.batch.as_raw(self.mrope)) };\n        let tokens = if rc == 0 {\n            self.read_block(ctx, draft_tokens)"
assert old in t
new = '''        let gi_t0 = std::time::Instant::now();
        let rc = unsafe { (self.api.decode)(ctx.as_ptr(), self.batch.as_raw(self.mrope)) };
        let gi_t1 = std::time::Instant::now();
        let tokens = if rc == 0 {
            self.read_block(ctx, draft_tokens)'''
t = t.replace(old, new, 1)
old2 = "        // The noise block is scratch; only target features persist.\n        self.truncate(seq_id, anchor_position);\n        tokens"
assert old2 in t
new2 = '''        // The noise block is scratch; only target features persist.
        let gi_t2 = std::time::Instant::now();
        self.truncate(seq_id, anchor_position);
        if std::env::var_os("SKIPPY_PHASE_TIMING").is_some() {
            use std::sync::atomic::{AtomicU64, Ordering};
            static N: AtomicU64 = AtomicU64::new(0); static D: AtomicU64 = AtomicU64::new(0); static R: AtomicU64 = AtomicU64::new(0); static T: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed) + 1;
            D.fetch_add((gi_t1 - gi_t0).as_micros() as u64, Ordering::Relaxed);
            R.fetch_add((gi_t2 - gi_t1).as_micros() as u64, Ordering::Relaxed);
            T.fetch_add(gi_t2.elapsed().as_micros() as u64, Ordering::Relaxed);
            if n % 200 == 0 {
                eprintln!("GI_PHASE draft n={} decode_ms={:.3} read_ms={:.3} truncate_ms={:.3}", n,
                    D.load(Ordering::Relaxed) as f64 / n as f64 / 1000.0, R.load(Ordering::Relaxed) as f64 / n as f64 / 1000.0,
                    T.load(Ordering::Relaxed) as f64 / n as f64 / 1000.0);
            }
        }
        tokens'''
t = t.replace(old2, new2, 1)
r.write_text(t)
print("phase timers added")

c = root / ".deps/llama.cpp/src/llama-context.cpp"; u = c.read_text()
hdr2 = """#include <chrono>
#include <cstdlib>
namespace { struct gi_ctx_t { double build = 0, inputs = 0, compute = 0, alloc = 0; long n = 0, reused = 0, built = 0; long tok = 0; }; static gi_ctx_t gi_c;
static bool gi_c_on() { static int on = -1; if (on < 0) on = std::getenv("SKIPPY_PHASE_TIMING") ? 1 : 0; return on == 1; }
static double gi_c_now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); } }
"""
u = hdr2 + u
o1 = "    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {"
assert o1 in u
u = u.replace(o1, "    const double gi_b0 = gi_c_now(); bool gi_reused = false;\n" + o1, 1)
o2 = "        n_reused++;\n    } else {"
assert o2 in u
u = u.replace(o2, "        n_reused++; gi_reused = true;\n    } else {", 1)
oa = "        skippy_trace::scope alloc_trace(\"llama.graph_alloc\");"
assert oa in u
u = u.replace(oa, "        const double gi_a0 = gi_c_now();\n" + oa, 1)
ob = "        alloc_trace.end();\n"
assert ob in u
u = u.replace(ob, ob + "        gi_c.alloc += gi_c_now() - gi_a0;\n", 1)
o3 = "    // set the input data for the input tensors\n    {"
assert o3 in u
u = u.replace(o3, "    const double gi_b1 = gi_c_now();\n" + o3, 1)
o4 = "    // submits the graph; the device may still be running it on return"
assert o4 in u
u = u.replace(o4, "    const double gi_b2 = gi_c_now();\n" + o4, 1)
o5 = "    if (receipt_capture) {\n        skippy_receipt_report_ubatch(*receipt_capture, sched.get(), ubatch, mctx, *res);\n    }\n\n    ret = GGML_STATUS_SUCCESS;"
assert o5 in u
u = u.replace(o5, """    if (gi_c_on()) { const double gi_b3 = gi_c_now(); gi_c.n++; gi_c.tok += ubatch.n_tokens; if (gi_reused) gi_c.reused++; else gi_c.built++;
        gi_c.build += gi_b1 - gi_b0; gi_c.inputs += gi_b2 - gi_b1; gi_c.compute += gi_b3 - gi_b2;
        if (gi_c.n % 500 == 0) { fprintf(stderr, "GI_PHASE ubatch n=%ld built=%ld reused=%ld avg_tokens=%.2f build_alloc_ms=%.3f (alloc per rebuild %.3f) set_inputs_ms=%.3f compute_submit_ms=%.3f\\n",
            gi_c.n, gi_c.built, gi_c.reused, (double)gi_c.tok/gi_c.n, gi_c.build/gi_c.n/1000, gi_c.built ? gi_c.alloc/gi_c.built/1000 : 0.0, gi_c.inputs/gi_c.n/1000, gi_c.compute/gi_c.n/1000); } }
""" + o5, 1)
c.write_text(u)
print("ubatch timers added")
