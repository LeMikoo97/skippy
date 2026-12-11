#[path = "bindgen/generator.rs"]
mod generator;
#[path = "build/native_link.rs"]
mod native_link;

fn main() {
    bindings_main();
    abi_fingerprint_main();
    native_link::native_link_main();
}

const LLAMA_SKIPPY_ABI_HEADERS: &[&str] = &[
    "include/llama.h",
    "include/llama-stage.h",
    "include/llama-state.h",
    "include/llama-stage-plan.h",
    "include/llama-receipt.h",
    "common/stage-chat.h",
    "ggml/include/ggml.h",
    "tools/mtmd/mtmd.h",
    "tools/mtmd/mtmd-helper.h",
];

fn abi_fingerprint_main() {
    let manifest_dir = std::path::PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"),
    );
    let workspace_root = manifest_dir.join("../..");
    let llama_root = std::env::var("LLAMA_WORKDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join(".deps/llama.cpp"));
    let fp = if llama_root.join("include/llama.h").exists() {
        for rel in LLAMA_SKIPPY_ABI_HEADERS {
            let path = llama_root.join(rel);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
        compute_llama_abi_fingerprint(&llama_root)
    } else {
        0
    };
    println!("cargo:rustc-env=SKIPPY_EXPECTED_ABI_FINGERPRINT={fp}");
}

fn compute_llama_abi_fingerprint(llama_root: &std::path::Path) -> u64 {
    let mut manifest = String::new();
    for rel in LLAMA_SKIPPY_ABI_HEADERS {
        let path = llama_root.join(rel);
        if path.exists() {
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            manifest.push_str(rel);
            manifest.push(':');
            for byte in sha256(&bytes) {
                manifest.push_str(&format!("{byte:02x}"));
            }
            manifest.push('\n');
        }
    }
    let digest = sha256(manifest.as_bytes());
    let fp = u64::from_be_bytes(digest[..8].try_into().expect("8-byte prefix"));
    if fp == 0 { 1 } else { fp }
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Deterministic bindgen regeneration for the committed bindings in
// `src/bindings/`. Modes come from `SKIPPY_FFI_BINDGEN`:
//
// - unset: emit rerun inputs only; compile the committed bindings as-is.
// - `regen`: regenerate the committed bindings in place (write-if-changed).
// - `check`: regenerate to memory and fail the build on any diff against the
//   committed files. CI uses this to prove bindings match the pinned
//   headers. With `SKIPPY_FFI_BINDGEN_SELFTEST=1`, also runs a mutation
//   probe proving that changing a consumed native struct's layout changes
//   the generated bindings (the pre-runtime regression gate).
// ---------------------------------------------------------------------------

fn bindings_main() {
    println!("cargo:rerun-if-env-changed=SKIPPY_FFI_BINDGEN");
    println!("cargo:rerun-if-env-changed=SKIPPY_FFI_BINDGEN_SELFTEST");
    println!("cargo:rerun-if-env-changed=LLAMA_WORKDIR");

    let manifest_dir = std::path::PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"),
    );
    let workspace_root = manifest_dir.join("../..");
    let wrapper_dir = manifest_dir.join("bindgen/wrapper");
    let bindings_dir = manifest_dir.join("src/bindings");
    // LLAMA_WORKDIR selects the header tree bindgen consumes; it must be
    // resolved before any rerun input that points into that tree is emitted,
    // so the tracked marker always matches the tree being checked.
    let llama_root = std::env::var("LLAMA_WORKDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join(".deps/llama.cpp"));

    // Crate-local inputs: every path below ships inside the published crate
    // (or a source checkout), so watching them never marks the build dirty.
    // Check mode reads the committed bindings; a hand edit must rerun the
    // script or a warm target directory false-passes the freshness gate.
    for input in [
        wrapper_dir.join("skippy_abi.h"),
        wrapper_dir.join("llama_upstream.h"),
        wrapper_dir.join("mtmd_abi.h"),
        manifest_dir.join("bindgen/generator.rs"),
        bindings_dir.join("skippy.rs"),
        bindings_dir.join("llama.rs"),
        bindings_dir.join("mtmd.rs"),
    ] {
        println!("cargo:rerun-if-changed={}", input.display());
    }

    let mode = std::env::var("SKIPPY_FFI_BINDGEN").unwrap_or_default();
    if mode != "regen" && mode != "check" {
        // Default mode compiles the committed bindings and never reads the
        // repository pin, patch queue, or prepared checkout. Registering those
        // paths here would mark every build of a published crate dirty, so
        // they are watched only in regen/check mode.
        return;
    }

    // Repository and checkout inputs, meaningful only when regenerating or
    // checking. A patch-queue edit, an upstream pin move, or a header edit in
    // the prepared checkout must rerun this script so regen refreshes the
    // committed bindings deterministically and check re-compares them.
    for input in [
        workspace_root.join("llama_cpp/upstream.txt"),
        workspace_root.join("llama_cpp/patches/model_support/series"),
        workspace_root.join("llama_cpp/patches/generated/series"),
    ] {
        println!("cargo:rerun-if-changed={}", input.display());
    }
    let patch_dir = workspace_root.join("llama_cpp/patches");
    if let Ok(entries) = std::fs::read_dir(&patch_dir) {
        let mut patches: Vec<_> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "patch"))
            .collect();
        patches.sort();
        for patch in patches {
            println!("cargo:rerun-if-changed={}", patch.display());
        }
    }
    // The patched-sha marker is written by prepare-llama.sh after the queue
    // is applied; it is the identity of the header tree bindgen consumes.
    let patched_sha = llama_root.join(".skippy-patched-sha");
    println!("cargo:rerun-if-changed={}", patched_sha.display());
    // The marker does not change when a header inside the tree is edited, so
    // watch the consumed header files themselves as well.
    for header_dir in [
        llama_root.join("include"),
        llama_root.join("ggml/include"),
        llama_root.join("tools/mtmd"),
    ] {
        for header in sorted_headers_under(&header_dir) {
            println!("cargo:rerun-if-changed={}", header.display());
        }
    }
    println!(
        "cargo:rerun-if-changed={}",
        llama_root.join("common/stage-chat.h").display()
    );

    let llama_root = std::env::var("LLAMA_WORKDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| workspace_root.join(".deps/llama.cpp"));
    for required in [
        llama_root.join("include/llama-stage.h"),
        llama_root.join("common/stage-chat.h"),
    ] {
        if !required.exists() {
            panic!(
                "SKIPPY_FFI_BINDGEN={mode} requires the prepared llama.cpp checkout; \
                 run `scripts/prepare-llama.sh pinned` from the workspace root \
                 (missing {})",
                required.display()
            );
        }
    }

    let generated = generator::BindingGenerator::new(&llama_root)
        .generate()
        .unwrap_or_else(|error| panic!("{error}"));

    let committed = [
        (bindings_dir.join("skippy.rs"), generated.skippy),
        (bindings_dir.join("llama.rs"), generated.llama),
        (bindings_dir.join("mtmd.rs"), generated.mtmd),
    ];

    match mode.as_str() {
        "regen" => {
            for (path, content) in &committed {
                if generator::write_if_changed(path, content)
                    .unwrap_or_else(|error| panic!("{error}"))
                {
                    println!(
                        "cargo:warning=regenerated {}; rerun the build so the \
                         updated bindings are compiled",
                        path.display()
                    );
                }
            }
        }
        "check" => {
            let mut stale = Vec::new();
            for (path, content) in &committed {
                let current = std::fs::read_to_string(path).unwrap_or_default();
                if current != *content {
                    stale.push(path.file_name().unwrap().to_string_lossy().into_owned());
                }
            }
            if !stale.is_empty() {
                let evidence = workspace_root.join("target/ci-evidence/ffi-bindgen");
                std::fs::create_dir_all(&evidence)
                    .unwrap_or_else(|error| panic!("cannot retain binding diagnostics: {error}"));
                for (path, content) in &committed {
                    std::fs::write(evidence.join(path.file_name().unwrap()), content)
                        .unwrap_or_else(|error| {
                            panic!("cannot retain binding diagnostics: {error}")
                        });
                }
                panic!(
                    "skippy-ffi bindings are stale: {} no longer matches the pinned \
                     native headers (llama.cpp pin {}, patched tree {}). Regenerate \
                     with `SKIPPY_FFI_BINDGEN=regen cargo check -p skippy-ffi` after \
                     `scripts/prepare-llama.sh pinned`, review the diff, and commit \
                     the refreshed bindings together with the header change. Never \
                     hand-edit src/bindings/*.rs.",
                    stale.join(", "),
                    std::fs::read_to_string(workspace_root.join("llama_cpp/upstream.txt"))
                        .map(|pin| pin.trim().to_string())
                        .unwrap_or_else(|_| "unknown".to_string()),
                    std::fs::read_to_string(&patched_sha)
                        .map(|sha| sha.trim().to_string())
                        .unwrap_or_else(|_| "unknown".to_string()),
                );
            }
            if std::env::var("SKIPPY_FFI_BINDGEN_SELFTEST").ok().as_deref() == Some("1") {
                bindings_mutation_probe(&llama_root, &committed);
            }
            println!("cargo:warning=skippy-ffi bindings match the pinned native headers");
        }
        _ => {}
    }
}

/// Recursively collects header files under `dir`, sorted for stable output.
fn sorted_headers_under(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    fn collect(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.filter_map(|entry| entry.ok()) {
            let path = entry.path();
            if entry.file_type().map(|ty| ty.is_dir()).unwrap_or(false) {
                collect(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "h") {
                out.push(path);
            }
        }
    }
    let mut headers = Vec::new();
    collect(dir, &mut headers);
    headers.sort();
    headers
}

/// Regression probe: mutating one consumed native struct's field type must
/// change the generated bindings. This is the property that makes the check
/// mode above a real pre-runtime layout gate rather than a formatting diff.
///
/// The probe copies the consumed header tree into a temporary overlay,
/// narrows one field of `llama_kv_page_desc` (a struct that crosses the FFI
/// boundary on every KV-page export/import), and regenerates from the
/// overlay. The real checkout is never modified.
fn bindings_mutation_probe(
    llama_root: &std::path::Path,
    committed: &[(std::path::PathBuf, String)],
) {
    let committed_skippy = &committed[0].1;
    let committed_llama = &committed[1].1;
    let overlay =
        std::env::temp_dir().join(format!("skippy-ffi-bindgen-probe-{}", std::process::id()));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        copy_dir(&llama_root.join("include"), &overlay.join("include"))
            .unwrap_or_else(|error| panic!("mutation probe cannot stage overlay: {error}"));
        copy_dir(
            &llama_root.join("ggml/include"),
            &overlay.join("ggml/include"),
        )
        .unwrap_or_else(|error| panic!("mutation probe cannot stage overlay: {error}"));
        copy_dir(&llama_root.join("tools/mtmd"), &overlay.join("tools/mtmd"))
            .unwrap_or_else(|error| panic!("mutation probe cannot stage overlay: {error}"));
        std::fs::create_dir_all(overlay.join("common"))
            .and_then(|_| {
                std::fs::copy(
                    llama_root.join("common/stage-chat.h"),
                    overlay.join("common/stage-chat.h"),
                )
            })
            .unwrap_or_else(|error| panic!("mutation probe cannot stage overlay: {error}"));

        // Narrow `token_start` from uint64_t to uint32_t: every field after
        // it in `llama_kv_page_desc` shifts, so the generated layout must
        // change. If this anchor drifts, retarget the probe at a field
        // skippy-ffi actually consumes.
        let state_header = overlay.join("include/llama-state.h");
        let original = std::fs::read_to_string(&state_header).unwrap_or_else(|error| {
            panic!(
                "mutation probe cannot read {}: {error}",
                state_header.display()
            )
        });
        let needle = "uint64_t token_start;";
        if !original.contains(needle) {
            panic!(
                "mutation probe lost its anchor: `{needle}` not found in {}; \
                 update the probe to a field skippy-ffi actually consumes",
                state_header.display()
            );
        }
        std::fs::write(
            &state_header,
            original.replacen(needle, "uint32_t token_start;", 1),
        )
        .unwrap_or_else(|error| panic!("mutation probe cannot mutate overlay: {error}"));

        let probe = generator::BindingGenerator::new(&overlay)
            .generate()
            .unwrap_or_else(|error| panic!("mutation probe generation failed: {error}"));
        assert_ne!(
            probe.llama, *committed_llama,
            "mutation probe: narrowing a consumed native struct field did not \
             change the generated llama bindings; check mode is no longer sensitive \
             to layout drift"
        );
        assert_ne!(
            probe.skippy, *committed_skippy,
            "mutation probe: narrowing a consumed native struct field did not \
             change the generated stage/state bindings; check mode is no longer \
             sensitive to layout drift"
        );

        // Prove the probe setup is sound: the untouched checkout regenerates
        // the committed bindings byte-for-byte.
        let restored = generator::BindingGenerator::new(llama_root)
            .generate()
            .unwrap_or_else(|error| panic!("mutation probe restore check failed: {error}"));
        assert_eq!(
            restored.llama, *committed_llama,
            "the llama.cpp checkout does not regenerate the committed bindings; \
             run check mode without the selftest to see the real diff first"
        );
        assert_eq!(
            restored.skippy, *committed_skippy,
            "the llama.cpp checkout does not regenerate the committed stage bindings; \
             run check mode without the selftest to see the real diff first"
        );
    }));
    let _ = std::fs::remove_dir_all(&overlay);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}
