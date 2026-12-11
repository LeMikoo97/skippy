//! Builds skippy_api (core + llama backend) with CMake, compiles the cxx
//! facade against it, and tells Cargo what to link.
//!
//! Inputs, all optional:
//!   SKIPPY_API_DIR            skippy_api checkout; default ../../skippy_api
//!   SKIPPY_LLAMA_SOURCE_DIR   llama.cpp checkout; default: the nearest .deps/llama.cpp
//!                             in a directory above this crate (normally the repository root)
//!   SKIPPY_WHISPER_SOURCE_DIR whisper.cpp checkout speech recognition is built from;
//!                             default: the checkout beside that llama.cpp one
//!                             (.deps/whisper.cpp). OFF builds without it, and every
//!                             ASR call reports Unsupported
//!   SKIPPY_CMAKE_PROFILE      CMake build type; default Release
//!
//! Link modes, selected by Cargo feature:
//!   default               CMake builds skippy_core, skippy_llama and llama.cpp itself;
//!                         the rlib carries that whole static closure.
//!   shared-stage-closure  CMake compiles skippy_core + skippy_llama against the prepared
//!                         llama.cpp headers only and this script links just those two
//!                         archives. The llama.cpp archives come from the one closure
//!                         `skippy-ffi` links (skippy-ffi/build/native_link.rs), so a
//!                         process hosting both crates registers each ggml backend once.
//!   dynamic-loader        The same compile, but nothing of llama.cpp is linked:
//!                         cpp/dynamic_stubs.cpp defines every entry point skippy_llama
//!                         calls behind a function pointer that
//!                         `skippy_sys_bind_dynamic_symbols` fills from the runtime
//!                         skippy-ffi loads. Takes precedence over
//!                         `shared-stage-closure` when Cargo unifies both. Without a
//!                         prepared llama.cpp checkout (a `git archive` tree) it builds
//!                         skippy_core alone and the bridge answers every workload with a
//!                         typed failure (SKIPPY_SYS_CORE_ONLY) instead of failing the build.
//!
//! whisper.cpp travels with llama.cpp in every mode: built and linked beside it in the
//! default one, left to skippy-ffi's closure in `shared-stage-closure`, and bound with the
//! rest of the runtime in `dynamic-loader`, where the whisper entry points are optional:
//! a runtime built without speech recognition binds none of them, `asr_supported()`
//! stays false, and no ASR call reaches an unbound stub.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Which llama.cpp archives the rlib carries; see the crate doc.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LinkMode {
    /// skippy_core + skippy_llama + a llama.cpp built in this CMake tree.
    Standalone,
    /// skippy_core + skippy_llama; llama.cpp comes from skippy-ffi's closure.
    SharedStageClosure,
    /// skippy_core + skippy_llama with skippy_llama's llama.cpp entry points bound
    /// at runtime; nothing of llama.cpp is linked.
    DynamicLoader,
}

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));

    let skippy_api = dir_from_env("SKIPPY_API_DIR", || manifest.join("../../skippy_api"));
    let profile = env::var("SKIPPY_CMAKE_PROFILE").unwrap_or_else(|_| "Release".into());
    let mode = if env::var_os("CARGO_FEATURE_DYNAMIC_LOADER").is_some() {
        LinkMode::DynamicLoader
    } else if env::var_os("CARGO_FEATURE_SHARED_STAGE_CLOSURE").is_some() {
        LinkMode::SharedStageClosure
    } else {
        LinkMode::Standalone
    };
    // `None` only under `dynamic-loader`: the core-only bridge, see the crate doc.
    let llama = locate_llama(&manifest, mode);
    let whisper = locate_whisper(llama.as_deref(), &manifest);

    for name in ["SKIPPY_API_DIR", "SKIPPY_LLAMA_SOURCE_DIR", "SKIPPY_WHISPER_SOURCE_DIR", "SKIPPY_CMAKE_PROFILE"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    for path in [
        manifest.join("cpp/bridge.h"),
        manifest.join("cpp/bridge.cpp"),
        manifest.join("cpp/events_bridge.cpp"),
        manifest.join("cpp/receipts_bridge.cpp"),
        manifest.join("cpp/dynamic_stubs.cpp"),
        manifest.join("src/lib.rs"),
        manifest.join("src/events.rs"),
        manifest.join("src/receipts.rs"),
        skippy_api.join("CMakeLists.txt"),
        skippy_api.join("include"),
        skippy_api.join("src"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    if let Some(llama) = &llama {
        // The selected native checkout is part of this compile closure. Track it
        // recursively, including prepared pin/patch stamps and caller-provided
        // source overrides, so a new queue cannot reuse an archive compiled
        // against the previous native inputs.
        for path in [llama.clone(), llama.join(".skippy-patched-sha")] {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    if let Some(whisper) = &whisper {
        // The same closure membership: the default mode compiles whisper.cpp from
        // it, the others its header. A path that does not exist is not tracked:
        // Cargo would re-run this script on every build of a tree without it.
        println!("cargo:rerun-if-changed={}", whisper.display());
    }

    let mut cmake = cmake::Config::new(&skippy_api);
    cmake
        .profile(&profile)
        .define("SKIPPY_API_BUILD_TESTS", "OFF")
        .define("SKIPPY_API_BUILD_BENCHMARKS", "OFF")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        // Native dependencies travel inside the rlib. Link arguments and rpaths
        // from this build script do not propagate to a downstream executable.
        .define("BUILD_SHARED_LIBS", "OFF");
    let build_target = match (&llama, mode) {
        (Some(llama), LinkMode::Standalone) => {
            cmake
                .define("SKIPPY_BUILD_LLAMA", "ON")
                .define("SKIPPY_LLAMA_SOURCE_DIR", llama)
                .define("SKIPPY_USE_EXTERNAL_JINJA", "ON")
                .define("GGML_BACKEND_DL", "OFF")
                .define("LLAMA_BUILD_COMMON", "ON")
                .define("LLAMA_BUILD_TOOLS", "OFF")
                .define("LLAMA_OPENSSL", "OFF")
                .define("LLAMA_LLGUIDANCE", "OFF")
                .define("LLAMA_CURL", "OFF")
                .define("GGML_CPU_KLEIDIAI", "OFF");
            "skippy_llama"
        }
        (Some(llama), _) => {
            cmake
                .define("SKIPPY_BUILD_LLAMA", "ON")
                .define("SKIPPY_PREBUILT_LLAMA", "ON")
                .define("SKIPPY_LLAMA_SOURCE_DIR", llama);
            if mode == LinkMode::SharedStageClosure {
                cmake.define("SKIPPY_USE_EXTERNAL_JINJA", "ON");
            }
            "skippy_llama"
        }
        (None, LinkMode::DynamicLoader) => {
            cmake.define("SKIPPY_BUILD_LLAMA", "OFF");
            "skippy_core"
        }
        (None, _) => unreachable!("a missing llama.cpp checkout fails before CMake"),
    };
    if llama.is_some() {
        // Passed in every mode that builds skippy_llama, so CMake and the bridge
        // below agree on whether whisper.cpp is in the build; OFF is CMake's own
        // spelling for a build without it.
        let whisper = whisper.as_deref().unwrap_or(Path::new("OFF"));
        cmake.define("SKIPPY_WHISPER_SOURCE_DIR", whisper);
    }
    let build_root = cmake.build_target(build_target).build().join("build");

    let libraries = find_libraries(&build_root, &llama, &whisper, mode);
    if llama.is_some() {
        link(&libraries, "skippy_llama");
    }
    link(&libraries, "skippy_core");
    if mode == LinkMode::Standalone {
        // skippy_llama's dependencies in the order a single-pass linker needs:
        // each archive follows the one that references it.
        if whisper.is_some() {
            link(&libraries, "whisper");
        }
        link(&libraries, "llama-common");
        link(&libraries, "llama-common-base");
        link(&libraries, "llama");
        libraries.keys().filter(|name| name.starts_with("ggml")).for_each(|name| link(&libraries, name));
        link_system_dependencies(&build_root, &libraries);
    } else {
        // The Metal frameworks, OpenMP and every other llama.cpp system
        // dependency stay with the closure that links llama.cpp: skippy-ffi's.
        link_accelerate();
    }

    let mut bridge = cxx_build::bridge("src/lib.rs");
    bridge
        .file("cpp/bridge.cpp")
        .file("cpp/events_bridge.cpp")
        .file("cpp/receipts_bridge.cpp")
        .include(skippy_api.join("include"))
        .std("c++2b")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Wpedantic")
        .flag_if_supported("-Werror");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // windows.h, reached through llama.cpp's and whisper.cpp's headers,
        // defines min/max macros. The same definition skippy_api/CMakeLists.txt
        // gives skippy_llama, so no source carries a #define of its own.
        bridge.define("NOMINMAX", None);
    }
    if let Some(llama) = &llama {
        bridge.include(llama.join("include")).include(llama.join("ggml/include")).include(llama.join("common"));
    }
    match (&llama, mode) {
        (Some(llama), LinkMode::DynamicLoader) => {
            bridge
                .file("cpp/dynamic_stubs.cpp")
                .define("SKIPPY_SYS_DYNAMIC_LOADER", "1")
                .include(llama.join("tools"))
                .include(llama.join("tools/laya"));
            if let Some(whisper) = &whisper {
                // The whisper stubs are declared by the same header
                // libskippy_llama.a was compiled with, like the rest of the table.
                bridge.include(whisper.join("include")).define("SKIPPY_HAS_WHISPER", "1");
            }
        }
        (None, LinkMode::DynamicLoader) => {
            bridge.define("SKIPPY_SYS_CORE_ONLY", "1");
        }
        _ => {}
    }
    bridge.compile("skippy_sys_bridge");
}

fn dir_from_env(name: &str, default: impl FnOnce() -> PathBuf) -> PathBuf {
    let path = env::var_os(name).map_or_else(default, PathBuf::from);
    readable_directory(name, path)
}

fn readable_directory(name: &str, path: PathBuf) -> PathBuf {
    path.canonicalize()
        .unwrap_or_else(|error| panic!("{name}: {} is not a readable directory: {error}", path.display()))
}

/// The prepared llama.cpp checkout to compile against: `SKIPPY_LLAMA_SOURCE_DIR`
/// when set, else the nearest `.deps/llama.cpp` above this crate. Only
/// `dynamic-loader` tolerates finding none.
fn locate_llama(manifest: &Path, mode: LinkMode) -> Option<PathBuf> {
    let has_headers = |path: &Path| path.join("include/llama.h").is_file();
    if let Some(path) = env::var_os("SKIPPY_LLAMA_SOURCE_DIR") {
        let path = PathBuf::from(path);
        assert!(has_headers(&path), "SKIPPY_LLAMA_SOURCE_DIR: {} has no include/llama.h", path.display());
        return Some(readable_directory("SKIPPY_LLAMA_SOURCE_DIR", path));
    }
    let found =
        manifest.ancestors().map(|ancestor| ancestor.join(".deps/llama.cpp")).find(|candidate| has_headers(candidate));
    if found.is_none() && mode != LinkMode::DynamicLoader {
        panic!(
            "no .deps/llama.cpp above {} carries include/llama.h; run `just llama-prepare` or set SKIPPY_LLAMA_SOURCE_DIR",
            manifest.display()
        );
    }
    found.map(|path| readable_directory("SKIPPY_LLAMA_SOURCE_DIR", path))
}

/// The whisper.cpp checkout speech recognition is built from, or `None` for a
/// build without it: `SKIPPY_WHISPER_SOURCE_DIR` when set (OFF disables), else
/// the checkout `scripts/prepare-whisper.sh` keeps beside llama.cpp's, then the
/// nearest `.deps/whisper.cpp` above this crate. `llama` is the checkout
/// `locate_llama` settled on.
fn locate_whisper(llama: Option<&Path>, manifest: &Path) -> Option<PathBuf> {
    let has_header = |path: &Path| path.join("include/whisper.h").is_file();
    if let Some(path) = env::var_os("SKIPPY_WHISPER_SOURCE_DIR").filter(|value| !value.is_empty()) {
        if path == "OFF" {
            return None;
        }
        let path = PathBuf::from(path);
        assert!(has_header(&path), "SKIPPY_WHISPER_SOURCE_DIR: {} has no include/whisper.h", path.display());
        return Some(readable_directory("SKIPPY_WHISPER_SOURCE_DIR", path));
    }
    let beside_llama = llama.and_then(Path::parent).map(|deps| deps.join("whisper.cpp"));
    beside_llama
        .into_iter()
        .chain(manifest.ancestors().map(|ancestor| ancestor.join(".deps/whisper.cpp")))
        .find(|candidate| has_header(candidate))
        .map(|path| readable_directory("SKIPPY_WHISPER_SOURCE_DIR", path))
}

/// skippy_core's src/platform/apple_logit_tile.cpp calls vDSP and vvexpf on
/// every macOS build, so Accelerate is linked whatever GGML_ACCELERATE says.
fn link_accelerate() {
    if env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS") == "macos" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}

fn link_system_dependencies(build_root: &Path, libraries: &BTreeMap<String, Library>) {
    let target = env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS");
    if target == "macos" {
        link_accelerate();
        if libraries.contains_key("ggml-metal") {
            for framework in ["Foundation", "Metal", "MetalKit"] {
                println!("cargo:rustc-link-lib=framework={framework}");
            }
        }
    }
    // CMake discovers the host OpenMP runtime; retain that exact link closure
    // instead of assuming libgomp on every platform/compiler.
    let cache = fs::read_to_string(build_root.join("CMakeCache.txt")).expect("CMake cache");
    if let Some(names) = cache
        .lines()
        .find_map(|line| line.strip_prefix("OpenMP_CXX_LIB_NAMES:STRING="))
        .filter(|names| !names.ends_with("NOTFOUND"))
    {
        for name in names.split(';').filter(|name| !name.is_empty()) {
            let prefix = format!("OpenMP_{name}_LIBRARY:FILEPATH=");
            if let Some(path) = cache.lines().find_map(|line| line.strip_prefix(&prefix)) {
                let dir = Path::new(path).parent().expect("OpenMP library directory");
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
            println!("cargo:rustc-link-lib={name}");
        }
    }
}

struct Library {
    dir: PathBuf,
}

/// Static archives under `root`, checked against the link mode. Ignore stale
/// shared outputs from a previous configuration: discovering those would
/// silently restore the loader defect. A prebuilt build must produce no
/// llama.cpp archive at all, or the process would carry the closure twice.
/// whisper.cpp is part of that closure: skippy-ffi links it there, so a
/// prebuilt build produces none either, and the default mode produces one
/// exactly when a whisper.cpp checkout was given.
fn find_libraries(
    root: &Path,
    llama: &Option<PathBuf>,
    whisper: &Option<PathBuf>,
    mode: LinkMode,
) -> BTreeMap<String, Library> {
    let mut found = BTreeMap::new();
    collect_libraries(root, &mut found);
    let mut required: Vec<&str> = vec!["skippy_core"];
    if llama.is_some() {
        required.push("skippy_llama");
    }
    if mode == LinkMode::Standalone {
        required.push("llama");
        if whisper.is_some() {
            required.push("whisper");
        }
    }
    for name in &required {
        assert!(found.contains_key(*name), "CMake build under {} produced no {name} library", root.display());
    }
    if mode != LinkMode::Standalone || whisper.is_none() {
        let native_archives: Vec<&String> = found
            .keys()
            .filter(|name| matches!(name.as_str(), "llama" | "whisper") || name.starts_with("ggml"))
            .collect();
        assert!(
            native_archives.is_empty(),
            "a build under {} that must not carry llama.cpp or whisper.cpp produced {:?}",
            root.display(),
            native_archives
        );
    }
    found
}

fn collect_libraries(dir: &Path, found: &mut BTreeMap<String, Library>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_libraries(&path, found);
            continue;
        }
        let Some(name) = library_name(&path) else { continue };
        found.insert(name, Library { dir: dir.to_path_buf() });
    }
}

fn library_name(path: &Path) -> Option<String> {
    let file = path.file_name()?.to_str()?;
    let stem = file.strip_prefix("lib")?;
    if let Some(name) = stem.strip_suffix(".a") {
        return Some(name.to_owned());
    }
    None
}

fn link(libraries: &BTreeMap<String, Library>, name: &str) {
    let library = libraries.get(name).unwrap_or_else(|| panic!("library {name} not produced by the CMake build"));
    println!("cargo:rustc-link-search=native={}", library.dir.display());
    println!("cargo:rustc-link-lib=static={name}");
}
