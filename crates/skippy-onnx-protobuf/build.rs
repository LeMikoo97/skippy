use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=protos/onnx.proto");
    protobuf_codegen::Codegen::new()
        .pure()
        .include("protos")
        .input("protos/onnx.proto")
        .cargo_out_dir("proto")
        .run_from_script();

    let generated = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("proto/onnx.rs");
    let source = fs::read_to_string(&generated).expect("read generated ONNX protobufs");
    let source = source
        .lines()
        .filter(|line| {
            let line = line.trim_start();
            !line.starts_with("#![") && !line.starts_with("//!")
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(generated, source).expect("write ONNX protobuf module");
}
