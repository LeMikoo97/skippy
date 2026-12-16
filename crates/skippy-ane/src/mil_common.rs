//! Shared MIL package construction, weight encoding, GGUF helpers, and Core ML
//! ANE placement checks shared across `skippy-ane` workloads.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use half::f16;
use mil_spec::{BlobWriter, Block, DType, Feature};
use runtimed_gguf::{GgufFile, MetaValue};

pub(crate) use crate::sha256_file;

pub(crate) const WEIGHT_BLOB_PATH: &str = "@model_path/weights/weight.bin";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacementReport {
    pub neural_operations: usize,
    pub neural_operations_on_ane: usize,
}

#[cfg(target_os = "macos")]
pub(crate) fn inspect_ane_placement(compiled: &Path, label: &str) -> Result<PlacementReport> {
    inspect_function_ane_placement(compiled, None, label)
}

#[cfg(target_os = "macos")]
pub(crate) fn inspect_function_ane_placement(
    compiled: &Path,
    function_name: Option<&str>,
    label: &str,
) -> Result<PlacementReport> {
    use std::sync::mpsc;

    use anyhow::anyhow;
    use block2::RcBlock;
    use objc2_core_ml::{MLComputePlan, MLComputeUnits, MLModelConfiguration};
    use objc2_foundation::{NSError, NSString, NSURL};

    let path = compiled
        .to_str()
        .context("compiled model path is not UTF-8")?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(path));
    let configuration = unsafe { MLModelConfiguration::new() };
    unsafe { configuration.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine) };
    if let Some(name) = function_name {
        unsafe { configuration.setFunctionName(Some(&NSString::from_str(name))) };
    }
    let (tx, rx) = mpsc::channel();
    let owned_label = label.to_string();
    let target_function = function_name.unwrap_or("main").to_string();
    let callback = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
        let result = unsafe { plan.as_ref() }
            .ok_or_else(|| anyhow!("Core ML compute plan failed: {}", format_ns_error(error)))
            .and_then(|plan| count_placement(plan, &target_function, &owned_label));
        let _ = tx.send(result);
    });
    unsafe {
        MLComputePlan::loadContentsOfURL_configuration_completionHandler(
            &url,
            &configuration,
            &callback,
        );
    }
    let result = rx.recv().context("Core ML compute plan did not return")??;
    if result.neural_operations == 0 || result.neural_operations != result.neural_operations_on_ane
    {
        bail!(
            "Core ML placed only {}/{} costly {label} operations on ANE",
            result.neural_operations_on_ane,
            result.neural_operations
        );
    }
    Ok(result)
}

#[cfg(target_os = "macos")]
fn count_placement(
    plan: &objc2_core_ml::MLComputePlan,
    function_name: &str,
    label: &str,
) -> Result<PlacementReport> {
    use objc2::ClassType;
    use objc2_core_ml::MLNeuralEngineComputeDevice;
    use objc2_foundation::{NSObjectProtocol, NSString};

    let structure = unsafe { plan.modelStructure() };
    let program =
        unsafe { structure.program() }.with_context(|| format!("{label} is not an ML Program"))?;
    let functions = unsafe { program.functions() };
    let func = functions
        .objectForKey(&NSString::from_str(function_name))
        .with_context(|| format!("{label} ML Program has no {function_name} function"))?;
    let block = unsafe { func.block() };
    let operations = unsafe { block.operations() };
    let mut result = PlacementReport {
        neural_operations: 0,
        neural_operations_on_ane: 0,
    };
    for index in 0..operations.len() {
        let operation = operations.objectAtIndex(index);
        let name = unsafe { operation.operatorName() }.to_string();
        if !requires_neural_engine(&name) {
            continue;
        }
        result.neural_operations += 1;
        let usage = unsafe { plan.computeDeviceUsageForMLProgramOperation(&operation) }
            .with_context(|| format!("Core ML omitted {name} placement"))?;
        let preferred = unsafe { usage.preferredComputeDevice() };
        if preferred.isKindOfClass(MLNeuralEngineComputeDevice::class()) {
            result.neural_operations_on_ane += 1;
        }
    }
    Ok(result)
}

pub(crate) fn requires_neural_engine(name: &str) -> bool {
    let operator = name.rsplit('.').next().unwrap_or(name);
    ["conv", "matmul", "softmax"].contains(&operator)
}

#[cfg(target_os = "macos")]
pub(crate) fn compile_package(path: &Path) -> Result<PathBuf> {
    use std::sync::mpsc;

    use anyhow::anyhow;
    use block2::RcBlock;
    use objc2_core_ml::MLModel;
    use objc2_foundation::{NSError, NSString, NSURL};

    let source = path.to_str().context("ANE package path is not UTF-8")?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(source));
    let (tx, rx) = mpsc::channel::<Result<PathBuf>>();
    let callback = RcBlock::new(move |compiled: *mut NSURL, error: *mut NSError| {
        let result = unsafe { compiled.as_ref() }
            .and_then(NSURL::path)
            .map(|path| PathBuf::from(path.to_string()))
            .ok_or_else(|| anyhow!("Core ML compilation failed: {}", format_ns_error(error)));
        let _ = tx.send(result);
    });
    unsafe { MLModel::compileModelAtURL_completionHandler(&url, &callback) };
    rx.recv()
        .context("Core ML compiler did not return a result")?
}

#[cfg(target_os = "macos")]
fn format_ns_error(error: *mut objc2_foundation::NSError) -> String {
    match unsafe { error.as_ref() } {
        Some(err) => err.localizedDescription().to_string(),
        None => "unknown error".to_string(),
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn compile_package(_path: &Path) -> Result<PathBuf> {
    bail!("Core ML compilation requires macOS");
}

pub(crate) fn output_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub(crate) fn validate_output_destinations(paths: &[&Path]) -> Result<()> {
    let mut destinations = HashSet::new();
    for path in paths {
        let parent = output_parent(path);
        let canonical_parent = std::fs::canonicalize(parent)
            .with_context(|| format!("output directory does not exist: {}", parent.display()))?;
        if !canonical_parent.is_dir() {
            bail!("output parent is not a directory: {}", parent.display());
        }
        let name = path
            .file_name()
            .with_context(|| format!("output path has no file name: {}", path.display()))?;
        if !destinations.insert(canonical_parent.join(name)) {
            bail!(
                "output destinations refer to the same path: {}",
                path.display()
            );
        }
        match std::fs::symlink_metadata(path) {
            Ok(_) => bail!("output already exists: {}", path.display()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).with_context(|| format!("inspect {}", path.display())),
        }
    }
    Ok(())
}

pub(crate) fn install_artifacts(artifacts: &[(&Path, &Path)]) -> Result<()> {
    let mut installed = Vec::new();
    for &(source, destination) in artifacts {
        if let Err(error) = install_artifact(source, destination) {
            let mut cleanup_errors = Vec::new();
            for path in installed.into_iter().rev() {
                if let Err(cleanup_error) = remove_installed_output(path) {
                    cleanup_errors.push(cleanup_error.to_string());
                }
            }
            if !cleanup_errors.is_empty() {
                return Err(error.context(format!("cleanup failed: {}", cleanup_errors.join("; "))));
            }
            return Err(error);
        }
        installed.push(destination);
    }
    Ok(())
}

fn install_artifact(source: &Path, destination: &Path) -> Result<()> {
    match std::fs::symlink_metadata(destination) {
        Ok(_) => bail!("output already exists: {}", destination.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| format!("inspect {}", destination.display()));
        }
    }
    std::fs::rename(source, destination)
        .with_context(|| format!("install {}", destination.display()))
}

fn remove_installed_output(path: &Path) -> Result<()> {
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspect installed output {}", path.display()))?;
    if metadata.is_dir() {
        std::fs::remove_dir_all(path)
            .with_context(|| format!("remove incomplete output {}", path.display()))
    } else {
        std::fs::remove_file(path)
            .with_context(|| format!("remove incomplete output {}", path.display()))
    }
}

pub(crate) fn rms_norm(
    b: &mut Block,
    x: &str,
    weight: &str,
    shape: &[i64],
    axis: i32,
    name: &str,
    epsilon_value: f32,
) -> String {
    let mut reduced = shape.to_vec();
    reduced[axis as usize] = 1;
    let absolute = b.abs(x, shape, &format!("{name}_abs"));
    let maximum = b.reduce_max(&absolute, &[axis], true, &reduced, &format!("{name}_max"));
    let inverse = b.inverse(&maximum, 1e-4, &reduced, &format!("{name}_inverse"));
    let scaled = b.mul(x, &inverse, shape, &format!("{name}_scaled"));
    let square = b.mul(&scaled, &scaled, shape, &format!("{name}_square"));
    let mean = b.reduce_mean(&square, &[axis], true, &reduced, &format!("{name}_mean"));
    let epsilon = b.konst_f16(&format!("{name}_epsilon"), epsilon_value);
    let scaled_inverse = b.mul(
        &inverse,
        &epsilon,
        &reduced,
        &format!("{name}_scaled_inverse"),
    );
    let epsilon = b.mul(
        &inverse,
        &scaled_inverse,
        &reduced,
        &format!("{name}_scaled_epsilon"),
    );
    let denominator = b.add(&mean, &epsilon, &reduced, &format!("{name}_denominator"));
    let reciprocal = b.rsqrt(&denominator, 1e-7, &reduced, &format!("{name}_reciprocal"));
    let normalized = b.mul(&scaled, &reciprocal, shape, &format!("{name}_normalized"));
    b.mul(&normalized, weight, shape, name)
}

pub(crate) fn conv1x1(
    b: &mut Block,
    x: &str,
    weight: &str,
    output: i64,
    rows: i64,
    name: &str,
) -> String {
    b.conv(
        x,
        weight,
        None,
        &[1, 1],
        "valid",
        &[0, 0, 0, 0],
        &[1, 1],
        1,
        &[1, output, 1, rows],
        name,
    )
}

pub(crate) fn heads(
    b: &mut Block,
    x: &str,
    count: i64,
    head_width: i64,
    rows: i64,
    name: &str,
) -> String {
    let reshaped = b.reshape(x, &[count, head_width, rows], &format!("{name}_reshape"));
    b.transpose(&reshaped, &[0, 2, 1], &[count, rows, head_width], name)
}

pub(crate) struct RopeShape {
    pub heads: i64,
    pub head_width: i64,
    pub rotary_width: i64,
    pub rows: i64,
}

pub(crate) fn rope(
    b: &mut Block,
    x: &str,
    cos: &str,
    sin: &str,
    shape: RopeShape,
    name: &str,
) -> String {
    let RopeShape {
        heads,
        head_width,
        rotary_width,
        rows,
    } = shape;
    let half = rotary_width / 2;
    let rotary = if rotary_width == head_width {
        x.to_string()
    } else {
        b.slice(
            x,
            &[0, 0, 0],
            &[heads as i32, rows as i32, rotary_width as i32],
            &[heads, rows, rotary_width],
            &format!("{name}_prefix"),
        )
    };
    let left = b.slice(
        &rotary,
        &[0, 0, 0],
        &[heads as i32, rows as i32, half as i32],
        &[heads, rows, half],
        &format!("{name}_left"),
    );
    let right = b.slice(
        &rotary,
        &[0, 0, half as i32],
        &[heads as i32, rows as i32, rotary_width as i32],
        &[heads, rows, half],
        &format!("{name}_right"),
    );
    let minus_one = b.konst_f16(&format!("{name}_minus_one"), -1.0);
    let negated = b.mul(
        &right,
        &minus_one,
        &[heads, rows, half],
        &format!("{name}_negative"),
    );
    let rotated = b.concat(
        &[negated, left],
        2,
        &[heads, rows, rotary_width],
        &format!("{name}_rotated"),
    );
    let real = b.mul(
        &rotary,
        cos,
        &[heads, rows, rotary_width],
        &format!("{name}_cosine"),
    );
    let imaginary = b.mul(
        &rotated,
        sin,
        &[heads, rows, rotary_width],
        &format!("{name}_sine"),
    );
    let value = b.add(&real, &imaginary, &[heads, rows, rotary_width], name);
    if rotary_width == head_width {
        value
    } else {
        let tail = b.slice(
            x,
            &[0, 0, rotary_width as i32],
            &[heads as i32, rows as i32, head_width as i32],
            &[heads, rows, head_width - rotary_width],
            &format!("{name}_tail"),
        );
        b.concat(
            &[value, tail],
            2,
            &[heads, rows, head_width],
            &format!("{name}_full"),
        )
    }
}

pub(crate) fn feature(name: &str, shape: &[i64], dtype: DType, is_state: bool) -> Feature {
    Feature {
        name: name.into(),
        shape: shape.to_vec(),
        dtype,
        is_state,
    }
}

/// Handle to an INT8 per-channel weight matrix written into `weight.bin`.
#[derive(Clone, Debug)]
pub(crate) struct BlobQ8Ref {
    pub data_offset: u64,
    pub scale_offset: u64,
    pub shape: [i64; 4],
}

impl BlobQ8Ref {
    pub(crate) fn bind(&self, graph: &mut Block, name: &str) -> String {
        graph.konst_q8(
            &name.replace('.', "_"),
            WEIGHT_BLOB_PATH,
            self.data_offset,
            self.scale_offset,
            &self.shape,
        )
    }
}

/// Handle to an FP16 constant tensor written into `weight.bin`.
#[derive(Clone, Debug)]
pub(crate) struct BlobF16Ref {
    pub offset: u64,
    pub shape: Vec<i64>,
}

impl BlobF16Ref {
    pub(crate) fn bind(&self, graph: &mut Block, name: &str) -> String {
        graph.konst_blob(
            &name.replace('.', "_"),
            WEIGHT_BLOB_PATH,
            self.offset,
            DType::Fp16,
            &self.shape,
        )
    }
}

/// Write `value` into `state` and immediately re-read it.
///
/// Core ML's planner rejects any function with error `-14` (and disguises it
/// on multi-function loads as `".functionName must be nil unless the model type
/// is ML Program"`) if `write_state` is not followed by a `read_state` whose
/// value reaches a graph output.
pub(crate) fn write_state_and_read_back(
    b: &mut Block,
    state: &str,
    value: &str,
    shape: &[i64],
    read_name: &str,
) -> String {
    b.write_state(state, value);
    b.read_state(state, shape, read_name)
}

/// Merge single-function `encode_model` specs sharing a single `weight.bin`
/// into a Core ML 8+ multi-function `MLProgram`.
///
/// Moves top-level `ModelDescription.{input=1, output=10, state=13}` into per-function
/// `FunctionDescription.{name=1, input=2, output=3, state=6}` entries under
/// `ModelDescription.functions=20`, sets `defaultFunctionName=21`, and copies each
/// spec's `Program.functions["main"]` into `Program.functions[name]`.
pub(crate) fn merge_multifunction_specs(
    specs: &[(&str, &[u8])],
    default_fn: &str,
) -> Result<Vec<u8>> {
    use mil_spec::proto::{PMut, decode, encode};

    let base_bytes = specs.first().context("at least one spec required")?.1;
    let mut seen = HashSet::with_capacity(specs.len());
    for &(name, _) in specs {
        if !seen.insert(name) {
            bail!("duplicate Core ML function name {name}");
        }
    }
    if !seen.contains(default_fn) {
        bail!("default Core ML function {default_fn} is not present in specs");
    }

    let mut merged = decode(base_bytes).context("decode base Core ML spec")?;
    let mut desc = merged.msg(2).context("Model.description missing")?;
    let mut prog = merged.msg(502).context("Model.mlProgram missing")?;

    desc.remove_all(1);
    desc.remove_all(10);
    desc.remove_all(13);
    desc.remove_all(20);
    prog.remove_all(2);

    for &(name, raw) in specs {
        let spec = decode(raw).with_context(|| format!("decode Core ML spec {name}"))?;
        let spec_desc = spec.msg(2).context("spec description missing")?;
        let spec_prog = spec.msg(502).context("spec program missing")?;

        let mut fn_desc = PMut::default();
        fn_desc.push_str(1, name);
        for input in spec_desc.get_all(1) {
            fn_desc.push(2, input.clone());
        }
        for output in spec_desc.get_all(10) {
            fn_desc.push(3, output.clone());
        }
        for state in spec_desc.get_all(13) {
            fn_desc.push(6, state.clone());
        }
        desc.push_msg(20, &fn_desc);

        let entries = spec_prog.map_entries(2);
        let main_fn = entries
            .into_iter()
            .find(|(k, _)| k == "main")
            .and_then(|(_, e)| e.get(2).cloned())
            .with_context(|| format!("{name} missing Program.functions[\"main\"]"))?;
        prog.push_map_entry(2, name, main_fn);
    }
    desc.set_str(21, default_fn);
    merged.set_msg(2, &desc);
    merged.set_msg(502, &prog);
    Ok(encode(&merged))
}

pub(crate) struct BlobWeights {
    writer: BlobWriter,
}

impl BlobWeights {
    pub(crate) fn create(path: &Path) -> Result<Self> {
        let writer = BlobWriter::create(path)
            .with_context(|| format!("create Core ML weights {}", path.display()))?;
        Ok(Self { writer })
    }

    pub(crate) fn write_q8_matrix(
        &mut self,
        name: &str,
        output: usize,
        input: usize,
        values: &[f32],
    ) -> Result<BlobQ8Ref> {
        if values.len() != output * input {
            bail!("{name} matrix has the wrong number of elements");
        }
        let mut quantized = Vec::with_capacity(values.len());
        let mut scales = Vec::with_capacity(output * 2);
        for row in values.chunks_exact(input) {
            let maximum = row.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            if !maximum.is_finite() {
                bail!("{name} contains nonfinite weights");
            }
            let scale = if maximum == 0.0 { 1.0 } else { maximum / 127.0 };
            scales.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
            quantized.extend(
                row.iter().map(|&value| {
                    (value / scale).round_ties_even().clamp(-127.0, 127.0) as i8 as u8
                }),
            );
        }
        let data_offset = self.writer.append(DType::Int8, &quantized)?;
        let scale_offset = self.writer.append(DType::Fp16, &scales)?;
        Ok(BlobQ8Ref {
            data_offset,
            scale_offset,
            shape: [output as i64, input as i64, 1, 1],
        })
    }

    pub(crate) fn matrix_q8(
        &mut self,
        graph: &mut Block,
        name: &str,
        output: usize,
        input: usize,
        values: &[f32],
    ) -> Result<String> {
        let weight = self.write_q8_matrix(name, output, input, values)?;
        Ok(weight.bind(graph, name))
    }

    pub(crate) fn write_f16_tensor(
        &mut self,
        name: &str,
        values: &[f32],
        shape: &[i64],
    ) -> Result<BlobF16Ref> {
        if shape.iter().product::<i64>() as usize != values.len() {
            bail!("{name} constant has the wrong shape");
        }
        let bytes = values
            .iter()
            .flat_map(|&value| f16::from_f32(value).to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let offset = self.writer.append(DType::Fp16, &bytes)?;
        Ok(BlobF16Ref {
            offset,
            shape: shape.to_vec(),
        })
    }

    pub(crate) fn tensor_f16(
        &mut self,
        graph: &mut Block,
        name: &str,
        values: &[f32],
        shape: &[i64],
    ) -> Result<String> {
        let tensor = self.write_f16_tensor(name, values, shape)?;
        Ok(tensor.bind(graph, name))
    }

    pub(crate) fn finish(self) -> Result<()> {
        self.writer.finish().context("finish Core ML weight blob")
    }
}

pub(crate) fn load_gguf_tensor(file: &GgufFile, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let info = file
        .tensor(name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let expected = shape
        .iter()
        .rev()
        .map(|&dim| dim as u64)
        .collect::<Vec<_>>();
    if info.dims != expected {
        bail!("GGUF tensor {name} shape {:?} != {:?}", info.dims, expected);
    }
    file.tensor_f32(info)
        .with_context(|| format!("dequantize GGUF tensor {name}"))
}

pub(crate) fn gguf_unsigned(value: &MetaValue) -> Option<usize> {
    match value {
        MetaValue::U32(value) => Some(*value as usize),
        MetaValue::I32(value) => usize::try_from(*value).ok(),
        MetaValue::U64(value) => usize::try_from(*value).ok(),
        MetaValue::I64(value) => usize::try_from(*value).ok(),
        _ => None,
    }
}

pub(crate) fn gguf_positive_or_zero(gguf: &GgufFile, key: &str) -> Result<usize> {
    gguf.metadata
        .get(key)
        .and_then(gguf_unsigned)
        .with_context(|| format!("{key} must be a nonnegative integer"))
}

pub(crate) fn gguf_positive(gguf: &GgufFile, key: &str) -> Result<usize> {
    let value = gguf_positive_or_zero(gguf, key)?;
    if value == 0 {
        bail!("{key} must be positive");
    }
    Ok(value)
}

pub(crate) fn gguf_optional_positive(gguf: &GgufFile, key: &str) -> Result<Option<usize>> {
    if gguf.metadata.contains_key(key) {
        Ok(Some(gguf_positive(gguf, key)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn gguf_optional_float(gguf: &GgufFile, key: &str) -> Result<Option<f32>> {
    match gguf.metadata.get(key) {
        Some(MetaValue::F32(value)) => Ok(Some(*value)),
        Some(_) => bail!("{key} must be a float"),
        None => Ok(None),
    }
}

pub(crate) fn gguf_per_layer(gguf: &GgufFile, key: &str, layers: usize) -> Result<Vec<usize>> {
    match gguf.metadata.get(key) {
        Some(MetaValue::Arr(values)) if values.len() == layers => values
            .iter()
            .map(|value| {
                gguf_unsigned(value)
                    .filter(|&value| value > 0)
                    .context(key.to_owned())
            })
            .collect(),
        Some(MetaValue::Arr(_)) => bail!("{key} length does not match layer count"),
        Some(value) => {
            let value = gguf_unsigned(value)
                .filter(|&value| value > 0)
                .context(key.to_owned())?;
            Ok(vec![value; layers])
        }
        None => bail!("GGUF lacks {key}"),
    }
}

#[cfg(test)]
mod tests {
    use mil_spec::proto::decode;
    use mil_spec::{Block, DType, ModelMeta, NVT, TensorType, ValueType, encode_model};

    use super::{feature, merge_multifunction_specs, requires_neural_engine};

    #[test]
    fn bare_and_prefixed_costly_ops_require_ane() {
        for name in ["conv", "matmul", "softmax", "ios18.conv", "ios18.softmax"] {
            assert!(requires_neural_engine(name), "{name}");
        }
        assert!(!requires_neural_engine("ios18.argmax"));
    }

    fn trivial_spec(mul: bool) -> Vec<u8> {
        let shape = [1i64, 4, 1, 4];
        let mut b = Block::new();
        let y = if mul {
            b.mul("x", "x", &shape, "y")
        } else {
            b.add("x", "x", &shape, "y")
        };
        b.outputs = vec![y];
        let inputs = [feature("x", &shape, DType::Fp16, false)];
        let outputs = [feature("y", &shape, DType::Fp16, false)];
        let fn_inputs = [NVT {
            name: "x".into(),
            ty: ValueType::Tensor(TensorType::f16(&shape)),
        }];
        let meta = ModelMeta::new(9, "CoreML8");
        encode_model(&inputs, &outputs, &[], &b, &fn_inputs, &meta)
    }

    #[test]
    fn merge_multifunction_specs_populates_descriptions_and_program_entries() {
        let a = trivial_spec(false);
        let b = trivial_spec(true);
        let merged = merge_multifunction_specs(&[("ingest", &a), ("main", &b)], "main").unwrap();
        let decoded = decode(&merged).unwrap();
        let desc = decoded.msg(2).unwrap();
        assert!(desc.get_all(1).is_empty());
        assert!(desc.get_all(10).is_empty());
        assert!(desc.get_all(13).is_empty());
        assert_eq!(desc.str(21).as_deref(), Some("main"));
        let fn_names: Vec<_> = desc.msgs(20).into_iter().filter_map(|m| m.str(1)).collect();
        assert_eq!(fn_names, vec!["ingest".to_string(), "main".to_string()]);
        let prog = decoded.msg(502).unwrap();
        let prog_names: Vec<_> = prog.map_entries(2).into_iter().map(|(k, _)| k).collect();
        assert_eq!(prog_names, vec!["ingest".to_string(), "main".to_string()]);

        assert!(merge_multifunction_specs(&[("ingest", &a)], "main").is_err());
        assert!(merge_multifunction_specs(&[("main", &a), ("main", &b)], "main").is_err());
    }
}
