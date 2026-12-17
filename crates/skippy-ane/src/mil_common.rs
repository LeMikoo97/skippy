//! Shared MIL package construction, weight encoding, GGUF helpers, and Core ML
//! ANE placement checks shared across `skippy-ane` workloads.

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use half::f16;
use mil_spec::{BlobWriter, Block, DType, Feature};
use runtimed_gguf::{GgufFile, MetaValue};

use crate::WeightQuant;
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

/// Handle to a 4-bit per-output-channel LUT weight matrix written into `weight.bin`.
#[derive(Clone, Debug)]
pub(crate) struct BlobQ4LutRef {
    pub data_offset: u64,
    pub lut_offset: u64,
    pub shape: [i64; 4],
}

impl BlobQ4LutRef {
    pub(crate) fn bind(&self, graph: &mut Block, name: &str) -> String {
        graph.konst_q4(
            &name.replace('.', "_"),
            WEIGHT_BLOB_PATH,
            self.data_offset,
            self.lut_offset,
            &self.shape,
        )
    }
}

/// Handle to a blockwise 4-bit affine weight matrix written into `weight.bin`.
#[derive(Clone, Debug)]
pub(crate) struct BlobQ4BlocksRef {
    pub data_offset: u64,
    pub scale_offset: u64,
    pub offset_offset: u64,
    pub shape: [i64; 4],
    pub block: i64,
}

impl BlobQ4BlocksRef {
    pub(crate) fn bind(&self, graph: &mut Block, name: &str) -> String {
        graph.konst_q4_blocks(
            &name.replace('.', "_"),
            WEIGHT_BLOB_PATH,
            self.data_offset,
            self.scale_offset,
            self.offset_offset,
            &self.shape,
            self.block,
        )
    }
}

/// Typed handle to any quantized matrix stored in `weight.bin`.
#[derive(Clone, Debug)]
pub(crate) enum BlobWeightRef {
    Q8(BlobQ8Ref),
    Q4Lut(BlobQ4LutRef),
    Q4Blocks(BlobQ4BlocksRef),
}

impl BlobWeightRef {
    pub(crate) fn bind(&self, graph: &mut Block, name: &str) -> String {
        match self {
            Self::Q8(inner) => inner.bind(graph, name),
            Self::Q4Lut(inner) => inner.bind(graph, name),
            Self::Q4Blocks(inner) => inner.bind(graph, name),
        }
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

    pub(crate) fn write_q4_lut_matrix(
        &mut self,
        name: &str,
        output: usize,
        input: usize,
        values: &[f32],
    ) -> Result<BlobQ4LutRef> {
        if values.len() != output * input {
            bail!("{name} matrix has the wrong number of elements");
        }
        let (packed, lut_bytes) = encode_q4_lut_rows(name, output, input, values)?;
        let data_offset = self.writer.append(DType::Uint4, &packed)?;
        let lut_offset = self.writer.append(DType::Fp16, &lut_bytes)?;
        Ok(BlobQ4LutRef {
            data_offset,
            lut_offset,
            shape: [output as i64, input as i64, 1, 1],
        })
    }

    pub(crate) fn write_q4_blocks_matrix(
        &mut self,
        name: &str,
        output: usize,
        input: usize,
        group_size: NonZeroUsize,
        values: &[f32],
    ) -> Result<BlobQ4BlocksRef> {
        if values.len() != output * input {
            bail!("{name} matrix has the wrong number of elements");
        }
        let group = group_size.get();
        if !input.is_multiple_of(group) || group < 8 {
            bail!(
                "{name} input width {input} is not divisible by Int4Blockwise group_size {group}"
            );
        }
        let groups_per_row = input / group;
        let mut nibbles = Vec::with_capacity(values.len());
        let mut scales = Vec::with_capacity(output * groups_per_row * 2);
        let zero_offsets_count = output * groups_per_row;
        for row in values.chunks_exact(input) {
            for block in row.chunks_exact(group) {
                let maximum = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                if !maximum.is_finite() {
                    bail!("{name} contains nonfinite weights");
                }
                let scale = if maximum == 0.0 { 1.0 } else { maximum / 7.0 };
                scales.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                for &value in block {
                    let q = (value / scale).round_ties_even().clamp(-8.0, 7.0) as i32 + 8;
                    nibbles.push(q as u8);
                }
            }
        }
        let packed_data = pack_nibbles_le(&nibbles);
        let packed_offsets = pack_nibbles_le(&vec![8u8; zero_offsets_count]);
        let data_offset = self.writer.append(DType::Uint4, &packed_data)?;
        let scale_offset = self.writer.append(DType::Fp16, &scales)?;
        let offset_offset = self.writer.append(DType::Uint4, &packed_offsets)?;
        Ok(BlobQ4BlocksRef {
            data_offset,
            scale_offset,
            offset_offset,
            shape: [output as i64, input as i64, 1, 1],
            block: group as i64,
        })
    }

    pub(crate) fn write_matrix(
        &mut self,
        name: &str,
        output: usize,
        input: usize,
        values: &[f32],
        quant: WeightQuant,
    ) -> Result<BlobWeightRef> {
        match quant {
            WeightQuant::Int8PerChannel => Ok(BlobWeightRef::Q8(
                self.write_q8_matrix(name, output, input, values)?,
            )),
            WeightQuant::Lut4PerChannel => Ok(BlobWeightRef::Q4Lut(
                self.write_q4_lut_matrix(name, output, input, values)?,
            )),
            WeightQuant::Int4Blockwise { group_size } => Ok(BlobWeightRef::Q4Blocks(
                self.write_q4_blocks_matrix(name, output, input, group_size, values)?,
            )),
        }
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

fn pack_nibbles_le(nibbles: &[u8]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(nibbles.len().div_ceil(2));
    for pair in nibbles.chunks(2) {
        let low = pair[0] & 0x0f;
        let high = pair.get(1).copied().unwrap_or(0) & 0x0f;
        packed.push(low | (high << 4));
    }
    packed
}

type Lut4Row = ([f16; 16], Vec<u8>);

fn fit_row_q4_lut(row: &[f32]) -> Result<Lut4Row> {
    if row.iter().any(|v| !v.is_finite()) {
        bail!("matrix row contains nonfinite weights");
    }
    if row.is_empty() {
        return Ok(([f16::ZERO; 16], Vec::new()));
    }
    let mut sorted = row.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let mut centroids = [0.0f32; 16];
    let last = sorted.len() - 1;
    for (bucket, centroid) in centroids.iter_mut().enumerate() {
        let pos = (bucket * last + 7) / 15;
        *centroid = sorted[pos];
    }

    let mut sums = [0.0f64; 16];
    let mut counts = [0usize; 16];
    for _ in 0..6 {
        sums.fill(0.0);
        counts.fill(0);
        for &value in row {
            let best = nearest_centroid(&centroids, value);
            sums[best] += f64::from(value);
            counts[best] += 1;
        }
        for bucket in 0..16 {
            if counts[bucket] > 0 {
                centroids[bucket] = (sums[bucket] / counts[bucket] as f64) as f32;
            }
        }
    }

    let lut: [f16; 16] = std::array::from_fn(|i| f16::from_f32(centroids[i]));
    let lut_f32: [f32; 16] = std::array::from_fn(|i| lut[i].to_f32());
    let mut indices = Vec::with_capacity(row.len());
    for &value in row {
        indices.push(nearest_centroid(&lut_f32, value) as u8);
    }
    Ok((lut, indices))
}

#[inline]
fn nearest_centroid(centroids: &[f32; 16], value: f32) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = (value - centroids[0]).abs();
    for (idx, &center) in centroids.iter().enumerate().skip(1) {
        let dist = (value - center).abs();
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    best_idx
}

fn encode_q4_lut_rows(
    name: &str,
    output: usize,
    input: usize,
    values: &[f32],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let workers = if output >= 256 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };

    let row_results: Vec<Lut4Row> = if workers <= 1 {
        values
            .chunks_exact(input)
            .map(fit_row_q4_lut)
            .collect::<Result<_>>()
            .with_context(|| format!("fit q4 LUT for {name}"))?
    } else {
        let rows_per_worker = output.div_ceil(workers);
        let chunk_elems = rows_per_worker * input;
        let chunks: Vec<&[f32]> = values.chunks(chunk_elems).collect();
        let mut partial: Vec<Result<Vec<Lut4Row>>> = Vec::with_capacity(chunks.len());
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .chunks_exact(input)
                            .map(fit_row_q4_lut)
                            .collect::<Result<Vec<_>>>()
                    })
                })
                .collect();
            for handle in handles {
                partial.push(
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("q4 LUT worker panicked"))?,
                );
            }
            Result::<()>::Ok(())
        })?;
        let mut combined = Vec::with_capacity(output);
        for part in partial {
            combined.extend(part.with_context(|| format!("fit q4 LUT for {name}"))?);
        }
        combined
    };

    let mut lut_bytes = Vec::with_capacity(output * 16 * 2);
    let mut flat_indices = Vec::with_capacity(values.len());
    for (lut, indices) in row_results {
        for entry in lut {
            lut_bytes.extend_from_slice(&entry.to_bits().to_le_bytes());
        }
        flat_indices.extend_from_slice(&indices);
    }
    let packed = pack_nibbles_le(&flat_indices);
    Ok((packed, lut_bytes))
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

    #[test]
    fn q4_lut_fitting_achieves_high_cosine_and_handles_odd_input_width() {
        let output = 4usize;
        let input = 31usize;
        let values: Vec<f32> = (0..(output * input))
            .map(|idx| ((idx as f32 * 0.37).sin()) * 0.5)
            .collect();
        let (packed, lut_bytes) =
            super::encode_q4_lut_rows("synthetic", output, input, &values).unwrap();
        assert_eq!(packed.len(), (output * input).div_ceil(2));
        assert_eq!(lut_bytes.len(), output * 16 * 2);

        let mut dot = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        for c in 0..output {
            let mut lut = [0.0f32; 16];
            for (k, entry) in lut.iter_mut().enumerate() {
                let off = (c * 16 + k) * 2;
                *entry =
                    half::f16::from_bits(u16::from_le_bytes([lut_bytes[off], lut_bytes[off + 1]]))
                        .to_f32();
            }
            for i in 0..input {
                let elem = c * input + i;
                let byte = packed[elem / 2];
                let idx = if elem.is_multiple_of(2) {
                    byte & 0x0f
                } else {
                    (byte >> 4) & 0x0f
                } as usize;
                let recon = f64::from(lut[idx]);
                let orig = f64::from(values[elem]);
                dot += recon * orig;
                norm_a += recon * recon;
                norm_b += orig * orig;
            }
        }
        let cosine = dot / (norm_a.sqrt() * norm_b.sqrt());
        assert!(cosine > 0.995, "q4 LUT cosine similarity too low: {cosine}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn konst_q4_lut_runs_accurately_on_coreml() {
        use objc2::rc::autoreleasepool;

        use crate::coreml_common::{
            ReusableArray, build_input_provider, build_output_options, load_ane_model,
            provider_ref, read_fp16_output_as_f32,
        };

        let temp = tempfile::tempdir().unwrap();
        let pkg = temp.path().join("q4_probe.mlpackage");
        let weight_path = pkg.join("Data/com.apple.CoreML/weights/weight.bin");
        std::fs::create_dir_all(weight_path.parent().unwrap()).unwrap();

        let cout = 32usize;
        let cin = 32usize;
        let weights: Vec<f32> = (0..(cout * cin))
            .map(|idx| ((idx as f32 * 0.21).cos()) * 0.35)
            .collect();
        let mut blob = super::BlobWeights::create(&weight_path).unwrap();
        let w_ref = blob.write_q4_lut_matrix("w", cout, cin, &weights).unwrap();
        blob.finish().unwrap();

        let mut b = Block::new();
        let w_var = w_ref.bind(&mut b, "w");
        let x_arr: Vec<f32> = (0..cin).map(|i| ((i as f32) * 0.05) - 0.8).collect();
        let y = super::conv1x1(&mut b, "x", &w_var, cout as i64, 1, "proj");
        b.outputs = vec![y];

        let inputs = [feature("x", &[1, cin as i64, 1, 1], DType::Fp16, false)];
        let outputs = [feature("proj", &[1, cout as i64, 1, 1], DType::Fp16, false)];
        let fn_inputs = [NVT {
            name: "x".into(),
            ty: ValueType::Tensor(TensorType::f16(&[1, cin as i64, 1, 1])),
        }];
        let meta = ModelMeta::new(9, "CoreML8");
        let spec = encode_model(&inputs, &outputs, &[], &b, &fn_inputs, &meta);
        mil_spec::write_mlpackage_stream(&pkg, &spec, Some(&weight_path)).unwrap();
        let compiled = super::compile_package(&pkg).unwrap();

        autoreleasepool(|_| {
            let model = load_ane_model(&compiled, "q4-probe").unwrap();
            let in_x = ReusableArray::new_fp16(&[1, cin, 1, 1], "x").unwrap();
            in_x.write_f32_as_fp16(&x_arr).unwrap();
            let out_proj = ReusableArray::new_fp16(&[1, cout, 1, 1], "proj").unwrap();
            let provider =
                build_input_provider(&[("x", in_x.feature_value())], "q4-probe").unwrap();
            let options = build_output_options(&[("proj", out_proj.array())]);
            let output = unsafe {
                model.predictionFromFeatures_options_error(provider_ref(&provider), &options)
            }
            .unwrap();
            let mut got = vec![0.0f32; cout];
            read_fp16_output_as_f32(output.as_ref(), "proj", &[1, cout, 1, 1], &mut got, "q4")
                .unwrap();

            // Check both quantisation error against float32 and exact match against
            // our own decoded low-nibble-first LUT reconstruction.
            let (packed, lut_bytes) =
                super::encode_q4_lut_rows("verify", cout, cin, &weights).unwrap();
            let mut max_quant_err = 0.0f32;
            let mut max_coreml_err = 0.0f32;
            for c in 0..cout {
                let exact: f32 = (0..cin).map(|k| weights[c * cin + k] * x_arr[k]).sum();
                let recon: f32 = (0..cin)
                    .map(|k| {
                        let elem = c * cin + k;
                        let byte = packed[elem / 2];
                        let nibble = if elem.is_multiple_of(2) {
                            byte & 0x0f
                        } else {
                            (byte >> 4) & 0x0f
                        } as usize;
                        let off = (c * 16 + nibble) * 2;
                        let w = half::f16::from_bits(u16::from_le_bytes([
                            lut_bytes[off],
                            lut_bytes[off + 1],
                        ]))
                        .to_f32();
                        w * x_arr[k]
                    })
                    .sum();
                max_quant_err = max_quant_err.max((got[c] - exact).abs());
                max_coreml_err = max_coreml_err.max((got[c] - recon).abs());
            }
            assert!(
                max_coreml_err < 0.01,
                "konst_q4 Core ML mismatch vs LUT reconstruction (nibble order/decode): {max_coreml_err}"
            );
            assert!(
                max_quant_err < 0.15,
                "konst_q4 quantisation error too large: {max_quant_err}"
            );
        });
    }
}
