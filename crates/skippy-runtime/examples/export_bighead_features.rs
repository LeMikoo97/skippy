//! Export rendered examples through the BigHead serving hidden-state path.
//!
//! ```sh
//! cargo run -p skippy-runtime --example export_bighead_features -- \
//!   --model ./model.gguf --input ./examples.jsonl --out ./features
//! ```
//!
//! Input is JSONL with `sample_id`, `task`, `prompt`, `kind`, `option_lines`,
//! `label`, `weight`, and optional `label_dist`/`teacher`. Output is a compact
//! little-endian f32 feature stream plus JSONL row metadata and a hash manifest.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use skippy_runtime::decision::bighead_gguf::load_bighead_from_gguf_parts;
use skippy_runtime::decision::bighead_serve::RenderedQuestion;
use skippy_runtime::{RuntimeConfig, StageModel, gguf_shard_paths};

const PROGRESS_INTERVAL: usize = 100;
const CONTEXT_SIZE: u32 = 3072;
const OUTPUT_LOCK_NAME: &str = ".export.lock";
const PROGRESS_TEMP_NAME: &str = "progress.json.tmp";

struct Progress<'a> {
    examples: usize,
    float_values: u64,
    hidden_size: usize,
    records_bytes: u64,
    input_sha256: &'a str,
    model_sha256: &'a str,
    /// `None` for a head that serves without an adapter.
    adapter_sha256: Option<&'a str>,
}

struct Args {
    model: PathBuf,
    input: PathBuf,
    output: PathBuf,
}

struct DecodedRow {
    fields: Value,
    prompt: String,
    kind: String,
    split: &'static str,
    option_lines: Vec<String>,
    label: u64,
}

struct ModelInputs {
    paths: Vec<PathBuf>,
    part_digests: Vec<(String, String)>,
    digest: String,
    adapter_digest: Option<String>,
}

impl ModelInputs {
    fn inspect(model: &Path) -> Result<Self> {
        ensure!(
            model.is_file(),
            "model file does not exist: {}",
            model.display()
        );
        let paths = model_parts_as_named(model)?;
        let (head, _) = load_bighead_from_gguf_parts(&paths)
            .context("read BigHead head")?
            .ok_or_else(|| anyhow!("model carries no BigHead: {}", model.display()))?;
        let adapter = adapter_loaded_by_runtime(&paths);
        let adapter_present = adapter.is_file();
        ensure!(
            !head.lora_required || adapter_present,
            "required decision LoRA sidecar is missing: {}",
            adapter.display()
        );

        eprintln!(
            "[features] hashing model and decision LoRA: {}",
            model.display()
        );
        let part_digests = paths
            .iter()
            .map(|path| {
                Ok((
                    path.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    sha256_file(path)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let digest = combined_model_sha256(&part_digests);
        let adapter_digest = adapter_present.then(|| sha256_file(&adapter)).transpose()?;
        Ok(Self {
            paths,
            part_digests,
            digest,
            adapter_digest,
        })
    }

    fn load(&self, config: &RuntimeConfig) -> Result<StageModel> {
        let adapter_present = self.adapter_digest.is_some();
        eprintln!(
            "[features] loading model on GPU; ctx={}; decision LoRA {}",
            config.ctx_size,
            if adapter_present { "present" } else { "absent" }
        );
        let load_heartbeat = LoadHeartbeat::start();
        let model =
            StageModel::open_from_parts(&self.paths, config).context("load BigHead model parts")?;
        drop(load_heartbeat);
        ensure!(
            model.has_bighead_lora_adapter() == adapter_present,
            "runtime's BigHead LoRA adapter presence differs from the hashed inputs"
        );
        eprintln!("[features] model loaded; BigHead is attached");
        Ok(model)
    }
}

struct LoadHeartbeat {
    stop: Sender<()>,
    worker: Option<JoinHandle<()>>,
}

impl LoadHeartbeat {
    fn start() -> Self {
        let (stop, stopped) = mpsc::channel();
        let worker = thread::spawn(move || {
            let start = Instant::now();
            while let Err(RecvTimeoutError::Timeout) = stopped.recv_timeout(Duration::from_secs(30))
            {
                eprintln!(
                    "[features] model load still active; elapsed_s={}",
                    start.elapsed().as_secs()
                );
            }
        });
        Self {
            stop,
            worker: Some(worker),
        }
    }
}

impl Drop for LoadHeartbeat {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;
    ensure!(
        args.input.is_file(),
        "input JSONL does not exist: {}",
        args.input.display()
    );
    let model_inputs = ModelInputs::inspect(&args.model)?;
    let model_sha256 = &model_inputs.digest;
    let adapter_sha256 = model_inputs.adapter_digest.as_deref();
    let (input, input_sha256) = snapshot_input(&args.input)?;

    let _output_lock = lock_output(&args.output)?;
    let manifest_path = args.output.join("manifest.json");
    let progress_path = args.output.join("progress.json");
    ensure!(
        !manifest_path.is_file(),
        "completed output already exists: {}",
        manifest_path.display()
    );
    let (mut count, mut float_count, mut hidden_size) = resume_or_initialize(
        &args.output,
        &progress_path,
        &input_sha256,
        model_sha256,
        adapter_sha256,
    )?;

    let config = RuntimeConfig {
        ctx_size: CONTEXT_SIZE,
        n_gpu_layers: -1,
        ..RuntimeConfig::default()
    };
    let model = model_inputs.load(&config)?;

    let feature_path = args.output.join("features.f32le");
    let records_path = args.output.join("records.jsonl");
    let feature_file = OpenOptions::new()
        .append(true)
        .open(&feature_path)
        .context("open feature stream for append")?;
    let records_file = OpenOptions::new()
        .append(true)
        .open(&records_path)
        .context("open record stream for append")?;
    let mut features = BufWriter::with_capacity(1024 * 1024, feature_file);
    let mut records = BufWriter::new(records_file);
    let start = Instant::now();
    let mut seen = 0usize;

    for (line_number, line) in input.lines().enumerate() {
        let line = line.with_context(|| format!("read input line {}", line_number + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        seen += 1;
        if seen <= count {
            continue;
        }
        let DecodedRow {
            fields,
            prompt,
            kind,
            split,
            option_lines,
            label,
        } = decode_row(&line, line_number)?;
        let token_count = model
            .tokenize(&prompt, true)
            .with_context(|| format!("tokenize sample on line {}", line_number + 1))?
            .len();
        validate_context(token_count, config.ctx_size, line_number)?;
        let n_options = option_lines.len();

        let mut rendered = [RenderedQuestion::from_prompt(
            format!("line {}", line_number + 1),
            prompt,
            kind,
            option_lines,
        )
        .with_context(|| format!("locate options for sample on line {}", line_number + 1))?];
        let hidden = model
            .collect_bighead_hidden_states(&mut rendered)
            .with_context(|| format!("extract features for sample on line {}", line_number + 1))?;
        ensure!(
            hidden.len() == 1,
            "runtime returned an unexpected question count"
        );
        let states = &hidden[0];
        ensure!(
            states.len() == n_options + 1,
            "runtime returned {} rows for {} options",
            states.len(),
            n_options
        );
        let width = states.first().map(Vec::len).unwrap_or_default();
        ensure!(width > 0, "runtime returned an empty hidden state");
        ensure!(
            states.iter().all(|state| state.len() == width),
            "runtime returned inconsistent hidden widths"
        );
        if let Some(expected) = hidden_size {
            ensure!(
                expected == width,
                "hidden size changed from {expected} to {width}"
            );
        } else {
            hidden_size = Some(width);
        }

        for state in states {
            for value in state {
                features
                    .write_all(&value.to_le_bytes())
                    .context("write hidden-state feature")?;
            }
        }
        let record = json!({
            "sample_id": fields.get("sample_id").cloned().unwrap_or(json!(count)),
            "task": fields.get("task").cloned().unwrap_or(json!("unknown")),
            "split": split,
            "kind": rendered[0].kind,
            "n_options": n_options,
            "label": label,
            "weight": fields.get("weight").cloned().unwrap_or(json!(1.0)),
            "label_dist": fields.get("label_dist"),
            "teacher": fields.get("teacher"),
            "float_offset": float_count,
            "float_count": states.len() * width,
            "prompt_tokens": rendered[0].prompt_token_count,
        });
        serde_json::to_writer(&mut records, &record).context("write record metadata")?;
        records
            .write_all(b"\n")
            .context("terminate record metadata")?;
        float_count += (states.len() * width) as u64;
        count += 1;
        if count.is_multiple_of(PROGRESS_INTERVAL) {
            features.flush().context("flush feature progress")?;
            records.flush().context("flush record progress")?;
            write_progress(
                &progress_path,
                Progress {
                    examples: count,
                    float_values: float_count,
                    hidden_size: hidden_size.unwrap_or_default(),
                    records_bytes: fs::metadata(&records_path)?.len(),
                    input_sha256: &input_sha256,
                    model_sha256,
                    adapter_sha256,
                },
            )?;
            eprintln!(
                "[features] {count} examples; {float_count} f32 values; {:.1}s",
                start.elapsed().as_secs_f64()
            );
        }
    }
    ensure!(
        seen >= count,
        "input has fewer examples than the saved progress checkpoint"
    );
    ensure!(count > 0, "input JSONL contained no examples");
    features.flush().context("flush features")?;
    records.flush().context("flush records")?;
    let hidden_size = hidden_size.ok_or_else(|| anyhow!("no hidden-state rows were written"))?;
    let elapsed_seconds = start.elapsed().as_secs_f64();
    publish_manifest(
        &args.output,
        Progress {
            examples: count,
            float_values: float_count,
            hidden_size,
            records_bytes: fs::metadata(&records_path)?.len(),
            input_sha256: &input_sha256,
            model_sha256,
            adapter_sha256,
        },
        &model_inputs.part_digests,
        elapsed_seconds,
    )?;
    eprintln!(
        "[features] complete: {count} examples, hidden_size={hidden_size}, {elapsed_seconds:.1}s"
    );
    Ok(())
}

fn publish_manifest(
    output: &Path,
    progress: Progress<'_>,
    model_part_digests: &[(String, String)],
    elapsed_seconds: f64,
) -> Result<()> {
    let feature_path = output.join("features.f32le");
    let records_path = output.join("records.jsonl");
    let manifest = json!({
        "schema_version": 1,
        "complete": true,
        "feature_dtype": "float32-le",
        "feature_row_order": "options_then_answer",
        "context_size": CONTEXT_SIZE,
        "hidden_size": progress.hidden_size,
        "examples": progress.examples,
        "float_values": progress.float_values,
        "features_bytes": fs::metadata(&feature_path)?.len(),
        "records_bytes": progress.records_bytes,
        "features_sha256": sha256_file(&feature_path)?,
        "records_sha256": sha256_file(&records_path)?,
        "input_sha256": progress.input_sha256,
        "q4_model_sha256": progress.model_sha256,
        "q4_model_parts": model_part_digests
            .iter()
            .map(|(name, digest)| json!({"file": name, "sha256": digest}))
            .collect::<Vec<_>>(),
        "decision_lora_sha256": progress.adapter_sha256,
        "extractor": "skippy-runtime/examples/export_bighead_features.rs",
        "elapsed_seconds": elapsed_seconds,
    });
    // The checkpoint is removed only once the manifest is in place, so an
    // interrupted completion resumes instead of meeting a half-written manifest.
    let temporary_manifest = output.join("manifest.json.tmp");
    fs::write(&temporary_manifest, serde_json::to_vec_pretty(&manifest)?)
        .context("write completion manifest")?;
    fs::rename(&temporary_manifest, output.join("manifest.json"))
        .context("publish completion manifest")?;
    let progress_path = output.join("progress.json");
    if let Err(error) = fs::remove_file(&progress_path)
        && error.kind() != ErrorKind::NotFound
    {
        eprintln!(
            "[features] warning: could not remove completed checkpoint {}: {error}",
            progress_path.display()
        );
    }
    Ok(())
}

fn decode_row(line: &str, line_number: usize) -> Result<DecodedRow> {
    let fields: Value = serde_json::from_str(line)
        .with_context(|| format!("parse input JSON on line {}", line_number + 1))?;
    let prompt = required_string(&fields, "prompt", line_number)?.to_owned();
    let kind = required_string(&fields, "kind", line_number)?.to_owned();
    ensure!(
        matches!(kind.as_str(), "noul" | "choice" | "score"),
        "line {} has unsupported kind {kind:?}",
        line_number + 1
    );
    let split = row_split(&fields, line_number)?;
    let option_lines = required_strings(&fields, "option_lines", line_number)?;
    ensure!(
        !option_lines.is_empty(),
        "line {} has no options",
        line_number + 1
    );
    let label = fields
        .get("label")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("line {} has no non-negative integer label", line_number + 1))?;
    ensure!(
        label < option_lines.len() as u64,
        "line {} label is outside its option range",
        line_number + 1
    );
    Ok(DecodedRow {
        fields,
        prompt,
        kind,
        split,
        option_lines,
        label,
    })
}

fn validate_context(token_count: usize, context_size: u32, line_number: usize) -> Result<()> {
    ensure!(
        token_count <= context_size as usize,
        "line {} is {token_count} tokens, exceeding runtime context {context_size}",
        line_number + 1
    );
    Ok(())
}

fn model_parts_as_named(model: &Path) -> Result<Vec<PathBuf>> {
    let parts = gguf_shard_paths(model).context("discover GGUF shards")?;
    ensure!(!parts.is_empty(), "no GGUF model parts were found");
    // A model cache stores a file under a content-addressed name and links
    // this name to it. The runtime finds the head's adapter beside the name,
    // and the manifest should record the name, so a single file is opened as
    // given rather than through its target.
    Ok(if parts.len() == 1 {
        vec![model.to_path_buf()]
    } else {
        parts
    })
}

/// The LoRA adapter the runtime loads for these parts. It is looked up beside
/// the first part as that part is opened, so the resume identity has to be
/// that file and not one beside another name for the same model.
fn adapter_loaded_by_runtime(model_parts: &[PathBuf]) -> PathBuf {
    model_parts[0].with_extension("lora.gguf")
}

/// The OS releases the lock when the file closes, including after a crash.
/// Keep the lock file in place so contenders always open the same file.
fn lock_output(output: &Path) -> Result<File> {
    fs::create_dir_all(output).context("create output directory")?;
    let path = output.join(OUTPUT_LOCK_NAME);
    match fs::symlink_metadata(&path) {
        Ok(metadata) => ensure!(metadata.is_file(), "output lock must be a regular file"),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("inspect output lock"),
    }
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .context("open output lock")?;
    match lock.try_lock() {
        Ok(()) => Ok(lock),
        Err(TryLockError::WouldBlock) => Err(anyhow!(
            "another exporter is writing to {}",
            output.display()
        )),
        Err(TryLockError::Error(error)) => Err(error).context("lock output directory"),
    }
}

/// Only empty streams, the lock, and a partial initial checkpoint may exist.
fn holds_no_checkpoint_data(output: &Path) -> Result<bool> {
    for entry in fs::read_dir(output).context("read output directory")? {
        let entry = entry.context("read output directory entry")?;
        if !entry.file_type()?.is_file() {
            return Ok(false);
        }
        let vacant = match entry.file_name().to_str() {
            Some(OUTPUT_LOCK_NAME | PROGRESS_TEMP_NAME) => true,
            Some("features.f32le" | "records.jsonl") => entry.metadata()?.len() == 0,
            _ => false,
        };
        if !vacant {
            return Ok(false);
        }
    }
    Ok(true)
}

fn resume_or_initialize(
    output: &Path,
    progress_path: &Path,
    input_sha256: &str,
    model_sha256: &str,
    adapter_sha256: Option<&str>,
) -> Result<(usize, u64, Option<usize>)> {
    if !progress_path.is_file() {
        // Initialization stops between creating the directory, the streams and
        // the checkpoint. A directory without the checkpoint is initialized
        // only while nothing has been written into it.
        if output.exists() {
            ensure!(
                holds_no_checkpoint_data(output)?,
                "output directory exists without a resumable progress file: {}",
                output.display()
            );
        } else {
            fs::create_dir_all(output).context("create output directory")?;
        }
        File::create(output.join("features.f32le"))?;
        File::create(output.join("records.jsonl"))?;
        write_progress(
            progress_path,
            Progress {
                examples: 0,
                float_values: 0,
                hidden_size: 0,
                records_bytes: 0,
                input_sha256,
                model_sha256,
                adapter_sha256,
            },
        )?;
        return Ok((0, 0, None));
    }

    let progress: Value = serde_json::from_slice(&fs::read(progress_path)?)?;
    let adapter_matches = match adapter_sha256 {
        Some(expected) => {
            progress.get("decision_lora_sha256").and_then(Value::as_str) == Some(expected)
        }
        None => progress
            .get("decision_lora_sha256")
            .is_none_or(Value::is_null),
    };
    ensure!(
        adapter_matches,
        "saved progress decision_lora_sha256 does not match current inputs"
    );
    for (key, expected) in [
        ("input_sha256", input_sha256),
        ("q4_model_sha256", model_sha256),
    ] {
        ensure!(
            progress.get(key).and_then(Value::as_str) == Some(expected),
            "saved progress {key} does not match current inputs"
        );
    }
    let count = progress
        .get("examples")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("progress file has no valid example count"))?
        as usize;
    let float_count = progress
        .get("float_values")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("progress file has no valid float count"))?;
    let records_bytes = progress
        .get("records_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("progress file has no valid records byte count"))?;
    let hidden_size = progress
        .get("hidden_size")
        .and_then(Value::as_u64)
        .filter(|size| *size > 0)
        .map(|size| size as usize);
    let feature_path = output.join("features.f32le");
    let records_path = output.join("records.jsonl");
    ensure!(
        feature_path.is_file() && records_path.is_file(),
        "progress checkpoint files are missing"
    );
    ensure!(
        fs::metadata(&feature_path)?.len() >= float_count * 4,
        "feature stream is shorter than its checkpoint"
    );
    ensure!(
        fs::metadata(&records_path)?.len() >= records_bytes,
        "record stream is shorter than its checkpoint"
    );
    fs::OpenOptions::new()
        .write(true)
        .open(&feature_path)?
        .set_len(float_count * 4)?;
    fs::OpenOptions::new()
        .write(true)
        .open(&records_path)?
        .set_len(records_bytes)?;
    eprintln!("[features] resuming at {count} examples and {float_count} f32 values");
    Ok((count, float_count, hidden_size))
}

fn write_progress(path: &Path, progress: Progress<'_>) -> Result<()> {
    let progress = json!({
        "schema_version": 1,
        "examples": progress.examples,
        "float_values": progress.float_values,
        "hidden_size": progress.hidden_size,
        "records_bytes": progress.records_bytes,
        "input_sha256": progress.input_sha256,
        "q4_model_sha256": progress.model_sha256,
        "decision_lora_sha256": progress.adapter_sha256,
    });
    let temporary = path.with_file_name(PROGRESS_TEMP_NAME);
    fs::write(&temporary, serde_json::to_vec_pretty(&progress)?)?;
    fs::rename(temporary, path).context("atomically write progress checkpoint")
}

fn parse_args() -> Result<Args> {
    let mut values = std::env::args_os().skip(1);
    let mut model = None;
    let mut input = None;
    let mut output = None;
    while let Some(flag) = values.next() {
        let value = values
            .next()
            .ok_or_else(|| anyhow!("missing value for {}", flag.to_string_lossy()))?;
        match flag.to_string_lossy().as_ref() {
            "--model" => model = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--out" => output = Some(PathBuf::from(value)),
            other => return Err(anyhow!("unknown argument {other:?}")),
        }
    }
    Ok(Args {
        model: model.ok_or_else(|| anyhow!("required: --model <model.gguf>"))?,
        input: input.ok_or_else(|| anyhow!("required: --input <rendered.jsonl>"))?,
        output: output.ok_or_else(|| anyhow!("required: --out <new-directory>"))?,
    })
}

fn required_string<'a>(row: &'a Value, field: &str, line: usize) -> Result<&'a str> {
    row.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("line {} is missing string field {field:?}", line + 1))
}

fn row_split(row: &Value, line: usize) -> Result<&'static str> {
    let Some(value) = row.get("split") else {
        return Ok("train");
    };
    match value.as_str() {
        Some("train") => Ok("train"),
        Some("validation") => Ok("validation"),
        Some(split) => Err(anyhow!("line {} has unsupported split {split:?}", line + 1)),
        None => Err(anyhow!(
            "line {} field \"split\" must be a string",
            line + 1
        )),
    }
}

fn required_strings(row: &Value, field: &str, line: usize) -> Result<Vec<String>> {
    row.get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("line {} is missing array field {field:?}", line + 1))?
        .iter()
        .map(|value| {
            value.as_str().map(str::to_owned).ok_or_else(|| {
                anyhow!(
                    "line {} field {field:?} must contain only strings",
                    line + 1
                )
            })
        })
        .collect()
}

/// Copy once into a private temporary file and hash the bytes we will export.
fn snapshot_input(path: &Path) -> Result<(BufReader<File>, String)> {
    let source = File::open(path).context("open input JSONL")?;
    let mut source = BufReader::with_capacity(64 * 1024, source);
    let mut snapshot = tempfile::tempfile().context("create input snapshot")?;
    let mut hasher = Sha256::new();
    loop {
        let bytes = source.fill_buf().context("read input JSONL for snapshot")?;
        if bytes.is_empty() {
            break;
        }
        snapshot.write_all(bytes).context("write input snapshot")?;
        hasher.update(bytes);
        let count = bytes.len();
        source.consume(count);
    }
    snapshot.rewind().context("rewind input snapshot")?;
    Ok((BufReader::new(snapshot), hex::encode(hasher.finalize())))
}

fn sha256_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file =
        File::open(path).with_context(|| format!("open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    let size = file.metadata().map(|metadata| metadata.len()).unwrap_or(0);
    let start = Instant::now();
    let mut next_log = 1024 * 1024 * 1024;
    let mut total = 0u64;
    loop {
        let count = file.read(&mut buffer).context("read file for hashing")?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
        total += count as u64;
        if total >= next_log {
            eprintln!(
                "[features] hashing {}: bytes={total}/{size} elapsed_s={}",
                path.display(),
                start.elapsed().as_secs()
            );
            next_log += 1024 * 1024 * 1024;
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

fn combined_model_sha256(parts: &[(String, String)]) -> String {
    let mut hasher = Sha256::new();
    for (name, digest) in parts {
        hasher.update(name.as_bytes());
        hasher.update([0]);
        hasher.update(digest.as_bytes());
        hasher.update([0]);
    }
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_lock_rejects_another_writer_and_can_be_reacquired() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let output = directory.path().join("features");
        let lock = lock_output(&output)?;
        let locked = lock_output(&output).unwrap_err();
        assert!(locked.to_string().contains("another exporter"));
        drop(lock);
        let _lock = lock_output(&output)?;
        assert!(holds_no_checkpoint_data(&output)?);
        Ok(())
    }

    #[test]
    fn input_snapshot_keeps_the_bytes_it_hashed_after_the_source_changes() -> Result<()> {
        use std::io::Read;

        let directory = tempfile::tempdir()?;
        let input = directory.path().join("examples.jsonl");
        let original = b"{\"sample_id\":\"original\"}\n";
        fs::write(&input, original)?;
        let (mut snapshot, digest) = snapshot_input(&input)?;
        fs::write(&input, b"{\"sample_id\":\"updated\"}\n")?;

        let mut bytes = Vec::new();
        snapshot.read_to_end(&mut bytes)?;
        assert_eq!(bytes, original);
        assert_eq!(digest, hex::encode(Sha256::digest(bytes)));
        Ok(())
    }

    #[test]
    fn row_validation_rejects_malformed_fields_before_model_use() -> Result<()> {
        let valid =
            json!({"prompt": "question", "kind": "choice", "option_lines": ["a"], "label": 0});
        assert_eq!(decode_row(&valid.to_string(), 0)?.split, "train");
        let mut validation = valid.clone();
        validation["split"] = json!("validation");
        assert_eq!(decode_row(&validation.to_string(), 0)?.split, "validation");

        for (field, value, message) in [
            ("prompt", json!(false), "missing string field"),
            ("kind", json!("wrong"), "unsupported kind"),
            ("split", json!(null), "must be a string"),
            ("split", json!(1), "must be a string"),
            ("split", json!("test"), "unsupported split"),
            ("option_lines", json!([]), "has no options"),
            ("option_lines", json!([1]), "must contain only strings"),
            ("label", json!(-1), "no non-negative integer label"),
            ("label", json!(1), "label is outside its option range"),
        ] {
            let mut malformed = valid.clone();
            malformed[field] = value;
            let error = decode_row(&malformed.to_string(), 2)
                .err()
                .expect("invalid row");
            assert!(error.to_string().starts_with("line 3 "));
            assert!(error.to_string().contains(message), "{field}: {error}");
        }
        assert!(validate_context(16, 16, 2).is_ok());
        let error = validate_context(17, 16, 2).unwrap_err();
        assert_eq!(
            error.to_string(),
            "line 3 is 17 tokens, exceeding runtime context 16"
        );
        Ok(())
    }

    #[test]
    fn manifest_publication_distinguishes_publish_and_cleanup_errors() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let output = directory.path();
        let progress_path = output.join("progress.json");
        let manifest_path = output.join("manifest.json");
        fs::write(output.join("features.f32le"), 1.0_f32.to_le_bytes())?;
        fs::write(output.join("records.jsonl"), b"{}\n")?;
        fs::write(&progress_path, b"checkpoint")?;
        let publish = || {
            publish_manifest(
                output,
                Progress {
                    examples: 1,
                    float_values: 1,
                    hidden_size: 1,
                    records_bytes: 3,
                    input_sha256: "input",
                    model_sha256: "model",
                    adapter_sha256: None,
                },
                &[],
                0.0,
            )
        };

        fs::create_dir(&manifest_path)?;
        assert!(publish().is_err());
        assert_eq!(fs::read(&progress_path)?, b"checkpoint");
        fs::remove_dir(&manifest_path)?;

        fs::remove_file(&progress_path)?;
        fs::create_dir(&progress_path)?;
        publish()?;
        let manifest: Value = serde_json::from_slice(&fs::read(manifest_path)?)?;
        assert_eq!(manifest["complete"], true);
        assert_eq!(manifest["records_bytes"], 3);
        assert!(progress_path.is_dir());
        Ok(())
    }

    #[test]
    fn resume_truncates_uncheckpointed_feature_and_record_tails() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let output = directory.path().join("features");
        let progress_path = output.join("progress.json");
        let input_hash = "input";
        let model_hash = "model";
        let adapter_hash = "adapter";

        assert_eq!(
            resume_or_initialize(
                &output,
                &progress_path,
                input_hash,
                model_hash,
                Some(adapter_hash)
            )?,
            (0, 0, None)
        );
        let feature_path = output.join("features.f32le");
        let records_path = output.join("records.jsonl");
        fs::write(&feature_path, [1u8; 16])?;
        fs::write(&records_path, b"one\n")?;
        write_progress(
            &progress_path,
            Progress {
                examples: 1,
                float_values: 4,
                hidden_size: 2,
                records_bytes: 4,
                input_sha256: input_hash,
                model_sha256: model_hash,
                adapter_sha256: Some(adapter_hash),
            },
        )?;
        OpenOptions::new()
            .append(true)
            .open(&feature_path)?
            .write_all(&[9u8; 8])?;
        OpenOptions::new()
            .append(true)
            .open(&records_path)?
            .write_all(b"partial")?;

        assert_eq!(
            resume_or_initialize(
                &output,
                &progress_path,
                input_hash,
                model_hash,
                Some(adapter_hash)
            )?,
            (1, 4, Some(2))
        );
        assert_eq!(fs::metadata(feature_path)?.len(), 16);
        assert_eq!(fs::read(records_path)?, b"one\n");
        Ok(())
    }

    #[test]
    fn resume_refuses_changed_model_or_input_hashes() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let output = directory.path().join("features");
        let progress_path = output.join("progress.json");
        resume_or_initialize(&output, &progress_path, "input", "model", Some("adapter"))?;

        let error = resume_or_initialize(
            &output,
            &progress_path,
            "input",
            "other-model",
            Some("adapter"),
        );
        assert!(error.is_err());
        let error = resume_or_initialize(&output, &progress_path, "input", "model", None);
        assert!(
            error.is_err(),
            "an adapter is not part of the saved identity"
        );
        Ok(())
    }

    #[test]
    fn resume_distinguishes_an_adapter_free_head() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let output = directory.path().join("features");
        let progress_path = output.join("progress.json");
        resume_or_initialize(&output, &progress_path, "input", "model", None)?;
        resume_or_initialize(&output, &progress_path, "input", "model", None)?;
        let error = resume_or_initialize(&output, &progress_path, "input", "model", Some("a"));
        assert!(error.is_err());
        Ok(())
    }

    /// An initialization that stopped before its checkpoint is repeated; a
    /// directory holding anything else is still refused.
    #[test]
    fn resume_repeats_an_interrupted_initialization_only_in_a_vacant_directory() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let output = directory.path().join("features");
        let progress_path = output.join("progress.json");
        fs::create_dir_all(&output)?;
        File::create(output.join("features.f32le"))?;
        let temporary_progress = output.join(PROGRESS_TEMP_NAME);
        fs::write(&temporary_progress, b"{\"schema_version\":")?;
        assert_eq!(
            resume_or_initialize(&output, &progress_path, "input", "model", None)?,
            (0, 0, None)
        );
        assert!(progress_path.is_file());
        assert!(!temporary_progress.exists());

        let unrelated = directory.path().join("unrelated");
        fs::create_dir_all(&unrelated)?;
        fs::write(unrelated.join("notes.txt"), "keep")?;
        assert!(
            resume_or_initialize(
                &unrelated,
                &unrelated.join("progress.json"),
                "input",
                "model",
                None
            )
            .is_err()
        );
        assert_eq!(fs::read_to_string(unrelated.join("notes.txt"))?, "keep");
        Ok(())
    }

    /// A split model reached through symlinks opens its resolved shards, and
    /// the runtime looks for the adapter beside the first of those.
    #[cfg(unix)]
    #[test]
    fn adapter_identity_follows_the_first_opened_part() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let blobs = directory.path().join("blobs");
        let snapshot = directory.path().join("snapshot");
        fs::create_dir_all(&blobs)?;
        fs::create_dir_all(&snapshot)?;
        for part in ["00001", "00002"] {
            let name = format!("bighead-{part}-of-00002.gguf");
            let blob = blobs.join(&name);
            fs::write(&blob, b"")?;
            std::os::unix::fs::symlink(&blob, snapshot.join(&name))?;
        }
        let beside_the_name = snapshot.join("bighead-00001-of-00002.lora.gguf");
        fs::write(&beside_the_name, "beside the name")?;
        let first = snapshot.join("bighead-00001-of-00002.gguf");
        let parts = model_parts_as_named(&first)?;
        assert_eq!(parts.len(), 2);
        let blobs = fs::canonicalize(&blobs)?;
        assert_eq!(
            adapter_loaded_by_runtime(&parts),
            blobs.join("bighead-00001-of-00002.lora.gguf")
        );
        assert_ne!(adapter_loaded_by_runtime(&parts), beside_the_name);
        Ok(())
    }
}
