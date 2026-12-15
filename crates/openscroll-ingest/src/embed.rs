//! Stage 01C: In-process multilingual text embeddings.
//!
//! Provides a pure-Rust [`OnnxBgeM3Embedder`] wrapping `tokenizers` + `ort`
//! (dynamically loaded ONNX Runtime, INT8 BGE-M3 model) together with pure
//! tensor packing / pooling helpers and a deterministic offline
//! [`HashProjectionEmbedder`] for tests and smoke checks.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use openscroll_core::geo::is_word_char;
use openscroll_core::vector::l2_normalize_in_place as core_l2_normalize;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef};
use tokenizers::Tokenizer;
use tokenizers::tokenizer::Encoding;
use tokenizers::utils::truncation::TruncationParams;
use xxhash_rust::xxh3::xxh3_64_with_seed;

/// BGE-M3 dense embedding dimensionality.
pub const BGE_M3_EMBEDDING_DIM: usize = 1024;
/// Default maximum token sequence length fed to BGE-M3.
pub const DEFAULT_MAX_SEQ_LEN: usize = 512;

/// Lightweight manual error type for embedding operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedError {
    Io(String),
    Tokenizer(String),
    Runtime(String),
    ModelOutput(String),
    InvalidConfig(String),
}

impl fmt::Display for EmbedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "embedding I/O error: {msg}"),
            Self::Tokenizer(msg) => write!(f, "embedding tokenizer error: {msg}"),
            Self::Runtime(msg) => write!(f, "embedding runtime error: {msg}"),
            Self::ModelOutput(msg) => write!(f, "embedding model output error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "embedding configuration error: {msg}"),
        }
    }
}

impl std::error::Error for EmbedError {}

/// Pooling strategy used to collapse token-level hidden states into one vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolingStrategy {
    /// First token (`last_hidden_state[:, 0, :]`), the BGE-M3 default.
    #[default]
    Cls,
    /// Attention-mask-weighted mean over all tokens.
    Mean,
}

/// Common interface for any text embedder (ONNX BGE-M3 or offline hashing).
pub trait TextEmbedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError>;

    fn embed_one(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let mut batch = self.embed_batch(&[text])?;
        batch
            .pop()
            .ok_or_else(|| EmbedError::ModelOutput("embed_batch returned no vectors".to_string()))
    }
}

/// Dense `[batch, seq_len]` tensors packed from tokenizer encodings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBatch {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub batch_size: usize,
    pub seq_len: usize,
}

/// Pack variable-length encodings into flat padded tensors sized to the
/// longest sequence in the batch, clamped to `max_seq_len`.
pub fn pack_batch_inputs(
    encodings: &[Encoding],
    max_seq_len: usize,
    pad_token_id: i64,
) -> PackedBatch {
    let batch_size = encodings.len();
    let longest = encodings.iter().map(Encoding::len).max().unwrap_or(0);
    let seq_len = longest.min(max_seq_len);

    let mut input_ids = Vec::with_capacity(batch_size * seq_len);
    let mut attention_mask = Vec::with_capacity(batch_size * seq_len);

    for encoding in encodings {
        let ids = encoding.get_ids();
        let mask = encoding.get_attention_mask();
        let valid_len = ids.len().min(seq_len);

        for (offset, &id) in ids.iter().take(valid_len).enumerate() {
            input_ids.push(i64::from(id));
            attention_mask.push(mask.get(offset).copied().map_or(1, i64::from));
        }

        let pad_count = seq_len - valid_len;
        if pad_count > 0 {
            let new_ids_len = input_ids.len() + pad_count;
            input_ids.resize(new_ids_len, pad_token_id);
            let new_mask_len = attention_mask.len() + pad_count;
            attention_mask.resize(new_mask_len, 0);
        }
    }

    PackedBatch {
        input_ids,
        attention_mask,
        batch_size,
        seq_len,
    }
}

/// L2-normalize a vector in place. Zero-norm (or non-finite) rows become all
/// zeros instead of producing NaNs.
fn l2_normalize_in_place(values: &mut [f32]) {
    if !core_l2_normalize(values) {
        values.fill(0.0);
    }
}

/// Pool a `[batch, seq_len, hidden_dim]` hidden-state tensor into
/// L2-normalized `[batch, hidden_dim]` embeddings.
pub fn pool_and_normalize(
    hidden: &[f32],
    attention_mask: &[i64],
    batch_size: usize,
    seq_len: usize,
    hidden_dim: usize,
    pooling: PoolingStrategy,
) -> Result<Vec<Vec<f32>>, EmbedError> {
    if hidden_dim == 0 {
        return Err(EmbedError::InvalidConfig(
            "hidden_dim must be greater than zero".to_string(),
        ));
    }

    let mask_len = batch_size
        .checked_mul(seq_len)
        .ok_or_else(|| EmbedError::ModelOutput("attention mask dimensions overflow".to_string()))?;
    if attention_mask.len() != mask_len {
        return Err(EmbedError::ModelOutput(format!(
            "attention_mask length {} does not match batch_size * seq_len = {mask_len}",
            attention_mask.len()
        )));
    }

    let expected_hidden = mask_len
        .checked_mul(hidden_dim)
        .ok_or_else(|| EmbedError::ModelOutput("hidden-state dimensions overflow".to_string()))?;
    if hidden.len() != expected_hidden {
        return Err(EmbedError::ModelOutput(format!(
            "hidden-state length {} does not match expected {expected_hidden} (batch_size={batch_size}, seq_len={seq_len}, hidden_dim={hidden_dim})",
            hidden.len()
        )));
    }

    if seq_len == 0 {
        return Ok(vec![vec![0.0_f32; hidden_dim]; batch_size]);
    }

    let batch_stride = seq_len * hidden_dim;
    let mut outputs = Vec::with_capacity(batch_size);

    for (batch_index, batch_hidden) in hidden.chunks_exact(batch_stride).enumerate() {
        let mut vector = match pooling {
            PoolingStrategy::Cls => batch_hidden[..hidden_dim].to_vec(),
            PoolingStrategy::Mean => {
                let mask_chunk =
                    &attention_mask[batch_index * seq_len..(batch_index + 1) * seq_len];
                let mut sum = vec![0.0_f32; hidden_dim];
                let mut weight_sum = 0.0_f32;
                for (mask_value, row) in mask_chunk
                    .iter()
                    .copied()
                    .zip(batch_hidden.chunks_exact(hidden_dim))
                {
                    if mask_value <= 0 {
                        continue;
                    }
                    let weight = mask_value as f32;
                    weight_sum += weight;
                    for (acc, &value) in sum.iter_mut().zip(row) {
                        *acc += value * weight;
                    }
                }
                if weight_sum > 0.0 {
                    for value in sum.iter_mut() {
                        *value /= weight_sum;
                    }
                }
                sum
            }
        };
        l2_normalize_in_place(&mut vector);
        outputs.push(vector);
    }

    Ok(outputs)
}

/// Combine a headline and lead body into clean embedding text, collapsing
/// whitespace runs and truncating at a UTF-8 scalar boundary to at most
/// `max_chars` characters.
pub fn prepare_article_text(title: &str, body_text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }

    let capacity = max_chars.min(
        title
            .len()
            .saturating_add(body_text.len())
            .saturating_add(1),
    );
    let mut out = String::with_capacity(capacity);
    let used_title = push_normalized_limited(&mut out, title, max_chars);

    let body_has_content = body_text.chars().any(|ch| !ch.is_whitespace());
    if used_title > 0 && used_title < max_chars && body_has_content {
        out.push('\n');
        let remaining = max_chars - used_title - 1;
        if remaining > 0 {
            push_normalized_limited(&mut out, body_text, remaining);
        }
    } else if used_title == 0 && body_has_content {
        push_normalized_limited(&mut out, body_text, max_chars);
    }

    out
}

/// Append collapsed single-line text up to `limit_chars` characters and
/// return how many characters were appended.
fn push_normalized_limited(out: &mut String, text: &str, limit_chars: usize) -> usize {
    let mut written = 0usize;
    let mut pending_space = false;
    let mut has_content = false;

    for ch in text.chars() {
        if ch.is_whitespace() {
            if has_content {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if written + 2 > limit_chars {
                break;
            }
            out.push(' ');
            out.push(ch);
            written += 2;
            pending_space = false;
        } else {
            if written >= limit_chars {
                break;
            }
            out.push(ch);
            written += 1;
        }
        has_content = true;
    }

    written
}

fn runtime_error(err: impl fmt::Display) -> EmbedError {
    EmbedError::Runtime(err.to_string())
}

/// Process-wide ONNX Runtime environment cache. `ort` allows only one
/// environment per process, so every embedder shares it.
static ORT_ENVIRONMENT: Mutex<Option<ort::environment::Environment>> = Mutex::new(None);

fn load_environment(
    dylib_path: Option<&Path>,
) -> Result<ort::environment::Environment, EmbedError> {
    let mut guard: MutexGuard<'_, Option<ort::environment::Environment>> =
        ORT_ENVIRONMENT.lock().map_err(|_| {
            EmbedError::Runtime("ONNX Runtime environment lock was poisoned".to_string())
        })?;
    if let Some(environment) = guard.as_ref() {
        return Ok(environment.clone());
    }

    let builder = match dylib_path {
        Some(path) => ort::init_from(path).map_err(|err| {
            EmbedError::Runtime(format!(
                "failed to load ONNX Runtime dylib from {}: {err}",
                path.display()
            ))
        })?,
        None => ort::init(),
    };
    let environment = builder
        .build()
        .map_err(|err| EmbedError::Runtime(format!("failed to initialize ONNX Runtime: {err}")))?;
    *guard = Some(environment.clone());
    Ok(environment)
}

/// Configuration for loading an INT8 BGE-M3 ONNX model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxBgeM3Config {
    pub model_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub dylib_path: Option<PathBuf>,
    pub max_seq_len: usize,
    pub pooling: PoolingStrategy,
    pub intra_threads: usize,
}

/// In-process BGE-M3 ONNX embedder.
pub struct OnnxBgeM3Embedder {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    max_seq_len: usize,
    pooling: PoolingStrategy,
    pad_token_id: i64,
    model_has_token_type_ids: bool,
    dim: usize,
}

impl OnnxBgeM3Embedder {
    /// Load the tokenizer and ONNX model described by `config`.
    pub fn from_config(config: OnnxBgeM3Config) -> Result<Self, EmbedError> {
        if config.max_seq_len == 0 {
            return Err(EmbedError::InvalidConfig(
                "max_seq_len must be greater than zero".to_string(),
            ));
        }
        if !config.tokenizer_path.is_file() {
            return Err(EmbedError::Io(format!(
                "tokenizer file not found: {}",
                config.tokenizer_path.display()
            )));
        }
        if !config.model_path.is_file() {
            return Err(EmbedError::Io(format!(
                "ONNX model file not found: {}",
                config.model_path.display()
            )));
        }

        let mut tokenizer = Tokenizer::from_file(&config.tokenizer_path)
            .map_err(|err| EmbedError::Tokenizer(err.to_string()))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: config.max_seq_len,
                ..TruncationParams::default()
            }))
            .map_err(|err| EmbedError::Tokenizer(err.to_string()))?;
        tokenizer.with_padding(None);

        let pad_token_id = resolve_pad_token_id(&tokenizer);
        let environment = load_environment(config.dylib_path.as_deref())?;
        let threads = config.intra_threads.max(1);
        let mut builder = Session::builder(&environment).map_err(runtime_error)?;
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(runtime_error)?;
        builder = builder.with_intra_threads(threads).map_err(runtime_error)?;
        let session = builder
            .commit_from_file(&config.model_path)
            .map_err(|err| {
                EmbedError::Runtime(format!(
                    "failed to load ONNX model {}: {err}",
                    config.model_path.display()
                ))
            })?;

        let input_names: Vec<&str> = session.inputs().iter().map(|input| input.name()).collect();
        let has_input_ids = input_names.contains(&"input_ids");
        let has_attention_mask = input_names.contains(&"attention_mask");
        if !has_input_ids || !has_attention_mask {
            return Err(EmbedError::InvalidConfig(format!(
                "model must declare input_ids and attention_mask inputs; found {input_names:?}"
            )));
        }
        let model_has_token_type_ids = input_names.contains(&"token_type_ids");

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
            max_seq_len: config.max_seq_len,
            pooling: config.pooling,
            pad_token_id,
            model_has_token_type_ids,
            dim: BGE_M3_EMBEDDING_DIM,
        })
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[inline]
    pub fn pooling(&self) -> PoolingStrategy {
        self.pooling
    }
}

impl TextEmbedder for OnnxBgeM3Embedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|err| EmbedError::Tokenizer(err.to_string()))?;
        let packed = pack_batch_inputs(&encodings, self.max_seq_len, self.pad_token_id);
        if packed.seq_len == 0 {
            return Err(EmbedError::ModelOutput(
                "tokenizer produced empty sequences for the whole batch".to_string(),
            ));
        }

        let batch_size = packed.batch_size;
        let seq_len = packed.seq_len;
        let shape = [batch_size, seq_len];

        let input_ids_tensor = TensorRef::from_array_view((shape, packed.input_ids.as_slice()))
            .map_err(runtime_error)?;
        let attention_mask_tensor =
            TensorRef::from_array_view((shape, packed.attention_mask.as_slice()))
                .map_err(runtime_error)?;
        let type_ids = if self.model_has_token_type_ids {
            Some(pack_token_type_ids(&encodings, seq_len))
        } else {
            None
        };

        let outputs = {
            let mut session = self
                .session
                .lock()
                .map_err(|_| EmbedError::Runtime("ONNX session mutex was poisoned".to_string()))?;

            let inputs = if let Some(type_ids) = type_ids.as_deref() {
                let type_ids_tensor =
                    TensorRef::from_array_view((shape, type_ids)).map_err(runtime_error)?;
                ort::inputs![
                    "input_ids" => input_ids_tensor,
                    "attention_mask" => attention_mask_tensor,
                    "token_type_ids" => type_ids_tensor,
                ]
            } else {
                ort::inputs![
                    "input_ids" => input_ids_tensor,
                    "attention_mask" => attention_mask_tensor,
                ]
            };
            let outputs = session
                .run(inputs)
                .map_err(|err| EmbedError::Runtime(format!("ONNX inference failed: {err}")))?;

            extract_first_float_output(&outputs)?
        };

        let (dims, data) = outputs;
        let output_batch = usize::try_from(dims.first().copied().unwrap_or(-1))
            .map_err(|_| EmbedError::ModelOutput(format!("invalid batch dimension: {dims:?}")))?;
        if output_batch != batch_size {
            return Err(EmbedError::ModelOutput(format!(
                "model returned batch size {output_batch}, expected {batch_size}"
            )));
        }

        match dims.as_slice() {
            [_batch, out_seq, out_dim] => {
                let out_seq = usize::try_from(*out_seq).map_err(|_| {
                    EmbedError::ModelOutput(format!("invalid sequence dimension: {dims:?}"))
                })?;
                let out_dim = usize::try_from(*out_dim).map_err(|_| {
                    EmbedError::ModelOutput(format!("invalid hidden dimension: {dims:?}"))
                })?;
                if out_dim != self.dim {
                    return Err(EmbedError::ModelOutput(format!(
                        "model returned hidden dim {out_dim}, expected {}",
                        self.dim
                    )));
                }
                pool_and_normalize(
                    &data,
                    &packed.attention_mask,
                    batch_size,
                    out_seq,
                    out_dim,
                    self.pooling,
                )
            }
            [_batch, out_dim] => {
                let out_dim = usize::try_from(*out_dim).map_err(|_| {
                    EmbedError::ModelOutput(format!("invalid hidden dimension: {dims:?}"))
                })?;
                if out_dim != self.dim {
                    return Err(EmbedError::ModelOutput(format!(
                        "model returned hidden dim {out_dim}, expected {}",
                        self.dim
                    )));
                }
                let expected = batch_size.checked_mul(out_dim).ok_or_else(|| {
                    EmbedError::ModelOutput("output dimensions overflow".to_string())
                })?;
                if data.len() != expected {
                    return Err(EmbedError::ModelOutput(format!(
                        "output tensor contains {} values, expected {expected}",
                        data.len()
                    )));
                }
                let mut embeddings = Vec::with_capacity(batch_size);
                for row in data.chunks_exact(out_dim) {
                    let mut vector = row.to_vec();
                    l2_normalize_in_place(&mut vector);
                    embeddings.push(vector);
                }
                Ok(embeddings)
            }
            _ => Err(EmbedError::ModelOutput(format!(
                "expected 2D or 3D embedding output, got shape {dims:?}"
            ))),
        }
    }
}

fn resolve_pad_token_id(tokenizer: &Tokenizer) -> i64 {
    tokenizer
        .token_to_id("<pad>")
        .or_else(|| tokenizer.token_to_id("[PAD]"))
        .map_or_else(
            || tokenizer.get_padding().map_or(0, |p| i64::from(p.pad_id)),
            i64::from,
        )
}

fn pack_token_type_ids(encodings: &[Encoding], seq_len: usize) -> Vec<i64> {
    let mut out = Vec::with_capacity(encodings.len() * seq_len);
    for encoding in encodings {
        let type_ids = encoding.get_type_ids();
        let valid_len = type_ids.len().min(seq_len);
        for &type_id in type_ids.iter().take(valid_len) {
            out.push(i64::from(type_id));
        }
        let pad_count = seq_len - valid_len;
        if pad_count > 0 {
            let new_len = out.len() + pad_count;
            out.resize(new_len, 0);
        }
    }
    out
}

type ExtractedOutput = (Vec<i64>, Vec<f32>);

fn extract_first_float_output(
    outputs: &ort::session::SessionOutputs<'_>,
) -> Result<ExtractedOutput, EmbedError> {
    for index in 0..outputs.len() {
        let value = &outputs[index];
        let Some(element_type) = value.dtype().tensor_type() else {
            continue;
        };
        match element_type {
            TensorElementType::Float32 => {
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|err| EmbedError::ModelOutput(err.to_string()))?;
                return Ok((shape.to_vec(), data.to_vec()));
            }
            TensorElementType::Float64 => {
                let (shape, data) = value
                    .try_extract_tensor::<f64>()
                    .map_err(|err| EmbedError::ModelOutput(err.to_string()))?;
                let data = data.iter().map(|&value| value as f32).collect();
                return Ok((shape.to_vec(), data));
            }
            TensorElementType::Float16 | TensorElementType::Bfloat16 => {
                return Err(EmbedError::ModelOutput(format!(
                    "unsupported floating-point output tensor type: {element_type:?}"
                )));
            }
            _ => {}
        }
    }
    Err(EmbedError::ModelOutput(
        "ONNX model returned no floating-point output tensor".to_string(),
    ))
}

const WORD_FEATURE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const TRIGRAM_FEATURE_SEED: u64 = 0xC2B2_AE3D_27D4_EB4F;
const WORD_FEATURE_WEIGHT: f32 = 1.0;
const TRIGRAM_FEATURE_WEIGHT: f32 = 0.35;

const HASH_STOPWORDS: &[&str] = &[
    "a", "after", "amid", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "had",
    "has", "have", "in", "into", "is", "it", "of", "on", "or", "over", "said", "says", "that",
    "the", "these", "this", "those", "to", "under", "was", "were", "will", "with",
];

/// Deterministic hashing embedder that needs no model download. Suitable for
/// offline tests and smoke checks; real clustering uses [`OnnxBgeM3Embedder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashProjectionEmbedder {
    dim: usize,
}

impl Default for HashProjectionEmbedder {
    fn default() -> Self {
        Self::new(BGE_M3_EMBEDDING_DIM)
    }
}

impl HashProjectionEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim }
    }

    fn embed_into(&self, text: &str, acc: &mut [f32]) {
        let mut word = String::new();
        for ch in text.chars() {
            if is_word_char(ch) {
                for lower in ch.to_lowercase() {
                    word.push(lower);
                }
            } else if !word.is_empty() {
                project_word(&word, acc);
                word.clear();
            }
        }
        if !word.is_empty() {
            project_word(&word, acc);
        }
    }
}

impl TextEmbedder for HashProjectionEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if self.dim == 0 {
            return Err(EmbedError::InvalidConfig(
                "embedding dimension must be greater than zero".to_string(),
            ));
        }
        let mut results = Vec::with_capacity(texts.len());
        for &text in texts {
            let mut vector = vec![0.0_f32; self.dim];
            self.embed_into(text, &mut vector);
            l2_normalize_in_place(&mut vector);
            results.push(vector);
        }
        Ok(results)
    }
}

fn add_hashed_feature(acc: &mut [f32], hash: u64, weight: f32) {
    if acc.is_empty() {
        return;
    }
    let index = (hash as usize) % acc.len();
    let sign = if (hash >> 63) == 0 { 1.0 } else { -1.0 };
    acc[index] += sign * weight;
}

fn project_word(word: &str, acc: &mut [f32]) {
    if word.is_empty() || HASH_STOPWORDS.binary_search(&word).is_ok() {
        return;
    }

    let word_hash = xxh3_64_with_seed(word.as_bytes(), WORD_FEATURE_SEED);
    add_hashed_feature(acc, word_hash, WORD_FEATURE_WEIGHT);

    let mut window = ['\0'; 3];
    let mut count = 0usize;
    for ch in word.chars() {
        if count < 3 {
            window[count] = ch;
            count += 1;
            if count == 3 {
                project_char_trigram(&window, acc);
            }
        } else {
            window[0] = window[1];
            window[1] = window[2];
            window[2] = ch;
            project_char_trigram(&window, acc);
        }
    }
}

fn project_char_trigram(window: &[char; 3], acc: &mut [f32]) {
    let mut buffer = [0u8; 12];
    let mut len = 0usize;
    for &ch in window {
        let written = ch.encode_utf8(&mut buffer[len..]).len();
        len += written;
    }
    let hash = xxh3_64_with_seed(&buffer[..len], TRIGRAM_FEATURE_SEED);
    add_hashed_feature(acc, hash, TRIGRAM_FEATURE_WEIGHT);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

    const ENGLISH_HEADLINE: &str =
        "RBI cuts repo rate by 25 basis points to 6.00 percent for home loans";
    const DEVANAGARI_HEADLINE: &str = "आरबीआई ने रेपो दर 25 आधार अंक घटाकर 6.00 प्रतिशत की";
    const TAMIL_HEADLINE: &str = "தமிழ்நாட்டில் வங்கிகள் வட்டி விகிதத்தை 25 அடிப்படை புள்ளிகள் குறைத்தன";

    fn build_test_tokenizer() -> Tokenizer {
        let vocab = [
            ("[PAD]", 0_u32),
            ("[UNK]", 1),
            ("rbi", 2),
            ("cuts", 3),
            ("repo", 4),
            ("rate", 5),
            ("india", 6),
            ("chennai", 7),
            ("water", 8),
            ("reservoir", 9),
            ("rise", 10),
            ("monsoon", 11),
            ("rains", 12),
        ]
        .into_iter()
        .map(|(word, id)| (word.to_string(), id))
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .build()
            .expect("word-level model builds");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        tokenizer
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn norm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    #[test]
    fn pack_batch_inputs_pads_to_longest_sequence() {
        let tokenizer = build_test_tokenizer();
        let encodings = tokenizer
            .encode_batch(vec!["rbi cuts", "rbi cuts repo rate", "chennai"], true)
            .expect("encoding succeeds");

        let packed = pack_batch_inputs(&encodings, 512, 0);
        assert_eq!(packed.batch_size, 3);
        assert_eq!(packed.seq_len, 4);
        assert_eq!(packed.input_ids.len(), 12);
        assert_eq!(packed.attention_mask.len(), 12);

        assert_eq!(
            packed.input_ids,
            vec![
                2, 3, 0, 0, // "rbi cuts"
                2, 3, 4, 5, // "rbi cuts repo rate"
                7, 0, 0, 0, // "chennai"
            ]
        );
        assert_eq!(
            packed.attention_mask,
            vec![1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
        );
    }

    #[test]
    fn pack_batch_inputs_truncates_at_max_seq_len() {
        let tokenizer = build_test_tokenizer();
        let encodings = tokenizer
            .encode_batch(vec!["rbi cuts repo rate india", "chennai water"], true)
            .expect("encoding succeeds");

        let packed = pack_batch_inputs(&encodings, 3, 99);
        assert_eq!(packed.batch_size, 2);
        assert_eq!(packed.seq_len, 3);
        assert_eq!(packed.input_ids, vec![2, 3, 4, 7, 8, 99]);
        assert_eq!(packed.attention_mask, vec![1, 1, 1, 1, 1, 0]);
    }

    #[test]
    fn pack_batch_inputs_handles_empty_batches_and_sequences() {
        let empty = pack_batch_inputs(&[], 512, 0);
        assert_eq!(
            empty,
            PackedBatch {
                input_ids: Vec::new(),
                attention_mask: Vec::new(),
                batch_size: 0,
                seq_len: 0,
            }
        );

        let tokenizer = build_test_tokenizer();
        let encodings = tokenizer.encode_batch(vec![""], true).expect("encodes");
        let packed = pack_batch_inputs(&encodings, 512, 0);
        assert_eq!(packed.batch_size, 1);
        assert_eq!(packed.seq_len, 0);
        assert!(packed.input_ids.is_empty());
        assert!(packed.attention_mask.is_empty());

        let zero_cap = pack_batch_inputs(
            &tokenizer
                .encode_batch(vec!["rbi cuts"], true)
                .expect("encodes"),
            0,
            0,
        );
        assert_eq!(zero_cap.seq_len, 0);
        assert!(zero_cap.input_ids.is_empty());
    }

    #[test]
    fn pool_and_normalize_cls_matches_hand_computed_values() {
        // batch 0: token 0 = [3, 4], token 1 = [1, 1]
        // batch 1: token 0 = [0, 5], token 1 = [1, 0] (masked out)
        let hidden = vec![3.0, 4.0, 1.0, 1.0, 0.0, 5.0, 1.0, 0.0];
        let mask = vec![1, 1, 1, 0];
        let pooled = pool_and_normalize(&hidden, &mask, 2, 2, 2, PoolingStrategy::Cls)
            .expect("pooling succeeds");

        assert_eq!(pooled.len(), 2);
        assert!((pooled[0][0] - 0.6).abs() < 1e-6);
        assert!((pooled[0][1] - 0.8).abs() < 1e-6);
        assert!((pooled[1][0] - 0.0).abs() < 1e-6);
        assert!((pooled[1][1] - 1.0).abs() < 1e-6);
        for row in &pooled {
            assert!((norm(row) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn pool_and_normalize_mean_respects_attention_mask() {
        let hidden = vec![3.0, 4.0, 1.0, 1.0, 0.0, 5.0, 1.0, 0.0];
        let mask = vec![1, 1, 1, 0];
        let pooled = pool_and_normalize(&hidden, &mask, 2, 2, 2, PoolingStrategy::Mean)
            .expect("pooling succeeds");

        // batch 0 mean = ([3,4] + [1,1]) / 2 = [2, 2.5]
        let expected_norm = (2.0_f32 * 2.0 + 2.5 * 2.5).sqrt();
        assert!((pooled[0][0] - 2.0 / expected_norm).abs() < 1e-6);
        assert!((pooled[0][1] - 2.5 / expected_norm).abs() < 1e-6);
        // batch 1 mean over only token 0 = [0, 5]
        assert!((pooled[1][0] - 0.0).abs() < 1e-6);
        assert!((pooled[1][1] - 1.0).abs() < 1e-6);
        for row in &pooled {
            assert!((norm(row) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn pool_and_normalize_zero_norm_and_empty_masks_are_safe() {
        let hidden = vec![0.0_f32; 12];
        let mask = vec![0, 0, 0, 0, 0, 0];
        for pooling in [PoolingStrategy::Cls, PoolingStrategy::Mean] {
            let pooled = pool_and_normalize(&hidden, &mask, 2, 3, 2, pooling)
                .expect("zero-norm rows pool safely");
            assert_eq!(pooled.len(), 2);
            for row in &pooled {
                assert_eq!(row.len(), 2);
                assert!(row.iter().all(|value| *value == 0.0 && value.is_finite()));
                assert_eq!(norm(row), 0.0);
            }
        }

        let empty_seq = pool_and_normalize(&[], &[], 2, 0, 3, PoolingStrategy::Cls)
            .expect("zero-length sequence is safe");
        assert_eq!(empty_seq, vec![vec![0.0; 3], vec![0.0; 3]]);
    }

    #[test]
    fn pool_and_normalize_rejects_dimension_mismatches() {
        let hidden = vec![1.0_f32; 8];
        let mask = vec![1, 1];

        let wrong_hidden = pool_and_normalize(&hidden[..7], &mask, 1, 2, 4, PoolingStrategy::Cls);
        assert!(matches!(wrong_hidden, Err(EmbedError::ModelOutput(_))));

        let wrong_mask = pool_and_normalize(&hidden, &mask[..1], 1, 2, 4, PoolingStrategy::Cls);
        assert!(matches!(wrong_mask, Err(EmbedError::ModelOutput(_))));

        let zero_dim = pool_and_normalize(&[], &[], 1, 0, 0, PoolingStrategy::Cls);
        assert!(matches!(zero_dim, Err(EmbedError::InvalidConfig(_))));
    }

    #[test]
    fn prepare_article_text_collapses_whitespace_and_joins_title_body() {
        let prepared = prepare_article_text(
            "  RBI   cuts repo rate \n",
            "  The Monetary   Policy Committee\n\ncut the rate by 25 bps.  ",
            200,
        );
        assert_eq!(
            prepared,
            "RBI cuts repo rate\nThe Monetary Policy Committee cut the rate by 25 bps."
        );

        assert_eq!(prepare_article_text("Title only", "   ", 100), "Title only");
        assert_eq!(prepare_article_text("   ", "Body only", 100), "Body only");
        assert_eq!(prepare_article_text("", "", 100), "");
        assert_eq!(prepare_article_text("Hello", "World", 0), "");

        let limited = prepare_article_text("Hello world", "Second sentence", 5);
        assert_eq!(limited, "Hello");
        assert!(limited.chars().count() <= 5);
    }

    #[test]
    fn prepare_article_text_truncates_on_utf8_char_boundaries() {
        let full = "आरबीआई₹25\nதமிழ்நாடு";
        let full_chars: Vec<char> = full.chars().collect();
        assert_eq!(prepare_article_text("आरबीआई₹25", "தமிழ்நாடு", 100), full);

        for limit in 0..=full_chars.len() {
            let prepared = prepare_article_text("आरबीआई₹25", "தமிழ்நாடு", limit);
            let expected: String = full_chars.iter().take(limit).collect();
            assert_eq!(prepared, expected, "limit={limit}");
            assert!(prepared.chars().count() <= limit);
            assert!(prepared.is_char_boundary(prepared.len()));
        }

        // A cut inside the multi-byte Devanagari word must not panic or produce
        // replacement characters; it is a strict char-boundary prefix.
        let cut = prepare_article_text("आरबीआई", "", 3);
        assert_eq!(cut, "आरब");
        assert!(cut.len() > cut.chars().count());
    }

    #[test]
    fn hash_embedder_is_unit_norm_deterministic_and_empty_safe() {
        let embedder = HashProjectionEmbedder::default();
        assert_eq!(embedder.dim(), BGE_M3_EMBEDDING_DIM);

        let vector = embedder.embed_one(ENGLISH_HEADLINE).expect("embeds");
        assert_eq!(vector.len(), BGE_M3_EMBEDDING_DIM);
        assert!((norm(&vector) - 1.0).abs() < 1e-5);

        let batch = embedder
            .embed_batch(&[ENGLISH_HEADLINE, DEVANAGARI_HEADLINE, TAMIL_HEADLINE])
            .expect("batch embeds");
        assert_eq!(batch.len(), 3);
        for row in &batch {
            assert_eq!(row.len(), BGE_M3_EMBEDDING_DIM);
            assert!((norm(row) - 1.0).abs() < 1e-5);
        }
        assert_eq!(batch[0], vector);

        let second_run = HashProjectionEmbedder::new(BGE_M3_EMBEDDING_DIM)
            .embed_one(ENGLISH_HEADLINE)
            .expect("embeds");
        assert_eq!(vector, second_run);

        let empty = embedder.embed_one("   ").expect("empty text is safe");
        assert_eq!(empty.len(), BGE_M3_EMBEDDING_DIM);
        assert!(empty.iter().all(|value| *value == 0.0 && value.is_finite()));
        assert_eq!(norm(&empty), 0.0);

        let custom = HashProjectionEmbedder::new(64);
        let custom_vec = custom.embed_one("rbi repo rate").expect("embeds");
        assert_eq!(custom_vec.len(), 64);
        assert!((norm(&custom_vec) - 1.0).abs() < 1e-5);

        let zero_dim = HashProjectionEmbedder::new(0).embed_one("text");
        assert!(matches!(zero_dim, Err(EmbedError::InvalidConfig(_))));

        let trait_object: &dyn TextEmbedder = &embedder;
        assert_eq!(trait_object.embed_batch(&[]).expect("empty batch").len(), 0);
    }

    #[test]
    fn hash_embedder_near_duplicates_are_similar_and_unrelated_are_not() {
        let embedder = HashProjectionEmbedder::default();
        let famous = [
            ENGLISH_HEADLINE,
            "Reserve Bank of India cuts repo rate by 25 basis points to 6.00 percent for home loans",
            "RBI cut repo rate by 25 basis points to 6.00 percent for home loans",
            DEVANAGARI_HEADLINE,
            "भारतीय रिजर्व बैंक ने रेपो दर 25 आधार अंक घटाकर 6.00 प्रतिशत की",
            TAMIL_HEADLINE,
            "தமிழ்நாட்டில் வங்கிகள் வட்டி விகிதத்தை குறைத்தன",
            "ಕರ್ನಾಟಕದಲ್ಲಿ ಬೆಂಗಳೂರು ನೀರು ಸರಬರಾಜು ಮತ್ತು ಮಳೆ ಎಚ್ಚರಿಕೆ",
            "ಬೆಂಗಳೂರು ನೀರು ಸರಬರಾಜು ಮತ್ತು ಮಳೆ ಎಚ್ಚರಿಕೆ ಕರ್ನಾಟಕದಲ್ಲಿ",
        ];
        let vectors = embedder.embed_batch(&famous).expect("embeds");
        assert!(cosine(&vectors[0], &vectors[0]) > 0.999);
        assert!(
            cosine(&vectors[0], &vectors[1]) > 0.75,
            "English near-duplicate cosine={}",
            cosine(&vectors[0], &vectors[1])
        );
        assert!(
            cosine(&vectors[0], &vectors[2]) > 0.85,
            "English variant cosine={}",
            cosine(&vectors[0], &vectors[2])
        );
        assert!(
            cosine(&vectors[3], &vectors[4]) > 0.75,
            "Devanagari near-duplicate cosine={}",
            cosine(&vectors[3], &vectors[4])
        );
        assert!(
            cosine(&vectors[5], &vectors[6]) > 0.75,
            "Tamil near-duplicate cosine={}",
            cosine(&vectors[5], &vectors[6])
        );
        assert!(
            cosine(&vectors[7], &vectors[8]) > 0.85,
            "Kannada near-duplicate cosine={}",
            cosine(&vectors[7], &vectors[8])
        );

        let unrelated = [
            "RBI cuts repo rate by 25 basis points to 6.00 percent for home loans",
            "Chennai reservoirs rise after overnight monsoon rains",
            "ইন্দোনেশিয়ার জাকার্তায় বন্যা সতর্কতা জারি করেছে আবহাওয়া দপ্তর",
            "சென்னையில் இரவு மழையால் நீர்த்தேக்கங்களின் மட்டம் உயர்ந்தது",
        ];
        let unrelated_vecs = embedder.embed_batch(&unrelated).expect("embeds");
        assert!(
            cosine(&unrelated_vecs[0], &unrelated_vecs[1]) < 0.25,
            "unrelated English cosine={}",
            cosine(&unrelated_vecs[0], &unrelated_vecs[1])
        );
        assert!(
            cosine(&unrelated_vecs[2], &unrelated_vecs[3]) < 0.25,
            "unrelated Indic cosine={}",
            cosine(&unrelated_vecs[2], &unrelated_vecs[3])
        );
    }

    #[test]
    fn onnx_from_config_missing_paths_return_typed_errors_without_panicking() {
        let missing_tokenizer = OnnxBgeM3Embedder::from_config(OnnxBgeM3Config {
            model_path: PathBuf::from("/nonexistent/openscroll/bge-m3.onnx"),
            tokenizer_path: PathBuf::from("/nonexistent/openscroll/tokenizer.json"),
            dylib_path: None,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            pooling: PoolingStrategy::Cls,
            intra_threads: 1,
        });
        assert!(matches!(missing_tokenizer, Err(EmbedError::Io(_))));

        let invalid_config = OnnxBgeM3Embedder::from_config(OnnxBgeM3Config {
            model_path: PathBuf::from("/nonexistent/openscroll/bge-m3.onnx"),
            tokenizer_path: PathBuf::from("/nonexistent/openscroll/tokenizer.json"),
            dylib_path: None,
            max_seq_len: 0,
            pooling: PoolingStrategy::Mean,
            intra_threads: 1,
        });
        assert!(matches!(invalid_config, Err(EmbedError::InvalidConfig(_))));

        // Existing tokenizer file + missing model file also returns typed Io
        // before touching ONNX Runtime dynamic loading.
        let tokenizer_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"[PAD]": 0, "[UNK]": 1, "rbi": 2},
                "unk_token": "[UNK]"
            }
        }"#;
        let temp_dir = std::env::temp_dir();
        let tokenizer_path = temp_dir.join(format!(
            "openscroll-embed-test-tokenizer-{}.json",
            std::process::id()
        ));
        std::fs::write(&tokenizer_path, tokenizer_json).expect("writes temp tokenizer");
        let missing_model = OnnxBgeM3Embedder::from_config(OnnxBgeM3Config {
            model_path: PathBuf::from("/nonexistent/openscroll/bge-m3.onnx"),
            tokenizer_path: tokenizer_path.clone(),
            dylib_path: None,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            pooling: PoolingStrategy::Cls,
            intra_threads: 1,
        });
        let _ = std::fs::remove_file(&tokenizer_path);
        assert!(matches!(missing_model, Err(EmbedError::Io(_))));
        assert!(HASH_STOPWORDS.windows(2).all(|w| w[0] < w[1]));
    }
}
