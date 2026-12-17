//! Native multimodal vision (`image_url` / `mmproj`) encoders for Palito.
//!
//! Supports:
//! - **Qwen3-VL / Qwen3.5-VL / Qwen4-VL** (`clip.projector_type = "qwen3vl_merger"`)
//!   as well as Qwen2/2.5-VL (`"qwen2vl_merger"`, `"qwen2.5vl_merger"`).
//! - **Gemma 4 Vision** (`clip.projector_type = "gemma4v"`, `"gemma4uv"`).
//!
//! Images attached to chat messages are represented with an internal sentinel
//! token during Jinja chat-template rendering, then split into alternating
//! `PromptChunk::Tokens` and `PromptChunk::Embeddings` segments for both CPU
//! and CUDA inference backends.

#[cfg(feature = "cuda")]
pub mod cuda_vit;
pub(crate) mod gemma4_v;
pub(crate) mod ops;
pub mod preproc;
pub(crate) mod qwen_vl;

#[cfg(feature = "cuda")]
pub use cuda_vit::CudaVitEncoder;
pub use ops::FfnOp;
pub use preproc::{ImageData, ImageInput};
pub use qwen_vl::{VisionDeepstackWeights, VisionLayerWeights, VisionQkvWeights, VisionWeights};

use crate::{
    Error, Result,
    gguf::{Gguf, Value},
};
use gemma4_v::Gemma4VisionEncoder;
use qwen_vl::QwenVlEncoder;
use std::path::Path;

/// Private-use Unicode sentinel prefix inserted into rendered chat text where
/// each image part belongs. Survived verbatim by Jinja chat templates.
const IMAGE_SENTINEL_START: &str = "\u{E000}PALITO_IMG_";
const IMAGE_SENTINEL_END: &str = "\u{E001}";

/// Returns the internal placeholder string for image slot `index`.
pub fn image_placeholder(index: usize) -> String {
    format!("{IMAGE_SENTINEL_START}{index}{IMAGE_SENTINEL_END}")
}

/// Splits a rendered prompt string around image placeholders into `(text_segments, image_indices)`.
///
/// `text_segments.len()` is always `image_indices.len() + 1`.
pub fn split_prompt_placeholders(prompt: &str) -> (Vec<&str>, Vec<usize>) {
    let mut texts = Vec::new();
    let mut indices = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_start) = prompt[cursor..].find(IMAGE_SENTINEL_START) {
        let start = cursor + rel_start;
        let after_prefix = start + IMAGE_SENTINEL_START.len();
        if let Some(rel_end) = prompt[after_prefix..].find(IMAGE_SENTINEL_END) {
            let num_str = &prompt[after_prefix..after_prefix + rel_end];
            if let Ok(idx) = num_str.parse::<usize>() {
                texts.push(&prompt[cursor..start]);
                indices.push(idx);
                cursor = after_prefix + rel_end + IMAGE_SENTINEL_END.len();
                continue;
            }
        }
        break;
    }
    texts.push(&prompt[cursor..]);
    (texts, indices)
}

/// Supported vision projector families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionArch {
    Qwen3Vl,
    Qwen25Vl,
    Qwen2Vl,
    Gemma4V,
    Gemma4Uv,
}

impl VisionArch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3Vl => "qwen3vl_merger",
            Self::Qwen25Vl => "qwen2.5vl_merger",
            Self::Qwen2Vl => "qwen2vl_merger",
            Self::Gemma4V => "gemma4v",
            Self::Gemma4Uv => "gemma4uv",
        }
    }

    /// Special text tokens wrapping image embeddings in the LLM prompt.
    pub fn image_markers(self) -> (&'static str, &'static str) {
        match self {
            Self::Qwen3Vl | Self::Qwen25Vl | Self::Qwen2Vl => ("<|vision_start|>", "<|vision_end|>"),
            Self::Gemma4V | Self::Gemma4Uv => ("<|image>", "<image|>"),
        }
    }
}

/// Parsed hyperparameters from an `mmproj` GGUF file.
#[derive(Clone, Debug)]
pub struct VisionMetadata {
    pub arch: VisionArch,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub d_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub projection_dim: usize,
    pub patch_size: usize,
    pub n_merge: usize,
    pub image_size: usize,
    pub image_min_pixels: u64,
    pub image_max_pixels: u64,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub eps: f32,
    pub rope_theta: f32,
    pub ffn_op: FfnOp,
}

/// Output of encoding a single image through a `VisionProjector`.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    /// Row-major `[n_tokens, n_embd]` projected embeddings in LLM hidden space.
    pub embeddings: Vec<f32>,
    pub n_tokens: usize,
    pub n_embd: usize,
    pub grid_w: usize,
    pub grid_h: usize,
    /// Optional Qwen3-VL deepstack feature maps (each `[n_tokens, n_embd]`).
    pub deepstack: Vec<Vec<f32>>,
}

/// A prompt sequence containing interleaved text token IDs and vision embeddings.
#[derive(Clone, Debug)]
pub enum PromptChunk {
    Tokens(Vec<i32>),
    Embeddings {
        data: Vec<f32>,
        count: usize,
        grid_w: usize,
        grid_h: usize,
        deepstack: Vec<Vec<f32>>,
    },
}

impl PromptChunk {
    pub fn from_encoded_image(enc: EncodedImage) -> Self {
        Self::Embeddings {
            data: enc.embeddings,
            count: enc.n_tokens,
            grid_w: enc.grid_w,
            grid_h: enc.grid_h,
            deepstack: enc.deepstack,
        }
    }

    pub fn embeddings_1d(data: Vec<f32>, count: usize) -> Self {
        Self::Embeddings {
            data,
            count,
            grid_w: 0,
            grid_h: 0,
            deepstack: Vec::new(),
        }
    }

    pub fn token_count(&self) -> usize {
        match self {
            Self::Tokens(tokens) => tokens.len(),
            Self::Embeddings { count, .. } => *count,
        }
    }
}

enum VisionModel {
    QwenVl(QwenVlEncoder),
    Gemma4V(Gemma4VisionEncoder),
}

/// Loaded `mmproj` multimodal vision encoder.
pub struct VisionProjector {
    model: VisionModel,
}

fn meta_u64(gguf: &Gguf, key: &str) -> Option<u64> {
    match gguf.metadata.get(key) {
        Some(Value::Integer(v)) => Some(*v),
        _ => None,
    }
}

fn meta_f32(gguf: &Gguf, key: &str) -> Option<f32> {
    match gguf.metadata.get(key) {
        Some(Value::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

fn meta_bool(gguf: &Gguf, key: &str) -> Option<bool> {
    match gguf.metadata.get(key) {
        Some(Value::Bool(v)) => Some(*v),
        _ => None,
    }
}

fn meta_f32_triple(gguf: &Gguf, key: &str, default: [f32; 3]) -> [f32; 3] {
    match gguf.metadata.get(key) {
        Some(Value::Floats(vals)) if vals.len() >= 3 => [vals[0], vals[1], vals[2]],
        _ => default,
    }
}

impl VisionProjector {
    /// Opens an `mmproj` GGUF file (or a multimodal GGUF with embedded vision tensors).
    pub fn open(path: &Path) -> Result<Self> {
        let mut gguf = Gguf::open(path, false)?;
        let proj_str = match gguf
            .metadata
            .get("clip.vision.projector_type")
            .or_else(|| gguf.metadata.get("clip.projector_type"))
        {
            Some(Value::Text(s)) => s.clone(),
            _ => {
                return Err(Error::Invalid(format!(
                    "{}: missing clip.projector_type / clip.vision.projector_type",
                    path.display()
                )));
            }
        };

        let arch = match proj_str.as_str() {
            "qwen3vl_merger" | "qwen3vl" | "qwen35vl" | "qwen4vl" => VisionArch::Qwen3Vl,
            "qwen2.5vl_merger" | "qwen2.5vl" | "qwen25vl" => VisionArch::Qwen25Vl,
            "qwen2vl_merger" | "qwen2vl" => VisionArch::Qwen2Vl,
            "gemma4v" => VisionArch::Gemma4V,
            "gemma4uv" => VisionArch::Gemma4Uv,
            other => {
                return Err(Error::Invalid(format!(
                    "unsupported mmproj vision projector_type {other:?} (supported: qwen3vl_merger, qwen2.5vl_merger, qwen2vl_merger, gemma4v, gemma4uv)"
                )));
            }
        };

        let n_embd = gguf.integer("clip.vision.embedding_length")?;
        let n_head = gguf.integer("clip.vision.attention.head_count")?;
        let n_head_kv = meta_u64(&gguf, "clip.vision.attention.head_count_kv")
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(n_head);
        let d_head = meta_u64(&gguf, "clip.vision.attention.head_dim")
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| n_embd / n_head.max(1));
        let n_ff = gguf.integer("clip.vision.feed_forward_length")?;
        let n_layer = gguf.integer("clip.vision.block_count")?;
        let projection_dim = gguf.integer("clip.vision.projection_dim")?;
        let mut patch_size = gguf.integer("clip.vision.patch_size")?;
        let image_size = meta_u64(&gguf, "clip.vision.image_size")
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(384);
        let eps = meta_f32(&gguf, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);

        let use_gelu = meta_bool(&gguf, "clip.use_gelu").unwrap_or(false);
        let use_silu = meta_bool(&gguf, "clip.use_silu").unwrap_or(false);

        let (n_merge, rope_theta, ffn_op, default_mean, default_std, default_min_px, default_max_px) =
            match arch {
                VisionArch::Qwen3Vl | VisionArch::Qwen25Vl | VisionArch::Qwen2Vl => {
                    let merge = meta_u64(&gguf, "clip.vision.spatial_merge_size")
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(2);
                    let ffn = if use_silu || matches!(arch, VisionArch::Qwen25Vl) {
                        FfnOp::Silu
                    } else if use_gelu {
                        FfnOp::Gelu
                    } else if matches!(arch, VisionArch::Qwen2Vl) {
                        FfnOp::GeluQuick
                    } else {
                        FfnOp::Gelu
                    };
                    let unit = (patch_size * merge) as u64;
                    let min_px = 8 * unit * unit;
                    let max_px = 4096 * unit * unit;
                    (
                        merge,
                        10_000.0,
                        ffn,
                        [0.481_454_66, 0.457_827_5, 0.408_210_73],
                        [0.268_629_54, 0.261_302_6, 0.275_777_1],
                        min_px,
                        max_px,
                    )
                }
                VisionArch::Gemma4V | VisionArch::Gemma4Uv => {
                    let mut merge = meta_u64(&gguf, "clip.vision.projector.scale_factor")
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(3);
                    if arch == VisionArch::Gemma4Uv {
                        patch_size *= merge;
                        merge = 1;
                    }
                    let unit = (patch_size * merge) as u64;
                    let min_px = 70 * unit * unit;
                    let max_px = 1120 * unit * unit;
                    (
                        merge,
                        100.0,
                        FfnOp::Gelu,
                        [0.0, 0.0, 0.0],
                        [1.0, 1.0, 1.0],
                        min_px,
                        max_px,
                    )
                }
            };

        let image_min_pixels =
            meta_u64(&gguf, "clip.vision.image_min_pixels").unwrap_or(default_min_px);
        let image_max_pixels =
            meta_u64(&gguf, "clip.vision.image_max_pixels").unwrap_or(default_max_px);
        let image_mean = meta_f32_triple(&gguf, "clip.vision.image_mean", default_mean);
        let image_std = meta_f32_triple(&gguf, "clip.vision.image_std", default_std);

        let meta = VisionMetadata {
            arch,
            n_embd,
            n_head,
            n_head_kv,
            d_head,
            n_ff,
            n_layer,
            projection_dim,
            patch_size,
            n_merge,
            image_size,
            image_min_pixels,
            image_max_pixels,
            image_mean,
            image_std,
            eps,
            rope_theta,
            ffn_op,
        };

        let model = match arch {
            VisionArch::Qwen3Vl | VisionArch::Qwen2Vl => {
                VisionModel::QwenVl(QwenVlEncoder::load(&mut gguf, meta, false)?)
            }
            VisionArch::Qwen25Vl => {
                VisionModel::QwenVl(QwenVlEncoder::load(&mut gguf, meta, true)?)
            }
            VisionArch::Gemma4V | VisionArch::Gemma4Uv => {
                VisionModel::Gemma4V(Gemma4VisionEncoder::load(&mut gguf, meta)?)
            }
        };

        Ok(Self { model })
    }

    pub fn metadata(&self) -> &VisionMetadata {
        match &self.model {
            VisionModel::QwenVl(enc) => enc.metadata(),
            VisionModel::Gemma4V(enc) => enc.metadata(),
        }
    }

    pub fn arch(&self) -> VisionArch {
        self.metadata().arch
    }

    pub fn projection_dim(&self) -> usize {
        self.metadata().projection_dim
    }

    /// Decodes an `ImageInput` and runs the vision encoder + projector.
    pub fn encode_input(&self, input: &ImageInput) -> Result<EncodedImage> {
        let img = input.decode()?;
        self.encode_image(&img)
    }

    /// Runs the vision encoder + projector on a decoded RGB image.
    pub fn encode_image(&self, img: &ImageData) -> Result<EncodedImage> {
        match &self.model {
            VisionModel::QwenVl(enc) => enc.encode(img),
            VisionModel::Gemma4V(enc) => enc.encode(img),
        }
    }

    /// Extracts host-side FP32 weights for Qwen2/2.5/3-VL encoders so they can be
    /// uploaded to [`CudaVitEncoder`](cuda_vit::CudaVitEncoder).
    pub fn extract_qwen_vl_weights(&self) -> Result<VisionWeights> {
        match &self.model {
            VisionModel::QwenVl(enc) => enc.extract_weights(),
            VisionModel::Gemma4V(_) => Err(Error::Invalid(
                "extract_qwen_vl_weights is only supported for Qwen-VL vision projectors".into(),
            )),
        }
    }

    /// Constructs a CPU `VisionProjector` directly from host-side Qwen-VL [`VisionWeights`].
    pub fn from_qwen_vl_weights(weights: &VisionWeights) -> Result<Self> {
        Ok(Self {
            model: VisionModel::QwenVl(QwenVlEncoder::from_weights(weights)?),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_chunk_from_encoded_image_preserves_grid_and_deepstack() {
        let enc = EncodedImage {
            embeddings: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            n_tokens: 4,
            n_embd: 2,
            grid_w: 2,
            grid_h: 2,
            deepstack: vec![vec![0.1; 8], vec![0.2; 8]],
        };
        let chunk = PromptChunk::from_encoded_image(enc);
        assert_eq!(chunk.token_count(), 4);
        match chunk {
            PromptChunk::Embeddings {
                data,
                count,
                grid_w,
                grid_h,
                deepstack,
            } => {
                assert_eq!(count, 4);
                assert_eq!(data.len(), 8);
                assert_eq!(grid_w, 2);
                assert_eq!(grid_h, 2);
                assert_eq!(deepstack.len(), 2);
                assert_eq!(deepstack[0].len(), 8);
                assert_eq!(deepstack[1].len(), 8);
            }
            PromptChunk::Tokens(_) => panic!("expected PromptChunk::Embeddings"),
        }
    }

    #[test]
    fn prompt_chunk_embeddings_1d_sets_zero_grid_and_empty_deepstack() {
        let chunk = PromptChunk::embeddings_1d(vec![0.5; 6], 3);
        assert_eq!(chunk.token_count(), 3);
        match chunk {
            PromptChunk::Embeddings {
                data,
                count,
                grid_w,
                grid_h,
                deepstack,
            } => {
                assert_eq!(count, 3);
                assert_eq!(data.len(), 6);
                assert_eq!(grid_w, 0);
                assert_eq!(grid_h, 0);
                assert!(deepstack.is_empty());
            }
            PromptChunk::Tokens(_) => panic!("expected PromptChunk::Embeddings"),
        }
    }
}
