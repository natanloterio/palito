//! Image decoding, resizing, and channel normalization for multimodal vision encoders.
//!
//! Supports OpenAI `image_url` (`data:image/...;base64,...`, `https://...`, `file://...`),
//! Anthropic `base64` / `url` image blocks, raw image bytes, and local files.

use crate::{Error, Result};
use base64::Engine as _;
use std::path::{Path, PathBuf};

/// Maximum decoded or fetched image payload size (32 MiB).
const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;

/// A multimodal image attached to a chat message before vision encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageInput {
    /// OpenAI `data:image/<fmt>;base64,<data>` URI.
    DataUrl(String),
    /// Remote `http://` / `https://` URL or `file://` URI.
    Url(String),
    /// Raw base64 payload (Anthropic `source.type = "base64"`).
    Base64 { media_type: String, data: String },
    /// Already-loaded encoded image bytes (PNG, JPEG, WebP, BMP, GIF).
    Bytes(Vec<u8>),
    /// Local filesystem path (e.g. CLI `--image`).
    File(PathBuf),
}

/// Decoded 8-bit RGB image (`width * height * 3` bytes, row-major RGB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Resampling filter used during vision preprocessing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeAlgo {
    Bilinear,
    Bicubic,
}

impl ImageInput {
    /// Parses an OpenAI `image_url` string (`data:...`, `http(s)://...`, or `file://...`).
    pub fn from_url(url: impl Into<String>) -> Result<Self> {
        let url = url.into();
        let trimmed = url.trim();
        if trimmed.is_empty() {
            return Err(Error::Invalid("image_url must not be empty".into()));
        }
        if trimmed.starts_with("data:") {
            Ok(Self::DataUrl(trimmed.to_owned()))
        } else if trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("file://")
        {
            Ok(Self::Url(trimmed.to_owned()))
        } else {
            Err(Error::Invalid(
                "image_url must be a data:image/...;base64,... URI, http(s):// URL, or file:// URI"
                    .into(),
            ))
        }
    }

    /// Loads and decodes the image into an 8-bit RGB buffer.
    pub fn decode(&self) -> Result<ImageData> {
        let raw = self.load_bytes()?;
        if raw.len() > MAX_IMAGE_BYTES {
            return Err(Error::Invalid(format!(
                "image exceeds maximum size of {} MiB",
                MAX_IMAGE_BYTES / (1024 * 1024)
            )));
        }
        decode_image_bytes(&raw)
    }

    fn load_bytes(&self) -> Result<Vec<u8>> {
        match self {
            Self::Bytes(bytes) => Ok(bytes.clone()),
            Self::File(path) => read_local_file(path),
            Self::DataUrl(uri) => decode_data_url(uri),
            Self::Base64 { data, .. } => decode_base64_payload(data),
            Self::Url(url) => {
                if let Some(path) = url.strip_prefix("file://") {
                    read_local_file(Path::new(path))
                } else {
                    fetch_http_image(url)
                }
            }
        }
    }
}

fn read_local_file(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path).map_err(|e| {
        Error::Invalid(format!("cannot read image {}: {e}", path.display()))
    })?;
    if meta.len() as usize > MAX_IMAGE_BYTES {
        return Err(Error::Invalid(format!(
            "image {} exceeds {} MiB limit",
            path.display(),
            MAX_IMAGE_BYTES / (1024 * 1024)
        )));
    }
    std::fs::read(path)
        .map_err(|e| Error::Invalid(format!("cannot read image {}: {e}", path.display())))
}

fn decode_data_url(uri: &str) -> Result<Vec<u8>> {
    let rest = uri
        .strip_prefix("data:")
        .ok_or_else(|| Error::Invalid("invalid data URI".into()))?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| Error::Invalid("malformed data URI: missing ',' separator".into()))?;
    if !header.contains(";base64") {
        return Err(Error::Invalid(
            "only base64-encoded data:image/...;base64,... URIs are supported".into(),
        ));
    }
    decode_base64_payload(payload)
}

fn decode_base64_payload(data: &str) -> Result<Vec<u8>> {
    let clean: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Err(Error::Invalid("empty base64 image payload".into()));
    }
    base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean))
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(&clean))
        .map_err(|e| Error::Invalid(format!("invalid base64 image data: {e}")))
}

#[cfg(feature = "hub")]
fn fetch_http_image(url: &str) -> Result<Vec<u8>> {
    use std::io::Read;
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| Error::Backend(format!("HTTP client error: {e}")))?;
    let response = client
        .get(url)
        .send()
        .map_err(|e| Error::Invalid(format!("failed to fetch image URL {url}: {e}")))?;
    if !response.status().is_success() {
        return Err(Error::Invalid(format!(
            "failed to fetch image URL {url}: HTTP {}",
            response.status()
        )));
    }
    let mut bytes = Vec::new();
    response
        .take((MAX_IMAGE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Invalid(format!("failed to read image URL {url}: {e}")))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(Error::Invalid(format!(
            "remote image exceeds {} MiB limit",
            MAX_IMAGE_BYTES / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

#[cfg(not(feature = "hub"))]
fn fetch_http_image(url: &str) -> Result<Vec<u8>> {
    Err(Error::Invalid(format!(
        "fetching remote image URL {url} requires building with the `hub` feature; use a data:image/...;base64,... URI"
    )))
}

/// Decodes raw PNG/JPEG/WebP/BMP/GIF bytes into 8-bit RGB.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<ImageData> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| Error::Invalid(format!("failed to decode image: {e}")))?;
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::Invalid("decoded image has zero dimension".into()));
    }
    Ok(ImageData {
        width,
        height,
        rgb: rgb.into_raw(),
    })
}

/// Python-style round-half-to-even (`std::nearbyint` / `f64::round_ties_even`).
#[inline]
fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Qwen3-VL / Qwen3.5 / Qwen4-VL `smart_resize` matching Hugging Face
/// `Qwen2VLImageProcessor` and `llama.cpp` `mtmd_image_preprocessor_qwen3vl::smart_resize`.
pub fn smart_resize_qwen_vl(
    width: u32,
    height: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> (u32, u32) {
    let f = factor.max(1) as f64;
    let h = height as f64;
    let w = width as f64;
    let mut h_bar = round_half_even(h / f) * factor as i64;
    let mut w_bar = round_half_even(w / f) * factor as i64;
    let area = (h_bar.max(0) as u64).saturating_mul(w_bar.max(0) as u64);
    if max_pixels > 0 && area > max_pixels {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() as i64) * factor as i64;
        w_bar = ((w / beta / f).floor() as i64) * factor as i64;
    } else if min_pixels > 0 && area < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as i64) * factor as i64;
        w_bar = ((w * beta / f).ceil() as i64) * factor as i64;
    }
    (
        (w_bar.max(factor as i64)) as u32,
        (h_bar.max(factor as i64)) as u32,
    )
}

/// Gemma 4 aspect-ratio-preserving resize aligned to `align_size = patch_size * n_merge`,
/// matching `llama.cpp` `img_tool::calc_size_preserved_ratio`.
pub fn resize_gemma4(
    width: u32,
    height: u32,
    align_size: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> (u32, u32) {
    let f = align_size.max(1) as f64;
    let w = width as f64;
    let h = height as f64;
    let mut w_bar = ((w / f).round() as i64).max(1) * align_size as i64;
    let mut h_bar = ((h / f).round() as i64).max(1) * align_size as i64;
    let area = (w_bar as u64).saturating_mul(h_bar as u64);
    if max_pixels > 0 && area > max_pixels {
        let beta = (h * w / max_pixels as f64).sqrt();
        w_bar = (((w / beta / f).floor() as i64).max(1)) * align_size as i64;
        h_bar = (((h / beta / f).floor() as i64).max(1)) * align_size as i64;
    } else if min_pixels > 0 && area < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        w_bar = (((w * beta / f).ceil() as i64).max(1)) * align_size as i64;
        h_bar = (((h * beta / f).ceil() as i64).max(1)) * align_size as i64;
    }
    (w_bar as u32, h_bar as u32)
}

#[inline]
fn cubic_weight(x: f64) -> f64 {
    // Catmull-Rom / Pillow bicubic kernel (a = -0.5).
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((A * x - 5.0 * A) * x + 8.0 * A) * x) - 4.0 * A
    } else {
        0.0
    }
}

#[inline]
fn linear_weight(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { 1.0 - x } else { 0.0 }
}

struct AxisCoeffs {
    bounds: Vec<(usize, usize)>,
    weights: Vec<f64>,
    max_k: usize,
}

fn build_axis_coeffs(in_len: usize, out_len: usize, algo: ResizeAlgo) -> AxisCoeffs {
    let support = match algo {
        ResizeAlgo::Bilinear => 1.0,
        ResizeAlgo::Bicubic => 2.0,
    };
    let scale = in_len as f64 / out_len as f64;
    let filter_scale = scale.max(1.0);
    let ss = support * filter_scale;
    let max_k = (ss.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(out_len);
    let mut weights = vec![0.0f64; out_len * max_k];

    for dst in 0..out_len {
        let center = (dst as f64 + 0.5) * scale;
        let xmin = ((center - ss + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + ss + 0.5).floor() as isize).min(in_len as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        bounds.push((xmin, count));
        let row = &mut weights[dst * max_k..dst * max_k + count];
        let mut sum = 0.0;
        for (k, slot) in row.iter_mut().enumerate() {
            let dist = ((xmin + k) as f64 + 0.5 - center) / filter_scale;
            let w = match algo {
                ResizeAlgo::Bilinear => linear_weight(dist),
                ResizeAlgo::Bicubic => cubic_weight(dist),
            };
            *slot = w;
            sum += w;
        }
        if sum != 0.0 {
            for slot in row.iter_mut() {
                *slot /= sum;
            }
        }
    }
    AxisCoeffs {
        bounds,
        weights,
        max_k,
    }
}

/// Resizes an RGB image using separable Pillow-style bicubic or bilinear filtering
/// and outputs normalized CHW `f32` (`[3, out_h, out_w]`).
pub fn resize_and_normalize_chw(
    img: &ImageData,
    out_w: u32,
    out_h: u32,
    algo: ResizeAlgo,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let in_w = img.width as usize;
    let in_h = img.height as usize;
    let ow = out_w as usize;
    let oh = out_h as usize;

    let resized_rgb: Vec<u8> = if in_w == ow && in_h == oh {
        img.rgb.clone()
    } else {
        // Horizontal pass: [in_h, ow, 3] in f64
        let x_coeffs = build_axis_coeffs(in_w, ow, algo);
        let mut horiz = vec![0.0f64; in_h * ow * 3];
        for y in 0..in_h {
            let src_row = &img.rgb[y * in_w * 3..(y + 1) * in_w * 3];
            let dst_row = &mut horiz[y * ow * 3..(y + 1) * ow * 3];
            for dx in 0..ow {
                let (xmin, count) = x_coeffs.bounds[dx];
                let ws = &x_coeffs.weights[dx * x_coeffs.max_k..dx * x_coeffs.max_k + count];
                let mut acc = [0.0f64; 3];
                for (k, &w) in ws.iter().enumerate() {
                    let base = (xmin + k) * 3;
                    acc[0] += src_row[base] as f64 * w;
                    acc[1] += src_row[base + 1] as f64 * w;
                    acc[2] += src_row[base + 2] as f64 * w;
                }
                dst_row[dx * 3] = acc[0];
                dst_row[dx * 3 + 1] = acc[1];
                dst_row[dx * 3 + 2] = acc[2];
            }
        }
        // Vertical pass: [oh, ow, 3] clamped to u8 (matches Pillow / mtmd)
        let y_coeffs = build_axis_coeffs(in_h, oh, algo);
        let mut out = vec![0u8; oh * ow * 3];
        for dy in 0..oh {
            let (ymin, count) = y_coeffs.bounds[dy];
            let ws = &y_coeffs.weights[dy * y_coeffs.max_k..dy * y_coeffs.max_k + count];
            let dst_row = &mut out[dy * ow * 3..(dy + 1) * ow * 3];
            for dx in 0..ow {
                let mut acc = [0.0f64; 3];
                for (k, &w) in ws.iter().enumerate() {
                    let base = ((ymin + k) * ow + dx) * 3;
                    acc[0] += horiz[base] * w;
                    acc[1] += horiz[base + 1] * w;
                    acc[2] += horiz[base + 2] * w;
                }
                dst_row[dx * 3] = acc[0].round().clamp(0.0, 255.0) as u8;
                dst_row[dx * 3 + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
                dst_row[dx * 3 + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    };

    let plane = ow * oh;
    let mut chw = vec![0.0f32; 3 * plane];
    let inv_255 = 1.0f32 / 255.0f32;
    for c in 0..3 {
        let m = mean[c];
        let inv_s = 1.0 / std[c];
        let dst = &mut chw[c * plane..(c + 1) * plane];
        for idx in 0..plane {
            let px = resized_rgb[idx * 3 + c] as f32 * inv_255;
            dst[idx] = (px - m) * inv_s;
        }
    }
    chw
}
