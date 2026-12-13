use super::{CompileOptions, Result, compile_ptx_with_opts, failure};
use cudarc::nvrtc::Ptx;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    ffi::CString,
    fs::{self, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static SERIAL: AtomicU64 = AtomicU64::new(0);

/// Magic header for raw binary CUBIN cache entries (`[magic 8B][key 64B][sha256 32B][elf...]`).
const CUBIN_MAGIC: &[u8; 8] = b"PLTCUB01";
const CUBIN_HEADER_BYTES: usize = 8 + 64 + 32;

fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes.as_ref()))
}

fn digest_raw(bytes: impl AsRef<[u8]>) -> [u8; 32] {
    Sha256::digest(bytes.as_ref()).into()
}

fn cargo_lock_digest() -> &'static str {
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| digest(include_str!("../../Cargo.lock")))
}

fn key(source: &str, options: &CompileOptions, version: (i32, i32)) -> String {
    digest(format!(
        "rust-cuda-ptx-cache-v1\n{version:?}\n{options:?}\n{}\n{}",
        digest(source),
        cargo_lock_digest(),
    ))
}

#[derive(Serialize, Deserialize)]
struct Entry {
    key: String,
    checksum: String,
    ptx: String,
}

/// Returns `--gpu-architecture=compute_120a` on Blackwell SM 12.0 when `block_scaled`
/// is requested so native `NVFP4`/`MXFP4`/`MXFP8` PTX instructions (`mma.sync.aligned`
/// `.block_scale`, `cvt.rn.f16x2.e2m1x2`) assemble via NVRTC, or `compute_{major}{minor}`
/// otherwise.
pub(crate) fn nvrtc_arch_flag(compute_cap: (i32, i32), block_scaled: bool) -> String {
    if block_scaled && compute_cap == (12, 0) {
        "--gpu-architecture=compute_120a".to_owned()
    } else {
        format!("--gpu-architecture=compute_{}{}", compute_cap.0, compute_cap.1)
    }
}

/// Converts `CompileOptions` to NVRTC CLI flags while upgrading `--gpu-architecture=compute_XX`
/// to `--gpu-architecture=sm_XX` so NVRTC emits ready-to-execute SASS (`CUBIN`).
/// Returns `None` if no concrete `compute_` or `sm_` target was specified.
fn cubin_cli_flags(opts: &CompileOptions) -> Option<Vec<String>> {
    let mut flags = Vec::new();
    let mut has_sm = false;
    if let Some(v) = opts.ftz {
        flags.push(format!("--ftz={v}"));
    }
    if let Some(v) = opts.prec_sqrt {
        flags.push(format!("--prec-sqrt={v}"));
    }
    if let Some(v) = opts.prec_div {
        flags.push(format!("--prec-div={v}"));
    }
    if let Some(v) = opts.fmad {
        flags.push(format!("--fmad={v}"));
    }
    if let Some(true) = opts.use_fast_math {
        flags.push("--fmad=true".into());
    }
    if let Some(count) = opts.maxrregcount {
        flags.push(format!("--maxrregcount={count}"));
    }
    for path in &opts.include_paths {
        flags.push(format!("--include-path={path}"));
    }
    if let Some(arch) = opts.arch {
        if let Some(rest) = arch.strip_prefix("compute_") {
            flags.push(format!("--gpu-architecture=sm_{rest}"));
            has_sm = true;
        } else {
            if arch.starts_with("sm_") {
                has_sm = true;
            }
            flags.push(format!("--gpu-architecture={arch}"));
        }
    }
    for opt in &opts.options {
        if let Some(rest) = opt.strip_prefix("--gpu-architecture=compute_") {
            flags.push(format!("--gpu-architecture=sm_{rest}"));
            has_sm = true;
        } else if let Some(rest) = opt.strip_prefix("-arch=compute_") {
            flags.push(format!("--gpu-architecture=sm_{rest}"));
            has_sm = true;
        } else {
            if opt.starts_with("--gpu-architecture=sm_") || opt.starts_with("-arch=sm_") {
                has_sm = true;
            }
            flags.push(opt.clone());
        }
    }
    has_sm.then_some(flags)
}

/// Attempts direct NVRTC -> SASS CUBIN compilation via `nvrtcGetCUBINSize` / `nvrtcGetCUBIN`.
/// Returns `Ok(Some(cubin))` when supported, or `Ok(None)` if CUBIN generation is unavailable
/// (so callers can transparently fall back to PTX).
#[cfg(test)]
pub(super) fn try_compile_cubin_for_test(source: &str, options: &CompileOptions) -> Option<Vec<u8>> {
    try_compile_cubin(source, options)
}

fn try_compile_cubin(source: &str, options: &CompileOptions) -> Option<Vec<u8>> {
    // `CUDA_SPLIT_FP16_ATTN` enables `attention_prefill_mma_half` (71.7 KB static `__shared__`
    // `> 0xc000`), which NVRTC's internal `ptxas` rejects in direct CUBIN mode (only driver
    // JIT accepts > 48 KB static SMEM). Default `Int8Fast` with F16/Q8/Q4 KV omits those
    // kernels and compiles straight to ready-to-load SASS CUBIN.
    if source.contains("#define CUDA_SPLIT_FP16_ATTN") {
        return None;
    }
    let flags = cubin_cli_flags(options)?;
    let src_c = CString::new(source.as_bytes()).ok()?;
    let name_c = options
        .name
        .as_deref()
        .and_then(|n| CString::new(n).ok());
    let prog = cudarc::nvrtc::result::create_program(&src_c, name_c.as_deref()).ok()?;
    struct Guard(cudarc::nvrtc::sys::nvrtcProgram);
    impl Drop for Guard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                let _ = unsafe { cudarc::nvrtc::result::destroy_program(self.0) };
            }
        }
    }
    let guard = Guard(prog);
    unsafe { cudarc::nvrtc::result::compile_program(guard.0, &flags) }.ok()?;
    let mut size: usize = 0;
    unsafe { cudarc::nvrtc::sys::nvrtcGetCUBINSize(guard.0, &mut size) }
        .result()
        .ok()?;
    if size == 0 {
        return None;
    }
    let mut cubin = vec![0u8; size];
    unsafe { cudarc::nvrtc::sys::nvrtcGetCUBIN(guard.0, cubin.as_mut_ptr().cast()) }
        .result()
        .ok()?;
    if cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
        return None;
    }
    Some(cubin)
}

pub(super) fn compile(
    directory: Option<&Path>,
    source: &str,
    options: CompileOptions,
) -> Result<Ptx> {
    let Some(directory) = directory else {
        if let Some(cubin) = try_compile_cubin(source, &options) {
            return Ok(Ptx::from_binary(cubin));
        }
        return compile_ptx_with_opts(source, options).map_err(failure);
    };
    let key = key(source, &options, nvrtc_version()?);
    let cubin_path = directory.join(format!("{key}.cubin"));
    if let Some(ptx) = read_cached_cubin(&cubin_path, &key)? {
        return Ok(ptx);
    }
    let ptx_path = directory.join(format!("{key}.json"));
    if ptx_path.exists() {
        return cached(directory, &key, || {
            compile_ptx_with_opts(source, options)
                .map(|ptx| ptx.to_src())
                .map_err(failure)
        });
    }
    if let Some(cubin) = try_compile_cubin(source, &options) {
        write_cached_cubin(directory, &cubin_path, &key, &cubin)?;
        return Ok(Ptx::from_binary(cubin));
    }
    cached(directory, &key, || {
        compile_ptx_with_opts(source, options)
            .map(|ptx| ptx.to_src())
            .map_err(failure)
    })
}

fn read_cached_cubin(path: &Path, key: &str) -> Result<Option<Ptx>> {
    let error =
        |e: &dyn std::fmt::Display| failure(format!("kernel cache {}: {e}", path.display()));
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(error(&e)),
    };
    if key.len() != 64
        || bytes.len() <= CUBIN_HEADER_BYTES
        || &bytes[..8] != CUBIN_MAGIC
        || &bytes[8..72] != key.as_bytes()
    {
        return Err(error(
            &"invalid CUBIN header or identity; remove this entry to rebuild",
        ));
    }
    let payload = &bytes[CUBIN_HEADER_BYTES..];
    if payload.len() < 4
        || &payload[..4] != b"\x7fELF"
        || digest_raw(payload).as_slice() != &bytes[72..104]
    {
        return Err(error(
            &"invalid CUBIN checksum; remove this entry to rebuild",
        ));
    }
    Ok(Some(Ptx::from_binary(payload.to_vec())))
}

fn write_cached_cubin(directory: &Path, path: &Path, key: &str, cubin: &[u8]) -> Result<()> {
    let error =
        |e: &dyn std::fmt::Display| failure(format!("kernel cache {}: {e}", path.display()));
    if key.len() != 64 || cubin.len() < 4 || &cubin[..4] != b"\x7fELF" {
        return Err(error(&"compiler produced invalid CUBIN"));
    }
    fs::create_dir_all(directory).map_err(|e| error(&e))?;
    let checksum = digest_raw(cubin);
    let mut out = Vec::with_capacity(CUBIN_HEADER_BYTES + cubin.len());
    out.extend_from_slice(CUBIN_MAGIC);
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&checksum);
    out.extend_from_slice(cubin);
    write_atomic(directory, path, key, &out, &error)
}

fn write_atomic(
    directory: &Path,
    path: &Path,
    key: &str,
    bytes: &[u8],
    error: &dyn Fn(&dyn std::fmt::Display) -> crate::Error,
) -> Result<()> {
    let temporary_path = directory.join(format!(
        ".{key}.{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed),
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary_path).map_err(|e| error(&e))?;
    let temporary = Temporary(temporary_path);
    file.write_all(bytes).map_err(|e| error(&e))?;
    file.sync_all().map_err(|e| error(&e))?;
    drop(file);
    fs::rename(&temporary.0, path).map_err(|e| error(&e))?;
    Ok(())
}

/// Version of the NVRTC library that compiles the kernels (not the cudarc headers).
pub(super) fn nvrtc_version() -> Result<(i32, i32)> {
    let (mut major, mut minor) = (0i32, 0i32);
    // Both pointers address initialized, writable integers for the duration of the call.
    unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) }
        .result()
        .map_err(failure)?;
    Ok((major, minor))
}

fn cached(directory: &Path, key: &str, compile: impl FnOnce() -> Result<String>) -> Result<Ptx> {
    let path = directory.join(format!("{key}.json"));
    let error =
        |e: &dyn std::fmt::Display| failure(format!("kernel cache {}: {e}", path.display()));
    match fs::read(&path) {
        Ok(bytes) => {
            let entry: Entry = serde_json::from_slice(&bytes).map_err(|e| error(&e))?;
            if entry.key != key
                || entry.ptx.is_empty()
                || entry.ptx.contains('\0')
                || entry.checksum != digest(&entry.ptx)
            {
                return Err(error(
                    &"invalid identity or checksum; remove this entry to rebuild",
                ));
            }
            return Ok(Ptx::from_src(entry.ptx));
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(error(&e)),
    }
    fs::create_dir_all(directory).map_err(|e| error(&e))?;
    let ptx = compile()?;
    if ptx.is_empty() || ptx.contains('\0') {
        return Err(error(&"compiler produced invalid PTX"));
    }
    let entry = Entry {
        key: key.to_owned(),
        checksum: digest(&ptx),
        ptx,
    };
    let bytes = serde_json::to_vec(&entry).map_err(|e| error(&e))?;
    write_atomic(directory, &path, key, &bytes, &error)?;
    Ok(Ptx::from_src(entry.ptx))
}

struct Temporary(PathBuf);

impl Drop for Temporary {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_file(&self.0) {
            if e.kind() != ErrorKind::NotFound {
                eprintln!("CUDA kernel cache cleanup {}: {e}", self.0.display());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_covers_sources_options_architecture_compiler_and_lockfile() {
        let options = CompileOptions {
            fmad: Some(false),
            options: vec!["--gpu-architecture=compute_120".into()],
            ..Default::default()
        };
        let original = key("kernel A", &options, (13, 0));
        assert_ne!(original, key("kernel B", &options, (13, 0)));
        assert_ne!(original, key("kernel A", &options, (13, 1)));
        let mut changed = options.clone();
        changed.fmad = Some(true);
        assert_ne!(original, key("kernel A", &changed, (13, 0)));
        changed = options.clone();
        changed.options = vec!["--gpu-architecture=compute_90".into()];
        assert_ne!(original, key("kernel A", &changed, (13, 0)));
    }

    #[test]
    fn cubin_flag_rewrite_maps_compute_to_sm_and_preserves_120a() {
        let opts = CompileOptions {
            fmad: Some(false),
            options: vec!["--gpu-architecture=compute_120".into()],
            ..Default::default()
        };
        assert_eq!(
            cubin_cli_flags(&opts).unwrap(),
            vec!["--fmad=false", "--gpu-architecture=sm_120"]
        );
        let opts_a = CompileOptions {
            options: vec![nvrtc_arch_flag((12, 0), true)],
            ..Default::default()
        };
        assert_eq!(
            cubin_cli_flags(&opts_a).unwrap(),
            vec!["--gpu-architecture=sm_120a"]
        );
        assert!(cubin_cli_flags(&CompileOptions::default()).is_none());
    }

    #[test]
    fn cubin_binary_cache_hit_and_corruption_detection() {
        let directory = std::env::temp_dir().join(format!(
            "rust-cuda-cubin-cache-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let key = digest("cubin-test");
        let path = directory.join(format!("{key}.cubin"));
        assert!(read_cached_cubin(&path, &key).unwrap().is_none());

        let fake_elf = b"\x7fELF\x02\x01\x01\x00sass-payload";
        write_cached_cubin(&directory, &path, &key, fake_elf).unwrap();
        assert!(read_cached_cubin(&path, &key).unwrap().is_some());

        let mut raw = fs::read(&path).unwrap();
        *raw.last_mut().unwrap() ^= 0xff;
        fs::write(&path, &raw).unwrap();
        assert!(read_cached_cubin(&path, &key).is_err());

        fs::remove_file(&path).unwrap();
        fs::remove_dir(&directory).unwrap();
    }

    #[test]
    fn cache_miss_hit_corruption_and_compile_failure_are_explicit() {
        let directory = std::env::temp_dir().join(format!(
            "rust-cuda-cache-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let key = digest("test");
        let path = directory.join(format!("{key}.json"));
        assert_eq!(
            cached(&directory, &key, || Ok("ptx".into()))
                .unwrap()
                .to_src(),
            "ptx"
        );
        assert_eq!(
            cached(&directory, &key, || panic!("cache hit recompiled"))
                .unwrap()
                .to_src(),
            "ptx"
        );
        let mut entry: Entry = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        entry.ptx.push_str("corrupt");
        fs::write(&path, serde_json::to_vec(&entry).unwrap()).unwrap();
        assert!(
            cached(&directory, &key, || panic!(
                "corruption silently recompiled"
            ))
            .is_err()
        );
        fs::remove_file(&path).unwrap();
        assert!(cached(&directory, &key, || Err(failure("compile failed"))).is_err());
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(&directory).unwrap();
    }
}
