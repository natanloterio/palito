//! Private, larger CUDA driver JIT cache for Palito.
//!
//! Palito ships its kernels as PTX or CUBIN (cached by `PALITO_CUDA_KERNEL_CACHE`);
//! when any PTX module is loaded, the driver's PTX->SASS JIT runs unless the
//! driver's compute cache still holds the result. That cache defaults to
//! `~/.nv/ComputeCache`, is shared with every CUDA program on the machine and is
//! capped (1 GiB on current drivers); once other programs or other Palito versions
//! evict Palito's multi-megabyte modules, a "warm" start pays 10-25 s of `ptxas`
//! again.
//!
//! Before CUDA initializes, point the driver at a Palito-owned cache directory
//! with the driver's maximum size, unless the user configured the driver
//! cache themselves.

use std::{ffi::OsString, path::PathBuf};

/// Driver maximum for `CUDA_CACHE_MAXSIZE` (4 GiB).
const MAX_SIZE: &str = "4294967296";

/// Environment updates to apply: `(name, value)` pairs, empty when the user
/// already set any `CUDA_CACHE_*` variable or no cache directory is known.
pub(crate) fn plan(get: impl Fn(&str) -> Option<OsString>) -> Vec<(&'static str, OsString)> {
    let set = |name: &str| get(name).is_some_and(|value| !value.is_empty());
    if ["CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "CUDA_CACHE_DISABLE"]
        .iter()
        .any(|name| set(name))
    {
        return Vec::new();
    }
    let nonempty = |name: &str| get(name).filter(|value| !value.is_empty());
    let base = nonempty("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| nonempty("HOME").map(|home| PathBuf::from(home).join(".cache")));
    let Some(base) = base else {
        return Vec::new();
    };
    vec![
        (
            "CUDA_CACHE_PATH",
            base.join("palito").join("cuda-jit").into_os_string(),
        ),
        ("CUDA_CACHE_MAXSIZE", OsString::from(MAX_SIZE)),
    ]
}

/// Applies [`plan`] to this process. Call first thing in `main`, before any
/// thread starts or CUDA initializes.
pub(crate) fn configure() {
    for (name, value) in plan(|name| std::env::var_os(name)) {
        // SAFETY: called at the top of `main`, before any other thread exists,
        // so no concurrent environment access is possible.
        unsafe { std::env::set_var(name, value) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let map: HashMap<String, OsString> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), OsString::from(v)))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn defaults_to_a_private_max_size_cache_under_the_user_cache() {
        let plan = plan(env(&[("HOME", "/home/u")]));
        assert_eq!(
            plan,
            vec![
                (
                    "CUDA_CACHE_PATH",
                    OsString::from("/home/u/.cache/palito/cuda-jit")
                ),
                ("CUDA_CACHE_MAXSIZE", OsString::from(MAX_SIZE)),
            ]
        );
        let plan = super::plan(env(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "/c")]));
        assert_eq!(plan[0].1, OsString::from("/c/palito/cuda-jit"));
    }

    #[test]
    fn user_driver_cache_settings_win() {
        for name in ["CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "CUDA_CACHE_DISABLE"] {
            assert!(plan(env(&[("HOME", "/home/u"), (name, "1")])).is_empty());
        }
        assert!(plan(env(&[])).is_empty());
    }
}
