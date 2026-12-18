//! Split GGUF support (`llama-gguf-split` layout): `name-00001-of-0000N.gguf`
//! holds the metadata and the first tensors; the other shards carry only
//! `split.*` keys and their own tensors.

use super::{Value, invalid};
use crate::Result;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

/// Paths of shards `2..=N` when `metadata` (from shard 1) says the model is split;
/// `None` for a single-file GGUF.
pub(crate) fn sibling_paths(
    path: &Path,
    metadata: &HashMap<String, Value>,
) -> Result<Option<Vec<PathBuf>>> {
    let count = match metadata.get("split.count") {
        None => return Ok(None),
        Some(Value::Integer(n)) => *n as usize,
        Some(_) => return Err(invalid("invalid split.count type")),
    };
    if count <= 1 {
        return Ok(None);
    }
    match metadata.get("split.no") {
        Some(Value::Integer(0)) | None => {}
        Some(Value::Integer(n)) => {
            return Err(invalid(format!(
                "{} is shard {} of {count}; open the -00001-of-{count:05} file",
                path.display(),
                n + 1
            )));
        }
        Some(_) => return Err(invalid("invalid split.no type")),
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("split GGUF path is not valid UTF-8"))?;
    let (stem, total) = parse_shard_name(name)
        .ok_or_else(|| invalid(format!("split GGUF name must end in -00001-of-{count:05}.gguf")))?;
    if total != count {
        return Err(invalid(format!(
            "file name says {total} shards but split.count is {count}"
        )));
    }
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    Ok(Some(
        (2..=count)
            .map(|i| dir.join(format!("{stem}-{i:05}-of-{count:05}.gguf")))
            .collect(),
    ))
}

/// `("stem", N)` for `stem-00001-of-0000N.gguf`; `None` for any other name.
fn parse_shard_name(name: &str) -> Option<(&str, usize)> {
    let rest = name.strip_suffix(".gguf")?;
    let (head, total) = rest.rsplit_once("-of-")?;
    let (stem, index) = head.rsplit_once('-')?;
    if index != "00001" || total.len() != 5 || !total.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((stem, total.parse().ok()?))
}

/// Checks that a secondary shard belongs to the same split as shard 1.
pub(crate) fn check_shard(
    shard: &Path,
    expected_no: usize,
    expected_count: usize,
    metadata: &HashMap<String, Value>,
) -> Result<()> {
    let no = match metadata.get("split.no") {
        Some(Value::Integer(n)) => *n as usize,
        _ => return Err(invalid(format!("{}: missing split.no", shard.display()))),
    };
    let count = match metadata.get("split.count") {
        Some(Value::Integer(n)) => *n as usize,
        _ => return Err(invalid(format!("{}: missing split.count", shard.display()))),
    };
    if no != expected_no || count != expected_count {
        return Err(invalid(format!(
            "{}: shard {}/{count}, expected {}/{expected_count}",
            shard.display(),
            no + 1,
            expected_no + 1
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_shard_names() {
        assert_eq!(
            parse_shard_name("Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"),
            Some(("Qwen4-35B-A3B-UD-IQ1_S", 2))
        );
        assert_eq!(parse_shard_name("model-00002-of-00002.gguf"), None);
        assert_eq!(parse_shard_name("model.gguf"), None);
    }

    #[test]
    fn single_file_has_no_siblings() {
        let meta = HashMap::new();
        assert!(sibling_paths(Path::new("/m/x.gguf"), &meta).unwrap().is_none());
    }

    #[test]
    fn lists_siblings_in_order() {
        let mut meta = HashMap::new();
        meta.insert("split.count".into(), Value::Integer(3));
        meta.insert("split.no".into(), Value::Integer(0));
        let got = sibling_paths(Path::new("/m/a-b-00001-of-00003.gguf"), &meta)
            .unwrap()
            .unwrap();
        assert_eq!(
            got,
            vec![
                PathBuf::from("/m/a-b-00002-of-00003.gguf"),
                PathBuf::from("/m/a-b-00003-of-00003.gguf"),
            ]
        );
    }

    #[test]
    fn rejects_secondary_shard_as_entry_point() {
        let mut meta = HashMap::new();
        meta.insert("split.count".into(), Value::Integer(2));
        meta.insert("split.no".into(), Value::Integer(1));
        let err = sibling_paths(Path::new("/m/a-00002-of-00002.gguf"), &meta).unwrap_err();
        assert!(err.to_string().contains("open the -00001-of-00002"));
    }

    /// Minimal GGUF v3 with `split.no` / `split.count` (u16, as `llama-gguf-split`
    /// writes them) and one 1-D F32 tensor of 32 values.
    fn shard_bytes(no: u16, count: u16, tensor: &str, base: f32) -> Vec<u8> {
        let mut raw = b"GGUF".to_vec();
        raw.extend(3u32.to_le_bytes());
        raw.extend(1u64.to_le_bytes());
        raw.extend(2u64.to_le_bytes());
        for (key, value) in [("split.no", no), ("split.count", count)] {
            raw.extend((key.len() as u64).to_le_bytes());
            raw.extend(key.as_bytes());
            raw.extend(2u32.to_le_bytes());
            raw.extend(value.to_le_bytes());
        }
        raw.extend((tensor.len() as u64).to_le_bytes());
        raw.extend(tensor.as_bytes());
        raw.extend(1u32.to_le_bytes());
        raw.extend(32u64.to_le_bytes());
        raw.extend(0u32.to_le_bytes());
        raw.extend(0u64.to_le_bytes());
        raw.resize((raw.len() + 31) & !31, 0);
        for i in 0..32 {
            raw.extend((base + i as f32).to_le_bytes());
        }
        raw
    }

    #[test]
    fn opens_split_gguf_as_one_model() {
        let dir = std::env::temp_dir().join(format!("palito-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let first = dir.join("m-00001-of-00002.gguf");
        std::fs::write(&first, shard_bytes(0, 2, "output_norm.weight", 1.0)).unwrap();
        std::fs::write(
            dir.join("m-00002-of-00002.gguf"),
            shard_bytes(1, 2, "token_embd_norm.weight", 100.0),
        )
        .unwrap();

        let model = crate::gguf::Gguf::open(&first, false).unwrap();
        assert_eq!(model.tensors.len(), 2);
        assert_eq!(model.parameters, 64);
        let second = model.tensors["token_embd_norm.weight"].to_f32_vec().unwrap();
        assert_eq!(second[0], 100.0);
        assert_eq!(second[31], 131.0);

        let (_, names) = crate::gguf::Gguf::read_layout(&first).unwrap();
        assert_eq!(names.len(), 2);

        let err = crate::gguf::Gguf::open(&dir.join("m-00002-of-00002.gguf"), false)
            .err()
            .expect("secondary shard must be refused");
        assert!(err.to_string().contains("open the -00001-of-00002"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
