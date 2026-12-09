//! The `tojson` filter, with the same bytes as llama.cpp's templates: spaced
//! separators, keys in their original order and no HTML escaping.

use minijinja::{
    Error, ErrorKind, Value,
    filters,
    value::Kwargs,
};
use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use std::io::{self, Write};

/// `, ` between items and `: ` after keys, as Python's `json.dumps`.
struct Spaced;

impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

/// Formats `value` with Python/Jinja `json.dumps` spacing (`", "` and `": "`).
pub(super) fn spaced_json(value: &impl Serialize) -> String {
    let mut bytes = Vec::new();
    let _ = value.serialize(&mut Serializer::with_formatter(&mut bytes, Spaced));
    String::from_utf8(bytes).unwrap_or_default()
}

/// Escapes non-ASCII Unicode scalar values as `\uXXXX` (or surrogate pairs)
/// when a template explicitly requests `tojson(ensure_ascii=True)`.
fn escape_non_ascii_json(text: &str) -> String {
    if text.is_ascii() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

struct CustomSeparators {
    item_sep: Vec<u8>,
    key_sep: Vec<u8>,
}

impl Formatter for CustomSeparators {
    fn begin_array_value<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(&self.item_sep)
        }
    }

    fn begin_object_key<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(&self.item_sep)
        }
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(&self.key_sep)
    }
}

fn sort_json_keys(val: serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(sort_json_keys).collect())
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(String, serde_json::Value)> = map
                .into_iter()
                .map(|(k, v)| (k, sort_json_keys(v)))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                out.insert(k, v);
            }
            serde_json::Value::Object(out)
        }
        other => other,
    }
}

/// Calls with `indent` keep minijinja's implementation; optional `ensure_ascii`,
/// `sort_keys`, and `separators` (`tojson(ensure_ascii=False)` in Flint / Qwen
/// and `tojson(sort_keys=true, separators=(",", ":"))` in Inkling 2) are handled natively.
pub(super) fn tojson(value: &Value, indent: Option<Value>, args: Kwargs) -> Result<Value, Error> {
    if indent.is_some() {
        return filters::tojson(value, indent, args);
    }
    let ensure_ascii: Option<bool> = args.get("ensure_ascii")?;
    let sort_keys: Option<bool> = args.get("sort_keys")?;
    let separators: Option<Value> = args.get("separators")?;
    if args.assert_all_used().is_err() {
        return filters::tojson(value, indent, args);
    }

    let (item_sep, key_sep) = if let Some(sep_val) = separators {
        let items: Vec<Value> = sep_val.try_iter().map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a 2-element sequence",
            )
        })?.collect();
        if items.len() != 2 {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must have length 2",
            ));
        }
        let item_s = items[0]
            .as_str()
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "item separator must be str"))?
            .as_bytes()
            .to_vec();
        let key_s = items[1]
            .as_str()
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "key separator must be str"))?
            .as_bytes()
            .to_vec();
        (item_s, key_s)
    } else {
        (b", ".to_vec(), b": ".to_vec())
    };

    let mut bytes = Vec::new();
    let fmt = CustomSeparators {
        item_sep,
        key_sep,
    };
    if sort_keys == Some(true) {
        let json_val = serde_json::to_value(value).map_err(|error| {
            Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(error)
        })?;
        let sorted = sort_json_keys(json_val);
        sorted
            .serialize(&mut Serializer::with_formatter(&mut bytes, fmt))
            .map_err(|error| {
                Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON")
                    .with_source(error)
            })?;
    } else {
        value
            .serialize(&mut Serializer::with_formatter(&mut bytes, fmt))
            .map_err(|error| {
                Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON")
                    .with_source(error)
            })?;
    }
    let mut text = String::from_utf8(bytes).map_err(|error| {
        Error::new(ErrorKind::InvalidOperation, "JSON is not UTF-8").with_source(error)
    })?;
    if ensure_ascii == Some(true) {
        text = escape_non_ascii_json(&text);
    }
    Ok(Value::from_safe_string(text))
}
