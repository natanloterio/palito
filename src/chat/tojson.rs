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

/// Calls with `indent` keep minijinja's implementation; optional `ensure_ascii`
/// (`tojson(ensure_ascii=False)` in Flint / Qwen templates) is handled natively.
pub(super) fn tojson(value: &Value, indent: Option<Value>, args: Kwargs) -> Result<Value, Error> {
    if indent.is_some() {
        return filters::tojson(value, indent, args);
    }
    let ensure_ascii: Option<bool> = args.get("ensure_ascii")?;
    if args.args().next().is_some() {
        return filters::tojson(value, indent, args);
    }
    args.assert_all_used()?;
    let mut bytes = Vec::new();
    value
        .serialize(&mut Serializer::with_formatter(&mut bytes, Spaced))
        .map_err(|error| {
            Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(error)
        })?;
    let mut text = String::from_utf8(bytes).map_err(|error| {
        Error::new(ErrorKind::InvalidOperation, "JSON is not UTF-8").with_source(error)
    })?;
    if ensure_ascii == Some(true) {
        text = escape_non_ascii_json(&text);
    }
    Ok(Value::from_safe_string(text))
}
