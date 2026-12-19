use crate::{valid_value, MAX_DIMS};
use std::io::{BufRead, Read};

const MAX_LINE: usize = 1024 * 1024;

/// Visit a row once. A line is bounded before parsing or allocating the next row.
pub(crate) fn scan(
    mut reader: impl BufRead,
    expected: Option<usize>,
    mut visit: impl FnMut(&[f64]) -> Result<(), String>,
) -> Result<usize, String> {
    let mut width = expected;
    let mut buf = Vec::new();
    let mut n = 0;
    loop {
        buf.clear();
        let line = n + 1;
        let length = reader
            .by_ref()
            .take((MAX_LINE + 1) as u64)
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("line {line}: {e}"))?;
        if length == 0 {
            break;
        }
        if length > MAX_LINE {
            return Err(format!("line {line}: exceeds 1 MiB"));
        }
        // Windows PowerShell can emit a UTF-8 preamble when starting a pipe.
        let mut bytes = buf.as_slice();
        if line == 1 {
            while let Some(rest) = bytes.strip_prefix(b"\xef\xbb\xbf") {
                bytes = rest;
            }
        }
        let row: Vec<f64> = serde_json::from_slice(bytes).map_err(|e| {
            format!(
                "line {line}, column {}: expected a numeric JSON array",
                e.column()
            )
        })?;
        if !(1..=MAX_DIMS).contains(&row.len()) {
            return Err(format!("line {line}: expected 1 to {MAX_DIMS} coordinates"));
        }
        let dims = *width.get_or_insert(row.len());
        if row.len() != dims {
            return Err(format!(
                "line {line}: expected {dims} coordinates, got {}",
                row.len()
            ));
        }
        if let Some(j) = row.iter().position(|&x| !valid_value(x)) {
            return Err(format!(
                "line {line}: invalid or out-of-range coordinate {j}"
            ));
        }
        if n == 1_000_000_000 {
            return Err("batch exceeds one billion rows".into());
        }
        visit(&row)?;
        n += 1;
    }
    if n == 0 {
        return Err("empty embedding batch".into());
    }
    Ok(n)
}
