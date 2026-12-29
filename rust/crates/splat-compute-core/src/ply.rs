//! High-speed native streaming binary little-endian 3DGS PLY validator and header tagger.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use thiserror::Error;

pub const MAX_PLY_HEADER_BYTES: usize = 64 * 1024; // 64 KiB
pub const MAX_PLY_VERTICES: u64 = 50_000_000;
pub const PLY_VALIDATE_CHUNK_VERTICES: usize = 65_536;

pub const REQUIRED_3DGS_PROPERTIES: &[&str] = &[
    "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
];

#[derive(Debug, Error)]
pub enum PlyError {
    #[error("{0}")]
    Invalid(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

impl PlyError {
    fn invalid(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlyProperty {
    pub name: String,
    pub byte_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlyHeaderInfo {
    pub header_bytes: usize,
    pub vertex_count: u64,
    pub vertex_stride: usize,
    pub vertex_properties: Vec<PlyProperty>,
    pub sh_degree: u8,
}

fn f_rest_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^f_rest_(0|[1-9][0-9]*)$").unwrap())
}

fn sh_rest_count_to_degree(rest_count: usize) -> Option<u8> {
    match rest_count {
        0 => Some(0),
        9 => Some(1),
        24 => Some(2),
        45 => Some(3),
        _ => None,
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Parse and validate a bounded binary little-endian 3DGS PLY header with default limits.
pub fn parse_ply_header(path: &Path) -> Result<PlyHeaderInfo, PlyError> {
    parse_ply_header_with_limits(path, MAX_PLY_HEADER_BYTES, MAX_PLY_VERTICES)
}

/// Parse and validate a bounded binary little-endian 3DGS PLY header.
pub fn parse_ply_header_with_limits(
    path: &Path,
    max_header_bytes: usize,
    max_vertices: u64,
) -> Result<PlyHeaderInfo, PlyError> {
    let mut file = File::open(path)?;
    let mut head = vec![0u8; max_header_bytes.saturating_add(1)];
    let mut read_total = 0usize;
    while read_total < head.len() {
        let n = file.read(&mut head[read_total..])?;
        if n == 0 {
            break;
        }
        read_total += n;
    }
    head.truncate(read_total);

    parse_ply_header_bytes(&head, max_header_bytes, max_vertices)
}

/// Parse and validate a bounded binary little-endian 3DGS PLY header from a byte slice.
pub fn parse_ply_header_bytes(
    head: &[u8],
    max_header_bytes: usize,
    max_vertices: u64,
) -> Result<PlyHeaderInfo, PlyError> {
    let end_lf = b"end_header\n";
    let end_crlf = b"end_header\r\n";
    let idx_lf = find_subslice(head, end_lf);
    let idx_crlf = find_subslice(head, end_crlf);

    let header_end = match (idx_lf, idx_crlf) {
        (Some(lf), Some(crlf)) if lf < crlf => lf + end_lf.len(),
        (Some(lf), None) => lf + end_lf.len(),
        (_, Some(crlf)) => crlf + end_crlf.len(),
        (None, None) => {
            return Err(PlyError::invalid(format!(
                "PLY header missing 'end_header' within {max_header_bytes} bytes"
            )));
        }
    };

    if header_end > max_header_bytes {
        return Err(PlyError::invalid(format!(
            "PLY header exceeds maximum size of {max_header_bytes} bytes"
        )));
    }

    let header_slice = &head[..header_end];
    if !header_slice.is_ascii() {
        return Err(PlyError::invalid("PLY header must be valid ASCII"));
    }
    let header_text = std::str::from_utf8(header_slice)
        .map_err(|_| PlyError::invalid("PLY header must be valid ASCII"))?;

    let lines: Vec<&str> = header_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.first().copied() != Some("ply") {
        return Err(PlyError::invalid(
            "Invalid PLY header: missing 'ply' magic line",
        ));
    }

    let mut fmt_seen = false;
    let mut element_seen = false;
    let mut cur_name: Option<String> = None;
    let mut cur_count: u64 = 0;
    let mut cur_props: Vec<PlyProperty> = Vec::new();
    let mut cur_prop_names: HashSet<String> = HashSet::new();

    for &line in &lines[1..] {
        if line == "end_header" {
            break;
        }
        if line.starts_with("comment ") || line == "comment" || line.starts_with("obj_info ") {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "format" => {
                if fmt_seen {
                    return Err(PlyError::invalid("Duplicate format line in PLY header"));
                }
                if tokens.len() != 3 || tokens[1] != "binary_little_endian" || tokens[2] != "1.0" {
                    return Err(PlyError::invalid(format!(
                        "Unsupported PLY format {line:?}; expected 'format binary_little_endian 1.0'"
                    )));
                }
                fmt_seen = true;
            }
            "element" => {
                if cur_name.is_some() || element_seen {
                    return Err(PlyError::invalid(
                        "Multiple PLY elements are not supported; expected single 'element vertex'",
                    ));
                }
                if tokens.len() != 3 {
                    return Err(PlyError::invalid(format!(
                        "Malformed PLY element line: {line:?}"
                    )));
                }
                let ename = tokens[1];
                if ename != "vertex" {
                    return Err(PlyError::invalid(format!(
                        "Unsupported PLY element {ename:?}; only a single 'element vertex' is supported"
                    )));
                }
                let parsed: i64 = tokens[2].parse().map_err(|_| {
                    PlyError::invalid(format!("Invalid PLY element count in {line:?}"))
                })?;
                if parsed < 0 {
                    return Err(PlyError::invalid(format!(
                        "Negative PLY element count in {line:?}"
                    )));
                }
                cur_name = Some(ename.to_string());
                cur_count = parsed as u64;
                element_seen = true;
            }
            "property" => {
                let Some(ref elem_name) = cur_name else {
                    return Err(PlyError::invalid(format!(
                        "PLY property declared before element: {line:?}"
                    )));
                };
                if tokens.get(1).copied() == Some("list") {
                    return Err(PlyError::invalid(format!(
                        "List properties are not supported in binary 3DGS PLY ({line:?})"
                    )));
                }
                if tokens.len() != 3 {
                    return Err(PlyError::invalid(format!(
                        "Malformed PLY property line: {line:?}"
                    )));
                }
                let ptype = tokens[1];
                let pname = tokens[2];
                if !cur_prop_names.insert(pname.to_string()) {
                    return Err(PlyError::invalid(format!(
                        "Duplicate PLY property name {pname:?} in element {elem_name:?}"
                    )));
                }
                match ptype {
                    "float" | "float32" => {
                        cur_props.push(PlyProperty {
                            name: pname.to_string(),
                            byte_size: 4,
                        });
                    }
                    _ => {
                        return Err(PlyError::invalid(format!(
                            "Unsupported PLY vertex property type {ptype:?} for {pname:?}; only float/float32 is supported"
                        )));
                    }
                }
            }
            _ => {
                return Err(PlyError::invalid(format!(
                    "Unsupported PLY header directive: {line:?}"
                )));
            }
        }
    }

    if !fmt_seen {
        return Err(PlyError::invalid("PLY header missing format declaration"));
    }
    if cur_name.as_deref() != Some("vertex") {
        return Err(PlyError::invalid(
            "PLY header must contain exactly one 'element vertex'",
        ));
    }
    if cur_count == 0 {
        return Err(PlyError::invalid("PLY vertex count must be > 0"));
    }
    if cur_count > max_vertices {
        return Err(PlyError::invalid(format!(
            "PLY vertex count {cur_count} exceeds limit {max_vertices}"
        )));
    }

    let missing: Vec<&str> = REQUIRED_3DGS_PROPERTIES
        .iter()
        .copied()
        .filter(|req| !cur_prop_names.contains(*req))
        .collect();
    if !missing.is_empty() {
        return Err(PlyError::invalid(format!(
            "PLY missing required 3DGS vertex properties: {}",
            missing.join(", ")
        )));
    }

    let mut rest_indices = Vec::new();
    for name in &cur_prop_names {
        if name.starts_with("f_rest_") {
            let caps = f_rest_re().captures(name).ok_or_else(|| {
                PlyError::invalid(format!(
                    "Malformed SH rest property name {name:?}; expected canonical f_rest_<index>"
                ))
            })?;
            let idx: usize = caps[1].parse().map_err(|_| {
                PlyError::invalid(format!("Invalid SH rest property index in {name:?}"))
            })?;
            rest_indices.push(idx);
        }
    }

    let rest_count = rest_indices.len();
    let sh_degree = sh_rest_count_to_degree(rest_count).ok_or_else(|| {
        PlyError::invalid(format!(
            "Unsupported f_rest_* count {rest_count}; expected one of [0, 9, 24, 45]"
        ))
    })?;
    if rest_count > 0 {
        rest_indices.sort_unstable();
        if rest_indices
            .iter()
            .enumerate()
            .any(|(expected, &actual)| expected != actual)
        {
            return Err(PlyError::invalid(format!(
                "Non-contiguous f_rest_* indices; expected exact range 0..{}",
                rest_count - 1
            )));
        }
    }

    let vertex_stride = cur_props.iter().map(|p| p.byte_size).sum();

    Ok(PlyHeaderInfo {
        header_bytes: header_end,
        vertex_count: cur_count,
        vertex_stride,
        vertex_properties: cur_props,
        sh_degree,
    })
}

/// Fast zero-allocation little-endian float32 finiteness scan over an aligned or unaligned byte slice.
#[inline]
pub fn check_float32_buffer_finite(buf: &[u8]) -> bool {
    if !buf.len().is_multiple_of(4) {
        return false;
    }
    for chunk in buf.chunks_exact(4) {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // IEEE-754 float32 is NaN or +/-Inf iff all 8 exponent bits (0x7F80_0000) are set.
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            return false;
        }
    }
    true
}

/// Validate binary little-endian float32 3DGS PLY header, exact byte length, and 100% of vertex floats.
pub fn validate_splat_ply_file(path: &Path) -> Result<PlyHeaderInfo, PlyError> {
    validate_splat_ply_file_with_limits(
        path,
        MAX_PLY_HEADER_BYTES,
        MAX_PLY_VERTICES,
        PLY_VALIDATE_CHUNK_VERTICES,
    )
}

pub fn validate_splat_ply_file_with_limits(
    path: &Path,
    max_header_bytes: usize,
    max_vertices: u64,
    chunk_vertices: usize,
) -> Result<PlyHeaderInfo, PlyError> {
    let info = parse_ply_header_with_limits(path, max_header_bytes, max_vertices)?;
    let actual_size = fs::metadata(path)?.len();
    let payload_size = info
        .vertex_count
        .checked_mul(info.vertex_stride as u64)
        .ok_or_else(|| PlyError::invalid("PLY byte size overflow"))?;
    let expected_size = (info.header_bytes as u64)
        .checked_add(payload_size)
        .ok_or_else(|| PlyError::invalid("PLY byte size overflow"))?;
    if actual_size != expected_size {
        return Err(PlyError::invalid(format!(
            "PLY byte size mismatch: expected {expected_size} bytes from header, got {actual_size}"
        )));
    }

    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(info.header_bytes as u64))?;

    let batch_rows = chunk_vertices.max(1) as u64;
    let buf_capacity = (batch_rows.min(info.vertex_count) as usize)
        .saturating_mul(info.vertex_stride)
        .max(info.vertex_stride);
    let mut buf = vec![0u8; buf_capacity];

    let mut remaining = info.vertex_count;
    while remaining > 0 {
        let take = batch_rows.min(remaining) as usize;
        let expected_chunk = take * info.vertex_stride;
        let slice = &mut buf[..expected_chunk];
        file.read_exact(slice).map_err(|err| {
            if err.kind() == io::ErrorKind::UnexpectedEof {
                PlyError::invalid("Unexpected EOF while reading PLY vertex records")
            } else {
                PlyError::Io(err)
            }
        })?;
        if !check_float32_buffer_finite(slice) {
            return Err(PlyError::invalid(
                "PLY contains non-finite (NaN/Inf) splat attribute",
            ));
        }
        remaining -= take as u64;
    }

    Ok(info)
}

/// Copy a binary 3DGS PLY while inserting ASCII comment lines into the header atomically.
pub fn tag_ply_copy(
    src_path: &Path,
    dst_path: &Path,
    comments: &[String],
) -> Result<PlyHeaderInfo, PlyError> {
    let info = parse_ply_header(src_path)?;
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = dst_path.with_extension("ply.tmp");

    {
        let mut src = BufReader::new(File::open(src_path)?);
        let mut raw_header = vec![0u8; info.header_bytes];
        src.read_exact(&mut raw_header)?;
        let header_str = std::str::from_utf8(&raw_header)
            .map_err(|_| PlyError::invalid("PLY header must be valid ASCII"))?;

        let mut out_lines = Vec::new();
        let mut inserted = false;
        for line in header_str.lines() {
            out_lines.push(line.to_string());
            if !inserted && line.starts_with("format ") {
                for comment in comments {
                    let sanitized = comment
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !sanitized.is_empty() {
                        out_lines.push(format!("comment {sanitized}"));
                    }
                }
                inserted = true;
            }
        }
        let new_header = format!("{}\n", out_lines.join("\n"));

        let mut dst = BufWriter::new(File::create(&tmp_path)?);
        dst.write_all(new_header.as_bytes())?;
        io::copy(&mut src, &mut dst)?;
        dst.flush()?;
    }

    #[cfg(windows)]
    if dst_path.exists() {
        let _ = fs::remove_file(dst_path);
    }
    fs::rename(&tmp_path, dst_path)?;
    parse_ply_header(dst_path)
}
