//! Lightweight SH0 compact preview PLY builders matching `preview.py`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub const SH_C0: f64 = 0.282_094_791_773_878_14;

/// Convert normalized `[0, 1]` RGB to 3DGS SH0 DC coefficients.
#[inline]
pub fn rgb_to_sh0(r: f32, g: f32, b: f32) -> [f32; 3] {
    let c0 = SH_C0 as f32;
    [(r - 0.5) / c0, (g - 0.5) / c0, (b - 0.5) / c0]
}

fn sh0_ply_header(count: usize) -> String {
    format!(
        "ply\n\
format binary_little_endian 1.0\n\
element vertex {count}\n\
property float x\n\
property float y\n\
property float z\n\
property float f_dc_0\n\
property float f_dc_1\n\
property float f_dc_2\n\
property float opacity\n\
property float scale_0\n\
property float scale_1\n\
property float scale_2\n\
property float rot_0\n\
property float rot_1\n\
property float rot_2\n\
property float rot_3\n\
end_header\n"
    )
}

/// Write a binary little-endian SH0 3DGS PLY atomically.
///
/// Each vertex array has 14 floats:
/// `[x, y, z, f_dc_0, f_dc_1, f_dc_2, opacity_logit, sx, sy, sz, rw, rx, ry, rz]`.
pub fn write_sh0_preview_ply(output_path: &Path, vertices: &[[f32; 14]]) -> io::Result<usize> {
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = output_path.with_extension("ply.tmp");
    {
        let mut writer = BufWriter::new(File::create(&tmp_path)?);
        writer.write_all(sh0_ply_header(vertices.len()).as_bytes())?;
        for row in vertices {
            for &val in row {
                writer.write_all(&val.to_le_bytes())?;
            }
        }
        writer.flush()?;
    }
    #[cfg(windows)]
    if output_path.exists() {
        let _ = fs::remove_file(output_path);
    }
    fs::rename(&tmp_path, output_path)?;
    Ok(vertices.len())
}

/// Convert sparse `(x, y, z, r, g, b)` points into a MetalSplatter-compatible SH0 PLY.
pub fn write_sparse_points_as_splat_ply(
    output_path: &Path,
    points_xyz_rgb: &[(f32, f32, f32, u8, u8, u8)],
    point_scale_log: Option<f32>,
    max_points: usize,
) -> io::Result<usize> {
    if points_xyz_rgb.is_empty() {
        return write_sh0_preview_ply(output_path, &[]);
    }

    let stride = if points_xyz_rgb.len() > max_points && max_points > 0 {
        (points_xyz_rgb.len() / max_points).max(1)
    } else {
        1
    };
    let sampled: Vec<(f32, f32, f32, u8, u8, u8)> = points_xyz_rgb
        .iter()
        .step_by(stride)
        .take(max_points.max(1))
        .copied()
        .collect();

    let scale_log = point_scale_log.unwrap_or_else(|| {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for &(x, y, z, _, _, _) in &sampled {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        let diag = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2) + (max_z - min_z).powi(2))
            .sqrt();
        let radius = (diag * 0.0028).max(1e-4);
        radius.ln()
    });

    let opacity_logit = 2.2f32;
    let mut rows = Vec::with_capacity(sampled.len());
    for (x, y, z, r, g, b) in sampled {
        let [dc0, dc1, dc2] = rgb_to_sh0(
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
        );
        rows.push([
            x,
            y,
            z,
            dc0,
            dc1,
            dc2,
            opacity_logit,
            scale_log,
            scale_log,
            scale_log,
            1.0,
            0.0,
            0.0,
            0.0,
        ]);
    }

    write_sh0_preview_ply(output_path, &rows)
}
