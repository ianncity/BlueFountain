//! High-speed PC2 RAM-only image conditioning tuned for low-power laptop CPUs:
//! - 256-entry LUT contrast boost (zero float multiplies per pixel)
//! - Q8 fixed-point Rec.601 saturation boost
//! - Single-luma-weight 5-tap Contrast Adaptive Sharpening (no per-channel sqrt/div)

use crate::config::ConditioningConfig;

/// Reusable pre-allocated workspace for zero-allocation per-frame conditioning.
pub struct GradeWorkspace {
    scratch: Vec<u8>,
    contrast_lut: [u8; 256],
    cached_contrast: f32,
}

impl GradeWorkspace {
    pub fn new(side: usize) -> Self {
        let mut ws = Self {
            scratch: vec![0u8; side * side * 3],
            contrast_lut: [0; 256],
            cached_contrast: f32::NAN,
        };
        ws.refresh_lut(1.0);
        ws
    }

    fn refresh_lut(&mut self, contrast: f32) {
        if (self.cached_contrast - contrast).abs() < 1e-4 {
            return;
        }
        for (i, slot) in self.contrast_lut.iter_mut().enumerate() {
            let v = ((i as f32 - 127.5) * contrast + 127.5).round().clamp(0.0, 255.0);
            *slot = v as u8;
        }
        self.cached_contrast = contrast;
    }
}

/// Applies LUT contrast + fixed-point saturation + fast CAS sharpening completely in RAM.
pub fn apply(rgb: &mut [u8], side: usize, cfg: &ConditioningConfig, ws: &mut GradeWorkspace) {
    let expected = side * side * 3;
    if rgb.len() != expected || side < 3 {
        return;
    }
    if ws.scratch.len() != expected {
        ws.scratch.resize(expected, 0);
    }

    let do_contrast = (cfg.contrast - 1.0).abs() > 1e-3;
    let do_sat = (cfg.saturation - 1.0).abs() > 1e-3;

    if do_contrast && do_sat {
        ws.refresh_lut(cfg.contrast);
        let lut = &ws.contrast_lut;
        let sat_q8 = (cfg.saturation * 256.0).round() as i32;
        for px in rgb.chunks_exact_mut(3) {
            let r = lut[px[0] as usize] as i32;
            let g = lut[px[1] as usize] as i32;
            let b = lut[px[2] as usize] as i32;
            let luma = (77 * r + 150 * g + 29 * b) >> 8;
            px[0] = (luma + (((r - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
            px[1] = (luma + (((g - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
            px[2] = (luma + (((b - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
        }
    } else if do_contrast {
        ws.refresh_lut(cfg.contrast);
        let lut = &ws.contrast_lut;
        for b in rgb.iter_mut() {
            *b = lut[*b as usize];
        }
    } else if do_sat {
        let sat_q8 = (cfg.saturation * 256.0).round() as i32;
        for px in rgb.chunks_exact_mut(3) {
            let r = px[0] as i32;
            let g = px[1] as i32;
            let b = px[2] as i32;
            let luma = (77 * r + 150 * g + 29 * b) >> 8;
            px[0] = (luma + (((r - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
            px[1] = (luma + (((g - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
            px[2] = (luma + (((b - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
        }
    }

    if cfg.sharpen > 1e-3 {
        ws.scratch.copy_from_slice(rgb);
        apply_fast_cas(&ws.scratch, rgb, side, cfg.sharpen);
    }
}

/// Fast 5-tap integer CAS using green-channel contrast envelope & shared sharpening gain,
/// cutting per-frame float sqrts/divides from 1.6M down to zero.
fn apply_fast_cas(src: &[u8], dst: &mut [u8], side: usize, strength: f32) {
    // Fixed-point sharpening strength mapped cleanly from [0.0..1.0] -> [0..64] (out of 256).
    let k_q8 = (strength.clamp(0.0, 1.0) * 64.0).round() as i32;
    let stride = side * 3;

    for y in 1..side - 1 {
        let row = y * stride;
        let up = (y - 1) * stride;
        let dn = (y + 1) * stride;
        for x in 1..side - 1 {
            let i = row + x * 3;
            let l = i - 3;
            let r = i + 3;
            let u = up + x * 3;
            let d = dn + x * 3;

            // Adaptive local contrast weight from green channel (dominant luma component)
            let gc = src[i + 1] as i32;
            let gu = src[u + 1] as i32;
            let gd = src[d + 1] as i32;
            let gl = src[l + 1] as i32;
            let gr = src[r + 1] as i32;

            let min_g = gc.min(gu).min(gd).min(gl).min(gr);
            let max_g = gc.max(gu).max(gd).max(gl).max(gr);
            let headroom = min_g.min(255 - max_g).max(0);
            // Integer gain in [0..k_q8]: scales down automatically on clipping/flat highlights
            let w_q8 = (k_q8 * headroom) >> 7;
            if w_q8 == 0 {
                continue;
            }

            // Sharpen: center + w * (4*center - up - dn - left - right)
            for c in 0..3 {
                let mc = src[i + c] as i32;
                let ring = src[u + c] as i32
                    + src[d + c] as i32
                    + src[l + c] as i32
                    + src[r + c] as i32;
                let sharp = mc + (((4 * mc - ring) * w_q8) >> 8);
                dst[i + c] = sharp.clamp(0, 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_settings_leave_pixels_unchanged() {
        let side = 16;
        let mut rgb: Vec<u8> = (0..side * side * 3).map(|i| (i % 200) as u8).collect();
        let orig = rgb.clone();
        let mut ws = GradeWorkspace::new(side);
        let cfg = ConditioningConfig {
            sharpen: 0.0,
            contrast: 1.0,
            saturation: 1.0,
        };
        apply(&mut rgb, side, &cfg, &mut ws);
        assert_eq!(rgb, orig);
    }

    #[test]
    fn cas_enhances_edge_contrast_without_overflow() {
        let side = 8;
        let mut rgb = vec![60u8; side * side * 3];
        for y in 0..side {
            for x in 4..side {
                let idx = (y * side + x) * 3;
                rgb[idx..idx + 3].copy_from_slice(&[180, 180, 180]);
            }
        }
        let mut ws = GradeWorkspace::new(side);
        let cfg = ConditioningConfig {
            sharpen: 0.25,
            contrast: 1.0,
            saturation: 1.0,
        };
        apply(&mut rgb, side, &cfg, &mut ws);
        let left_edge = rgb[(3 * side + 3) * 3];
        let right_edge = rgb[(3 * side + 4) * 3];
        assert!(left_edge < 60, "expected left dark edge to deepen, got {left_edge}");
        assert!(right_edge > 180, "expected right bright edge to pop, got {right_edge}");
    }

    #[test]
    #[ignore = "benchmarks 736x736 grade speed"]
    fn grade_736_speed_probe() {
        let side = 736;
        let mut rgb = vec![120u8; side * side * 3];
        let mut ws = GradeWorkspace::new(side);
        let cfg = ConditioningConfig::default();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            apply(&mut rgb, side, &cfg, &mut ws);
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
        eprintln!("grade::apply 736x736 avg: {avg_ms:.2} ms");
        assert!(avg_ms < 25.0, "grade too slow: {avg_ms:.2} ms");
    }
}
