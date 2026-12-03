//! High-speed PC2 RAM-only image conditioning tuned for low-power laptop CPUs:
//! - Optional single-pass fused resize (`src->dst`) + LUT contrast + Q8 Rec.601 saturation
//! - Branchless planar 5-tap Contrast Adaptive Sharpening vectorizable under SSE2/SSE4.2/AVX2
//! - Direct output to target model tensor layout (`f16` or `f32` NCHW via `[T; 256]` LUT)

use crate::config::ConditioningConfig;

/// Fixed-point Q8 bilinear sample along one axis (`w0_q8 + w1_q8 == 256`).
#[derive(Clone, Copy, Debug)]
pub struct AxisSample {
    pub i0: usize,
    pub i1: usize,
    pub w0_q8: i32,
    pub w1_q8: i32,
}

/// Builds a Q8 fixed-point bilinear resize table mapping `dst_side` samples onto `src_side`.
pub fn build_axis_lut(src_side: usize, dst_side: usize) -> Vec<AxisSample> {
    let scale = src_side as f32 / dst_side as f32;
    let max_idx = src_side.saturating_sub(1);
    (0..dst_side)
        .map(|dst| {
            let src_pos = ((dst as f32 + 0.5) * scale - 0.5).clamp(0.0, max_idx as f32);
            let i0 = src_pos.floor() as usize;
            let i1 = (i0 + 1).min(max_idx);
            let w1_q8 = (((src_pos - i0 as f32) * 256.0).round() as i32).clamp(0, 256);
            AxisSample {
                i0,
                i1,
                w0_q8: 256 - w1_q8,
                w1_q8,
            }
        })
        .collect()
}

/// Reusable pre-allocated workspace for zero-allocation per-frame conditioning and planar resize.
pub struct GradeWorkspace {
    #[cfg(test)]
    scratch: Vec<u8>,
    vrow: Vec<u8>,
    plane_r: Vec<u8>,
    plane_g: Vec<u8>,
    plane_b: Vec<u8>,
    w_row: Vec<i16>,
    line_u8: Vec<u8>,
    #[cfg(test)]
    contrast_lut: [u8; 256],
    #[cfg(test)]
    cached_contrast: f32,
}

impl GradeWorkspace {
    pub fn new(side: usize) -> Self {
        #[cfg(test)]
        let mut ws = Self {
            scratch: Vec::new(),
            vrow: Vec::new(),
            plane_r: Vec::new(),
            plane_g: Vec::new(),
            plane_b: Vec::new(),
            w_row: Vec::new(),
            line_u8: Vec::new(),
            contrast_lut: [0; 256],
            cached_contrast: f32::NAN,
        };
        #[cfg(not(test))]
        let ws = Self {
            vrow: Vec::new(),
            plane_r: Vec::new(),
            plane_g: Vec::new(),
            plane_b: Vec::new(),
            w_row: Vec::new(),
            line_u8: Vec::new(),
        };
        let _ = side;
        #[cfg(test)]
        ws.refresh_lut(1.0);
        ws
    }

    #[cfg(test)]
    fn refresh_lut(&mut self, contrast: f32) {
        if (self.cached_contrast - contrast).abs() < 1e-4 {
            return;
        }
        for (i, slot) in self.contrast_lut.iter_mut().enumerate() {
            let v = ((i as f32 - 127.5) * contrast + 127.5)
                .round()
                .clamp(0.0, 255.0);
            *slot = v as u8;
        }
        self.cached_contrast = contrast;
    }

    fn ensure_planes(&mut self, src_side: usize, dst_side: usize) {
        let vlen = src_side * 3;
        if self.vrow.len() != vlen {
            self.vrow.resize(vlen, 0);
        }
        let plane = dst_side * dst_side;
        if self.plane_r.len() != plane {
            self.plane_r.resize(plane, 0);
            self.plane_g.resize(plane, 0);
            self.plane_b.resize(plane, 0);
        }
        if self.w_row.len() != dst_side {
            self.w_row.resize(dst_side, 0);
            self.line_u8.resize(dst_side, 0);
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn grade_rgb_triplet<const DO_CONTRAST: bool, const DO_SAT: bool>(
    mut r: u8,
    mut g: u8,
    mut b: u8,
    lut: &[u8; 256],
    sat_q8: i32,
) -> (u8, u8, u8) {
    if DO_CONTRAST {
        r = lut[r as usize];
        g = lut[g as usize];
        b = lut[b as usize];
    }
    if DO_SAT {
        let ri = r as i32;
        let gi = g as i32;
        let bi = b as i32;
        let luma = (77 * ri + 150 * gi + 29 * bi) >> 8;
        r = (luma + (((ri - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
        g = (luma + (((gi - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
        b = (luma + (((bi - luma) * sat_q8) >> 8)).clamp(0, 255) as u8;
    }
    (r, g, b)
}

#[cfg(test)]
fn grade_inplace_mode<const DO_CONTRAST: bool, const DO_SAT: bool>(
    rgb: &mut [u8],
    lut: &[u8; 256],
    sat_q8: i32,
) {
    if DO_CONTRAST && !DO_SAT {
        for v in rgb.iter_mut() {
            *v = lut[*v as usize];
        }
        return;
    }
    for px in rgb.chunks_exact_mut(3) {
        let (r, g, b) = grade_rgb_triplet::<DO_CONTRAST, DO_SAT>(px[0], px[1], px[2], lut, sat_q8);
        px[0] = r;
        px[1] = g;
        px[2] = b;
    }
}

#[cfg(test)]
fn grade_copy_mode<const DO_CONTRAST: bool, const DO_SAT: bool>(
    src: &[u8],
    dst: &mut [u8],
    lut: &[u8; 256],
    sat_q8: i32,
) {
    if !DO_CONTRAST && !DO_SAT {
        dst.copy_from_slice(src);
        return;
    }
    for (spx, dpx) in src.chunks_exact(3).zip(dst.chunks_exact_mut(3)) {
        let (r, g, b) =
            grade_rgb_triplet::<DO_CONTRAST, DO_SAT>(spx[0], spx[1], spx[2], lut, sat_q8);
        dpx[0] = r;
        dpx[1] = g;
        dpx[2] = b;
    }
}

#[cfg(test)]
fn copy_border_rgb(src: &[u8], dst: &mut [u8], side: usize) {
    let stride = side * 3;
    dst[..stride].copy_from_slice(&src[..stride]);
    dst[(side - 1) * stride..side * stride].copy_from_slice(&src[(side - 1) * stride..side * stride]);
    for y in 1..side - 1 {
        let row = y * stride;
        dst[row..row + 3].copy_from_slice(&src[row..row + 3]);
        dst[row + stride - 3..row + stride].copy_from_slice(&src[row + stride - 3..row + stride]);
    }
}

/// Applies LUT contrast + fixed-point saturation + fast CAS sharpening in-place in RAM.
#[cfg(test)]
pub fn apply(rgb: &mut [u8], side: usize, cfg: &ConditioningConfig, ws: &mut GradeWorkspace) {
    let expected = side * side * 3;
    if rgb.len() != expected || side < 3 {
        return;
    }

    let do_contrast = (cfg.contrast - 1.0).abs() > 1e-3;
    let do_sat = (cfg.saturation - 1.0).abs() > 1e-3;
    let do_sharpen = cfg.sharpen > 1e-3;
    if !do_contrast && !do_sat && !do_sharpen {
        return;
    }

    if do_contrast {
        ws.refresh_lut(cfg.contrast);
    }
    let sat_q8 = (cfg.saturation * 256.0).round() as i32;

    if !do_sharpen {
        match (do_contrast, do_sat) {
            (true, true) => grade_inplace_mode::<true, true>(rgb, &ws.contrast_lut, sat_q8),
            (true, false) => grade_inplace_mode::<true, false>(rgb, &ws.contrast_lut, sat_q8),
            (false, true) => grade_inplace_mode::<false, true>(rgb, &ws.contrast_lut, sat_q8),
            (false, false) => {}
        }
        return;
    }

    // Write contrast+saturation straight into scratch so CAS reads scratch -> rgb without an extra memcpy.
    if ws.scratch.len() != expected {
        ws.scratch.resize(expected, 0);
    }
    match (do_contrast, do_sat) {
        (true, true) => grade_copy_mode::<true, true>(rgb, &mut ws.scratch, &ws.contrast_lut, sat_q8),
        (true, false) => grade_copy_mode::<true, false>(rgb, &mut ws.scratch, &ws.contrast_lut, sat_q8),
        (false, true) => grade_copy_mode::<false, true>(rgb, &mut ws.scratch, &ws.contrast_lut, sat_q8),
        (false, false) => grade_copy_mode::<false, false>(rgb, &mut ws.scratch, &ws.contrast_lut, sat_q8),
    }
    if do_contrast || do_sat {
        copy_border_rgb(&ws.scratch, rgb, side);
    }
    apply_fast_cas_interleaved(&ws.scratch, rgb, side, cfg.sharpen);
}

/// Fast 5-tap integer CAS using green-channel contrast envelope & shared sharpening gain,
/// cutting per-frame float sqrts/divides down to zero.
#[cfg(test)]
fn apply_fast_cas_interleaved(src: &[u8], dst: &mut [u8], side: usize, strength: f32) {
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

            let gc = src[i + 1] as i32;
            let gu = src[u + 1] as i32;
            let gd = src[d + 1] as i32;
            let gl = src[l + 1] as i32;
            let gr = src[r + 1] as i32;

            let min_g = gc.min(gu).min(gd).min(gl).min(gr);
            let max_g = gc.max(gu).max(gd).max(gl).max(gr);
            let headroom = min_g.min(255 - max_g).max(0);
            let w_q8 = (k_q8 * headroom) >> 7;
            if w_q8 == 0 {
                dst[i] = src[i];
                dst[i + 1] = src[i + 1];
                dst[i + 2] = src[i + 2];
                continue;
            }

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

/// Fast row-wise SIMD vertical blend followed by contiguous horizontal bilinear into planar u8,
/// grading each 640-byte output row immediately while it resides in L1 cache.
#[allow(clippy::too_many_arguments)]
fn resize_grade_rgb_to_planes(
    rgb: &[u8],
    src_side: usize,
    dst_side: usize,
    x_lut: &[AxisSample],
    y_lut: &[AxisSample],
    do_contrast: bool,
    contrast: f32,
    do_sat: bool,
    saturation: f32,
    vrow: &mut [u8],
    pr: &mut [u8],
    pg: &mut [u8],
    pb: &mut [u8],
) {
    let src_stride = src_side * 3;
    for (oy, ys) in y_lut.iter().enumerate() {
        let r0 = &rgb[ys.i0 * src_stride..(ys.i0 + 1) * src_stride];
        let r1 = &rgb[ys.i1 * src_stride..(ys.i1 + 1) * src_stride];
        let wy0 = ys.w0_q8 as u16;
        let wy1 = ys.w1_q8 as u16;
        let vslice = &mut vrow[..src_stride];
        for i in 0..src_stride {
            vslice[i] = ((r0[i] as u16 * wy0 + r1[i] as u16 * wy1 + 128) >> 8) as u8;
        }

        let dst_row = oy * dst_side;
        let dr = &mut pr[dst_row..dst_row + dst_side];
        let dg = &mut pg[dst_row..dst_row + dst_side];
        let db = &mut pb[dst_row..dst_row + dst_side];
        let (pixels, _) = vslice.as_chunks::<3>();
        for ((xs, r), (g, b)) in x_lut.iter().zip(dr.iter_mut()).zip(dg.iter_mut().zip(db.iter_mut())) {
            let left = &pixels[xs.i0];
            let right = &pixels[xs.i1];
            let wx0 = xs.w0_q8 as u16;
            let wx1 = xs.w1_q8 as u16;
            *r = ((left[0] as u16 * wx0 + right[0] as u16 * wx1 + 128) >> 8) as u8;
            *g = ((left[1] as u16 * wx0 + right[1] as u16 * wx1 + 128) >> 8) as u8;
            *b = ((left[2] as u16 * wx0 + right[2] as u16 * wx1 + 128) >> 8) as u8;
        }

        match (do_contrast, do_sat) {
            (true, true) => grade_planes_mode::<true, true>(dr, dg, db, contrast, saturation),
            (true, false) => grade_planes_mode::<true, false>(dr, dg, db, contrast, saturation),
            (false, true) => grade_planes_mode::<false, true>(dr, dg, db, contrast, saturation),
            (false, false) => {}
        }
    }
}

fn resize_rgb_to_planes(
    rgb: &[u8],
    src_side: usize,
    dst_side: usize,
    x_lut: &[AxisSample],
    y_lut: &[AxisSample],
    vrow: &mut [u8],
    pr: &mut [u8],
    pg: &mut [u8],
    pb: &mut [u8],
) {
    resize_grade_rgb_to_planes(
        rgb, src_side, dst_side, x_lut, y_lut, false, 1.0, false, 1.0, vrow, pr, pg, pb,
    );
}

fn deinterleave_rgb_to_planes(rgb: &[u8], pr: &mut [u8], pg: &mut [u8], pb: &mut [u8]) {
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        pr[i] = px[0];
        pg[i] = px[1];
        pb[i] = px[2];
    }
}

fn grade_planes_mode<const DO_CONTRAST: bool, const DO_SAT: bool>(
    pr: &mut [u8],
    pg: &mut [u8],
    pb: &mut [u8],
    contrast: f32,
    saturation: f32,
) {
    if !DO_CONTRAST && !DO_SAT {
        return;
    }
    let c_delta_q7 = ((contrast - 1.0) * 128.0).round().clamp(-128.0, 128.0) as i16;
    let sat_delta_q7 = ((saturation - 1.0) * 128.0).round().clamp(-128.0, 128.0) as i16;
    for ((r_ref, g_ref), b_ref) in pr.iter_mut().zip(pg.iter_mut()).zip(pb.iter_mut()) {
        let mut ri = *r_ref as i16;
        let mut gi = *g_ref as i16;
        let mut bi = *b_ref as i16;
        if DO_CONTRAST {
            ri = (ri + (((ri - 128) * c_delta_q7) >> 7)).clamp(0, 255);
            gi = (gi + (((gi - 128) * c_delta_q7) >> 7)).clamp(0, 255);
            bi = (bi + (((bi - 128) * c_delta_q7) >> 7)).clamp(0, 255);
        }
        if DO_SAT {
            let luma = (38 * ri + 75 * gi + 15 * bi) >> 7;
            ri = (ri + (((ri - luma) * sat_delta_q7) >> 7)).clamp(0, 255);
            gi = (gi + (((gi - luma) * sat_delta_q7) >> 7)).clamp(0, 255);
            bi = (bi + (((bi - luma) * sat_delta_q7) >> 7)).clamp(0, 255);
        }
        *r_ref = ri as u8;
        *g_ref = gi as u8;
        *b_ref = bi as u8;
    }
}

fn map_row_via_lut<T: Copy>(src: &[u8], dst: &mut [T], lut: &[T; 256]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = lut[s as usize];
    }
}

fn sharpen_samples_scalar(rows: [&[u8]; 5], weights: &[i16], dst: &mut [u8], start: usize) {
    let [center, up, down, left, right] = rows;
    for x in start..dst.len() {
        let mid = i32::from(center[x]);
        let ring = i32::from(up[x]) + i32::from(down[x]) + i32::from(left[x]) + i32::from(right[x]);
        let sharp = mid + (((4 * mid - ring) * i32::from(weights[x])) >> 8);
        dst[x] = sharp.clamp(0, 255) as u8;
    }
}

#[inline]
fn sharpen_samples(rows: [&[u8]; 5], weights: &[i16], dst: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    let start = {
        use std::arch::x86_64::*;

        let end = dst.len() / 8 * 8;
        // SSE2 is part of x86-64. The caller supplies one byte in each row and
        // one weight for every destination pixel, including each complete block.
        assert!(rows.iter().all(|row| row.len() >= dst.len()) && weights.len() >= dst.len());
        unsafe {
            let zero = _mm_setzero_si128();
            for x in (0..end).step_by(8) {
                let load = |row: &[u8]| {
                    _mm_unpacklo_epi8(_mm_loadl_epi64(row.as_ptr().add(x).cast()), zero)
                };
                let mid = load(rows[0]);
                let ring = _mm_add_epi16(
                    _mm_add_epi16(load(rows[1]), load(rows[2])),
                    _mm_add_epi16(load(rows[3]), load(rows[4])),
                );
                let delta = _mm_sub_epi16(_mm_slli_epi16::<2>(mid), ring);
                let w = _mm_loadu_si128(weights.as_ptr().add(x).cast());
                // Combine both halves of the signed product before the Q8 shift.
                let lo = _mm_mullo_epi16(delta, w);
                let hi = _mm_mulhi_epi16(delta, w);
                let correction = _mm_or_si128(_mm_srli_epi16::<8>(lo), _mm_slli_epi16::<8>(hi));
                let pixels = _mm_packus_epi16(_mm_add_epi16(mid, correction), zero);
                _mm_storel_epi64(dst.as_mut_ptr().add(x).cast(), pixels);
            }
        }
        end
    };
    #[cfg(not(target_arch = "x86_64"))]
    let start = 0;
    sharpen_samples_scalar(rows, weights, dst, start);
}

#[allow(clippy::too_many_arguments)]
fn cas_plane_row_to_nchw<T: Copy>(
    src: &[u8],
    row: usize,
    up: usize,
    dn: usize,
    side: usize,
    w_row: &[i16],
    line_u8: &mut [u8],
    norm_lut: &[T; 256],
    dst: &mut [T],
) {
    let n = side - 2;
    let drow = &mut dst[row..row + side];
    drow[0] = norm_lut[src[row] as usize];
    drow[side - 1] = norm_lut[src[row + side - 1] as usize];

    let pc = &src[row + 1..row + 1 + n];
    let pu = &src[up + 1..up + 1 + n];
    let pd = &src[dn + 1..dn + 1 + n];
    let pl = &src[row..row + n];
    let pr = &src[row + 2..row + 2 + n];
    let w_sl = &w_row[..n];
    let l_sl = &mut line_u8[..n];

    sharpen_samples([pc, pu, pd, pl, pr], w_sl, l_sl);
    map_row_via_lut(l_sl, &mut drow[1..1 + n], norm_lut);
}

fn cas_planes_to_nchw<T: Copy>(
    ws: &mut GradeWorkspace,
    side: usize,
    strength: f32,
    norm_lut: &[T; 256],
    out_r: &mut [T],
    out_g: &mut [T],
    out_b: &mut [T],
) {
    let k_q8 = (strength.clamp(0.0, 1.0) * 64.0).round() as i16;
    let n = side - 2;
    let last_row = (side - 1) * side;

    map_row_via_lut(&ws.plane_r[..side], &mut out_r[..side], norm_lut);
    map_row_via_lut(&ws.plane_g[..side], &mut out_g[..side], norm_lut);
    map_row_via_lut(&ws.plane_b[..side], &mut out_b[..side], norm_lut);
    map_row_via_lut(
        &ws.plane_r[last_row..last_row + side],
        &mut out_r[last_row..last_row + side],
        norm_lut,
    );
    map_row_via_lut(
        &ws.plane_g[last_row..last_row + side],
        &mut out_g[last_row..last_row + side],
        norm_lut,
    );
    map_row_via_lut(
        &ws.plane_b[last_row..last_row + side],
        &mut out_b[last_row..last_row + side],
        norm_lut,
    );

    for y in 1..side - 1 {
        let row = y * side;
        let up = row - side;
        let dn = row + side;

        let gc = &ws.plane_g[row + 1..row + 1 + n];
        let gu = &ws.plane_g[up + 1..up + 1 + n];
        let gd = &ws.plane_g[dn + 1..dn + 1 + n];
        let gl = &ws.plane_g[row..row + n];
        let gr = &ws.plane_g[row + 2..row + 2 + n];
        let w_sl = &mut ws.w_row[..n];
        for x in 0..n {
            let c = gc[x];
            let min_g = c.min(gu[x]).min(gd[x]).min(gl[x]).min(gr[x]);
            let max_g = c.max(gu[x]).max(gd[x]).max(gl[x]).max(gr[x]);
            let headroom = min_g.min(255u8 - max_g) as i16;
            w_sl[x] = (k_q8 * headroom) >> 7;
        }

        cas_plane_row_to_nchw(
            &ws.plane_r,
            row,
            up,
            dn,
            side,
            &ws.w_row,
            &mut ws.line_u8,
            norm_lut,
            out_r,
        );
        cas_plane_row_to_nchw(
            &ws.plane_g,
            row,
            up,
            dn,
            side,
            &ws.w_row,
            &mut ws.line_u8,
            norm_lut,
            out_g,
        );
        cas_plane_row_to_nchw(
            &ws.plane_b,
            row,
            up,
            dn,
            side,
            &ws.w_row,
            &mut ws.line_u8,
            norm_lut,
            out_b,
        );
    }
}

/// Fused downscale (`src_side -> dst_side`), planar affine contrast + Q7 saturation, branchless
/// planar CAS, and direct normalization into NCHW `[3, dst_side, dst_side]` storage (`f16` or `f32`)
/// without modifying the caller's `rgb` buffer.
#[allow(clippy::too_many_arguments)]
pub fn prepare_nchw<T: Copy>(
    rgb: &[u8],
    src_side: usize,
    dst_side: usize,
    x_lut: &[AxisSample],
    y_lut: &[AxisSample],
    cfg: &ConditioningConfig,
    ws: &mut GradeWorkspace,
    norm_lut: &[T; 256],
    out: &mut [T],
) {
    let plane = dst_side * dst_side;
    if dst_side < 3
        || rgb.len() != src_side * src_side * 3
        || out.len() != plane * 3
        || (src_side != dst_side && (x_lut.len() != dst_side || y_lut.len() != dst_side))
    {
        return;
    }

    let do_contrast = (cfg.contrast - 1.0).abs() > 1e-3;
    let do_sat = (cfg.saturation - 1.0).abs() > 1e-3;
    let do_sharpen = cfg.sharpen > 1e-3;

    if !do_contrast && !do_sat && !do_sharpen {
        ws.ensure_planes(src_side, dst_side);
        if src_side == dst_side {
            deinterleave_rgb_to_planes(rgb, &mut ws.plane_r, &mut ws.plane_g, &mut ws.plane_b);
        } else {
            resize_rgb_to_planes(
                rgb,
                src_side,
                dst_side,
                x_lut,
                y_lut,
                &mut ws.vrow,
                &mut ws.plane_r,
                &mut ws.plane_g,
                &mut ws.plane_b,
            );
        }
        let (out_r, rest) = out.split_at_mut(plane);
        let (out_g, out_b) = rest.split_at_mut(plane);
        map_row_via_lut(&ws.plane_r, out_r, norm_lut);
        map_row_via_lut(&ws.plane_g, out_g, norm_lut);
        map_row_via_lut(&ws.plane_b, out_b, norm_lut);
        return;
    }

    ws.ensure_planes(src_side, dst_side);
    if src_side == dst_side {
        deinterleave_rgb_to_planes(rgb, &mut ws.plane_r, &mut ws.plane_g, &mut ws.plane_b);
        match (do_contrast, do_sat) {
            (true, true) => grade_planes_mode::<true, true>(
                &mut ws.plane_r,
                &mut ws.plane_g,
                &mut ws.plane_b,
                cfg.contrast,
                cfg.saturation,
            ),
            (true, false) => grade_planes_mode::<true, false>(
                &mut ws.plane_r,
                &mut ws.plane_g,
                &mut ws.plane_b,
                cfg.contrast,
                cfg.saturation,
            ),
            (false, true) => grade_planes_mode::<false, true>(
                &mut ws.plane_r,
                &mut ws.plane_g,
                &mut ws.plane_b,
                cfg.contrast,
                cfg.saturation,
            ),
            (false, false) => {}
        }
    } else {
        resize_grade_rgb_to_planes(
            rgb,
            src_side,
            dst_side,
            x_lut,
            y_lut,
            do_contrast,
            cfg.contrast,
            do_sat,
            cfg.saturation,
            &mut ws.vrow,
            &mut ws.plane_r,
            &mut ws.plane_g,
            &mut ws.plane_b,
        );
    }

    let (out_r, rest) = out.split_at_mut(plane);
    let (out_g, out_b) = rest.split_at_mut(plane);
    if !do_sharpen {
        map_row_via_lut(&ws.plane_r, out_r, norm_lut);
        map_row_via_lut(&ws.plane_g, out_g, norm_lut);
        map_row_via_lut(&ws.plane_b, out_b, norm_lut);
        return;
    }
    cas_planes_to_nchw(ws, dst_side, cfg.sharpen, norm_lut, out_r, out_g, out_b);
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
    fn fused_prepare_matches_interleaved_apply_at_same_side_and_downscales_cleanly() {
        let side = 16;
        let rgb: Vec<u8> = (0..side * side * 3)
            .map(|i| ((i * 37 + (i / 3) * 11) % 256) as u8)
            .collect();
        let cfg = ConditioningConfig::default();
        let mut ref_rgb = rgb.clone();
        let mut ws_ref = GradeWorkspace::new(side);
        apply(&mut ref_rgb, side, &cfg, &mut ws_ref);

        let mut lut = [0.0f32; 256];
        for (i, s) in lut.iter_mut().enumerate() {
            *s = i as f32 / 255.0;
        }
        let mut nchw = vec![0.0f32; 3 * side * side];
        let mut ws_fast = GradeWorkspace::new(side);
        prepare_nchw(&rgb, side, side, &[], &[], &cfg, &mut ws_fast, &lut, &mut nchw);
        let plane = side * side;
        let cas_only = ConditioningConfig {
            contrast: 1.0,
            saturation: 1.0,
            sharpen: cfg.sharpen,
        };
        let mut ref_cas = rgb.clone();
        apply(&mut ref_cas, side, &cas_only, &mut ws_ref);
        prepare_nchw(&rgb, side, side, &[], &[], &cas_only, &mut ws_fast, &lut, &mut nchw);
        for i in 0..plane {
            assert!((nchw[i] - lut[ref_cas[i * 3] as usize]).abs() < 1e-6);
            assert!((nchw[plane + i] - lut[ref_cas[i * 3 + 1] as usize]).abs() < 1e-6);
            assert!((nchw[2 * plane + i] - lut[ref_cas[i * 3 + 2] as usize]).abs() < 1e-6);
        }

        // Full contrast+sat+CAS differs at most by small Q7 vs LUT rounding.
        prepare_nchw(&rgb, side, side, &[], &[], &cfg, &mut ws_fast, &lut, &mut nchw);
        let tol = 8.0 / 255.0;
        for i in 0..plane {
            assert!((nchw[i] - lut[ref_rgb[i * 3] as usize]).abs() <= tol);
            assert!((nchw[plane + i] - lut[ref_rgb[i * 3 + 1] as usize]).abs() <= tol);
            assert!((nchw[2 * plane + i] - lut[ref_rgb[i * 3 + 2] as usize]).abs() <= tol);
        }

        // Downscale output stays strictly finite in [0, 1].
        let src_side = 32;
        let dst_side = 16;
        let x_lut = build_axis_lut(src_side, dst_side);
        let y_lut = build_axis_lut(src_side, dst_side);
        let rgb32 = vec![140u8; src_side * src_side * 3];
        let mut out16 = vec![0.0f32; 3 * dst_side * dst_side];
        prepare_nchw(
            &rgb32,
            src_side,
            dst_side,
            &x_lut,
            &y_lut,
            &cfg,
            &mut ws_fast,
            &lut,
            &mut out16,
        );
        assert!(out16.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    #[test]
    fn bilinear_resize_preserves_right_edge_weights() {
        let src_side = 8;
        let rgb: Vec<u8> = (0..src_side * src_side)
            .flat_map(|i| [((i % src_side) * 30) as u8; 3])
            .collect();
        let mut ws = GradeWorkspace::new(src_side);
        let cfg = ConditioningConfig { contrast: 1.0, saturation: 1.0, sharpen: 0.0 };
        let lut = std::array::from_fn(|i| i as u8);
        for (dst_side, rightmost) in [(4, 195), (32, 210)] {
            let axis = build_axis_lut(src_side, dst_side);
            let mut out = vec![0; dst_side * dst_side * 3];
            prepare_nchw(&rgb, src_side, dst_side, &axis, &axis, &cfg, &mut ws, &lut, &mut out);
            for row in out.chunks_exact(dst_side) {
                assert_eq!(row[dst_side - 1], rightmost);
                if dst_side > src_side {
                    assert_eq!(row[dst_side - 2], rightmost);
                }
            }
        }
    }

    #[test]
    #[ignore = "benchmarks 736x736 grade speed"]
    fn grade_736_speed_probe() {
        let side = 736;
        let dst_side = 640;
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

        let x_lut = build_axis_lut(side, dst_side);
        let y_lut = build_axis_lut(side, dst_side);
        let mut lut_f16 = [half::f16::ZERO; 256];
        for (i, s) in lut_f16.iter_mut().enumerate() {
            *s = half::f16::from_f32(i as f32 / 255.0);
        }
        let mut out_f16 = vec![half::f16::ZERO; 3 * dst_side * dst_side];
        let mut ws_fast = GradeWorkspace::new(side);
        prepare_nchw(
            &rgb,
            side,
            dst_side,
            &x_lut,
            &y_lut,
            &cfg,
            &mut ws_fast,
            &lut_f16,
            &mut out_f16,
        );
        let t1 = std::time::Instant::now();
        for _ in 0..40 {
            prepare_nchw(
                &rgb,
                side,
                dst_side,
                &x_lut,
                &y_lut,
                &cfg,
                &mut ws_fast,
                &lut_f16,
                &mut out_f16,
            );
        }
        let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / 40.0;
        let no_cas_cfg = ConditioningConfig {
            sharpen: 0.0,
            ..cfg
        };
        let t2 = std::time::Instant::now();
        for _ in 0..40 {
            prepare_nchw(
                &rgb,
                side,
                dst_side,
                &x_lut,
                &y_lut,
                &no_cas_cfg,
                &mut ws_fast,
                &lut_f16,
                &mut out_f16,
            );
        }
        let no_cas_ms = t2.elapsed().as_secs_f64() * 1000.0 / 40.0;
        eprintln!(
            "grade::prepare_nchw 736->640 f16 avg: {fused_ms:.2} ms (no_cas: {no_cas_ms:.2} ms)"
        );
        assert!(fused_ms < 10.0, "fused prepare too slow: {fused_ms:.2} ms");
    }
    #[test]
    fn sharpening_matches_scalar_for_extremes_and_tail() {
        const N: usize = 1031;
        let rows: [[u8; N]; 5] = std::array::from_fn(|row| {
            std::array::from_fn(|x| match x % 4 {
                0 => u8::from(row == 0) * 255,
                1 => u8::from(row != 0) * 255,
                _ => ((x * (29 + row * 11) + row * 47) % 256) as u8,
            })
        });
        let rows = rows.each_ref().map(|row| row.as_slice());
        let weights: [i16; N] = std::array::from_fn(|x| ((x / 4) % 64) as i16);
        let mut expected = [0; N];
        let mut actual = [0; N];
        sharpen_samples_scalar(rows, &weights, &mut expected, 0);
        sharpen_samples(rows, &weights, &mut actual);
        assert_eq!(actual, expected);
    }
}
