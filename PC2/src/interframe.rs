//! Short-lived position updates and stateless pan/velocity calibration between frames.

use std::time::{Duration, Instant};

use crate::makcu_out::SentCounts;
use crate::types::{Point, Rect};

const PATCH_SIDE: i32 = 9;
const PATCH_SAMPLES: usize = (PATCH_SIDE * PATCH_SIDE) as usize;

#[derive(Clone, Copy)]
pub struct PatchTemplate {
    pub center: Point,
    spacing: i32,
    patch: [i32; PATCH_SAMPLES],
    energy: i32,
}

impl PatchTemplate {
    pub fn new(rgb: &[u8], side: usize, rect: Rect) -> Option<Self> {
        let center = rect.center();
        let spacing = (rect.w.min(rect.h) / PATCH_SIDE as f32).round().clamp(1.0, 4.0) as i32;
        let x = center.x.round() as i32;
        let y = center.y.round() as i32;
        let edge = spacing * (PATCH_SIDE / 2);
        if x < edge || y < edge || x + edge >= side as i32 || y + edge >= side as i32 {
            return None;
        }
        let mut patch = [0; PATCH_SAMPLES];
        let mut sum = 0;
        let mut squares = 0;
        for (index, value) in patch.iter_mut().enumerate() {
            let dx = (index as i32 % PATCH_SIDE - PATCH_SIDE / 2) * spacing;
            let dy = (index as i32 / PATCH_SIDE - PATCH_SIDE / 2) * spacing;
            *value = luma(rgb, side, x + dx, y + dy);
            sum += *value;
            squares += *value * *value;
        }
        let energy = squares - sum * sum / PATCH_SAMPLES as i32;
        (energy >= 4_000).then_some(Self { center, spacing, patch, energy })
    }

    /// Search near the motion prediction. Ambiguous and low-contrast matches
    /// cannot extend the life of a detector observation.
    pub fn match_near(&self, rgb: &[u8], side: usize, near: Point, radius: i32) -> Option<Point> {
        let edge = self.spacing * (PATCH_SIDE / 2);
        let x = near.x.round() as i32;
        let y = near.y.round() as i32;
        let x_range = (x - radius).max(edge)..=(x + radius).min(side as i32 - edge - 1);
        let y_range = (y - radius).max(edge)..=(y + radius).min(side as i32 - edge - 1);
        let mut coarse = Vec::with_capacity((radius + 1).pow(2) as usize);
        let mut best = (i32::MAX, 0, 0);
        for cy in y_range.clone().step_by(2) {
            for cx in x_range.clone().step_by(2) {
                let candidate = (self.cost(rgb, side, cx, cy), cx, cy);
                best = best.min(candidate);
                coarse.push(candidate);
            }
        }
        if best.0 == i32::MAX {
            return None;
        }
        let (_, bx, by) = best;
        for cy in (by - 1)..=(by + 1) {
            for cx in (bx - 1)..=(bx + 1) {
                if x_range.contains(&cx) && y_range.contains(&cy) {
                    best = best.min((self.cost(rgb, side, cx, cy), cx, cy));
                }
            }
        }
        let (score, bx, by) = best;
        let second = coarse.into_iter().filter_map(|(cost, x, y)| {
            ((x - bx).abs().max((y - by).abs()) > 4).then_some(cost)
        }).min().unwrap_or(i32::MAX);
        if score >= self.energy / 4 || second.saturating_sub(score) <= self.energy / 16 {
            return None;
        }
        let mut center = Point::new(bx as f32, by as f32);
        // An exact match already gives the displacement. For a textured match
        // between pixels, fit the cost minimum using its two neighbors per axis.
        if score != 0 {
            if x_range.contains(&(bx - 1)) && x_range.contains(&(bx + 1)) {
                center.x += subpixel_offset(
                    self.cost(rgb, side, bx - 1, by), score, self.cost(rgb, side, bx + 1, by),
                );
            }
            if y_range.contains(&(by - 1)) && y_range.contains(&(by + 1)) {
                center.y += subpixel_offset(
                    self.cost(rgb, side, bx, by - 1), score, self.cost(rgb, side, bx, by + 1),
                );
            }
        }
        Some(center)
    }

    fn cost(&self, rgb: &[u8], side: usize, x: i32, y: i32) -> i32 {
        let mut sum = 0;
        let mut squares = 0;
        for (index, &reference) in self.patch.iter().enumerate() {
            let dx = (index as i32 % PATCH_SIDE - PATCH_SIDE / 2) * self.spacing;
            let dy = (index as i32 / PATCH_SIDE - PATCH_SIDE / 2) * self.spacing;
            let difference = luma(rgb, side, x + dx, y + dy) - reference;
            sum += difference;
            squares += difference * difference;
        }
        squares - sum * sum / PATCH_SAMPLES as i32
    }
}

fn subpixel_offset(before: i32, center: i32, after: i32) -> f32 {
    if before < center || after < center {
        return 0.0;
    }
    let curvature = before + after - 2 * center;
    if curvature == 0 {
        return 0.0;
    }
    (before - after) as f32 / (2 * curvature) as f32
}

#[derive(Clone, Copy, Default)]
pub struct CameraReference {
    patches: [Option<PatchTemplate>; 3],
}

impl CameraReference {
    pub fn new(rgb: &[u8], side: usize, target: Point) -> Self {
        let side_f = side as f32;
        let target_excl = (side_f * 0.11).clamp(32.0, 80.0);
        let patch_sep = (side_f * 0.125).clamp(36.0, 90.0);
        let rect_side = (side_f * 0.05).clamp(18.0, 36.0);
        let half_rect = rect_side * 0.5;
        let mut candidates = [
            (0.15, 0.18), (0.33, 0.18), (0.58, 0.18), (0.82, 0.18),
            (0.15, 0.32), (0.33, 0.32), (0.58, 0.32), (0.82, 0.32),
            (0.15, 0.47), (0.33, 0.47), (0.58, 0.47), (0.82, 0.47),
        ].map(|(x, y)| {
            let center = Point::new(side_f * x, side_f * y);
            if center.dist(target) < target_excl {
                return None;
            }
            PatchTemplate::new(
                rgb,
                side,
                Rect { x: center.x - half_rect, y: center.y - half_rect, w: rect_side, h: rect_side },
            )
        });
        candidates.sort_unstable_by_key(|patch| std::cmp::Reverse(patch.map_or(0, |p| p.energy)));
        let mut patches: [Option<PatchTemplate>; 3] = [None; 3];
        let mut len = 0;
        for patch in candidates.into_iter().flatten() {
            if patches.iter().flatten().all(|p| p.center.dist(patch.center) >= patch_sep) {
                patches[len] = Some(patch);
                len += 1;
                if len == patches.len() {
                    break;
                }
            }
        }
        Self { patches }
    }

    pub fn displacement(&self, rgb: &[u8], side: usize, predicted: Point, radius: i32) -> Option<Point> {
        let deltas = self.patches.map(|patch| {
            let patch = patch?;
            let origin = patch.center;
            let near = Point::new(origin.x + predicted.x, origin.y + predicted.y);
            let actual = patch.match_near(rgb, side, near, radius)?;
            Some(Point::new(actual.x - origin.x.round(), actual.y - origin.y.round()))
        });
        let mut closest = None;
        let mut disagreement = 3.0;
        for (i, &a) in deltas.iter().enumerate() {
            let Some(a) = a else { continue; };
            for &b in deltas[i + 1..].iter().flatten() {
                let distance = a.dist(b);
                if distance < disagreement {
                    disagreement = distance;
                    closest = Some(Point::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5));
                }
            }
        }
        closest
    }
}

fn luma(rgb: &[u8], side: usize, x: i32, y: i32) -> i32 {
    let index = (y as usize * side + x as usize) * 3;
    (77 * i32::from(rgb[index]) + 150 * i32::from(rgb[index + 1]) + 29 * i32::from(rgb[index + 2])) >> 8
}

#[derive(Clone, Copy)]
struct PrevVisualFrame {
    sampled_at: Instant,
    sent_at_visual: SentCounts,
    camera: CameraReference,
    error_px: Option<Point>,
    vel_px_s: Point,
    world_pos: Point,
    world_hist: [Option<(Instant, Point)>; 4],
}

/// Single-frame camera pan calibrator and world target velocity estimator.
/// Keeps no cross-frame enemy IDs or phantom target predictions across gaps.
pub struct FrameKinematics {
    cpp: Point,
    prev: Option<PrevVisualFrame>,
}

impl FrameKinematics {
    pub fn new(init_cpp: [f32; 2]) -> Self {
        Self {
            cpp: Point::new(init_cpp[0], init_cpp[1]),
            prev: None,
        }
    }

    #[cfg(test)]
    pub fn counts_per_px(&self) -> Point {
        self.cpp
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        rgb: &[u8],
        side: usize,
        sampled_at: Instant,
        sent_at_visual: SentCounts,
        error_px: Option<Point>,
        is_firing: bool,
        active: bool,
    ) -> (Point, Point) {
        if !active {
            self.prev = None;
            return (self.cpp, Point::default());
        }

        let center_hint = error_px.map_or_else(
            || Point::new(side as f32 * 0.5, side as f32 * 0.5),
            |e| Point::new(side as f32 * 0.5 + e.x, side as f32 * 0.5 + e.y),
        );
        let mut vel_px_s = Point::default();

        if let Some(prev) = self.prev
            && let Some(gap) = sampled_at.checked_duration_since(prev.sampled_at)
        {
            let dt_s = gap.as_secs_f32();
            if (0.010..=0.160).contains(&dt_s) {
                let d_sent = sent_at_visual.since(prev.sent_at_visual);
                let expected_pan = Point::new(
                    -(d_sent.0 as f32) / self.cpp.x.max(0.2),
                    -(d_sent.1 as f32) / self.cpp.y.max(0.2),
                );
                let radius = (8.0 + 180.0 * dt_s).clamp(10.0, 36.0).round() as i32;
                let measured_pan = prev.camera.displacement(rgb, side, expected_pan, radius);

                if !is_firing
                    && let Some(pan) = measured_pan
                {
                    let manual_mag = pan.dist(expected_pan);
                    let margin = 16.0 + 0.60 * expected_pan.dist(Point::default());
                    if manual_mag < margin {
                        adapt_cpp_axis(&mut self.cpp.x, d_sent.0, pan.x);
                        adapt_cpp_axis(&mut self.cpp.y, d_sent.1, pan.y);
                    }
                }

                let pan = measured_pan.unwrap_or(expected_pan);
                let mut next_world_pos = Point::default();
                let mut next_hist = [None; 4];
                if let (Some(prev_err), Some(cur_err)) = (prev.error_px, error_px) {
                    let world_dx = (cur_err.x - prev_err.x) - pan.x;
                    let world_dy = (cur_err.y - prev_err.y) - pan.y;
                    let world_step = (world_dx * world_dx + world_dy * world_dy).sqrt();
                    if world_step <= 18.0 {
                        next_world_pos =
                            Point::new(prev.world_pos.x + world_dx, prev.world_pos.y + world_dy);
                        next_hist[0] = prev.world_hist[1];
                        next_hist[1] = prev.world_hist[2];
                        next_hist[2] = prev.world_hist[3];
                        next_hist[3] = Some((sampled_at, next_world_pos));

                        // Prefer fast 2-frame (~66ms) onset/reversal detection when displacement clearly clears jitter; fall back to ~100ms span otherwise.
                        let short_ref = next_hist.iter().flatten().rfind(|(t, _)| {
                            sampled_at.saturating_duration_since(*t) >= Duration::from_millis(50)
                        });
                        let long_ref = next_hist.iter().flatten().find(|(t, _)| {
                            sampled_at.saturating_duration_since(*t) >= Duration::from_millis(85)
                        });
                        let span_vel = |ref_pt: Option<&(Instant, Point)>, min_disp_px: f32| -> (f32, f32) {
                            if let Some(&(old_t, old_p)) = ref_pt {
                                let span_s = sampled_at
                                    .saturating_duration_since(old_t)
                                    .as_secs_f32()
                                    .max(0.033);
                                let dx = next_world_pos.x - old_p.x;
                                let dy = next_world_pos.y - old_p.y;
                                if (dx * dx + dy * dy).sqrt() > min_disp_px {
                                    return (dx / span_s, dy / span_s);
                                }
                            }
                            (0.0, 0.0)
                        };
                        let short_v = span_vel(short_ref, 5.6);
                        let (meas_vx, meas_vy) = if short_v.0 != 0.0 || short_v.1 != 0.0 {
                            short_v
                        } else {
                            span_vel(long_ref, 5.6)
                        };
                        let inst_vx = world_dx / dt_s;
                        let inst_vy = world_dy / dt_s;
                        let vx = update_axis_vel(prev.vel_px_s.x, meas_vx, inst_vx, dt_s);
                        let vy = update_axis_vel(prev.vel_px_s.y, meas_vy, inst_vy, dt_s);
                        vel_px_s = Point::new(vx, vy);
                    }
                }
                self.prev = Some(PrevVisualFrame {
                    sampled_at,
                    sent_at_visual,
                    camera: CameraReference::new(rgb, side, center_hint),
                    error_px,
                    vel_px_s,
                    world_pos: next_world_pos,
                    world_hist: next_hist,
                });
                return (self.cpp, vel_px_s);
            }
        }

        let mut init_hist = [None; 4];
        if error_px.is_some() {
            init_hist[3] = Some((sampled_at, Point::default()));
        }
        self.prev = Some(PrevVisualFrame {
            sampled_at,
            sent_at_visual,
            camera: CameraReference::new(rgb, side, center_hint),
            error_px,
            vel_px_s,
            world_pos: Point::default(),
            world_hist: init_hist,
        });
        (self.cpp, vel_px_s)
    }
}

fn adapt_cpp_axis(cpp: &mut f32, d_sent: i32, pan_px: f32) {
    if d_sent.abs() >= 6 && pan_px.abs() >= 5.0 && (d_sent as f32) * pan_px < 0.0 {
        let ratio = (d_sent as f32).abs() / pan_px.abs();
        if (0.20..=6.0).contains(&ratio) && ratio >= *cpp * 0.30 && ratio <= *cpp * 3.3 {
            let w = if (ratio / *cpp - 1.0).abs() > 0.20 { 0.40 } else { 0.15 };
            *cpp = (*cpp * (1.0 - w) + ratio * w).clamp(0.20, 6.0);
        }
    }
}

fn update_axis_vel(previous: f32, span_vel: f32, inst_vel: f32, dt_s: f32) -> f32 {
    // Immediate drop on sustained reversal or stop without falsing on small jitter.
    if previous.abs() > 55.0 && previous * inst_vel < -2500.0 {
        return 0.0;
    }
    if span_vel.abs() < 32.0 && previous.abs() <= 40.0 {
        return 0.0;
    }
    let decelerating = previous.abs() > 65.0 && span_vel.abs() < 0.58 * previous.abs();
    let accelerating = previous.abs() < 25.0 && span_vel.abs() >= 75.0 && span_vel * inst_vel > 2500.0;
    let weight = if decelerating {
        0.85
    } else if accelerating {
        0.65
    } else {
        let base: f32 = 0.45;
        if dt_s > 0.05 { 1.0 - (1.0 - base).powf(dt_s / 0.033) } else { base }
    };
    (previous + weight * (span_vel - previous)).clamp(-450.0, 450.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_kinematics_adapts_counts_per_px_and_tracks_world_velocity() {
        let side = 256usize;
        let mut tile = vec![0u8; side * side * 3];
        let mut decoder = zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(
            include_bytes!("../tests/fixtures/player.jpg").as_slice(),
        ));
        decoder.decode_into(&mut tile).unwrap();
        let scene_w = 512usize;
        let scene_h = 512usize;
        let mut scene = vec![0u8; scene_w * scene_h * 3];
        for y in 0..scene_h {
            let ty = (y % side).min(side - 1);
            for x in 0..scene_w {
                let tx = (x % side).min(side - 1);
                let s = (ty * side + tx) * 3;
                let d = (y * scene_w + x) * 3;
                scene[d..d + 3].copy_from_slice(&tile[s..s + 3]);
            }
        }
        let render_crop = |cam_x: i32, cam_y: i32| -> Vec<u8> {
            let mut rgb = vec![0u8; side * side * 3];
            let ox = (128 + cam_x).clamp(0, (scene_w - side) as i32) as usize;
            let oy = (128 + cam_y).clamp(0, (scene_h - side) as i32) as usize;
            for r in 0..side {
                let s = ((oy + r) * scene_w + ox) * 3;
                let d = r * side * 3;
                rgb[d..d + side * 3].copy_from_slice(&scene[s..s + side * 3]);
            }
            rgb
        };

        let mut kin = FrameKinematics::new([1.15, 1.15]);
        let t0 = Instant::now();
        let true_cpp = 0.65f32;
        let mut cam_x = 0.0f32;
        let mut sent = 0i32;
        let mut world_x = 30.0f32;

        for step in 0..8 {
            let ts = t0 + Duration::from_millis(step * 33);
            let rgb = render_crop(cam_x.round() as i32, 0);
            let err = Some(Point::new(world_x - cam_x, 0.0));
            let (cpp, vel) = kin.update(
                &rgb,
                side,
                ts,
                SentCounts::from_xy(sent, 0),
                err,
                false,
                true,
            );
            if step < 7 {
                // Simulate camera moving +10px while enemy moves +4px (121 px/s).
                let dx_counts = (10.0 * true_cpp).round() as i32;
                sent += dx_counts;
                cam_x += dx_counts as f32 / true_cpp;
                world_x += 4.0;
            } else {
                assert!(
                    (cpp.x - true_cpp).abs() < 0.30,
                    "cpp should adapt toward true {true_cpp}, got {}",
                    cpp.x
                );
                assert!(
                    vel.x > 70.0 && vel.x < 170.0,
                    "expected ~121 px/s world velocity, got {:?}",
                    vel
                );
            }
        }
    }
}
