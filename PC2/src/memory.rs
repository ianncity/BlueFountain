//! Hardened per-tracklet 10-frame temporal memory:
//! - 2-level masked CMC (`±220 px` coarse-to-fine seeded by MAKCU motion)
//! - Appearance + shifted-IoU track matching separating Target A/B/E/H cleanly
//! - Rising-edge single-target `kill` pulse (1-4 frame hitmarker safe; never locks subsequent enemies)
//! - Vanished-corpse isolation (a fresh enemy peeking where a corpse vanished never inherits DEAD)
//! - Torso-first-when-closer-then-head & adaptive X/Y counts-per-pixel

use std::collections::VecDeque;

use crate::classify::{BodyCandidate, FrameDetections};
use crate::config::{CurveConfig, DetectionConfig, MemoryConfig};
use crate::types::{Point, Rect};

const COARSE_SIDE: usize = 46; // 736 / 16 -> fast wide pan search (+/- 224 px)
const FINE_SIDE: usize = 92; // 736 / 8 -> precise background alignment
const TRACK_CAP: usize = 32;

/// Aiming target selected for the current frame.
#[derive(Clone, Copy, Debug)]
pub struct AimOutput {
    /// Capture-space pixel offset from screen center `(side/2, side/2)` after velocity lead.
    pub error_px: Point,
    /// Smoothed world target velocity in capture pixels/sec for smooth inter-frame tracking.
    pub vel_px_s: Point,
    /// Active track ID.
    pub track_id: u64,
    /// Active calibrated MAKCU counts per capture pixel `(x, y)`.
    pub counts_per_px: Point,
    /// Full desktop width from PC1 header.
    pub full_width: u16,
}

#[derive(Clone, Copy, Debug)]
struct TrackObs {
    ts_us: u64,
    bounds: Rect,
}

#[derive(Clone, Debug)]
struct Tracklet {
    id: u64,
    bounds: Rect,
    head: Option<Rect>,
    torso: Option<Rect>,
    legs: Option<Rect>,
    vel: Point,
    last_score: f32,
    color_sig: [u8; 6], // Upper & lower body mean RGB for crossing disambiguation
    has_color: bool,
    history: VecDeque<TrackObs>,
    last_seen_frame: u64,
    dead_until_frame: u64,
    locked_by_kill: bool,
    active_motion_streak: u8,
    step_started_us: Option<u64>,
    committed_to_head: bool,
    was_crosshair_primary: bool,
}

impl Tracklet {
    #[inline]
    fn is_dead_locked(&self, frame_idx: u64) -> bool {
        frame_idx <= self.dead_until_frame
    }

    fn torso_point(&self, det_cfg: &DetectionConfig) -> Point {
        match self.torso {
            Some(r) => r.center(),
            None => Point::new(
                self.bounds.x + self.bounds.w * 0.5,
                self.bounds.y + self.bounds.h * det_cfg.torso_frac,
            ),
        }
    }

    fn legs_point(&self, det_cfg: &DetectionConfig) -> Point {
        match self.legs {
            Some(r) => r.center(),
            None => Point::new(
                self.bounds.x + self.bounds.w * 0.5,
                self.bounds.y + self.bounds.h * det_cfg.legs_frac,
            ),
        }
    }
}

/// Debounces multi-frame `kill` hitmarker pulses (typically 1-4 frames) so one elimination
/// can lock at most ONE target, even if another living enemy crosses the reticle mid-pulse.
#[derive(Clone, Copy, Debug, Default)]
struct KillPulseTracker {
    in_pulse: bool,
    locked_this_pulse: bool,
    frames_in_pulse: u32,
    absent_frames: u32,
}

impl KillPulseTracker {
    /// Updates pulse state for this frame; returns `true` only on frames allowed to bind a kill.
    fn step(&mut self, has_kill_marker: bool) -> bool {
        if has_kill_marker {
            if !self.in_pulse {
                self.in_pulse = true;
                self.locked_this_pulse = false;
                self.frames_in_pulse = 1;
            } else {
                self.frames_in_pulse += 1;
                // A brand-new kill right after >= 6 frames means a fast back-to-back multi-kill;
                // within frames 1-4 it is the same lingering hitmarker.
                if self.frames_in_pulse >= 6 && self.absent_frames == 0 {
                    self.locked_this_pulse = false;
                    self.frames_in_pulse = 1;
                }
            }
            self.absent_frames = 0;
            !self.locked_this_pulse
        } else {
            if self.in_pulse {
                self.absent_frames += 1;
                // Require 2 kill-free frames to guard against a 1-frame detector flicker mid-hitmarker.
                if self.absent_frames >= 2 {
                    self.in_pulse = false;
                    self.locked_this_pulse = false;
                    self.frames_in_pulse = 0;
                }
            }
            false
        }
    }

    fn mark_consumed(&mut self) {
        self.locked_this_pulse = true;
    }
}

/// Maintains per-tracklet 10-frame state across fast pans and multi-target engagements.
pub struct TemporalMemory {
    side: f32,
    mem_cfg: MemoryConfig,
    det_cfg: DetectionConfig,
    curve_cfg: CurveConfig,
    tracks: Vec<Tracklet>,
    next_id: u64,
    frame_idx: u64,
    active_id: Option<u64>,
    kill_pulse: KillPulseTracker,
    prev_coarse: Vec<u8>,
    curr_coarse: Vec<u8>,
    coarse_mask: Vec<u8>,
    prev_fine: Vec<u8>,
    curr_fine: Vec<u8>,
    fine_mask: Vec<u8>,
    has_prev_grid: bool,
    prev_ts_us: u64,
    cpp_x: f32,
    cpp_y: f32,
}

impl TemporalMemory {
    pub fn new(
        side: u32,
        mem_cfg: MemoryConfig,
        det_cfg: DetectionConfig,
        curve_cfg: CurveConfig,
    ) -> Self {
        let init_cpp = mem_cfg.init_counts_per_px;
        Self {
            side: side as f32,
            mem_cfg,
            det_cfg,
            curve_cfg,
            tracks: Vec::with_capacity(TRACK_CAP),
            next_id: 1,
            frame_idx: 0,
            active_id: None,
            kill_pulse: KillPulseTracker::default(),
            prev_coarse: vec![0; COARSE_SIDE * COARSE_SIDE],
            curr_coarse: vec![0; COARSE_SIDE * COARSE_SIDE],
            coarse_mask: vec![1; COARSE_SIDE * COARSE_SIDE],
            prev_fine: vec![0; FINE_SIDE * FINE_SIDE],
            curr_fine: vec![0; FINE_SIDE * FINE_SIDE],
            fine_mask: vec![1; FINE_SIDE * FINE_SIDE],
            has_prev_grid: false,
            prev_ts_us: 0,
            cpp_x: init_cpp,
            cpp_y: init_cpp,
        }
    }

    pub fn counts_per_px(&self) -> Point {
        Point::new(self.cpp_x, self.cpp_y)
    }

    pub fn reset_on_gate_release(&mut self) {
        for tr in &mut self.tracks {
            tr.step_started_us = None;
            tr.committed_to_head = false;
            tr.was_crosshair_primary = false;
        }
        self.active_id = None;
    }

    /// Processes a detected frame using capture timestamp `capture_ts_us` and MAKCU deltas,
    /// isolating killed targets (`B`) while keeping all other targets (`E`, `H`, ...) active.
    pub fn update(
        &mut self,
        rgb: &[u8],
        side: usize,
        capture_ts_us: u64,
        full_width: u16,
        _full_height: u16,
        sent_counts_since_last: (i32, i32),
        dets: &FrameDetections,
    ) -> Option<AimOutput> {
        self.frame_idx += 1;
        let frame_idx = self.frame_idx;
        let dt_s = if self.prev_ts_us > 0 && capture_ts_us > self.prev_ts_us {
            ((capture_ts_us - self.prev_ts_us) as f32 * 1e-6).clamp(0.004, 0.25)
        } else {
            1.0 / 60.0
        };
        self.prev_ts_us = capture_ts_us;

        // 1. Estimate 2-level masked background camera pan `(pan_x, pan_y)` seeded by sent MAKCU counts.
        let predicted_pan = Point::new(
            -(sent_counts_since_last.0 as f32) / self.cpp_x.max(0.2),
            -(sent_counts_since_last.1 as f32) / self.cpp_y.max(0.2),
        );
        let has_rgb = rgb.len() == side * side * 3 && side >= FINE_SIDE;
        let (pan_x, pan_y, pan_confident) = if has_rgb {
            downsample_grid(rgb, side, COARSE_SIDE, &mut self.curr_coarse);
            downsample_grid(rgb, side, FINE_SIDE, &mut self.curr_fine);
            build_mask(&mut self.coarse_mask, COARSE_SIDE, side, dets);
            build_mask(&mut self.fine_mask, FINE_SIDE, side, dets);
            let est = if self.has_prev_grid {
                estimate_pyramid_cmc(
                    &self.prev_coarse,
                    &self.curr_coarse,
                    &self.coarse_mask,
                    &self.prev_fine,
                    &self.curr_fine,
                    &self.fine_mask,
                    side,
                    predicted_pan,
                )
            } else {
                (0.0, 0.0, false)
            };
            self.prev_coarse.copy_from_slice(&self.curr_coarse);
            self.prev_fine.copy_from_slice(&self.curr_fine);
            self.has_prev_grid = true;
            est
        } else {
            (0.0, 0.0, false)
        };

        // 2. Conservative online X/Y gain calibration (only when pan cleanly correlates with sent counts).
        if pan_confident {
            self.adapt_counts_per_pixel(sent_counts_since_last, (pan_x, pan_y));
        }

        // 3. Reap expired tracklets cleanly so RAM stays bounded indefinitely.
        let expire = self.mem_cfg.miss_expire_frames as u64;
        self.tracks
            .retain(|t| frame_idx.saturating_sub(t.last_seen_frame) <= expire);

        // 4. Shift surviving tracklets into current frame coordinates via CMC + velocity.
        for tr in &mut self.tracks {
            tr.bounds.x += pan_x + tr.vel.x * dt_s;
            tr.bounds.y += pan_y + tr.vel.y * dt_s;
            // Clamp huge stale velocity decay if occluded
            if frame_idx > tr.last_seen_frame {
                tr.vel.x *= 0.80;
                tr.vel.y *= 0.80;
            }
        }

        // Compute optional compact appearance signatures for current bodies.
        let body_colors: Vec<Option<[u8; 6]>> = dets
            .bodies
            .iter()
            .map(|b| {
                if has_rgb {
                    Some(sample_color_sig(rgb, side, b.bounds))
                } else {
                    None
                }
            })
            .collect();

        // 5. Match living detections to tracklets.
        // CRITICAL ISOLATION RULE: a DEAD-locked tracklet that already disappeared (`last_seen < frame_idx - 1`)
        // cannot re-claim a newly appearing body detection (`E` peeking where `B` died!).
        let matches = match_bodies(&self.tracks, &dets.bodies, &body_colors, frame_idx);
        let mut matched_bodies = vec![false; dets.bodies.len()];

        for (ti, bi) in matches {
            matched_bodies[bi] = true;
            let body = dets.bodies[bi];
            let tr = &mut self.tracks[ti];

            let world_vel = if let Some(prev) = tr.history.back() {
                let obs_dt = if capture_ts_us > prev.ts_us {
                    ((capture_ts_us - prev.ts_us) as f32 * 1e-6).clamp(0.004, 0.25)
                } else {
                    dt_s
                };
                let prev_c = prev.bounds.center();
                let new_c = body.bounds.center();
                let dx_world = (new_c.x - prev_c.x) - pan_x;
                let dy_world = (new_c.y - prev_c.y) - pan_y;
                Point::new(
                    (dx_world / obs_dt).clamp(-900.0, 900.0),
                    (dy_world / obs_dt).clamp(-900.0, 900.0),
                )
            } else {
                Point::default()
            };

            let alpha = 0.35f32;
            tr.vel.x = tr.vel.x * (1.0 - alpha) + world_vel.x * alpha;
            tr.vel.y = tr.vel.y * (1.0 - alpha) + world_vel.y * alpha;
            tr.bounds = body.bounds;
            tr.head = body.head;
            tr.torso = body.torso;
            tr.legs = body.legs;
            tr.last_score = body.score;
            if let Some(sig) = body_colors[bi] {
                tr.color_sig = sig;
                tr.has_color = true;
            }
            tr.last_seen_frame = frame_idx;

            let speed = (tr.vel.x * tr.vel.x + tr.vel.y * tr.vel.y).sqrt();
            if speed > 95.0 {
                tr.active_motion_streak = tr.active_motion_streak.saturating_add(1);
            } else {
                tr.active_motion_streak = 0;
            }

            if tr.history.len() >= self.mem_cfg.history_len {
                tr.history.pop_front();
            }
            tr.history.push_back(TrackObs {
                ts_us: capture_ts_us,
                bounds: body.bounds,
            });
        }

        // Spawn fresh living Track IDs for every unmatched body (`E`, `H`, etc.).
        for (bi, body) in dets.bodies.iter().enumerate() {
            if matched_bodies[bi] {
                continue;
            }
            if self.tracks.len() >= TRACK_CAP {
                if let Some((oldest_idx, _)) = self
                    .tracks
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, t)| t.last_seen_frame)
                {
                    self.tracks.swap_remove(oldest_idx);
                }
            }
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            let mut history = VecDeque::with_capacity(self.mem_cfg.history_len);
            history.push_back(TrackObs {
                ts_us: capture_ts_us,
                bounds: body.bounds,
            });

            self.tracks.push(Tracklet {
                id,
                bounds: body.bounds,
                head: body.head,
                torso: body.torso,
                legs: body.legs,
                vel: Point::default(),
                last_score: body.score,
                color_sig: body_colors[bi].unwrap_or([0; 6]),
                has_color: body_colors[bi].is_some(),
                history,
                last_seen_frame: frame_idx,
                dead_until_frame: 0,
                locked_by_kill: false,
                active_motion_streak: 0,
                step_started_us: None,
                committed_to_head: false,
                was_crosshair_primary: false,
            });
        }

        // 6. Lock ONLY tracklets directly matching a `dead` class detection (`IoU >= 0.35`).
        for &dead_rect in &dets.dead_bodies {
            for tr in &mut self.tracks {
                if tr.last_seen_frame == frame_idx && tr.bounds.iou(dead_rect) >= 0.35 {
                    tr.dead_until_frame =
                        tr.dead_until_frame.max(frame_idx + self.mem_cfg.dead_lock_frames as u64);
                    tr.locked_by_kill = false;
                }
            }
        }

        // 7. Rising-edge single-target `kill` pulse binding:
        //    When a 1-4 frame `kill` hitmarker appears, bind ONLY ONCE on the pulse's first valid frame
        //    to the single crosshair/marker tracklet (`B`). Never locks `E` or `H` on frames 2-4!
        let centre = Point::new(self.side * 0.5, self.side * 0.5);
        let can_bind_kill = self.kill_pulse.step(!dets.kill_markers.is_empty());
        if can_bind_kill && !dets.kill_markers.is_empty() {
            // Take the kill marker closest to screen center.
            let kill_center = dets
                .kill_markers
                .iter()
                .map(|r| r.center())
                .min_by(|a, b| a.dist(centre).total_cmp(&b.dist(centre)))
                .unwrap_or(centre);

            // Include recently seen / active tracks up to 1 frame prior; never jump 150px to unrelated E/H.
            let candidate = self
                .tracks
                .iter()
                .enumerate()
                .filter(|(_, tr)| {
                    frame_idx.saturating_sub(tr.last_seen_frame) <= 1
                        && (tr.bounds.contains(centre)
                            || tr.bounds.contains(kill_center)
                            || tr.bounds.center().dist(centre) <= 95.0
                            || tr.bounds.center().dist(kill_center) <= 95.0)
                })
                .min_by(|(_, a), (_, b)| {
                    kill_match_cost(a, kill_center, centre, self.active_id)
                        .total_cmp(&kill_match_cost(b, kill_center, centre, self.active_id))
                })
                .map(|(idx, _)| idx);

            if let Some(idx) = candidate {
                let lock_end = frame_idx + self.mem_cfg.kill_lock_frames as u64;
                if !self.tracks[idx].is_dead_locked(frame_idx) {
                    self.tracks[idx].dead_until_frame = lock_end;
                    self.tracks[idx].locked_by_kill = true;
                }
            }
            // Consume this 1-4 frame hitmarker pulse regardless so frames 2-4 never touch E/H.
            self.kill_pulse.mark_consumed();
        }

        // 8. Safety unlock: if a `kill`-locked tracklet keeps actively strafing cleanly AND has a `head`,
        //    and no `dead` detection is overlapping it, release early.
        for tr in &mut self.tracks {
            if tr.locked_by_kill
                && tr.is_dead_locked(frame_idx)
                && tr.active_motion_streak >= 3
                && tr.head.is_some()
            {
                let has_dead_overlap = dets
                    .dead_bodies
                    .iter()
                    .any(|&d| tr.bounds.iou(d) >= 0.30);
                if !has_dead_overlap {
                    tr.dead_until_frame = 0;
                    tr.locked_by_kill = false;
                }
            }
        }

        // 9. Select best living tracklet (sticky on `active_id` unless another is strictly much closer).
        let mut best_idx: Option<usize> = None;
        let mut best_dist = f32::MAX;
        let current_active_dist = self.active_id.and_then(|aid| {
            self.tracks
                .iter()
                .find(|t| t.id == aid && t.last_seen_frame == frame_idx && !t.is_dead_locked(frame_idx))
                .map(|t| t.bounds.center().dist(centre))
        });

        for (i, tr) in self.tracks.iter().enumerate() {
            if tr.last_seen_frame != frame_idx || tr.is_dead_locked(frame_idx) {
                continue;
            }
            let d = tr.bounds.center().dist(centre) - tr.last_score * 8.0;
            if tr.bounds.center().dist(centre) > self.mem_cfg.max_acquire_px {
                continue;
            }
            if d < best_dist {
                best_dist = d;
                best_idx = Some(i);
            }
        }

        let selected_idx = match (self.active_id, best_idx) {
            (Some(aid), Some(bi)) if self.tracks[bi].id != aid => {
                if let Some(cur_idx) = self.tracks.iter().position(|t| {
                    t.id == aid && t.last_seen_frame == frame_idx && !t.is_dead_locked(frame_idx)
                }) {
                    if let Some(cur_d) = current_active_dist
                        && self.tracks[bi].bounds.center().dist(centre) < cur_d * 0.72
                    {
                        Some(bi)
                    } else {
                        Some(cur_idx)
                    }
                } else {
                    Some(bi)
                }
            }
            (_, other) => other,
        };

        let idx = match selected_idx {
            Some(i) => i,
            None => {
                self.active_id = None;
                return None;
            }
        };

        let selected_id = self.tracks[idx].id;
        for (i, tr) in self.tracks.iter_mut().enumerate() {
            tr.was_crosshair_primary = i == idx;
        }
        self.active_id = Some(selected_id);

        // 10. Compute torso-first-if-closer-then-head target point + velocity lead.
        let aim_point = {
            let tr = &mut self.tracks[idx];
            select_part_point(
                tr,
                centre,
                capture_ts_us,
                &self.det_cfg,
                self.mem_cfg.step_up_ms,
            )
        };

        let tr = &self.tracks[idx];
        let lead_s = self.curve_cfg.lead_ms * 0.001;
        let lead_x = (tr.vel.x * lead_s).clamp(-self.curve_cfg.max_lead_px, self.curve_cfg.max_lead_px);
        let lead_y = (tr.vel.y * lead_s).clamp(-self.curve_cfg.max_lead_px, self.curve_cfg.max_lead_px);

        Some(AimOutput {
            error_px: Point::new(
                (aim_point.x + lead_x) - centre.x,
                (aim_point.y + lead_y) - centre.y,
            ),
            vel_px_s: tr.vel,
            track_id: tr.id,
            counts_per_px: self.counts_per_px(),
            full_width,
        })
    }

    fn adapt_counts_per_pixel(&mut self, sent: (i32, i32), pan: (f32, f32)) {
        // Only adapt when MAKCU sent non-trivial movement and background panned cleanly opposite without
        // gross manual counter-pull distortion (`ratio` within tight multiplier of current estimate).
        if sent.0.abs() >= 14 && pan.0.abs() >= 6.0 && (sent.0 as f32) * pan.0 < 0.0 {
            let ratio = (sent.0 as f32).abs() / pan.0.abs();
            if ratio >= self.cpp_x * 0.35 && ratio <= self.cpp_x * 2.8 && (0.20..=8.0).contains(&ratio) {
                self.cpp_x = self.cpp_x * 0.96 + ratio * 0.04;
            }
        }
        if sent.1.abs() >= 14 && pan.1.abs() >= 6.0 && (sent.1 as f32) * pan.1 < 0.0 {
            let ratio = (sent.1 as f32).abs() / pan.1.abs();
            if ratio >= self.cpp_y * 0.35 && ratio <= self.cpp_y * 2.8 && (0.20..=8.0).contains(&ratio) {
                self.cpp_y = self.cpp_y * 0.96 + ratio * 0.04;
            }
        }
    }
}

fn kill_match_cost(
    tr: &Tracklet,
    kill_center: Point,
    screen_center: Point,
    active_id: Option<u64>,
) -> f32 {
    let tc = tr.bounds.center();
    let d_kill = tc.dist(kill_center);
    let d_cross = tc.dist(screen_center);
    let active_bonus = if Some(tr.id) == active_id || tr.was_crosshair_primary {
        -60.0
    } else {
        0.0
    };
    d_cross * 0.65 + d_kill * 0.35 + active_bonus
}

fn select_part_point(
    tr: &mut Tracklet,
    centre: Point,
    ts_us: u64,
    det_cfg: &DetectionConfig,
    step_up_ms: u64,
) -> Point {
    if tr.head.is_none() && tr.torso.is_none() && tr.legs.is_some() {
        tr.step_started_us = None;
        tr.committed_to_head = false;
        return tr.legs_point(det_cfg);
    }

    let torso = tr.torso_point(det_cfg);
    let Some(head_rect) = tr.head else {
        tr.step_started_us = None;
        tr.committed_to_head = false;
        return torso;
    };
    let head = head_rect.center();

    if tr.committed_to_head {
        return head;
    }

    let d_head = head.dist(centre);
    let d_torso = torso.dist(centre);
    if tr.step_started_us.is_none() && d_head <= d_torso {
        tr.committed_to_head = true;
        return head;
    }

    let start = *tr.step_started_us.get_or_insert(ts_us);
    let elapsed_ms = ts_us.saturating_sub(start) / 1000;
    let total_ms = step_up_ms.max(1);
    if elapsed_ms >= total_ms {
        tr.committed_to_head = true;
        return head;
    }
    let alpha = (elapsed_ms as f32 / total_ms as f32).clamp(0.0, 1.0);
    let s = alpha * alpha * (3.0 - 2.0 * alpha);
    Point::new(torso.x + (head.x - torso.x) * s, torso.y + (head.y - torso.y) * s)
}

fn match_bodies(
    tracks: &[Tracklet],
    bodies: &[BodyCandidate],
    body_colors: &[Option<[u8; 6]>],
    frame_idx: u64,
) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for (ti, tr) in tracks.iter().enumerate() {
        let is_dead = tr.is_dead_locked(frame_idx);
        let missed = frame_idx.saturating_sub(tr.last_seen_frame) > 1;
        // CRITICAL: Never let an already-vanished DEAD tracklet steal a fresh enemy spawning in the same spot.
        if is_dead && missed {
            continue;
        }

        let tc = tr.bounds.center();
        for (bi, body) in bodies.iter().enumerate() {
            let iou = tr.bounds.iou(body.bounds);
            let dist = tc.dist(body.bounds.center());
            if is_dead {
                // While locked DEAD and visible on consecutive frames, require tight IoU to stay attached
                // to the collapsing corpse so another nearby enemy cannot get pulled onto this track.
                if iou < 0.35 {
                    continue;
                }
            } else if iou < 0.08 && dist > 115.0 {
                continue;
            }

            let color_bonus = match (tr.has_color, body_colors[bi]) {
                (true, Some(sig)) => {
                    let sad: i32 = (0..6).map(|k| (tr.color_sig[k] as i32 - sig[k] as i32).abs()).sum();
                    (1.0 - (sad as f32 / 300.0).min(1.0)) * 0.45
                }
                _ => 0.0,
            };
            let score = iou * 2.0 + (1.0 - (dist / 120.0).min(1.0)) + color_bonus + body.score * 0.15;
            pairs.push((score, ti, bi));
        }
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut used_t = vec![false; tracks.len()];
    let mut used_b = vec![false; bodies.len()];
    let mut out = Vec::new();
    for (_, ti, bi) in pairs {
        if !used_t[ti] && !used_b[bi] {
            used_t[ti] = true;
            used_b[bi] = true;
            out.push((ti, bi));
        }
    }
    out
}

fn sample_color_sig(rgb: &[u8], side: usize, r: Rect) -> [u8; 6] {
    let x = (r.x + r.w * 0.5).clamp(0.0, side as f32 - 1.0) as usize;
    let y_top = (r.y + r.h * 0.25).clamp(0.0, side as f32 - 1.0) as usize;
    let y_bot = (r.y + r.h * 0.70).clamp(0.0, side as f32 - 1.0) as usize;
    let i1 = (y_top * side + x) * 3;
    let i2 = (y_bot * side + x) * 3;
    [rgb[i1], rgb[i1 + 1], rgb[i1 + 2], rgb[i2], rgb[i2 + 1], rgb[i2 + 2]]
}

fn downsample_grid(rgb: &[u8], side: usize, grid_side: usize, out: &mut [u8]) {
    let step = (side / grid_side).max(1);
    for gy in 0..grid_side {
        let sy = (gy * step + step / 2).min(side - 1);
        let row_off = sy * side * 3;
        for gx in 0..grid_side {
            let sx = (gx * step + step / 2).min(side - 1);
            let i = row_off + sx * 3;
            let y = (77 * rgb[i] as u32 + 150 * rgb[i + 1] as u32 + 29 * rgb[i + 2] as u32) >> 8;
            out[gy * grid_side + gx] = y as u8;
        }
    }
}

fn build_mask(mask: &mut [u8], grid_side: usize, side: usize, dets: &FrameDetections) {
    mask.fill(1);
    let step = (side as f32 / grid_side as f32).max(1.0);
    let hud_y = (grid_side as f32 * 0.72) as usize;
    for y in hud_y..grid_side {
        mask[y * grid_side..(y + 1) * grid_side].fill(0);
    }

    let mut mask_rect = |r: Rect| {
        let pad = 16.0;
        let x0 = (((r.x - pad) / step).floor() as i32).clamp(0, grid_side as i32 - 1) as usize;
        let y0 = (((r.y - pad) / step).floor() as i32).clamp(0, grid_side as i32 - 1) as usize;
        let x1 = (((r.x + r.w + pad) / step).ceil() as i32).clamp(0, grid_side as i32) as usize;
        let y1 = (((r.y + r.h + pad) / step).ceil() as i32).clamp(0, grid_side as i32) as usize;
        for gy in y0..y1 {
            mask[gy * grid_side + x0..gy * grid_side + x1].fill(0);
        }
    };

    for b in &dets.bodies {
        mask_rect(b.bounds);
    }
    for &d in &dets.dead_bodies {
        mask_rect(d);
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_pyramid_cmc(
    prev_c: &[u8],
    curr_c: &[u8],
    mask_c: &[u8],
    prev_f: &[u8],
    curr_f: &[u8],
    mask_f: &[u8],
    side: usize,
    predicted_pan: Point,
) -> (f32, f32, bool) {
    let coarse_scale = side as f32 / COARSE_SIDE as f32; // ~16 px/cell
    let seed_cx = (predicted_pan.x / coarse_scale).round().clamp(-14.0, 14.0) as i32;
    let seed_cy = (predicted_pan.y / coarse_scale).round().clamp(-14.0, 14.0) as i32;

    // Level 1: Coarse search +/- 14 cells (+/- 224 px) covering zero and predicted pan.
    let mut best_cx = 0i32;
    let mut best_cy = 0i32;
    let mut best_sad = u32::MAX;
    let zero_sad_c = eval_sad_grid(prev_c, curr_c, mask_c, COARSE_SIDE, 0, 0).unwrap_or(u32::MAX);

    for dy in (-14..=14).step_by(2) {
        for dx in (-14..=14).step_by(2) {
            if let Some(s) = eval_sad_grid(prev_c, curr_c, mask_c, COARSE_SIDE, dx, dy)
                && s < best_sad
            {
                best_sad = s;
                best_cx = dx;
                best_cy = dy;
            }
        }
    }
    if seed_cx != 0 || seed_cy != 0 {
        for dy in (seed_cy - 2)..=(seed_cy + 2) {
            for dx in (seed_cx - 2)..=(seed_cx + 2) {
                if let Some(s) = eval_sad_grid(prev_c, curr_c, mask_c, COARSE_SIDE, dx, dy)
                    && s < best_sad
                {
                    best_sad = s;
                    best_cx = dx;
                    best_cy = dy;
                }
            }
        }
    }

    // Level 2: Fine 92x92 refinement (`±3` fine cells around coarse winner, plus zero check).
    let fine_scale = side as f32 / FINE_SIDE as f32; // ~8 px/cell
    let base_fx = best_cx * 2;
    let base_fy = best_cy * 2;
    let mut best_fx = base_fx;
    let mut best_fy = base_fy;
    let mut fine_best_sad = u32::MAX;
    let zero_sad_f = eval_sad_grid(prev_f, curr_f, mask_f, FINE_SIDE, 0, 0).unwrap_or(u32::MAX);

    for dy in (base_fy - 3)..=(base_fy + 3) {
        for dx in (base_fx - 3)..=(base_fx + 3) {
            if let Some(s) = eval_sad_grid(prev_f, curr_f, mask_f, FINE_SIDE, dx, dy)
                && s < fine_best_sad
            {
                fine_best_sad = s;
                best_fx = dx;
                best_fy = dy;
            }
        }
    }

    if best_fx == 0 && best_fy == 0 {
        return (0.0, 0.0, zero_sad_f < 20_000);
    }

    let confident = (zero_sad_f != u32::MAX && fine_best_sad + 150 < (zero_sad_f * 4) / 5)
        || (zero_sad_c != u32::MAX && best_sad + 200 < (zero_sad_c * 3) / 4);
    if !confident {
        return (0.0, 0.0, false);
    }
    (best_fx as f32 * fine_scale, best_fy as f32 * fine_scale, true)
}

fn eval_sad_grid(
    prev: &[u8],
    curr: &[u8],
    mask: &[u8],
    gside: usize,
    dx: i32,
    dy: i32,
) -> Option<u32> {
    let mut sad = 0u32;
    let mut count = 0u32;
    let gs = gside as i32;
    for y in (2..gs - 2).step_by(2) {
        let py = y - dy;
        if py < 0 || py >= gs {
            continue;
        }
        for x in (2..gs - 2).step_by(2) {
            let px = x - dx;
            if px < 0 || px >= gs {
                continue;
            }
            let ci = (y * gs + x) as usize;
            let pi = (py * gs + px) as usize;
            if mask[ci] == 0 || mask[pi] == 0 {
                continue;
            }
            sad += prev[pi].abs_diff(curr[ci]) as u32;
            count += 1;
        }
    }
    if count < (gs * gs / 10) as u32 {
        None
    } else {
        Some((sad * 1000) / count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body_at(x: f32, y: f32, with_head: bool) -> BodyCandidate {
        BodyCandidate {
            bounds: Rect {
                x,
                y,
                w: 40.0,
                h: 90.0,
            },
            head: with_head.then_some(Rect {
                x: x + 10.0,
                y,
                w: 20.0,
                h: 20.0,
            }),
            torso: Some(Rect {
                x,
                y: y + 22.0,
                w: 40.0,
                h: 40.0,
            }),
            legs: None,
            score: 0.9,
        }
    }

    #[test]
    fn four_frame_kill_pulse_locks_only_b_while_e_and_h_cross_reticle() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
            CurveConfig::default(),
        );

        let enemy_b = body_at(348.0, 328.0, true); // On crosshair
        let mut enemy_e = body_at(500.0, 328.0, true);
        let enemy_h = body_at(160.0, 328.0, true);

        // Frame 1: track B
        let d1 = FrameDetections {
            bodies: vec![enemy_b, enemy_e, enemy_h],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let out1 = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), &d1).unwrap();
        let id_b = out1.track_id;

        // Frames 2..5: kill hitmarker stays on crosshair (4 frames!) as B drops out and E crosses crosshair
        for step in 0..4u64 {
            enemy_e.bounds.x = 348.0; // E moves straight onto crosshair!
            enemy_e.head = Some(Rect {
                x: 358.0,
                y: 328.0,
                w: 20.0,
                h: 20.0,
            });
            enemy_e.torso = Some(Rect {
                x: 348.0,
                y: 350.0,
                w: 40.0,
                h: 40.0,
            });

            let bodies = if step == 0 {
                vec![enemy_b, enemy_e, enemy_h]
            } else {
                vec![enemy_e, enemy_h]
            };
            let d_k = FrameDetections {
                bodies,
                kill_markers: vec![Rect {
                    x: 355.0,
                    y: 355.0,
                    w: 26.0,
                    h: 26.0,
                }],
                dead_bodies: vec![],
            };
            let out = mem
                .update(&[], 736, 32_000 + step * 16_000, 2560, 1440, (0, 0), &d_k)
                .expect("E and H must remain targetable during B's 4-frame kill pulse");
            assert_ne!(out.track_id, id_b, "B must stay locked");
        }
    }

    #[test]
    fn vanished_dead_b_does_not_lock_e_peeking_same_spot_later() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
            CurveConfig::default(),
        );

        let enemy_b = body_at(348.0, 328.0, true);
        let d1 = FrameDetections {
            bodies: vec![enemy_b],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let id_b = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), &d1).unwrap().track_id;

        // Kill B
        let d2 = FrameDetections {
            bodies: vec![enemy_b],
            kill_markers: vec![Rect {
                x: 355.0,
                y: 355.0,
                w: 26.0,
                h: 26.0,
            }],
            dead_bodies: vec![],
        };
        assert!(mem.update(&[], 736, 32_000, 2560, 1440, (0, 0), &d2).is_none());

        // B vanishes behind cover for 2 frames and kill marker disappears
        let empty = FrameDetections::default();
        assert!(mem.update(&[], 736, 48_000, 2560, 1440, (0, 0), &empty).is_none());
        assert!(mem.update(&[], 736, 64_000, 2560, 1440, (0, 0), &empty).is_none());

        // Enemy E peeks the EXACT same screen coordinates `(348, 328)` where B died!
        let enemy_e = body_at(348.0, 328.0, true);
        let d_e = FrameDetections {
            bodies: vec![enemy_e],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let out_e = mem
            .update(&[], 736, 80_000, 2560, 1440, (0, 0), &d_e)
            .expect("new enemy E peeking same angle must NOT be poisoned by dead B");
        assert_ne!(out_e.track_id, id_b);
    }

    #[test]
    fn sequential_separate_kills_lock_b_then_e_while_h_stays_alive() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
            CurveConfig::default(),
        );
        let b = body_at(348.0, 328.0, true);
        let e = body_at(440.0, 328.0, true);
        let h = body_at(160.0, 328.0, true);

        let d1 = FrameDetections {
            bodies: vec![b, e, h],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let id_b = mem.update(&[], 736, 10_000, 2560, 1440, (0, 0), &d1).unwrap().track_id;

        // Kill B -> switches to E
        let d2 = FrameDetections {
            bodies: vec![b, e, h],
            kill_markers: vec![Rect {
                x: 355.0,
                y: 355.0,
                w: 26.0,
                h: 26.0,
            }],
            dead_bodies: vec![],
        };
        let id_e = mem.update(&[], 736, 26_000, 2560, 1440, (0, 0), &d2).unwrap().track_id;
        assert_ne!(id_e, id_b);

        // Two kill-free frames reset pulse (aiming toward E)
        let e_near = body_at(360.0, 328.0, true);
        let no_kill = FrameDetections {
            bodies: vec![e_near, h],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        mem.update(&[], 736, 42_000, 2560, 1440, (0, 0), &no_kill);
        mem.update(&[], 736, 58_000, 2560, 1440, (0, 0), &no_kill);

        // Second kill fires on E -> switches cleanly to H!
        let d3 = FrameDetections {
            bodies: vec![e_near, h],
            kill_markers: vec![Rect {
                x: 355.0,
                y: 355.0,
                w: 26.0,
                h: 26.0,
            }],
            dead_bodies: vec![],
        };
        let out_h = mem.update(&[], 736, 74_000, 2560, 1440, (0, 0), &d3).unwrap();
        assert_ne!(out_h.track_id, id_b);
        assert_ne!(out_h.track_id, id_e);
        assert!(out_h.error_px.x < -100.0, "must track H on left, got {:?}", out_h.error_px);
    }

    #[test]
    fn torso_first_when_closer_to_torso_then_steps_to_head() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
            CurveConfig::default(),
        );
        let enemy = BodyCandidate {
            bounds: Rect {
                x: 348.0,
                y: 305.0,
                w: 40.0,
                h: 110.0,
            },
            head: Some(Rect {
                x: 358.0,
                y: 305.0,
                w: 20.0,
                h: 20.0,
            }),
            torso: Some(Rect {
                x: 348.0,
                y: 350.0,
                w: 40.0,
                h: 40.0,
            }),
            legs: None,
            score: 0.9,
        };
        let d = FrameDetections {
            bodies: vec![enemy],
            kill_markers: vec![],
            dead_bodies: vec![],
        };

        let first = mem.update(&[], 736, 10_000, 2560, 1440, (0, 0), &d).unwrap();
        assert!(first.error_px.y > -5.0, "expected torso first, got y={}", first.error_px.y);

        let later = mem.update(&[], 736, 65_000, 2560, 1440, (0, 0), &d).unwrap();
        assert!(later.error_px.y < -45.0, "expected head after step_up_ms, got y={}", later.error_px.y);
    }
}
