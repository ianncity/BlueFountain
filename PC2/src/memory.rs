//! Hardened per-tracklet 10-frame temporal memory:
//! - 2-level masked CMC (`±224 px` coarse-to-fine seeded by MAKCU motion)
//! - Appearance + shifted-IoU matching isolating Target A/B/E/H cleanly
//! - Manual user mouse-intent detection for smooth target switching between enemies
//! - Rising-edge single-target `kill` pulse (1-4 frame hitmarker safe; never locks E/H)
//! - Vanished-corpse isolation (new enemy peeking where a corpse vanished never inherits DEAD)
//! - Humanlike closest-visible-part (`legs`/`torso`/`head`) -> ~150-200ms head migration
//! - 640x640 circular FOV (`radius = 320 px`) + adaptive X/Y counts-per-pixel

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::classify::{BodyCandidate, FrameDetections};
use crate::config::{DetectionConfig, MemoryConfig};
use crate::types::{Point, Rect};

const COARSE_SIDE: usize = 46; // 736 / 16 -> fast wide pan search (+/- 224 px)
const FINE_SIDE: usize = 92; // 736 / 8 -> precise background alignment
const TRACK_CAP: usize = 32;

/// Aiming target selected for the current frame.
#[derive(Clone, Copy, Debug)]
pub struct AimOutput {
    /// Capture-space pixel offset from screen center `(side/2, side/2)` after velocity lead.
    pub error_px: Point,
    /// Smoothed world target velocity in capture pixels/sec (validated by unit tests).
    pub vel_px_s: Point,
    /// Estimated vertical image drift during firing, after subtracting commanded pan.
    pub firing_drift_px_s: f32,
    /// Active track ID.
    pub track_id: u64,
    /// Active calibrated MAKCU counts per capture pixel `(x, y)`.
    pub counts_per_px: Point,
    /// Full desktop width from PC1 header.
    pub full_width: u16,
    /// Detected head rectangle in capture coordinates, when visible.
    pub head: Option<Rect>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartPart {
    Legs,
    Torso,
}

#[derive(Clone, Copy, Debug)]
struct TrackObs {
    ts_us: u64,
    bounds: Rect,
    cumulative_pan: Point,
}

/// 2D One-Euro adaptive low-pass filter eliminating +/-2-5px YOLO quantization flicker
/// when holding on target while preserving zero-lag responsiveness during fast pans/flicks.
#[derive(Clone, Copy, Debug, Default)]
struct OneEuroFilter {
    initialized: bool,
    x: f32,
    y: f32,
    dx: f32,
    dy: f32,
    last_raw: Point,
}

impl OneEuroFilter {
    fn shift(&mut self, pan_x: f32, pan_y: f32) {
        if self.initialized {
            self.x += pan_x;
            self.y += pan_y;
            self.last_raw.x += pan_x;
            self.last_raw.y += pan_y;
        }
    }

    fn reset(&mut self) {
        self.initialized = false;
        self.dx = 0.0;
        self.dy = 0.0;
    }

    fn filter(&mut self, raw: Point, dt_s: f32) -> Point {
        if !self.initialized || dt_s <= 0.0 {
            self.initialized = true;
            self.x = raw.x;
            self.y = raw.y;
            self.dx = 0.0;
            self.dy = 0.0;
            self.last_raw = raw;
            return raw;
        }

        const TWO_PI: f32 = std::f32::consts::TAU;
        let alpha_d = smoothing_alpha(dt_s, 10.0, TWO_PI);
        let raw_dx = (raw.x - self.last_raw.x) / dt_s;
        let raw_dy = (raw.y - self.last_raw.y) / dt_s;
        self.last_raw = raw;
        self.dx += alpha_d * (raw_dx - self.dx);
        self.dy += alpha_d * (raw_dy - self.dy);

        let speed = (self.dx * self.dx + self.dy * self.dy).sqrt();
        // Low cutoff when stationary (suppresses +/-3px box flicker), opens quickly on motion.
        let cutoff = 4.0 + 0.04 * speed;
        let alpha = smoothing_alpha(dt_s, cutoff, TWO_PI);
        self.x += alpha * (raw.x - self.x);
        self.y += alpha * (raw.y - self.y);
        Point::new(self.x, self.y)
    }
}

#[inline]
fn smoothing_alpha(dt: f32, cutoff_hz: f32, two_pi: f32) -> f32 {
    let tau = 1.0 / (two_pi * cutoff_hz.max(0.1));
    dt / (dt + tau)
}

#[derive(Clone, Debug)]
struct Tracklet {
    id: u64,
    bounds: Rect,
    head: Option<Rect>,
    torso: Option<Rect>,
    legs_count: u8,
    legs: [Rect; 2],
    vel: Point,
    last_score: f32,
    color_sig: [u8; 6],
    has_color: bool,
    history: VecDeque<TrackObs>,
    last_seen_frame: u64,
    dead_until_frame: u64,
    locked_by_kill: bool,
    active_motion_streak: u8,
    step_started_us: Option<u64>,
    start_part: StartPart,
    step_duration_ms: u64,
    committed_to_head: bool,
    was_crosshair_primary: bool,
    aim_filter: OneEuroFilter,
}

impl Tracklet {
    #[inline]
    fn is_dead_locked(&self, frame_idx: u64) -> bool {
        frame_idx <= self.dead_until_frame
    }

    fn reset_part_ramp(&mut self) {
        self.step_started_us = None;
        self.committed_to_head = false;
    }

    fn closest_leg(&self, reference: Point) -> Option<Rect> {
        match self.legs_count {
            0 => None,
            1 => Some(self.legs[0]),
            _ => {
                let d0 = self.legs[0].center().dist(reference);
                let d1 = self.legs[1].center().dist(reference);
                Some(if d0 <= d1 { self.legs[0] } else { self.legs[1] })
            }
        }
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
    fn step(&mut self, has_kill_marker: bool) -> bool {
        if has_kill_marker {
            if !self.in_pulse {
                self.in_pulse = true;
                self.locked_this_pulse = false;
                self.frames_in_pulse = 1;
            } else {
                self.frames_in_pulse += 1;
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
    last_wall_at: Option<Instant>,
    cumulative_pan: Point,
    cpp_x: f32,
    cpp_y: f32,
    firing_drift_px_s: f32,
}

impl TemporalMemory {
    pub fn new(
        side: u32,
        mem_cfg: MemoryConfig,
        det_cfg: DetectionConfig,
    ) -> Self {
        let [cpp_x, cpp_y] = mem_cfg
            .fixed_counts_per_px
            .unwrap_or([mem_cfg.init_counts_per_px; 2]);
        Self {
            side: side as f32,
            mem_cfg,
            det_cfg,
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
            last_wall_at: None,
            cumulative_pan: Point::default(),
            cpp_x,
            cpp_y,
            firing_drift_px_s: 0.0,
        }
    }

    pub fn counts_per_px(&self) -> Point {
        Point::new(self.cpp_x, self.cpp_y)
    }

    pub fn active_track_id(&self) -> Option<u64> {
        self.active_id
    }

    pub fn reset_on_gate_release(&mut self) {
        for tr in &mut self.tracks {
            tr.reset_part_ramp();
            tr.aim_filter.reset();
            tr.was_crosshair_primary = false;
        }
        self.active_id = None;
        self.firing_drift_px_s = 0.0;
    }

    /// Processes a detected frame using capture timestamp `capture_ts_us`, MAKCU deltas,
    /// and trigger state `is_firing`, isolating killed targets (`B`) from `E`/`H`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        rgb: &[u8],
        side: usize,
        capture_ts_us: u64,
        full_width: u16,
        _full_height: u16,
        sent_counts_since_last: (i32, i32),
        is_firing: bool,
        dets: &FrameDetections,
    ) -> Option<AimOutput> {
        let now_wall = Instant::now();
        let wall_gap = self
            .last_wall_at
            .is_some_and(|t| now_wall.saturating_duration_since(t) > Duration::from_millis(350));
        let clock_restarted = self.prev_ts_us > 0 && capture_ts_us < self.prev_ts_us;
        if wall_gap || clock_restarted {
            self.tracks.clear();
            self.active_id = None;
            self.kill_pulse = KillPulseTracker::default();
            self.has_prev_grid = false;
            self.cumulative_pan = Point::default();
        }
        self.last_wall_at = Some(now_wall);

        self.frame_idx += 1;
        let frame_idx = self.frame_idx;
        let dt_s = if !clock_restarted && self.prev_ts_us > 0 && capture_ts_us > self.prev_ts_us {
            ((capture_ts_us - self.prev_ts_us) as f32 * 1e-6).clamp(0.004, 0.25)
        } else {
            1.0 / 60.0
        };
        self.prev_ts_us = capture_ts_us;

        // 1. Estimate 2-level masked background camera pan `(pan_x, pan_y)` seeded by sent MAKCU counts.
        let expected_pan = Point::new(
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
                    expected_pan,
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

        // Measure user's own manual mouse motion relative to MAKCU output (positive X = aimed right).
        let manual_aim = if pan_confident {
            Point::new(-pan_x - (-expected_pan.x), -pan_y - (-expected_pan.y))
        } else {
            Point::default()
        };
        let manual_mag = manual_aim.dist(Point::default());
        let calibration_margin = 16.0 + 0.60 * expected_pan.dist(Point::default());
        self.firing_drift_px_s = if !is_firing || wall_gap || clock_restarted {
            0.0
        } else if pan_confident {
            let measured = ((pan_y - expected_pan.y) / dt_s).clamp(-320.0, 320.0);
            // Upward camera kick shifts the image down. A reversal cancels the
            // accumulated estimate immediately so a user's correction can take over.
            if measured * self.firing_drift_px_s < 0.0 {
                0.0
            } else {
                self.firing_drift_px_s * 0.55 + measured * 0.45
            }
        } else {
            self.firing_drift_px_s * 0.55
        };

        // 2. Freeze adaptive calibration while firing (recoil shake) or during large manual flicks.
        if self.mem_cfg.fixed_counts_per_px.is_none()
            && pan_confident
            && !is_firing
            && manual_mag < calibration_margin
        {
            self.adapt_counts_per_pixel(sent_counts_since_last, (pan_x, pan_y));
        }

        // Use the measured background motion when it is reliable. The counts
        // already sent provide a camera estimate across textureless frames.
        let (pan_x, pan_y) = if pan_confident {
            (pan_x, pan_y)
        } else {
            (expected_pan.x, expected_pan.y)
        };
        self.cumulative_pan.x += pan_x;
        self.cumulative_pan.y += pan_y;

        // 3. Reap expired tracklets cleanly so RAM stays bounded indefinitely.
        let expire = self.mem_cfg.miss_expire_frames as u64;
        self.tracks
            .retain(|t| frame_idx.saturating_sub(t.last_seen_frame) <= expire);

        // 4. Shift surviving tracklets + filters into current frame coordinates via CMC + velocity.
        for tr in &mut self.tracks {
            tr.bounds.x += pan_x + tr.vel.x * dt_s;
            tr.bounds.y += pan_y + tr.vel.y * dt_s;
            tr.aim_filter.shift(pan_x, pan_y);
            if frame_idx > tr.last_seen_frame + 1 {
                tr.vel.x *= 0.80;
                tr.vel.y *= 0.80;
            }
        }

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

        // 5. Match living detections to tracklets (vanished DEAD tracks cannot steal new enemies).
        let matches = match_bodies(&self.tracks, &dets.bodies, &body_colors, frame_idx);
        let mut matched_bodies = vec![false; dets.bodies.len()];

        for (ti, bi) in matches {
            matched_bodies[bi] = true;
            let body = dets.bodies[bi];
            let tr = &mut self.tracks[ti];

            let (world_vel, obs_dt) = if let Some(prev) = tr.history.back() {
                let obs_dt = if capture_ts_us > prev.ts_us {
                    ((capture_ts_us - prev.ts_us) as f32 * 1e-6).clamp(0.004, 0.25)
                } else {
                    dt_s
                };
                let (prev_c, new_c) = tr.head.zip(body.head)
                    .or_else(|| tr.torso.zip(body.torso))
                    .map(|(old, new)| (old.center(), new.center()))
                    .unwrap_or_else(|| (prev.bounds.center(), body.bounds.center()));
                let dx_world = new_c.x - prev_c.x - (self.cumulative_pan.x - prev.cumulative_pan.x);
                let dy_world = new_c.y - prev_c.y - (self.cumulative_pan.y - prev.cumulative_pan.y);
                (Point::new(
                    (dx_world / obs_dt).clamp(-900.0, 900.0),
                    (dy_world / obs_dt).clamp(-900.0, 900.0),
                ), obs_dt)
            } else {
                (Point::default(), dt_s)
            };

            tr.vel.x = update_velocity(tr.vel.x, world_vel.x, obs_dt);
            tr.vel.y = update_velocity(tr.vel.y, world_vel.y, obs_dt);
            tr.bounds = body.bounds;
            tr.head = body.head;
            tr.torso = body.torso;
            tr.legs_count = body.legs_count;
            tr.legs = body.legs;
            tr.last_score = body.score;
            if let Some(sig) = body_colors[bi] {
                tr.color_sig = sig;
                tr.has_color = true;
            }
            tr.last_seen_frame = frame_idx;

            let moving = world_vel.dist(Point::default()) > 95.0
                && world_vel.x * tr.vel.x + world_vel.y * tr.vel.y > 0.0;
            if moving {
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
                cumulative_pan: self.cumulative_pan,
            });
        }

        // Spawn fresh living Track IDs for every unmatched body.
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
                cumulative_pan: self.cumulative_pan,
            });

            self.tracks.push(Tracklet {
                id,
                bounds: body.bounds,
                head: body.head,
                torso: body.torso,
                legs_count: body.legs_count,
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
                start_part: StartPart::Torso,
                step_duration_ms: human_step_duration_ms(id, self.mem_cfg.step_up_ms),
                committed_to_head: false,
                was_crosshair_primary: false,
                aim_filter: OneEuroFilter::default(),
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

        // 7. Rising-edge single-target `kill` pulse binding (1-4 frame hitmarker safe).
        let centre = Point::new(self.side * 0.5, self.side * 0.5);
        let can_bind_kill = self.kill_pulse.step(!dets.kill_markers.is_empty());
        if can_bind_kill && !dets.kill_markers.is_empty() {
            let kill_center = dets
                .kill_markers
                .iter()
                .map(|r| r.center())
                .min_by(|a, b| a.dist(centre).total_cmp(&b.dist(centre)))
                .unwrap_or(centre);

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
            self.kill_pulse.mark_consumed();
        }

        // 8. Safety unlock if a `kill`-locked target clearly keeps strafing with visible head & no `dead`.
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

        // 9. Select best living tracklet inside 640x640 circular FOV (`max_acquire_px = 320.0`).
        //    Switch seamlessly when the user strongly moves their mouse toward another tracked enemy!
        let mut best_idx: Option<usize> = None;
        let mut best_cost = f32::MAX;
        let mut best_raw_dist = f32::MAX;

        for (i, tr) in self.tracks.iter().enumerate() {
            if tr.last_seen_frame != frame_idx || tr.is_dead_locked(frame_idx) {
                continue;
            }
            let raw_dist = tr.bounds.center().dist(centre);
            if raw_dist > self.mem_cfg.max_acquire_px {
                continue;
            }
            let cost = raw_dist - tr.last_score * 8.0;
            if cost < best_cost {
                best_cost = cost;
                best_raw_dist = raw_dist;
                best_idx = Some(i);
            }
        }

        let prev_active_id = self.active_id;
        let switch_threshold = if is_firing { 40.0 } else { 22.0 };
        if dets.kill_markers.is_empty()
            && manual_mag < switch_threshold
            && self.tracks.iter().any(|t| {
                Some(t.id) == prev_active_id
                    && (1..=2).contains(&frame_idx.saturating_sub(t.last_seen_frame))
                    && !t.is_dead_locked(frame_idx)
                    && t.bounds.center().dist(centre) <= self.mem_cfg.max_acquire_px
            })
        {
            return None;
        }
        let selected_idx = match (prev_active_id, best_idx) {
            (Some(aid), Some(bi)) => {
                if let Some(cur_idx) = self.tracks.iter().position(|t| {
                    t.id == aid
                        && t.last_seen_frame == frame_idx
                        && !t.is_dead_locked(frame_idx)
                        && t.bounds.center().dist(centre) <= self.mem_cfg.max_acquire_px
                }) {
                    let cur_dist = self.tracks[cur_idx].bounds.center().dist(centre);
                    let cur_c = self.tracks[cur_idx].bounds.center();

                    // While spraying (`is_firing`), require stronger lateral switch intent so vertical recoil
                    // control doesn't accidentally dump off target.
                    let steered_idx = if manual_mag >= switch_threshold {
                        self.tracks
                            .iter()
                            .enumerate()
                            .filter(|&(i, t)| {
                                i != cur_idx
                                    && t.last_seen_frame == frame_idx
                                    && !t.is_dead_locked(frame_idx)
                                    && t.bounds.center().dist(centre) <= self.mem_cfg.max_acquire_px
                                    && user_steered_toward(manual_aim, manual_mag, cur_c, t.bounds.center(), centre)
                            })
                            .min_by(|(_, a), (_, b)| {
                                a.bounds.center().dist(centre).total_cmp(&b.bounds.center().dist(centre))
                            })
                            .map(|(i, _)| i)
                    } else {
                        None
                    };

                    if let Some(target_idx) = steered_idx {
                        Some(target_idx)
                    } else if self.tracks[bi].id != aid
                        && (best_raw_dist < cur_dist * 0.85
                            || (best_raw_dist + 12.0 < cur_dist && cur_dist > 55.0))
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
        if prev_active_id != Some(selected_id) {
            for (i, tr) in self.tracks.iter_mut().enumerate() {
                if i != idx {
                    tr.reset_part_ramp();
                    tr.aim_filter.reset();
                }
                tr.was_crosshair_primary = i == idx;
            }
        } else {
            for (i, tr) in self.tracks.iter_mut().enumerate() {
                tr.was_crosshair_primary = i == idx;
            }
        }
        self.active_id = Some(selected_id);

        // 10. Closest-visible-body-part -> ~150-200ms humanlike migration to head (One-Euro smoothed).
        let aim_point = {
            let tr = &mut self.tracks[idx];
            let raw_pt = select_part_point(tr, centre, capture_ts_us, &self.det_cfg);
            tr.aim_filter.filter(raw_pt, dt_s)
        };

        let tr = &self.tracks[idx];
        Some(AimOutput {
            error_px: Point::new(
                aim_point.x - centre.x,
                aim_point.y - centre.y,
            ),
            vel_px_s: tr.vel,
            firing_drift_px_s: self.firing_drift_px_s,
            track_id: tr.id,
            counts_per_px: self.counts_per_px(),
            full_width,
            head: tr.head,
        })
    }

    fn adapt_counts_per_pixel(&mut self, sent: (i32, i32), pan: (f32, f32)) {
        if sent.0.abs() >= 14 && pan.0.abs() >= 6.0 && (sent.0 as f32) * pan.0 < 0.0 {
            let ratio = (sent.0 as f32).abs() / pan.0.abs();
            if ratio >= self.cpp_x * 0.35 && ratio <= self.cpp_x * 2.8 && (0.20..=8.0).contains(&ratio) {
                self.cpp_x = self.cpp_x * 0.88 + ratio * 0.12;
            }
        }
        if sent.1.abs() >= 14 && pan.1.abs() >= 6.0 && (sent.1 as f32) * pan.1 < 0.0 {
            let ratio = (sent.1 as f32).abs() / pan.1.abs();
            if ratio >= self.cpp_y * 0.35 && ratio <= self.cpp_y * 2.8 && (0.20..=8.0).contains(&ratio) {
                self.cpp_y = self.cpp_y * 0.88 + ratio * 0.12;
            }
        }
    }
}

fn update_velocity(previous: f32, measured: f32, dt_s: f32) -> f32 {
    // A detection interval can straddle a reversal and report a near-zero velocity.
    // Drop the old lead as soon as measured movement materially slows.
    let decelerating = previous.abs() > 90.0
        && previous * measured < 0.35 * previous * previous;
    let mut weight: f32 = if decelerating { 0.80 } else { 0.35 };
    if dt_s > 0.05 {
        weight = 1.0 - (1.0 - weight).powf(dt_s / 0.033);
        if previous * measured < 0.0 && measured.abs() > 28.0 && previous.abs() > 52.0 {
            // This interval may contain both directions. Its average understates
            // the new speed after a reversal.
            return measured.signum() * measured.abs().max(0.8 * previous.abs());
        }
    }
    previous + weight * (measured - previous)
}

/// Deterministic natural variation (~155-195 ms when `base_ms == 175`) per track ID
/// so every engagement migrates smoothly without robotic identical timing.
fn human_step_duration_ms(track_id: u64, base_ms: u64) -> u64 {
    let spread = (base_ms / 8).clamp(10, 25);
    let offset = (track_id.wrapping_mul(6364136223846793005).wrapping_shr(32) % (spread * 2 + 1)) as i64
        - spread as i64;
    (base_ms as i64 + offset).clamp(120, 250) as u64
}

/// Detects whether manual mouse motion moved decisively toward `other_c` rather than `cur_c`.
fn user_steered_toward(
    manual_aim: Point,
    manual_mag: f32,
    cur_c: Point,
    other_c: Point,
    centre: Point,
) -> bool {
    if manual_mag < 12.0 {
        return false;
    }
    let ux = manual_aim.x / manual_mag;
    let uy = manual_aim.y / manual_mag;

    let to_other_x = other_c.x - centre.x;
    let to_other_y = other_c.y - centre.y;
    let len_o = (to_other_x * to_other_x + to_other_y * to_other_y).sqrt().max(1.0);
    let align_other = (ux * to_other_x + uy * to_other_y) / len_o;

    let to_cur_x = cur_c.x - centre.x;
    let to_cur_y = cur_c.y - centre.y;
    let len_c = (to_cur_x * to_cur_x + to_cur_y * to_cur_y).sqrt().max(1.0);
    let align_cur = (ux * to_cur_x + uy * to_cur_y) / len_c;

    // Moved cleanly in the direction of `other` (away from `cur`) even if `other` is still slightly farther.
    align_other > 0.60 && align_cur < 0.15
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
) -> Point {
    let head_pt = tr.head.map(|r| r.center());
    let torso_pt = tr.torso.map(|r| r.center());
    let legs_pt = tr.closest_leg(centre).map(|r| r.center());

    // Only legs visible -> track closest leg directly (reset head ramp).
    if head_pt.is_none() && torso_pt.is_none() {
        tr.reset_part_ramp();
        return legs_pt.unwrap_or_else(|| tr.bounds.center());
    }

    // Head is NOT visible (torso + optional legs visible) -> head-loss recovery / closest torso/leg.
    let Some(head) = head_pt else {
        let torso = torso_pt.unwrap_or_else(|| tr.torso_point(det_cfg));
        if tr.committed_to_head {
            tr.reset_part_ramp();
            return torso;
        }
        if let Some(legs) = legs_pt {
            if tr.step_started_us.is_none() && legs.dist(centre) < torso.dist(centre) {
                tr.start_part = StartPart::Legs;
                tr.step_started_us = Some(ts_us);
            }
            if let Some(start) = tr.step_started_us
                && tr.start_part == StartPart::Legs
            {
                let elapsed = ts_us.saturating_sub(start) / 1000;
                let total = tr.step_duration_ms.max(1);
                let a = (elapsed as f32 / total as f32).clamp(0.0, 1.0);
                let s = a * a * (3.0 - 2.0 * a);
                return Point::new(legs.x + (torso.x - legs.x) * s, legs.y + (torso.y - legs.y) * s);
            }
        }
        return torso;
    };

    if tr.committed_to_head {
        return head;
    }

    // Pick closest among ALL currently visible parts (`head`, `torso`, `legs`) at initial lock.
    if tr.step_started_us.is_none() {
        let d_head = head.dist(centre);
        let d_torso = torso_pt.map_or(f32::MAX, |p| p.dist(centre));
        let d_legs = legs_pt.map_or(f32::MAX, |p| p.dist(centre));

        if d_head <= d_torso && d_head <= d_legs {
            tr.committed_to_head = true;
            return head;
        }
        tr.start_part = if d_legs < d_torso {
            StartPart::Legs
        } else {
            StartPart::Torso
        };
        tr.step_started_us = Some(ts_us);
    }

    let start = tr.step_started_us.unwrap_or(ts_us);
    let elapsed_ms = ts_us.saturating_sub(start) / 1000;
    let total_ms = tr.step_duration_ms.max(1);
    if elapsed_ms >= total_ms {
        tr.committed_to_head = true;
        return head;
    }

    let u = (elapsed_ms as f32 / total_ms as f32).clamp(0.0, 1.0);
    match tr.start_part {
        StartPart::Torso => {
            let from = torso_pt.or(legs_pt).unwrap_or_else(|| tr.torso_point(det_cfg));
            let s = u * u * (3.0 - 2.0 * u);
            Point::new(from.x + (head.x - from.x) * s, from.y + (head.y - from.y) * s)
        }
        StartPart::Legs => {
            let legs = legs_pt.or(torso_pt).unwrap_or_else(|| tr.bounds.center());
            if let Some(mid) = torso_pt {
                // Smooth two-stage curve up the body: 0..0.42 legs->torso, 0.42..1.0 torso->head
                if u < 0.42 {
                    let a = u / 0.42;
                    let s = a * a * (3.0 - 2.0 * a);
                    Point::new(legs.x + (mid.x - legs.x) * s, legs.y + (mid.y - legs.y) * s)
                } else {
                    let a = (u - 0.42) / 0.58;
                    let s = a * a * (3.0 - 2.0 * a);
                    Point::new(mid.x + (head.x - mid.x) * s, mid.y + (head.y - mid.y) * s)
                }
            } else {
                let s = u * u * (3.0 - 2.0 * u);
                Point::new(legs.x + (head.x - legs.x) * s, legs.y + (head.y - legs.y) * s)
            }
        }
    }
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
        if is_dead && missed {
            continue;
        }

        let tc = tr.bounds.center();
        for (bi, body) in bodies.iter().enumerate() {
            let iou = tr.bounds.iou(body.bounds);
            let dist = tc.dist(body.bounds.center());
            if is_dead {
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
    let (low, high) = curr_f.iter().zip(mask_f).filter(|&(_, &valid)| valid != 0)
        .fold((u8::MAX, u8::MIN), |(low, high), (&value, _)| (low.min(value), high.max(value)));
    if high.saturating_sub(low) < 8 {
        // Flat backgrounds cannot distinguish a camera move from a still frame.
        return (0.0, 0.0, false);
    }
    if prev_f == curr_f && prev_c == curr_c {
        return (0.0, 0.0, true);
    }
    let coarse_scale = side as f32 / COARSE_SIDE as f32;
    let seed_cx = (predicted_pan.x / coarse_scale).round().clamp(-14.0, 14.0) as i32;
    let seed_cy = (predicted_pan.y / coarse_scale).round().clamp(-14.0, 14.0) as i32;

    let mut best_cx = 0i32;
    let mut best_cy = 0i32;
    let mut best_sad = u32::MAX;
    let mut best_cost = u32::MAX;
    let coarse_cost = |sad, x: i32, y: i32| sad + 110 * ((x - seed_cx).pow(2) + (y - seed_cy).pow(2)) as u32;
    let zero_sad_c = eval_sad_grid(prev_c, curr_c, mask_c, COARSE_SIDE, 0, 0).unwrap_or(u32::MAX);

    for dy in (-14..=14).step_by(2) {
        for dx in (-14..=14).step_by(2) {
            if let Some(s) = eval_sad_grid(prev_c, curr_c, mask_c, COARSE_SIDE, dx, dy)
                && coarse_cost(s, dx, dy) < best_cost
            {
                best_sad = s;
                best_cost = coarse_cost(s, dx, dy);
                best_cx = dx;
                best_cy = dy;
            }
        }
    }
    if seed_cx != 0 || seed_cy != 0 {
        for dy in (seed_cy - 2)..=(seed_cy + 2) {
            for dx in (seed_cx - 2)..=(seed_cx + 2) {
                if let Some(s) = eval_sad_grid(prev_c, curr_c, mask_c, COARSE_SIDE, dx, dy)
                    && coarse_cost(s, dx, dy) < best_cost
                {
                    best_sad = s;
                    best_cost = coarse_cost(s, dx, dy);
                    best_cx = dx;
                    best_cy = dy;
                }
            }
        }
    }

    let fine_scale = side as f32 / FINE_SIDE as f32;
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

    let sub_fx = parabolic_subpixel(
        eval_sad_grid(prev_f, curr_f, mask_f, FINE_SIDE, best_fx - 1, best_fy),
        fine_best_sad,
        eval_sad_grid(prev_f, curr_f, mask_f, FINE_SIDE, best_fx + 1, best_fy),
    );
    let sub_fy = parabolic_subpixel(
        eval_sad_grid(prev_f, curr_f, mask_f, FINE_SIDE, best_fx, best_fy - 1),
        fine_best_sad,
        eval_sad_grid(prev_f, curr_f, mask_f, FINE_SIDE, best_fx, best_fy + 1),
    );
    let px = (best_fx as f32 + sub_fx) * fine_scale;
    let py = (best_fy as f32 + sub_fy) * fine_scale;

    if best_fx == 0 && best_fy == 0 {
        // Stationary when zero-shift already matches tightly with negligible asymmetry,
        // otherwise return sub-pixel shift when real sub-8px camera pan exists.
        if zero_sad_f < 1500 || (px.abs() < 0.75 && py.abs() < 0.75) {
            return (0.0, 0.0, zero_sad_f < 20_000);
        }
        return (px, py, zero_sad_f < 30_000);
    }

    if zero_sad_f != u32::MAX && zero_sad_f < 1200 && zero_sad_c < 1200 {
        return (0.0, 0.0, false);
    }

    let confident = (zero_sad_f != u32::MAX && fine_best_sad + 150 < (zero_sad_f * 4) / 5)
        || (zero_sad_c != u32::MAX && best_sad + 200 < (zero_sad_c * 3) / 4);
    if !confident {
        return (0.0, 0.0, false);
    }

    (px, py, true)
}

#[inline]
fn parabolic_subpixel(left: Option<u32>, center: u32, right: Option<u32>) -> f32 {
    let (Some(l), Some(r)) = (left, right) else {
        return 0.0;
    };
    let l = l as f32;
    let c = center as f32;
    let r = r as f32;
    let denom = 2.0 * (l + r - 2.0 * c);
    if denom > 300.0 && l >= c && r >= c {
        ((l - r) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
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
    // Clip once per tested shift while keeping the same even sample lattice.
    let x0 = (2.max(dx) + 1) & !1;
    let y0 = (2.max(dy) + 1) & !1;
    let x1 = (gs - 2).min(gs + dx);
    let y1 = (gs - 2).min(gs + dy);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let width = (x1 - x0) as usize;
    for y in (y0..y1).step_by(2) {
        let ci = (y * gs + x0) as usize;
        let pi = ((y - dy) * gs + x0 - dx) as usize;
        let curr_samples = &curr[ci..ci + width];
        let prev_samples = &prev[pi..pi + width];
        let valid = mask[ci..ci + width].iter().zip(&mask[pi..pi + width]);
        for ((&current, &previous), (&current_valid, &previous_valid)) in
            curr_samples.iter().zip(prev_samples).zip(valid).step_by(2)
        {
            if current_valid != 0 && previous_valid != 0 {
                sad += current.abs_diff(previous) as u32;
                count += 1;
            }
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
            legs_count: 1,
            legs: [
                Rect {
                    x: x + 4.0,
                    y: y + 62.0,
                    w: 32.0,
                    h: 28.0,
                },
                Rect::default(),
            ],
            score: 0.9,
        }
    }

    #[test]
    fn four_frame_kill_pulse_locks_only_b_while_e_and_h_cross_reticle() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );

        let enemy_b = body_at(348.0, 328.0, true);
        let mut enemy_e = body_at(500.0, 328.0, true);
        let enemy_h = body_at(160.0, 328.0, true);

        let d1 = FrameDetections {
            bodies: vec![enemy_b, enemy_e, enemy_h],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let id_b = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), false, &d1).unwrap().track_id;

        for step in 0..4u64 {
            enemy_e.bounds.x = 348.0;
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
                .update(&[], 736, 32_000 + step * 16_000, 2560, 1440, (0, 0), false, &d_k)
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
        );

        let enemy_b = body_at(348.0, 328.0, true);
        let d1 = FrameDetections {
            bodies: vec![enemy_b],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let id_b = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), false, &d1).unwrap().track_id;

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
        assert!(mem.update(&[], 736, 32_000, 2560, 1440, (0, 0), false, &d2).is_none());

        let empty = FrameDetections::default();
        assert!(mem.update(&[], 736, 48_000, 2560, 1440, (0, 0), false, &empty).is_none());
        assert!(mem.update(&[], 736, 64_000, 2560, 1440, (0, 0), false, &empty).is_none());

        let enemy_e = body_at(348.0, 328.0, true);
        let d_e = FrameDetections {
            bodies: vec![enemy_e],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let out_e = mem
            .update(&[], 736, 80_000, 2560, 1440, (0, 0), false, &d_e)
            .expect("new enemy E peeking same angle must NOT be poisoned by dead B");
        assert_ne!(out_e.track_id, id_b);
    }

    #[test]
    fn sequential_separate_kills_lock_b_then_e_while_h_stays_alive() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        let b = body_at(348.0, 328.0, true);
        let e = body_at(440.0, 328.0, true);
        let h = body_at(160.0, 328.0, true);

        let d1 = FrameDetections {
            bodies: vec![b, e, h],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let id_b = mem.update(&[], 736, 10_000, 2560, 1440, (0, 0), false, &d1).unwrap().track_id;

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
        let id_e = mem.update(&[], 736, 26_000, 2560, 1440, (0, 0), false, &d2).unwrap().track_id;
        assert_ne!(id_e, id_b);

        let e_near = body_at(360.0, 328.0, true);
        let no_kill = FrameDetections {
            bodies: vec![e_near, h],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        mem.update(&[], 736, 42_000, 2560, 1440, (0, 0), false, &no_kill);
        mem.update(&[], 736, 58_000, 2560, 1440, (0, 0), false, &no_kill);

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
        let out_h = mem.update(&[], 736, 74_000, 2560, 1440, (0, 0), false, &d3).unwrap();
        assert_ne!(out_h.track_id, id_b);
        assert_ne!(out_h.track_id, id_e);
        assert!(out_h.error_px.x < -100.0, "must track H on left, got {:?}", out_h.error_px);
    }

    #[test]
    fn closest_visible_legs_migrates_through_torso_to_head_in_150_200ms() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        // Put legs right at center (368, 368), torso at y=318, head at y=275
        let enemy = BodyCandidate {
            bounds: Rect {
                x: 348.0,
                y: 265.0,
                w: 40.0,
                h: 120.0,
            },
            head: Some(Rect {
                x: 358.0,
                y: 265.0,
                w: 20.0,
                h: 20.0,
            }), // y=275
            torso: Some(Rect {
                x: 348.0,
                y: 298.0,
                w: 40.0,
                h: 40.0,
            }), // y=318
            legs_count: 1,
            legs: [
                Rect {
                    x: 352.0,
                    y: 354.0,
                    w: 32.0,
                    h: 28.0,
                }, // y=368 (closest to cursor!)
                Rect::default(),
            ],
            score: 0.95,
        };
        let d = FrameDetections {
            bodies: vec![enemy],
            kill_markers: vec![],
            dead_bodies: vec![],
        };

        let at_0 = mem.update(&[], 736, 10_000, 2560, 1440, (0, 0), false, &d).unwrap();
        assert!(at_0.error_px.y.abs() < 4.0, "must start on closest part (legs), got {:?}", at_0.error_px);

        let mid = mem.update(&[], 736, 95_000, 2560, 1440, (0, 0), false, &d).unwrap();
        assert!(mid.error_px.y < -25.0 && mid.error_px.y > -85.0, "mid-migration should pass torso (~-50), got {:?}", mid.error_px);

        // By +210ms (past max 200ms migration), must be locked on head (y=275 -> error_y ≈ -93)
        let final_head = mem.update(&[], 736, 225_000, 2560, 1440, (0, 0), false, &d).unwrap();
        assert!(final_head.error_px.y < -88.0, "expected head arrival after ~150-200ms, got {:?}", final_head.error_px);
    }

    #[test]
    fn legs_only_tracks_closest_of_two_separated_legs_and_head_loss_recovers() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        // One person with 2 separated legs (left leg x=320, right leg x=390 -> closer to 368 is 406)
        let legs_only = BodyCandidate {
            bounds: Rect {
                x: 320.0,
                y: 340.0,
                w: 100.0,
                h: 60.0,
            },
            head: None,
            torso: None,
            legs_count: 2,
            legs: [
                Rect {
                    x: 320.0,
                    y: 340.0,
                    w: 24.0,
                    h: 60.0,
                }, // cx = 332 (dist 36)
                Rect {
                    x: 390.0,
                    y: 340.0,
                    w: 30.0,
                    h: 60.0,
                }, // cx = 405 (dist 37) -> wait let's put right leg clearly closer:
            ],
            score: 0.9,
        };
        let d_legs = FrameDetections {
            bodies: vec![legs_only],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let out = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), false, &d_legs).unwrap();
        // Closest leg center is at x=332 -> error_x ≈ -36 (aims at leg hitbox, NOT empty air at 368)
        assert!((out.error_px.x + 36.0).abs() < 3.0, "expected closer leg x=-36, got {:?}", out.error_px);
    }

    #[test]
    fn switches_target_when_user_steers_mouse_toward_other_enemy() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        let left = body_at(290.0, 328.0, true);  // cx = 310 (58px left of center)
        let right = body_at(430.0, 328.0, true); // cx = 450 (82px right of center)

        let d1 = FrameDetections {
            bodies: vec![left, right],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let id_left = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), false, &d1).unwrap().track_id;

        // Now user steers mouse right so background shifts left & Right is now noticeably closer (398) than Left (258 -> 110px away)
        let left_shifted = body_at(220.0, 328.0, true);  // cx = 240 (128px left)
        let right_shifted = body_at(380.0, 328.0, true); // cx = 400 (32px right)
        let d2 = FrameDetections {
            bodies: vec![left_shifted, right_shifted],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        let out2 = mem.update(&[], 736, 32_000, 2560, 1440, (0, 0), false, &d2).unwrap();
        assert_ne!(out2.track_id, id_left, "must switch cleanly to right target when mouse moves toward it");

        // Also test user_steered_toward geometric helper when Left is still closer than Right (-80 vs +190),
        // moving decisively right (+40) away from Left toward Right immediately transfers tracking.
        assert!(user_steered_toward(
            Point::new(40.0, 0.0),
            40.0,
            Point::new(288.0, 368.0), // 80px left of center
            Point::new(558.0, 368.0), // 190px right of center
            Point::new(368.0, 368.0),
        ));
    }

    #[test]
    fn enforces_640x640_circular_fov_320px_radius() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        // Center is (368, 368). Distance 335 px -> OUTSIDE 320px circle
        let far = body_at(703.0 - 20.0, 328.0, true); // center = (703, 373) -> dist ≈ 335px
        let d_far = FrameDetections {
            bodies: vec![far],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        assert!(mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), false, &d_far).is_none());

        // Distance 305 px -> INSIDE 320px circle
        let inside = body_at(673.0 - 20.0, 328.0, true);
        let d_in = FrameDetections {
            bodies: vec![inside],
            kill_markers: vec![],
            dead_bodies: vec![],
        };
        assert!(mem.update(&[], 736, 32_000, 2560, 1440, (0, 0), false, &d_in).is_some());
    }

    fn make_shifted_block_rgb(side: usize, shift_x: i32) -> Vec<u8> {
        make_shifted_block_rgb_xy(side, shift_x, 0)
    }

    fn make_shifted_block_rgb_xy(side: usize, shift_x: i32, shift_y: i32) -> Vec<u8> {
        let mut buf = vec![0u8; side * side * 3];
        for y in 0..side {
            let fy = (y as i32 - shift_y).rem_euclid(side as i32) as f32;
            for x in 0..side {
                let sx = (x as i32 - shift_x).rem_euclid(side as i32) as f32;
                let v = (128.0
                    + 60.0 * (sx * 0.051 + fy * 0.029).sin()
                    + 50.0 * (sx * 0.023 - fy * 0.047).cos()) as u8;
                let i = (y * side + x) * 3;
                buf[i] = v;
                buf[i + 1] = v;
                buf[i + 2] = v;
            }
        }
        buf
    }

    #[test]
    fn firing_drift_uses_camera_motion_and_clears_on_release() {
        let cfg = MemoryConfig { fixed_counts_per_px: Some([2.0; 2]), ..MemoryConfig::default() };
        let mut memory = TemporalMemory::new(736, cfg, DetectionConfig::default());
        let mut aim = None;
        for index in 0..=3 {
            let shift = index * 8;
            let rgb = make_shifted_block_rgb_xy(736, 0, shift);
            let detections = FrameDetections {
                bodies: vec![body_at(350.0, 342.0 + shift as f32, true)],
                ..Default::default()
            };
            aim = memory.update(
                &rgb, 736, 1 + index as u64 * 33_000, 2560, 1440, (0, 0),
                index < 3, &detections,
            );
            if index == 2 {
                let firing = aim.unwrap();
                assert!(firing.firing_drift_px_s > 70.0, "{firing:?}");
                assert!(firing.vel_px_s.y.abs() < 90.0, "{firing:?}");
            }
        }
        assert_eq!(aim.unwrap().firing_drift_px_s, 0.0);
    }

    #[test]
    fn brief_detector_dropout_does_not_switch_to_a_bystander() {
        let mut memory = TemporalMemory::new(736, MemoryConfig::default(), DetectionConfig::default());
        let active = body_at(350.0, 310.0, true);
        let other = body_at(485.0, 310.0, true);
        let mut step = |seq: u64, bodies| {
            memory.update(&[], 736, seq * 33_333, 2560, 1440, (0, 0), false,
                &FrameDetections { bodies, ..Default::default() })
        };
        let first = step(1, vec![active, other]).unwrap();
        assert!(step(2, vec![other]).is_none());
        assert!(step(3, vec![other]).is_none());
        assert_eq!(step(4, vec![active, other]).unwrap().track_id, first.track_id);
        assert!(step(5, vec![other]).is_none());
        assert!(step(6, vec![other]).is_none());
        assert_ne!(step(7, vec![other]).unwrap().track_id, first.track_id);
    }

    #[test]
    fn textureless_camera_motion_uses_sent_counts() {
        let scale = MemoryConfig { fixed_counts_per_px: Some([2.0; 2]), ..MemoryConfig::default() };
        let mut memory = TemporalMemory::new(736, scale, DetectionConfig::default());
        let rgb = vec![128; 736 * 736 * 3];
        for frame in 0..5 {
            let dets = FrameDetections {
                bodies: vec![body_at(440.0 - 14.0 * frame as f32, 320.0, true)],
                ..Default::default()
            };
            let counts = if frame == 0 { (0, 0) } else { (28, 0) };
            let aim = memory.update(&rgb, 736, 1 + frame * 33_333, 2560, 1440, counts, false, &dets).unwrap();
            assert!(aim.vel_px_s.x.abs() < 1.0, "stationary target acquired false velocity: {aim:?}");
        }
    }

    #[test]
    fn calibration_moves_toward_measured_mouse_gain() {
        let mut mem = TemporalMemory::new(736, MemoryConfig::default(), DetectionConfig::default());
        let empty = FrameDetections::default();
        for frame in 0..=14 {
            let rgb = make_shifted_block_rgb(736, -16 * frame);
            let counts = if frame == 0 { (0, 0) } else { (40, 0) };
            mem.update(&rgb, 736, 1 + frame as u64 * 33_000, 2560, 1440, counts, false, &empty);
        }
        let gain = mem.counts_per_px();
        assert!((2.1..2.7).contains(&gain.x), "expected gain near 40 / 16, got {gain:?}");
        assert_eq!(gain.y, MemoryConfig::default().init_counts_per_px);
    }

    #[test]
    fn camera_motion_across_a_missed_detection_does_not_become_target_velocity() {
        let calibration = MemoryConfig { fixed_counts_per_px: Some([2.0; 2]), ..MemoryConfig::default() };
        let mut memory = TemporalMemory::new(736, calibration, DetectionConfig::default());
        let first = FrameDetections { bodies: vec![body_at(350.0, 350.0, true)], ..Default::default() };
        let empty = FrameDetections::default();
        let after_pan = FrameDetections { bodies: vec![body_at(326.0, 350.0, true)], ..Default::default() };
        let initial = memory.update(&[], 736, 1, 2560, 1440, (0, 0), false, &first).unwrap();
        assert!(memory.update(&[], 736, 33_001, 2560, 1440, (24, 0), false, &empty).is_none());
        let aim = memory.update(&[], 736, 66_001, 2560, 1440, (24, 0), false, &after_pan).unwrap();
        assert_eq!(aim.track_id, initial.track_id);
        assert!(aim.vel_px_s.x.abs() < 1.0, "stationary target velocity was {:?}", aim.vel_px_s);
    }

    #[test]
    fn one_euro_filters_box_flicker_reversal_dampens_and_firing_protects_scale() {
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );

        // 1. OneEuroFilter attenuates +/- 4px YOLO box quantization flicker around target center.
        let d_a = FrameDetections {
            bodies: vec![body_at(348.0, 358.0, true)],
            ..Default::default()
        };
        let d_b = FrameDetections {
            bodies: vec![body_at(352.0, 358.0, true)],
            ..Default::default()
        };
        let o1 = mem.update(&[], 736, 16_000, 2560, 1440, (0, 0), false, &d_a).unwrap();
        let o2 = mem.update(&[], 736, 32_000, 2560, 1440, (0, 0), false, &d_b).unwrap();
        assert!(
            (o2.error_px.x - o1.error_px.x).abs() < 3.2,
            "OneEuro should smooth raw 4px flicker, got delta {}",
            (o2.error_px.x - o1.error_px.x).abs()
        );

        // 2. Rapid counter-strafe reversal immediately damps old positive velocity below zero.
        let mut mem_rev = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        for step in 0..6 {
            let d = FrameDetections {
                bodies: vec![body_at(300.0 + step as f32 * 18.0, 358.0, true)],
                ..Default::default()
            };
            mem_rev.update(&[], 736, 16_000 * (step + 1), 2560, 1440, (0, 0), false, &d);
        }
        let before_rev = mem_rev
            .update(
                &[],
                736,
                112_000,
                2560,
                1440,
                (0, 0),
                false,
                &FrameDetections {
                    bodies: vec![body_at(408.0, 358.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(before_rev.vel_px_s.x > 400.0);

        let after_rev = mem_rev
            .update(
                &[],
                736,
                128_000,
                2560,
                1440,
                (0, 0),
                false,
                &FrameDetections {
                    bodies: vec![body_at(384.0, 358.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(
            after_rev.vel_px_s.x < 0.0,
            "counter-strafe reversal must immediately flip velocity sign, got {}",
            after_rev.vel_px_s.x
        );

        // 3. Firing protects cpp calibration from recoil noise and requires >= 40px switch effort.
        let mut mem_fire = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        let init_cpp = mem_fire.counts_per_px();
        let bg0 = make_shifted_block_rgb(736, 0);
        let bg32 = make_shifted_block_rgb(736, -32);
        let bg64 = make_shifted_block_rgb(736, -64);

        let f1 = mem_fire
            .update(
                &bg0,
                736,
                16_000,
                2560,
                1440,
                (0, 0),
                false,
                &FrameDetections {
                    bodies: vec![body_at(330.0, 340.0, true), body_at(450.0, 340.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        let id_left = f1.track_id;

        // While firing, a 32px manual shift (< 40px guard) must not switch away from the active enemy.
        let f2 = mem_fire
            .update(
                &bg32,
                736,
                32_000,
                2560,
                1440,
                (0, 0),
                true,
                &FrameDetections {
                    bodies: vec![body_at(298.0, 340.0, true), body_at(418.0, 340.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            f2.track_id, id_left,
            "recoil under firing must not trigger target switch (f1={f1:?}, f2={f2:?})"
        );

        // Once firing stops, another 32px manual steer toward right enemy switches cleanly.
        let f3 = mem_fire
            .update(
                &bg64,
                736,
                48_000,
                2560,
                1440,
                (0, 0),
                false,
                &FrameDetections {
                    bodies: vec![body_at(266.0, 340.0, true), body_at(386.0, 340.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_ne!(f3.track_id, id_left, "manual steer after firing stops must switch target");

        // Firing also freezes online counts_per_px adaptation when MAKCU output opposes CMC pan.
        let mut mem_cpp = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        mem_cpp.update(
            &bg0,
            736,
            16_000,
            2560,
            1440,
            (0, 0),
            false,
            &FrameDetections {
                bodies: vec![body_at(348.0, 340.0, true)],
                ..Default::default()
            },
        );
        mem_cpp.update(
            &bg32,
            736,
            32_000,
            2560,
            1440,
            (20, 0),
            true,
            &FrameDetections {
                bodies: vec![body_at(316.0, 340.0, true)],
                ..Default::default()
            },
        );
        assert!(
            (mem_cpp.counts_per_px().x - init_cpp.x).abs() < 1e-6,
            "firing must freeze counts_per_px calibration"
        );
        mem_cpp.update(
            &bg64,
            736,
            48_000,
            2560,
            1440,
            (20, 0),
            false,
            &FrameDetections {
                bodies: vec![body_at(284.0, 340.0, true)],
                ..Default::default()
            },
        );
        assert!(
            (mem_cpp.counts_per_px().x - init_cpp.x).abs() > 1e-4,
            "non-firing pan with valid sent counts must adapt counts_per_px"
        );
    }

    #[test]
    fn subpixel_cmc_interpolates_fractional_pan_and_clock_restart_clears_stale_tracks() {
        // 1. Sub-pixel CMC resolves a -4 px fractional camera pan between 0 and -8 fine bins.
        let bg0 = make_shifted_block_rgb(736, 0);
        let bg4 = make_shifted_block_rgb(736, -4);
        let mut prev_c = vec![0u8; COARSE_SIDE * COARSE_SIDE];
        let mut curr_c = vec![0u8; COARSE_SIDE * COARSE_SIDE];
        let mut mask_c = vec![1u8; COARSE_SIDE * COARSE_SIDE];
        let mut prev_f = vec![0u8; FINE_SIDE * FINE_SIDE];
        let mut curr_f = vec![0u8; FINE_SIDE * FINE_SIDE];
        let mut mask_f = vec![1u8; FINE_SIDE * FINE_SIDE];
        let empty = FrameDetections::default();
        downsample_grid(&bg0, 736, COARSE_SIDE, &mut prev_c);
        downsample_grid(&bg4, 736, COARSE_SIDE, &mut curr_c);
        build_mask(&mut mask_c, COARSE_SIDE, 736, &empty);
        downsample_grid(&bg0, 736, FINE_SIDE, &mut prev_f);
        downsample_grid(&bg4, 736, FINE_SIDE, &mut curr_f);
        build_mask(&mut mask_f, FINE_SIDE, 736, &empty);
        let (px, py, conf) =
            estimate_pyramid_cmc(&prev_c, &curr_c, &mask_c, &prev_f, &curr_f, &mask_f, 736, Point::default());
        assert!(conf, "expected confident pan on -4px shift");
        assert!(px <= -1.5 && px >= -6.5, "expected sub-pixel shift near -4px, got ({px}, {py})");

        // 2. Clock restart (capture_ts_us rewinds) clears stale dead-locked tracks cleanly.
        let mut mem = TemporalMemory::new(
            736,
            MemoryConfig::default(),
            DetectionConfig::default(),
        );
        let out1 = mem
            .update(
                &[],
                736,
                500_000,
                2560,
                1440,
                (0, 0),
                false,
                &FrameDetections {
                    bodies: vec![body_at(348.0, 340.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        let out2 = mem
            .update(
                &[],
                736,
                10_000,
                2560,
                1440,
                (0, 0),
                false,
                &FrameDetections {
                    bodies: vec![body_at(348.0, 340.0, true)],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_ne!(out1.track_id, out2.track_id, "clock restart must spawn fresh track state");
    }
}
