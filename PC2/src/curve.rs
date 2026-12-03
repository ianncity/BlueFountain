//! ABCurves ContinuousPlanner integration with inter-frame smooth tracking & 1 kHz stepping.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use abcurves_native::{
    COMMON_RADIANS_PER_COUNT, Model, ObservationOrdering, Planner, PlannerOptions, Sample,
    SegmentController, SegmentOptions, Vec2,
};

use crate::config::CurveConfig;
use crate::types::Point;

const PI_F64: f64 = std::f64::consts::PI;
const STATIONARY_SPEED_PX_S: f32 = 45.0;
const MAX_PREDICTION_MS: f32 = 220.0;
const MAX_STARTUP_SILENT_SAMPLES: usize = 80;
// Lowered from 45ms -> 37ms (~30% lower onset alongside 1.50x default playback).
const ACQUISITION_BUDGET_MS: usize = 37;

/// Target payload fed from vision thread to `CurveSession`.
#[derive(Clone, Copy, Debug)]
pub struct ObservationTarget {
    pub error_px: Point,
    pub counts_per_px: Point,
    pub full_width: u16,
    pub velocity_px_s: Point,
    pub firing_drift_px_s: f32,
}

#[derive(Clone, Copy, Debug)]
struct InnovationState {
    prev_err: Vec2,
    prev_emitted: (i32, i32),
    prev_wall_us: i64,
    vel_common: Vec2,
}

/// Stateful per-session trajectory generator backed purely by `abcurves.dll` (`Planner` + `SegmentController`).
pub struct CurveSession<'a> {
    ctrl: SegmentController<'a>,
    cfg: CurveConfig,
    samples: VecDeque<Sample>,
    cur_sample: Option<Sample>,
    sample_frac_rem: f64,
    tick_us: i64,
    wall_us: i64,
    tick_history: VecDeque<(i64, i64)>,
    skipped_time_us: i64,
    startup_credit_ticks: usize,
    target_speed_scale: f64,
    emitted_counts: (i32, i32),
    innov: Option<InnovationState>,
    last_observation: Option<(i64, Vec2)>,
    previous_capture_us: Option<i64>,
    started: bool,
    emitted_motion: bool,
    on_target: bool,
    recoil_in_plan: bool,
    static_bias: Vec2,
    rem_x: f64,
    rem_y: f64,
    device_gain: Vec2,
    segment_gain: Vec2,
    last_full_width: u16,
}

fn external_model_dirs(commitment_ms: u32, config_path: Option<&Path>) -> Vec<PathBuf> {
    let tag = format!("{commitment_ms}ms");
    let mut dirs = Vec::new();
    let push_base = |out: &mut Vec<PathBuf>, base: &Path| {
        out.push(base.join("abcurves_models").join(&tag));
        out.push(base.join("vendor/abcurves/models").join(&tag));
        out.push(base.join("models").join(&tag));
        out.push(base.join(&tag));
    };
    if let Some(cfg_dir) = config_path.and_then(|cp| cp.parent()) {
        push_base(&mut dirs, cfg_dir);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        push_base(&mut dirs, exe_dir);
    }
    push_base(&mut dirs, Path::new("."));
    #[cfg(test)]
    push_base(&mut dirs, &crate::replay_asset_dir());
    dirs
}

impl<'a> CurveSession<'a> {
    /// Loads the ABCurves model (`8`, `16`, or `32` ms): uses the embedded resource on Windows
    /// (with external directory fallback) and external model directories on Linux.
    pub fn load_model(commitment_ms: u32, config_path: Option<&Path>) -> Result<Model, String> {
        #[cfg(windows)]
        let embedded_err = match Model::embedded(commitment_ms) {
            Ok(model) => return Ok(model),
            Err(e) => Some(format!("embedded: {e}")),
        };
        #[cfg(not(windows))]
        let embedded_err: Option<String> = None;

        let dirs = external_model_dirs(commitment_ms, config_path);
        for dir in &dirs {
            if dir.join("manifest.json").is_file() && dir.join("model.abcmodel").is_file() {
                return Model::load(dir).map_err(|e| {
                    format!("ABCurves Model::load({commitment_ms}ms at {}): {e}", dir.display())
                });
            }
        }

        let searched: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
        Err(format!(
            "ABCurves {commitment_ms}ms model not found (tried{} dirs: {})",
            embedded_err.map_or_else(String::new, |e| format!(" {e};")),
            searched.join(", ")
        ))
    }

    /// Creates a reusable `Planner`.
    pub fn create_planner(model: &Model, seed: u64) -> Result<Planner, String> {
        Planner::new(
            model,
            PlannerOptions {
                seed,
                ..PlannerOptions::default()
            },
        )
        .map_err(|e| format!("ABCurves Planner::new: {e}"))
    }

    /// Result order is enforced by PC2. A timeout can precede a fresh result
    /// from an earlier capture, so the native controller accepts that capture time.
    pub fn new(planner: &'a mut Planner, cfg: CurveConfig) -> Result<Self, String> {
        let opts = SegmentOptions {
            ordering: ObservationOrdering::Caller,
            max_age_us: 250_000,
            inactivity_timeout_us: 220_000,
            observation_capacity: 64,
        };
        let ctrl = SegmentController::new(planner, opts)
            .map_err(|e| format!("ABCurves SegmentController::new: {e}"))?;
        Ok(Self {
            ctrl,
            cfg,
            samples: VecDeque::with_capacity(64),
            cur_sample: None,
            sample_frac_rem: 0.0,
            tick_us: 0,
            wall_us: 0,
            tick_history: VecDeque::with_capacity(300),
            skipped_time_us: 0,
            startup_credit_ticks: 0,
            target_speed_scale: 1.0,
            emitted_counts: (0, 0),
            innov: None,
            last_observation: None,
            previous_capture_us: None,
            started: false,
            emitted_motion: false,
            on_target: false,
            recoil_in_plan: false,
            static_bias: Vec2::default(),
            rem_x: 0.0,
            rem_y: 0.0,
            device_gain: Vec2::default(),
            segment_gain: Vec2::default(),
            last_full_width: 2560,
        })
    }

    /// Resets session timestamps and pending observations cleanly on gate release.
    pub fn reset(&mut self) {
        let _ = self.ctrl.clear_pending_observations();
        let _ = self.ctrl.reset_segment_session();
        self.samples.clear();
        self.cur_sample = None;
        self.sample_frac_rem = 0.0;
        self.tick_us = 0;
        self.wall_us = 0;
        self.tick_history.clear();
        self.skipped_time_us = 0;
        self.startup_credit_ticks = 0;
        self.target_speed_scale = 1.0;
        self.emitted_counts = (0, 0);
        self.innov = None;
        self.last_observation = None;
        self.previous_capture_us = None;
        self.started = false;
        self.emitted_motion = false;
        self.on_target = false;
        self.recoil_in_plan = false;
        self.static_bias = Vec2::default();
        self.rem_x = 0.0;
        self.rem_y = 0.0;
    }

    fn tick_at(&self, target_wall_us: i64) -> i64 {
        if target_wall_us <= 0 {
            return (self.tick_us - (self.wall_us - target_wall_us)).max(0);
        }
        self.tick_history
            .iter()
            .rev()
            .find(|&&(w, _)| w <= target_wall_us)
            .map_or(0, |&(_, t)| t)
    }

    pub fn unavailable(&mut self) {
        self.reset();
    }

    pub fn stop_recoil(&mut self) -> bool {
        if self.recoil_in_plan {
            self.reset();
            return true;
        }
        false
    }

    #[cfg(test)]
    fn observe(&mut self, target: ObservationTarget, sent: (i32, i32)) -> Result<(), String> {
        self.observe_frame(target, sent, 0)
    }

    /// Submits an angular error at the last output boundary. Its origin is the
    /// emitted sample, while the rest of the current native segment stays committed.
    pub fn observe_frame(
        &mut self,
        target: ObservationTarget,
        sent_since_frame: (i32, i32),
        frame_age_us: i64,
    ) -> Result<(), String> {
        if target.full_width >= 320 {
            self.last_full_width = target.full_width;
        }
        let common_to_px = COMMON_RADIANS_PER_COUNT
            * focal_px_from_hfov(self.last_full_width, self.cfg.seed_hfov_deg);
        self.device_gain = Vec2 {
            x: common_to_px * f64::from(target.counts_per_px.x),
            y: common_to_px * f64::from(target.counts_per_px.y),
        };
        let capture_timestamp_us = self.wall_us - frame_age_us;
        // Sparse observations must lead across a longer gap between replans.
        let low_rate_allowance_ms = self.previous_capture_us.replace(capture_timestamp_us)
            .map_or(0.0, |previous| {
                ((capture_timestamp_us - previous) as f32 * 0.001 - 35.0).clamp(0.0, 65.0)
            });
        let velocity = target.velocity_px_s;
        let speed_sq = velocity.x * velocity.x + velocity.y * velocity.y;
        let capture_us = self.tick_at(capture_timestamp_us);
        let stationary = speed_sq < STATIONARY_SPEED_PX_S * STATIONARY_SPEED_PX_S;
        let horizon_s = (frame_age_us as f32 * 0.001 + self.cfg.lead_ms + low_rate_allowance_ms)
            .min(MAX_PREDICTION_MS) * 0.001;
        let mut px = target.error_px;
        if !stationary {
            let lead = self.cfg.max_lead_px;
            px.x += (velocity.x * horizon_s).clamp(-lead, lead);
            px.y += (velocity.y * horizon_s).clamp(-lead, lead);
        }
        let firing_drift = (target.firing_drift_px_s * frame_age_us as f32 * 1e-6)
            .clamp(-12.0, 12.0);
        px.y += firing_drift;

        let mut error = pixels_to_common_counts(px, self.last_full_width, self.cfg.seed_hfov_deg);
        error.x -= f64::from(sent_since_frame.0) / self.device_gain.x;
        error.y += f64::from(sent_since_frame.1) / self.device_gain.y;

        // World-space OneEuro smoothing on frame-to-frame innovation subtracts self-emitted counts
        // first so detector box jitter is damped without adding lag to flicks or fast target switches.
        if let Some(prev) = self.innov {
            let dt_s = if self.wall_us > prev.prev_wall_us {
                ((self.wall_us - prev.prev_wall_us) as f64 * 1e-6).clamp(0.008, 0.25)
            } else {
                0.033
            };
            let d_sent_x = self.emitted_counts.0 - prev.prev_emitted.0;
            let d_sent_y = self.emitted_counts.1 - prev.prev_emitted.1;
            let pred_x = prev.prev_err.x - f64::from(d_sent_x) / self.device_gain.x;
            let pred_y = prev.prev_err.y + f64::from(d_sent_y) / self.device_gain.y;
            let innov_x = error.x - pred_x;
            let innov_y = error.y - pred_y;
            let innov_px = (innov_x * innov_x + innov_y * innov_y).sqrt() * common_to_px;
            if innov_px < 9.0 {
                let raw_vx = innov_x / dt_s;
                let raw_vy = innov_y / dt_s;
                let alpha_d = smoothing_alpha(dt_s, 5.5);
                let vx = prev.vel_common.x + alpha_d * (raw_vx - prev.vel_common.x);
                let vy = prev.vel_common.y + alpha_d * (raw_vy - prev.vel_common.y);
                let smoothed_speed_px_s = (vx * vx + vy * vy).sqrt() * common_to_px;
                let step_excess_px_s = (innov_px - 3.8).max(0.0) / dt_s;
                let cutoff = 1.5 + 0.14 * smoothed_speed_px_s.max(step_excess_px_s);
                let alpha = smoothing_alpha(dt_s, cutoff);
                error.x = pred_x + alpha * innov_x;
                error.y = pred_y + alpha * innov_y;
                self.innov = Some(InnovationState {
                    prev_err: error,
                    prev_emitted: self.emitted_counts,
                    prev_wall_us: self.wall_us,
                    vel_common: Vec2 { x: vx, y: vy },
                });
            } else {
                self.innov = Some(InnovationState {
                    prev_err: error,
                    prev_emitted: self.emitted_counts,
                    prev_wall_us: self.wall_us,
                    vel_common: Vec2::default(),
                });
            }
        } else {
            self.innov = Some(InnovationState {
                prev_err: error,
                prev_emitted: self.emitted_counts,
                prev_wall_us: self.wall_us,
                vel_common: Vec2::default(),
            });
        }

        let radius_px = (error.x * error.x + error.y * error.y).sqrt() * common_to_px;
        let threshold = if self.on_target {
            self.cfg.deadband_exit_px
        } else {
            self.cfg.deadband_enter_px
        };
        let on_target = stationary
            && firing_drift.abs() < 1.0
            && radius_px <= f64::from(threshold);
        if on_target && !self.on_target && self.started {
            // The native planner has already committed through the end of the
            // buffered segment. Cancel those reports and resume at its boundary.
            if let Some(last) = self.samples.back() {
                self.skipped_time_us += last.timestamp_us - self.tick_us;
                self.tick_us = last.timestamp_us;
            }
            self.samples.clear();
            self.cur_sample = None;
            self.sample_frac_rem = 0.0;
            self.last_observation = None;
            self.emitted_motion = false;
            self.target_speed_scale = 1.0;
            self.static_bias = Vec2::default();
            self.rem_x = 0.0;
            self.rem_y = 0.0;
            self.ctrl.clear_pending_observations().map_err(|e| format!("pause: {e}"))?;
            self.ctrl.unavailable(self.tick_us, self.tick_us, true).map_err(|e| format!("pause: {e}"))?;
        }
        self.on_target = on_target;
        if on_target {
            return Ok(());
        }

        let speed_t = ((radius_px - 6.0) / 14.0).clamp(0.0, 1.0);
        // Taper speed boosts back toward 1.0x when frame delay exceeds 90ms so blind lag spikes do not overshoot.
        let frame_age_ms = frame_age_us.max(0) as f64 * 0.001;
        let latency_t = (1.0 - (frame_age_ms - 90.0) / 30.0).clamp(0.0, 1.0);
        let boost = f64::from(self.cfg.speed_scale) - 1.0;
        self.target_speed_scale = if boost > 0.0 {
            1.0 + boost * speed_t * latency_t
        } else {
            f64::from(self.cfg.speed_scale)
        };

        if stationary && firing_drift.abs() < 1.0 && radius_px < 16.0 {
            let limit = 4.5 / common_to_px;
            self.static_bias.x = (0.88 * self.static_bias.x + 0.14 * error.x).clamp(-limit, limit);
            self.static_bias.y = (0.88 * self.static_bias.y + 0.14 * error.y).clamp(-limit, limit);
        } else {
            self.static_bias = Vec2::default();
        }
        error.x += self.static_bias.x;
        error.y += self.static_bias.y;

        if self.last_observation.is_some_and(|(last_capture, last)| {
            last_capture == capture_us && last.x == error.x && last.y == error.y
        }) {
            return Ok(());
        }
        self.ctrl
            .relative(error, capture_us, self.tick_us)
            .map_err(|e| format!("relative({error:?} @ {capture_us}/{}) failed: {e}", self.tick_us))?;
        if !self.started && radius_px >= 5.0 {
            let frame_age_ms = (frame_age_us.max(0) / 1000) as usize;
            let remaining_ms = ACQUISITION_BUDGET_MS.saturating_sub(frame_age_ms);
            self.startup_credit_ticks = MAX_STARTUP_SILENT_SAMPLES - remaining_ms;
        }
        self.started = true;
        self.recoil_in_plan |= firing_drift != 0.0;
        self.last_observation = Some((capture_us, error));
        Ok(())
    }

    /// Emits at most one report per tick, smoothly advancing ABCurves playback at `target_speed_scale`.
    pub fn step_1ms(&mut self) -> Result<(i32, i32), String> {
        if !self.started || self.on_target {
            return Ok((0, 0));
        }
        self.wall_us += 1000;
        let mut budget = self.target_speed_scale.max(0.1);
        while budget > 1e-9 {
            let take = self.consume_sample_fraction(budget)?;
            if take <= 0.0 {
                break;
            }
            budget -= take;
        }
        let mut report = self.drain_rounded_counts();
        let startup_credit_ticks = std::mem::take(&mut self.startup_credit_ticks);
        for _ in 0..startup_credit_ticks {
            if report != (0, 0) {
                break;
            }
            let previous_tick_us = self.tick_us;
            let _ = self.consume_sample_fraction(1.0)?;
            let extra = self.drain_rounded_counts();
            report.0 += extra.0;
            report.1 += extra.1;
            self.skipped_time_us += self.tick_us - previous_tick_us;
        }
        if self.tick_history.len() >= 300 {
            self.tick_history.pop_front();
        }
        self.tick_history.push_back((self.wall_us, self.tick_us));
        self.emitted_counts.0 += report.0;
        self.emitted_counts.1 += report.1;
        self.emitted_motion |= report != (0, 0);
        Ok(report)
    }

    fn consume_sample_fraction(&mut self, budget: f64) -> Result<f64, String> {
        if self.cur_sample.is_none() {
            if self.samples.is_empty() {
                let seg = self
                    .ctrl
                    .next_segment()
                    .map_err(|e| format!("next_segment: {e}"))?;
                self.segment_gain = self.device_gain;
                self.samples.extend(seg.samples().iter().copied());
            }
            if let Some(sample) = self.samples.pop_front() {
                self.cur_sample = Some(sample);
                self.sample_frac_rem = 1.0;
                self.tick_us = sample.timestamp_us;
            } else {
                return Ok(0.0);
            }
        }
        let Some(sample) = self.cur_sample else {
            return Ok(0.0);
        };
        let take = budget.min(self.sample_frac_rem);
        self.rem_x += sample.displacement.x * self.segment_gain.x * take;
        self.rem_y -= sample.displacement.y * self.segment_gain.y * take;
        self.sample_frac_rem -= take;
        if self.sample_frac_rem <= 1e-9 {
            self.cur_sample = None;
            self.sample_frac_rem = 0.0;
        }
        Ok(take)
    }

    fn drain_rounded_counts(&mut self) -> (i32, i32) {
        let ix = (self.rem_x.round() as i32).clamp(-512, 512);
        let iy = (self.rem_y.round() as i32).clamp(-512, 512);
        self.rem_x -= ix as f64;
        self.rem_y -= iy as f64;
        (ix, iy)
    }
}

#[inline]
fn smoothing_alpha(dt_s: f64, cutoff_hz: f64) -> f64 {
    let rc = 1.0 / (2.0 * PI_F64 * cutoff_hz);
    dt_s / (dt_s + rc)
}

#[inline]
fn focal_px_from_hfov(full_width: u16, hfov_deg: f32) -> f64 {
    let w = if full_width >= 320 { full_width as f64 } else { 2560.0 };
    let half = (hfov_deg as f64 * PI_F64 / 180.0) * 0.5;
    w / (2.0 * half.tan().max(0.1))
}

/// Yaw-first 3D perspective camera angular decomposition matching ABCurves calibration spec.
fn pixels_to_common_counts(error_px: Point, full_width: u16, hfov_deg: f32) -> Vec2 {
    let focal = focal_px_from_hfov(full_width, hfov_deg);
    let x = error_px.x as f64 / focal;
    let y = -(error_px.y as f64) / focal;
    let angle_x = x.atan();
    let angle_y = y.atan2((1.0 + x * x).sqrt());
    Vec2 {
        x: angle_x / COMMON_RADIANS_PER_COUNT,
        y: angle_y / COMMON_RADIANS_PER_COUNT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_to_common_counts_roundtrips_with_focal_conversion() {
        let cpp = Point::new(1.5, 2.0);
        let common = pixels_to_common_counts(Point::new(100.0, -40.0), 1920, 83.0);
        assert!(common.x > 0.0);
        assert!(common.y > 0.0);

        let focal = focal_px_from_hfov(1920, 83.0);
        let expected_dev_x = (common.x * COMMON_RADIANS_PER_COUNT) * focal * cpp.x as f64;
        let expected_dev_y = -(common.y * COMMON_RADIANS_PER_COUNT) * focal * cpp.y as f64;
        assert!((expected_dev_x - 150.0).abs() < 2.0, "got {expected_dev_x}");
        assert!((expected_dev_y + 80.0).abs() < 2.0, "got {expected_dev_y}");
    }

    fn prepare_test_abcurves_lib() {
        #[cfg(windows)]
        {
            let dll = crate::replay_asset_dir().join("abcurves.dll");
            assert!(dll.exists(), "missing {}", dll.display());
            unsafe { std::env::set_var("ABCURVES_LIBRARY", &dll) };
        }
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn centered_frame_cancels_unemitted_samples_and_can_resume() {
        prepare_test_abcurves_lib();
        let cfg = CurveConfig::default();
        let model = CurveSession::load_model(cfg.commitment_ms, None).unwrap();
        let mut planner = CurveSession::create_planner(&model, 7).unwrap();
        let mut curve = CurveSession::new(&mut planner, cfg).unwrap();
        let target = ObservationTarget {
            error_px: Point::new(195.0, -55.0),
            counts_per_px: Point::new(2.4, 2.4),
            full_width: 2560,
            velocity_px_s: Point::default(),
            firing_drift_px_s: 0.0,
        };
        curve.observe(target, (0, 0)).unwrap();
        for _ in 0..120 {
            curve.step_1ms().unwrap();
            if curve.samples.iter().any(|s| s.displacement.x != 0.0) {
                break;
            }
        }
        assert!(curve.samples.iter().any(|s| s.displacement.x != 0.0));
        curve.observe(ObservationTarget { error_px: Point::default(), ..target }, (0, 0)).unwrap();
        for _ in 0..32 {
            assert_eq!(curve.step_1ms().unwrap(), (0, 0));
        }
        curve.observe(target, (0, 0)).unwrap();
        assert!((0..160).any(|_| curve.step_1ms().unwrap().0 > 0));
        curve.unavailable();
        assert!((0..32).all(|_| curve.step_1ms().unwrap() == (0, 0)));
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn firing_drift_moves_toward_the_predicted_vertical_target() {
        prepare_test_abcurves_lib();
        let cfg = CurveConfig::default();
        let model = CurveSession::load_model(cfg.commitment_ms, None).unwrap();
        let run = |estimate: f32| {
            let mut planner = CurveSession::create_planner(&model, 7).unwrap();
            let mut curve = CurveSession::new(&mut planner, cfg.clone()).unwrap();
            let mut history = vec![0; 900];
            let mut y_counts = 0;
            let mut error_sum = 0.0;
            for ms in 0..history.len() {
                history[ms] = y_counts;
                if ms >= 55 && (ms - 55) % 33 == 0 {
                    let capture = ms - 55;
                    curve.observe_frame(
                        ObservationTarget {
                            error_px: Point::new(0.0, capture as f32 * 0.16 - history[capture] as f32 / 1.5),
                            counts_per_px: Point::new(1.5, 1.5),
                            full_width: 2560,
                            velocity_px_s: Point::default(),
                            firing_drift_px_s: estimate,
                        },
                        (0, y_counts - history[capture]),
                        55_000,
                    ).unwrap();
                }
                let (_, dy) = curve.step_1ms().unwrap();
                y_counts += dy;
                if ms >= 500 {
                    error_sum += (ms as f32 * 0.16 - y_counts as f32 / 1.5).abs();
                }
            }
            error_sum / 400.0
        };
        let uncorrected = run(0.0);
        let corrected = run(160.0);
        eprintln!("mean firing error: {uncorrected:.1}px -> {corrected:.1}px");
        assert!(corrected < uncorrected);

        let mut planner = CurveSession::create_planner(&model, 7).unwrap();
        let mut curve = CurveSession::new(&mut planner, cfg).unwrap();
        curve.observe_frame(ObservationTarget {
            error_px: Point::default(),
            counts_per_px: Point::new(2.0, 2.0),
            full_width: 2560,
            velocity_px_s: Point::default(),
            firing_drift_px_s: 160.0,
        }, (0, 0), 55_000).unwrap();
        assert!((0..240).any(|_| curve.step_1ms().unwrap().1 > 0));
        assert!(curve.stop_recoil());
        assert!(!curve.stop_recoil());
        assert!((0..32).all(|_| curve.step_1ms().unwrap() == (0, 0)));
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn closed_loop_tracking_replay() {
        use crate::classify::{BodyCandidate, FrameDetections, select_target};
        use crate::config::{DetectionConfig, TargetingConfig};
        use crate::types::Rect;

        prepare_test_abcurves_lib();

        let scale = [2.4f32, 1.6];
        let mut cfg = CurveConfig::default();
        if let Ok(commitment) = std::env::var("PC2_REPLAY_COMMITMENT_MS") {
            cfg.commitment_ms = commitment
                .parse()
                .expect("PC2_REPLAY_COMMITMENT_MS must be 8, 16, or 32");
            assert!(matches!(cfg.commitment_ms, 8 | 16 | 32));
        }
        let target_cfg = TargetingConfig {
            counts_per_px: scale,
            max_acquire_px: 128.0,
            ..TargetingConfig::default()
        };
        let det_cfg = DetectionConfig::default();
        let model = CurveSession::load_model(cfg.commitment_ms, None).unwrap();
        for seed in [7, 19, 23] {
            for (delay, frame_ms, speed, climb) in [
                (35, 33, 0.0, 0.0),
                (85, 33, 0.0, 0.0),
                (120, 83, 0.0, 0.0),
                (55, 33, 35.0, 0.0),
                (55, 33, 160.0, 0.0),
                (55, 33, 125.0, 60.0),
            ] {
                let mut planner = CurveSession::create_planner(&model, seed).unwrap();
                let mut curve = CurveSession::new(&mut planner, cfg.clone()).unwrap();
                let target = |ms: usize| {
                    let cycle_ms = (ms % 1200) as f32;
                    let travel_ms = if cycle_ms <= 600.0 { cycle_ms } else { 1200.0 - cycle_ms };
                    Point::new(50.0 - travel_ms * speed * 0.001, -15.0 + travel_ms * climb * 0.001)
                };
                let (mut x, mut y) = (0, 0);
                let mut history = vec![(0, 0); 2000];
                let mut errors = Vec::new();
                let mut worst_stationary_report = 0;
                let mut straight_errors = Vec::new();
                let mut first_dwell = None;
                let mut on_target_ms = 0;
                const TARGET_RADIUS_PX: f32 = 5.0;
                let measurement_start = match (speed == 0.0, frame_ms) {
                    (true, 83) => 1300,
                    (true, _) => 950,
                    _ => 650,
                };
                for ms in 0..history.len() {
                    history[ms] = (x, y);
                    if ms >= delay && (ms - delay) % frame_ms == 0 {
                        let capture_ms = ms - delay;
                        let at_capture = history[capture_ms];
                        let world = target(capture_ms);
                        let n = [0.0, 1.6, -1.1, 0.4, -1.5, 0.9][capture_ms / frame_ms % 6];
                        let head = Rect {
                            x: 128.0 + world.x - at_capture.0 as f32 / scale[0] + n - TARGET_RADIUS_PX,
                            y: 128.0 + world.y - at_capture.1 as f32 / scale[1] - n * 0.65 - TARGET_RADIUS_PX,
                            w: 2.0 * TARGET_RADIUS_PX,
                            h: 2.0 * TARGET_RADIUS_PX,
                        };
                        let frame = FrameDetections {
                            bodies: vec![BodyCandidate {
                                bounds: head, head: Some(head), torso: None, legs_count: 0,
                                legs: [Rect::default(); 2], score: 0.94,
                            }],
                            ..Default::default()
                        };
                        let sel = select_target(256, &target_cfg, &det_cfg, &frame).unwrap();
                        curve.observe_frame(
                            ObservationTarget {
                                error_px: sel.error_px,
                                counts_per_px: Point::new(scale[0], scale[1]),
                                full_width: 2560,
                                velocity_px_s: Point::default(),
                                firing_drift_px_s: 0.0,
                            },
                            (x - at_capture.0, y - at_capture.1),
                            delay as i64 * 1000,
                        ).unwrap();
                    }
                    let (dx, dy) = curve.step_1ms().unwrap();
                    x += dx;
                    y += dy;
                    let cursor = Point::new(x as f32 / scale[0], y as f32 / scale[1]);
                    let error = target(ms).dist(cursor);
                    let on_target = error <= TARGET_RADIUS_PX;
                    if on_target {
                        first_dwell.get_or_insert(ms);
                    }
                    if ms >= measurement_start {
                        errors.push(error);
                        on_target_ms += usize::from(on_target);
                        if ms % 600 >= 250 && ms % 600 <= 549 {
                            straight_errors.push(error);
                        }
                        worst_stationary_report = worst_stationary_report.max(dx.abs().max(dy.abs()));
                    }
                }
                let rms = (errors.iter().map(|v| v * v).sum::<f32>() / errors.len() as f32).sqrt();
                errors.sort_by(f32::total_cmp);
                let p95 = errors[errors.len() * 95 / 100];
                let straight = (straight_errors.iter().map(|v| v * v).sum::<f32>() / straight_errors.len() as f32).sqrt();
                let dwell_pct = on_target_ms as f32 * 100.0 / errors.len() as f32;
                eprintln!(
                    "seed={seed} delay={delay}ms frame interval={frame_ms}ms velocity=({speed},{climb})px/s \
                     rms={rms:.1}px p95={p95:.1}px straight RMS={straight:.1}px dwell={dwell_pct:.1}% \
                     first dwell={first_dwell:?}ms"
                );
                if speed == 0.0 {
                    // Without TemporalMemory's OneEuroFilter, raw +/-1.9px box jitter exceeds deadband_enter_px (1.5px).
                    let tolerance = if frame_ms == 83 { 8.0 } else { 6.5 };
                    assert!(p95 <= tolerance, "stationary error={p95:.1}px");
                    assert!(dwell_pct >= 85.0, "stationary dwell={dwell_pct:.1}%");
                } else {
                    let total_speed = (speed * speed + climb * climb).sqrt();
                    let lag_bound = total_speed * (delay + frame_ms) as f32 * 0.001 + 12.0;
                    assert!(straight <= lag_bound, "steady pursuit RMS={straight:.1}px > {lag_bound:.1}px");
                }
            }
        }
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn late_inference_with_intermittent_detections_still_moves() {
        use crate::makcu_out::SentCounts;
        use crate::{ControlFrames, ControlUpdate, SharedSnapshot};
        use std::time::{Duration, Instant};

        prepare_test_abcurves_lib();
        let model = CurveSession::load_model(CurveConfig::default().commitment_ms, None).unwrap();
        let mut planner = CurveSession::create_planner(&model, 7).unwrap();
        let mut curve = CurveSession::new(&mut planner, CurveConfig::default()).unwrap();
        let mut frames = ControlFrames::default();
        let mut x = 0;
        let start = Instant::now();
        let mut snapshot = None;
        for ms in 0..250 {
            let now = start + Duration::from_millis(210 + ms);
            if ms % 33 == 0 {
                snapshot = Some(SharedSnapshot {
                    frame_seq: ms / 33,
                    sampled_at: now - Duration::from_millis(210),
                    sent_at_sample: SentCounts::default(),
                    invalidate: false,
                    target: (ms % 66 == 0 && ms < 180).then(|| ObservationTarget {
                        error_px: Point::new(160.0 - x as f32 / 1.5, 0.0),
                        counts_per_px: Point::new(1.5, 1.5),
                        full_width: 2560,
                        velocity_px_s: Point::default(),
                        firing_drift_px_s: 0.0,
                    }),
                });
            }
            match frames.update(snapshot, now) {
                ControlUpdate::Observe(target, _, age) => curve.observe_frame(target, (0, 0), age.as_micros() as i64).unwrap(),
                ControlUpdate::Clear => curve.unavailable(),
                ControlUpdate::Keep => {}
            }
            let (dx, _) = curve.step_1ms().unwrap();
            x += dx;
            if ms == 131 {
                assert!(x > 40, "intermittent detections should have produced a flick, got {x} counts");
            }
            if ms >= 248 {
                assert_eq!(dx, 0, "a third consecutive miss clears pending movement");
            }
        }
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn delayed_frames_do_not_reapply_emitted_mouse_movement() {
        prepare_test_abcurves_lib();
        let model = CurveSession::load_model(CurveConfig::default().commitment_ms, None).unwrap();
        let target = Point::new(220.0, -95.0);
        let scale = Point::new(1.5, 2.0);
        let focal = focal_px_from_hfov(2560, 83.0);
        let aim = pixels_to_common_counts(target, 2560, 83.0);
        let expected = Point::new(
            (aim.x * COMMON_RADIANS_PER_COUNT * focal) as f32 * scale.x,
            -(aim.y * COMMON_RADIANS_PER_COUNT * focal) as f32 * scale.y,
        );
        let measure = |delay: usize, compensate: bool| {
            let mut planner = CurveSession::create_planner(&model, 7).unwrap();
            let mut session = CurveSession::new(
                &mut planner,
                CurveConfig::default(),
            )
            .unwrap();
            let mut history = vec![(0, 0); 901];
            let mut peak_x = 0;
            let mut first_move = None;
            for ms in 0..900 {
                let sent = history[ms];
                if ms >= delay && (ms - delay) % 25 == 0 {
                    let at_frame = history[ms - delay];
                    let yaw = (aim.x * COMMON_RADIANS_PER_COUNT) - f64::from(at_frame.0) / f64::from(scale.x) / focal;
                    let pitch = (aim.y * COMMON_RADIANS_PER_COUNT) + f64::from(at_frame.1) / f64::from(scale.y) / focal;
                    let x = yaw.tan();
                    let y = pitch.tan() * (1.0 + x * x).sqrt();
                    session.observe_frame(
                        ObservationTarget {
                            error_px: Point::new((x * focal) as f32, (-y * focal) as f32),
                            counts_per_px: scale,
                            full_width: 2560,
                            velocity_px_s: Point::default(),
                            firing_drift_px_s: 0.0,
                        },
                        if compensate { (sent.0 - at_frame.0, sent.1 - at_frame.1) } else { (0, 0) },
                        delay as i64 * 1000,
                    ).unwrap();
                }
                let (dx, dy) = session.step_1ms().unwrap();
                if (dx, dy) != (0, 0) {
                    first_move.get_or_insert(ms - delay);
                }
                history[ms + 1] = (sent.0 + dx, sent.1 + dy);
                peak_x = peak_x.max(history[ms + 1].0);
            }
            (history[900], peak_x, first_move.unwrap())
        };

        let (landed, peak, onset) = measure(70, true);
        let (_, stale_peak, _) = measure(70, false);
        eprintln!("70ms delay: landed={landed:?}, expected={expected:?}, peak={peak}, stale peak={stale_peak}, onset={onset}ms");
        assert!((landed.0 as f32 - expected.x).abs() <= 4.0);
        assert!((landed.1 as f32 - expected.y).abs() <= 4.0);
        assert!(peak < stale_peak);
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn abcurves_dll_plans_1ms_steps_for_target() {
        prepare_test_abcurves_lib();

        let model = CurveSession::load_model(16, None).expect("load 16ms model");
        let run = |frame_age_ms: i64| {
            let mut planner = CurveSession::create_planner(&model, 7).expect("create planner");
            let cfg = CurveConfig { commitment_ms: 16, ..CurveConfig::default() };
            let mut session = CurveSession::new(&mut planner, cfg).expect("controller");
            session.observe_frame(
                ObservationTarget {
                    error_px: Point::new(140.0, -30.0),
                    counts_per_px: Point::new(1.5, 1.5),
                    full_width: 2560,
                    velocity_px_s: Point::default(),
                    firing_drift_px_s: 0.0,
                },
                (0, 0),
                frame_age_ms * 1000,
            ).expect("submit observation");

            let mut total = (0, 0);
            let mut first_move_ms = None;
            for ms in 0..320 {
                let (dx, dy) = session.step_1ms().expect("step 1ms");
                if (dx, dy) != (0, 0) {
                    first_move_ms.get_or_insert(ms);
                }
                total.0 += dx;
                total.1 += dy;
            }
            assert!(total.0 > 20 && total.1 < 0, "unexpected motion totals {total:?}");
            first_move_ms.expect("the target should produce a report")
        };
        let fresh_onset = run(0);
        let delayed_onset = run(10);
        eprintln!("ABCurves onset after observation: fresh {fresh_onset}ms, 10ms-old frame {delayed_onset}ms");
        assert!(fresh_onset > 10 && fresh_onset < 31);
        assert!(delayed_onset < fresh_onset);
        assert_eq!(run(100), 0);
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn abcurves_dll_continuously_tracks_moving_target_at_30hz_frames() {
        prepare_test_abcurves_lib();

        let model = CurveSession::load_model(16, None).expect("load 16ms model");
        let mut planner = CurveSession::create_planner(&model, 11).expect("create planner");
        let mut session =
            CurveSession::new(&mut planner, CurveConfig::default()).expect("controller");

        let cpp = 1.5f32;
        let target_vel_px_s = 180.0f32; // Enemy moving rightward steadily
        let mut target_world_x_px = 60.0f32;
        let mut cursor_counts_x = 0i32;

        // Simulate 420 ms at 30 Hz frames (every 33 ms)
        for ms in 0..420 {
            if ms % 33 == 0 {
                let err_px = target_world_x_px - (cursor_counts_x as f32 / cpp);
                session
                    .observe(
                        ObservationTarget {
                            error_px: Point::new(err_px, 0.0),
                            counts_per_px: Point::new(cpp, cpp),
                            full_width: 2560,
                            velocity_px_s: Point::default(),
                            firing_drift_px_s: 0.0,
                        }, (0, 0),
                    )
                    .expect("submit moving target");
            }
            let (dx, _dy) = session.step_1ms().expect("step 1ms");
            cursor_counts_x += dx;
            target_world_x_px += target_vel_px_s * 0.001;
        }

        let final_cursor_px = cursor_counts_x as f32 / cpp;
        let remaining_err = (target_world_x_px - final_cursor_px).abs();
        let diag = session.ctrl.diagnostics().expect("diag");
        let rec = session.ctrl.recovery_diagnostics().expect("rec");
        eprintln!(
            "30Hz smooth pursuit @ 420ms | target={target_world_x_px:.1}px cursor={final_cursor_px:.1}px err={remaining_err:.1}px | accepted={} rejected={} stale={} dup={} ooo={} err={} rec_err={}",
            diag.accepted_observations,
            diag.rejected_observations,
            diag.stale_observations,
            diag.duplicate_observations,
            diag.out_of_order_observations,
            diag.segment_generation_errors,
            rec.recoverable_observation_errors,
        );
        assert!(
            remaining_err < 25.0,
            "should track moving target smoothly instead of stalling behind, err={remaining_err:.1}px"
        );
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn abcurves_dll_flicks_across_full_640_circle_humanlike() {
        prepare_test_abcurves_lib();

        let model = CurveSession::load_model(CurveConfig::default().commitment_ms, None).expect("load 16ms model");
        let mut planner = CurveSession::create_planner(&model, 19).expect("create planner");
        let mut session =
            CurveSession::new(&mut planner, CurveConfig::default()).expect("controller");

        let cpp = 1.5f32;
        let err_x = 260.0f32;
        let err_y = -110.0f32; // Diagonal near outer edge of 640x640 circle (~282px radius)
        let mut total_x = 0i32;
        let mut total_y = 0i32;
        let mut max_step = 0i32;
        let mut reports = Vec::with_capacity(450);

        for ms in 0..450 {
            if ms % 33 == 0 {
                let rem_x = err_x - (total_x as f32 / cpp);
                let rem_y = err_y - (total_y as f32 / cpp);
                session
                    .observe(
                        ObservationTarget {
                            error_px: Point::new(rem_x, rem_y),
                            counts_per_px: Point::new(cpp, cpp),
                            full_width: 2560,
                            velocity_px_s: Point::default(),
                            firing_drift_px_s: 0.0,
                        }, (0, 0),
                    )
                    .expect("observe");
            }
            let (dx, dy) = session.step_1ms().expect("step 1ms");
            max_step = max_step.max(dx.abs()).max(dy.abs());
            total_x += dx;
            total_y += dy;
            reports.push((dx, dy));
        }
        let landed_x = total_x as f32 / cpp;
        let landed_y = total_y as f32 / cpp;
        eprintln!(
            "260px diagonal flick @ 450ms | target=({err_x:.1}, {err_y:.1}) landed=({landed_x:.1}, {landed_y:.1}) max_1ms_step={max_step}"
        );
        // Aggregate over 10ms to limit the effect of single-count HID quantization.
        let speeds = reports.chunks_exact(10).map(|window| {
            let (x, y) = window.iter().fold((0, 0), |(x, y), &(dx, dy)| (x + dx, y + dy));
            (x as f32).hypot(y as f32) / (cpp * 0.010)
        });
        let (peak_bin, peak_speed) = speeds.enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let path_px: f32 = reports.iter()
            .map(|&(dx, dy)| (dx as f32).hypot(dy as f32) / cpp)
            .sum();
        eprintln!(
            "Flick kinematics: peak 10ms speed {peak_speed:.0}px/s at {}ms, path length {:.2}× endpoint displacement",
            peak_bin * 10 + 5, path_px / landed_x.hypot(landed_y),
        );
        assert!((landed_x - err_x).abs() < 15.0);
        assert!((landed_y - err_y).abs() < 15.0);
        // Ensures no single-tick instantaneous teleport snap (>15 counts/ms would look inhuman for 282px flick)
        assert!(max_step < 25, "inhuman single-ms spike: {max_step}");
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn aim_trajectory_reference_replay() {
        use std::io::{BufWriter, Write};

        prepare_test_abcurves_lib();
        let cfg = CurveConfig::default();
        let model = CurveSession::load_model(cfg.commitment_ms, None).unwrap();
        let mut output = std::env::var_os("PC2_REPLAY_TRAJECTORIES").map(|path| {
            let mut file = BufWriter::new(std::fs::File::create(path).unwrap());
            writeln!(file, "seed,target_x_px,target_y_px,time_ms,x_counts,y_counts").unwrap();
            file
        });
        let focal = focal_px_from_hfov(2560, cfg.seed_hfov_deg);
        let counts_per_px = 1.5f32;
        let rad_per_count = 1.0 / (focal * f64::from(counts_per_px));
        let mut endpoint_errors = Vec::new();
        for seed in [7, 11, 19, 23, 29] {
            for distance in [80.0, 160.0, 280.0] {
                for direction in 0..8 {
                    let angle = std::f32::consts::FRAC_PI_4 * direction as f32;
                    let target = Point::new(distance * angle.cos(), distance * angle.sin());
                    let aim = pixels_to_common_counts(target, 2560, cfg.seed_hfov_deg);
                    let mut planner = CurveSession::create_planner(&model, seed).unwrap();
                    let mut session = CurveSession::new(&mut planner, cfg.clone()).unwrap();
                    let mut sent = (0, 0);
                    let remaining = |(x, y)| {
                        let yaw = aim.x * COMMON_RADIANS_PER_COUNT - f64::from(x) * rad_per_count;
                        let pitch = aim.y * COMMON_RADIANS_PER_COUNT + f64::from(y) * rad_per_count;
                        let horizontal = yaw.tan();
                        Point::new(
                            (horizontal * focal) as f32,
                            (-pitch.tan() * (1.0 + horizontal * horizontal).sqrt() * focal) as f32,
                        )
                    };
                    for ms in 0..=900 {
                        if ms % 10 == 0 && let Some(file) = &mut output {
                            writeln!(file, "{seed},{},{},{ms},{},{}", target.x, target.y, sent.0, sent.1).unwrap();
                        }
                        if ms % 33 == 0 {
                            session.observe(ObservationTarget {
                                error_px: remaining(sent),
                                counts_per_px: Point::new(counts_per_px, counts_per_px),
                                full_width: 2560,
                                velocity_px_s: Point::default(),
                                firing_drift_px_s: 0.0,
                            }, (0, 0)).unwrap();
                        }
                        let (dx, dy) = session.step_1ms().unwrap();
                        sent.0 += dx;
                        sent.1 += dy;
                    }
                    let error = remaining(sent).dist(Point::default());
                    endpoint_errors.push(error);
                    if error >= 8.0 {
                        eprintln!("seed {seed}, target {target:?}, endpoint error {error:.2}px");
                    }
                }
            }
        }
        if let Some(file) = &mut output {
            file.flush().unwrap();
        }
        endpoint_errors.sort_by(f32::total_cmp);
        let p95 = endpoint_errors[(endpoint_errors.len() * 95).div_ceil(100) - 1];
        let worst = endpoint_errors.last().unwrap();
        eprintln!("Endpoint error across {} trials: p95 {p95:.2}px, max {worst:.2}px", endpoint_errors.len());
        assert!(p95 < 8.0 && *worst < 15.0);
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn abcurves_dll_idle_before_observe_returns_zero_without_advancing_clock() {
        prepare_test_abcurves_lib();

        let model = CurveSession::load_model(16, None).unwrap();
        let mut planner = CurveSession::create_planner(&model, 23).unwrap();
        let mut session = CurveSession::new(&mut planner, CurveConfig::default()).unwrap();

        for _ in 0..50 {
            assert_eq!(session.step_1ms().unwrap(), (0, 0));
        }
        assert_eq!(session.tick_us, 0, "idle step_1ms before observe must keep ABCurves clock at 0");

        session
            .observe(
                ObservationTarget {
                    error_px: Point::new(120.0, 40.0),
                    counts_per_px: Point::new(1.5, 1.5),
                    full_width: 2560,
                    velocity_px_s: Point::default(),
                    firing_drift_px_s: 0.0,
                }, (0, 0),
            )
            .unwrap();
        let mut moved = false;
        for ms in 0..280 {
            if ms % 33 == 0 && ms > 0 {
                let _ = session.observe(
                    ObservationTarget {
                        error_px: Point::new(120.0, 40.0),
                        counts_per_px: Point::new(1.5, 1.5),
                        full_width: 2560,
                        velocity_px_s: Point::default(),
                        firing_drift_px_s: 0.0,
                    }, (0, 0),
                );
            }
            let (dx, dy) = session.step_1ms().unwrap();
            if dx != 0 || dy != 0 {
                moved = true;
                break;
            }
        }
        assert!(moved, "trajectory should engage cleanly once target becomes visible");
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn noisy_live_jitter_replay() {
        prepare_test_abcurves_lib();
        let cfg = CurveConfig::default();
        let model = CurveSession::load_model(cfg.commitment_ms, None).unwrap();
        let cpp = [1.15f32, 1.15];
        for (label, start, vel) in [
            ("flick+settle", Point::new(42.0, -14.0), Point::default()),
            ("near+settle", Point::new(5.0, -3.0), Point::default()),
            ("strafe", Point::new(28.0, -6.0), Point::new(110.0, 25.0)),
        ] {
            let mut planner = CurveSession::create_planner(&model, 17).unwrap();
            let mut session = CurveSession::new(&mut planner, cfg.clone()).unwrap();
            let mut hist = vec![(0i32, 0i32); 1500];
            let mut pos = (0i32, 0i32);
            let mut errs = Vec::new();
            let mut sign_flips = 0usize;
            let mut prev_sign_x = 0i32;
            let mut prev_dx = 0i32;
            let mut max_ddx = 0i32;
            let mut first_dwell = None;
            let delay = 18usize;
            for ms in 0..1500usize {
                hist[ms] = pos;
                let tx = start.x + vel.x * (ms as f32 * 0.001);
                let ty = start.y + vel.y * (ms as f32 * 0.001);
                if ms >= delay && (ms - delay) % 33 == 0 {
                    let cap_ms = ms - delay;
                    let cpos = hist[cap_ms];
                    let n = [0.0f32, 2.3, -1.8, 1.1, -2.4, 1.7, -1.2][cap_ms / 33 % 7];
                    let err_px = Point::new(
                        (start.x + vel.x * (cap_ms as f32 * 0.001)) - cpos.0 as f32 / cpp[0] + n,
                        (start.y + vel.y * (cap_ms as f32 * 0.001)) - cpos.1 as f32 / cpp[1] - n * 0.75,
                    );
                    session.observe_frame(
                        ObservationTarget {
                            error_px: err_px,
                            counts_per_px: Point::new(cpp[0], cpp[1]),
                            full_width: 2560,
                            velocity_px_s: Point::default(),
                            firing_drift_px_s: 0.0,
                        },
                        (pos.0 - cpos.0, pos.1 - cpos.1),
                        delay as i64 * 1000,
                    ).unwrap();
                }
                let (dx, dy) = session.step_1ms().unwrap();
                pos.0 += dx;
                pos.1 += dy;
                let e = Point::new(tx, ty).dist(Point::new(pos.0 as f32 / cpp[0], pos.1 as f32 / cpp[1]));
                if e <= 4.0 {
                    first_dwell.get_or_insert(ms);
                }
                if ms >= 500 {
                    errs.push(e);
                    let sx = dx.signum();
                    if sx != 0 && prev_sign_x != 0 && sx != prev_sign_x {
                        sign_flips += 1;
                    }
                    if sx != 0 {
                        prev_sign_x = sx;
                    }
                    max_ddx = max_ddx.max((dx - prev_dx).abs());
                }
                prev_dx = dx;
            }
            let rms = (errs.iter().map(|v| v * v).sum::<f32>() / errs.len() as f32).sqrt();
            errs.sort_by(f32::total_cmp);
            let p95 = errs[errs.len() * 95 / 100];
            let max = *errs.last().unwrap();
            eprintln!(
                "LIVE[{label}]: first={first_dwell:?}ms rms={rms:.2}px p95={p95:.2}px max={max:.2}px flips/s={:.1} max_ddx={max_ddx}",
                sign_flips as f32
            );
            assert!(
                sign_flips <= 3,
                "LIVE[{label}] excessive direction reversals ({sign_flips}/s)"
            );
            if vel.x == 0.0 && vel.y == 0.0 {
                assert!(
                    p95 <= 4.5,
                    "LIVE[{label}] settled p95 error too large ({p95:.2}px)"
                );
            } else {
                assert!(rms <= 8.5, "LIVE[{label}] strafe rms too large ({rms:.2}px)");
            }
        }
    }
}
