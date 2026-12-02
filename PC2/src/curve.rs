//! ABCurves ContinuousPlanner integration with inter-frame smooth tracking & 1 kHz stepping.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use abcurves_native::{
    COMMON_RADIANS_PER_COUNT, Model, ObservationOrdering, Planner, PlannerOptions, Sample,
    SegmentController, SegmentOptions, Vec2,
};

use crate::config::CurveConfig;
use crate::memory::AimOutput;
use crate::types::Point;

const PI_F64: f64 = std::f64::consts::PI;
const STATIONARY_SPEED_PX_S: f32 = 45.0;
const MAX_PREDICTION_MS: f32 = 220.0;
const MAX_STARTUP_SILENT_SAMPLES: usize = 80;
// Reserve 5ms under the 50ms replay budget for planning and control scheduling.
const ACQUISITION_BUDGET_MS: usize = 45;

/// Target payload fed from vision thread to `CurveSession`.
#[derive(Clone, Copy, Debug)]
pub struct ObservationTarget {
    pub error_px: Point,
    pub counts_per_px: Point,
    pub full_width: u16,
    pub velocity_px_s: Point,
    pub firing_drift_px_s: f32,
}

impl From<AimOutput> for ObservationTarget {
    fn from(aim: AimOutput) -> Self {
        Self {
            error_px: aim.error_px,
            counts_per_px: aim.counts_per_px,
            full_width: aim.full_width,
            velocity_px_s: aim.vel_px_s,
            firing_drift_px_s: aim.firing_drift_px_s,
        }
    }
}

/// Stateful per-session trajectory generator backed purely by `abcurves.dll` (`Planner` + `SegmentController`).
pub struct CurveSession<'a> {
    ctrl: SegmentController<'a>,
    cfg: CurveConfig,
    samples: VecDeque<Sample>,
    tick_us: i64,
    skipped_time_us: i64,
    startup_credit_ticks: usize,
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
            tick_us: 0,
            skipped_time_us: 0,
            startup_credit_ticks: 0,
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
        self.tick_us = 0;
        self.skipped_time_us = 0;
        self.startup_credit_ticks = 0;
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
        let capture_timestamp_us = self.tick_us - self.skipped_time_us - frame_age_us;
        // Sparse observations must lead across a longer gap between replans.
        let low_rate_allowance_ms = self.previous_capture_us.replace(capture_timestamp_us)
            .map_or(0.0, |previous| {
                ((capture_timestamp_us - previous) as f32 * 0.001 - 35.0).clamp(0.0, 65.0)
            });
        let velocity = target.velocity_px_s;
        let speed_sq = velocity.x * velocity.x + velocity.y * velocity.y;
        let capture_us = (self.tick_us - frame_age_us).max(0);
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
            self.last_observation = None;
            self.emitted_motion = false;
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

        if stationary && firing_drift.abs() < 1.0 && radius_px < 16.0 {
            let limit = 6.0 / common_to_px;
            self.static_bias.x = (0.88 * self.static_bias.x + 0.24 * error.x).clamp(-limit, limit);
            self.static_bias.y = (0.88 * self.static_bias.y + 0.24 * error.y).clamp(-limit, limit);
        } else {
            self.static_bias = Vec2::default();
        }
        error.x += self.static_bias.x;
        error.y += self.static_bias.y;

        // Keep the initial surge responsive. With fresh feedback, plan only
        // part of the remaining stationary approach before the next correction.
        if self.emitted_motion
            && stationary
            && frame_age_us < 30_000
            && firing_drift.abs() < 1.0
            && radius_px >= 16.0
        {
            error.x *= 0.65;
            error.y *= 0.65;
        }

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

    /// Emits at most one nonzero report per tick. Preserve some native onset
    /// timing on fresh frames and shorten the silence as the frame gets older.
    pub fn step_1ms(&mut self) -> Result<(i32, i32), String> {
        if !self.started || self.on_target {
            return Ok((0, 0));
        }
        let mut report = self.step_sample()?;
        let startup_credit_ticks = std::mem::take(&mut self.startup_credit_ticks);
        for _ in 0..startup_credit_ticks {
            if report != (0, 0) {
                break;
            }
            let previous_tick_us = self.tick_us;
            report = self.step_sample()?;
            self.skipped_time_us += self.tick_us - previous_tick_us;
        }
        self.emitted_motion |= report != (0, 0);
        Ok(report)
    }

    fn step_sample(&mut self) -> Result<(i32, i32), String> {
        if self.samples.is_empty() {
            let seg = self
                .ctrl
                .next_segment()
                .map_err(|e| format!("next_segment: {e}"))?;
            self.segment_gain = self.device_gain;
            self.samples.extend(seg.samples().iter().copied());
        }
        let Some(sample) = self.samples.pop_front() else {
            return Ok((0, 0));
        };
        self.tick_us = sample.timestamp_us;
        self.rem_x += sample.displacement.x * self.segment_gain.x;
        self.rem_y -= sample.displacement.y * self.segment_gain.y;

        let ix = (self.rem_x.round() as i32).clamp(-512, 512);
        let iy = (self.rem_y.round() as i32).clamp(-512, 512);
        self.rem_x -= ix as f64;
        self.rem_y -= iy as f64;
        Ok((ix, iy))
    }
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
        use crate::classify::{BodyCandidate, FrameDetections};
        use crate::config::{DetectionConfig, MemoryConfig};
        use crate::memory::TemporalMemory;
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
        let model = CurveSession::load_model(cfg.commitment_ms, None).unwrap();
        for seed in [7, 19, 23] {
            for (delay, frame_ms, speed, climb) in [
                (35, 33, 0.0, 0.0),
                (85, 33, 0.0, 0.0),
                (120, 83, 0.0, 0.0),
                (55, 33, 35.0, 0.0),
                (55, 33, 160.0, 0.0),
                (55, 33, 125.0, 60.0),
                (25, 33, 260.0, 0.0),
                (55, 33, 260.0, 0.0),
                (90, 33, 260.0, 0.0),
                (90, 16, 260.0, 0.0),
                (120, 83, 125.0, 60.0),
            ] {
                let mut planner = CurveSession::create_planner(&model, seed).unwrap();
                let mut curve = CurveSession::new(&mut planner, cfg.clone()).unwrap();
                let mut memory = TemporalMemory::new(
                    736,
                    MemoryConfig { fixed_counts_per_px: Some(scale), ..MemoryConfig::default() },
                    DetectionConfig::default(),
                );
                let target = |ms: usize| {
                    let cycle_ms = (ms % 1200) as f32;
                    let travel_ms = if cycle_ms <= 600.0 { cycle_ms } else { 1200.0 - cycle_ms };
                    Point::new(120.0 - travel_ms * speed * 0.001, -30.0 + travel_ms * climb * 0.001)
                };
                let (mut x, mut y) = (0, 0);
                let mut history = vec![(0, 0); 2000];
                let mut last_frame_counts = (0, 0);
                let mut errors = Vec::new();
                let mut worst_stationary_report = 0;
                let mut straight_errors = Vec::new();
                let mut first_dwell = None;
                let mut on_target_ms = 0;
                let mut pending_reversal = None;
                let mut on_target_streak = 0;
                let mut reversal_recovery_ms = [None; 2];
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
                            x: 368.0 + world.x - at_capture.0 as f32 / scale[0] + n - TARGET_RADIUS_PX,
                            y: 368.0 + world.y - at_capture.1 as f32 / scale[1] - n * 0.65 - TARGET_RADIUS_PX,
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
                        let between_frames = (at_capture.0 - last_frame_counts.0, at_capture.1 - last_frame_counts.1);
                        last_frame_counts = at_capture;
                        let aim = memory.update(&[], 736, capture_ms as u64 * 1000 + 1, 2560, 1440, between_frames, false, &frame).unwrap();
                        curve.observe_frame(
                            ObservationTarget {
                                error_px: aim.error_px,
                                counts_per_px: aim.counts_per_px,
                                full_width: aim.full_width,
                                velocity_px_s: aim.vel_px_s,
                                firing_drift_px_s: aim.firing_drift_px_s,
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
                    on_target_streak = if on_target { on_target_streak + 1 } else { 0 };
                    if on_target_streak == 20 {
                        first_dwell.get_or_insert(ms + 1 - on_target_streak);
                    }
                    if speed > 0.0 && matches!(ms, 600 | 1200) {
                        pending_reversal = Some((ms, false));
                        on_target_streak = 0;
                    }
                    if let Some((turn, left_target)) = &mut pending_reversal {
                        *left_target |= !on_target;
                        if *left_target && on_target_streak == 20 {
                            reversal_recovery_ms[*turn / 600 - 1] = Some(ms + 1 - on_target_streak - *turn);
                            pending_reversal = None;
                        }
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
                     first 20ms dwell={first_dwell:?}ms recoveries={reversal_recovery_ms:?}ms"
                );
                if speed == 0.0 {
                    let tolerance = if frame_ms == 83 { TARGET_RADIUS_PX } else { 2.5 };
                    assert!(p95 <= tolerance, "stationary error={p95:.1}px");
                    if frame_ms != 83 {
                        assert_eq!(worst_stationary_report, 0);
                    }
                    assert!(dwell_pct >= 99.0);
                } else if frame_ms == 33 && (speed < 260.0 || delay == 90) {
                    assert!(straight <= 8.0, "steady pursuit RMS={straight:.1}px");
                    assert!(p95 <= if delay > 60 { 54.0 } else { 28.0 });
                } else if frame_ms == 83 {
                    assert!(first_dwell.is_some(), "delayed pursuit never acquired the target");
                    assert!(straight <= 14.5, "delayed steady pursuit RMS={straight:.1}px");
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
        let delayed_onset = run(20);
        eprintln!("ABCurves onset after observation: fresh {fresh_onset}ms, 20ms-old frame {delayed_onset}ms");
        assert!(fresh_onset > 20);
        assert_eq!(delayed_onset, fresh_onset - 20);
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

}
