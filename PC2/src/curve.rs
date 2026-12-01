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
const SETTLE_RADIUS_PX: f64 = 10.0;
const SETTLE_COUNTS_PER_REPORT: i32 = 4;

/// Target payload fed from vision thread to `CurveSession`.
#[derive(Clone, Copy, Debug)]
pub struct ObservationTarget {
    pub error_px: Point,
    pub counts_per_px: Point,
    pub full_width: u16,
}

/// Stateful per-session trajectory generator backed purely by `abcurves.dll` (`Planner` + `SegmentController`).
pub struct CurveSession<'a> {
    ctrl: SegmentController<'a>,
    cfg: CurveConfig,
    samples: VecDeque<Sample>,
    tick_us: i64,
    last_receipt_us: i64,
    #[cfg(test)]
    last_capture_us: i64,
    had_target: bool,
    playback_phase: f64,
    settle_counts: Option<(i32, i32)>,
    rem_x: f64,
    rem_y: f64,
    last_dev_scale: Point,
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
    push_base(&mut dirs, Path::new(env!("CARGO_MANIFEST_DIR")));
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

    /// Binds a `SegmentController` to `planner` with `Latest` observation ordering.
    pub fn new(planner: &'a mut Planner, cfg: CurveConfig) -> Result<Self, String> {
        let opts = SegmentOptions {
            ordering: ObservationOrdering::Latest,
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
            last_receipt_us: 0,
            #[cfg(test)]
            last_capture_us: 0,
            had_target: false,
            playback_phase: 0.0,
            settle_counts: None,
            rem_x: 0.0,
            rem_y: 0.0,
            last_dev_scale: Point::new(1.15, 1.15),
            last_full_width: 2560,
        })
    }

    /// Resets session timestamps and pending observations cleanly on gate release.
    pub fn reset(&mut self) {
        let _ = self.ctrl.clear_pending_observations();
        let _ = self.ctrl.reset_segment_session();
        self.samples.clear();
        self.tick_us = 0;
        self.last_receipt_us = 0;
        #[cfg(test)]
        {
            self.last_capture_us = 0;
        }
        self.had_target = false;
        self.playback_phase = 0.0;
        self.settle_counts = None;
        self.rem_x = 0.0;
        self.rem_y = 0.0;
    }

    /// Projects the observed target from the frame's camera position to the end of
    /// the currently committed segment, where the next native observation is resolved.
    pub fn observe(
        &mut self,
        target: ObservationTarget,
        sent_since_frame: (i32, i32),
    ) -> Result<(), String> {
        if target.full_width >= 320 {
            self.last_full_width = target.full_width;
        }
        self.last_dev_scale = target.counts_per_px;
        let common_to_px = COMMON_RADIANS_PER_COUNT
            * focal_px_from_hfov(self.last_full_width, self.cfg.seed_hfov_deg);
        let mut error =
            pixels_to_common_counts(target.error_px, self.last_full_width, self.cfg.seed_hfov_deg);
        error.x -= f64::from(sent_since_frame.0) / (common_to_px * f64::from(target.counts_per_px.x));
        error.y += f64::from(sent_since_frame.1) / (common_to_px * f64::from(target.counts_per_px.y));

        // Finish small residuals directly. The native trajectory can settle several pixels away.
        let settle_radius = SETTLE_RADIUS_PX / common_to_px;
        if error.x * error.x + error.y * error.y <= settle_radius * settle_radius {
            if self.had_target {
                self.reset();
            }
            self.settle_counts = Some((
                (error.x * common_to_px * f64::from(target.counts_per_px.x)).round() as i32,
                (-error.y * common_to_px * f64::from(target.counts_per_px.y)).round() as i32,
            ));
            return Ok(());
        }
        self.settle_counts = None;

        let origin_us = self
            .ctrl
            .state()
            .map_err(|e| format!("state: {e}"))?
            .relative_origin_latest_us;
        for sample in &self.samples {
            error.x -= sample.displacement.x;
            error.y -= sample.displacement.y;
        }

        // Multiple frames received during the same commitment share one origin.
        // Replace the pending observation so the newest frame wins.
        if self.had_target && origin_us == self.last_receipt_us {
            self.ctrl
                .clear_pending_observations()
                .map_err(|e| format!("clear pending: {e}"))?;
        }
        self.ctrl
            .relative(error, origin_us, origin_us)
            .map_err(|e| format!("relative({error:?}): {e}"))?;
        self.had_target = true;
        self.last_receipt_us = origin_us;
        #[cfg(test)]
        {
            self.last_capture_us = origin_us;
        }
        Ok(())
    }

    /// Consumes the next 1 ms ABCurves trajectory sample and converts it into calibrated integer
    /// MAKCU mouse counts `(dx, dy)` (Y-down), preserving sub-count fractional remainders.
    pub fn step_1ms(&mut self) -> Result<(i32, i32), String> {
        if let Some((x, y)) = &mut self.settle_counts {
            let dx = (*x).clamp(-SETTLE_COUNTS_PER_REPORT, SETTLE_COUNTS_PER_REPORT);
            let dy = (*y).clamp(-SETTLE_COUNTS_PER_REPORT, SETTLE_COUNTS_PER_REPORT);
            *x -= dx;
            *y -= dy;
            return Ok((dx, dy));
        }
        if !self.had_target {
            return Ok((0, 0));
        }
        self.playback_phase += self.cfg.playback_speed;
        let steps = self.playback_phase.trunc() as usize;
        self.playback_phase -= steps as f64;
        let common_to_px = COMMON_RADIANS_PER_COUNT
            * focal_px_from_hfov(self.last_full_width, self.cfg.seed_hfov_deg);
        for _ in 0..steps {
            if self.samples.is_empty() {
                let seg = self
                    .ctrl
                    .next_segment()
                    .map_err(|e| format!("next_segment: {e}"))?;
                self.samples.extend(seg.samples().iter().copied());
            }
            let Some(sample) = self.samples.pop_front() else {
                break;
            };
            self.tick_us = sample.timestamp_us.max(self.tick_us);
            self.rem_x += sample.displacement.x * common_to_px * f64::from(self.last_dev_scale.x);
            // ABCurves Y is positive up, while mouse Y is positive down.
            self.rem_y -= sample.displacement.y * common_to_px * f64::from(self.last_dev_scale.y);
        }

        let ix = (self.rem_x.trunc() as i32).clamp(-512, 512);
        let iy = (self.rem_y.trunc() as i32).clamp(-512, 512);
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
            let dll = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("abcurves.dll");
            assert!(dll.exists(), "missing {}", dll.display());
            unsafe { std::env::set_var("ABCURVES_LIBRARY", &dll) };
        }
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn late_inference_with_intermittent_detections_still_moves() {
        use crate::makcu_out::SentCounts;
        use crate::{ControlFrames, ControlUpdate, SharedSnapshot};
        use std::time::{Duration, Instant};

        prepare_test_abcurves_lib();
        let model = CurveSession::load_model(16, None).unwrap();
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
                    received_at: now - Duration::from_millis(210),
                    sent_at_receive: SentCounts::default(),
                    target: (ms % 66 == 0 && ms < 180).then(|| ObservationTarget {
                        error_px: Point::new(160.0 - x as f32 / 1.5, 0.0),
                        counts_per_px: Point::new(1.5, 1.5),
                        full_width: 2560,
                    }),
                });
            }
            match frames.update(snapshot, now) {
                ControlUpdate::Observe(target, _) => curve.observe(target, (0, 0)).unwrap(),
                ControlUpdate::Clear => curve.reset(),
                ControlUpdate::Keep => {}
            }
            let (dx, _) = curve.step_1ms().unwrap();
            x += dx;
            if ms == 131 {
                assert!(x > 40, "intermittent detections should have produced a flick, got {x} counts");
            }
            if ms >= 231 {
                assert_eq!(dx, 0, "a third consecutive miss clears pending movement");
            }
        }
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn delayed_frames_do_not_reapply_emitted_mouse_movement() {
        prepare_test_abcurves_lib();
        let model = CurveSession::load_model(16, None).unwrap();
        let target = Point::new(220.0, -95.0);
        let scale = Point::new(1.5, 2.0);
        let focal = focal_px_from_hfov(2560, 83.0);
        let aim = pixels_to_common_counts(target, 2560, 83.0);
        let expected = Point::new(
            (aim.x * COMMON_RADIANS_PER_COUNT * focal) as f32 * scale.x,
            -(aim.y * COMMON_RADIANS_PER_COUNT * focal) as f32 * scale.y,
        );
        let measure = |delay: usize, speed: f64, compensate: bool| {
            let mut planner = CurveSession::create_planner(&model, 7).unwrap();
            let mut session = CurveSession::new(
                &mut planner,
                CurveConfig { playback_speed: speed, ..CurveConfig::default() },
            )
            .unwrap();
            let mut history = vec![(0, 0); 601];
            let mut peak_x = 0;
            let mut first_move = None;
            for ms in 0..600 {
                let sent = history[ms];
                if ms >= delay && (ms - delay) % 25 == 0 {
                    let at_frame = history[ms - delay];
                    let yaw = (aim.x * COMMON_RADIANS_PER_COUNT) - f64::from(at_frame.0) / f64::from(scale.x) / focal;
                    let pitch = (aim.y * COMMON_RADIANS_PER_COUNT) + f64::from(at_frame.1) / f64::from(scale.y) / focal;
                    let x = yaw.tan();
                    let y = pitch.tan() * (1.0 + x * x).sqrt();
                    session.observe(
                        ObservationTarget {
                            error_px: Point::new((x * focal) as f32, (-y * focal) as f32),
                            counts_per_px: scale,
                            full_width: 2560,
                        },
                        if compensate { (sent.0 - at_frame.0, sent.1 - at_frame.1) } else { (0, 0) },
                    ).unwrap();
                }
                let (dx, dy) = session.step_1ms().unwrap();
                if (dx, dy) != (0, 0) {
                    first_move.get_or_insert(ms - delay);
                }
                history[ms + 1] = (sent.0 + dx, sent.1 + dy);
                peak_x = peak_x.max(history[ms + 1].0);
            }
            (history[600], peak_x, first_move.unwrap())
        };

        let (landed, peak, onset) = measure(70, 1.20, true);
        let (_, stale_peak, _) = measure(70, 1.20, false);
        let (_, _, native_onset) = measure(70, 1.0, true);
        eprintln!("70ms delay: landed={landed:?}, expected={expected:?}, peak={peak}, stale peak={stale_peak}, onset={onset}ms vs {native_onset}ms");
        assert!((landed.0 as f32 - expected.x).abs() <= 1.0);
        assert!((landed.1 as f32 - expected.y).abs() <= 1.0);
        assert!(peak < stale_peak);
        assert!(onset + 8 <= native_onset);
    }

    #[test]
    #[ignore = "loads bundled abcurves library"]
    fn abcurves_dll_plans_1ms_steps_for_target() {
        prepare_test_abcurves_lib();

        let model = CurveSession::load_model(16, None).expect("load 16ms model");
        let mut planner = CurveSession::create_planner(&model, 7).expect("create planner");
        let mut session =
            CurveSession::new(&mut planner, CurveConfig::default()).expect("controller");

        session
            .observe(
                ObservationTarget {
                    error_px: Point::new(140.0, -30.0),
                    counts_per_px: Point::new(1.5, 1.5),
                    full_width: 2560,
                }, (0, 0),
            )
            .expect("submit observation");

        let mut total_x = 0i32;
        let mut total_y = 0i32;
        let mut first_move_ms = None;
        for ms in 0..320 {
            let (dx, dy) = session.step_1ms().expect("step 1ms");
            if first_move_ms.is_none() && (dx != 0 || dy != 0) {
                first_move_ms = Some(ms);
            }
            total_x += dx;
            total_y += dy;
        }
        eprintln!(
            "ABCurves onset at {:?}ms | 320ms totals: dx={total_x}, dy={total_y}",
            first_move_ms
        );
        assert!(total_x > 20, "expected rightward ABCurves motion, got {total_x}");
        assert!(total_y < 0, "expected upward (negative screen Y) motion, got {total_y}");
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

        let model = CurveSession::load_model(16, None).expect("load 16ms model");
        let mut planner = CurveSession::create_planner(&model, 19).expect("create planner");
        let mut session =
            CurveSession::new(&mut planner, CurveConfig::default()).expect("controller");

        let cpp = 1.5f32;
        let err_x = 260.0f32;
        let err_y = -110.0f32; // Diagonal near outer edge of 640x640 circle (~282px radius)
        let mut total_x = 0i32;
        let mut total_y = 0i32;
        let mut max_step = 0i32;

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
                        }, (0, 0),
                    )
                    .expect("observe");
            }
            let (dx, dy) = session.step_1ms().expect("step 1ms");
            max_step = max_step.max(dx.abs()).max(dy.abs());
            total_x += dx;
            total_y += dy;
        }
        let landed_x = total_x as f32 / cpp;
        let landed_y = total_y as f32 / cpp;
        eprintln!(
            "260px diagonal flick @ 450ms | target=({err_x:.1}, {err_y:.1}) landed=({landed_x:.1}, {landed_y:.1}) max_1ms_step={max_step}"
        );
        assert!((landed_x - err_x).abs() < 15.0);
        assert!((landed_y - err_y).abs() < 15.0);
        // Ensures no single-tick instantaneous teleport snap (>15 counts/ms would look inhuman for 282px flick)
        assert!(max_step < 25, "inhuman single-ms spike: {max_step}");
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
    #[ignore = "probes 8ms vs 16ms speed and latency reference_position in abcurves.dll"]
    fn abcurves_latency_and_speed_probe() {
        prepare_test_abcurves_lib();

        for &commit_ms in &[8u32, 16u32] {
            let model = CurveSession::load_model(commit_ms, None).unwrap();
            let mut planner = CurveSession::create_planner(&model, 7).unwrap();
            let mut session = CurveSession::new(&mut planner, CurveConfig {
                commitment_ms: commit_ms,
                ..CurveConfig::default()
            })
            .unwrap();

            let st0 = session.ctrl.state().unwrap();
            session
                .observe(
                    ObservationTarget {
                        error_px: Point::new(220.0, -50.0),
                        counts_per_px: Point::new(1.5, 1.5),
                        full_width: 2560,
                    }, (0, 0),
                )
                .unwrap();
            let mut onset = None;
            let mut t90 = None;
            let mut tx = 0i32;
            let mut ty = 0i32;
            for ms in 0..350 {
                let (dx, dy) = session.step_1ms().unwrap();
                tx += dx;
                ty += dy;
                if onset.is_none() && (dx != 0 || dy != 0) {
                    onset = Some(ms);
                }
                if t90.is_none() && tx >= (220.0 * 1.5 * 0.9) as i32 {
                    t90 = Some(ms);
                }
                if ms == 1 || ms == 50 || ms == 100 || ms == 140 || ms == 200 {
                    let st = session.ctrl.state().unwrap();
                    let dg = session.ctrl.diagnostics().unwrap();
                    eprintln!(
                        "  commit={commit_ms}ms ms={ms}: tick={} q={} earliest={} latest={} ref=({:.2},{:.2}) res=({:.2},{:.2}) tx={tx}",
                        session.tick_us,
                        session.samples.len(),
                        st.relative_origin_earliest_us,
                        st.relative_origin_latest_us,
                        dg.reference_position.x,
                        dg.reference_position.y,
                        dg.resolved_target.x,
                        dg.resolved_target.y,
                    );
                }
            }
            eprintln!(
                "commit={commit_ms}ms init=({},{}) | onset={:?}ms t90%={:?}ms | final=({tx},{ty}) target=(330,-75)",
                st0.relative_origin_earliest_us, st0.relative_origin_latest_us, onset, t90
            );
        }

        // Closed-loop benchmark across 8ms vs 16ms commitment and 0/60/120ms detector latency.
        for &commit_ms in &[8u32, 16u32] {
            for &latency in &[0usize, 60usize, 120usize] {
                for &(use_latest, sub_pending, label) in &[
                    (false, false, "tick+sent"),
                    (true, true, "latest+sent+q"),
                ] {
                    let model = CurveSession::load_model(commit_ms, None).unwrap();
                    let mut planner = CurveSession::create_planner(&model, 19).unwrap();
                    let mut session = CurveSession::new(
                        &mut planner,
                        CurveConfig {
                            commitment_ms: commit_ms,
                            ..CurveConfig::default()
                        },
                    )
                    .unwrap();

                    let cpp = 1.5f32;
                    let target_world_px = 200.0f32;
                    let mut world_cursor_px = 0.0f32;
                    let mut history_px = [0.0f32; 700];
                    let mut cum_counts = [0i32; 700];
                    let mut max_overshoot = 0.0f32;
                    let mut t50 = None;
                    let mut t90 = None;
                    for ms in 0..550usize {
                        history_px[ms] = world_cursor_px;
                        if ms >= latency && (ms - latency) % 33 == 0 {
                            let cap_ms = ms - latency;
                            let raw_err = target_world_px - history_px[cap_ms];
                            let sent_since_cap = cum_counts[ms] - cum_counts[cap_ms];
                            let pending_px: f64 = if sub_pending {
                                session
                                    .samples
                                    .iter()
                                    .map(|s| {
                                        s.displacement.x
                                            * COMMON_RADIANS_PER_COUNT
                                            * focal_px_from_hfov(2560, 83.0)
                                    })
                                    .sum()
                            } else {
                                0.0
                            };
                            let err = raw_err - (sent_since_cap as f32 / cpp) - pending_px as f32;
                            let st = session.ctrl.state().unwrap();
                            let rec = if use_latest {
                                st.relative_origin_latest_us
                            } else {
                                session
                                    .tick_us
                                    .clamp(st.relative_origin_earliest_us, st.relative_origin_latest_us)
                            };
                            let rec = rec
                                .max(session.last_receipt_us + 1)
                                .min(st.relative_origin_latest_us);
                            let cap = (session.last_capture_us + 1).min(rec);
                            let ang = pixels_to_common_counts(Point::new(err, 0.0), 2560, 83.0);
                            if session.ctrl.relative(ang, cap, rec).is_ok() {
                                session.had_target = true;
                                session.last_receipt_us = rec;
                                session.last_capture_us = cap;
                            }
                        }
                        let (dx, _) = session.step_1ms().unwrap();
                        let prev = cum_counts[ms];
                        if ms + 1 < cum_counts.len() {
                            cum_counts[ms + 1] = prev + dx;
                        }
                        world_cursor_px += dx as f32 / cpp;
                        if t50.is_none() && world_cursor_px >= target_world_px * 0.5 {
                            t50 = Some(ms.saturating_sub(latency));
                        }
                        if t90.is_none() && world_cursor_px >= target_world_px * 0.9 {
                            t90 = Some(ms.saturating_sub(latency));
                        }
                        max_overshoot = max_overshoot.max(world_cursor_px - target_world_px);
                    }
                    eprintln!(
                        "commit={commit_ms:2}ms lat={latency:3}ms {label:13} -> t50={t50:?} t90={t90:?} final={world_cursor_px:.1} over={max_overshoot:.1}"
                    );
                }
            }
        }
    }
}
