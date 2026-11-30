//! ABCurves ContinuousPlanner integration with inter-frame smooth tracking & 1 kHz stepping.

use std::collections::VecDeque;
use std::time::Instant;

use abcurves_native::{
    COMMON_RADIANS_PER_COUNT, Model, ObservationOrdering, Planner, PlannerOptions, Sample,
    SegmentController, SegmentOptions, Vec2,
};

use crate::config::CurveConfig;
use crate::types::Point;

const PI_F64: f64 = std::f64::consts::PI;
const STATIONARY_SPEED_PX_S: f32 = 18.0;

/// Target payload fed from vision thread to `CurveSession`.
#[derive(Clone, Copy, Debug)]
pub struct ObservationTarget {
    pub error_px: Point,
    pub vel_px_s: Point,
    pub counts_per_px: Point,
    pub full_width: u16,
}

#[derive(Clone, Copy, Debug)]
struct InterpState {
    base_err_px: Point,
    vel_px_s: Point,
    counts_per_px: Point,
    full_width: u16,
    base_at: Instant,
    sent_since_base: Point,
}

/// Stateful per-session trajectory generator backed by `abcurves.dll`.
pub struct CurveSession<'a> {
    ctrl: SegmentController<'a>,
    cfg: CurveConfig,
    samples: VecDeque<Sample>,
    tick_us: i64,
    last_receipt_us: i64,
    last_capture_us: i64,
    on_target: bool,
    had_target: bool,
    miss_streak: u32,
    rem_x: f64,
    rem_y: f64,
    last_dev_scale: Point,
    last_full_width: u16,
    interp: Option<InterpState>,
}

impl<'a> CurveSession<'a> {
    /// Loads the embedded ABCurves model (`8`, `16`, or `32` ms).
    pub fn load_model(commitment_ms: u32) -> Result<Model, String> {
        Model::embedded(commitment_ms)
            .map_err(|e| format!("ABCurves Model::embedded({commitment_ms}): {e}"))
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
            last_capture_us: 0,
            on_target: false,
            had_target: false,
            miss_streak: 0,
            rem_x: 0.0,
            rem_y: 0.0,
            last_dev_scale: Point::new(1.15, 1.15),
            last_full_width: 2560,
            interp: None,
        })
    }

    /// Resets session timestamps, virtual origin, and interpolation state on gate release.
    pub fn reset(&mut self) {
        let _ = self.ctrl.clear_pending_observations();
        let _ = self.ctrl.reset_segment_session();
        self.samples.clear();
        self.tick_us = 0;
        self.last_receipt_us = 0;
        self.last_capture_us = 0;
        self.on_target = false;
        self.had_target = false;
        self.miss_streak = 0;
        self.rem_x = 0.0;
        self.rem_y = 0.0;
        self.interp = None;
    }

    /// Submits a fresh visual target observation (or explicit loss if `target` is `None`).
    pub fn observe(
        &mut self,
        target: Option<ObservationTarget>,
        obs_age_us: i64,
    ) -> Result<(), String> {
        match target {
            None => {
                self.miss_streak = self.miss_streak.saturating_add(1);
                self.interp = None;
                if self.had_target && self.miss_streak >= 3 {
                    let (capture_us, receipt_us) = self.aligned_timestamps(obs_age_us)?;
                    self.ctrl
                        .unavailable(capture_us, receipt_us, false)
                        .map_err(|e| format!("unavailable: {e}"))?;
                    self.had_target = false;
                    self.on_target = false;
                    self.last_receipt_us = receipt_us;
                    self.last_capture_us = capture_us;
                }
                Ok(())
            }
            Some(tgt) => {
                self.miss_streak = 0;
                self.interp = Some(InterpState {
                    base_err_px: tgt.error_px,
                    vel_px_s: tgt.vel_px_s,
                    counts_per_px: tgt.counts_per_px,
                    full_width: tgt.full_width,
                    base_at: Instant::now(),
                    sent_since_base: Point::default(),
                });
                self.submit_target(tgt, obs_age_us)
            }
        }
    }

    /// Consumes the next 1 ms trajectory sample and converts it into calibrated integer
    /// MAKCU mouse counts `(dx, dy)` (Y-down), preserving fractional remainders.
    /// Between 30 Hz detection frames, predicts continuous moving-target progression before each segment.
    pub fn step_1ms(&mut self) -> Result<(i32, i32), String> {
        if self.samples.is_empty() {
            if !self.had_target && self.interp.is_none() {
                return Ok((0, 0));
            }
            if let Some(st) = self.interp {
                let speed = (st.vel_px_s.x * st.vel_px_s.x + st.vel_px_s.y * st.vel_px_s.y).sqrt();
                let dt_s = st.base_at.elapsed().as_secs_f32();
                if dt_s > 0.055 {
                    self.interp = None;
                } else if speed >= STATIONARY_SPEED_PX_S && dt_s >= 0.008 {
                    // Feed smooth inter-frame prediction while waiting up to ~55ms for next GPU frame.
                    let moved_px_x = st.sent_since_base.x / st.counts_per_px.x.max(0.15);
                    let moved_px_y = st.sent_since_base.y / st.counts_per_px.y.max(0.15);
                    let pred_err = Point::new(
                        st.base_err_px.x + st.vel_px_s.x * dt_s - moved_px_x,
                        st.base_err_px.y + st.vel_px_s.y * dt_s - moved_px_y,
                    );
                    let _ = self.submit_target(
                        ObservationTarget {
                            error_px: pred_err,
                            vel_px_s: st.vel_px_s,
                            counts_per_px: st.counts_per_px,
                            full_width: st.full_width,
                        },
                        0,
                    );
                }
            }

            let seg = self
                .ctrl
                .next_segment()
                .map_err(|e| format!("next_segment: {e}"))?;
            self.samples.extend(seg.samples().iter().copied());
            if self.samples.is_empty() {
                return Ok((0, 0));
            }
        }

        let Some(sample) = self.samples.pop_front() else {
            return Ok((0, 0));
        };
        self.tick_us = sample.timestamp_us.max(self.tick_us);

        let focal_px = focal_px_from_hfov(self.last_full_width, self.cfg.seed_hfov_deg);
        let rad_x = sample.displacement.x * COMMON_RADIANS_PER_COUNT;
        let rad_y = sample.displacement.y * COMMON_RADIANS_PER_COUNT;

        // ABCurves Y is positive-UP; mouse/screen Y is positive-DOWN.
        let fx = rad_x * focal_px * self.last_dev_scale.x as f64;
        let fy = -rad_y * focal_px * self.last_dev_scale.y as f64;

        self.rem_x += fx;
        self.rem_y += fy;

        let ix = self.rem_x.trunc() as i32;
        let iy = self.rem_y.trunc() as i32;
        self.rem_x -= ix as f64;
        self.rem_y -= iy as f64;

        let dx = ix.clamp(-512, 512);
        let dy = iy.clamp(-512, 512);
        if let Some(st) = &mut self.interp {
            st.sent_since_base.x += dx as f32;
            st.sent_since_base.y += dy as f32;
        }
        Ok((dx, dy))
    }

    fn aligned_timestamps(&mut self, obs_age_us: i64) -> Result<(i64, i64), String> {
        let state = self.ctrl.state().map_err(|e| format!("state: {e}"))?;
        let earliest = state.relative_origin_earliest_us;
        let latest = state.relative_origin_latest_us.max(earliest);
        let receipt_us = self
            .tick_us
            .clamp(earliest, latest)
            .max(self.last_receipt_us)
            .min(latest);
        let safe_age = obs_age_us.clamp(0, 200_000);
        let mut capture_us = (receipt_us - safe_age).max(0);
        if capture_us < self.last_capture_us {
            capture_us = self.last_capture_us.min(receipt_us);
        }
        Ok((capture_us, receipt_us))
    }

    fn submit_target(&mut self, tgt: ObservationTarget, obs_age_us: i64) -> Result<(), String> {
        let (capture_us, receipt_us) = self.aligned_timestamps(obs_age_us)?;
        self.last_dev_scale = tgt.counts_per_px;
        if tgt.full_width >= 320 {
            self.last_full_width = tgt.full_width;
        }

        let dist_px = (tgt.error_px.x * tgt.error_px.x + tgt.error_px.y * tgt.error_px.y).sqrt();
        let speed = (tgt.vel_px_s.x * tgt.vel_px_s.x + tgt.vel_px_s.y * tgt.vel_px_s.y).sqrt();

        // Only engage deadband when target is nearly stationary so moving targets track smoothly.
        if speed >= STATIONARY_SPEED_PX_S {
            self.on_target = false;
        } else if self.on_target {
            if dist_px > self.cfg.deadband_exit_px {
                self.on_target = false;
            }
        } else if dist_px < self.cfg.deadband_enter_px {
            self.on_target = true;
        }

        let submitted_err = if self.on_target {
            Point::default()
        } else {
            tgt.error_px
        };

        let angular_counts =
            pixels_to_common_counts(submitted_err, self.last_full_width, self.cfg.seed_hfov_deg);

        self.ctrl
            .relative(angular_counts, capture_us, receipt_us)
            .map_err(|e| format!("relative({:?}): {e}", angular_counts))?;
        self.had_target = true;
        self.last_receipt_us = receipt_us;
        self.last_capture_us = capture_us;
        Ok(())
    }
}

#[inline]
fn focal_px_from_hfov(full_width: u16, hfov_deg: f32) -> f64 {
    let w = if full_width >= 320 { full_width as f64 } else { 2560.0 };
    let half = (hfov_deg as f64 * PI_F64 / 180.0) * 0.5;
    w / (2.0 * half.tan().max(0.1))
}

fn pixels_to_common_counts(error_px: Point, full_width: u16, hfov_deg: f32) -> Vec2 {
    let focal = focal_px_from_hfov(full_width, hfov_deg);
    let angle_x = (error_px.x as f64 / focal).atan();
    let angle_y = (-(error_px.y as f64) / focal).atan();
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

    #[test]
    #[ignore = "loads bundled abcurves.dll"]
    fn abcurves_dll_plans_1ms_steps_for_target() {
        let dll = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("abcurves.dll");
        assert!(dll.exists(), "missing {}", dll.display());
        unsafe { std::env::set_var("ABCURVES_LIBRARY", &dll) };

        let model = CurveSession::load_model(16).expect("load 16ms embedded model");
        let mut planner = CurveSession::create_planner(&model, 7).expect("create planner");
        let mut session =
            CurveSession::new(&mut planner, CurveConfig::default()).expect("controller");

        session
            .observe(
                Some(ObservationTarget {
                    error_px: Point::new(140.0, -30.0),
                    vel_px_s: Point::default(),
                    counts_per_px: Point::new(1.5, 1.5),
                    full_width: 2560,
                }),
                0,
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
    #[ignore = "loads bundled abcurves.dll"]
    fn abcurves_dll_continuously_tracks_moving_target_at_30hz_frames() {
        let dll = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("abcurves.dll");
        assert!(dll.exists(), "missing {}", dll.display());
        unsafe { std::env::set_var("ABCURVES_LIBRARY", &dll) };

        let model = CurveSession::load_model(16).expect("load 16ms embedded model");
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
                        Some(ObservationTarget {
                            error_px: Point::new(err_px, 0.0),
                            vel_px_s: Point::new(target_vel_px_s, 0.0),
                            counts_per_px: Point::new(cpp, cpp),
                            full_width: 2560,
                        }),
                        0,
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
    #[ignore = "loads bundled abcurves.dll"]
    fn abcurves_dll_flicks_across_full_640_circle_humanlike() {
        let dll = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("abcurves.dll");
        assert!(dll.exists(), "missing {}", dll.display());
        unsafe { std::env::set_var("ABCURVES_LIBRARY", &dll) };

        let model = CurveSession::load_model(16).expect("load 16ms embedded model");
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
                        Some(ObservationTarget {
                            error_px: Point::new(rem_x, rem_y),
                            vel_px_s: Point::default(),
                            counts_per_px: Point::new(cpp, cpp),
                            full_width: 2560,
                        }),
                        0,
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
    #[ignore = "loads bundled abcurves.dll"]
    fn abcurves_dll_idle_before_observe_returns_zero_without_advancing_clock() {
        let dll = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("abcurves.dll");
        unsafe { std::env::set_var("ABCURVES_LIBRARY", &dll) };

        let model = CurveSession::load_model(16).unwrap();
        let mut planner = CurveSession::create_planner(&model, 23).unwrap();
        let mut session = CurveSession::new(&mut planner, CurveConfig::default()).unwrap();

        for _ in 0..50 {
            assert_eq!(session.step_1ms().unwrap(), (0, 0));
        }
        assert_eq!(session.tick_us, 0, "idle step_1ms before observe must keep ABCurves clock at 0");

        session
            .observe(
                Some(ObservationTarget {
                    error_px: Point::new(120.0, 40.0),
                    vel_px_s: Point::default(),
                    counts_per_px: Point::new(1.5, 1.5),
                    full_width: 2560,
                }),
                12_000,
            )
            .unwrap();
        let mut moved = false;
        for ms in 0..280 {
            if ms % 33 == 0 && ms > 0 {
                let _ = session.observe(
                    Some(ObservationTarget {
                        error_px: Point::new(120.0, 40.0),
                        vel_px_s: Point::default(),
                        counts_per_px: Point::new(1.5, 1.5),
                        full_width: 2560,
                    }),
                    12_000,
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
