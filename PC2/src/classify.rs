//! GPU-accelerated ONNX YOLO26 inference (DirectML on Windows; auto-selected OpenVINO GPU/CPU,
//! WebGPU/Vulkan, XNNPACK, or multi-threaded CPU on Linux) with optional FP16 GPU routing and
//! bilinear downscale, 5-class NMS, hysteresis thresholding, and body grouping.

#[cfg(not(windows))]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use half::f16;
use ort::environment::Environment;
#[cfg(windows)]
use ort::ep::directml::PerformancePreference;
#[cfg(not(windows))]
use ort::ep::webgpu::{BufferCacheMode, DawnBackendType, ValidationMode};
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::value::{TensorElementType, TensorRef};

use crate::config::{ConditioningConfig, DetectionConfig, TargetingConfig};
use crate::grade::{AxisSample, GradeWorkspace, build_axis_lut, prepare_nchw};
use crate::types::{Point, Rect};

pub const HEAD: usize = 0;
pub const TORSO: usize = 1;
pub const LEGS: usize = 2;
pub const KILL: usize = 3;
pub const DEAD: usize = 4;
pub const TOTAL_CLASSES: usize = 5;

const MAX_DETECTIONS: usize = 300;
const VISION_BUDGET_US: u64 = 28_000;
const CPU_SPIN_US: &str = "50";
const CPU_CORE_RESERVE_MARGIN_US: u64 = 1_500;
#[cfg(not(windows))]
const CPU_INT8_REQUIRED_PERCENT: u64 = 90;
const NMS_IOU_THRESHOLD: f32 = 0.70;

/// Raw class detection kept after NMS.
#[derive(Clone, Copy, Debug)]
pub struct PartDet {
    pub kind: usize,
    pub box_: Rect,
    pub score: f32,
}

/// Grouped living target figure built from `head`, `torso`, and up to 2 `legs` detections.
#[derive(Clone, Copy, Debug)]
pub struct BodyCandidate {
    pub bounds: Rect,
    pub head: Option<Rect>,
    pub torso: Option<Rect>,
    pub legs_count: u8,
    pub legs: [Rect; 2],
    pub score: f32,
}

/// All parsed detections for a single frame after grouping body parts.
#[derive(Clone, Debug, Default)]
pub struct FrameDetections {
    pub bodies: Vec<BodyCandidate>,
    pub kill_markers: Vec<Rect>,
    pub dead_bodies: Vec<Rect>,
}

/// Stateless per-frame target selected inside the configured circular FOV.
#[derive(Clone, Copy, Debug)]
pub struct TargetSelection {
    pub error_px: Point,
    pub head: Option<Rect>,
}

fn closest_leg(body: &BodyCandidate, reference: Point) -> Option<Rect> {
    match body.legs_count {
        0 => None,
        1 => Some(body.legs[0]),
        _ => {
            let d0 = body.legs[0].center().dist(reference);
            let d1 = body.legs[1].center().dist(reference);
            Some(if d0 <= d1 { body.legs[0] } else { body.legs[1] })
        }
    }
}

/// Selects the closest living body inside `target_cfg.max_acquire_px` without multi-frame memory.
pub fn select_target(
    side: u32,
    target_cfg: &TargetingConfig,
    det_cfg: &DetectionConfig,
    dets: &FrameDetections,
) -> Option<TargetSelection> {
    let centre = Point::new(side as f32 * 0.5, side as f32 * 0.5);
    let mut best: Option<(bool, f32, TargetSelection)> = None;

    for body in &dets.bodies {
        if dets.dead_bodies.iter().any(|&d| body.bounds.iou(d) >= 0.35) {
            continue;
        }
        let legs_only = body.head.is_none() && body.torso.is_none() && body.legs_count > 0;
        let aim_pt = body
            .head
            .map(|r| r.center())
            .or_else(|| body.torso.map(|r| r.center()))
            .or_else(|| closest_leg(body, centre).map(|r| r.center()))
            .unwrap_or_else(|| {
                Point::new(
                    body.bounds.x + body.bounds.w * 0.5,
                    body.bounds.y + body.bounds.h * det_cfg.torso_frac,
                )
            });
        let dist = aim_pt.dist(centre);
        if dist > target_cfg.max_acquire_px {
            continue;
        }
        let cost = dist - body.score * 8.0;
        let better = best.is_none_or(|(best_legs_only, best_cost, _)| {
            (!legs_only && best_legs_only) || (legs_only == best_legs_only && cost < best_cost)
        });
        if better {
            best = Some((
                legs_only,
                cost,
                TargetSelection {
                    error_px: Point::new(aim_pt.x - centre.x, aim_pt.y - centre.y),
                    head: body.head,
                },
            ));
        }
    }

    best.map(|(_, _, sel)| sel)
}

/// Dynamic hysteresis confidence gate (`base_conf` idle -> `relaxed_conf` while tracking).
#[derive(Clone, Copy, Debug)]
pub struct ThresholdGate {
    base: f32,
    relaxed: f32,
    window: u32,
    remaining: u32,
}

impl ThresholdGate {
    pub fn new(base: f32, relaxed: f32, window: u32) -> Self {
        Self {
            base,
            relaxed,
            window,
            remaining: 0,
        }
    }

    #[inline]
    pub fn current(&self) -> f32 {
        if self.remaining > 0 {
            self.relaxed
        } else {
            self.base
        }
    }

    pub fn note(&mut self, found_body: bool) {
        if found_body {
            self.remaining = self.window;
        } else {
            self.remaining = self.remaining.saturating_sub(1);
        }
    }
}

fn fp16_model_candidate(model_path: &Path) -> Option<PathBuf> {
    let stem = model_path.file_stem()?.to_str()?;
    if stem.ends_with("_fp16") || stem.ends_with("_fp16_f16") {
        return None;
    }
    let ext = model_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("onnx");
    let cand = model_path.with_file_name(format!("{stem}_fp16.{ext}"));
    cand.is_file().then_some(cand)
}

fn f16_io_model_candidate(model_path: &Path) -> Option<PathBuf> {
    let stem = model_path.file_stem()?.to_str()?;
    if stem.ends_with("_f16") {
        return None;
    }
    let ext = model_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("onnx");
    let f16_stem = if stem.ends_with("_fp16") {
        format!("{stem}_f16")
    } else {
        format!("{stem}_fp16_f16")
    };
    let cand = model_path.with_file_name(format!("{f16_stem}.{ext}"));
    cand.is_file().then_some(cand)
}

fn gpu_candidate_models(model_path: &Path) -> Vec<(PathBuf, &'static str)> {
    let mut out = Vec::with_capacity(3);
    if let Some(f16_io) = f16_io_model_candidate(model_path) {
        out.push((f16_io, "FP16-IO"));
    }
    if let Some(fp16) = fp16_model_candidate(model_path) {
        out.push((fp16, "FP16"));
    }
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let tag = if stem.ends_with("_f16") {
        "FP16-IO"
    } else if stem.ends_with("_fp16") {
        "FP16"
    } else {
        "FP32"
    };
    out.push((model_path.to_path_buf(), tag));
    out
}

fn inspect_model_io(session: &Session, fallback: usize) -> (usize, bool, bool) {
    let mut side = fallback;
    let mut in_f16 = false;
    if let Some(ort::value::ValueType::Tensor { ty, shape, .. }) =
        session.inputs().first().map(|o| o.dtype())
    {
        if *ty == TensorElementType::Float16 {
            in_f16 = true;
        }
        if shape.len() == 4 && shape[2] > 0 && shape[2] == shape[3] {
            side = shape[2] as usize;
        }
    }
    let out_f16 = matches!(
        session.outputs().first().map(|o| o.dtype()),
        Some(ort::value::ValueType::Tensor { ty: TensorElementType::Float16, .. })
    );
    (side, in_f16, out_f16)
}

enum InputStorage {
    F32 { buf: Vec<f32>, lut: [f32; 256] },
    F16 { buf: Vec<f16>, lut: [f16; 256] },
}

/// Reusable ONNX Runtime detector supporting native Float16 and Float32 model I/O, LUT
/// normalization, fused bilinear/graded preprocessing, and 5-class body grouping.
pub struct Detector {
    session: Session,
    backend: &'static str,
    probe_note: String,
    frame_side: usize,
    model_side: usize,
    output_is_f16: bool,
    x_lut: Vec<AxisSample>,
    y_lut: Vec<AxisSample>,
    input: InputStorage,
    parts: Vec<PartDet>,
    gate: ThresholdGate,
}

#[cfg(not(windows))]
fn resolve_ort_dylib() -> (std::path::PathBuf, bool) {
    let is_ov_path = |p: &Path| {
        p.to_string_lossy().contains("openvino")
            || p.parent()
                .is_some_and(|d| d.join("libopenvino_intel_gpu_plugin.so").is_file())
    };
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH").filter(|s| !s.is_empty()) {
        let pb = std::path::PathBuf::from(p);
        let ov = is_ov_path(&pb);
        return (pb, ov);
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("openvino/libonnxruntime.so.1.24.1"));
        candidates.push(dir.join("openvino/libonnxruntime.so"));
        candidates.push(dir.join("libonnxruntime.so"));
        candidates.push(dir.join("libonnxruntime.so.1.27.0"));
    }
    candidates.push(std::path::PathBuf::from("openvino/libonnxruntime.so.1.24.1"));
    candidates.push(std::path::PathBuf::from("openvino/libonnxruntime.so"));
    candidates.push(std::path::PathBuf::from("libonnxruntime.so"));
    candidates.push(std::path::PathBuf::from("vendor/onnxruntime/linux-x64/libonnxruntime.so"));
    #[cfg(test)]
    candidates.push(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../release/PC2-ubuntu/libonnxruntime.so"),
    );
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        let ov = is_ov_path(&found);
        return (found, ov);
    }
    (std::path::PathBuf::from("libonnxruntime.so"), false)
}

#[cfg(not(windows))]
fn ort_runtime_info() -> &'static (std::path::PathBuf, bool) {
    static INFO: OnceLock<(std::path::PathBuf, bool)> = OnceLock::new();
    INFO.get_or_init(resolve_ort_dylib)
}

#[cfg(not(windows))]
/// Excludes software Mesa `llvmpipe` Vulkan ICDs (`lvp_icd*.json`) when no explicit
/// `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` override is set so Dawn never stalls CPU via LLVM Vulkan.
/// Returns `true` if at least one non-software Vulkan ICD manifest appears present.
fn filter_software_vulkan_icds() -> bool {
    if std::env::var_os("VK_DRIVER_FILES").is_some()
        || std::env::var_os("VK_ICD_FILENAMES").is_some()
    {
        return true;
    }
    let mut hw_icds = Vec::new();
    for dir in [
        "/etc/vulkan/icd.d",
        "/usr/share/vulkan/icd.d",
        "/usr/local/share/vulkan/icd.d",
    ] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.contains("lvp_icd") {
                continue;
            }
            hw_icds.push(p.to_string_lossy().into_owned());
        }
    }
    if hw_icds.is_empty() {
        return false;
    }
    let joined = hw_icds.join(":");
    unsafe {
        std::env::set_var("VK_DRIVER_FILES", &joined);
        std::env::set_var("VK_ICD_FILENAMES", &joined);
    }
    true
}

fn ort_env() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    match ENV.get_or_init(|| {
        #[cfg(windows)]
        let builder = ort::init();
        #[cfg(not(windows))]
        let builder = {
            let _ = has_hardware_vulkan_icds();
            let (ref dylib, _) = *ort_runtime_info();
            ort::init_from(dylib).map_err(|e| format!("ort load_dynamic ({}): {e}", dylib.display()))?
        };
        builder.build().map_err(|e| format!("ort init: {e}"))
    }) {
        Ok(env) => Ok(env),
        Err(e) => Err(e.clone()),
    }
}

#[cfg(not(windows))]
fn check_dri_access() -> Option<&'static str> {
    let Ok(entries) = std::fs::read_dir("/dev/dri") else {
        return Some("dri:none");
    };
    let mut saw_render = false;
    for e in entries.flatten() {
        let name = e.file_name();
        if name.to_string_lossy().starts_with("renderD") {
            saw_render = true;
            if let Err(err) = std::fs::File::open(e.path()) {
                if err.kind() == std::io::ErrorKind::PermissionDenied {
                    return Some("dri:denied(usermod render,video)");
                }
            } else {
                return None;
            }
        }
    }
    if saw_render {
        Some("dri:unreadable")
    } else {
        Some("dri:no_render_node")
    }
}

#[cfg(not(windows))]
fn has_hardware_vulkan_icds() -> bool {
    static HAS_HW: OnceLock<bool> = OnceLock::new();
    *HAS_HW.get_or_init(filter_software_vulkan_icds)
}

fn build_base_session(env: &Environment, infer_threads: usize) -> Result<SessionBuilder, String> {
    Session::builder(env)
        .map_err(|e| format!("Session::builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("opt level: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| format!("sequential execution mode: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("inter threads: {e}"))?
        .with_intra_threads(infer_threads)
        .map_err(|e| format!("intra threads: {e}"))?
        .with_intra_op_spinning(false)
        .map_err(|e| format!("intra op spinning: {e}"))?
        .with_flush_to_zero()
        .map_err(|e| format!("flush to zero: {e}"))
}

fn cpu_infer_threads(cfg: &DetectionConfig) -> usize {
    std::thread::available_parallelism()
        .map_or(cfg.infer_threads, |n| {
            let cores = n.get();
            if cores <= 4 { cores } else { (cores - 1).clamp(4, 6) }
        })
        .max(cfg.infer_threads)
}

fn make_detector(
    session: Session,
    backend: &'static str,
    probe_note: String,
    frame_side: usize,
    cfg: &DetectionConfig,
) -> Detector {
    let (model_side, input_is_f16, output_is_f16) = inspect_model_io(&session, frame_side);
    let (x_lut, y_lut) = if frame_side == model_side {
        (Vec::new(), Vec::new())
    } else {
        (
            build_axis_lut(frame_side, model_side),
            build_axis_lut(frame_side, model_side),
        )
    };
    let len = 3 * model_side * model_side;
    let input = if input_is_f16 {
        let mut lut = [f16::ZERO; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = f16::from_f32(i as f32 / 255.0);
        }
        InputStorage::F16 {
            buf: vec![f16::ZERO; len],
            lut,
        }
    } else {
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = i as f32 / 255.0;
        }
        InputStorage::F32 {
            buf: vec![0.0f32; len],
            lut,
        }
    };
    Detector {
        session,
        backend,
        probe_note,
        frame_side,
        model_side,
        output_is_f16,
        x_lut,
        y_lut,
        input,
        parts: Vec::with_capacity(128),
        gate: ThresholdGate::new(cfg.base_conf, cfg.relaxed_conf, cfg.relax_frames),
    }
}

fn warmup_and_measure_us(
    det: &mut Detector,
    warmup: &[u8],
    warmups: usize,
    cfg: &DetectionConfig,
    conditioning: &ConditioningConfig,
) -> Result<u64, String> {
    let side = det.frame_side;
    let mut workspace = GradeWorkspace::new(side);
    let mut run = || {
        det.prepare_conditioned(warmup, side, conditioning, &mut workspace)?;
        det.run_prepared()?;
        Ok::<(), String>(())
    };
    for _ in 0..warmups {
        run()?;
    }
    let mut samples = [0; 7];
    for elapsed_us in &mut samples {
        let t0 = Instant::now();
        run()?;
        *elapsed_us = t0.elapsed().as_micros().max(1) as u64;
    }
    samples.sort_unstable();
    det.gate = ThresholdGate::new(cfg.base_conf, cfg.relaxed_conf, cfg.relax_frames);
    Ok(samples[5])
}

fn build_builtin_cpu_session(
    env: &Environment,
    model_path: &Path,
    threads: usize,
    bounded_spin: bool,
) -> Result<Session, String> {
    let mut builder = build_base_session(env, threads)?;
    if bounded_spin {
        builder = builder.with_intra_op_spinning(true).map_err(|e| format!("{e}"))?
            .with_config_entry("session.intra_op.spin_duration_us", CPU_SPIN_US).map_err(|e| format!("{e}"))?
            .with_config_entry("session.intra_op.spin_backoff_max", "8").map_err(|e| format!("{e}"))?;
    }
    builder.commit_from_file(model_path).map_err(|e| format!("load {}: {e}", model_path.display()))
}

fn probe_builtin_cpu(
    env: &Environment,
    model_path: &Path,
    side: usize,
    cfg: &DetectionConfig,
    conditioning: &ConditioningConfig,
    warmup: &[u8],
) -> Result<(u64, Detector), String> {
    let full_threads = cpu_infer_threads(cfg);
    let backend = if model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem.ends_with("_cpu_int8"))
    {
        "CPU INT8"
    } else {
        "CPU"
    };
    let session = build_builtin_cpu_session(env, model_path, full_threads, false)?;
    let mut best = make_detector(session, backend, String::new(), side, cfg);
    let mut best_us = warmup_and_measure_us(&mut best, warmup, 2, cfg, conditioning)?;
    let mut best_label = format!("{backend}({full_threads}T)");
    let mut timings = vec![format!("{best_label} {:.1}ms", best_us as f64 / 1000.0)];
    let reserve_core = full_threads == 4 && cfg.infer_threads < full_threads;
    for threads in [full_threads, full_threads.saturating_sub(1)]
        .into_iter().take(1 + usize::from(reserve_core))
    {
        let label = format!("{backend}({threads}T spin{CPU_SPIN_US}us)");
        let result = build_builtin_cpu_session(env, model_path, threads, true).and_then(|session| {
            let mut detector = make_detector(session, backend, String::new(), side, cfg);
            let us = warmup_and_measure_us(&mut detector, warmup, 2, cfg, conditioning)?;
            Ok((us, detector))
        });
        match result {
            Ok((us, detector)) => {
                timings.push(format!("{label} {:.1}ms", us as f64 / 1000.0));
                if prefer_cpu_probe(us, best_us, threads < full_threads) {
                    best = detector;
                    best_us = us;
                    best_label = label;
                }
            }
            Err(err) => timings.push(format!("{label} failed: {err}")),
        }
    }
    best.probe_note = format!("{} | preferred {best_label}", timings.join(" | "));
    Ok((best_us, best))
}

fn prefer_cpu_probe(candidate_us: u64, best_us: u64, reserves_core: bool) -> bool {
    candidate_us < best_us
        || (reserves_core && candidate_us <= VISION_BUDGET_US && candidate_us <= best_us + CPU_CORE_RESERVE_MARGIN_US)
}

#[cfg(not(windows))]
fn ov_cache_path() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join("ov_cache")))
        .unwrap_or_else(|| std::path::PathBuf::from("ov_cache"))
        .to_string_lossy()
        .into_owned()
}

#[cfg(not(windows))]
fn short_probe_err(e: &str) -> &str {
    let line = e.lines().next().unwrap_or(e).trim();
    line.rsplit(": ").next().unwrap_or(line)
}

#[cfg(not(windows))]
fn build_ov_gpu_session(
    env: &Environment,
    gpu_model: &Path,
    cache: &str,
    tuned: bool,
) -> Result<Session, String> {
    let mut ov = ort::ep::OpenVINO::default()
        .with_device_type("GPU")
        .with_precision("FP16")
        .with_num_streams(1)
        .with_cache_dir(cache);
    if tuned {
        ov = ov.with_opencl_throttling(false);
    }
    let gpu_ep = ov.build().error_on_failure();
    let mut sb = Session::builder(env)
        .map_err(|e| format!("Session::builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Disable)
        .map_err(|e| format!("opt disable: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| format!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("{e}"))?
        .with_intra_threads(1)
        .map_err(|e| format!("{e}"))?;
    if tuned {
        let ov_lat_cfg =
            r#"{"GPU":{"PERFORMANCE_HINT":"LATENCY","GPU_ENABLE_LOOP_UNROLLING":"YES","GPU_QUEUE_THROTTLE":"LOW"}}"#;
        sb = sb
            .with_config_entry("ep.openvinoexecutionprovider.load_config", ov_lat_cfg)
            .map_err(|e| format!("{e}"))?;
    }
    sb.with_execution_providers([gpu_ep])
        .map_err(|e| format!("{e}"))?
        .commit_from_file(gpu_model)
        .map_err(|e| format!("{e}"))
}

#[cfg(not(windows))]
fn build_ov_cpu_session(env: &Environment, model_path: &Path, threads: usize) -> Result<Session, String> {
    let ep = ort::ep::OpenVINO::default()
        .with_device_type("CPU")
        .with_num_threads(threads)
        .with_num_streams(1)
        .build()
        .error_on_failure();
    build_base_session(env, 1)?
        .with_optimization_level(GraphOptimizationLevel::Disable)
        .map_err(|e| format!("{e}"))?
        .with_execution_providers([ep])
        .map_err(|e| format!("{e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("{e}"))
}

#[cfg(not(windows))]
fn open_best_linux_detector(
    env: &Environment,
    model_path: &Path,
    side: usize,
    cfg: &DetectionConfig,
    conditioning: &ConditioningConfig,
) -> Result<(u64, Detector), String> {
    let (_, using_ov) = *ort_runtime_info();
    let hw_vulkan = !using_ov && has_hardware_vulkan_icds();
    let cpu_threads = cpu_infer_threads(cfg);
    let warmup = vec![0u8; 3 * side * side];
    let cpu_int8_model = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|stem| !stem.ends_with("_cpu_int8") && !stem.ends_with("_fp16") && !stem.ends_with("_f16"))
        .map(|stem| {
            let ext = model_path.extension().and_then(|s| s.to_str()).unwrap_or("onnx");
            model_path.with_file_name(format!("{stem}_cpu_int8.{ext}"))
        })
        .filter(|path| path.is_file());
    let mut notes = Vec::new();
    if let Some(dri_note) = check_dri_access() {
        notes.push(dri_note.to_owned());
    }

    let mut best: Option<(u64, Detector)> = None;
    let mut consider = |us: u64, det: Detector| {
        if best.as_ref().is_none_or(|(best_us, _)| us < *best_us) {
            best = Some((us, det));
        }
    };

    if using_ov {
        let cache = ov_cache_path();
        let _ = std::fs::create_dir_all(&cache);
        let gpu_models = gpu_candidate_models(model_path);
        for (gpu_model, prec_tag) in &gpu_models {
            let sess_res = build_ov_gpu_session(env, gpu_model, &cache, true)
                .or_else(|_| build_ov_gpu_session(env, gpu_model, &cache, false));
            match sess_res {
                Ok(session) => {
                    let mut det = make_detector(session, "OpenVINO GPU", String::new(), side, cfg);
                    match warmup_and_measure_us(&mut det, &warmup, 2, cfg, conditioning) {
                        Ok(us) => {
                            notes.push(format!("OV-GPU({prec_tag}) {:.1}ms", us as f64 / 1000.0));
                            let summary = notes.join(" | ");
                            det.probe_note = summary.clone();
                            if us <= VISION_BUDGET_US {
                                return Ok((us, det));
                            }
                            consider(us, det);
                        }
                        Err(e) => notes.push(format!("OV-GPU({prec_tag}) run:{}", short_probe_err(&e))),
                    }
                }
                Err(e) => notes.push(format!("OV-GPU({prec_tag}) init:{}", short_probe_err(&e))),
            }
        }

        if let Ok(session) = build_ov_cpu_session(env, model_path, cpu_threads) {
            let mut det = make_detector(session, "OpenVINO CPU", String::new(), side, cfg);
            if let Ok(us) = warmup_and_measure_us(&mut det, &warmup, 2, cfg, conditioning) {
                notes.push(format!("OV-CPU FP32({cpu_threads}T) {:.1}ms", us as f64 / 1000.0));
                let model_side = det.model_side;
                consider(us, det);
                if let Some(optimized) = &cpu_int8_model {
                    let probe = (|| {
                        let session = build_ov_cpu_session(env, optimized, cpu_threads)?;
                        let mut det = make_detector(session, "OpenVINO CPU INT8", String::new(), side, cfg);
                        if det.model_side != model_side {
                            return Err(format!("expected {model_side}px input, got {}px", det.model_side));
                        }
                        let time = warmup_and_measure_us(&mut det, &warmup, 2, cfg, conditioning)?;
                        Ok::<_, String>((time, det))
                    })();
                    match probe {
                        Ok((time, det)) => {
                            notes.push(format!("OV-CPU INT8({cpu_threads}T) {:.1}ms", time as f64 / 1000.0));
                            if time * 100 <= us * CPU_INT8_REQUIRED_PERCENT {
                                consider(time, det);
                            }
                        }
                        Err(error) => notes.push(format!("OV-CPU INT8: {}", short_probe_err(&error))),
                    }
                }
            }
        }
    } else if hw_vulkan {
        let gpu_models = gpu_candidate_models(model_path);
        for (gpu_model, prec_tag) in &gpu_models {
            let ep = ort::ep::WebGPU::default()
                .with_dawn_backend_type(DawnBackendType::Vulkan)
                .with_validation_mode(ValidationMode::Disabled)
                .with_storage_buffer_cache_mode(BufferCacheMode::Bucket)
                .with_default_buffer_cache_mode(BufferCacheMode::Bucket)
                .build()
                .error_on_failure();
            match build_base_session(env, cfg.infer_threads)
                .and_then(|b| b.with_execution_providers([ep]).map_err(|e| format!("{e}")))
                .and_then(|mut b| b.commit_from_file(gpu_model).map_err(|e| format!("{e}")))
            {
                Ok(session) => {
                    let mut det =
                        make_detector(session, "WebGPU/Vulkan", String::new(), side, cfg);
                    match warmup_and_measure_us(&mut det, &warmup, 2, cfg, conditioning) {
                        Ok(us) => {
                            notes.push(format!("WGPU({prec_tag}) {:.1}ms", us as f64 / 1000.0));
                            if us <= VISION_BUDGET_US {
                                det.probe_note = notes.join(" | ");
                                return Ok((us, det));
                            }
                            consider(us, det);
                        }
                        Err(e) => notes.push(format!("WGPU({prec_tag}) run:{}", short_probe_err(&e))),
                    }
                }
                Err(e) => notes.push(format!("WGPU({prec_tag}) init:{}", short_probe_err(&e))),
            }
        }
    } else {
        notes.push("vulkan:none".to_owned());
    }

    if let Some(nz) = NonZeroUsize::new(cpu_threads) {
        let xnn_ep = ort::ep::XNNPACK::default()
            .with_intra_op_num_threads(nz)
            .build()
            .error_on_failure();
        if let Ok(b) = Session::builder(env)
            && let Ok(b) = b.with_optimization_level(GraphOptimizationLevel::Level3)
            && let Ok(b) = b.with_parallel_execution(false)
            && let Ok(b) = b.with_intra_op_spinning(false)
            && let Ok(b) = b.with_intra_threads(1)
            && let Ok(mut b) = b.with_execution_providers([xnn_ep])
            && let Ok(session) = b.commit_from_file(model_path)
        {
            let mut det = make_detector(session, "XNNPACK", String::new(), side, cfg);
            if let Ok(us) = warmup_and_measure_us(&mut det, &warmup, 2, cfg, conditioning) {
                notes.push(format!("XNN({cpu_threads}T) {:.1}ms", us as f64 / 1000.0));
                consider(us, det);
            }
        }
    }

    let (cpu_us, cpu_det) = probe_builtin_cpu(env, model_path, side, cfg, conditioning, &warmup)?;
    let cpu_side = cpu_det.model_side();
    notes.push(cpu_det.probe_note().to_owned());
    consider(cpu_us, cpu_det);
    if !using_ov && let Some(optimized) = &cpu_int8_model {
        match probe_builtin_cpu(env, optimized, side, cfg, conditioning, &warmup) {
            Ok((time, detector)) if detector.model_side() == cpu_side => {
                notes.push(detector.probe_note().to_owned());
                if time * 100 <= cpu_us * CPU_INT8_REQUIRED_PERCENT {
                    consider(time, detector);
                }
            }
            Ok((_, detector)) => notes.push(format!(
                "CPU INT8: expected {cpu_side}px input, got {}px", detector.model_side()
            )),
            Err(error) => notes.push(format!("CPU INT8: {}", short_probe_err(&error))),
        }
    }

    let (win_us, mut win_det) =
        best.ok_or_else(|| format!("load {}: no usable EP", model_path.display()))?;
    if !using_ov && win_us >= 50_000 {
        notes.push("Intel iGPU? run ./setup_intel_gpu.sh".to_owned());
    }
    notes.push(format!("selected {}", win_det.backend_name()));
    win_det.probe_note = notes.join(" | ");
    Ok((win_us, win_det))
}

impl Detector {
    /// Benchmarks backends at the configured detector's input size.
    pub fn open(
        model_path: &Path,
        side: usize,
        cfg: &DetectionConfig,
        conditioning: &ConditioningConfig,
    ) -> Result<Self, String> {
        if !model_path.is_file() {
            return Err(format!("ONNX model not found: {}", model_path.display()));
        }
        let env = ort_env()?;
        let (us, mut detector) = Self::open_profile(env, model_path, side, cfg, conditioning)?;
        let budget_note = if us > VISION_BUDGET_US { " | over 28ms vision budget" } else { "" };
        detector.probe_note = format!(
            "{} | {}px {:.1}ms{}",
            detector.probe_note, detector.model_side, us as f64 / 1000.0, budget_note
        );
        Ok(detector)
    }

    fn open_profile(
        env: &Environment,
        model_path: &Path,
        side: usize,
        cfg: &DetectionConfig,
        conditioning: &ConditioningConfig,
    ) -> Result<(u64, Self), String> {

        #[cfg(not(windows))]
        {
            open_best_linux_detector(env, model_path, side, cfg, conditioning)
        }

        #[cfg(windows)]
        {
            let warmup = vec![0u8; 3 * side * side];
            let mut chosen: Option<(u64, Detector)> = None;
            let mut last_err = String::new();
            for (gpu_model, prec_tag) in gpu_candidate_models(model_path) {
                let ep = ort::ep::DirectML::default()
                    .with_performance_preference(PerformancePreference::HighPerformance)
                    .build()
                    .error_on_failure();
                match build_base_session(env, cfg.infer_threads)
                    .and_then(|b| b.with_execution_providers([ep]).map_err(|e| format!("{e}")))
                    .and_then(|mut b| b.commit_from_file(&gpu_model).map_err(|e| format!("{e}")))
                {
                    Ok(s) => {
                        let note = format!("DirectML HighPerformance ({prec_tag})");
                        let mut det = make_detector(s, "DirectML", note, side, cfg);
                        match warmup_and_measure_us(&mut det, &warmup, 2, cfg, conditioning) {
                            Ok(us) if us <= VISION_BUDGET_US => return Ok((us, det)),
                            Ok(us) => {
                                if chosen.as_ref().is_none_or(|(best_us, _)| us < *best_us) {
                                    chosen = Some((us, det));
                                }
                            }
                            Err(e) => last_err = e,
                        }
                    }
                    Err(e) => last_err = e,
                }
            }
            let cpu = probe_builtin_cpu(env, model_path, side, cfg, conditioning, &warmup);
            match (chosen, cpu) {
                (Some(gpu), Ok(cpu)) if cpu.0 < gpu.0 => Ok(cpu),
                (Some(gpu), _) => Ok(gpu),
                (None, Ok(cpu)) => {
                    eprintln!("DirectML EP init/run failed ({last_err})");
                    Ok(cpu)
                }
                (None, Err(cpu_err)) => Err(format!("DirectML: {last_err}; CPU: {cpu_err}")),
            }
        }
    }

    pub fn model_side(&self) -> usize {
        self.model_side
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend
    }

    #[cfg_attr(windows, cfg(test))]
    pub fn probe_note(&self) -> &str {
        &self.probe_note
    }
}

#[inline(always)]
fn push_box(parts: &mut Vec<PartDet>, kind: usize, cx: f32, cy: f32, w: f32, h: f32, score: f32) {
    if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() {
        return;
    }
    if w <= 1.0 || h <= 1.0 {
        return;
    }
    parts.push(PartDet {
        kind,
        box_: Rect {
            x: cx - w * 0.5,
            y: cy - h * 0.5,
            w,
            h,
        },
        score,
    });
}

fn scan_detections_f32(
    out: &[f32],
    anchors: usize,
    threshold: f32,
    scale_back: f32,
    parts: &mut Vec<PartDet>,
) {
    let cx_row = &out[0..anchors];
    let cy_row = &out[anchors..2 * anchors];
    let w_row = &out[2 * anchors..3 * anchors];
    let h_row = &out[3 * anchors..4 * anchors];
    for kind in 0..TOTAL_CLASSES {
        let scores = &out[(4 + kind) * anchors..(5 + kind) * anchors];
        for (anchor, &score) in scores.iter().enumerate() {
            if score < threshold || !score.is_finite() {
                continue;
            }
            push_box(
                parts,
                kind,
                cx_row[anchor] * scale_back,
                cy_row[anchor] * scale_back,
                w_row[anchor] * scale_back,
                h_row[anchor] * scale_back,
                score,
            );
        }
    }
}

fn scan_detections_f16(
    out: &[f16],
    anchors: usize,
    threshold: f32,
    scale_back: f32,
    parts: &mut Vec<PartDet>,
) {
    // Positive finite IEEE-754 binary16 values are strictly ordered in raw u16 bits (< 0x7C00).
    let thresh_bits = f16::from_f32(threshold.max(1e-4)).to_bits();
    let cx_row = &out[0..anchors];
    let cy_row = &out[anchors..2 * anchors];
    let w_row = &out[2 * anchors..3 * anchors];
    let h_row = &out[3 * anchors..4 * anchors];
    for kind in 0..TOTAL_CLASSES {
        let scores = &out[(4 + kind) * anchors..(5 + kind) * anchors];
        for (anchor, &raw_score) in scores.iter().enumerate() {
            let bits = raw_score.to_bits();
            if bits < thresh_bits || bits >= 0x7C00 {
                continue;
            }
            push_box(
                parts,
                kind,
                cx_row[anchor].to_f32() * scale_back,
                cy_row[anchor].to_f32() * scale_back,
                w_row[anchor].to_f32() * scale_back,
                h_row[anchor].to_f32() * scale_back,
                raw_score.to_f32(),
            );
        }
    }
}

impl Detector {
    /// Downscales `side -> model_side`, applies conditioning (contrast/saturation/CAS), and
    /// populates the NCHW input buffer (`f16` or `f32`) without mutating `rgb`.
    pub fn prepare_conditioned(
        &mut self,
        rgb: &[u8],
        side: usize,
        cond: &ConditioningConfig,
        grade_ws: &mut GradeWorkspace,
    ) -> Result<(), String> {
        if side != self.frame_side || rgb.len() != side * side * 3 {
            return Err(format!(
                "frame size mismatch: got {} bytes for side={side}, expected {}",
                rgb.len(),
                self.frame_side
            ));
        }
        let dst_side = self.model_side;
        match &mut self.input {
            InputStorage::F16 { buf, lut } => {
                prepare_nchw(
                    rgb,
                    side,
                    dst_side,
                    &self.x_lut,
                    &self.y_lut,
                    cond,
                    grade_ws,
                    lut,
                    buf,
                );
            }
            InputStorage::F32 { buf, lut } => {
                prepare_nchw(
                    rgb,
                    side,
                    dst_side,
                    &self.x_lut,
                    &self.y_lut,
                    cond,
                    grade_ws,
                    lut,
                    buf,
                );
            }
        }
        Ok(())
    }

    /// Executes inference on the already-prepared NCHW tensor and decodes 5-class boxes into
    /// `frame_side x frame_side` coordinates.
    pub fn run_prepared(&mut self) -> Result<FrameDetections, String> {
        let dst_side = self.model_side;
        let scale_back = self.frame_side as f32 / dst_side as f32;
        let threshold = self.gate.current();
        let outputs = match &self.input {
            InputStorage::F16 { buf, .. } => {
                let tensor = TensorRef::from_array_view(([1usize, 3, dst_side, dst_side], buf.as_slice()))
                    .map_err(|e| format!("tensor view: {e}"))?;
                self.session
                    .run(ort::inputs![tensor])
                    .map_err(|e| format!("session run: {e}"))?
            }
            InputStorage::F32 { buf, .. } => {
                let tensor = TensorRef::from_array_view(([1usize, 3, dst_side, dst_side], buf.as_slice()))
                    .map_err(|e| format!("tensor view: {e}"))?;
                self.session
                    .run(ort::inputs![tensor])
                    .map_err(|e| format!("session run: {e}"))?
            }
        };

        self.parts.clear();
        if self.output_is_f16 {
            let (shape, out) = outputs[0]
                .try_extract_tensor::<f16>()
                .map_err(|e| format!("extract output f16: {e}"))?;
            if shape.len() != 3 || shape[0] != 1 {
                return Err(format!("unexpected output shape: {shape:?}"));
            }
            let channels = shape[1] as usize;
            let anchors = shape[2] as usize;
            if channels != 4 + TOTAL_CLASSES {
                return Err(format!(
                    "expected {} output channels (4 + {TOTAL_CLASSES} classes), got {channels}",
                    4 + TOTAL_CLASSES
                ));
            }
            scan_detections_f16(out, anchors, threshold, scale_back, &mut self.parts);
        } else {
            let (shape, out) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("extract output: {e}"))?;
            if shape.len() != 3 || shape[0] != 1 {
                return Err(format!("unexpected output shape: {shape:?}"));
            }
            let channels = shape[1] as usize;
            let anchors = shape[2] as usize;
            if channels != 4 + TOTAL_CLASSES {
                return Err(format!(
                    "expected {} output channels (4 + {TOTAL_CLASSES} classes), got {channels}",
                    4 + TOTAL_CLASSES
                ));
            }
            scan_detections_f32(out, anchors, threshold, scale_back, &mut self.parts);
        }

        let detections = postprocess(&mut self.parts);
        self.gate.note(!detections.bodies.is_empty());
        Ok(detections)
    }


}

/// Applies class-wise NMS, groups body parts, and splits kill/dead events.
pub fn postprocess(parts: &mut Vec<PartDet>) -> FrameDetections {
    let kept = suppress_overlaps(parts);
    parts.truncate(kept);

    let mut kill_markers = Vec::new();
    let mut dead_bodies = Vec::new();
    let mut body_parts = Vec::with_capacity(parts.len());

    for &p in parts.iter() {
        match p.kind {
            HEAD | TORSO | LEGS => body_parts.push(p),
            KILL => kill_markers.push(p.box_),
            DEAD => dead_bodies.push(p.box_),
            _ => {}
        }
    }

    let bodies = group_parts(&body_parts);
    FrameDetections {
        bodies,
        kill_markers,
        dead_bodies,
    }
}

fn suppress_overlaps(parts: &mut [PartDet]) -> usize {
    parts.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept = 0usize;
    for idx in 0..parts.len() {
        let cand = parts[idx];
        let suppressed = parts[..kept]
            .iter()
            .any(|prior| prior.kind == cand.kind && prior.box_.iou(cand.box_) > NMS_IOU_THRESHOLD);
        if !suppressed {
            parts[kept] = cand;
            kept += 1;
            if kept >= MAX_DETECTIONS {
                break;
            }
        }
    }
    kept
}

/// Connects aligned `head`, `torso`, and up to 2 `legs` boxes into distinct figure candidates.
/// Enforces strict human anatomy constraints: each figure may contain at most 1 head and 1 torso,
/// while allowing 2 separated leg boxes (e.g. wide stance) to belong to the same person.
pub fn group_parts(parts: &[PartDet]) -> Vec<BodyCandidate> {
    let n = parts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut comp_heads: Vec<u8> = parts.iter().map(|p| u8::from(p.kind == HEAD)).collect();
    let mut comp_torsos: Vec<u8> = parts.iter().map(|p| u8::from(p.kind == TORSO)).collect();
    let mut comp_legs: Vec<u8> = parts.iter().map(|p| u8::from(p.kind == LEGS)).collect();

    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    // Sort candidate merge pairs by alignment quality so tightest body matches merge first.
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if let Some(score) = pair_affinity(parts[i], parts[j]) {
                pairs.push((score, i, j));
            }
        }
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    for (_, i, j) in pairs {
        let ra = find(&mut parent, i);
        let rb = find(&mut parent, j);
        if ra == rb {
            continue;
        }
        // Strictly enforce <= 1 head, <= 1 torso, and <= 2 legs per person.
        if comp_heads[ra] + comp_heads[rb] > 1
            || comp_torsos[ra] + comp_torsos[rb] > 1
            || comp_legs[ra] + comp_legs[rb] > 2
        {
            continue;
        }
        parent[rb] = ra;
        comp_heads[ra] += comp_heads[rb];
        comp_torsos[ra] += comp_torsos[rb];
        comp_legs[ra] += comp_legs[rb];
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| find(&mut parent, i));

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let root = find(&mut parent, order[i]);
        let mut j = i;
        let mut head: Option<(f32, Rect)> = None;
        let mut torso: Option<(f32, Rect)> = None;
        let mut legs_arr = [Rect::default(); 2];
        let mut legs_scores = [0.0f32; 2];
        let mut legs_count = 0u8;
        let mut best_score = 0.0f32;
        let mut bounds: Option<Rect> = None;

        while j < n && find(&mut parent, order[j]) == root {
            let p = parts[order[j]];
            best_score = best_score.max(p.score);
            match p.kind {
                HEAD => keep_best(&mut head, p),
                TORSO => keep_best(&mut torso, p),
                LEGS => {
                    if (legs_count as usize) < 2 {
                        legs_arr[legs_count as usize] = p.box_;
                        legs_scores[legs_count as usize] = p.score;
                        legs_count += 1;
                    } else if p.score > legs_scores[1] {
                        legs_arr[1] = p.box_;
                        legs_scores[1] = p.score;
                    }
                }
                _ => {}
            }
            bounds = Some(match bounds {
                Some(b) => b.union(p.box_),
                None => p.box_,
            });
            j += 1;
        }

        if let Some(b) = bounds {
            out.push(BodyCandidate {
                bounds: b,
                head: head.map(|(_, r)| r),
                torso: torso.map(|(_, r)| r),
                legs_count,
                legs: legs_arr,
                score: best_score,
            });
        }
        i = j;
    }

    out
}

fn keep_best(slot: &mut Option<(f32, Rect)>, p: PartDet) {
    if slot.is_none_or(|(s, _)| p.score > s) {
        *slot = Some((p.score, p.box_));
    }
}

/// Returns affinity score if two detections plausibly belong to the same person.
fn pair_affinity(a: PartDet, b: PartDet) -> Option<f32> {
    if a.kind == LEGS && b.kind == LEGS {
        return leg_pair_affinity(a.box_, b.box_);
    }
    if a.kind == b.kind {
        return None;
    }

    let (upper, lower) = if a.kind < b.kind { (a, b) } else { (b, a) };
    let u = upper.box_;
    let l = lower.box_;

    let uc = u.center();
    let lc = l.center();
    if uc.y > lc.y + u.h * 0.25 {
        return None;
    }

    let ox = (u.x + u.w).min(l.x + l.w) - u.x.max(l.x);
    let min_w = u.w.min(l.w).max(1.0);
    let max_w = u.w.max(l.w).max(1.0);
    let dx = (uc.x - lc.x).abs();
    let horiz_aligned = ox >= min_w * 0.15 || dx <= max_w * 0.85;
    if !horiz_aligned {
        return None;
    }

    let gap = l.y - (u.y + u.h);
    let max_gap = if upper.kind == HEAD && lower.kind == LEGS {
        u.h.max(l.h) * 2.2
    } else {
        u.h.max(l.h) * 0.65
    };
    if gap < -(u.h.min(l.h) * 0.5) || gap > max_gap {
        return None;
    }

    let align_score = 1.0 - (dx / (max_w * 1.2)).min(1.0);
    Some(align_score + (a.score + b.score) * 0.25)
}

/// Groups two side-by-side leg boxes belonging to a wide-stance single operator.
fn leg_pair_affinity(a: Rect, b: Rect) -> Option<f32> {
    let ac = a.center();
    let bc = b.center();
    let avg_h = ((a.h + b.h) * 0.5).max(8.0);
    let avg_w = ((a.w + b.w) * 0.5).max(6.0);
    // Legs of one person sit at roughly the same vertical band and reasonably close horizontally.
    if (ac.y - bc.y).abs() > avg_h * 0.45 {
        return None;
    }
    let gap_x = (a.x.max(b.x) - (a.x + a.w).min(b.x + b.w)).max(0.0);
    if gap_x > avg_w * 1.6 {
        return None;
    }
    let h_ratio = a.h.min(b.h) / a.h.max(b.h).max(1.0);
    if h_ratio < 0.55 {
        return None;
    }
    Some(0.6 - (gap_x / (avg_w * 2.0)).min(0.5))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(kind: usize, x: f32, y: f32, w: f32, h: f32, score: f32) -> PartDet {
        PartDet {
            kind,
            box_: Rect { x, y, w, h },
            score,
        }
    }

    #[test]
    fn cpu_probe_reserves_a_core_only_within_the_latency_budget_and_margin() {
        assert!(prefer_cpu_probe(24_500, 23_000, true));
        assert!(!prefer_cpu_probe(24_501, 23_000, true));
        assert!(!prefer_cpu_probe(28_001, 27_500, true));
        assert!(!prefer_cpu_probe(23_001, 23_000, false));
        assert!(prefer_cpu_probe(31_900, 32_000, false));
    }

    #[test]
    #[ignore = "loads the same bundled detector with both CPU thread policies"]
    fn bounded_cpu_spin_preserves_full_resolution_outputs() {
        let model = crate::replay_asset_dir().join("model/detector_256.onnx");
        let env = ort_env().unwrap();
        let mut standard = build_builtin_cpu_session(env, &model, 4, false).unwrap();
        let mut tuned = build_builtin_cpu_session(env, &model, 3, true).unwrap();
        assert_eq!(inspect_model_io(&standard, 256), (256, false, false));
        assert_eq!(inspect_model_io(&tuned, 256), (256, false, false));
        let input: Vec<f32> = (0..3 * 256 * 256).map(|i| (i % 251) as f32 / 250.0).collect();
        let run = |session: &mut Session| {
            let tensor = TensorRef::from_array_view(([1usize, 3, 256, 256], input.as_slice())).unwrap();
            let outputs = session.run(ort::inputs![tensor]).unwrap();
            let (shape, values) = outputs[0].try_extract_tensor::<f32>().unwrap();
            (shape.to_vec(), values.to_vec())
        };
        let (standard_shape, standard_values) = run(&mut standard);
        let (tuned_shape, tuned_values) = run(&mut tuned);
        assert_eq!(standard_shape, tuned_shape);
        assert_eq!(standard_shape.len(), 3);
        assert_eq!(standard_shape[0], 1);
        assert_eq!(standard_shape[1], (4 + TOTAL_CLASSES) as i64);
        let (mut max_box_delta, mut max_score_delta) = (0.0f32, 0.0f32);
        let box_values = 4 * standard_shape[2] as usize;
        for (i, (&a, &b)) in standard_values.iter().zip(&tuned_values).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            let max_delta = if i < box_values { &mut max_box_delta } else { &mut max_score_delta };
            *max_delta = max_delta.max((a - b).abs());
        }
        // Different thread counts can change the accumulation order on some CPUs.
        assert!(max_box_delta <= 0.01, "box delta {max_box_delta}px");
        assert!(max_score_delta <= 0.000_01, "score delta {max_score_delta}");
    }

    #[test]
    fn groups_body_parts_and_separates_kill_dead() {
        assert_eq!(TOTAL_CLASSES, 5);
        assert_eq!(KILL, 3);
        assert_eq!(DEAD, 4);

        let mut parts = vec![
            // Real enemy: head + torso + legs
            part(HEAD, 120.0, 60.0, 20.0, 20.0, 0.85),
            part(TORSO, 112.0, 82.0, 36.0, 50.0, 0.90),
            part(LEGS, 114.0, 132.0, 32.0, 55.0, 0.80),
            // Separate lone head
            part(HEAD, 40.0, 72.0, 18.0, 15.0, 0.77),
            // Kill marker and dead body
            part(KILL, 115.0, 115.0, 26.0, 26.0, 0.72),
            part(DEAD, 180.0, 120.0, 50.0, 40.0, 0.77),
        ];

        let res = postprocess(&mut parts);
        assert_eq!(res.bodies.len(), 2);
        let enemy = res.bodies.iter().find(|body| body.torso.is_some()).unwrap();
        assert!(enemy.head.is_some());
        assert_eq!(enemy.legs_count, 1);
        assert!(res.bodies.iter().any(|body| body.bounds.x == 40.0));
        assert_eq!(res.kill_markers.len(), 1);
        assert_eq!(res.dead_bodies.len(), 1);
    }

    #[test]
    fn select_target_enforces_128x128_fov_and_ignores_same_frame_dead_bodies() {
        let cfg = TargetingConfig::default();
        let det_cfg = DetectionConfig::default();
        let outside = BodyCandidate {
            bounds: Rect { x: 215.0, y: 108.0, w: 30.0, h: 40.0 },
            head: Some(Rect { x: 220.0, y: 118.0, w: 20.0, h: 20.0 }), // center (230, 128) -> dist 102px > 96px
            torso: None,
            legs_count: 0,
            legs: [Rect::default(); 2],
            score: 0.9,
        };
        let dets_out = FrameDetections { bodies: vec![outside], ..Default::default() };
        assert!(select_target(256, &cfg, &det_cfg, &dets_out).is_none());

        let inside = BodyCandidate {
            bounds: Rect { x: 163.0, y: 108.0, w: 30.0, h: 40.0 },
            head: Some(Rect { x: 173.0, y: 118.0, w: 20.0, h: 20.0 }), // center (183, 128) -> dist 55px <= 64px
            torso: None,
            legs_count: 0,
            legs: [Rect::default(); 2],
            score: 0.9,
        };
        let dets_in = FrameDetections { bodies: vec![inside], ..Default::default() };
        let sel = select_target(256, &cfg, &det_cfg, &dets_in).unwrap();
        assert!((sel.error_px.x - 55.0).abs() < 1e-3);

        let dets_dead = FrameDetections {
            bodies: vec![inside],
            dead_bodies: vec![inside.bounds],
            kill_markers: vec![],
        };
        assert!(select_target(256, &cfg, &det_cfg, &dets_dead).is_none());

        let legs_only_closer = BodyCandidate {
            bounds: Rect { x: 128.0, y: 128.0, w: 20.0, h: 30.0 },
            head: None,
            torso: None,
            legs_count: 1,
            legs: [Rect { x: 128.0, y: 128.0, w: 20.0, h: 30.0 }, Rect::default()], // center (138, 143) -> dist 18px
            score: 0.95,
        };
        let dets_prefer_upper = FrameDetections {
            bodies: vec![legs_only_closer, inside],
            ..Default::default()
        };
        let sel_upper = select_target(256, &cfg, &det_cfg, &dets_prefer_upper).unwrap();
        assert!((sel_upper.error_px.x - 55.0).abs() < 1e-3);

        let dets_legs_only = FrameDetections {
            bodies: vec![legs_only_closer],
            ..Default::default()
        };
        let sel_legs = select_target(256, &cfg, &det_cfg, &dets_legs_only).unwrap();
        assert!((sel_legs.error_px.x - 10.0).abs() < 1e-3);
    }

    #[test]
    fn merges_two_separated_legs_into_one_person_and_never_merges_two_heads() {
        let mut parts = vec![
            // Operator 1: 1 head, 1 torso, 2 separated leg boxes
            part(HEAD, 200.0, 150.0, 20.0, 20.0, 0.90),
            part(TORSO, 190.0, 172.0, 40.0, 50.0, 0.92),
            part(LEGS, 182.0, 224.0, 20.0, 55.0, 0.84),
            part(LEGS, 218.0, 224.0, 20.0, 55.0, 0.81),
            // Operator 2 standing very close next to Operator 1 (shoulders near)
            part(HEAD, 242.0, 152.0, 20.0, 20.0, 0.89),
            part(TORSO, 232.0, 174.0, 38.0, 50.0, 0.88),
        ];

        let res = postprocess(&mut parts);
        assert_eq!(res.bodies.len(), 2, "must keep 2 distinct heads/people separate");
        let op1 = res.bodies.iter().find(|b| b.legs_count == 2).expect("op1 keeps both leg boxes");
        assert!(op1.head.is_some());
        assert!(op1.torso.is_some());
    }

    #[test]
    fn groups_two_legs_only_without_torso_into_single_body() {
        let mut parts = vec![
            part(LEGS, 320.0, 400.0, 22.0, 60.0, 0.82),
            part(LEGS, 355.0, 402.0, 22.0, 60.0, 0.79),
        ];
        let res = postprocess(&mut parts);
        assert_eq!(res.bodies.len(), 1);
        assert_eq!(res.bodies[0].legs_count, 2);
        assert!(res.bodies[0].head.is_none());
        assert!(res.bodies[0].torso.is_none());
    }

    #[test]
    fn bilinear_lut_and_fp16_candidate_resolution_are_exact() {
        let lut = build_axis_lut(256, 256);
        assert_eq!(lut.len(), 256);
        for s in &lut {
            assert!(s.i0 < 256 && s.i1 < 256);
            assert_eq!(s.w0_q8 + s.w1_q8, 256);
        }
        let dir = std::env::temp_dir().join(format!("bluefountain_fp16_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fp32 = dir.join("detector_256.onnx");
        let fp16 = dir.join("detector_256_fp16.onnx");
        let fp16_f16 = dir.join("detector_256_fp16_f16.onnx");
        std::fs::write(&fp32, b"").unwrap();
        std::fs::write(&fp16, b"").unwrap();
        std::fs::write(&fp16_f16, b"").unwrap();
        assert_eq!(f16_io_model_candidate(&fp32), Some(fp16_f16.clone()));
        assert_eq!(fp16_model_candidate(&fp32), Some(fp16.clone()));
        assert_eq!(fp16_model_candidate(&fp16), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "loads bundled detector_256.onnx (+ detector_256_fp16_f16.onnx / detector_256_fp16.onnx)"]
    fn detector_onnx_runs_inference_on_blank_frame() {
        let model = crate::replay_asset_dir()
            .join("model")
            .join("detector_256.onnx");
        let mut det = Detector::open(&model, 256, &DetectionConfig::default(), &ConditioningConfig::default())
            .expect("open ONNX 256 detector");
        assert_eq!(det.model_side, 256);
        assert_eq!(det.frame_side, 256);
        let blank = vec![0u8; 256 * 256 * 3];
        let mut ws = GradeWorkspace::new(256);
        let cond = ConditioningConfig::default();
        det.prepare_conditioned(&blank, 256, &cond, &mut ws)
            .expect("warmup prep");
        let _ = det.run_prepared().expect("warmup inference");

        let mut prep_total = 0.0f64;
        let mut infer_total = 0.0f64;
        let mut last_empty = true;
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            det.prepare_conditioned(&blank, 256, &cond, &mut ws)
                .expect("prepare");
            prep_total += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = std::time::Instant::now();
            let out = det.run_prepared().expect("run blank inference");
            infer_total += t1.elapsed().as_secs_f64() * 1000.0;
            last_empty = out.bodies.is_empty();
        }
        eprintln!(
            "ONNX 256->256 [{} | {}] prep avg: {:.2} ms, infer avg: {:.2} ms",
            det.backend_name(),
            det.probe_note(),
            prep_total / 10.0,
            infer_total / 10.0
        );
        assert!(last_empty);
    }

    #[test]
    #[ignore = "loads the bundled mixed-precision detector"]
    fn mixed_precision_detector_runs_full_size_inference() {
        let model = crate::replay_asset_dir()
            .join("model")
            .join("detector_256_cpu_int8.onnx");
        let cfg = DetectionConfig::default();
        let conditioning = ConditioningConfig::default();
        let session = build_base_session(ort_env().unwrap(), 1)
            .unwrap()
            .commit_from_file(model)
            .unwrap();
        assert_eq!(inspect_model_io(&session, 256), (256, false, false));

        let mut detector = make_detector(session, "CPU", String::new(), 256, &cfg);
        let blank = vec![0; 256 * 256 * 3];
        let mut workspace = GradeWorkspace::new(256);
        detector
            .prepare_conditioned(&blank, 256, &conditioning, &mut workspace)
            .unwrap();
        assert!(detector.run_prepared().unwrap().bodies.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "measures forced Linux CPU configurations on recorded frames"]
    fn recorded_cpu_inference_profiles() {
        use crate::net::decode_jpeg_into;
        use crate::types::Point;

        const SIDE: usize = 256;
        let model_dir = crate::replay_asset_dir().join("model");
        let cfg = DetectionConfig::default();
        let conditioning = ConditioningConfig::default();
        let env = ort_env().unwrap();
        let (_, openvino) = ort_runtime_info();
        let fixtures = [
            (include_bytes!("../tests/fixtures/player.jpg").as_slice(), Point::new(208.0, 85.0)),
            (include_bytes!("../tests/fixtures/small-head.jpg").as_slice(), Point::new(195.0, 97.0)),
        ].map(|(jpeg, expected)| {
            let mut rgb = vec![0; SIDE * SIDE * 3];
            assert!(decode_jpeg_into(jpeg, SIDE as u16, &mut rgb));
            (rgb, expected)
        });
        let mut workspace = GradeWorkspace::new(SIDE);
        for threads in 1..=cpu_infer_threads(&cfg) {
            for (name, file) in [
                ("FP32", "detector_256.onnx"),
                ("INT8", "detector_256_cpu_int8.onnx"),
            ] {
                let model = model_dir.join(file);
                for provider in ["ORT CPU", "OpenVINO CPU"].into_iter().take(1 + usize::from(*openvino)) {
                    let session = match provider {
                        "ORT CPU" => build_builtin_cpu_session(env, &model, threads, threads > 1),
                        _ => build_ov_cpu_session(env, &model, threads),
                    }.unwrap_or_else(|e| panic!("{provider} {name} ({threads} threads): {e}"));
                    let mut detector = make_detector(session, provider, String::new(), SIDE, &cfg);
                    assert_eq!(detector.model_side(), 256);
                    let mut samples = Vec::with_capacity(16);
                    let mut max_head_error = 0.0f32;
                    for pass in 0..9 {
                        for (rgb, expected) in &fixtures {
                            let start = Instant::now();
                            detector.prepare_conditioned(rgb, SIDE, &conditioning, &mut workspace).unwrap();
                            let detections = detector.run_prepared().unwrap();
                            if pass > 0 {
                                samples.push(start.elapsed());
                            }
                            let error = detections.bodies.iter()
                                .filter_map(|b| b.head)
                                .map(|b| b.center().dist(*expected))
                                .min_by(f32::total_cmp)
                                .unwrap_or(f32::INFINITY);
                            max_head_error = max_head_error.max(error);
                        }
                    }
                    samples.sort_unstable();
                    eprintln!("{provider} {name} ({threads}T): p50 {:.2}ms, p95 {:.2}ms, max head error {max_head_error:.2}px",
                        samples[samples.len() / 2].as_secs_f64() * 1000.0,
                        samples[(samples.len() * 95).div_ceil(100) - 1].as_secs_f64() * 1000.0);
                    assert!(max_head_error < 9.0, "{provider} {name} ({threads} threads) missed an annotated head");
                }
            }
        }
    }

    #[test]
    #[ignore = "loads the bundled 256px detector"]
    fn latency_profiles_run_full_crop_inference() {
        let model_dir = crate::replay_asset_dir().join("model");
        let blank = vec![0; 256 * 256 * 3];
        let cfg = DetectionConfig::default();
        let conditioning = ConditioningConfig::default();
        let mut workspace = GradeWorkspace::new(256);
        let path = model_dir.join("detector_256.onnx");
        let mut detector = Detector::open(&path, 256, &cfg, &conditioning).unwrap();
        assert_eq!(detector.model_side(), 256);
        detector
            .prepare_conditioned(&blank, 256, &conditioning, &mut workspace)
            .unwrap();
        assert!(detector.run_prepared().unwrap().bodies.is_empty());
        eprintln!("{}", detector.probe_note());
    }
}
