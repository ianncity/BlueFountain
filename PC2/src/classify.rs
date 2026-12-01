//! GPU-accelerated ONNX YOLO26 inference (DirectML on Windows; auto-selected WebGPU/Vulkan,
//! XNNPACK, or multi-threaded CPU on Linux), 6-class NMS, hysteresis thresholding, and body grouping.

#[cfg(not(windows))]
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::OnceLock;
#[cfg(not(windows))]
use std::time::Instant;

use ort::environment::Environment;
#[cfg(windows)]
use ort::ep::directml::PerformancePreference;
#[cfg(not(windows))]
use ort::ep::webgpu::{BufferCacheMode, DawnBackendType, ValidationMode};
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::value::TensorRef;

use crate::config::DetectionConfig;
use crate::types::Rect;

pub const HEAD: usize = 0;
pub const TORSO: usize = 1;
pub const LEGS: usize = 2;
pub const ALIBI: usize = 3;
pub const KILL: usize = 4;
pub const DEAD: usize = 5;
pub const TOTAL_CLASSES: usize = 6;

const MAX_DETECTIONS: usize = 300;
const NMS_IOU_THRESHOLD: f32 = 0.70;
const ALIBI_SUPPRESS_IOU: f32 = 0.45;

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

/// All parsed detections for a single frame after filtering `alibi` and grouping parts.
#[derive(Clone, Debug, Default)]
pub struct FrameDetections {
    pub bodies: Vec<BodyCandidate>,
    pub kill_markers: Vec<Rect>,
    pub dead_bodies: Vec<Rect>,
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

/// Reusable ONNX Runtime detector with pre-allocated NCHW planar input buffer & LUT.
pub struct Detector {
    session: Session,
    backend: &'static str,
    probe_note: String,
    side: usize,
    input: Vec<f32>,
    norm_lut: [f32; 256],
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
        .with_flush_to_zero()
        .map_err(|e| format!("flush to zero: {e}"))
}

fn make_detector(
    session: Session,
    backend: &'static str,
    probe_note: String,
    side: usize,
    cfg: &DetectionConfig,
) -> Detector {
    let mut norm_lut = [0.0f32; 256];
    for (i, slot) in norm_lut.iter_mut().enumerate() {
        *slot = i as f32 / 255.0;
    }
    Detector {
        session,
        backend,
        probe_note,
        side,
        input: vec![0.0f32; 3 * side * side],
        norm_lut,
        parts: Vec::with_capacity(128),
        gate: ThresholdGate::new(cfg.base_conf, cfg.relaxed_conf, cfg.relax_frames),
    }
}

#[cfg(not(windows))]
fn warmup_and_measure_us(
    det: &mut Detector,
    warmup: &[u8],
    warmups: usize,
    cfg: &DetectionConfig,
) -> Result<u64, String> {
    for _ in 0..warmups {
        let _ = det.detect(warmup, det.side)?;
    }
    let t0 = Instant::now();
    let _ = det.detect(warmup, det.side)?;
    let elapsed_us = t0.elapsed().as_micros().max(1) as u64;
    det.gate = ThresholdGate::new(cfg.base_conf, cfg.relaxed_conf, cfg.relax_frames);
    Ok(elapsed_us)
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
fn open_best_linux_detector(
    env: &Environment,
    model_path: &Path,
    side: usize,
    cfg: &DetectionConfig,
) -> Result<Detector, String> {
    let (_, using_ov) = *ort_runtime_info();
    let hw_vulkan = !using_ov && has_hardware_vulkan_icds();
    let cpu_threads = std::thread::available_parallelism()
        .map_or(cfg.infer_threads, |n| {
            let k = n.get();
            if k <= 4 { k } else { (k - 1).clamp(4, 6) }
        })
        .max(cfg.infer_threads);
    let warmup = vec![0u8; 3 * side * side];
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
        let gpu_ep = ort::ep::OpenVINO::default()
            .with_device_type("GPU")
            .with_precision("FP16")
            .with_opencl_throttling(false)
            .with_cache_dir(&cache)
            .build();
        match build_base_session(env, cpu_threads)
            .and_then(|b| b.with_execution_providers([gpu_ep]).map_err(|e| format!("{e}")))
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| format!("{e}")))
        {
            Ok(session) => {
                let mut det = make_detector(session, "OpenVINO GPU", String::new(), side, cfg);
                match warmup_and_measure_us(&mut det, &warmup, 2, cfg) {
                    Ok(us) => {
                        notes.push(format!("OV-GPU {:.1}ms", us as f64 / 1000.0));
                        let summary = notes.join(" | ");
                        det.probe_note = summary.clone();
                        if us < 25_000 {
                            return Ok(det);
                        }
                        consider(us, det);
                    }
                    Err(e) => notes.push(format!("OV-GPU run:{e}")),
                }
            }
            Err(e) => notes.push(format!("OV-GPU init:{e}")),
        }

        let ov_cpu_ep = ort::ep::OpenVINO::default()
            .with_device_type("CPU")
            .with_num_threads(cpu_threads)
            .build();
        if let Ok(b) = build_base_session(env, 1)
            && let Ok(mut b) = b.with_execution_providers([ov_cpu_ep])
            && let Ok(session) = b.commit_from_file(model_path)
        {
            let mut det = make_detector(session, "OpenVINO CPU", String::new(), side, cfg);
            if let Ok(us) = warmup_and_measure_us(&mut det, &warmup, 1, cfg) {
                notes.push(format!("OV-CPU({cpu_threads}T) {:.1}ms", us as f64 / 1000.0));
                consider(us, det);
            }
        }
    } else if hw_vulkan {
        let ep = ort::ep::WebGPU::default()
            .with_dawn_backend_type(DawnBackendType::Vulkan)
            .with_validation_mode(ValidationMode::Disabled)
            .with_storage_buffer_cache_mode(BufferCacheMode::Bucket)
            .with_default_buffer_cache_mode(BufferCacheMode::Bucket)
            .build();
        match build_base_session(env, cfg.infer_threads)
            .and_then(|b| b.with_execution_providers([ep]).map_err(|e| format!("{e}")))
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| format!("{e}")))
        {
            Ok(session) => {
                let mut det = make_detector(session, "WebGPU/Vulkan", String::new(), side, cfg);
                match warmup_and_measure_us(&mut det, &warmup, 2, cfg) {
                    Ok(us) => {
                        notes.push(format!("WGPU {:.1}ms", us as f64 / 1000.0));
                        if us < 25_000 {
                            det.probe_note = notes.join(" | ");
                            return Ok(det);
                        }
                        consider(us, det);
                    }
                    Err(e) => notes.push(format!("WGPU run:{e}")),
                }
            }
            Err(e) => notes.push(format!("WGPU init:{e}")),
        }
    } else {
        notes.push("vulkan:none".to_owned());
    }

    if let Some(nz) = NonZeroUsize::new(cpu_threads) {
        let xnn_ep = ort::ep::XNNPACK::default()
            .with_intra_op_num_threads(nz)
            .build();
        if let Ok(b) = Session::builder(env)
            && let Ok(b) = b.with_optimization_level(GraphOptimizationLevel::Level3)
            && let Ok(b) = b.with_parallel_execution(false)
            && let Ok(b) = b.with_intra_op_spinning(false)
            && let Ok(b) = b.with_intra_threads(1)
            && let Ok(mut b) = b.with_execution_providers([xnn_ep])
            && let Ok(session) = b.commit_from_file(model_path)
        {
            let mut det = make_detector(session, "XNNPACK", String::new(), side, cfg);
            if let Ok(us) = warmup_and_measure_us(&mut det, &warmup, 1, cfg) {
                notes.push(format!("XNN({cpu_threads}T) {:.1}ms", us as f64 / 1000.0));
                consider(us, det);
            }
        }
    }

    let cpu_sess = build_base_session(env, cpu_threads)?
        .commit_from_file(model_path)
        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
    let mut cpu_det = make_detector(cpu_sess, "CPU", String::new(), side, cfg);
    let cpu_us = warmup_and_measure_us(&mut cpu_det, &warmup, 1, cfg)?;
    notes.push(format!("CPU({cpu_threads}T) {:.1}ms", cpu_us as f64 / 1000.0));
    consider(cpu_us, cpu_det);

    let (_win_us, mut win_det) =
        best.ok_or_else(|| format!("load {}: no usable EP", model_path.display()))?;
    win_det.probe_note = notes.join(" | ");
    eprintln!("Backend probe: {}", win_det.probe_note);
    Ok(win_det)
}

impl Detector {
    /// Opens the exported 6-class YOLO26 model using DirectML on Windows or the fastest verified
    /// EP (`OpenVINO GPU/CPU`, `WebGPU/Vulkan`, `XNNPACK`, or multi-threaded `CPU`) on Linux.
    pub fn open(model_path: &Path, side: usize, cfg: &DetectionConfig) -> Result<Self, String> {
        if !model_path.exists() {
            return Err(format!("ONNX model not found: {}", model_path.display()));
        }
        let env = ort_env()?;

        #[cfg(not(windows))]
        {
            open_best_linux_detector(env, model_path, side, cfg)
        }

        #[cfg(windows)]
        {
            let ep = ort::ep::DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build();
            let (session, backend, probe_note) = match build_base_session(env, cfg.infer_threads)?
                .with_execution_providers([ep])
                .map_err(|e| format!("DirectML EP: {e}"))?
                .commit_from_file(model_path)
            {
                Ok(s) => (s, "DirectML", "DirectML HighPerformance".to_owned()),
                Err(ep_err) => {
                    eprintln!("DirectML EP init failed ({ep_err}); falling back to CPU");
                    let s = build_base_session(env, cfg.infer_threads)?
                        .commit_from_file(model_path)
                        .map_err(|e| format!("load {}: {e}", model_path.display()))?;
                    (s, "CPU fallback", format!("DML failed -> CPU({}T)", cfg.infer_threads))
                }
            };
            let mut det = make_detector(session, backend, probe_note, side, cfg);
            let warmup = vec![0u8; 3 * side * side];
            for _ in 0..2 {
                let _ = det.detect(&warmup, side);
            }
            det.gate = ThresholdGate::new(cfg.base_conf, cfg.relaxed_conf, cfg.relax_frames);
            Ok(det)
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend
    }

    pub fn probe_note(&self) -> &str {
        &self.probe_note
    }

    pub fn current_threshold(&self) -> f32 {
        self.gate.current()
    }

    /// Runs GPU inference on a `side x side` RGB buffer and returns grouped candidates + markers.
    pub fn detect(&mut self, rgb: &[u8], side: usize) -> Result<FrameDetections, String> {
        if side != self.side || rgb.len() != side * side * 3 {
            return Err(format!(
                "frame size mismatch: got {} bytes for side={side}, expected {}",
                rgb.len(),
                self.side
            ));
        }

        let plane = side * side;
        let (p0, rest) = self.input.split_at_mut(plane);
        let (p1, p2) = rest.split_at_mut(plane);
        let lut = &self.norm_lut;
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            p0[i] = lut[px[0] as usize];
            p1[i] = lut[px[1] as usize];
            p2[i] = lut[px[2] as usize];
        }

        let threshold = self.gate.current();
        let tensor = TensorRef::from_array_view(([1usize, 3, side, side], self.input.as_slice()))
            .map_err(|e| format!("tensor view: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| format!("session run: {e}"))?;

        let (shape, out) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract output: {e}"))?;
        if shape.len() != 3 || shape[0] != 1 {
            return Err(format!("unexpected output shape: {shape:?}"));
        }

        let channels = shape[1] as usize;
        let anchors = shape[2] as usize;
        if channels < 4 + TOTAL_CLASSES {
            return Err(format!(
                "expected >= {} output channels (4 + 6 classes), got {channels}",
                4 + TOTAL_CLASSES
            ));
        }

        // Scan contiguous class score rows linearly first; read box coords only for threshold hits.
        self.parts.clear();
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
                let cx = cx_row[anchor];
                let cy = cy_row[anchor];
                let w = w_row[anchor];
                let h = h_row[anchor];
                if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() {
                    continue;
                }
                if w <= 1.0 || h <= 1.0 {
                    continue;
                }
                self.parts.push(PartDet {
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
        }

        let detections = postprocess(&mut self.parts);
        self.gate.note(!detections.bodies.is_empty());
        Ok(detections)
    }
}

/// Applies class-wise NMS, suppresses `alibi` decoys, groups body parts, and splits events.
pub fn postprocess(parts: &mut Vec<PartDet>) -> FrameDetections {
    let kept = suppress_overlaps(parts);
    parts.truncate(kept);

    let alibis: Vec<PartDet> = parts.iter().copied().filter(|p| p.kind == ALIBI).collect();
    let mut kill_markers = Vec::new();
    let mut dead_bodies = Vec::new();
    let mut body_parts = Vec::with_capacity(parts.len());

    for &p in parts.iter() {
        match p.kind {
            HEAD | TORSO | LEGS => {
                // If an alibi decoy box strongly overlaps this part with comparable/higher score, skip it.
                let is_decoy = alibis
                    .iter()
                    .any(|a| a.score >= p.score * 0.85 && a.box_.iou(p.box_) >= ALIBI_SUPPRESS_IOU);
                if !is_decoy {
                    body_parts.push(p);
                }
            }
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
    fn groups_body_parts_filters_alibi_and_separates_kill_dead() {
        let mut parts = vec![
            // Real enemy: head + torso + legs
            part(HEAD, 350.0, 200.0, 20.0, 20.0, 0.85),
            part(TORSO, 342.0, 222.0, 36.0, 50.0, 0.90),
            part(LEGS, 344.0, 272.0, 32.0, 55.0, 0.80),
            // Alibi decoy overlapping a spurious torso prediction
            part(ALIBI, 100.0, 210.0, 42.0, 100.0, 0.88),
            part(TORSO, 102.0, 215.0, 38.0, 60.0, 0.45),
            // Kill marker and dead body
            part(KILL, 355.0, 355.0, 26.0, 26.0, 0.72),
            part(DEAD, 500.0, 320.0, 70.0, 40.0, 0.77),
        ];

        let res = postprocess(&mut parts);
        assert_eq!(res.bodies.len(), 1);
        assert!(res.bodies[0].head.is_some());
        assert!(res.bodies[0].torso.is_some());
        assert_eq!(res.bodies[0].legs_count, 1);
        assert_eq!(res.kill_markers.len(), 1);
        assert_eq!(res.dead_bodies.len(), 1);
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
    #[ignore = "loads bundled detector.onnx"]
    fn detector_onnx_runs_inference_on_blank_frame() {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("model")
            .join("detector.onnx");
        let mut det = Detector::open(&model, 736, &DetectionConfig::default())
            .expect("open ONNX detector");
        let blank = vec![0u8; 736 * 736 * 3];
        let _ = det.detect(&blank, 736).expect("warmup inference");
        let t0 = std::time::Instant::now();
        let mut last_empty = true;
        for _ in 0..10 {
            let out = det.detect(&blank, 736).expect("run blank inference");
            last_empty = out.bodies.is_empty();
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        eprintln!("ONNX 736x736 infer avg: {avg_ms:.2} ms");
        assert!(last_empty);
    }
}
