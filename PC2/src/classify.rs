//! DirectML ONNX YOLO26 inference, 6-class NMS, hysteresis thresholding, and body grouping.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::ep::directml::PerformancePreference;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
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

/// Grouped living target figure built from `head`, `torso`, and `legs` detections.
#[derive(Clone, Copy, Debug)]
pub struct BodyCandidate {
    pub bounds: Rect,
    pub head: Option<Rect>,
    pub torso: Option<Rect>,
    pub legs: Option<Rect>,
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
    side: usize,
    input: Vec<f32>,
    norm_lut: [f32; 256],
    parts: Vec<PartDet>,
    gate: ThresholdGate,
}

fn ort_env() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    match ENV.get_or_init(|| ort::init().build().map_err(|e| format!("ort init: {e}"))) {
        Ok(env) => Ok(env),
        Err(e) => Err(e.clone()),
    }
}

impl Detector {
    /// Opens the exported 6-class YOLO26 model on DirectML GPU (HighPerformance preference,
    /// picking discrete or integrated Intel/AMD GPU cleanly with CPU fallback if needed).
    pub fn open(model_path: &Path, side: usize, cfg: &DetectionConfig) -> Result<Self, String> {
        if !model_path.exists() {
            return Err(format!("ONNX model not found: {}", model_path.display()));
        }
        let env = ort_env()?;
        let ep = ort::ep::DirectML::default()
            .with_performance_preference(PerformancePreference::HighPerformance)
            .build();
        let session = Session::builder(env)
            .map_err(|e| format!("Session::builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("opt level: {e}"))?
            .with_intra_threads(cfg.infer_threads)
            .map_err(|e| format!("intra threads: {e}"))?
            .with_execution_providers([ep])
            .map_err(|e| format!("DirectML EP: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("load {}: {e}", model_path.display()))?;

        let mut norm_lut = [0.0f32; 256];
        for (i, slot) in norm_lut.iter_mut().enumerate() {
            *slot = i as f32 / 255.0;
        }

        Ok(Self {
            session,
            side,
            input: vec![0.0f32; 3 * side * side],
            norm_lut,
            parts: Vec::with_capacity(128),
            gate: ThresholdGate::new(cfg.base_conf, cfg.relaxed_conf, cfg.relax_frames),
        })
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

/// Connects vertically/laterally aligned `head`, `torso`, and `legs` boxes into figure candidates.
pub fn group_parts(parts: &[PartDet]) -> Vec<BodyCandidate> {
    let n = parts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut parent: Vec<usize> = (0..n).collect();

    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    fn unite(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    for i in 0..n {
        for j in (i + 1)..n {
            if parts[i].kind != parts[j].kind && parts_belong_together(parts[i], parts[j]) {
                unite(&mut parent, i, j);
            }
        }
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
        let mut legs: Option<(f32, Rect)> = None;
        let mut best_score = 0.0f32;
        let mut bounds: Option<Rect> = None;

        while j < n && find(&mut parent, order[j]) == root {
            let p = parts[order[j]];
            best_score = best_score.max(p.score);
            match p.kind {
                HEAD => keep_best(&mut head, p),
                TORSO => keep_best(&mut torso, p),
                LEGS => keep_best(&mut legs, p),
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
                legs: legs.map(|(_, r)| r),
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

fn parts_belong_together(a: PartDet, b: PartDet) -> bool {
    let (upper, lower) = if a.kind < b.kind { (a, b) } else { (b, a) };
    let u = upper.box_;
    let l = lower.box_;

    // Vertical order: upper part's center sits above (or nearly level with) lower part's center.
    let uc = u.center();
    let lc = l.center();
    if uc.y > lc.y + u.h * 0.25 {
        return false;
    }

    // Horizontal alignment: significant X overlap or close horizontal centers relative to torso/body width.
    let ox = (u.x + u.w).min(l.x + l.w) - u.x.max(l.x);
    let min_w = u.w.min(l.w).max(1.0);
    let horiz_aligned = ox >= min_w * 0.20 || (uc.x - lc.x).abs() <= u.w.max(l.w) * 0.65;
    if !horiz_aligned {
        return false;
    }

    // Vertical gap: parts touch or sit within a reasonable body span (e.g. head-to-legs gap if torso occluded).
    let gap = l.y - (u.y + u.h);
    let max_gap = if upper.kind == HEAD && lower.kind == LEGS {
        u.h.max(l.h) * 2.2
    } else {
        u.h.max(l.h) * 0.65
    };
    gap >= -(u.h.min(l.h) * 0.5) && gap <= max_gap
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
        assert!(res.bodies[0].legs.is_some());
        assert_eq!(res.kill_markers.len(), 1);
        assert_eq!(res.dead_bodies.len(), 1);
    }

    #[test]
    #[ignore = "loads bundled DirectML detector.onnx"]
    fn detector_onnx_runs_directml_inference_on_blank_frame() {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("model")
            .join("detector.onnx");
        let mut det = Detector::open(&model, 736, &DetectionConfig::default())
            .expect("open DirectML detector");
        let blank = vec![0u8; 736 * 736 * 3];
        let _ = det.detect(&blank, 736).expect("warmup inference");
        let t0 = std::time::Instant::now();
        let mut last_empty = true;
        for _ in 0..10 {
            let out = det.detect(&blank, 736).expect("run blank inference");
            last_empty = out.bodies.is_empty();
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        eprintln!("DirectML 736x736 infer avg: {avg_ms:.2} ms");
        assert!(last_empty);
    }
}
