//! TOML runtime configuration for `pc2_controller`.

use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Config {
    pub network: NetworkConfig,
    pub conditioning: ConditioningConfig,
    pub detection: DetectionConfig,
    pub memory: MemoryConfig,
    pub curve: CurveConfig,
    pub makcu: MakcuConfig,
    pub diagnostics: DiagnosticsConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct NetworkConfig {
    pub listen_addr: String,
    pub side: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct ConditioningConfig {
    pub sharpen: f32,
    pub contrast: f32,
    pub saturation: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct DetectionConfig {
    pub model_path: String,
    pub latency_profiles: bool,
    pub base_conf: f32,
    pub relaxed_conf: f32,
    pub relax_frames: u32,
    pub infer_threads: usize,
    pub head_frac: f32,
    pub torso_frac: f32,
    pub legs_frac: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    pub history_len: usize,
    pub miss_expire_frames: u32,
    pub kill_lock_frames: u32,
    pub dead_lock_frames: u32,
    pub step_up_ms: u64,
    pub max_acquire_px: f32,
    pub init_counts_per_px: f32,
    pub fixed_counts_per_px: Option<[f32; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct CurveConfig {
    pub commitment_ms: u32,
    pub seed_hfov_deg: f32,
    pub deadband_enter_px: f32,
    pub deadband_exit_px: f32,
    pub lead_ms: f32,
    pub max_lead_px: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct MakcuConfig {
    pub port: String,
    pub gate_button: String,
    /// Native physical mouse X/Y passthrough scale percentage via Medius LOCK (1..=255, 100 = 1:1).
    pub mouse_scale: i16,
    /// Optional forced HID polling rate in Hz (0 = mouse native bInterval, 1..=1000 = override).
    pub force_poll_hz: u16,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct DiagnosticsConfig {
    pub enabled: bool,
    pub refresh_ms: u64,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            listen_addr: "0.0.0.0:29736".to_owned(),
            side: 736,
        }
    }
}

impl Default for ConditioningConfig {
    fn default() -> Self {
        Self {
            sharpen: 0.25,
            contrast: 1.15,
            saturation: 1.22,
        }
    }
}

impl Default for DetectionConfig {
    fn default() -> Self {
        Self {
            model_path: "model/detector_640.onnx".to_owned(),
            latency_profiles: true,
            base_conf: 0.32,
            relaxed_conf: 0.28,
            relax_frames: 8,
            infer_threads: 2,
            head_frac: 0.14,
            torso_frac: 0.34,
            legs_frac: 0.72,
        }
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            history_len: 10,
            miss_expire_frames: 6,
            kill_lock_frames: 12,
            dead_lock_frames: 5,
            step_up_ms: 175,
            max_acquire_px: 320.0,
            init_counts_per_px: 1.15,
            fixed_counts_per_px: None,
        }
    }
}

impl Default for CurveConfig {
    fn default() -> Self {
        Self {
            commitment_ms: 8,
            seed_hfov_deg: 83.0,
            deadband_enter_px: 1.5,
            deadband_exit_px: 2.75,
            lead_ms: 20.0,
            max_lead_px: 24.0,
        }
    }
}

impl Default for MakcuConfig {
    fn default() -> Self {
        Self {
            port: "auto".to_owned(),
            gate_button: "right".to_owned(),
            mouse_scale: 100,
            force_poll_hz: 0,
        }
    }
}

impl Default for DiagnosticsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            refresh_ms: 500,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            network: NetworkConfig::default(),
            conditioning: ConditioningConfig::default(),
            detection: DetectionConfig::default(),
            memory: MemoryConfig::default(),
            curve: CurveConfig::default(),
            makcu: MakcuConfig::default(),
            diagnostics: DiagnosticsConfig::default(),
        }
    }
}

impl Config {
    /// Loads `pc2.toml` next to the binary or in CWD, falling back to safe defaults.
    pub fn load() -> (Self, Option<PathBuf>) {
        let mut candidates = Vec::with_capacity(2);
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            candidates.push(dir.join("pc2.toml"));
        }
        candidates.push(Path::new("pc2.toml").to_path_buf());

        for path in candidates {
            if let Ok(raw) = fs::read_to_string(&path) {
                match toml::from_str::<Self>(&raw) {
                    Ok(mut cfg) => {
                        cfg.clamp();
                        return (cfg, Some(path));
                    }
                    Err(e) => {
                        eprintln!("Invalid config in {}: {e}; using defaults", path.display());
                        break;
                    }
                }
            }
        }
        let mut def = Self::default();
        def.clamp();
        (def, None)
    }

    /// Resolves a relative asset path first next to `pc2.toml` / exe, then CWD.
    pub fn resolve_path(&self, rel: &str, config_path: Option<&Path>) -> PathBuf {
        let p = Path::new(rel);
        if p.is_absolute() && p.exists() {
            return p.to_path_buf();
        }
        if let Some(cfg_dir) = config_path.and_then(|cp| cp.parent()) {
            let joined = cfg_dir.join(p);
            if joined.exists() {
                return joined;
            }
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let joined = dir.join(p);
            if joined.exists() {
                return joined;
            }
        }
        p.to_path_buf()
    }

    fn clamp(&mut self) {
        self.network.side = self.network.side.clamp(64, 2048);
        self.conditioning.sharpen = self.conditioning.sharpen.clamp(0.0, 1.0);
        self.conditioning.contrast = self.conditioning.contrast.clamp(0.5, 2.0);
        self.conditioning.saturation = self.conditioning.saturation.clamp(0.0, 2.5);
        self.detection.base_conf = self.detection.base_conf.clamp(0.05, 0.95);
        self.detection.relaxed_conf = self
            .detection
            .relaxed_conf
            .clamp(0.05, self.detection.base_conf);
        self.detection.infer_threads = self.detection.infer_threads.clamp(1, 16);
        self.memory.history_len = self.memory.history_len.clamp(2, 32);
        self.memory.init_counts_per_px = self.memory.init_counts_per_px.clamp(0.1, 10.0);
        if let Some(scale) = self.memory.fixed_counts_per_px {
            assert!(
                scale.into_iter().all(|axis| axis.is_finite() && axis > 0.0),
                "fixed_counts_per_px needs positive finite X and Y values"
            );
        }
        self.curve.deadband_enter_px = self.curve.deadband_enter_px.clamp(0.0, 16.0);
        self.curve.deadband_exit_px =
            self.curve.deadband_exit_px.clamp(self.curve.deadband_enter_px, 24.0);
        self.curve.lead_ms = self.curve.lead_ms.clamp(0.0, 100.0);
        self.curve.max_lead_px = self.curve.max_lead_px.clamp(0.0, 100.0);
        self.curve.commitment_ms = match self.curve.commitment_ms {
            8 | 16 | 32 => self.curve.commitment_ms,
            _ => CurveConfig::default().commitment_ms,
        };
        self.curve.seed_hfov_deg = self.curve.seed_hfov_deg.clamp(30.0, 140.0);
        self.makcu.mouse_scale = self.makcu.mouse_scale.clamp(1, 255);
        self.makcu.force_poll_hz = self.makcu.force_poll_hz.min(1000);
        self.diagnostics.refresh_ms = self.diagnostics.refresh_ms.clamp(100, 5000);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_makcu_toml_uses_neutral_defaults_and_clamps_bounds() {
        let mut cfg: Config = toml::from_str(
            r#"
            [makcu]
            port = "COM3"
            gate_button = "side1"
            "#,
        )
        .expect("parse legacy makcu config");
        cfg.clamp();
        assert_eq!(cfg.makcu.port, "COM3");
        assert_eq!(cfg.makcu.gate_button, "side1");
        assert_eq!(cfg.makcu.mouse_scale, 100);
        assert_eq!(cfg.makcu.force_poll_hz, 0);

        let mut clamped: Config = toml::from_str(
            r#"
            [makcu]
            mouse_scale = -10
            force_poll_hz = 4000
            "#,
        )
        .expect("parse out-of-range makcu config");
        clamped.clamp();
        assert_eq!(clamped.makcu.mouse_scale, 1);
        assert_eq!(clamped.makcu.force_poll_hz, 1000);
    }
}
