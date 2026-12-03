//! Minimal configuration loader for `display_helper` (no external parser crates).

use std::fs;
use std::path::{Path, PathBuf};

/// Runtime settings for the display helper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// Destination address (`"auto"` for local discovery, or `"ip:port"`).
    pub peer_addr: String,
    /// UDP port used during automatic discovery.
    pub port: u16,
    /// Square frame side length in pixels.
    pub side: u32,
    /// Standby refresh rate in frames per second.
    pub idle_fps: u32,
    /// Active refresh rate in frames per second.
    pub target_fps: u32,
    /// JPEG 4:4:4 quality level (`50..=100`).
    pub quality: u8,
    /// Zero-based monitor index (0 = primary monitor).
    pub display: u32,
    /// Append diagnostics to `display_helper.log` next to the executable.
    pub log: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            peer_addr: "auto".to_owned(),
            port: 29736,
            side: 256,
            idle_fps: 15,
            target_fps: 30,
            quality: 90,
            display: 0,
            log: false,
        }
    }
}

impl Config {
    /// Loads `display_helper.toml` next to the executable or in CWD, then applies CLI overrides.
    pub fn load() -> Self {
        let mut cfg = Self::default();
        for path in candidate_paths() {
            if let Ok(text) = fs::read_to_string(&path) {
                cfg.apply_text(&text);
                break;
            }
        }
        cfg.apply_args(std::env::args().skip(1));
        cfg.side = cfg.side.clamp(64, 2048);
        cfg.target_fps = cfg.target_fps.clamp(1, 240);
        cfg.idle_fps = cfg.idle_fps.clamp(1, cfg.target_fps);
        cfg.quality = cfg.quality.clamp(50, 100);
        cfg
    }

    fn apply_text(&mut self, text: &str) {
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            match key {
                "peer_addr" if !val.is_empty() => self.peer_addr = val.to_owned(),
                "port" => {
                    if let Ok(n) = val.parse::<u16>() {
                        self.port = n;
                    }
                }
                "side" => {
                    if let Ok(n) = val.parse::<u32>() {
                        self.side = n;
                    }
                }
                "target_fps" => {
                    if let Ok(n) = val.parse::<u32>() {
                        self.target_fps = n;
                    }
                }
                "idle_fps" => {
                    if let Ok(n) = val.parse::<u32>() {
                        self.idle_fps = n;
                    }
                }
                "quality" => {
                    if let Ok(n) = val.parse::<u8>() {
                        self.quality = n;
                    }
                }
                "display" => {
                    if let Ok(n) = val.parse::<u32>() {
                        self.display = n;
                    }
                }
                "log" => {
                    if let Ok(b) = val.parse::<bool>() {
                        self.log = b;
                    }
                }
                _ => {}
            }
        }
    }

    fn apply_args<I: IntoIterator<Item = String>>(&mut self, args: I) {
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--peer" => {
                    if let Some(v) = iter.next() {
                        self.peer_addr = v;
                    }
                }
                "--port" => {
                    if let Some(v) = iter.next().and_then(|s| s.parse().ok()) {
                        self.port = v;
                    }
                }
                "--fps" => {
                    if let Some(v) = iter.next().and_then(|s| s.parse().ok()) {
                        self.target_fps = v;
                    }
                }
                "--idle-fps" => {
                    if let Some(v) = iter.next().and_then(|s| s.parse().ok()) {
                        self.idle_fps = v;
                    }
                }
                "--quality" => {
                    if let Some(v) = iter.next().and_then(|s| s.parse().ok()) {
                        self.quality = v;
                    }
                }
                "--side" => {
                    if let Some(v) = iter.next().and_then(|s| s.parse().ok()) {
                        self.side = v;
                    }
                }
                "--display" => {
                    if let Some(v) = iter.next().and_then(|s| s.parse().ok()) {
                        self.display = v;
                    }
                }
                "--log" => self.log = true,
                _ => {}
            }
        }
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(2);
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("display_helper.toml"));
    }
    out.push(Path::new("display_helper.toml").to_path_buf());
    out
}

#[cfg(test)]
mod tests {
    use super::Config;

    #[test]
    fn parses_config_text_and_cli_overrides() {
        let mut cfg = Config::default();
        assert_eq!(cfg.peer_addr, "auto");
        assert_eq!(cfg.idle_fps, 15);
        assert_eq!(cfg.target_fps, 30);
        cfg.apply_text(
            r#"
            # comment
            peer_addr = "10.0.0.2:30000"
            port = 29736
            side = 256
            idle_fps = 12
            target_fps = 45
            quality = 88
            display = 1
            log = true
            "#,
        );
        assert_eq!(cfg.peer_addr, "10.0.0.2:30000");
        assert_eq!(cfg.side, 256);
        assert_eq!(cfg.idle_fps, 12);
        assert_eq!(cfg.target_fps, 45);
        assert_eq!(cfg.quality, 88);
        assert_eq!(cfg.display, 1);
        assert!(cfg.log);

        cfg.apply_args([
            "--peer".into(),
            "10.0.0.5:29736".into(),
            "--idle-fps".into(),
            "20".into(),
            "--fps".into(),
            "90".into(),
            "--quality".into(),
            "92".into(),
        ]);
        assert_eq!(cfg.peer_addr, "10.0.0.5:29736");
        assert_eq!(cfg.idle_fps, 20);
        assert_eq!(cfg.target_fps, 90);
        assert_eq!(cfg.quality, 92);
        assert!(cfg.log);
    }
}
