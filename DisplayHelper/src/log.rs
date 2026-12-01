//! Optional file diagnostics for runs without a console window.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

static OUT: Mutex<Option<std::fs::File>> = Mutex::new(None);
static LAST: Mutex<String> = Mutex::new(String::new());

/// Opens `display_helper.log` next to the executable when file logging is enabled.
pub fn init(enabled: bool) {
    if !enabled {
        return;
    }
    let Some(path) = log_path() else {
        return;
    };
    if let Ok(file) = OpenOptions::new().create(true).append(true).open(path) {
        *OUT.lock().unwrap() = Some(file);
    }
}

/// Mirrors a message to the debug console and the log file, collapsing repeats.
pub fn line(args: std::fmt::Arguments<'_>) {
    if cfg!(debug_assertions) {
        println!("{args}");
    }
    let text = args.to_string();
    let mut last = LAST.lock().unwrap();
    if *last == text {
        return;
    }
    let mut out = OUT.lock().unwrap();
    if let Some(file) = out.as_mut() {
        let _ = writeln!(file, "{text}");
        let _ = file.flush();
    }
    *last = text;
}

fn log_path() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        return Some(dir.join("display_helper.log"));
    }
    Some(PathBuf::from("display_helper.log"))
}
