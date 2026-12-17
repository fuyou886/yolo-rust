//! Game process discovery (/proc/<pid>/cmdline).
pub const DEFAULT_APPS: [&str; 3] = [
    "com.garena.game.df",
    "com.tencent.tmgp.dfm",
    "com.proxima.dfm",
];

pub fn app_names() -> Vec<String> {
    match std::env::var("YOLOD_APP") {
        Ok(v) if !v.is_empty() => vec![v],
        _ => DEFAULT_APPS.iter().map(|s| s.to_string()).collect(),
    }
}
/// First PID whose cmdline[0] matches one of the game packages.
pub fn find_game() -> Option<u32> {
    let apps = app_names();
    let rd = std::fs::read_dir("/proc").ok()?;
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(pid) = name.to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(bytes) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let cmd = bytes.split(|b| *b == 0).next().unwrap_or(&[]);
        let Ok(cmd) = std::str::from_utf8(cmd) else {
            continue;
        };
        if apps.iter().any(|a| cmd == a) {
            return Some(pid);
        }
    }
    None
}