//! yolod — screen capture -> `yolo-offline` pure-Rust graph -> touch aim.
//!
//! Detection core: `yolo-offline` (fixed 333-op graph of dawan320.tflite,
//! SHA-256 checked weights, Rust CPU forward, ROI preprocessing, decode/NMS).
//! Steering: our `paradise-sdk` wrappers (`touch_init/down/move/up`).
//!
//!   argc modes : --check <model> (8-pass forward self-test), --daemon, [model]
//!   config     : <base>/config.conf  (speed/smooth/roi/ads/enable/boot)
//!   status     : <base>/status.txt   (run/fps/hit/speed/smooth/roi/ads/rot/ori...)
//!   diag       : <base>/diag.log     ("HH:MM:SS.mmm msg")
//!   base       : dirname(dirname(readlink(/proc/self/exe)))
//!   game       : /proc/<pid>/cmdline in {com.garena.game.df, com.tencent.tmgp.dfm,
//!                com.proxima.dfm} or $YOLOD_APP
pub mod alog;
pub mod capture;
pub mod config;
pub mod control;
pub mod game;
pub mod status;
pub mod touch;

#[cfg(target_os = "android")]
use std::ffi::{c_char, c_int};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use config::Config;
use paradise_sdk::Driver;
use status::Status;
use yolo_offline::detect::{self, Detection, Region};
use yolo_offline::{Model, INPUT};

pub const DEFAULT_MODEL: &str = "/data/local/tmp/yolod/dawan320.tflite";
pub const MODEL_DIR: &str = "/data/local/tmp/yolod";
pub const THRESHOLD: f32 = detect::CONFIDENCE; // 0.25
pub struct Paths {
    pub base: PathBuf,
    pub config: PathBuf,
    pub status: PathBuf,
    pub diag: PathBuf,
}
static CFG: OnceLock<Mutex<Config>> = OnceLock::new();
static STAT: OnceLock<Mutex<Status>> = OnceLock::new();
static RUNNING: AtomicBool = AtomicBool::new(true);
static QUIT: AtomicBool = AtomicBool::new(false);
extern "C" {
    fn geteuid() -> u32;
}
#[cfg(target_os = "android")]
fn sysprop(name: &str) -> String {
    extern "C" {
        fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
    }
    let Ok(c) = std::ffi::CString::new(name) else {
        return String::new();
    };
    let mut buf = [0 as c_char; 128];
    let n = unsafe { __system_property_get(c.as_ptr(), buf.as_mut_ptr()) };
    if n <= 0 {
        return String::new();
    }
    let bytes: Vec<u8> = buf[..n as usize].iter().map(|b| *b as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
#[cfg(not(target_os = "android"))]
fn sysprop(_name: &str) -> String {
    String::new()
}
fn diag(paths: &Paths, msg: &str) {
    status::diag(&paths.diag, msg);
    alog::log(msg);
}
fn make_paths() -> Paths {
    let base = std::fs::read_link("/proc/self/exe")
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .and_then(|bin| bin.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("/data/adb/modules/yolo"));
    Paths {
        config: base.join("config.conf"),
        status: base.join("status.txt"),
        diag: base.join("diag.log"),
        base,
    }
}
/// Detection nearest to the screen centre (L1), centre in frame pixels.
fn pick_target(dets: &[Detection], cx: f32, cy: f32) -> Option<(f32, f32)> {
    let mut best: Option<(f32, f32, f32)> = None;
    for d in dets {
        let x = (d.left + d.right) * 0.5;
        let y = (d.top + d.bottom) * 0.5;
        let dist = (x - cx).abs() + (y - cy).abs();
        if best.map_or(true, |b| dist < b.2) {
            best = Some((x, y, dist));
        }
    }
    best.map(|b| (b.0, b.1))
}
pub fn run() -> ! {
    if unsafe { geteuid() } != 0 {
        eprintln!("Root required");
        std::process::exit(77);
    }
    let paths = make_paths();
    let args: Vec<String> = std::env::args().collect();
    // --check <model>: 8 forward passes, exit 0 only if all succeed.
    if args.len() == 3 && args[1] == "--check" {
        check_mode(&paths, &args[2]);
    }
    let mut daemon = false;
    let mut model = DEFAULT_MODEL.to_string();
    for a in args.iter().skip(1) {
        if a == "--daemon" {
            daemon = true;
        } else {
            model = a.clone();
        }
    }
    let dev = format!(
        "dev model={} android={} sdk={} hw={} soc={}",
        model,
        sysprop("ro.build.version.release"),
        sysprop("ro.build.version.sdk"),
        sysprop("ro.hardware"),
        sysprop("ro.soc.model"),
    );
    diag(&paths, &dev);
    // paradise-driver object via libparadise_api.a (ctor installs the fd).
    let driver = Driver::install();
    if driver.is_some() {
        diag(&paths, "paradise sdk connected");
    } else {
        diag(&paths, "paradise driver not available");
    }
    let cfg = Config::load(&paths.config);
    let _ = CFG.set(Mutex::new(cfg));
    let _ = STAT.set(Mutex::new(Status {
        run: 1,
        speed: cfg.speed,
        smooth: cfg.smooth,
        roi: cfg.roi,
        ads: cfg.ads as i32,
        ..Default::default()
    }));
    let ctl_paths = make_paths();
    std::thread::spawn(move || control_loop(&ctl_paths));
    println!("start model={model} backend=rust-cpu");
    let _ = std::fs::create_dir_all(MODEL_DIR);
    if daemon {
        let mut was_present = false;
        loop {
            if QUIT.load(Ordering::Relaxed) {
                break;
            }
            let present = game::find_game().is_some();
            if present != was_present {
                diag(
                    &paths,
                    if present {
                        "game start"
                    } else {
                        "game stop"
                    },
                );
                was_present = present;
            }
            if present {
                RUNNING.store(true, Ordering::Relaxed);
                session(&paths, &model, driver.as_ref(), true);
                RUNNING.store(false, Ordering::Relaxed);
            } else {
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    } else {
        session(&paths, &model, driver.as_ref(), false);
    }
    if let Some(st) = STAT.get() {
        if let Ok(mut s) = st.lock() {
            s.run = 0;
            status::write_status(&paths.status, &s);
        }
    }
    std::process::exit(0);
}
fn control_loop(paths: &Paths) {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    for line in stdin.lock().lines().map_while(Result::ok) {
        let mut cfg = CFG.get().map(|m| *m.lock().unwrap()).unwrap_or_default();
        match control::parse(&line, &mut cfg) {
            control::Cmd::Start => {
                RUNNING.store(true, Ordering::Relaxed);
                println!("start");
                diag(paths, "console start");
            }
            control::Cmd::Stop => {
                RUNNING.store(false, Ordering::Relaxed);
                println!("stop");
                diag(paths, "console stop");
            }
            control::Cmd::Quit => {
                QUIT.store(true, Ordering::Relaxed);
                println!("quit");
                std::process::exit(0);
            }
            control::Cmd::Help => print!("{}", control::USAGE),
            control::Cmd::Stat => {
                let st = STAT
                    .get()
                    .and_then(|m| m.lock().ok().map(|v| *v))
                    .unwrap_or_default();
                print!("{}", control::format_stat(&st));
            }
            control::Cmd::Speed(_)
            | control::Cmd::Smooth(_)
            | control::Cmd::Ads(_)
            | control::Cmd::Roi(_) => {
                if let Some(m) = CFG.get() {
                    if let Ok(mut c) = m.lock() {
                        *c = cfg;
                        c.clamp();
                    }
                }
            }
            control::Cmd::Unknown => {}
        }
        if QUIT.load(Ordering::Relaxed) {
            break;
        }
    }
}
fn fallback_region() -> Region {
    Region::new(320, 320, None).expect("320x320")
}
fn check_mode(paths: &Paths, model: &str) -> ! {
    let m = match Model::open(model) {
        Ok(m) => m,
        Err(e) => {
            diag(paths, &format!("model open fail: {e}"));
            eprintln!("engine init fail: {e}");
            std::process::exit(2);
        }
    };
    // Try a real frame first; without capture the check runs on a zero image.
    let (region, input) = match capture::screencap() {
        Ok(f) => {
            let ori = capture::display_rotation();
            let rot = capture::rotate(&f, ori);
            let img = capture::to_rgb(&rot);
            match Region::new(rot.w, rot.h, Some(400))
                .and_then(|r| r.extract(&img).map(|v| (r, v)))
            {
                Ok(x) => x,
                Err(_) => (fallback_region(), vec![0f32; INPUT]),
            }
        }
        Err(_) => (fallback_region(), vec![0f32; INPUT]),
    };
    let t0 = Instant::now();
    let mut ok = 0i32;
    for _ in 0..8 {
        if let Ok(raw) = m.forward(&input) {
            if detect::decode(&raw, region, THRESHOLD).is_ok() {
                ok += 1;
            }
        }
    }
    println!(
        "capture=screencap backend=rust-cpu dims=320x320 decoded={}/8 elapsed_us={}",
        ok,
        t0.elapsed().as_micros()
    );
    std::process::exit(if ok == 8 { 0 } else { 5 });
}
fn session(paths: &Paths, model_path: &str, driver: Option<&Driver>, daemon: bool) {
    let mut first: Option<capture::Frame> = None;
    for _ in 0..3 {
        match capture::screencap() {
            Ok(f) => {
                first = Some(f);
                break;
            }
            Err(_) => {
                diag(paths, "cap init fail retry");
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
    let Some(frame) = first else {
        diag(paths, "cap init fail");
        return;
    };
    let ori = capture::display_rotation();
    diag(
        paths,
        &format!("cap ok display={}x{} ori={}", frame.w, frame.h, ori),
    );
    // Model init with retry (SHA-256 is checked by yolo-offline::Model::open).
    let model = loop {
        if QUIT.load(Ordering::Relaxed) {
            return;
        }
        if daemon && game::find_game().is_none() {
            return;
        }
        match Model::open(model_path) {
            Ok(m) => {
                diag(paths, "yolo-offline model loaded");
                break m;
            }
            Err(e) => {
                diag(paths, &format!("engine init fail retry: {e}"));
                std::thread::sleep(Duration::from_millis(5000));
            }
        }
    };
    let mut aim = touch::TouchAim::default();
    let mut stat = Status {
        run: 1,
        dims_w: 320,
        dims_h: 320,
        ori,
        rot: ori,
        ..Default::default()
    };
    let mut last_status = Instant::now();
    let mut last_cfg = Instant::now();
    let mut last_game = Instant::now();
    let mut last_tick = Instant::now();
    let mut frames = 0i32;
    let mut hits = 0i32;
    loop {
        if QUIT.load(Ordering::Relaxed) {
            break;
        }
        if !RUNNING.load(Ordering::Relaxed) {
            aim.reset(driver);
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }
        if daemon && last_game.elapsed() >= Duration::from_millis(500) {
            last_game = Instant::now();
            if game::find_game().is_none() {
                break;
            }
        }
        if last_cfg.elapsed() >= Duration::from_millis(250) {
            last_cfg = Instant::now();
            if let Some(m) = CFG.get() {
                if let Ok(mut c) = m.lock() {
                    c.reload(&paths.config);
                }
            }
        }
        let cfg = CFG.get().map(|m| *m.lock().unwrap()).unwrap_or_default();

        let tick_now = Instant::now();
        let gap = tick_now.duration_since(last_tick).as_micros() as i32;
        if gap > stat.gap_max_us {
            stat.gap_max_us = gap;
        }
        last_tick = tick_now;
        let t_cap = Instant::now();
        let frame = match capture::screencap() {
            Ok(f) => f,
            Err(_) => {
                diag(paths, "grab fail");
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        let cap_us = t_cap.elapsed().as_micros() as i32;
        stat.capture_avg_us = if stat.capture_avg_us == 0 {
            cap_us
        } else {
            (stat.capture_avg_us * 7 + cap_us) / 8
        };
        let rot = capture::rotate(&frame, ori);
        let img = capture::to_rgb(&rot);
        let region = match Region::new(rot.w, rot.h, Some(cfg.roi.max(1) as u32)) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let input = match region.extract(&img) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let age = t_cap.elapsed().as_micros() as i32;
        if age > stat.age_max_us {
            stat.age_max_us = age;
        }
        let t_inf = Instant::now();
        let raw = match model.forward(&input) {
            Ok(v) => v,
            Err(_) => {
                diag(paths, "Inference failed");
                continue;
            }
        };
        let inf_us = t_inf.elapsed().as_micros() as i32;
        stat.detect_calls += 1;
        if inf_us > stat.detect_max_us {
            stat.detect_max_us = inf_us;
        }
        let dets = match detect::decode(&raw, region, THRESHOLD) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let tgt = pick_target(&dets, rot.w as f32 * 0.5, rot.h as f32 * 0.5);
        let aimed = aim.step(tgt, &cfg, rot.w, rot.h, driver);
        if aimed {
            hits += 1;
        }
        frames += 1;
        if tick_now.elapsed().as_micros() > 16_666 {
            stat.over_budget += 1;
        }
        if last_status.elapsed() >= Duration::from_secs(1) {
            last_status = Instant::now();
            stat.fps = frames;
            stat.hit = hits;
            stat.speed = cfg.speed;
            stat.smooth = cfg.smooth;
            stat.roi = cfg.roi;
            stat.ads = cfg.ads as i32;
            stat.run = 1;
            frames = 0;
            hits = 0;
            status::write_status(&paths.status, &stat);
            if let Some(m) = STAT.get() {
                if let Ok(mut s) = m.lock() {
                    *s = stat;
                }
            }
            stat.gap_max_us = 0;
            stat.age_max_us = 0;
            stat.over_budget = 0;
            stat.detect_max_us = 0;
        }
    }
    aim.reset(driver);
    stat.run = 0;
    stat.fps = 0;
    status::write_status(&paths.status, &stat);
}