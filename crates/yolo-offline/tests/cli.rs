//! 从命令行入口跑一遍文件操作。所有输出只写入独立临时目录。
use std::{env, fs, path::PathBuf, process::Command};

struct TempDir(PathBuf);
impl TempDir {
    fn new(name: &str) -> Self {
        let dir = env::temp_dir().join(format!("yolo-offline-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn cli(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_yolo-offline"));
        cmd.current_dir(&self.0).env(
            "YOLO_ASSETS",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets"),
        );
        cmd
    }
    fn output(&self, args: &[&str]) -> String {
        let out = self.cli().args(args).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn local_config_and_status() {
    let dir = TempDir::new("config");
    assert_eq!(dir.output(&["cfg", "test.conf", "get", "speed"]), "100\n");
    dir.output(&["cfg", "test.conf", "set", "roi=5000", "speed=250"]);
    dir.output(&["cfg", "test.conf", "set", "smooth=10", "enable=0"]);
    assert_eq!(
        dir.output(&["cfg", "test.conf", "get"]),
        "speed=250 smooth=10 roi=1264 ads=1 enable=0\n"
    );
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    fs::write(dir.0.join("status.txt"), "run=1 fps=30 hit=1\n").unwrap();
    assert_eq!(
        dir.output(&["status", "status.txt"]),
        "运行中　帧率 30　命中 1　速度 -　平滑 -　范围 -\n"
    );
}

#[test]
fn reject_incompatible_model() {
    let dir = TempDir::new("invalid");
    let path = dir.0.join("dawan320.tflite");
    fs::write(&path, b"wrong").unwrap();
    assert!(yolo_offline::Model::open(&path).is_err());
    fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(35_599_404)
        .unwrap();
    assert!(yolo_offline::Model::open(&path).is_err());
}

#[test]
#[cfg_attr(debug_assertions, ignore = "请用 cargo test --release 完成整图计算")]
fn png_crop_to_raw_output() {
    let dir = TempDir::new("image");
    // 非方图的居中 320×320 区域应与 gradient 基准完全对应。
    image::RgbImage::from_fn(400, 320, |x, y| {
        let r = x.saturating_sub(40);
        image::Rgb([r as u8, y as u8, (r + 3 * y) as u8])
    })
    .save(dir.0.join("in.png"))
    .unwrap();
    let csv = dir.output(&[
        "infer",
        "in.png",
        "--roi",
        "320",
        "--threshold",
        "0.000005",
        "--raw",
        "raw.f32le",
    ]);
    assert!(csv.starts_with("class_id,score,left,top,right,bottom\n"));
    assert!(csv.lines().count() > 1);
    for line in csv.lines().skip(1) {
        let f = line
            .split(',')
            .map(|s| s.parse::<f32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(f.len(), 6);
        assert!((0.0..7.0).contains(&f[0]) && f[1] >= 0.000005);
        assert!(f[2] >= 40. && f[3] >= 0. && f[4] <= 360. && f[5] <= 320.);
    }
    let raw = fs::read(dir.0.join("raw.f32le")).unwrap();
    let oracle = include_bytes!("../assets/gradient.f32le");
    assert_eq!(raw.len(), oracle.len());
    for (i, (a, b)) in raw.chunks_exact(4).zip(oracle.chunks_exact(4)).enumerate() {
        let diff = (f32::from_le_bytes(a.try_into().unwrap())
            - f32::from_le_bytes(b.try_into().unwrap()))
        .abs();
        assert!(diff <= if i < 4 * 2100 { 0.02 } else { 0.0001 });
    }
}
