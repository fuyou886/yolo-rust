#![forbid(unsafe_code)]
use std::{
    env,
    error::Error,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};
use yolo_offline::{
    config::Config,
    detect::{self, Region},
    status::Status,
    validation, Model, SHA256,
};

const HELP: &str = r#"yolo-offline  |  本地图片与配置工具

  yolo-offline info
  yolo-offline check
  yolo-offline infer 图片 [--roi 边长] [--threshold 分数] [--raw 新文件]
  yolo-offline cfg 配置文件 get [键]
  yolo-offline cfg 配置文件 set 键=值 ...
  yolo-offline status 状态文件 [--all]

支持 PNG、JPEG、PNM。默认按整图推理，输出 CSV，坐标为原图像素。
--roi 取居中正方形。--threshold 默认为 0.25。--raw 另存小端 f32 原始张量。
模型和基准数据放在 assets 目录。可用环境变量 YOLO_ASSETS 指定其他位置。
"#;

type Outcome = Result<(), Box<dyn Error>>;

fn assets() -> PathBuf {
    if let Some(path) = env::var_os("YOLO_ASSETS") {
        return PathBuf::from(path);
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let local = dir.join("assets");
            if local.is_dir() {
                return local;
            }
        }
    }
    if Path::new("assets/dawan320.tflite").is_file() {
        return PathBuf::from("assets");
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}

fn config_command(path: &Path, args: &[String]) -> Outcome {
    let mut cfg = Config::read(path)?;
    match args {
        [cmd] if cmd == "get" => println!("{}", cfg.line()),
        [cmd, key] if cmd == "get" => println!("{}", cfg.get(key).unwrap_or("")),
        [cmd, items @ ..] if cmd == "set" && !items.is_empty() => {
            if !items
                .iter()
                .any(|s| s.split_once('=').is_some_and(|(k, _)| cfg.get(k).is_some()))
            {
                return Err("请至少提供一个有效配置键和等号".into());
            }
            cfg.update(items);
            cfg.save(path)?;
            println!("ok");
        }
        _ => return Err("用法见 yolo-offline --help".into()),
    }
    Ok(())
}

fn infer(path: &str, args: &[String]) -> Outcome {
    let mut threshold = detect::CONFIDENCE;
    let mut roi = None;
    let mut raw_path = None;
    for pair in args.chunks(2) {
        let [k, v] = pair else {
            return Err("选项缺少参数".into());
        };
        match k.as_str() {
            "--threshold" => threshold = v.parse()?,
            "--roi" => roi = Some(v.parse()?),
            "--raw" => raw_path = Some(v),
            _ => return Err(format!("未知选项 {k}").into()),
        }
    }
    if !(0.0..=1.0).contains(&threshold) {
        return Err("分数必须在 0 到 1 之间".into());
    }
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let img = reader.decode()?.to_rgb8();
    let region = Region::new(img.width(), img.height(), roi)?;
    let input = region.extract(&img)?;
    let model = Model::open(assets().join("dawan320.tflite"))?;
    let raw = model.forward(&input)?;
    let detections = detect::decode(&raw, region, threshold)?;
    if let Some(output) = raw_path {
        let mut file = io::BufWriter::new(fs::File::create_new(output)?);
        for v in &raw {
            file.write_all(&v.to_le_bytes())?;
        }
        file.flush()?;
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "class_id,score,left,top,right,bottom")?;
    for d in &detections {
        writeln!(
            out,
            "{},{:.8},{:.3},{:.3},{:.3},{:.3}",
            d.class_id, d.score, d.left, d.top, d.right, d.bottom
        )?;
    }
    out.flush()?;
    eprintln!(
        "{}×{}，区域 {}×{}，保留 {} 个框",
        img.width(),
        img.height(),
        region.width,
        region.height,
        detections.len()
    );
    Ok(())
}

fn run() -> Outcome {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [] => print!("{HELP}"),
        [cmd] if ["--help", "help", "-h"].contains(&cmd.as_str()) => print!("{HELP}"),
        [cmd] if cmd == "info" => {
            let f = assets().join("dawan320.tflite");
            Model::open(&f)?;
            println!("{}\nSHA-256 {SHA256}\n输入 FLOAT32 [1, 320, 320, 3] RGB\n输出 FLOAT32 [1, 11, 2100] cx cy w h + 7 个分数\n549 个张量，333 个算子，16 种类型，Rust CPU",f.display());
        }
        [cmd] if cmd == "check" => {
            let checks = validation::compare(&assets())?;
            println!("样本      坐标最大绝对误差    分数最大绝对误差");
            for r in &checks {
                println!(
                    "{:10}  {:12.6e}    {:12.6e}    {}",
                    r.sample,
                    r.max_box_error,
                    r.max_score_error,
                    if r.passed() { "通过" } else { "失败" }
                );
            }
            if checks.iter().any(|r| !r.passed()) {
                return Err("数值误差超过容差".into());
            }
        }
        [cmd, path, rest @ ..] if cmd == "infer" => infer(path, rest)?,
        [cmd, path, rest @ ..] if cmd == "cfg" => config_command(Path::new(path), rest)?,
        [cmd, path, rest @ ..] if cmd == "status" && (rest.is_empty() || rest == ["--all"]) => {
            let text = fs::read_to_string(path)?;
            let status = Status::parse(&text);
            println!("{}", status.summary());
            if !rest.is_empty() {
                for (k, v) in status.fields() {
                    println!("{k}={v}");
                }
            }
        }
        _ => return Err("参数错误，运行 yolo-offline --help 查看用法".into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("错误：{err}");
            ExitCode::FAILURE
        }
    }
}
