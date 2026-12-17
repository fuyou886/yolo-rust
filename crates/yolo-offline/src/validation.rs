//! 独立的 LiteRT CPU 基准由 tools/reference.py 生成。每个样本比较全部 23,100 项。
use super::{Model, CANDIDATES, INPUT, OUTPUT};
use std::{fs, io, path::Path};

#[derive(Debug)]
pub struct Comparison {
    pub sample: &'static str,
    pub max_box_error: f32,
    pub max_score_error: f32,
    pub mean_box_error: f64,
    pub mean_score_error: f64,
}

impl Comparison {
    pub fn passed(&self) -> bool {
        self.max_box_error <= 0.02 && self.max_score_error <= 0.0001
    }
}

pub fn compare(assets: &Path) -> Result<Vec<Comparison>, Box<dyn std::error::Error>> {
    let model = Model::open(assets.join("dawan320.tflite"))?;
    let mut rows = vec![];
    for sample in ["black", "gradient", "texture"] {
        let reference = fs::read(assets.join(format!("{sample}.f32le")))?;
        if reference.len() != 4 * OUTPUT {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "基准文件长度错误").into());
        }
        let data = (0..INPUT as u32)
            .map(|i| {
                let y = i / 3 / 320;
                let x = i / 3 % 320;
                let v = match sample {
                    "black" => 0,
                    "gradient" => [x, y, x + 3 * y][(i % 3) as usize],
                    _ => (i.wrapping_mul(2654435761) ^ (i >> 4)) >> 24,
                };
                (v as u8) as f32 * (1. / 255.)
            })
            .collect::<Vec<_>>();
        let actual = model.forward(&data)?;
        let mut mx = [0f32; 2];
        let mut sum = [0f64; 2];
        for (i, (a, b)) in actual.iter().zip(reference.chunks_exact(4)).enumerate() {
            let error = (a - f32::from_le_bytes(b.try_into()?)).abs();
            if !error.is_finite() {
                return Err("基准或输出包含无效值".into());
            }
            let k = usize::from(i >= CANDIDATES * 4);
            mx[k] = mx[k].max(error);
            sum[k] += f64::from(error);
        }
        rows.push(Comparison {
            sample,
            max_box_error: mx[0],
            max_score_error: mx[1],
            mean_box_error: sum[0] / (4 * CANDIDATES) as f64,
            mean_score_error: sum[1] / (OUTPUT - 4 * CANDIDATES) as f64,
        });
    }
    Ok(rows)
}
