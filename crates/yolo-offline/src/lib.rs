#![forbid(unsafe_code)]
//! 附件中 320x320 模型的固定计算图。只接受本地文件和传入的图像数据。
mod graph;
mod kernels;
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};
pub const INPUT: usize = 320 * 320 * 3;
pub const CANDIDATES: usize = 2100;
pub const CLASSES: usize = 7;
pub const OUTPUT: usize = (4 + CLASSES) * CANDIDATES;
pub const SHA256: &str = "7cb66fdf65a66af6426661ff29e50c29b7722289f2295c4c17672c4fde9722e6";

pub struct Model(Vec<u8>);
impl Model {
    /// 图中写死的参数偏移只适配这个文件。先检查大小和完整摘要。
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        if fs::metadata(path)?.len() != 35_599_404 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "需要原始的 dawan320.tflite（35,599,404 字节）",
            ));
        }
        let data = fs::read(path)?;
        if format!("{:x}", Sha256::digest(&data)) != SHA256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "模型 SHA-256 不匹配，已停止读取权重",
            ));
        }
        Ok(Self(data))
    }
    /// 输入布局 [1,320,320,3]。输出布局 [1,11,2100]，同一通道连续。
    pub fn forward(&self, images: &[f32]) -> Result<Vec<f32>, &'static str> {
        if images.len() != INPUT || !images.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err("需要 320×320 RGB 输入，每项是 [0,1] 的有限浮点数");
        }
        let y = graph::forward(&self.0, images);
        if y.len() != OUTPUT || !y.iter().all(|v| v.is_finite()) {
            return Err("模型输出异常");
        }
        Ok(y)
    }
}
pub mod config;
pub mod detect;
pub mod status;
pub mod validation;
