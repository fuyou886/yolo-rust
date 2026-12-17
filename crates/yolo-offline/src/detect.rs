//! 单张图片的预处理和输出解码。坐标原点在左上，框的右、下边界可等于图片宽高。
use super::{CANDIDATES as N, CLASSES, INPUT, OUTPUT};
use image::RgbImage;

pub const CONFIDENCE: f32 = 0.25;
pub const IOU: f32 = 0.45;
const SIDE: u32 = 320;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

impl Region {
    /// 不指定范围时取整张图。显式指定时取居中正方形，并限制在图内。
    pub fn new(width: u32, height: u32, roi: Option<u32>) -> Result<Self, &'static str> {
        if width == 0 || height == 0 || roi == Some(0) {
            return Err("图像和区域尺寸必须大于零");
        }
        let (w, h) = match roi {
            None => (width, height),
            Some(r) => {
                let side = r.min(width).min(height);
                (side, side)
            }
        };
        Ok(Self {
            left: (width - w) / 2,
            top: (height - h) / 2,
            width: w,
            height: h,
        })
    }

    pub fn extract(self, image: &RgbImage) -> Result<Vec<f32>, &'static str> {
        if self.width == 0
            || self.height == 0
            || self
                .left
                .checked_add(self.width)
                .is_none_or(|n| n > image.width())
            || self
                .top
                .checked_add(self.height)
                .is_none_or(|n| n > image.height())
        {
            return Err("图像区域越界");
        }
        // 保持原图像路径的整数下取整采样，不做半像素偏移或补边。
        let sample =
            |pos: u32, size: u32| (u64::from(pos) * u64::from(size) / u64::from(SIDE)) as u32;
        let mut input = Vec::with_capacity(INPUT);
        for y in 0..SIDE {
            let sy = self.top + sample(y, self.height);
            for x in 0..SIDE {
                let sx = self.left + sample(x, self.width);
                let rgb = image.get_pixel(sx, sy).0;
                input.extend(rgb.map(|c| f32::from(c) * (1. / 255.)));
            }
        }
        Ok(input)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Detection {
    pub class_id: usize,
    pub score: f32,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}
impl Detection {
    fn area(&self) -> f32 {
        (self.right - self.left) * (self.bottom - self.top)
    }
    fn iou(&self, other: &Self) -> f32 {
        let w = (self.right.min(other.right) - self.left.max(other.left)).max(0.);
        let h = (self.bottom.min(other.bottom) - self.top.max(other.top)).max(0.);
        let intersection = w * h;
        intersection / (self.area() + other.area() - intersection)
    }
}

/// 前四通道已经是像素单位的中心点、宽高，七个分数已经过 sigmoid。
pub fn decode(raw: &[f32], region: Region, threshold: f32) -> Result<Vec<Detection>, &'static str> {
    if raw.len() != OUTPUT {
        return Err("需要 [1,11,2100] 的输出");
    }
    if !(0.0..=1.0).contains(&threshold) {
        return Err("置信度应在 0 到 1 之间");
    }
    if region.width == 0 || region.height == 0 {
        return Err("区域为空");
    }
    let mut candidates = Vec::new();
    for i in 0..N {
        let mut score = 0.;
        let mut class_id = 0;
        for k in 0..CLASSES {
            let s = raw[(k + 4) * N + i];
            if s > score && s <= 1. {
                score = s;
                class_id = k;
            }
        }
        if score == 0. || score < threshold {
            continue;
        }
        let [cx, cy, w, h] = [raw[i], raw[N + i], raw[2 * N + i], raw[3 * N + i]];
        if ![cx, cy, w, h].iter().all(|v| v.abs() < 100_000.) {
            continue;
        }
        let clip = |z: f32| z.clamp(0., SIDE as f32);
        let (l, t, r, b) = (
            clip(cx - w * 0.5),
            clip(cy - h * 0.5),
            clip(cx + w * 0.5),
            clip(cy + h * 0.5),
        );
        if r - l < 2. || b - t < 2. {
            continue;
        }
        let px = |z: f32| region.left as f32 + z * region.width as f32 / SIDE as f32;
        let py = |z: f32| region.top as f32 + z * region.height as f32 / SIDE as f32;
        candidates.push(Detection {
            class_id,
            score,
            left: px(l),
            top: py(t),
            right: px(r),
            bottom: py(b),
        });
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = vec![];
    for candidate in candidates {
        if !kept
            .iter()
            .any(|d| d.class_id == candidate.class_id && d.iou(&candidate) > IOU)
        {
            kept.push(candidate);
        }
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pixel_order_and_sampling() {
        let img = RgbImage::from_fn(3, 1, |x, _| image::Rgb([x as u8, 0, 255]));
        let input = Region::new(3, 1, None).unwrap().extract(&img).unwrap();
        assert_eq!(input.len(), INPUT);
        assert_eq!(&input[..3], &[0., 0., 1.]);
        assert_eq!(input[106 * 3], 0.);
        assert_eq!(input[107 * 3], 1. / 255.);
        assert_eq!(input[319 * 3], 2. / 255.);
    }

    fn insert(y: &mut [f32], i: usize, class: usize, score: f32, [x, z, w, h]: [f32; 4]) {
        for (ch, v) in [x, z, w, h].into_iter().enumerate() {
            y[ch * N + i] = v;
        }
        y[(4 + class) * N + i] = score;
    }
    #[test]
    fn threshold_ties_and_class_aware_suppression() {
        let mut y = vec![0.; OUTPUT];
        let rect = [100., 100., 60., 60.];
        insert(&mut y, 0, 2, 0.7, rect);
        insert(&mut y, 10, 2, 0.9, [101., 101., 60., 60.]);
        insert(&mut y, 100, 5, 0.25, rect);
        insert(&mut y, 200, 0, 0.24999, rect);
        insert(&mut y, N - 1, 6, 0.8, [0., 0., 30., 30.]);
        y[7 * N + N - 1] = 0.8;
        let d = decode(&y, Region::new(320, 320, None).unwrap(), CONFIDENCE).unwrap();
        assert_eq!(d.iter().map(|v| v.class_id).collect::<Vec<_>>(), [2, 3, 5]);
        assert_eq!((d[0].left, d[0].score), (71., 0.9));
        assert_eq!((d[1].left, d[1].right), (0., 15.));
    }
    #[test]
    fn bad_coordinates_and_clipping() {
        let mut y = vec![0.; OUTPUT];
        for (i, x) in [f32::NAN, f32::INFINITY, 100_000., -10.]
            .into_iter()
            .enumerate()
        {
            insert(&mut y, i, 0, 0.9, [x, 5., 20., 30.]);
        }
        insert(&mut y, 9, 1, 0.99, [0., 80., 3., 4.]);
        insert(&mut y, 10, 1, 0.9, [80., 80., 2., 2.]);
        let region = Region::new(800, 600, Some(320)).unwrap();
        let d = decode(&y, region, CONFIDENCE).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!((d[0].left, d[0].top), (319., 219.));
        assert!(decode(&y[..5], region, CONFIDENCE).is_err());
        assert!(decode(&y, region, f32::NAN).is_err());
    }
    #[test]
    fn scales_back_to_non_square_image() {
        let mut y = vec![0.; OUTPUT];
        insert(&mut y, 0, 0, 1., [160., 160., 320., 320.]);
        let d = decode(&y, Region::new(640, 480, None).unwrap(), 1.).unwrap();
        assert_eq!((d[0].right, d[0].bottom), (640., 480.));
    }
}
