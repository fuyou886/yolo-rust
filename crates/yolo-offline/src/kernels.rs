//! 只实现附件运算图中实际出现的参数组合。张量为连续的 f32 数组。
//! 单批卷积采用 NHWC 输入、OHWI 权重。所有维度均由已核验模型生成。

pub(super) fn coefficients(data: &[u8], offset: usize, n: usize) -> Vec<f32> {
    data[offset..offset + 4 * n]
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

pub(super) fn pad(x: &[f32], [h, w, c]: [usize; 3]) -> Vec<f32> {
    let stride = (w + 2) * c;
    let mut out = vec![0.; (h + 2) * stride];
    for (r, row) in x.chunks_exact(w * c).enumerate() {
        let i = (r + 1) * stride + c;
        out[i..i + row.len()].copy_from_slice(row);
    }
    out
}

// 将输出通道分成 16 个一组，让普通 Rust 循环也能由编译器向量化。
const LANES: usize = 16;
fn pack(weights: &[f32], patch_len: usize) -> Vec<[f32; LANES]> {
    let mut packed = vec![[0.; LANES]; weights.len() / LANES];
    for (o, row) in weights.chunks_exact(patch_len).enumerate() {
        let start = (o / LANES) * patch_len;
        for (k, &w) in row.iter().enumerate() {
            packed[start + k][o % LANES] = w;
        }
    }
    packed
}

fn project(patch: &[f32], packed: &[[f32; LANES]], bias: &[f32], out: &mut [f32]) {
    for ((block, b), dst) in packed
        .chunks_exact(patch.len())
        .zip(bias.chunks_exact(LANES))
        .zip(out.chunks_exact_mut(LANES))
    {
        let mut sums: [f32; LANES] = b.try_into().unwrap();
        for (&v, row) in patch.iter().zip(block) {
            for j in 0..LANES {
                sums[j] += v * row[j];
            }
        }
        dst.copy_from_slice(&sums);
    }
}

pub(super) fn conv(
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    [h, w, c]: [usize; 3],
    k: usize,
    stride: usize,
) -> Vec<f32> {
    // 步长 1 的 3x3 采用 SAME。步长 2 的卷积在图中已显式补零，采用 VALID。
    let buffer;
    let (src, h, w) = if k == 3 && stride == 1 {
        buffer = pad(x, [h, w, c]);
        (&buffer[..], h + 2, w + 2)
    } else {
        (x, h, w)
    };
    let oh = (h - k) / stride + 1;
    let ow = (w - k) / stride + 1;
    let channels = bias.len();
    let n = k * k * c;
    assert_eq!(weights.len(), n * channels);
    let mut out = vec![0.; oh * ow * channels];
    if channels % LANES != 0 {
        // 7 类输出和 DFL 的 1 通道投影均为 1x1。
        assert_eq!((k, stride), (1, 1));
        for (pixel, dst) in src.chunks_exact(c).zip(out.chunks_exact_mut(channels)) {
            for ((d, row), b) in dst.iter_mut().zip(weights.chunks_exact(c)).zip(bias) {
                *d = pixel.iter().zip(row).fold(*b, |s, (x, w)| s + x * w);
            }
        }
        return out;
    }
    let packed = pack(weights, n);
    if k == 1 {
        for (pixel, dst) in src.chunks_exact(c).zip(out.chunks_exact_mut(channels)) {
            project(pixel, &packed, bias, dst);
        }
    } else {
        let mut patch = vec![0.; n];
        for (pos, dst) in out.chunks_exact_mut(channels).enumerate() {
            let start = ((pos / ow) * w + pos % ow) * stride * c;
            for (r, row) in patch.chunks_exact_mut(k * c).enumerate() {
                let i = start + r * w * c;
                row.copy_from_slice(&src[i..i + k * c]);
            }
            project(&patch, &packed, bias, dst);
        }
    }
    out
}

pub(super) fn depthwise(
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    [h, w, c]: [usize; 3],
) -> Vec<f32> {
    let padded = pad(x, [h, w, c]);
    let mut out = bias.repeat(h * w);
    for (i, pixel) in out.chunks_exact_mut(c).enumerate() {
        let start = (i / w * (w + 2) + i % w) * c;
        for (j, kernel) in weights.chunks_exact(c).enumerate() {
            let p = start + (j / 3 * (w + 2) + j % 3) * c;
            for ((d, a), b) in pixel.iter_mut().zip(&padded[p..p + c]).zip(kernel) {
                *d += a * b;
            }
        }
    }
    out
}

pub(super) fn logistic(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| 1. / (1. + (-v).exp())).collect()
}

/// 图里的广播只沿末尾连续维度重复，例如每个像素共享一组偏置。
pub(super) fn pair(x: &[f32], y: &[f32], f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
    x.iter()
        .zip(y.iter().cycle())
        .map(|(&a, &b)| f(a, b))
        .collect()
}

pub(super) fn split<const N: usize>(x: &[f32], widths: [usize; N]) -> [Vec<f32>; N] {
    let full: usize = widths.iter().sum();
    let mut out = widths.map(|n| Vec::with_capacity(x.len() / full * n));
    for row in x.chunks_exact(full) {
        let mut start = 0;
        for (part, width) in out.iter_mut().zip(widths) {
            part.extend_from_slice(&row[start..start + width]);
            start += width;
        }
    }
    out
}

pub(super) fn concat(xs: &[&[f32]], outer: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(xs.iter().map(|a| a.len()).sum());
    for row in 0..outer {
        for x in xs {
            let n = x.len() / outer;
            out.extend_from_slice(&x[row * n..(row + 1) * n]);
        }
    }
    out
}

pub(super) fn pool5(x: &[f32], [h, w, c]: [usize; 3]) -> Vec<f32> {
    let mut out = vec![f32::NEG_INFINITY; x.len()];
    for (i, pixel) in out.chunks_exact_mut(c).enumerate() {
        let (y, z) = (i / w, i % w);
        for r in y.saturating_sub(2)..(y + 3).min(h) {
            for col in z.saturating_sub(2)..(z + 3).min(w) {
                let a = (r * w + col) * c;
                for (d, &v) in pixel.iter_mut().zip(&x[a..a + c]) {
                    *d = d.max(v)
                }
            }
        }
    }
    out
}

pub(super) fn transpose(x: &[f32], shape: [usize; 4], perm: [usize; 4]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    let sizes = perm.map(|i| shape[i]);
    let steps = perm.map(|i| shape[i + 1..].iter().product::<usize>());
    for a in 0..sizes[0] {
        for b in 0..sizes[1] {
            for c in 0..sizes[2] {
                let start = a * steps[0] + b * steps[1] + c * steps[2];
                for d in 0..sizes[3] {
                    out.push(x[start + d * steps[3]]);
                }
            }
        }
    }
    out
}

/// 注意力层的两种乘法分别是 XᵀY 和 XYᵀ，输出的末维均为 100。
pub(super) fn batch_matmul(
    x: &[f32],
    y: &[f32],
    [groups, rows, cols]: [usize; 3],
    transpose_x: bool,
) -> Vec<f32> {
    let (m, k) = if transpose_x {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let n = y.len() / (groups * k);
    let mut out = vec![0.; groups * m * n];
    for g in 0..groups {
        let a = &x[g * m * k..];
        let b = &y[g * k * n..];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.;
                for p in 0..k {
                    acc += if transpose_x {
                        a[p * m + r] * b[p * n + c]
                    } else {
                        a[r * k + p] * b[c * k + p]
                    };
                }
                out[(g * m + r) * n + c] = acc;
            }
        }
    }
    out
}

pub(super) fn softmax(x: &[f32], last: usize) -> Vec<f32> {
    let mut out = x.to_owned();
    for row in out.chunks_exact_mut(last) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row {
            *v /= sum;
        }
    }
    out
}

pub(super) fn upsample2(x: &[f32], [h, w, c]: [usize; 3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(h * w * c * 4);
    for row in x.chunks_exact(w * c) {
        for _ in 0..2 {
            for pixel in row.chunks_exact(c) {
                out.extend_from_slice(pixel);
                out.extend_from_slice(pixel);
            }
        }
    }
    out
}
