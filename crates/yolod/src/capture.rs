//! Screen capture (screencap pipe) + frame helpers for the offline core.
//!
//! The offline crate (`yolo-offline`) takes an `image::RgbImage` and a
//! centered-square `Region`; this module only feeds it frames.
//!
//! screencap raw stream: [u32 width][u32 height][u32 format] + w*h*4 bytes
//! (format 1 = RGBA_8888, 2 = RGBX_8888).
use image::RgbImage;
use std::io::Read;
use std::process::{Command, Stdio};
#[derive(Clone)]
pub struct Frame {
    pub w: u32,
    pub h: u32,
    /// RGBA_8888, row major, w*h*4 bytes.
    pub data: Vec<u8>,
}
pub fn screencap() -> Result<Frame, String> {
    let mut child = Command::new("/system/bin/screencap")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn: {e}"))?;
    let mut out = Vec::new();
    if let Some(mut so) = child.stdout.take() {
        so.read_to_end(&mut out).map_err(|e| format!("read: {e}"))?;
    }
    let st = child.wait().map_err(|e| format!("wait: {e}"))?;
    if !st.success() {
        return Err(format!("screencap exit {:?}", st.code()));
    }
    if out.len() < 12 {
        return Err("short header".into());
    }
    let w = u32::from_le_bytes([out[0], out[1], out[2], out[3]]);
    let h = u32::from_le_bytes([out[4], out[5], out[6], out[7]]);
    let fmt = u32::from_le_bytes([out[8], out[9], out[10], out[11]]);
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return Err(format!("bad dims {w}x{h}"));
    }
    let need = 12usize
        .checked_add((w as usize).saturating_mul(h as usize).saturating_mul(4))
        .ok_or("size overflow")?;
    if out.len() < need {
        return Err(format!("short body {} < {need}", out.len()));
    }
    if fmt != 1 && fmt != 2 {
        return Err(format!("unsupported format {fmt}"));
    }
    let data = out[12..need].to_vec();
    Ok(Frame { w, h, data })
}
/// Display rotation from SurfaceFlinger state, as ROTATION_* index 0..3.
pub fn display_rotation() -> i32 {
    let out = Command::new("/system/bin/sh")
        .arg("-c")
        .arg("dumpsys window displays 2>/dev/null | grep -m1 -o 'mCurrentRotation=ROTATION_[0-9]*'")
        .output();
    if let Ok(o) = out {
        let s = String::from_utf8_lossy(&o.stdout);
        for (pat, v) in [
            ("ROTATION_0", 0),
            ("ROTATION_90", 1),
            ("ROTATION_180", 2),
            ("ROTATION_270", 3),
        ] {
            if s.contains(pat) {
                return v;
            }
        }
    }
    0
}
/// Rotate the RGBA frame clockwise by 90° * ori.
pub fn rotate(frame: &Frame, ori: i32) -> Frame {
    let (w, h) = (frame.w as usize, frame.h as usize);
    let ori = ori.rem_euclid(4);
    if ori == 0 {
        return frame.clone();
    }
    let (nw, nh) = if ori == 2 { (w, h) } else { (h, w) };
    let mut dst = vec![0u8; nw * nh * 4];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = match ori {
                1 => (h - 1 - y, x),         // 90 cw
                2 => (w - 1 - x, h - 1 - y), // 180
                _ => (y, w - 1 - x),         // 270 cw
            };
            let si = (y * w + x) * 4;
            let di = (dy * nw + dx) * 4;
            dst[di..di + 4].copy_from_slice(&frame.data[si..si + 4]);
        }
    }
    Frame {
        w: nw as u32,
        h: nh as u32,
        data: dst,
    }
}
/// RGBA_8888 frame -> RGB image (alpha dropped) for `yolo_offline::detect`.
pub fn to_rgb(frame: &Frame) -> RgbImage {
    let mut rgb = Vec::with_capacity((frame.w as usize) * (frame.h as usize) * 3);
    for px in frame.data.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    RgbImage::from_raw(frame.w, frame.h, rgb).expect("rgb size")
}