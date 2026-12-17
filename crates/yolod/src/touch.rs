//! Touch output: turns a detected target centre into a phantom finger drag.
//!
//! The detection core (`yolo-offline`) only returns boxes; steering goes
//! through our own Paradise SDK wrappers:
//!
//!   touch_init(short, long)   once per orientation
//!   touch_down(slot, x, y)    when a target leaves the dead zone
//!   touch_move(slot, x, y)    every tick, finger moves opposite the error
//!   touch_up(slot)            on target loss / near gate / reset
//!
//! Coordinates: the SDK wants X along the short screen edge and Y along the
//! long one (`touch_init` doc), so display (sw, sh) is transposed when the
//! frame is landscape:  landscape -> (x=sy, y=sx), portrait -> (x=sx, y=sy).
//!
//! Controller per tick:
//!   err  = target - screen centre                    (display px)
//!   gain = min(1, speed/100 * 0.5 / (smooth + 1))
//!   step = -err * gain, |step| clamped to MAX_STEP_PX (drag opposite the error)
//!   dead zone |err| <= DEADZONE on both axes -> touch_up
//!   finger reaching the screen margin lifts; the next tick re-anchors at centre
use crate::config::Config;
use paradise_sdk::Driver;
/// Phantom slot (0..9 in the SDK).
pub const SLOT: i32 = 0;
/// Error below this many display pixels counts as on target.
pub const DEADZONE_PX: f32 = 6.0;
/// Largest finger move issued in a single tick.
pub const MAX_STEP_PX: f32 = 160.0;
/// Keep the phantom finger away from the screen edges.
pub const MARGIN_PX: i32 = 24;
/// Consecutive misses before the touch state is dropped.
pub const LOST_RESET: u32 = 6;
/// Speed=100, smooth=0 gives a half-error move per tick.
pub const TOUCH_GAIN: f32 = 0.5;

/// Display coords -> SDK touch coords (x along short edge, y along long).
pub fn map_xy(sw: u32, sh: u32, x: f32, y: f32) -> (i32, i32) {
    if sw >= sh {
        (y.round() as i32, x.round() as i32)
    } else {
        (x.round() as i32, y.round() as i32)
    }
}

#[derive(Default)]
pub struct TouchAim {
    inited: Option<(i32, i32)>,
    down: bool,
    pos: (f32, f32),
    lost: u32,
}

impl TouchAim {
    pub fn reset(&mut self, driver: Option<&Driver>) {
        if self.down {
            if let Some(d) = driver {
                let _ = d.touch_up(SLOT);
            }
        }
        self.down = false;
        self.lost = 0;
        self.pos = (0.0, 0.0);
    }
    fn ensure_init(&mut self, drv: &Driver, sw: u32, sh: u32) -> bool {
        let want = (sw.min(sh) as i32, sw.max(sh) as i32);
        if self.inited == Some(want) {
            return true;
        }
        if want.0 <= 1 || want.1 <= 1 {
            return false;
        }
        if !drv.touch_init(want.0, want.1) {
            return false;
        }
        self.inited = Some(want);
        true
    }
    /// One tick. `target` is the picked detection centre in display pixels.
    /// Returns true when a touch move was issued.
    pub fn step(
        &mut self,
        target: Option<(f32, f32)>,
        cfg: &Config,
        sw: u32,
        sh: u32,
        driver: Option<&Driver>,
    ) -> bool {
        let Some(drv) = driver else { return false };
        if sw < 2 || sh < 2 {
            return false;
        }
        if !cfg.ads {
            self.reset(Some(drv));
            return false;
        }
        let Some((tx, ty)) = target else {
            self.lost = self.lost.saturating_add(1);
            if self.lost >= LOST_RESET {
                self.reset(Some(drv));
            }
            return false;
        };
        self.lost = 0;
        let cx = sw as f32 * 0.5;
        let cy = sh as f32 * 0.5;
        let ex = tx - cx;
        let ey = ty - cy;
        if ex.abs() <= DEADZONE_PX && ey.abs() <= DEADZONE_PX {
            self.reset(Some(drv));
            return false;
        }
        if !self.ensure_init(&drv, sw, sh) {
            return false;
        }
        // speed / smooth from the original config block.
        let gain = ((cfg.speed / 100.0) * TOUCH_GAIN / (cfg.smooth + 1.0)).min(1.0);
        let mut sx = -ex * gain;
        let mut sy = -ey * gain;
        let mag = (sx * sx + sy * sy).sqrt();
        if mag > MAX_STEP_PX {
            let k = MAX_STEP_PX / mag;
            sx *= k;
            sy *= k;
        }
        if !sx.is_finite() || !sy.is_finite() {
            self.reset(Some(drv));
            return false;
        }
        if !self.down {
            self.pos = (cx, cy);
        }
        let nx = self.pos.0 + sx;
        let ny = self.pos.1 + sy;
        let mx = MARGIN_PX.min((sw as i32 - 1) / 2);
        let my = MARGIN_PX.min((sh as i32 - 1) / 2);
        if nx < mx as f32
            || nx > (sw as i32 - 1 - mx) as f32
            || ny < my as f32
            || ny > (sh as i32 - 1 - my) as f32
        {
            // swipe would leave the screen: lift, re-anchor at centre next tick
            self.reset(Some(drv));
            return false;
        }
        if !self.down {
            let (ax, ay) = map_xy(sw, sh, cx, cy);
            if !drv.touch_down(SLOT, ax, ay) {
                return false;
            }
            self.down = true;
        }
        let (px, py) = map_xy(sw, sh, nx, ny);
        if !drv.touch_move(SLOT, px, py) {
            self.reset(Some(drv));
            return false;
        }
        self.pos = (nx, ny);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coords_follow_short_long_rule() {
        // landscape 2400x1080: display x is the long edge
        assert_eq!(map_xy(2400, 1080, 100.0, 30.0), (30, 100));
        // portrait 1080x2400: display x is the short edge
        assert_eq!(map_xy(1080, 2400, 30.0, 100.0), (30, 100));
    }
}