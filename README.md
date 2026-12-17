# yolo-rust — yolo-offline core + own touch output

Combines the supplied `通用模块-Rust离线源码` (fixed-graph CPU inference) with
our Android module runtime and the Paradise SDK touch channel.

```
crates/yolo-offline   verbatim from 通用模块-Rust离线源码.zip: 333-op fixed
                      graph of dawan320.tflite, SHA-256 checked weights,
                      nearest-neighbour ROI preprocessing, decode + class NMS
crates/yolod          daemon: screencap -> yolo-offline -> pick_target -> touch
crates/paradise-sdk   our FFI over libparadise_api.a (touch_init/down/move/up)
crates/drvcheck       service.sh gate (Driver::install + is_process_alive)
module/               shell scripts, WebUI, bin/paradise-loader, config.conf
```

No TFLite/QNN runtime, no game-memory reads: detection comes from the offline
Rust graph, steering goes through `touch_init/touch_down/touch_move/touch_up`.

## pipeline

```
screencap (RGBA) -> rotate(ori) -> RgbImage
  -> yolo_offline::detect::Region::new(w, h, Some(cfg.roi))
  -> Region::extract  -> [1,320,320,3] f32
  -> Model::forward   -> [1,11,2100] f32
  -> detect::decode   -> boxes in frame px (score >= 0.25, IoU 0.45)
  -> pick_target      -> detection centre nearest to screen centre (L1)
  -> touch::TouchAim  -> phantom drag on slot 0
```

## touch controller (`crates/yolod/src/touch.rs`)

```
touch_init(short, long)          once per orientation (SDK: X along short edge,
                                 Y along long edge -> display transposed in landscape)
err  = target_centre - screen_centre                       (display px)
gain = min(1, speed/100 * 0.5 / (smooth + 1))
step = -err * gain (clamped to 160 px)   finger drags opposite the view error
|err| <= 6 px on both axes               touch_up (dead zone)
finger would cross screen margin (24px)  touch_up, re-anchor at centre next tick
6 missed ticks in a row                  touch_up + state reset
```
`ads` in config.conf is the aim gate (same slot as the gyro build); `ads=0`
lifts the phantom finger. All four touch calls are the Rust wrappers in
`crates/paradise-sdk` (`p_b1f3384c6f6878d2`, `p_d6f2709a2216c992`,
`p_1e41118ea37f1bb5`, `p_3ffdaf808ba67e87`).

## yolod modes

```
yolod --check <model>   8 forward passes on one frame; exit 0 only if 8/8
                        prints capture=screencap backend=rust-cpu dims=320x320
                        decoded=8/8 elapsed_us=N
yolod <model> [--daemon] manual session / poll game every 500 ms
```
base dir = `dirname(dirname(readlink(/proc/self/exe)))` ->
`config.conf`, `status.txt`, `diag.log`; console commands start/stop/speed/
smooth/ads/roi/stat/quit/help; game packages com.tencent.tmgp.dfm,
com.garena.game.df, com.proxima.dfm (or `YOLOD_APP`).

## config.conf

```
speed=100   1..300    touch gain scale
smooth=5    0..20     gain divisor
roi=400     100..1264 centred square side for the model input
ads=1       0|1       aim/touch gate
enable=1    0|1       service.sh daemon gate
boot=1      0|1       WebUI "开机自动加载驱动" (drvload gate)
```

## build / deploy

```
cargo check --workspace                                 # host
cargo check --workspace --target aarch64-linux-android  # compiles real SDK FFI
rustup target add aarch64-linux-android
# NDK toolchain:
cargo build --release --target aarch64-linux-android
```
Copy `target/aarch64-linux-android/release/{yolod,drvcheck}` and
`crates/yolo-offline/assets/dawan320.tflite` into `module/bin/`, then flash
`module/` as a KernelSU/Magisk module (boot auto-load via
`post-fs-data.sh`/`service.sh` + `bin/paradise-loader`, `boot=0` disables it).

Verified here: host and aarch64-linux-android `cargo check` are clean;
`cargo test -p yolo-offline -p yolod --lib` = 11/11 (10 offline crate tests +
touch coordinate mapping). The full 333-op reference test needs
`cargo test --release -p yolo-offline` (slow on device).

## hashes

```
dawan320.tflite 7cb66fdf65a66af6426661ff29e50c29b7722289f2295c4c17672c4fde9722e6
libparadise_api.a f4db2907a68447f9c1580c2b4ad4bf0b69476402718a5b1dd09786acf45735b1
paradise-loader d27049a8739dfc7ca45cc0925b4fb76579b9d990eb668af191de6cc0d59326f0
```