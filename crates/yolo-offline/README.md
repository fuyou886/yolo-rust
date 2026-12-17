# YOLO 离线版 · Rust 源码

从附件里恢复固定模型的计算图，并把单张图像的预处理、前向推理、检测框解码和配置文件逻辑重写为 Rust。解压后可直接在本目录构建。原作者的工程、变量名和注释未随附件提供。

## 快速验证

使用 Rust 1.88 或更新版本和 Cargo。首次构建需要下载 Cargo.lock 中的依赖。之后推理可离线运行，无需 Android、Root、Python、TensorFlow 或高通运行库。

```sh
cargo test --release --locked
cargo run --release --locked -- check
```

第一条命令运行 14 项测试，第二条命令输出三个样本的误差表。请使用 release 模式。调试模式默认跳过两项运算量较大的整图测试。

## 处理图片

把示例路径替换成自己的 PNG、JPEG 或 PNM 图片。默认处理整张图。标准输出是 CSV，处理摘要写到标准错误。只出现标题行表示没有达到阈值的框。

```sh
cargo run --release --locked -- info
cargo run --release --locked -- infer photo.png > boxes.csv
cargo run --release --locked -- infer photo.png --roi 400 --threshold 0.25 --raw output.f32le
```

- 每行依次是从 0 开始的类别编号、分数、左、上、右、下。坐标相对解码后原图的左上角，以像素为单位。类别名未知。
- 指定 `--roi` 时仅取居中正方形，最大不超过图片短边。默认整图拉伸至 320×320。此处是为离线图片选定的裁剪方式。程序不读取屏幕。
- `--raw` 新建一个文件，已存在时拒绝覆盖。它保存去重前的 23,100 个小端 f32，共 92,400 字节，布局为 `[1,11,2100]`。
- 可以把构建出的程序与整个 `assets` 文件夹放在同一目录。也可设置环境变量 `YOLO_ASSETS`。程序依次查找该变量、可执行文件旁、当前目录和构建时项目目录中的数据。

## 处理本地配置和状态

```sh
cargo run --release --locked -- cfg examples/config.conf get
cargo run --release --locked -- cfg local.conf set speed=140 smooth=6 roi=420
cargo run --release --locked -- cfg local.conf get roi
cargo run --release --locked -- status examples/status.txt --all
```

`cfg set` 会替换指定的本地配置文件，仅保留五个已知键。只编辑配置副本。新文件从默认值开始。没有参数时运行程序可查看帮助。示例状态是按原格式构造的演示数据。

配置和图片推理各自独立。配置中的 `enable`、`ads`、速度和平滑度只作为本地数据，写文件不会启动或终止任何进程。图片的范围由 `--roi` 单独指定。

## 阅读顺序

| 路径 | 作用 |
| --- | --- |
| docs/analysis.md | 样本判断、静态证据、范围与实测误差 |
| src/main.rs、src/lib.rs | 命令入口、权重校验、推理接口 |
| src/detect.rs | 图像缩放、阈值、坐标换算和按类非极大值抑制 |
| src/graph.rs | 对应原模型 0 至 332 号算子的 Rust 调用，每个 tN 是原图张量 N |
| src/kernels.rs | 卷积、逐通道卷积、矩阵乘法、切分、拼接等定形运算 |
| src/config.rs、src/status.rs | 原配置规则与网页状态摘要 |
| src/validation.rs、tests/ | 逐元素数值比对、文件操作与端到端测试 |
| docs/graph.tsv、docs/files.tsv | 完整算子表、原包 41 个文件的大小和 SHA-256 |
| assets/ | 附件中原始 TFLite 文件及独立生成的三组基准输出 |
| tools/ | 可选的图导出和基准生成脚本，正常编译、运行和测试均不调用 |

## 开发者复核

本项目专用于附带的模型。Rust 代码读取原始权重，算子的顺序、形状与常量位置已经转换成源码。不会加载模型中的自定义算子，也不调用任何原包程序。更换模型时校验会失败。

如需复核代码生成过程，可在单独的 Python 3.12 环境运行以下命令。它们会重新生成图源码、算子表和三组参考数据。不同平台的 LiteRT 浮点结果可能略有差异。

```sh
python3 -m pip install -r tools/requirements.txt
python3 tools/export_graph.py
python3 tools/reference.py
cargo test --release --locked
```

源代码不含原始 Android 二进制、驱动、启动脚本或网页运行桥。项目使用原始权重，分发前请自行确认附件中模型的使用许可。
