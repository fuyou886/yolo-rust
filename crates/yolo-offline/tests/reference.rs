//! 运行 cargo test --release 可测试完整前向推理。
use std::path::Path;
use yolo_offline::validation;
#[test]
#[cfg_attr(debug_assertions, ignore = "请用 cargo test --release 完成整图计算")]
fn full_graph_matches_litert() {
    let rows = validation::compare(&Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")).unwrap();
    for row in &rows {
        println!("{row:?}");
    }
    assert!(rows.iter().all(|r| r.passed()));
}
