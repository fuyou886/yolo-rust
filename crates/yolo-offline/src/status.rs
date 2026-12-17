//! 对应网页 parseKV / tick。传入的是状态文件的快照。
use std::collections::BTreeMap;

#[derive(Debug)]
pub struct Status<'a>(BTreeMap<&'a str, &'a str>);
impl<'a> Status<'a> {
    pub fn parse(text: &'a str) -> Self {
        Self(
            text.split_whitespace()
                .filter_map(|token| token.split_once('='))
                .filter(|(k, _)| !k.is_empty())
                .collect(),
        )
    }
    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).copied().filter(|v| !v.is_empty())
    }
    pub fn summary(&self) -> String {
        if self.0.is_empty() {
            return "-".to_string();
        }
        let state = if self.get("run") == Some("1") {
            "运行中"
        } else {
            "等待游戏"
        };
        format!(
            "{}　帧率 {}　命中 {}　速度 {}　平滑 {}　范围 {}",
            state,
            self.get("fps").unwrap_or("0"),
            self.get("hit").unwrap_or("0"),
            self.get("speed").unwrap_or("-"),
            self.get("smooth").unwrap_or("-"),
            self.get("roi").unwrap_or("-")
        )
    }
    pub fn fields(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0.iter().map(|(&k, &v)| (k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovers_web_summary_and_keeps_counters() {
        let s = Status::parse(
            "run=1 fps=15\nfps=30 hit=2 speed=90 smooth=0 roi=200 capture_avg_us=420",
        );
        assert_eq!(
            s.summary(),
            "运行中　帧率 30　命中 2　速度 90　平滑 0　范围 200"
        );
        assert_eq!(s.get("capture_avg_us"), Some("420"));
    }
    #[test]
    fn defaults_for_missing_data() {
        assert_eq!(Status::parse(" \n").summary(), "-");
        assert_eq!(
            Status::parse("run=0").summary(),
            "等待游戏　帧率 0　命中 0　速度 -　平滑 -　范围 -"
        );
    }
}
