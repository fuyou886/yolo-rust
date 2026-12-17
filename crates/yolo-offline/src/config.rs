//! cfg.sh 的本地文件语义。原脚本在 get 和 set 时使用了不同规则。
//! 保留数字文本以兼容前导零。只读写参数，不向其他进程发送信号。
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

const KEYS: [&str; 5] = ["speed", "smooth", "roi", "ads", "enable"];
const DEFAULTS: [&str; 5] = ["100", "5", "400", "1", "1"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config([String; 5]);
impl Default for Config {
    fn default() -> Self {
        Self(DEFAULTS.map(String::from))
    }
}

fn digits_or_default(i: usize, v: &str) -> &str {
    if !v.is_empty() && v.bytes().all(|c| c.is_ascii_digit()) {
        v
    } else {
        DEFAULTS[i]
    }
}

fn clamp(i: usize, v: &str) -> String {
    let v = digits_or_default(i, v);
    let (lo, hi) = match i {
        0 => (1, 300),
        1 => (0, 20),
        2 => (100, 1264),
        _ => return String::from(if v == "0" { "0" } else { "1" }),
    };
    let number = v.parse::<u64>().unwrap_or(u64::MAX);
    if number < lo {
        lo.to_string()
    } else if number > hi {
        hi.to_string()
    } else {
        v.to_owned()
    }
}

impl Config {
    pub fn parse(text: &str) -> Self {
        let mut cfg = Self::default();
        for line in text.split('\n') {
            if let Some((k, v)) = line.split_once('=') {
                if let Some(i) = KEYS.iter().position(|&name| name == k) {
                    cfg.0[i] = digits_or_default(i, v).to_string();
                }
            }
        }
        cfg
    }
    pub fn read(path: &Path) -> io::Result<Self> {
        match fs::read_to_string(path) {
            Ok(s) => Ok(Self::parse(&s)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }
    pub fn get(&self, key: &str) -> Option<&str> {
        KEYS.iter()
            .position(|&k| k == key)
            .map(|i| self.0[i].as_str())
    }
    pub fn update(&mut self, args: &[String]) {
        for a in args {
            let (k, v) = a.split_once('=').unwrap_or((a, a));
            if let Some(i) = KEYS.iter().position(|&name| name == k) {
                self.0[i] = clamp(i, v);
            }
        }
    }
    pub fn line(&self) -> String {
        KEYS.iter()
            .zip(&self.0)
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
    pub fn text(&self) -> String {
        self.line().replace(' ', "\n") + "\n"
    }

    /// 临时文件与目标位于同一目录。只清理本次成功创建的临时文件。
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let name = path
            .file_name()
            .ok_or_else(|| io::Error::other("配置路径无文件名"))?;
        let mut tmp_name = name.to_os_string();
        tmp_name.push(format!(".{}.tmp", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let mut f = fs::File::create_new(&tmp)?;
        let write = (|| {
            f.write_all(self.text().as_bytes())?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, path)
        })();
        if write.is_err() {
            let _ = fs::remove_file(tmp);
        }
        write
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn from_archive() {
        assert_eq!(
            Config::default().text(),
            include_str!("../examples/config.conf")
        );
    }
    #[test]
    fn read_last_without_clipping() {
        let c =
            Config::parse("speed=99\nspeed=333\nsmooth=-3\nroi=001\nads=0\nads=oops\nenable=2\n");
        assert_eq!(c.line(), "speed=333 smooth=5 roi=001 ads=1 enable=2");
        assert_eq!(c.get("other"), None);
    }
    #[test]
    fn limits_and_zeroes() {
        let mut c = Config::default();
        c.update(
            &[
                "speed=0",
                "smooth=30",
                "roi=1265",
                "enable=0",
                "ads=00",
                "extra=3",
            ]
            .map(String::from),
        );
        assert_eq!(c.line(), "speed=1 smooth=20 roi=1264 ads=1 enable=0");
        c.update(&["speed=999", "smooth=00", "roi=2", "ads=0"].map(String::from));
        assert_eq!(c.line(), "speed=300 smooth=00 roi=100 ads=0 enable=0");
        c.update(&["speed=12", "speed=-9", "roi=201", "enable=false"].map(String::from));
        assert_eq!(c.line(), "speed=100 smooth=00 roi=201 ads=0 enable=1");
    }
    #[test]
    fn set_only_touches_requested_fields() {
        let mut c = Config::parse("speed=999\n");
        c.update(&["smooth=8".to_string()]);
        assert_eq!(c.get("speed"), Some("999"));
    }
}
