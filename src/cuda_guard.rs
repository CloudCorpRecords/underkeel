//! Windows only. A supervisor restart must not immediately repeat a fatal GPU fault.
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

fn marker() -> PathBuf {
    crate::registry::home_dir().join(".underkeel").join("cuda-fault.txt")
}

fn blocked(path: &Path) -> bool {
    // An unreadable marker is not clearance to re-enter the driver.
    path.try_exists().unwrap_or(true)
}

pub fn active() -> bool {
    // Pin the startup decision. Never change device under a live model or
    // disable driver calls needed to tear down a context.
    static BLOCKED: OnceLock<bool> = OnceLock::new();
    *BLOCKED.get_or_init(|| blocked(&marker()))
}

fn persist(path: &Path, code: i32) -> io::Result<()> {
    if !matches!(code, 700 | 719) {
        return Ok(());
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut file = match std::fs::File::create_new(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Ok(()),
        Err(e) => return Err(e),
    };
    writeln!(file, "CUDA error {code}. Underkeel will use CPU on the next start. Investigate before removing this file.")?;
    file.sync_all()
}

pub(crate) fn record(code: i32) {
    if let Err(err) = persist(&marker(), code) {
        eprintln!("[underkeel] could not persist CUDA failure {code}: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_fatal_errors_block_the_next_start_and_preserve_first_cause() {
        let dir = std::env::temp_dir().join(format!("uk-fault-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let path = dir.join("cuda-fault.txt");
        for code in [0, 1, 2, 600] {
            persist(&path, code).unwrap();
            assert!(!blocked(&path));
        }
        for (code, other) in [(719, 700), (700, 719)] {
            persist(&path, code).unwrap();
            assert!(blocked(&path));
            persist(&path, other).unwrap();
            assert!(std::fs::read_to_string(&path).unwrap().contains(&format!("error {code}.")));
            std::fs::remove_file(&path).unwrap();
            assert!(!blocked(&path));
        }
        std::fs::remove_dir(dir).unwrap();
    }
}
