// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Where persistent files live.
//!
//! Paths are relative to the persistence root and always use `/`. Every write is atomic:
//! a reader sees either the old file or the complete new one, never a partial file.

#[cfg(test)]
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The file operations persistence needs.
pub(crate) trait Storage: Send + Sync {
    /// The file's contents, or `None` if it does not exist.
    fn read(&self, path: &str) -> io::Result<Option<Vec<u8>>>;
    /// Replace the file atomically, creating parent directories as needed.
    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()>;
    /// Delete the file. Deleting a missing file is not an error.
    fn remove(&self, path: &str) -> io::Result<()>;
    /// The names of the entries directly inside `dir`, sorted. Missing directory → empty.
    fn list(&self, dir: &str) -> io::Result<Vec<String>>;
    /// Create the directory; `false` if it already existed. Used to claim a new run ID.
    fn create_dir(&self, path: &str) -> io::Result<bool>;
}

// ----------------------------------------------------------------------------------
// Directory storage
// ----------------------------------------------------------------------------------

/// Files in a directory on disk.
///
/// `write_atomic` writes a temporary file next to the target, flushes it to disk,
/// renames it over the target, and (on Unix) flushes the directory so the rename itself
/// survives a power loss.
pub(crate) struct DirStorage {
    root: PathBuf,
    counter: AtomicU64,
}

/// Temporary files are named `.<name>.tmp-<pid>-<n>`.
const TEMP_MARKER: &str = ".tmp-";

impl DirStorage {
    pub(crate) fn new(root: impl Into<PathBuf>) -> Self {
        DirStorage {
            root: root.into(),
            counter: AtomicU64::new(0),
        }
    }

    fn full(&self, path: &str) -> PathBuf {
        let mut p = self.root.clone();
        p.extend(path.split('/').filter(|s| !s.is_empty()));
        p
    }

    /// Delete leftover temporary files in `dir` (from a crash during a write).
    pub(crate) fn remove_stale_temp_files(&self, dir: &str) -> io::Result<()> {
        for name in self.list(dir)? {
            if name.starts_with('.') && name.contains(TEMP_MARKER) {
                fs::remove_file(self.full(&format!("{dir}/{name}")))?;
            }
        }
        Ok(())
    }
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        fs::File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir; // Windows cannot open directories for syncing; NTFS journals renames.
    }
    Ok(())
}

impl Storage for DirStorage {
    fn read(&self, path: &str) -> io::Result<Option<Vec<u8>>> {
        match fs::read(self.full(path)) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let target = self.full(path);
        let dir = target
            .parent()
            .ok_or_else(|| io::Error::other("path has no parent"))?;
        fs::create_dir_all(dir)?;
        let name = target
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::other("bad file name"))?;
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".{name}{TEMP_MARKER}{}-{n}", std::process::id()));

        let result = (|| {
            let mut file = fs::File::create(&temp)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temp, &target)?;
            sync_dir(dir)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    fn remove(&self, path: &str) -> io::Result<()> {
        let target = self.full(path);
        match fs::remove_file(&target) {
            Ok(()) => sync_dir(target.parent().unwrap_or(&self.root)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn list(&self, dir: &str) -> io::Result<Vec<String>> {
        let entries = match fs::read_dir(self.full(dir)) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut names = Vec::new();
        for entry in entries {
            if let Some(name) = entry?.file_name().to_str() {
                names.push(name.to_owned());
            }
        }
        names.sort();
        Ok(names)
    }

    fn create_dir(&self, path: &str) -> io::Result<bool> {
        let target = self.full(path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        match fs::create_dir(&target) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(e),
        }
    }
}

// ----------------------------------------------------------------------------------
// In-memory storage, with fault injection for tests
// ----------------------------------------------------------------------------------

/// Files held in memory, for tests. Directories are implicit, except those made by
/// `create_dir`.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct MemStorage {
    state: Mutex<MemState>,
}

#[cfg(test)]
#[derive(Default, Clone)]
struct MemState {
    files: BTreeMap<String, Vec<u8>>,
    dirs: std::collections::BTreeSet<String>,
    /// Fault injection: the number of mutating operations left before a simulated crash.
    budget: Option<usize>,
    crashed: bool,
}

#[cfg(test)]
impl MemStorage {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// After `operations` more successful writes, removals or directory creations, every
    /// later operation fails, as if the process had crashed at that point.
    pub(crate) fn crash_after(&self, operations: usize) {
        self.state.lock().unwrap().budget = Some(operations);
    }

    /// A storage holding exactly the files that survived the crash, with no faults: what
    /// a restarted process would find.
    pub(crate) fn restarted(&self) -> MemStorage {
        let mut state = self.state.lock().unwrap().clone();
        state.budget = None;
        state.crashed = false;
        MemStorage {
            state: Mutex::new(state),
        }
    }

    pub(crate) fn crashed(&self) -> bool {
        self.state.lock().unwrap().crashed
    }

    fn mutate<T>(&self, op: impl FnOnce(&mut MemState) -> T) -> io::Result<T> {
        let mut state = self.state.lock().unwrap();
        if state.crashed {
            return Err(io::Error::other("simulated crash"));
        }
        if let Some(budget) = state.budget.as_mut() {
            if *budget == 0 {
                state.crashed = true;
                return Err(io::Error::other("simulated crash"));
            }
            *budget -= 1;
        }
        Ok(op(&mut state))
    }
}

#[cfg(test)]
impl Storage for MemStorage {
    fn read(&self, path: &str) -> io::Result<Option<Vec<u8>>> {
        let state = self.state.lock().unwrap();
        if state.crashed {
            return Err(io::Error::other("simulated crash"));
        }
        Ok(state.files.get(path).cloned())
    }

    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        self.mutate(|s| {
            s.files.insert(path.to_owned(), bytes.to_vec());
        })
    }

    fn remove(&self, path: &str) -> io::Result<()> {
        self.mutate(|s| {
            s.files.remove(path);
        })
    }

    fn list(&self, dir: &str) -> io::Result<Vec<String>> {
        let state = self.state.lock().unwrap();
        if state.crashed {
            return Err(io::Error::other("simulated crash"));
        }
        let prefix = format!("{dir}/");
        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for key in state.files.keys().chain(state.dirs.iter()) {
            if let Some(first) = key
                .strip_prefix(&prefix)
                .and_then(|rest| rest.split('/').next())
                .filter(|s| !s.is_empty())
            {
                names.insert(first.to_owned());
            }
        }
        Ok(names.into_iter().collect())
    }

    fn create_dir(&self, path: &str) -> io::Result<bool> {
        self.mutate(|s| s.dirs.insert(path.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise(storage: &dyn Storage) {
        assert_eq!(storage.read("a/b.bin").unwrap(), None);
        storage.write_atomic("a/b.bin", b"one").unwrap();
        storage.write_atomic("a/b.bin", b"two").unwrap();
        storage.write_atomic("a/c/d.bin", b"x").unwrap();
        assert_eq!(
            storage.read("a/b.bin").unwrap().as_deref(),
            Some(&b"two"[..])
        );
        assert_eq!(
            storage.list("a").unwrap(),
            vec!["b.bin".to_owned(), "c".to_owned()]
        );
        assert!(storage.create_dir("runs/1").unwrap());
        assert!(!storage.create_dir("runs/1").unwrap());
        assert_eq!(storage.list("runs").unwrap(), vec!["1".to_owned()]);
        storage.remove("a/b.bin").unwrap();
        storage.remove("a/b.bin").unwrap();
        assert_eq!(storage.read("a/b.bin").unwrap(), None);
        assert_eq!(storage.list("missing").unwrap(), Vec::<String>::new());
    }

    #[test]
    fn memory_storage_behaves() {
        exercise(&MemStorage::new());
    }

    #[test]
    fn directory_storage_behaves() {
        let dir =
            std::env::temp_dir().join(format!("tyrosine-storage-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let storage = DirStorage::new(&dir);
        exercise(&storage);
        // A leftover temporary file is cleaned up, and no temp file survives a write.
        fs::write(dir.join("a").join(".x.bin.tmp-1-1"), b"junk").unwrap();
        storage.remove_stale_temp_files("a").unwrap();
        assert!(
            storage
                .list("a")
                .unwrap()
                .iter()
                .all(|n| !n.contains(TEMP_MARKER))
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn crash_simulation() {
        let s = MemStorage::new();
        s.write_atomic("f", b"1").unwrap();
        s.crash_after(1);
        s.write_atomic("g", b"2").unwrap();
        assert!(s.write_atomic("h", b"3").is_err());
        assert!(s.read("f").is_err(), "a crashed process can do nothing");
        let after = s.restarted();
        assert_eq!(after.read("g").unwrap().as_deref(), Some(&b"2"[..]));
        assert_eq!(after.read("h").unwrap(), None);
    }
}
