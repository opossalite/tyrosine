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
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(test)]
use std::sync::{Arc, Mutex};

/// Holds a lock for as long as it lives; dropping it releases the lock.
pub(crate) type LockGuard = Box<dyn Send + Sync>;

/// The file operations persistence needs.
pub(crate) trait Storage: Send + Sync {
    /// The file's contents, or `None` if it does not exist.
    fn read(&self, path: &str) -> io::Result<Option<Vec<u8>>>;
    /// Replace the file atomically, creating parent directories as needed.
    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()>;
    /// The names of the entries directly inside `dir`, sorted. Missing directory → empty.
    fn list(&self, dir: &str) -> io::Result<Vec<String>>;
    /// Create the directory; `false` if it already existed. Used to claim a new lineage ID.
    fn create_dir(&self, path: &str) -> io::Result<bool>;
    /// Take an exclusive lock on the named file (created if missing), without waiting.
    /// `None` means someone else holds it. The lock lasts until the guard is dropped, and
    /// is also released if the process dies.
    fn try_lock(&self, path: &str) -> io::Result<Option<LockGuard>>;
    /// Delete a file. Nothing happens if it does not exist.
    fn remove_file(&self, path: &str) -> io::Result<()>;
    /// Delete a directory and everything in it. Nothing happens if it does not exist.
    fn remove_dir_all(&self, path: &str) -> io::Result<()>;
    /// The root folder: the same for every storage of the same folder.
    fn location(&self) -> PathBuf;
    /// Delete leftover temporary files in `dir` from interrupted writes. Only call this
    /// while holding the lock of the lineage that owns `dir`.
    fn remove_stale_temp_files(&self, dir: &str) -> io::Result<()>;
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
    /// Whether writes are flushed to the disk before they count. Off for temporary
    /// projects, which are deleted anyway: writes are still atomic (a temporary file and
    /// a rename), so readers never see half a file.
    durable: bool,
}

/// Temporary files are named `.<name>.tmp-<pid>-<n>`.
const TEMP_MARKER: &str = ".tmp-";

impl DirStorage {
    pub(crate) fn new(root: impl Into<PathBuf>) -> Self {
        DirStorage {
            root: root.into(),
            counter: AtomicU64::new(0),
            durable: true,
        }
    }

    /// Storage for a folder that will be deleted: writes skip flushing to the disk.
    pub(crate) fn temporary(root: impl Into<PathBuf>) -> Self {
        DirStorage {
            durable: false,
            ..DirStorage::new(root)
        }
    }

    /// The location on disk of a relative `/` path. Refuses anything that could leave
    /// the root (`..`, `.`, backslashes, drive letters), so a bad name can never reach
    /// another directory, whatever called us.
    fn full(&self, path: &str) -> io::Result<PathBuf> {
        let mut p = self.root.clone();
        for part in path.split('/').filter(|s| !s.is_empty()) {
            if part == "." || part == ".." || part.contains(['\\', ':', '\0']) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid path component {part:?}"),
                ));
            }
            p.push(part);
        }
        Ok(p)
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
        match fs::read(self.full(path)?) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn write_atomic(&self, path: &str, bytes: &[u8]) -> io::Result<()> {
        let target = self.full(path)?;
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
            if self.durable {
                file.sync_all()?;
            }
            drop(file);
            fs::rename(&temp, &target)?;
            if self.durable { sync_dir(dir) } else { Ok(()) }
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }

    fn list(&self, dir: &str) -> io::Result<Vec<String>> {
        let entries = match fs::read_dir(self.full(dir)?) {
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

    fn try_lock(&self, path: &str) -> io::Result<Option<LockGuard>> {
        let target = self.full(path)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&target)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Box::new(file))),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(e)) => Err(e),
        }
    }

    fn remove_stale_temp_files(&self, dir: &str) -> io::Result<()> {
        for name in self.list(dir)? {
            if name.starts_with('.') && name.contains(TEMP_MARKER) {
                match fs::remove_file(self.full(&format!("{dir}/{name}"))?) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    fn remove_file(&self, path: &str) -> io::Result<()> {
        let target = self.full(path)?;
        match fs::remove_file(&target) {
            Ok(()) => match target.parent() {
                Some(parent) if self.durable => sync_dir(parent),
                _ => Ok(()),
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn remove_dir_all(&self, path: &str) -> io::Result<()> {
        match fs::remove_dir_all(self.full(path)?) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }

    fn location(&self) -> PathBuf {
        fs::canonicalize(&self.root).unwrap_or_else(|_| self.root.clone())
    }

    fn create_dir(&self, path: &str) -> io::Result<bool> {
        let target = self.full(path)?;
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
    state: Arc<Mutex<MemState>>,
}

#[cfg(test)]
#[derive(Default, Clone)]
struct MemState {
    files: BTreeMap<String, Vec<u8>>,
    dirs: std::collections::BTreeSet<String>,
    /// Fault injection: the number of mutating operations left before a simulated crash.
    budget: Option<usize>,
    crashed: bool,
    /// Paths currently locked by a `try_lock` guard.
    locks: std::collections::BTreeSet<String>,
}

/// Releases a path in a `MemStorage` when dropped.
#[cfg(test)]
struct MemLock {
    state: Arc<Mutex<MemState>>,
    path: String,
}

#[cfg(test)]
impl Drop for MemLock {
    fn drop(&mut self) {
        self.state.lock().unwrap().locks.remove(&self.path);
    }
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
        state.locks.clear(); // the crashed process is gone, and so are its locks
        MemStorage {
            state: Arc::new(Mutex::new(state)),
        }
    }

    /// Delete a file, as if something outside Tyrosine had.
    pub(crate) fn delete(&self, path: &str) {
        self.state.lock().unwrap().files.remove(path);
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

    fn remove_file(&self, path: &str) -> io::Result<()> {
        self.mutate(|s| {
            s.files.remove(path);
        })
    }

    fn remove_dir_all(&self, path: &str) -> io::Result<()> {
        let inside = format!("{path}/");
        self.mutate(|s| {
            s.files.retain(|name, _| !name.starts_with(&inside));
            s.dirs
                .retain(|name| name != path && !name.starts_with(&inside));
        })
    }

    fn location(&self) -> PathBuf {
        PathBuf::from(format!("/memory-{:p}", Arc::as_ptr(&self.state)))
    }

    fn create_dir(&self, path: &str) -> io::Result<bool> {
        self.mutate(|s| s.dirs.insert(path.to_owned()))
    }

    fn try_lock(&self, path: &str) -> io::Result<Option<LockGuard>> {
        let mut state = self.state.lock().unwrap();
        if state.crashed {
            return Err(io::Error::other("simulated crash"));
        }
        if !state.locks.insert(path.to_owned()) {
            return Ok(None);
        }
        Ok(Some(Box::new(MemLock {
            state: self.state.clone(),
            path: path.to_owned(),
        })))
    }

    fn remove_stale_temp_files(&self, _dir: &str) -> io::Result<()> {
        Ok(()) // in-memory writes never leave temporary files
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
        assert!(storage.create_dir("lineages/1").unwrap());
        assert!(!storage.create_dir("lineages/1").unwrap());
        assert_eq!(storage.list("lineages").unwrap(), vec!["1".to_owned()]);
        assert_eq!(storage.list("missing").unwrap(), Vec::<String>::new());
        for _ in 0..2 {
            storage.remove_file("a/b.bin").unwrap(); // the second time it is gone
            assert_eq!(storage.list("a").unwrap(), vec!["c".to_owned()]);
        }
        storage.write_atomic("lineages/1/x/y.bin", b"x").unwrap();
        storage.write_atomic("lineages/10.bin", b"x").unwrap();
        for _ in 0..2 {
            storage.remove_dir_all("lineages/1").unwrap();
            assert_eq!(storage.list("lineages").unwrap(), vec!["10.bin".to_owned()]);
        }
        storage.write_atomic("a/b.bin", b"two").unwrap();
    }

    fn exercise_locks(storage: &dyn Storage) {
        let first = storage.try_lock("lineages/1/lineage.lock").unwrap();
        assert!(first.is_some());
        assert!(
            storage
                .try_lock("lineages/1/lineage.lock")
                .unwrap()
                .is_none(),
            "already held"
        );
        assert!(
            storage
                .try_lock("lineages/2/lineage.lock")
                .unwrap()
                .is_some(),
            "other files are free"
        );
        drop(first);
        assert!(
            storage
                .try_lock("lineages/1/lineage.lock")
                .unwrap()
                .is_some(),
            "released on drop"
        );
    }

    #[test]
    fn directory_storage_refuses_paths_that_leave_the_root() {
        let dir = std::env::temp_dir().join(format!("tyrosine-escape-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let storage = DirStorage::new(dir.join("root"));
        for bad in [
            "../x",
            "lineages/../../x",
            "lineages/./x",
            "lineages\\x",
            "C:/x",
            "lineages/a\0b",
        ] {
            let kind = |e: io::Result<_>| e.map(|_: ()| ()).unwrap_err().kind();
            assert_eq!(
                kind(storage.write_atomic(bad, b"x")),
                io::ErrorKind::InvalidInput,
                "{bad}"
            );
            assert_eq!(
                storage.read(bad).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "{bad}"
            );
            assert_eq!(
                storage.list(bad).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "{bad}"
            );
        }
        assert!(!dir.join("x").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_storage_locks() {
        exercise_locks(&MemStorage::new());
        // A restart releases every lock.
        let s = MemStorage::new();
        let _held = s.try_lock("x.lock").unwrap().unwrap();
        assert!(s.restarted().try_lock("x.lock").unwrap().is_some());
    }

    #[test]
    fn directory_storage_locks() {
        let dir = std::env::temp_dir().join(format!("tyrosine-lock-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        exercise_locks(&DirStorage::new(&dir));
        fs::remove_dir_all(&dir).unwrap();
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
