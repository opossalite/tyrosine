// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Projects: folders that hold lineages.
//!
//! A [`Project`] is a folder holding any number of lineages, each in
//! `lineages/<lineage id>/`. It is how lineages are created, continued and looked at.
//!
//! Listing and inspecting never write and never take a lock, so they work while
//! lineages are being evolved, in this or another process. Every file is replaced
//! atomically, so readers always see complete files; a generation that is being saved
//! right now is either there or not yet.

use std::ffi::OsString;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, SystemTime};

use crate::error::TyrosineError;
use crate::founders::{Pick, founders_from_picks, founders_from_shared};
use crate::lineage::{
    self, Lineage, LineageConfig, LineageHistory, is_plain_name, lineage_summary, read_lineage_file,
};
use crate::manifest;
use crate::storage::{DirStorage, Storage};
use crate::views::LineageSummary;

/// A folder that holds lineages: where lineages are created, continued and looked at.
///
/// Keep it in Tyrosine's default location, shared with `tyrosine-server`, with
/// [`Project::named`], choose the folder yourself with [`Project::open`], or use a
/// [`Project::temporary`] one that is deleted when you are done:
///
/// ```no_run
/// use tyrosine::{Lineage, LineageConfig, Project};
///
/// # fn main() -> Result<(), tyrosine::TyrosineError> {
/// // A named project in the default location, which the server sees too...
/// let project: Project = Project::named("xor")?;
/// // ...or a folder you choose.
/// let mine: Project = Project::open("experiments/xor")?;
///
/// let lineage: Lineage = project.create_lineage(LineageConfig::new(2, 1))?; // "000001"
/// drop(lineage);
/// let lineage: Lineage = project.lineage("000001")?; // continued
/// # Ok(())
/// # }
/// ```
///
/// A `Project` is only a handle: any number of them may refer to the same folder, in
/// any number of processes. Each lineage inside can be open for evolving in only one
/// place at a time.
pub struct Project {
    storage: Arc<dyn Storage>,
    path: PathBuf,
    /// Set for a temporary project: deletes the folder when the last handle goes.
    temp: Option<Arc<TempDir>>,
}

/// The folder names of temporary projects: `tyrosine-temp-<pid>-<n>`.
const TEMP_PREFIX: &str = "tyrosine-temp-";
/// The file in a temporary project's folder that its owner keeps locked.
const TEMP_LOCK: &str = "temporary.lock";
/// Leftover temporary projects younger than this are never deleted, so a sweep cannot
/// catch another process between creating a folder and locking it.
const TEMP_MIN_AGE: Duration = Duration::from_secs(60);

/// A temporary project's folder, deleted when dropped.
///
/// Its owner holds an operating-system lock on `temporary.lock` inside it while it
/// exists. A process that is killed releases its locks, so its folders can be told apart
/// from ones in use and deleted later ([`sweep_temporary`]).
pub(crate) struct TempDir {
    path: PathBuf,
    lock: Option<File>,
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // Release the lock first: on Windows, an open file cannot be deleted.
        drop(self.lock.take());
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Delete the temporary projects in `base` that nobody uses any more: left behind by a
/// process that was killed, so its folders were never deleted. A folder is deleted when
/// its lock is free and it is at least `min_age` old; anything that cannot be read or
/// deleted is left alone.
fn sweep_temporary(base: &Path, min_age: Duration) {
    let Ok(entries) = std::fs::read_dir(base) else {
        return;
    };
    let old_enough = |path: &Path| {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|modified| SystemTime::now().duration_since(modified).ok())
            .is_some_and(|age| age >= min_age)
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !entry.file_name().to_string_lossy().starts_with(TEMP_PREFIX) || !path.is_dir() {
            continue;
        }
        let lock_path = path.join(TEMP_LOCK);
        let unused = match File::open(&lock_path) {
            // The lock is free: its owner is gone. (Released at once, before deleting.)
            Ok(file) => old_enough(&lock_path) && file.try_lock().is_ok(),
            // No lock file: the owner was killed between creating the folder and its
            // lock file.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => old_enough(&path),
            Err(_) => false,
        };
        if unused {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

impl Project {
    /// Open the project in the folder `path`, creating it (and any missing parent
    /// folders) if it does not exist yet. The folder may hold other files.
    pub fn open(path: impl Into<PathBuf>) -> Result<Project, TyrosineError> {
        let path = path.into();
        create_lineages_folder(&path)?;
        Ok(Project {
            storage: Arc::new(DirStorage::new(path.clone())),
            path,
            temp: None,
        })
    }

    /// Open the project called `name` in Tyrosine's default location, creating it first
    /// if there is none. The default location is your system's folder for application
    /// data (see [`Project::default_root`]); `tyrosine-server` keeps its projects there
    /// too, so a project made here can also be used through the server, and the other
    /// way round.
    ///
    /// `name` must be 1 to 64 ASCII letters, digits, `-` or `_`.
    pub fn named(name: &str) -> Result<Project, TyrosineError> {
        Project::open(Project::default_path(name)?)
    }

    /// A project in a new folder in the system's temporary folder, deleted once this
    /// `Project` and every [`Lineage`] and [`LineageHistory`] opened from it are gone.
    /// For tests and experiments you do not want to keep.
    ///
    /// The first call in a process also deletes the temporary projects of programs that
    /// were killed before they could delete their own.
    pub fn temporary() -> Result<Project, TyrosineError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        static SWEEP: Once = Once::new();
        let base = std::env::temp_dir();
        SWEEP.call_once(|| sweep_temporary(&base, TEMP_MIN_AGE));
        loop {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("{TEMP_PREFIX}{}-{n}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(fs_error(&path, e)),
            }
            let mut temp = TempDir {
                path: path.clone(),
                lock: None,
            };
            let lock_path = path.join(TEMP_LOCK);
            let lock = File::create(&lock_path).map_err(|e| fs_error(&lock_path, e))?;
            lock.try_lock()
                .map_err(|e| fs_error(&lock_path, std::io::Error::other(e.to_string())))?;
            temp.lock = Some(lock);
            let temp = Arc::new(temp);
            create_lineages_folder(&path)?;
            return Ok(Project {
                storage: Arc::new(DirStorage::temporary(path.clone())),
                path,
                temp: Some(temp),
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn with_storage(storage: Arc<dyn Storage>) -> Project {
        Project {
            storage,
            path: PathBuf::from("(memory)"),
            temp: None,
        }
    }

    /// The project's folder.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Every lineage in the project, sorted by ID.
    ///
    /// Folders without a `lineage.msgpack` are skipped: they are left over from a crash
    /// while creating a lineage. A lineage whose `lineage.msgpack` exists but cannot be
    /// read is an error, so damage is never hidden. Always what is on disk: the
    /// manifest's cached best fitness is used only when it agrees with the generation
    /// files.
    pub fn lineages(&self) -> Result<Vec<LineageSummary>, TyrosineError> {
        let cache = manifest::read(self.storage.as_ref()).unwrap_or_default();
        let ids = self
            .storage
            .list("lineages")
            .map_err(|e| crate::lineage::io_error("lineages", e))?;
        let mut lineages = Vec::new();
        for id in ids {
            match read_lineage_file(self.storage.as_ref(), &id) {
                Ok(_) => {}
                Err(TyrosineError::LineageNotFound { .. }) => continue,
                Err(e) => return Err(e),
            }
            let cached = cache.lineages.iter().find(|e| e.id == id);
            lineages.push(lineage_summary(&self.storage, &id, cached)?);
        }
        Ok(lineages)
    }

    /// Create a lineage with the next free ID (`000001`, `000002`, …) and open it.
    /// Its current generation is generation 0, made from the seed.
    pub fn create_lineage(&self, config: LineageConfig) -> Result<Lineage, TyrosineError> {
        Lineage::create_in(self.storage.clone(), config, Vec::new(), self.temp.clone())
    }

    /// Create a lineage that starts from evolved individuals, and open it.
    ///
    /// The picks can come from any lineages, also of other projects, even with different
    /// numbers of inputs and outputs. Each one founds its own species: generation 0 is the
    /// picks, unchanged, with the IDs `0..n`, and mutated copies of each to fill the
    /// population. Nothing is scored yet, so they compete on equal terms in whatever
    /// environment you evaluate them in. The picked lineages are not changed, and not
    /// needed afterwards.
    ///
    /// Get a suitable `config` from [`LineageConfig::for_picks`]. It needs at least as
    /// many inputs and outputs as every pick ([`TyrosineError::PickShape`]), and room for
    /// every pick. Input 1 of every pick becomes input 1 of the new lineage and so on, so
    /// the inputs must mean the same thing to all of them.
    ///
    /// ```
    /// use tyrosine::{LineageConfig, Pick, Project};
    ///
    /// let project = Project::temporary().unwrap();
    /// for seed in [1, 2] {
    ///     let mut lineage = project.create_lineage(LineageConfig::new(2, 1).seed(seed)).unwrap();
    ///     lineage.evolve_with(|network| network.activate(&[1.0, 0.0])[0]).unwrap();
    /// }
    /// // The best of generation 0 of both.
    /// let a = project.inspect_lineage("000001").unwrap();
    /// let b = project.inspect_lineage("000002").unwrap();
    /// let picks = [&a, &b].map(|source| Pick {
    ///     source,
    ///     generation: 0,
    ///     individual: source.generation(0).unwrap().best().unwrap().id(),
    /// });
    /// let config = LineageConfig::for_picks(&picks).unwrap().seed(7);
    /// let lineage = project.create_lineage_from(config, &picks).unwrap();
    /// assert_eq!(lineage.current().species().len(), 2);
    /// ```
    pub fn create_lineage_from(
        &self,
        config: LineageConfig,
        picks: &[Pick<'_>],
    ) -> Result<Lineage, TyrosineError> {
        let founders = founders_from_picks(picks, &config)?;
        Lineage::create_in(self.storage.clone(), config, founders, self.temp.clone())
    }

    /// Create a lineage from a shared file, and open it. `data` is what
    /// [`Lineage::share_individual`] or [`Lineage::share_generation`] gave.
    ///
    /// Its generation 0 is what was shared, not yet scored, with the settings and seed of
    /// the lineage it came from. To change those, use [`Project::import_with`]. Shared
    /// files hold only data and are checked, so it is safe to import one from someone you
    /// don't know.
    pub fn import(&self, data: &[u8]) -> Result<Lineage, TyrosineError> {
        self.import_shared(data, None)
    }

    /// [`Project::import`] with your own settings. Start from
    /// [`LineageConfig::from_shared`]. There must be room for every shared individual, and
    /// at least as many inputs and outputs as they have.
    pub fn import_with(
        &self,
        data: &[u8],
        config: LineageConfig,
    ) -> Result<Lineage, TyrosineError> {
        self.import_shared(data, Some(config))
    }

    fn import_shared(
        &self,
        data: &[u8],
        config: Option<LineageConfig>,
    ) -> Result<Lineage, TyrosineError> {
        let (founders, config) = founders_from_shared(data, config)?;
        Lineage::create_in(self.storage.clone(), config, founders, self.temp.clone())
    }

    /// Delete a lineage for good. [`TyrosineError::LineageBusy`] if it is open in a
    /// [`Lineage`], in this or any other process.
    ///
    /// Its forks, and lineages made from its individuals, keep working. A later lineage
    /// can get the same ID.
    pub fn delete_lineage(&self, id: impl AsRef<str>) -> Result<(), TyrosineError> {
        lineage::delete_lineage(self.storage.as_ref(), id.as_ref())
    }

    /// Set the name and notes of a lineage, shown in its
    /// [`LineageSummary`]. They are for people: nothing depends on them, and names don't
    /// have to be unique. Works while the lineage is being evolved.
    pub fn set_label(
        &self,
        id: impl AsRef<str>,
        name: &str,
        notes: &str,
    ) -> Result<(), TyrosineError> {
        lineage::set_label(self.storage.as_ref(), id.as_ref(), name, notes)
    }

    /// Open the lineage `id` to continue evolving it.
    ///
    /// A lineage can be open in only one `Lineage` at a time, in this or any other
    /// process: opening it again is [`TyrosineError::LineageBusy`] until the first one
    /// is dropped. To only read it, use [`Project::inspect_lineage`].
    pub fn lineage(&self, id: impl AsRef<str>) -> Result<Lineage, TyrosineError> {
        Lineage::open_in(self.storage.clone(), id.as_ref(), self.temp.clone())
    }

    /// Open the lineage `id` read-only. Never locks, so it works while the lineage is
    /// being evolved elsewhere.
    pub fn inspect_lineage(&self, id: impl AsRef<str>) -> Result<LineageHistory, TyrosineError> {
        LineageHistory::open_in(self.storage.clone(), id.as_ref(), self.temp.clone())
    }
}

fn create_lineages_folder(path: &Path) -> Result<(), TyrosineError> {
    let lineages = path.join("lineages");
    std::fs::create_dir_all(&lineages).map_err(|e| fs_error(&lineages, e))
}

fn fs_error(path: &Path, e: std::io::Error) -> TyrosineError {
    TyrosineError::Persistence {
        path: path.display().to_string(),
        message: e.to_string(),
    }
}

/// Named projects in a root folder.
///
/// A root is a folder of named projects, each in `projects/<name>/`: Tyrosine's default
/// location, or a `tyrosine-server`'s `--root`. [`Project::named`] covers the common
/// case; these are for tools that manage many projects.
impl Project {
    /// The folder of the project called `name` in Tyrosine's default location:
    /// `<default root>/projects/<name>` (see [`Project::default_root`]). Most programs
    /// use [`Project::named`], which opens it. `tyrosine-server`
    /// keeps its projects there too, unless it is started with another `--root`, so a
    /// project made here can be used through the server and the other way round.
    ///
    /// `name` must be 1 to 64 ASCII letters, digits, `-` or `_`.
    pub fn default_path(name: &str) -> Result<PathBuf, TyrosineError> {
        let root = Project::default_root().ok_or_else(|| TyrosineError::Persistence {
            path: String::new(),
            message: "no home folder found for Tyrosine's default location".into(),
        })?;
        Project::path_in_root(root, name)
    }

    /// The folder of the project called `name` in the Tyrosine root `root`:
    /// `root/projects/<name>`. A root is a folder of named projects, like the default
    /// location or a server's `--root`.
    ///
    /// `name` must be 1 to 64 ASCII letters, digits, `-` or `_`, so a name can never
    /// point outside the root.
    pub fn path_in_root(root: impl AsRef<Path>, name: &str) -> Result<PathBuf, TyrosineError> {
        if !is_plain_name(name) {
            return Err(TyrosineError::InvalidProjectName {
                name: name.to_owned(),
            });
        }
        Ok(root.as_ref().join("projects").join(name))
    }

    /// The names of the projects in the Tyrosine root `root`, sorted. A root that does
    /// not exist (yet) has none.
    pub fn list_in_root(root: impl AsRef<Path>) -> Result<Vec<String>, TyrosineError> {
        let dir = root.as_ref().join("projects");
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(fs_error(&dir, e)),
        };
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|name| is_plain_name(name) && is_project(&dir.join(name)))
            .collect();
        names.sort();
        Ok(names)
    }

    /// Tyrosine's default location: the operating system's folder for application data,
    /// plus `tyrosine`. That is `$XDG_DATA_HOME/tyrosine` or `~/.local/share/tyrosine` on
    /// Linux and other Unix systems, `~/Library/Application Support/tyrosine` on macOS,
    /// and `%LOCALAPPDATA%\tyrosine` on Windows. `None` if the system does not say where
    /// the home folder is.
    pub fn default_root() -> Option<PathBuf> {
        default_root_from(|name| std::env::var_os(name))
    }
}

/// A folder is a project if it has a `lineages/` folder.
fn is_project(path: &Path) -> bool {
    path.join("lineages").is_dir()
}

/// [`Project::default_root`], with the environment as a parameter so the rules can be
/// tested. Only absolute paths count: an empty or relative value is treated as unset, as
/// the XDG specification says.
fn default_root_from(env: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let dir = |name: &str| env(name).map(PathBuf::from).filter(|p| p.is_absolute());
    let base = if cfg!(windows) {
        dir("LOCALAPPDATA")?
    } else if cfg!(target_os = "macos") {
        dir("HOME")?.join("Library").join("Application Support")
    } else {
        dir("XDG_DATA_HOME").or_else(|| Some(dir("HOME")?.join(".local").join("share")))?
    };
    Some(base.join("tyrosine"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::MemStorage;

    fn config() -> LineageConfig {
        LineageConfig::new(2, 1).population(20).seed(11)
    }

    #[test]
    fn listing_and_inspecting_never_write() {
        let storage = Arc::new(MemStorage::new());
        let project = Project::with_storage(storage.clone());
        let mut lineage = project.create_lineage(config()).unwrap();
        for _ in 0..4 {
            let fitness: Vec<f64> = (0..20).map(|i| f64::from(i % 7)).collect();
            lineage.evolve(&fitness).unwrap();
        }
        let id = lineage.id().clone();

        // From here on any write would fail and mark the storage as crashed.
        storage.crash_after(0);
        let listed = project.lineages().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].num_evaluated, 4);
        assert_eq!(listed[0].best_fitness, Some(6.0));
        let history = project.inspect_lineage(&id).unwrap();
        assert_eq!(history.num_evaluated().unwrap(), 4);
        let generation = history.generation(2).unwrap();
        assert_eq!(generation.len(), 20);
        assert_eq!(generation.summary().unwrap().best_fitness, 6.0);
        let some = generation.individual(0).unwrap().id();
        history.ancestry(some).unwrap();
        history.descendants(some).unwrap();
        assert!(!storage.crashed(), "reading must not write");
    }

    #[test]
    fn a_missing_or_future_generation_is_not_found() {
        let project = Project::with_storage(Arc::new(MemStorage::new()));
        let lineage = project.create_lineage(config()).unwrap();
        let history = project.inspect_lineage(lineage.id()).unwrap();
        assert_eq!(history.num_evaluated().unwrap(), 0);
        assert!(matches!(
            history.generation(0),
            Err(TyrosineError::GenerationNotFound { generation: 0, .. })
        ));
        assert!(matches!(
            history.ancestry(0),
            Err(TyrosineError::IndividualNotFound { .. })
        ));
        assert!(matches!(
            project.inspect_lineage("000009"),
            Err(TyrosineError::LineageNotFound { .. })
        ));
        assert!(matches!(
            project.inspect_lineage("../x"),
            Err(TyrosineError::LineageNotFound { .. })
        ));
    }

    /// A fresh, empty folder for a test, removed again by the caller.
    fn scratch(tag: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("tyrosine-project-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    #[test]
    fn open_creates_and_reopens() {
        let path = scratch("open");
        let project = Project::open(&path).unwrap();
        assert_eq!(project.path(), path);
        assert!(path.join("lineages").is_dir());
        assert!(project.lineages().unwrap().is_empty());

        // A lineage made through one handle is seen, continued and forked through another.
        let mut lineage = project.create_lineage(config()).unwrap();
        assert_eq!(lineage.id(), "000001");
        lineage.evolve(&[1.0; 20]).unwrap();
        drop(lineage);
        let other = Project::open(&path).unwrap();
        assert_eq!(other.lineages().unwrap()[0].id, "000001");
        assert_eq!(other.lineage("000001").unwrap().num_evaluated().unwrap(), 1);
        let fork = other
            .inspect_lineage("000001")
            .unwrap()
            .fork_from(0)
            .unwrap();
        assert_eq!(fork.id(), "000002");
        drop(fork);
        assert_eq!(project.lineages().unwrap().len(), 2);
        std::fs::remove_dir_all(&path).unwrap();

        // A folder with other files becomes a project without disturbing them.
        let path = scratch("existing");
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("notes.txt"), "mine").unwrap();
        Project::open(&path).unwrap();
        assert_eq!(
            std::fs::read_to_string(path.join("notes.txt")).unwrap(),
            "mine"
        );
        std::fs::remove_dir_all(&path).unwrap();
    }

    #[test]
    fn a_temporary_project_is_deleted_after_its_last_handle() {
        let project = Project::temporary().unwrap();
        let path = project.path().to_owned();
        assert!(path.join("lineages").is_dir());
        let other = Project::temporary().unwrap();
        assert_ne!(
            other.path(),
            path,
            "each temporary project has its own folder"
        );

        let mut lineage = project.create_lineage(config()).unwrap();
        lineage.evolve(&[1.0; 20]).unwrap();
        let history = project.inspect_lineage(lineage.id()).unwrap();
        drop(project);
        assert!(path.is_dir(), "the lineages keep it alive");
        let fork = history.fork_from(0).unwrap();
        drop(lineage);
        drop(history);
        assert!(path.is_dir());
        drop(fork);
        assert!(!path.exists());
    }

    #[test]
    fn a_sweep_deletes_only_unused_temporary_projects() {
        let base = scratch("sweep");
        let made = |name: &str, with_lock: bool| {
            let path = base.join(name);
            std::fs::create_dir_all(path.join("lineages")).unwrap();
            if with_lock {
                File::create(path.join(TEMP_LOCK)).unwrap();
            }
            path
        };
        let in_use = made("tyrosine-temp-1-0", true);
        let held = File::open(in_use.join(TEMP_LOCK)).unwrap();
        held.try_lock().unwrap();
        let abandoned = made("tyrosine-temp-2-0", true);
        let half_made = made("tyrosine-temp-3-0", false);
        let not_ours = made("something-else", false);

        // Too young: nothing is deleted.
        sweep_temporary(&base, Duration::from_secs(3600));
        for path in [&in_use, &abandoned, &half_made, &not_ours] {
            assert!(path.exists(), "{}", path.display());
        }
        // Old enough: only the folders without a live owner go.
        sweep_temporary(&base, Duration::ZERO);
        assert!(in_use.exists() && not_ours.exists());
        assert!(!abandoned.exists() && !half_made.exists());
        drop(held);
        sweep_temporary(&base, Duration::ZERO);
        assert!(!in_use.exists(), "free once its owner is gone");
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn a_temporary_project_is_locked_while_in_use() {
        let project = Project::temporary().unwrap();
        let lock = File::open(project.path().join(TEMP_LOCK)).unwrap();
        assert!(lock.try_lock().is_err(), "held by its owner");
        let path = project.path().to_owned();
        drop(project);
        assert!(!path.exists());
    }

    #[test]
    fn roots_hold_named_projects() {
        let root = scratch("root");
        assert!(
            Project::list_in_root(&root).unwrap().is_empty(),
            "a missing root has none"
        );
        for name in ["b", "a-1"] {
            Project::open(Project::path_in_root(&root, name).unwrap()).unwrap();
        }
        // Not projects: a stray file, a folder without lineages/, an unusable name.
        std::fs::write(root.join("projects").join("file"), "").unwrap();
        std::fs::create_dir_all(root.join("projects").join("empty")).unwrap();
        std::fs::create_dir_all(root.join("projects").join("bad name").join("lineages")).unwrap();
        assert_eq!(Project::list_in_root(&root).unwrap(), ["a-1", "b"]);
        assert!(matches!(
            Project::path_in_root(&root, ".."),
            Err(TyrosineError::InvalidProjectName { .. })
        ));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn default_paths_are_named_projects_in_the_default_root() {
        if let Some(root) = Project::default_root() {
            assert_eq!(
                Project::default_path("xor-1_b").unwrap(),
                root.join("projects").join("xor-1_b")
            );
        }
        for bad in ["", "../x", "a/b", "a b", ".", &"x".repeat(65)] {
            assert!(
                matches!(
                    Project::default_path(bad),
                    Err(TyrosineError::InvalidProjectName { .. })
                ),
                "{bad:?} was accepted"
            );
        }
    }

    fn env_of(vars: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
        |name| {
            vars.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| OsString::from(v))
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn the_default_root_follows_xdg() {
        let root = default_root_from(env_of(&[("HOME", "/home/a"), ("XDG_DATA_HOME", "/data")]));
        assert_eq!(root, Some(PathBuf::from("/data/tyrosine")));
        let root = default_root_from(env_of(&[("HOME", "/home/a")]));
        assert_eq!(root, Some(PathBuf::from("/home/a/.local/share/tyrosine")));
        // An empty or relative XDG_DATA_HOME is ignored.
        for bad in [
            &[("HOME", "/home/a"), ("XDG_DATA_HOME", "")],
            &[("HOME", "/home/a"), ("XDG_DATA_HOME", "rel")],
        ] {
            assert_eq!(
                default_root_from(env_of(bad)),
                Some(PathBuf::from("/home/a/.local/share/tyrosine"))
            );
        }
        assert_eq!(default_root_from(env_of(&[])), None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_default_root_is_in_application_support() {
        let root = default_root_from(env_of(&[("HOME", "/Users/a"), ("XDG_DATA_HOME", "/data")]));
        assert_eq!(
            root,
            Some(PathBuf::from(
                "/Users/a/Library/Application Support/tyrosine"
            ))
        );
        assert_eq!(default_root_from(env_of(&[])), None);
    }

    #[cfg(windows)]
    #[test]
    fn the_default_root_is_in_local_app_data() {
        let root = default_root_from(env_of(&[("LOCALAPPDATA", r"C:\Users\a\AppData\Local")]));
        assert_eq!(
            root,
            Some(PathBuf::from(r"C:\Users\a\AppData\Local\tyrosine"))
        );
        assert_eq!(default_root_from(env_of(&[("HOME", r"C:\Users\a")])), None);
    }
}
