// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Projects: folders that hold runs.
//!
//! A [`Project`] is a folder on disk holding any number of runs, each in
//! `runs/<run id>/`. It is how runs are created, resumed, forked and looked at.
//!
//! Reading (listing runs, generations and lineages) never writes and never takes a lock,
//! so it can be done while runs are active, in this or another process. Every file is
//! replaced atomically, so it always sees complete files; a generation that is being
//! recorded right now is either there or not yet. It always reads what is actually on
//! disk: the manifest (a cache, see `manifest.rs`) is not used, so a stale manifest can
//! never show up here.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;
use crate::persist;
use crate::population::{IndividualId, Parents};
use crate::run::{
    ForkOrigin, LoadedGeneration, Run, RunConfig, RunId, is_plain_name, load_generation,
    read_run_file, run_config,
};
use crate::storage::{DirStorage, Storage};
use crate::views::{GenerationSummary, GenomeView, IndividualView, SpeciesView};

/// A folder that holds runs: where runs are created, resumed, forked and looked at.
///
/// A project is any folder with a `runs/` subfolder. Keep it in Tyrosine's default
/// location, shared with `tyrosine-server`, with [`Project::named`], or choose the
/// folder yourself with [`Project::open_or_create`] ([`Project::create`] and
/// [`Project::open`] are the strict forms):
///
/// ```no_run
/// use tyrosine::{Project, Run, RunConfig};
///
/// # fn main() -> Result<(), tyrosine::TyrosineError> {
/// // A named project in the default location, which the server sees too...
/// let project: Project = Project::named("xor")?;
/// // ...or a folder you choose.
/// let mine: Project = Project::open_or_create("experiments/xor")?;
///
/// let run: Run = project.create_run(RunConfig::new(2, 1))?; // ID "000001"
/// drop(run);
/// let run: Run = project.open_run("000001")?; // resumed
/// # Ok(())
/// # }
/// ```
///
/// A `Project` is only a handle: any number of them may refer to the same folder, in
/// any number of processes. Each run inside can be open in only one place at a time.
pub struct Project {
    storage: Arc<dyn Storage>,
    path: PathBuf,
}

/// A run found in a project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RunSummary {
    /// The run's ID.
    pub id: RunId,
    /// The configuration the run was created with.
    pub config: RunConfig,
    /// The newest recorded generation, if any.
    pub latest_generation: Option<u64>,
    /// Where the run was forked from, if it is a fork.
    pub forked_from: Option<ForkOrigin>,
}

/// One recorded generation: the population as it was when its fitness was submitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenerationRecord {
    /// Best and mean fitness, and the number of species.
    pub summary: GenerationSummary,
    /// In population order, with `fitness` set.
    pub individuals: Vec<IndividualView>,
    /// `genomes[i]` belongs to `individuals[i]`.
    pub genomes: Vec<GenomeView>,
    /// The species of this generation. Their `best_fitness` includes this generation's
    /// fitness.
    pub species: Vec<SpeciesView>,
}

/// The ancestry and descendants of an individual, within the recorded generations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Lineage {
    /// The individual this is about.
    pub individual: IndividualId,
    /// The generations in which this individual exists (more than one for elites).
    pub generations: Vec<u64>,
    /// Every ancestor, each with its parents, nearest first.
    pub ancestors: Vec<(IndividualId, Parents)>,
    /// Every individual descending from this one, in order of first appearance.
    pub descendants: Vec<IndividualId>,
}

impl Project {
    // --- Finding a project -----------------------------------------------------------

    /// Open the project called `name` in Tyrosine's default location, creating it first
    /// if there is none. The default location is your system's folder for application
    /// data (see [`Project::default_root`]); `tyrosine-server` keeps its projects there
    /// too, so a project made here can also be used through the server, and the other
    /// way round.
    ///
    /// `name` must be 1 to 64 ASCII letters, digits, `-` or `_`. To keep a project in a
    /// folder of your choice instead, use [`Project::open_or_create`].
    pub fn named(name: &str) -> Result<Project, TyrosineError> {
        Project::open_or_create(Project::default_path(name)?)
    }

    /// Create a new project in the folder `path`. The folder may already exist (and may
    /// hold other files), but must not already be a project.
    pub fn create(path: impl Into<PathBuf>) -> Result<Project, TyrosineError> {
        let path = path.into();
        if is_project(&path) {
            return Err(TyrosineError::ProjectExists {
                path: path.display().to_string(),
            });
        }
        Project::open_or_create(path)
    }

    /// Open the existing project in the folder `path`.
    pub fn open(path: impl Into<PathBuf>) -> Result<Project, TyrosineError> {
        let path = path.into();
        if !is_project(&path) {
            return Err(TyrosineError::ProjectNotFound {
                path: path.display().to_string(),
            });
        }
        Ok(Project::at(path))
    }

    /// Open the project in the folder `path`, creating it first if there is none.
    pub fn open_or_create(path: impl Into<PathBuf>) -> Result<Project, TyrosineError> {
        let path = path.into();
        let runs = path.join("runs");
        std::fs::create_dir_all(&runs).map_err(|e| TyrosineError::Persistence {
            committed: false,
            path: runs.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(Project::at(path))
    }

    fn at(path: PathBuf) -> Project {
        Project {
            storage: Arc::new(DirStorage::new(path.clone())),
            path,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_storage(storage: Arc<dyn Storage>) -> Project {
        Project {
            storage,
            path: PathBuf::from("(memory)"),
        }
    }

    /// The project's folder.
    pub fn path(&self) -> &Path {
        &self.path
    }

    // --- Runs ------------------------------------------------------------------------

    /// Create a new run and its generation 0.
    ///
    /// The run gets the next free ID (`000001`, `000002`, …) and lives in
    /// `runs/<id>/`. From then on every evaluated generation is saved as soon as it is
    /// submitted, so the run can be resumed with [`Project::open_run`] (keep its
    /// [`Run::id`]), forked with [`Project::fork_run`] and looked at with the methods
    /// below.
    pub fn create_run(&self, config: RunConfig) -> Result<Run, TyrosineError> {
        Run::create_in(self.storage.clone(), config)
    }

    /// Open the run `id` to continue it, repairing anything an interrupted operation
    /// left behind.
    ///
    /// A run can be open in only one `Run` at a time, in this or any other process.
    /// Opening it again returns [`TyrosineError::RunBusy`] until the first one is dropped.
    pub fn open_run(&self, id: &str) -> Result<Run, TyrosineError> {
        Run::open_in(self.storage.clone(), id)
    }

    /// Start a new run from generation `generation` of the run `source`.
    ///
    /// The new run gets its own ID. Its current generation is the source's generation
    /// `generation` exactly as it was before that generation was evaluated, so the next
    /// fitness submission decides how the fork continues: submitting the same fitness as
    /// the source did reproduces the source's next generation exactly, and different
    /// fitness gives a new, equally deterministic branch. Recorded generations
    /// `0..generation` are copied, so the new run's history is complete on its own.
    /// The source run is not changed.
    pub fn fork_run(&self, source: &str, generation: u64) -> Result<Run, TyrosineError> {
        Run::fork_in(self.storage.clone(), source, generation)
    }

    // --- Looking at runs (read-only) -------------------------------------------------

    /// Every run in the project, by ID.
    ///
    /// Folders without a `run.msgpack` are skipped: they are left over from a crash
    /// while creating a run. A run whose `run.msgpack` exists but cannot be read is an
    /// error, so damage is never hidden.
    pub fn runs(&self) -> Result<Vec<RunSummary>, TyrosineError> {
        let mut runs = Vec::new();
        for id in self.list("runs")? {
            let file = match read_run_file(self.storage.as_ref(), &id) {
                Ok(file) => file,
                Err(TyrosineError::RunNotFound { .. }) => continue,
                Err(e) => return Err(e),
            };
            runs.push(RunSummary {
                latest_generation: self.recorded_generations(&id)?.last().copied(),
                config: run_config(&file),
                forked_from: file.forked_from.as_ref().map(|f| ForkOrigin {
                    run: f.run.clone(),
                    generation: f.generation,
                }),
                id,
            });
        }
        Ok(runs)
    }

    /// The recorded (evaluated) generation numbers of a run, ascending.
    pub fn generations(&self, run: &str) -> Result<Vec<u64>, TyrosineError> {
        read_run_file(self.storage.as_ref(), run)?;
        self.recorded_generations(run)
    }

    /// One recorded generation.
    pub fn generation(
        &self,
        run: &str,
        generation: u64,
    ) -> Result<GenerationRecord, TyrosineError> {
        let LoadedGeneration {
            record, population, ..
        } = load_generation(self.storage.as_ref(), run, generation)?;

        let individuals: Vec<_> = population
            .individuals()
            .iter()
            .zip(&record.fitness)
            .enumerate()
            .map(|(position, (i, &f))| IndividualView::new(position, i, Some(f)))
            .collect();
        let genomes = population
            .individuals()
            .iter()
            .map(|i| GenomeView::from_genome(&i.genome))
            .collect();

        // The stored species were last updated before this generation was evaluated;
        // bring in this generation's fitness the way `evolve` does.
        let species = population
            .species()
            .iter()
            .map(|s| {
                let mut s = s.clone();
                let best = s
                    .members
                    .iter()
                    .map(|&m| record.fitness[m])
                    .fold(f64::NEG_INFINITY, f64::max);
                s.record_fitness(best, generation);
                SpeciesView::from_species(&s)
            })
            .collect();

        Ok(GenerationRecord {
            summary: GenerationSummary {
                generation,
                best_fitness: record.summary.best_fitness,
                mean_fitness: record.summary.mean_fitness,
                num_species: record.summary.num_species as usize,
            },
            individuals,
            genomes,
            species,
        })
    }

    /// The ancestry and descendants of an individual.
    ///
    /// Only recorded generations are searched, so an individual of the current,
    /// not yet evaluated generation is not found, and the last recorded generation's
    /// individuals have no descendants yet. This reads every recorded generation of the
    /// run, which is fine for now; an index can come later.
    pub fn lineage(&self, run: &str, individual: IndividualId) -> Result<Lineage, TyrosineError> {
        let generations = self.generations(run)?;

        // What each individual descended from (an ID always has the same parents), and
        // the generations of the one we are asked about, in order of first appearance.
        let mut parents: BTreeMap<IndividualId, Parents> = BTreeMap::new();
        let mut appears_in = Vec::new();
        let mut descendants = Vec::new();
        let mut descendant_set = BTreeSet::new();
        for &g in &generations {
            let loaded = load_generation(self.storage.as_ref(), run, g)?;
            let mut present = false;
            for ind in loaded.population.individuals() {
                present |= ind.id == individual;
                if parents.insert(ind.id, ind.parents).is_some() {
                    continue; // an elite carried over from an earlier generation
                }
                let derives = parent_ids(ind.parents)
                    .iter()
                    .any(|p| *p == individual || descendant_set.contains(p));
                if derives {
                    descendant_set.insert(ind.id);
                    descendants.push(ind.id);
                }
            }
            if present {
                appears_in.push(g);
            }
        }
        if appears_in.is_empty() {
            return Err(TyrosineError::IndividualNotFound {
                run: run.to_owned(),
                individual,
            });
        }

        // Ancestors, breadth first, so the nearest come first.
        let mut ancestors = Vec::new();
        let mut seen = BTreeSet::from([individual]);
        let mut queue: VecDeque<IndividualId> = parent_ids(parents[&individual]).into();
        while let Some(id) = queue.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let Some(&p) = parents.get(&id) else {
                return Err(TyrosineError::Corrupt {
                    path: format!("runs/{run}/generations"),
                    message: format!("individual {id} is a parent but is not recorded anywhere"),
                });
            };
            ancestors.push((id, p));
            queue.extend(parent_ids(p));
        }

        Ok(Lineage {
            individual,
            generations: appears_in,
            ancestors,
            descendants,
        })
    }

    fn list(&self, dir: &str) -> Result<Vec<String>, TyrosineError> {
        self.storage
            .list(dir)
            .map_err(|e| TyrosineError::Persistence {
                committed: false,
                path: dir.to_owned(),
                message: e.to_string(),
            })
    }

    fn recorded_generations(&self, run: &str) -> Result<Vec<u64>, TyrosineError> {
        let mut generations: Vec<u64> = self
            .list(&format!("runs/{run}/generations"))?
            .iter()
            .filter_map(|n| persist::parse_generation_file_name(n))
            .collect();
        generations.sort_unstable();
        Ok(generations)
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
            committed: false,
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
            Err(e) => {
                return Err(TyrosineError::Persistence {
                    committed: false,
                    path: dir.display().to_string(),
                    message: e.to_string(),
                });
            }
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

/// A folder is a project if it has a `runs/` folder.
fn is_project(path: &Path) -> bool {
    path.join("runs").is_dir()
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

fn parent_ids(parents: Parents) -> Vec<IndividualId> {
    match parents {
        Parents::None => vec![],
        Parents::One(a) => vec![a],
        Parents::Two(a, b) => vec![a, b],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NeatConfig;
    use crate::run::{Run, memory_storage};

    fn config() -> RunConfig {
        RunConfig {
            num_inputs: 2,
            num_outputs: 1,
            population_size: 20,
            seed: 11,
            neat: NeatConfig::default(),
        }
    }

    #[test]
    fn works_on_in_memory_storage_and_never_writes() {
        let storage = memory_storage();
        let mut run = Run::create_in(storage.clone(), config()).unwrap();
        for _ in 0..4 {
            let fitness: Vec<f64> = (0..20).map(|i| f64::from(i % 7)).collect();
            run.evolve(&fitness).unwrap();
        }
        let id = run.id().to_owned();

        // From here on any write would fail and mark the storage as crashed.
        storage.crash_after(0);
        let history = Project::with_storage(storage.clone());
        let runs = history.runs().unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].latest_generation, Some(3));
        assert_eq!(history.generations(&id).unwrap(), vec![0, 1, 2, 3]);
        let record = history.generation(&id, 2).unwrap();
        assert_eq!(record.individuals.len(), 20);
        assert_eq!(record.summary.best_fitness, 6.0);
        let some = record.individuals[0].id;
        history.lineage(&id, some).unwrap();
        assert!(!storage.crashed(), "reading must not write");
    }

    #[test]
    fn a_missing_or_future_generation_is_not_found() {
        let storage = memory_storage();
        let run = Run::create_in(storage.clone(), config()).unwrap();
        let history = Project::with_storage(storage);
        assert_eq!(history.generations(run.id()).unwrap(), Vec::<u64>::new());
        assert_eq!(
            history.generation(run.id(), 0),
            Err(TyrosineError::GenerationNotFound {
                run: run.id().to_owned(),
                generation: 0
            })
        );
        assert!(matches!(
            history.lineage(run.id(), 0),
            Err(TyrosineError::IndividualNotFound { .. })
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
    fn create_open_and_open_or_create_agree_on_what_a_project_is() {
        let path = scratch("modes");
        // Nothing there yet: open refuses, create and open_or_create work.
        assert!(matches!(
            Project::open(&path),
            Err(TyrosineError::ProjectNotFound { .. })
        ));
        let project = Project::create(&path).unwrap();
        assert_eq!(project.path(), path);
        assert!(path.join("runs").is_dir());
        assert!(project.runs().unwrap().is_empty());
        // Now it exists: create refuses, the others open it.
        assert!(matches!(
            Project::create(&path),
            Err(TyrosineError::ProjectExists { .. })
        ));
        Project::open(&path).unwrap();
        Project::open_or_create(&path).unwrap();

        // A run made through one handle is seen, resumed and forked through another.
        let mut run = project.create_run(config()).unwrap();
        let id = run.id().to_owned();
        assert_eq!(id, "000001");
        run.evolve(&[1.0; 20]).unwrap();
        drop(run);
        let other = Project::open(&path).unwrap();
        assert_eq!(other.runs().unwrap()[0].id, id);
        assert_eq!(other.open_run(&id).unwrap().generation(), 1);
        let fork = other.fork_run(&id, 0).unwrap();
        assert_eq!(fork.id(), "000002");
        drop(fork);
        assert_eq!(project.runs().unwrap().len(), 2);
        std::fs::remove_dir_all(&path).unwrap();

        // A folder with other files becomes a project without disturbing them.
        let path = scratch("existing");
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("notes.txt"), "mine").unwrap();
        Project::create(&path).unwrap();
        assert_eq!(
            std::fs::read_to_string(path.join("notes.txt")).unwrap(),
            "mine"
        );
        std::fs::remove_dir_all(&path).unwrap();
    }

    #[test]
    fn roots_hold_named_projects() {
        let root = scratch("root");
        assert!(
            Project::list_in_root(&root).unwrap().is_empty(),
            "a missing root has none"
        );
        for name in ["b", "a-1"] {
            Project::create(Project::path_in_root(&root, name).unwrap()).unwrap();
        }
        // Not projects: a stray file, a folder without runs/, an unusable name.
        std::fs::write(root.join("projects").join("file"), "").unwrap();
        std::fs::create_dir_all(root.join("projects").join("empty")).unwrap();
        std::fs::create_dir_all(root.join("projects").join("bad name").join("runs")).unwrap();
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
