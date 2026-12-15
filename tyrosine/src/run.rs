// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Runs: a population plus its persistent history (plan §2.6).
//!
//! # Files
//!
//! ```text
//! <root>/runs/<run-id>/run.msgpack                       static metadata and configuration
//! <root>/runs/<run-id>/working.msgpack                   the current, unevaluated generation
//! <root>/runs/<run-id>/generations/generation-NNNNNN.msgpack   evaluated generations
//! ```
//!
//! # Commit protocol
//!
//! A generation file holds the population exactly as it was evaluated (including the
//! random generator and counters) together with the submitted fitness values. Because
//! evolution is deterministic, the next generation can always be computed again from the
//! newest generation file. That gives one simple rule:
//!
//! **The newest generation file is the commit point.** If generation `L` is the newest,
//! the current generation is `L + 1`: it is read from `working.msgpack` if that file holds
//! generation `L + 1`, and recomputed from generation file `L` otherwise.
//!
//! - `evolve`: write generation file `k` (commit), then `working.msgpack` for `k + 1`.
//! - `finalize_generation`: write generation file `k` (commit), then delete
//!   `working.msgpack`. Reopening the run recomputes `k + 1`, so finalized runs can
//!   always be resumed.
//! - A crash at any point leaves either the old state (nothing committed) or a committed
//!   generation file, and reopening repairs everything else.
//! - Without any generation file, the current generation is `working.msgpack`, or, if
//!   even that is missing, generation 0 recreated from the seed.

// TODO(Phase 6): manifest.msgpack (a rebuildable index of runs), an advisory lock file
// per run, `History` for reading past generations, and TOML configuration files.

use std::path::PathBuf;
use std::sync::Arc;

use crate::config::NeatConfig;
use crate::error::TyrosineError;
use crate::persist::{self, DecodeError, v1};
use crate::population::Population;
#[cfg(test)]
use crate::storage::MemStorage;
use crate::storage::{DirStorage, Storage};

/// Identifies a run under a persistence root.
pub type RunId = String;

/// Everything needed to create a run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunConfig {
    pub num_inputs: usize,
    pub num_outputs: usize,
    pub population_size: usize,
    /// The run seed. The same seed, configuration and fitness values always give the
    /// same results.
    pub seed: u64,
    pub neat: NeatConfig,
}

/// Where a run keeps its history.
#[derive(Debug, Clone, PartialEq)]
pub enum Persistence {
    /// Nothing is written; the run has no history.
    InMemory,
    /// History is kept under this root directory.
    Directory(PathBuf),
}

/// Where a forked run came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkOrigin {
    /// The run that was forked.
    pub run: RunId,
    /// The generation of that run the fork starts at.
    pub generation: u64,
}

/// A run: an evolving population and, unless it is in memory, its history on disk.
pub struct Run {
    id: RunId,
    config: RunConfig,
    population: Population,
    store: Option<Store>,
    finalized: bool,
    forked_from: Option<ForkOrigin>,
}

struct Store {
    storage: Arc<dyn Storage>,
    /// `runs/<id>`
    dir: String,
}

impl Run {
    /// Create a run and its generation 0.
    pub fn create(config: RunConfig, persistence: Persistence) -> Result<Run, TyrosineError> {
        match persistence {
            Persistence::InMemory => {
                let population = new_population(&config)?;
                Ok(Run {
                    id: "memory".into(),
                    config,
                    population,
                    store: None,
                    finalized: false,
                    forked_from: None,
                })
            }
            Persistence::Directory(root) => Run::create_in(Arc::new(DirStorage::new(root)), config),
        }
    }

    /// Open an existing run to continue it, repairing anything an interrupted operation
    /// left behind.
    pub fn open(root: impl Into<PathBuf>, id: &str) -> Result<Run, TyrosineError> {
        let storage = DirStorage::new(root);
        let dir = format!("runs/{id}");
        for d in [dir.clone(), format!("{dir}/generations")] {
            storage
                .remove_stale_temp_files(&d)
                .map_err(|e| io_error(&d, e, false))?;
        }
        Run::open_in(Arc::new(storage), id)
    }

    /// Start a new run from generation `generation` of an existing run.
    ///
    /// The new run gets its own ID. Its current generation is the source's generation
    /// `generation` exactly as it was before that generation was evaluated, so the next
    /// fitness submission decides how the fork continues: submitting the same fitness as
    /// the source did reproduces the source's next generation exactly, and different
    /// fitness gives a new, equally deterministic branch. Recorded generations
    /// `0..generation` are copied, so the new run's history is complete on its own.
    /// The source run is not changed.
    pub fn fork(
        root: impl Into<PathBuf>,
        source: &str,
        generation: u64,
    ) -> Result<Run, TyrosineError> {
        Run::fork_in(Arc::new(DirStorage::new(root)), source, generation)
    }

    /// Where this run was forked from, if it is a fork.
    pub fn forked_from(&self) -> Option<&ForkOrigin> {
        self.forked_from.as_ref()
    }

    /// The run's ID.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The configuration the run was created with.
    pub fn config(&self) -> &RunConfig {
        &self.config
    }

    /// The current population.
    // Phase 5 replaces this with read-only views and batch activation on `Run`.
    pub fn population(&self) -> &Population {
        &self.population
    }

    /// The current generation number.
    pub fn generation(&self) -> u64 {
        self.population.generation()
    }

    /// Record the evaluated generation and evolve the next one.
    ///
    /// On `Err(Persistence { committed: false, .. })` or any validation error, nothing
    /// changed. On `Err(Persistence { committed: true, .. })` the generation was recorded
    /// and the run moved on; only the working file could not be written, and it is
    /// rebuilt when the run is next opened.
    pub fn evolve(&mut self, fitness: &[f64]) -> Result<(), TyrosineError> {
        if self.finalized {
            return Err(TyrosineError::RunFinalized);
        }
        let next = self.population.evolved(fitness)?;
        if let Some(store) = &self.store {
            store.write_generation(&self.population, fitness)?;
        }
        self.population = next;
        if let Some(store) = &self.store {
            store.write_working(&self.population)?;
        }
        Ok(())
    }

    /// Record the evaluated generation without evolving, and end this session. The run
    /// can be reopened later with [`Run::open`], which continues it from this generation.
    pub fn finalize_generation(&mut self, fitness: &[f64]) -> Result<(), TyrosineError> {
        if self.finalized {
            return Err(TyrosineError::RunFinalized);
        }
        self.population.validate_fitness(fitness)?;
        if let Some(store) = &self.store {
            store.write_generation(&self.population, fitness)?;
            self.finalized = true;
            let path = format!("{}/working.msgpack", store.dir);
            store
                .storage
                .remove(&path)
                .map_err(|e| io_error(&path, e, true))?;
        }
        self.finalized = true;
        Ok(())
    }

    pub(crate) fn create_in(
        storage: Arc<dyn Storage>,
        config: RunConfig,
    ) -> Result<Run, TyrosineError> {
        let population = new_population(&config)?;

        let id = claim_run_id(storage.as_ref())?;

        let store = Store {
            storage,
            dir: format!("runs/{id}"),
        };
        let run_file = v1::RunFile {
            run_id: id.clone(),
            num_inputs: config.num_inputs as u32,
            num_outputs: config.num_outputs as u32,
            population_size: config.population_size as u64,
            seed: config.seed,
            config: config.neat.clone(),
            forked_from: None,
        };
        let path = format!("{}/run.msgpack", store.dir);
        store
            .storage
            .write_atomic(&path, &persist::encode_named(persist::KIND_RUN, &run_file))
            .map_err(|e| io_error(&path, e, false))?;
        // From here on the run exists: generation 0 can always be recreated from the seed.
        store.write_working(&population)?;
        Ok(Run {
            id,
            config,
            population,
            store: Some(store),
            finalized: false,
            forked_from: None,
        })
    }

    pub(crate) fn open_in(storage: Arc<dyn Storage>, id: &str) -> Result<Run, TyrosineError> {
        let store = Store {
            storage,
            dir: format!("runs/{id}"),
        };

        let run_path = format!("{}/run.msgpack", store.dir);
        let run_file: v1::RunFile = match store.read(&run_path, persist::KIND_RUN)? {
            Some(f) => f,
            None => return Err(TyrosineError::RunNotFound { id: id.to_owned() }),
        };
        let config = run_config(&run_file);
        let forked_from = run_file.forked_from.as_ref().map(|f| ForkOrigin {
            run: f.run.clone(),
            generation: f.generation,
        });
        let load = |state: &v1::PopulationState, path: &str| {
            Population::from_state(
                config.neat.clone(),
                run_file.num_inputs,
                run_file.num_outputs,
                config.population_size,
                state,
            )
            .map_err(|message| TyrosineError::Corrupt {
                path: path.to_owned(),
                message,
            })
        };

        let generations_dir = format!("{}/generations", store.dir);
        let newest = store
            .storage
            .list(&generations_dir)
            .map_err(|e| io_error(&generations_dir, e, false))?
            .iter()
            .filter_map(|n| persist::parse_generation_file_name(n))
            .max();
        let working_path = format!("{}/working.msgpack", store.dir);
        let working: Option<v1::WorkingFile> = store.read(&working_path, persist::KIND_WORKING)?;
        let working_generation = working.as_ref().map(|w| w.state.generation);
        let corrupt = |message: String| TyrosineError::Corrupt {
            path: working_path.clone(),
            message,
        };

        let population = match (newest, working) {
            (Some(l), Some(w)) if w.state.generation == l + 1 => load(&w.state, &working_path)?,
            (Some(l), _) => {
                if working_generation.is_some_and(|w| w > l + 1) {
                    return Err(corrupt(format!(
                        "holds generation {}, but the newest record is {l}",
                        working_generation.unwrap_or(0)
                    )));
                }
                // Recompute the generation after the newest record.
                let path = format!("{generations_dir}/{}", persist::generation_file_name(l));
                let record: v1::GenerationFile = store
                    .read(&path, persist::KIND_GENERATION)?
                    .ok_or_else(|| TyrosineError::Corrupt {
                        path: path.clone(),
                        message: "listed but unreadable".into(),
                    })?;
                if record.state.generation != l {
                    return Err(TyrosineError::Corrupt {
                        path,
                        message: "generation number does not match the file name".into(),
                    });
                }
                let evaluated = load(&record.state, &path)?;
                let next =
                    evaluated
                        .evolved(&record.fitness)
                        .map_err(|e| TyrosineError::Corrupt {
                            path: path.clone(),
                            message: e.to_string(),
                        })?;
                // Best effort: if this fails, the next `evolve` or `open` repairs it again.
                let _ = store.write_working(&next);
                next
            }
            (None, Some(w)) if w.state.generation == 0 => load(&w.state, &working_path)?,
            (None, Some(w)) => {
                return Err(corrupt(format!(
                    "holds generation {}, but no generation is recorded",
                    w.state.generation
                )));
            }
            (None, None) => {
                // The run was created but generation 0 was never saved: recreate it.
                let population = new_population(&config)?;
                let _ = store.write_working(&population);
                population
            }
        };

        Ok(Run {
            id: id.to_owned(),
            config,
            population,
            store: Some(store),
            finalized: false,
            forked_from,
        })
    }

    pub(crate) fn fork_in(
        storage: Arc<dyn Storage>,
        source: &str,
        generation: u64,
    ) -> Result<Run, TyrosineError> {
        let source_dir = format!("runs/{source}");
        let source_store = Store {
            storage: storage.clone(),
            dir: source_dir.clone(),
        };
        let run_path = format!("{source_dir}/run.msgpack");
        let Some(source_file): Option<v1::RunFile> =
            source_store.read(&run_path, persist::KIND_RUN)?
        else {
            return Err(TyrosineError::RunNotFound {
                id: source.to_owned(),
            });
        };

        // The population exactly as it was before generation `generation` was evaluated.
        let record_path = format!(
            "{source_dir}/generations/{}",
            persist::generation_file_name(generation)
        );
        let Some(record): Option<v1::GenerationFile> =
            source_store.read(&record_path, persist::KIND_GENERATION)?
        else {
            return Err(TyrosineError::GenerationNotFound {
                run: source.to_owned(),
                generation,
            });
        };
        let config = run_config(&source_file);
        let population = Population::from_state(
            config.neat.clone(),
            source_file.num_inputs,
            source_file.num_outputs,
            config.population_size,
            &record.state,
        )
        .map_err(|message| TyrosineError::Corrupt {
            path: record_path.clone(),
            message,
        })?;
        if population.generation() != generation {
            return Err(TyrosineError::Corrupt {
                path: record_path,
                message: "generation number does not match the file name".into(),
            });
        }

        // Build the new run. `run.msgpack` is written last: until it exists, the
        // directory is not a run, so a crash part-way through leaves nothing visible.
        let id = claim_run_id(storage.as_ref())?;
        let store = Store {
            storage,
            dir: format!("runs/{id}"),
        };
        for g in 0..generation {
            let name = persist::generation_file_name(g);
            let from = format!("{source_dir}/generations/{name}");
            let to = format!("{}/generations/{name}", store.dir);
            let bytes = store
                .storage
                .read(&from)
                .map_err(|e| io_error(&from, e, false))?
                .ok_or_else(|| TyrosineError::GenerationNotFound {
                    run: source.to_owned(),
                    generation: g,
                })?;
            store
                .storage
                .write_atomic(&to, &bytes)
                .map_err(|e| io_error(&to, e, false))?;
        }
        store.write_working(&population).map_err(|e| match e {
            TyrosineError::Persistence { path, message, .. } => TyrosineError::Persistence {
                committed: false,
                path,
                message,
            },
            other => other,
        })?;
        let forked_from = ForkOrigin {
            run: source.to_owned(),
            generation,
        };
        let run_file = v1::RunFile {
            run_id: id.clone(),
            forked_from: Some(v1::ForkRecord {
                run: forked_from.run.clone(),
                generation,
            }),
            ..source_file
        };
        let path = format!("{}/run.msgpack", store.dir);
        store
            .storage
            .write_atomic(&path, &persist::encode_named(persist::KIND_RUN, &run_file))
            .map_err(|e| io_error(&path, e, false))?;

        Ok(Run {
            id,
            config,
            population,
            store: Some(store),
            finalized: false,
            forked_from: Some(forked_from),
        })
    }
}

/// Claim the next free run ID by creating its directory.
fn claim_run_id(storage: &dyn Storage) -> Result<RunId, TyrosineError> {
    let existing = storage
        .list("runs")
        .map_err(|e| io_error("runs", e, false))?;
    let mut number = existing
        .iter()
        .filter_map(|n| n.parse::<u64>().ok())
        .max()
        .map_or(1, |m| m + 1);
    loop {
        let id = format!("{number:06}");
        let dir = format!("runs/{id}");
        if storage
            .create_dir(&dir)
            .map_err(|e| io_error(&dir, e, false))?
        {
            return Ok(id);
        }
        number += 1;
    }
}

fn run_config(file: &v1::RunFile) -> RunConfig {
    RunConfig {
        num_inputs: file.num_inputs as usize,
        num_outputs: file.num_outputs as usize,
        population_size: file.population_size as usize,
        seed: file.seed,
        neat: file.config.clone(),
    }
}

fn new_population(config: &RunConfig) -> Result<Population, TyrosineError> {
    Population::new(
        config.num_inputs,
        config.num_outputs,
        config.population_size,
        config.seed,
        config.neat.clone(),
    )
}

fn io_error(path: &str, e: std::io::Error, committed: bool) -> TyrosineError {
    TyrosineError::Persistence {
        committed,
        path: path.to_owned(),
        message: e.to_string(),
    }
}

impl Store {
    fn read<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        kind: &str,
    ) -> Result<Option<T>, TyrosineError> {
        let Some(bytes) = self
            .storage
            .read(path)
            .map_err(|e| io_error(path, e, false))?
        else {
            return Ok(None);
        };
        match persist::decode(kind, &bytes) {
            Ok(v) => Ok(Some(v)),
            Err(DecodeError::UnsupportedVersion(found)) => Err(TyrosineError::UnsupportedFormat {
                path: path.to_owned(),
                found,
                supported: persist::FORMAT_VERSION,
            }),
            Err(DecodeError::Corrupt(message)) => Err(TyrosineError::Corrupt {
                path: path.to_owned(),
                message,
            }),
        }
    }

    /// Record an evaluated generation: the commit point. Failure means nothing changed.
    fn write_generation(
        &self,
        population: &Population,
        fitness: &[f64],
    ) -> Result<(), TyrosineError> {
        let best = fitness.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = fitness.iter().sum::<f64>() / fitness.len() as f64;
        let record = v1::GenerationFile {
            fitness: fitness.to_vec(),
            summary: v1::Summary {
                best_fitness: best,
                mean_fitness: mean,
                num_species: population.num_species() as u64,
            },
            state: population.to_state(),
        };
        let path = format!(
            "{}/generations/{}",
            self.dir,
            persist::generation_file_name(population.generation())
        );
        self.storage
            .write_atomic(
                &path,
                &persist::encode_compact(persist::KIND_GENERATION, &record),
            )
            .map_err(|e| io_error(&path, e, false))
    }

    /// Save the current generation. Called after a commit, so failure is reported as
    /// `committed: true`.
    fn write_working(&self, population: &Population) -> Result<(), TyrosineError> {
        let path = format!("{}/working.msgpack", self.dir);
        let working = v1::WorkingFile {
            state: population.to_state(),
        };
        self.storage
            .write_atomic(
                &path,
                &persist::encode_compact(persist::KIND_WORKING, &working),
            )
            .map_err(|e| io_error(&path, e, true))
    }
}

/// A storage for tests that keeps everything in memory.
#[cfg(test)]
pub(crate) fn memory_storage() -> Arc<MemStorage> {
    Arc::new(MemStorage::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> RunConfig {
        RunConfig {
            num_inputs: 2,
            num_outputs: 1,
            population_size: 40,
            seed: 99,
            neat: NeatConfig::default(),
        }
    }

    /// Fitness depends only on the networks, so a replayed generation gets the same values.
    fn fitness(pop: &Population) -> Vec<f64> {
        (0..pop.size())
            .map(|i| pop.activate(i, &[1.0, -0.5]).unwrap()[0] * 8.0 - 3.0)
            .collect()
    }

    /// The population after `generations` evolutions, without any persistence.
    fn reference(generations: u64) -> Vec<u8> {
        let c = config();
        let mut pop = Population::new(
            c.num_inputs,
            c.num_outputs,
            c.population_size,
            c.seed,
            c.neat,
        )
        .unwrap();
        while pop.generation() < generations {
            let f = fitness(&pop);
            pop.evolve(&f).unwrap();
        }
        pop.state_bytes()
    }

    #[test]
    fn reopen_continues_where_it_left_off() {
        let storage = memory_storage();
        let mut run = Run::create_in(storage.clone(), config()).unwrap();
        assert_eq!(run.id(), "000001");
        for _ in 0..4 {
            let f = fitness(run.population());
            run.evolve(&f).unwrap();
        }
        drop(run);
        let mut run = Run::open_in(storage.clone(), "000001").unwrap();
        assert_eq!(run.population().state_bytes(), reference(4));
        let f = fitness(run.population());
        run.evolve(&f).unwrap();
        assert_eq!(run.population().state_bytes(), reference(5));
        // A second run gets the next ID.
        assert_eq!(Run::create_in(storage, config()).unwrap().id(), "000002");
    }

    #[test]
    fn finalized_runs_resume() {
        let storage = memory_storage();
        let mut run = Run::create_in(storage.clone(), config()).unwrap();
        for _ in 0..3 {
            let f = fitness(run.population());
            run.evolve(&f).unwrap();
        }
        let f = fitness(run.population());
        run.finalize_generation(&f).unwrap();
        assert_eq!(run.evolve(&f), Err(TyrosineError::RunFinalized));
        assert_eq!(storage.read("runs/000001/working.msgpack").unwrap(), None);

        let run = Run::open_in(storage, "000001").unwrap();
        assert_eq!(run.generation(), 4);
        assert_eq!(run.population().state_bytes(), reference(4));
    }

    /// Evolve a fresh run `generations` times; returns its storage.
    fn persisted_run(generations: u64) -> Arc<MemStorage> {
        let storage = memory_storage();
        let mut run = Run::create_in(storage.clone(), config()).unwrap();
        while run.generation() < generations {
            let f = fitness(run.population());
            run.evolve(&f).unwrap();
        }
        storage
    }

    #[test]
    fn fork_replays_or_branches_deterministically() {
        let storage = persisted_run(4);

        let mut fork = Run::fork_in(storage.clone(), "000001", 2).unwrap();
        assert_eq!(fork.id(), "000002");
        assert_eq!(
            fork.forked_from(),
            Some(&ForkOrigin {
                run: "000001".into(),
                generation: 2
            })
        );
        assert_eq!(fork.generation(), 2);
        assert_eq!(fork.population().state_bytes(), reference(2));

        // The same fitness reproduces the source exactly.
        let f = fitness(fork.population());
        fork.evolve(&f).unwrap();
        assert_eq!(fork.population().state_bytes(), reference(3));

        // Different fitness branches off.
        let mut branch = Run::fork_in(storage.clone(), "000001", 2).unwrap();
        let reversed: Vec<f64> = fitness(branch.population()).iter().map(|x| -x).collect();
        branch.evolve(&reversed).unwrap();
        assert_ne!(branch.population().state_bytes(), reference(3));

        // History before the fork point is copied, and the source is untouched.
        for g in 0..2 {
            let name = persist::generation_file_name(g);
            assert_eq!(
                storage
                    .read(&format!("runs/000002/generations/{name}"))
                    .unwrap(),
                storage
                    .read(&format!("runs/000001/generations/{name}"))
                    .unwrap()
            );
        }
        let source = Run::open_in(storage.clone(), "000001").unwrap();
        assert_eq!(source.population().state_bytes(), reference(4));
        assert_eq!(source.forked_from(), None);

        // A reopened fork remembers its origin and continues.
        drop(fork);
        let fork = Run::open_in(storage, "000002").unwrap();
        assert_eq!(fork.forked_from().map(|o| o.generation), Some(2));
        assert_eq!(fork.population().state_bytes(), reference(3));
    }

    #[test]
    fn fork_errors() {
        let storage = persisted_run(2);
        assert!(matches!(
            Run::fork_in(storage.clone(), "000009", 0),
            Err(TyrosineError::RunNotFound { .. })
        ));
        // Generation 2 is current but not yet evaluated, so it cannot be forked yet.
        assert_eq!(
            Run::fork_in(storage.clone(), "000001", 2).err(),
            Some(TyrosineError::GenerationNotFound {
                run: "000001".into(),
                generation: 2
            })
        );
        // Forking generation 0 works and copies nothing.
        let fork = Run::fork_in(storage, "000001", 0).unwrap();
        assert_eq!(fork.population().state_bytes(), reference(0));
    }

    #[test]
    fn crash_during_fork_leaves_no_visible_run() {
        for budget in 0.. {
            let storage = persisted_run(3);
            storage.crash_after(budget);
            let result = Run::fork_in(storage.clone(), "000001", 3 - 1);
            if !storage.crashed() {
                result.unwrap();
                break;
            }
            let after = Arc::new(storage.restarted());
            // Either the fork is complete and usable, or it is invisible.
            match Run::open_in(after.clone(), "000002") {
                Ok(run) => assert_eq!(run.population().state_bytes(), reference(2)),
                Err(TyrosineError::RunNotFound { .. }) => {}
                Err(e) => panic!("crash after {budget} operations: {e}"),
            }
            // The source is never affected.
            let source = Run::open_in(after, "000001").unwrap();
            assert_eq!(source.population().state_bytes(), reference(3));
        }
    }

    #[test]
    fn missing_run_and_bad_files() {
        let storage = memory_storage();
        assert!(matches!(
            Run::open_in(storage.clone(), "000001"),
            Err(TyrosineError::RunNotFound { .. })
        ));
        Run::create_in(storage.clone(), config()).unwrap();
        storage
            .write_atomic("runs/000001/working.msgpack", b"garbage")
            .unwrap();
        assert!(matches!(
            Run::open_in(storage, "000001"),
            Err(TyrosineError::Corrupt { .. })
        ));
    }

    /// Simulate a crash at every storage operation of a session, restart, finish the
    /// work, and check the result is identical to a run that was never interrupted.
    #[test]
    fn crash_at_every_step_recovers_exactly() {
        const TARGET: u64 = 5; // evolve 0 → 5, then finalize generation 5

        /// Drive a run toward the target; stops at the first error (the crash).
        /// The run that exists, if any. A crash right after claiming a run directory
        /// leaves an empty directory, which is not a run.
        fn existing_run(storage: &MemStorage) -> Option<String> {
            let names = storage.list("runs").unwrap();
            names.into_iter().find(|id| {
                storage
                    .read(&format!("runs/{id}/run.msgpack"))
                    .unwrap()
                    .is_some()
            })
        }

        fn session(storage: Arc<MemStorage>) -> Result<(), TyrosineError> {
            let mut run = match existing_run(&storage) {
                Some(id) => Run::open_in(storage.clone(), &id)?,
                None => Run::create_in(storage, config())?,
            };
            if run.generation() > TARGET {
                return Ok(()); // the crash came after the final generation was recorded
            }
            while run.generation() < TARGET {
                let f = fitness(run.population());
                run.evolve(&f)?;
            }
            let f = fitness(run.population());
            run.finalize_generation(&f)
        }

        let mut crash_points = 0;
        for budget in 0.. {
            let storage = memory_storage();
            storage.crash_after(budget);
            let result = session(storage.clone());
            if !storage.crashed() {
                result.unwrap();
                break;
            }
            crash_points += 1;
            // Restart: recover and finish.
            let after = Arc::new(storage.restarted());
            session(after.clone()).unwrap();
            let id = existing_run(&after).unwrap();
            let resumed = Run::open_in(after.clone(), &id).unwrap();
            assert_eq!(
                resumed.population().state_bytes(),
                reference(TARGET + 1),
                "crash after {budget} operations"
            );
            // Every recorded generation is complete and consistent.
            for g in 0..=TARGET {
                let path = format!("runs/{id}/generations/{}", persist::generation_file_name(g));
                let bytes = after
                    .read(&path)
                    .unwrap()
                    .expect("every generation recorded");
                let record: v1::GenerationFile =
                    persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
                assert_eq!(record.state.generation, g);
            }
        }
        assert!(
            crash_points > 10,
            "the test exercised every write ({crash_points} crash points)"
        );
    }

    #[test]
    fn works_on_a_real_directory() {
        let root = std::env::temp_dir().join(format!("tyrosine-run-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut run = Run::create(config(), Persistence::Directory(root.clone())).unwrap();
        let id = run.id().to_owned();
        for _ in 0..3 {
            let f = fitness(run.population());
            run.evolve(&f).unwrap();
        }
        let f = fitness(run.population());
        run.finalize_generation(&f).unwrap();
        let run = Run::open(&root, &id).unwrap();
        assert_eq!(run.population().state_bytes(), reference(4));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn in_memory_runs_work() {
        let mut run = Run::create(config(), Persistence::InMemory).unwrap();
        let f = fitness(run.population());
        run.evolve(&f).unwrap();
        assert_eq!(run.population().state_bytes(), reference(1));
    }
}
