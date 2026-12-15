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
//! <root>/runs/<run-id>/run.lock                          held while a `Run` has the run open
//! <root>/manifest.msgpack                                rebuildable index of the runs
//! ```
//!
//! `run.lock` is an operating-system file lock, so a crashed process never leaves a run
//! locked. It is what makes crash repair on `open` safe: only the one process holding the
//! lock may delete leftover temporary files or rewrite `working.msgpack`. The manifest is
//! only a cache (see `manifest.rs`); nothing depends on it being correct.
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
//! - `finish`: write generation file `k` (commit), then delete
//!   `working.msgpack`. Reopening the run recomputes `k + 1`, so finalized runs can
//!   always be resumed.
//! - A crash at any point leaves either the old state (nothing committed) or a committed
//!   generation file, and reopening repairs everything else.
//! - Without any generation file, the current generation is `working.msgpack`, or, if
//!   even that is missing, generation 0 recreated from the seed.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::config::NeatConfig;
use crate::error::TyrosineError;
use crate::manifest;
use crate::network::Network;
use crate::persist::{self, DecodeError, v1};
use crate::population::{Individual, Population};
#[cfg(test)]
use crate::storage::DirStorage;
#[cfg(test)]
use crate::storage::MemStorage;
use crate::storage::{LockGuard, Storage};
use crate::views::{GenerationReport, GenomeView, IndividualView, RunInfo, SpeciesView};

/// Identifies a run under a persistence root.
pub type RunId = String;

/// The highest and the mean fitness, as saved in a generation's summary. Summed in
/// position order, so the mean is the same everywhere.
fn best_and_mean(fitness: &[f64]) -> (f64, f64) {
    let best = fitness.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = fitness.iter().sum::<f64>() / fitness.len() as f64;
    (best, mean)
}

/// Everything needed to create a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunConfig {
    /// The number of inputs of every network (not counting the bias, which is added).
    pub num_inputs: usize,
    /// The number of outputs of every network. At least 1.
    pub num_outputs: usize,
    /// The number of individuals. At least 1.
    pub population_size: usize,
    /// The run seed. The same seed, configuration and fitness values always give the
    /// same results.
    pub seed: u64,
    /// The evolutionary hyper-parameters. Stored with the run, so later changes to the
    /// defaults never alter an existing run.
    pub neat: NeatConfig,
}

impl RunConfig {
    /// A configuration for networks with `num_inputs` inputs and `num_outputs` outputs,
    /// with everything else at its default: a population of 150, seed 0 and the default
    /// [`NeatConfig`]. Change those by chaining:
    ///
    /// ```
    /// use tyrosine::{NeatConfig, RunConfig};
    ///
    /// let config = RunConfig::new(2, 1).population(300).seed(7);
    /// assert_eq!(config.population_size, 300);
    ///
    /// let tuned = RunConfig::new(2, 1).neat(NeatConfig {
    ///     add_node_rate: 0.05,
    ///     ..NeatConfig::default()
    /// });
    /// ```
    pub fn new(num_inputs: usize, num_outputs: usize) -> RunConfig {
        RunConfig {
            num_inputs,
            num_outputs,
            population_size: 150,
            seed: 0,
            neat: NeatConfig::default(),
        }
    }

    /// Set the number of individuals.
    #[must_use]
    pub fn population(mut self, population_size: usize) -> RunConfig {
        self.population_size = population_size;
        self
    }

    /// Set the seed. The same seed, configuration and fitness values always give the
    /// same results.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> RunConfig {
        self.seed = seed;
        self
    }

    /// Set the NEAT settings.
    #[must_use]
    pub fn neat(mut self, neat: NeatConfig) -> RunConfig {
        self.neat = neat;
        self
    }

    /// Read a run configuration from TOML text.
    ///
    /// `num_inputs`, `num_outputs`, `population_size` and `seed` are required; the
    /// `[neat]` table is optional and read as in [`NeatConfig::from_toml_str`], so
    /// anything missing there keeps its default. Unknown settings are an error. TOML
    /// integers are signed 64-bit, so the largest seed that can be written is 2^63 − 1.
    ///
    /// ```
    /// use tyrosine::RunConfig;
    ///
    /// let config = RunConfig::from_toml_str(
    ///     r#"
    ///     num_inputs = 2
    ///     num_outputs = 1
    ///     population_size = 150
    ///     seed = 42
    ///
    ///     [neat]
    ///     add_node_rate = 0.05
    ///     "#,
    /// )
    /// .unwrap();
    /// assert_eq!(config.population_size, 150);
    /// assert_eq!(config.neat.add_node_rate, 0.05);
    /// ```
    pub fn from_toml_str(text: &str) -> Result<RunConfig, TyrosineError> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            num_inputs: usize,
            num_outputs: usize,
            population_size: usize,
            seed: u64,
        }

        let mut table: toml::Table = text
            .parse()
            .map_err(|e| TyrosineError::InvalidConfig(format!("not valid TOML: {e}")))?;
        let neat = match table.remove("neat") {
            None => NeatConfig::default(),
            Some(toml::Value::Table(t)) => NeatConfig::from_toml_table(t)?,
            Some(_) => {
                return Err(TyrosineError::InvalidConfig(
                    "`neat` must be a table, written as [neat]".into(),
                ));
            }
        };
        let fields: Fields = table
            .try_into()
            .map_err(|e| TyrosineError::InvalidConfig(e.to_string()))?;
        Ok(RunConfig {
            num_inputs: fields.num_inputs,
            num_outputs: fields.num_outputs,
            population_size: fields.population_size,
            seed: fields.seed,
            neat,
        })
    }

    /// Read a run configuration from a TOML file. See [`RunConfig::from_toml_str`].
    pub fn from_toml_file(path: impl AsRef<std::path::Path>) -> Result<RunConfig, TyrosineError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| TyrosineError::Persistence {
            committed: false,
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        RunConfig::from_toml_str(&text)
    }
}

/// Where a forked run came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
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
    /// Keeps the run exclusively open for as long as the `Run` lives.
    _lock: Option<LockGuard>,
}

struct Store {
    storage: Arc<dyn Storage>,
    /// `runs/<id>`
    dir: String,
}

impl Run {
    /// Create a run that is never saved: it disappears when the `Run` is dropped. Its ID
    /// is `memory`. Good for tests and quick experiments; to keep the run, create it in
    /// a [`Project`](crate::Project) with
    /// [`Project::create_run`](crate::Project::create_run) instead.
    ///
    /// ```
    /// use tyrosine::{Run, RunConfig};
    ///
    /// let run = Run::new(RunConfig::new(2, 1)).unwrap();
    /// assert_eq!(run.generation(), 0);
    /// ```
    pub fn new(config: RunConfig) -> Result<Run, TyrosineError> {
        let population = new_population(&config)?;
        Ok(Run {
            id: "memory".into(),
            config,
            population,
            store: None,
            finalized: false,
            forked_from: None,
            _lock: None,
        })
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

    /// The population, for the tests in this crate.
    #[cfg(test)]
    pub(crate) fn population(&self) -> &Population {
        &self.population
    }

    /// The current generation number.
    pub fn generation(&self) -> u64 {
        self.population.generation()
    }

    /// The number of individuals.
    pub fn population_size(&self) -> usize {
        self.population.size()
    }

    /// The number of species in the current generation.
    pub fn num_species(&self) -> usize {
        self.population.species().len()
    }

    /// Activate one network: the individual at `position`.
    ///
    /// ```
    /// use tyrosine::{Run, RunConfig};
    ///
    /// let run = Run::new(RunConfig::new(2, 1)).unwrap();
    /// let outputs: Vec<f64> = run.activate(0, &[1.0, 0.0]).unwrap();
    /// assert_eq!(outputs.len(), 1);
    /// ```
    ///
    /// Errors if there is no individual at `position`, or `inputs` does not have
    /// `num_inputs` values. To keep a network, or to use it from another thread, take a
    /// copy with [`Run::network`].
    pub fn activate(&self, position: usize, inputs: &[f64]) -> Result<Vec<f64>, TyrosineError> {
        self.individual_at(position)?.network.try_activate(inputs)
    }

    /// Activate every network once: `inputs[i]` goes to the individual at position `i`.
    ///
    /// `inputs` must have one row per individual, and every row must have
    /// `config().num_inputs` values. The result has one row of `num_outputs` values per
    /// individual, in the same order. Activation is stateless and does not affect
    /// evolution.
    ///
    /// With the `parallel` feature the individuals are activated on several threads. The
    /// result is identical either way: every row is computed on its own and written to
    /// its own place, and all checks happen before any work starts.
    pub fn activate_all(&self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, TyrosineError> {
        let size = self.population.size();
        if inputs.len() != size {
            return Err(TyrosineError::BatchLength {
                expected: size,
                actual: inputs.len(),
            });
        }
        let flat = self.flatten_rows(inputs.iter().map(Vec::as_slice))?;
        let mut outputs = vec![0.0; size * self.config.num_outputs];
        self.activate_rows(&flat, &mut outputs);
        Ok(outputs
            .chunks(self.config.num_outputs)
            .map(<[f64]>::to_vec)
            .collect())
    }

    /// Like [`Run::activate_all`], with flat row-major buffers. The fastest way to
    /// activate, because nothing is allocated.
    ///
    /// `inputs` must hold `population size × num_inputs` values and `outputs` must have
    /// room for `population size × num_outputs` values.
    pub fn activate_all_flat(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
    ) -> Result<(), TyrosineError> {
        let size = self.population.size();
        let (num_inputs, num_outputs) = (self.config.num_inputs, self.config.num_outputs);
        let expected_inputs = size.saturating_mul(num_inputs);
        if inputs.len() != expected_inputs {
            return Err(TyrosineError::BatchLength {
                expected: expected_inputs,
                actual: inputs.len(),
            });
        }
        let expected_outputs = size.saturating_mul(num_outputs);
        if outputs.len() != expected_outputs {
            return Err(TyrosineError::BatchLength {
                expected: expected_outputs,
                actual: outputs.len(),
            });
        }
        self.activate_rows(inputs, outputs);
        Ok(())
    }

    /// Check the length of every row, in order, and join the rows into one flat buffer.
    /// The first problem is the error, whatever the thread count of the later, parallel
    /// work.
    fn flatten_rows<'a>(
        &self,
        rows: impl Iterator<Item = &'a [f64]>,
    ) -> Result<Vec<f64>, TyrosineError> {
        let num_inputs = self.config.num_inputs;
        let mut flat = Vec::new();
        for (row, input) in rows.enumerate() {
            if input.len() != num_inputs {
                return Err(TyrosineError::InputLength {
                    expected: num_inputs,
                    actual: input.len(),
                    row: Some(row),
                });
            }
            flat.extend_from_slice(input);
        }
        Ok(flat)
    }

    /// The one place where the whole population is run. Row `r` of `inputs` is run on the
    /// individual at position `r`, and its result goes to row `r` of `outputs`. The
    /// buffer sizes must be checked already.
    fn activate_rows(&self, inputs: &[f64], outputs: &mut [f64]) {
        let (num_inputs, num_outputs) = (self.config.num_inputs, self.config.num_outputs);
        let individuals = self.population.individuals();
        let run_row = |(row, out): (usize, &mut [f64]), scratch: &mut Vec<f64>| {
            individuals[row].network.activate_into(
                &inputs[row * num_inputs..(row + 1) * num_inputs],
                out,
                scratch,
            ); // buffer sizes were checked
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            outputs
                .par_chunks_mut(num_outputs)
                .enumerate()
                .with_min_len(16)
                .for_each_init(Vec::new, |scratch, item| run_row(item, scratch));
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut scratch = Vec::new();
            for item in outputs.chunks_mut(num_outputs).enumerate() {
                run_row(item, &mut scratch);
            }
        }
    }

    fn individual_at(&self, position: usize) -> Result<&Individual, TyrosineError> {
        self.population
            .individuals()
            .get(position)
            .ok_or(TyrosineError::PositionOutOfRange {
                position,
                size: self.population.size(),
            })
    }

    /// A summary of the run.
    pub fn info(&self) -> RunInfo {
        RunInfo {
            id: self.id.clone(),
            config: self.config.clone(),
            generation: self.population.generation(),
            num_species: self.population.num_species(),
            persistent: self.store.is_some(),
            finalized: self.finalized,
            forked_from: self.forked_from.clone(),
        }
    }

    /// Every individual of the current generation, in population order.
    pub fn individuals(&self) -> Vec<IndividualView> {
        self.population
            .individuals()
            .iter()
            .enumerate()
            .map(|(position, i)| IndividualView::new(position, i, None))
            .collect()
    }

    /// One individual of the current generation.
    pub fn individual(&self, position: usize) -> Result<IndividualView, TyrosineError> {
        Ok(IndividualView::new(
            position,
            self.individual_at(position)?,
            None,
        ))
    }

    /// The genome of one individual.
    pub fn genome(&self, position: usize) -> Result<GenomeView, TyrosineError> {
        Ok(GenomeView::from_genome(
            &self.individual_at(position)?.genome,
        ))
    }

    /// A standalone copy of one individual's network. It stays usable after the run
    /// evolves.
    pub fn network(&self, position: usize) -> Result<Network, TyrosineError> {
        Ok(self.individual_at(position)?.network.clone())
    }

    /// The species of the current generation, oldest first.
    pub fn species(&self) -> Vec<SpeciesView> {
        self.population
            .species()
            .iter()
            .map(SpeciesView::from_species)
            .collect()
    }

    /// Score every network with `score`, then evolve: the easy way to run a generation
    /// when each network can be scored on its own.
    ///
    /// `score` is called once per network, in position order, and returns its fitness
    /// (higher is better, any finite number). Tyrosine collects the values, calls
    /// [`Run::evolve`] with them, and returns a [`GenerationReport`] about the generation
    /// that was just scored, including a copy of its best network. The results are the
    /// same as computing the fitness yourself and calling `evolve`.
    ///
    /// ```
    /// use tyrosine::{Run, RunConfig};
    ///
    /// const XOR: [([f64; 2], f64); 4] =
    ///     [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];
    ///
    /// let mut run = Run::new(RunConfig::new(2, 1).seed(1)).unwrap();
    /// for _ in 0..10 {
    ///     let report = run
    ///         .evolve_with(|network| {
    ///             let error: f64 = XOR
    ///                 .iter()
    ///                 .map(|(input, target)| (network.activate(input)[0] - target).abs())
    ///                 .sum();
    ///             4.0 - error
    ///         })
    ///         .unwrap();
    ///     println!("generation {}: best {:.3}", report.generation, report.best_fitness);
    /// }
    /// assert_eq!(run.generation(), 10);
    /// ```
    ///
    /// When networks cannot be scored one at a time (they compete with each other, or a
    /// simulation steps them all together), use [`Run::activate_all`] and
    /// [`Run::evolve`] instead. If `score` returns a value that is not finite, nothing
    /// changes and the error is `NonFiniteFitness`. Other errors are those of
    /// [`Run::evolve`]: in particular, `Persistence { committed: true, .. }` means the
    /// generation was saved and the run moved on, even though no report is returned.
    pub fn evolve_with(
        &mut self,
        mut score: impl FnMut(&Network) -> f64,
    ) -> Result<GenerationReport, TyrosineError> {
        if self.finalized {
            return Err(TyrosineError::RunFinalized);
        }
        let individuals = self.population.individuals();
        let fitness: Vec<f64> = individuals.iter().map(|i| score(&i.network)).collect();
        self.population.validate_fitness(&fitness)?;
        let (best_fitness, mean_fitness) = best_and_mean(&fitness);
        let best = fitness
            .iter()
            .position(|&f| f == best_fitness)
            .expect("a population is never empty");
        let report = GenerationReport {
            generation: self.generation(),
            best_fitness,
            mean_fitness,
            num_species: self.num_species(),
            best: individuals[best].network.clone(),
        };
        self.evolve(&fitness)?;
        Ok(report)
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
        let evaluated = self.population.generation();
        if let Some(store) = &self.store {
            store.write_generation(&self.population, fitness)?;
        }
        self.population = next;
        if let Some(store) = &self.store {
            let working = store.write_working(&self.population);
            store.update_manifest(self.manifest_entry(Some(evaluated), false));
            working?;
        }
        Ok(())
    }

    /// Record the evaluated generation without evolving, and end this session: use it
    /// instead of [`Run::evolve`] for the last generation you evaluate. The run can be
    /// reopened later with [`Project::open_run`](crate::Project::open_run), which
    /// continues it from this generation. Dropping a run without calling `finish` is
    /// also safe; only the fitness of the generation in progress is lost.
    pub fn finish(&mut self, fitness: &[f64]) -> Result<(), TyrosineError> {
        if self.finalized {
            return Err(TyrosineError::RunFinalized);
        }
        self.population.validate_fitness(fitness)?;
        if let Some(store) = &self.store {
            store.write_generation(&self.population, fitness)?; // failure: nothing changed
            self.finalized = true; // committed from here on
            let path = format!("{}/working.msgpack", store.dir);
            let removed = store
                .storage
                .remove(&path)
                .map_err(|e| io_error(&path, e, true));
            store.update_manifest(
                self.manifest_entry(Some(self.population.generation()), removed.is_ok()),
            );
            removed?;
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
        let lock = lock_run(storage.as_ref(), &id)?;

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
        let run = Run {
            id,
            config,
            population,
            store: Some(store),
            finalized: false,
            forked_from: None,
            _lock: Some(lock),
        };
        let store = run.store.as_ref().expect("persistent run");
        let working = store.write_working(&run.population);
        store.update_manifest(run.manifest_entry(None, false));
        working?;
        Ok(run)
    }

    pub(crate) fn open_in(storage: Arc<dyn Storage>, id: &str) -> Result<Run, TyrosineError> {
        check_run_id(id)?;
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
        let forked_from = run_file.forked_from.as_ref().map(fork_origin);

        // Only one `Run` may have the run open. Cleaning up and repairing below is only
        // safe while holding the lock, because another writer could be mid-write.
        let lock = lock_run(store.storage.as_ref(), id)?;
        for dir in [store.dir.clone(), format!("{}/generations", store.dir)] {
            store
                .storage
                .remove_stale_temp_files(&dir)
                .map_err(|e| io_error(&dir, e, false))?;
        }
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

        let run = Run {
            id: id.to_owned(),
            config,
            population,
            store: Some(store),
            finalized: false,
            forked_from,
            _lock: Some(lock),
        };
        let store = run.store.as_ref().expect("persistent run");
        store.update_manifest(run.manifest_entry(newest, false));
        Ok(run)
    }

    pub(crate) fn fork_in(
        storage: Arc<dyn Storage>,
        source: &str,
        generation: u64,
    ) -> Result<Run, TyrosineError> {
        let source_dir = format!("runs/{source}");
        // The population exactly as it was before generation `generation` was evaluated.
        let LoadedGeneration {
            run_file: source_file,
            population,
            ..
        } = load_generation(storage.as_ref(), source, generation)?;
        let config = run_config(&source_file);

        // Build the new run. `run.msgpack` is written last: until it exists, the
        // directory is not a run, so a crash part-way through leaves nothing visible.
        let id = claim_run_id(storage.as_ref())?;
        let lock = lock_run(storage.as_ref(), &id)?;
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

        let run = Run {
            id,
            config,
            population,
            store: Some(store),
            finalized: false,
            forked_from: Some(forked_from),
            _lock: Some(lock),
        };
        let store = run.store.as_ref().expect("persistent run");
        store.update_manifest(run.manifest_entry(generation.checked_sub(1), false));
        Ok(run)
    }

    fn manifest_entry(&self, latest_generation: Option<u64>, finalized: bool) -> v1::ManifestEntry {
        v1::ManifestEntry {
            id: self.id.clone(),
            latest_generation,
            finalized,
        }
    }
}

/// Take the exclusive lock on a run, or fail with `RunBusy`.
fn lock_run(storage: &dyn Storage, id: &str) -> Result<LockGuard, TyrosineError> {
    let path = format!("runs/{id}/run.lock");
    match storage.try_lock(&path) {
        Ok(Some(guard)) => Ok(guard),
        Ok(None) => Err(TyrosineError::RunBusy { id: id.to_owned() }),
        Err(e) => Err(io_error(&path, e, false)),
    }
}

fn fork_origin(record: &v1::ForkRecord) -> ForkOrigin {
    ForkOrigin {
        run: record.run.clone(),
        generation: record.generation,
    }
}

/// Claim the next free run ID by creating its directory.
fn claim_run_id(storage: &dyn Storage) -> Result<RunId, TyrosineError> {
    let existing = storage
        .list("runs")
        .map_err(|e| io_error("runs", e, false))?;
    let no_id_left = || TyrosineError::Persistence {
        committed: false,
        path: "runs".into(),
        message: "no run ID left: a run folder is named with the largest possible number".into(),
    };
    let mut number = match existing.iter().filter_map(|n| n.parse::<u64>().ok()).max() {
        None => 1,
        Some(m) => m.checked_add(1).ok_or_else(no_id_left)?,
    };
    loop {
        let id = format!("{number:06}");
        let dir = format!("runs/{id}");
        if storage
            .create_dir(&dir)
            .map_err(|e| io_error(&dir, e, false))?
        {
            return Ok(id);
        }
        number = number.checked_add(1).ok_or_else(no_id_left)?;
    }
}

pub(crate) fn run_config(file: &v1::RunFile) -> RunConfig {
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

/// Read and decode one persistence file; `None` if it does not exist.
pub(crate) fn read_file<T: serde::de::DeserializeOwned>(
    storage: &dyn Storage,
    path: &str,
    kind: &str,
) -> Result<Option<T>, TyrosineError> {
    let Some(bytes) = storage.read(path).map_err(|e| io_error(path, e, false))? else {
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

/// Run IDs become directory names, and callers (such as the server's clients) choose
/// them, so only plain names are accepted: ASCII letters, digits, `-` and `_`. Anything
/// else cannot be a run, whatever is on disk.
pub(crate) fn check_run_id(id: &str) -> Result<(), TyrosineError> {
    if is_plain_name(id) {
        Ok(())
    } else {
        Err(TyrosineError::RunNotFound { id: id.to_owned() })
    }
}

/// 1 to 64 ASCII letters, digits, `-` and `_`: safe as a directory name everywhere, and
/// unable to name anything outside its parent directory. Used for run IDs and project
/// names.
pub(crate) fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// The `run.msgpack` of a run, or `RunNotFound`.
pub(crate) fn read_run_file(storage: &dyn Storage, id: &str) -> Result<v1::RunFile, TyrosineError> {
    check_run_id(id)?;
    read_file(
        storage,
        &format!("runs/{id}/run.msgpack"),
        persist::KIND_RUN,
    )?
    .ok_or_else(|| TyrosineError::RunNotFound { id: id.to_owned() })
}

/// One recorded generation of a run, with the population as it was when it was evaluated.
pub(crate) struct LoadedGeneration {
    pub run_file: v1::RunFile,
    pub record: v1::GenerationFile,
    pub population: Population,
}

/// Load a recorded generation, checking it against the run's configuration.
pub(crate) fn load_generation(
    storage: &dyn Storage,
    id: &str,
    generation: u64,
) -> Result<LoadedGeneration, TyrosineError> {
    let run_file = read_run_file(storage, id)?;
    let path = format!(
        "runs/{id}/generations/{}",
        persist::generation_file_name(generation)
    );
    let record: v1::GenerationFile = read_file(storage, &path, persist::KIND_GENERATION)?
        .ok_or_else(|| TyrosineError::GenerationNotFound {
            run: id.to_owned(),
            generation,
        })?;
    let config = run_config(&run_file);
    let corrupt = |message: String| TyrosineError::Corrupt {
        path: path.clone(),
        message,
    };
    let population = Population::from_state(
        config.neat.clone(),
        run_file.num_inputs,
        run_file.num_outputs,
        config.population_size,
        &record.state,
    )
    .map_err(corrupt)?;
    if population.generation() != generation {
        return Err(corrupt(
            "generation number does not match the file name".into(),
        ));
    }
    if record.fitness.len() != population.size() {
        return Err(corrupt(format!(
            "has {} fitness values for a population of {}",
            record.fitness.len(),
            population.size()
        )));
    }
    Ok(LoadedGeneration {
        run_file,
        record,
        population,
    })
}

pub(crate) fn io_error(path: &str, e: std::io::Error, committed: bool) -> TyrosineError {
    TyrosineError::Persistence {
        committed,
        path: path.to_owned(),
        message: e.to_string(),
    }
}

impl Store {
    /// Record the run in the manifest. Best effort: the manifest is only a cache.
    fn update_manifest(&self, entry: v1::ManifestEntry) {
        manifest::update(self.storage.as_ref(), entry);
    }

    fn read<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        kind: &str,
    ) -> Result<Option<T>, TyrosineError> {
        read_file(self.storage.as_ref(), path, kind)
    }

    /// Record an evaluated generation: the commit point. Failure means nothing changed.
    fn write_generation(
        &self,
        population: &Population,
        fitness: &[f64],
    ) -> Result<(), TyrosineError> {
        let (best, mean) = best_and_mean(fitness);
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
        run.finish(&f).unwrap();
        assert_eq!(run.evolve(&f), Err(TyrosineError::RunFinalized));
        assert_eq!(storage.read("runs/000001/working.msgpack").unwrap(), None);

        drop(run); // ends the session and releases the run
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
    fn a_run_can_only_be_open_once() {
        let storage = memory_storage();
        let mut run = Run::create_in(storage.clone(), config()).unwrap();
        let f = fitness(run.population());
        run.evolve(&f).unwrap();

        assert!(matches!(
            Run::open_in(storage.clone(), "000001"),
            Err(TyrosineError::RunBusy { id }) if id == "000001"
        ));
        // Other runs are unaffected, and forking the busy run is fine: the source is only read.
        let other = Run::create_in(storage.clone(), config()).unwrap();
        assert_eq!(other.id(), "000002");
        let fork = Run::fork_in(storage.clone(), "000001", 0).unwrap();
        assert_eq!(fork.id(), "000003");

        // Dropping the run releases it, finalized or not.
        drop(run);
        let reopened = Run::open_in(storage.clone(), "000001").unwrap();
        assert_eq!(reopened.generation(), 1);
        assert!(matches!(
            Run::open_in(storage.clone(), "000001"),
            Err(TyrosineError::RunBusy { .. })
        ));
        drop(reopened);
        assert!(Run::open_in(storage, "000001").is_ok());
    }

    #[test]
    fn the_run_lock_works_between_real_directory_handles() {
        let root = std::env::temp_dir().join(format!("tyrosine-busy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let run = Run::create_in(Arc::new(DirStorage::new(root.clone())), config()).unwrap();
        // A second handle on the same directory is refused, as a second process would be.
        assert!(matches!(
            Run::open_in(Arc::new(DirStorage::new(root.clone())), run.id()),
            Err(TyrosineError::RunBusy { .. })
        ));
        let id = run.id().to_owned();
        drop(run);
        drop(Run::open_in(Arc::new(DirStorage::new(root.clone())), &id).unwrap());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_manifest_tracks_runs_and_can_be_rebuilt() {
        let storage = memory_storage();
        let mut run = Run::create_in(storage.clone(), config()).unwrap();
        let manifest = || manifest::read(storage.as_ref()).expect("manifest exists");
        assert_eq!(manifest().runs.len(), 1);
        assert_eq!(manifest().runs[0].latest_generation, None);

        for _ in 0..3 {
            let f = fitness(run.population());
            run.evolve(&f).unwrap();
        }
        assert_eq!(manifest().runs[0].latest_generation, Some(2));
        assert!(!manifest().runs[0].finalized);

        let f = fitness(run.population());
        run.finish(&f).unwrap();
        assert_eq!(manifest().runs[0].latest_generation, Some(3));
        assert!(manifest().runs[0].finalized);

        let fork = Run::fork_in(storage.clone(), "000001", 2).unwrap();
        let entries = manifest().runs;
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].id, fork.id());
        assert_eq!(entries[1].latest_generation, Some(1));

        // Whatever the manifest says, rebuilding from the directories gives the same.
        let expected = manifest();
        assert_eq!(manifest::rebuild(storage.as_ref()), expected);

        // A deleted or corrupt manifest is repaired by the next commit, never an error.
        drop(fork);
        for damage in [None, Some(&b"garbage"[..])] {
            match damage {
                None => storage.remove(manifest::PATH).unwrap(),
                Some(bytes) => storage.write_atomic(manifest::PATH, bytes).unwrap(),
            }
            assert!(manifest::read(storage.as_ref()).is_none());
            let mut again = Run::open_in(storage.clone(), "000002").unwrap();
            let f = fitness(again.population());
            again.evolve(&f).unwrap();
            let entries = manifest().runs;
            assert_eq!(entries.len(), 2, "rebuilt from the directories");
            assert_eq!(entries[0].id, "000001");
        }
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
            run.finish(&f)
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
        let mut run = Run::create_in(Arc::new(DirStorage::new(root.clone())), config()).unwrap();
        let id = run.id().to_owned();
        for _ in 0..3 {
            let f = fitness(run.population());
            run.evolve(&f).unwrap();
        }
        let f = fitness(run.population());
        run.finish(&f).unwrap();
        drop(run);
        let run = Run::open_in(Arc::new(DirStorage::new(root.clone())), &id).unwrap();
        assert_eq!(run.population().state_bytes(), reference(4));
        drop(run);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn in_memory_runs_work() {
        let mut run = Run::new(config()).unwrap();
        let f = fitness(run.population());
        run.evolve(&f).unwrap();
        assert_eq!(run.population().state_bytes(), reference(1));
    }
}
