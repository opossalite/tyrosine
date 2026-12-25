// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lineages: an evolving population and its history on disk.
//!
//! # Files
//!
//! ```text
//! <project>/lineages/<id>/lineage.msgpack                       metadata and configuration
//! <project>/lineages/<id>/label.msgpack                         name and notes, if set
//! <project>/lineages/<id>/lineage.lock                          held while a `Lineage` is open
//! <project>/lineages/<id>/generations/generation-NNNNNN.msgpack evaluated generations
//! <project>/manifest.msgpack                                    rebuildable index (a cache)
//! ```
//!
//! `lineage.lock` is an operating-system file lock, so a crashed process never leaves a
//! lineage locked. Only the process holding it may write to the lineage or remove
//! leftover temporary files.
//!
//! # Commit protocol
//!
//! **Every operation has exactly one write that counts, and the current generation is
//! never stored: it is always computed.** A generation file holds the population exactly
//! as it was evaluated (including the random generator and counters) together with the
//! submitted fitness. Evolution is deterministic, so evolving it again always gives the
//! same next generation.
//!
//! - `create`: claim an ID (create its folder), take the lock, write `lineage.msgpack`.
//!   That is the commit; the current generation is generation 0, made from the seed.
//! - `evolve`: compute the next generation in memory, then write generation file `k`.
//!   That is the commit; only then does the `Lineage` move on to `k + 1`.
//! - `open`: if the newest generation file is `L`, evolve it again with its saved
//!   fitness to get generation `L + 1`; with no generation files, make generation 0
//!   from the seed.
//! - `create_lineage_from` and `import`: the same as `create`, but `lineage.msgpack` also
//!   holds the founders, and generation 0 is made from them and the seed.
//! - `delete`: take the lock, then delete `lineage.msgpack`. That is the commit: without it
//!   the folder is not a lineage. Then delete the rest of the folder.
//! - `set_label` replaces `label.msgpack`. It needs no lock, because nothing else is in
//!   that file and nothing depends on it.
//! - `fork_from(n)`: claim an ID, take its lock, copy generation files `0..=n`, then
//!   write `lineage.msgpack`. Until that last write the folder is not a lineage, and
//!   listings skip it.
//! - The manifest is updated after each commit, best effort; it is only a cache.
//!
//! A crash at any point leaves either the old state or the committed one. Reopening
//! needs no repair beyond removing half-written temporary files, so a failed write
//! always means that nothing changed.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::ancestry::{self, Ancestry, GenerationIds};
use crate::config::NeatConfig;
use crate::error::TyrosineError;
use crate::founders::{Candidate, Founder, Pick};
use crate::generation::{Generation, GenerationSummary, summary_of};
use crate::genome::Genome;
use crate::manifest;
use crate::network::Network;
use crate::persist::{self, DecodeError, v1};
use crate::population::{IndividualId, Parents, Population, genome_record};
use crate::project::TempDir;
use crate::storage::{LockGuard, Storage};
use crate::views::LineageSummary;

/// Identifies a lineage in its project: `000001`, `000002`, …
pub type LineageId = String;

/// Everything needed to create a lineage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageConfig {
    /// The number of inputs of every network (not counting the bias, which is added).
    pub num_inputs: usize,
    /// The number of outputs of every network. At least 1.
    pub num_outputs: usize,
    /// The number of individuals. At least 1.
    pub population_size: usize,
    /// The seed. The same seed, configuration and fitness values always give the same
    /// results.
    pub seed: u64,
    /// The evolutionary hyper-parameters. Stored with the lineage, so later changes to
    /// the defaults never alter an existing lineage.
    pub neat: NeatConfig,
}

impl LineageConfig {
    /// A configuration for networks with `num_inputs` inputs and `num_outputs` outputs,
    /// with everything else at its default: a population of 150, seed 0 and the default
    /// [`NeatConfig`]. Change those by chaining:
    ///
    /// ```
    /// use tyrosine::{LineageConfig, NeatConfig};
    ///
    /// let config = LineageConfig::new(2, 1).population(300).seed(7);
    /// assert_eq!(config.population_size, 300);
    ///
    /// let tuned = LineageConfig::new(2, 1).neat(NeatConfig {
    ///     add_node_rate: 0.05,
    ///     ..NeatConfig::default()
    /// });
    /// ```
    pub fn new(num_inputs: usize, num_outputs: usize) -> LineageConfig {
        LineageConfig {
            num_inputs,
            num_outputs,
            population_size: 150,
            seed: 0,
            neat: NeatConfig::default(),
        }
    }

    /// Set the number of individuals.
    #[must_use]
    pub fn population(mut self, population_size: usize) -> LineageConfig {
        self.population_size = population_size;
        self
    }

    /// Set the seed. The same seed, configuration and fitness values always give the
    /// same results.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> LineageConfig {
        self.seed = seed;
        self
    }

    /// Set the NEAT settings.
    #[must_use]
    pub fn neat(mut self, neat: NeatConfig) -> LineageConfig {
        self.neat = neat;
        self
    }

    /// Read a lineage configuration from TOML text.
    ///
    /// `num_inputs`, `num_outputs`, `population_size` and `seed` are required; the
    /// `[neat]` table is optional and read as in [`NeatConfig::from_toml_str`], so
    /// anything missing there keeps its default. Unknown settings are an error. TOML
    /// integers are signed 64-bit, so the largest seed that can be written is 2^63 − 1.
    ///
    /// ```
    /// use tyrosine::LineageConfig;
    ///
    /// let config = LineageConfig::from_toml_str(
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
    pub fn from_toml_str(text: &str) -> Result<LineageConfig, TyrosineError> {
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
        Ok(LineageConfig {
            num_inputs: fields.num_inputs,
            num_outputs: fields.num_outputs,
            population_size: fields.population_size,
            seed: fields.seed,
            neat,
        })
    }

    /// Read a lineage configuration from a TOML file. See
    /// [`LineageConfig::from_toml_str`].
    pub fn from_toml_file(
        path: impl AsRef<std::path::Path>,
    ) -> Result<LineageConfig, TyrosineError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| TyrosineError::Persistence {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        LineageConfig::from_toml_str(&text)
    }
}

/// Where a forked lineage came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ForkOrigin {
    /// The lineage that was forked.
    pub lineage: LineageId,
    /// The last evaluated generation copied from it. The fork's current generation is
    /// the one after it.
    pub generation: u64,
}

/// What [`Lineage`] and [`LineageHistory`] share: which lineage it is, and how to read
/// its history.
struct Core {
    storage: Arc<dyn Storage>,
    id: LineageId,
    config: LineageConfig,
    forked_from: Option<ForkOrigin>,
    created_at: Option<u64>,
    /// What generation 0 is made from, if not from random networks.
    founders: Vec<v1::FounderRecord>,
    /// Keeps a temporary project's folder alive.
    temp: Option<Arc<TempDir>>,
}

/// A lineage open for evolving: its current generation, which you evaluate, and its
/// history of evaluated generations, saved as you go.
///
/// Get one from a [`Project`](crate::Project): [`create_lineage`], [`lineage`] (to
/// continue it) or [`fork_from`](Lineage::fork_from). While a `Lineage` exists, no
/// other `Lineage` (in any process) can open the same lineage; read it with
/// [`Project::inspect_lineage`](crate::Project::inspect_lineage) meanwhile.
///
/// There is nothing to close or finish: every [`evolve`](Lineage::evolve) is saved
/// before it returns, and dropping the `Lineage` only releases it.
///
/// [`create_lineage`]: crate::Project::create_lineage
/// [`lineage`]: crate::Project::lineage
pub struct Lineage {
    // Declared first so it is dropped first: a temporary project's folder (held by
    // `core`) must not be removed while its lock file is open.
    _lock: LockGuard,
    current: Generation,
    core: Core,
}

/// A lineage open read-only: its configuration and evaluated generations, read from
/// disk as you ask. Never locks and never writes, so it works while the lineage is being
/// evolved elsewhere; [`num_evaluated`](LineageHistory::num_evaluated) then grows.
///
/// Get one with [`Project::inspect_lineage`](crate::Project::inspect_lineage).
pub struct LineageHistory {
    core: Core,
}

/// The read methods both [`Lineage`] and [`LineageHistory`] have.
macro_rules! read_methods {
    () => {
        /// The lineage's ID.
        pub fn id(&self) -> &LineageId {
            &self.core.id
        }

        /// The configuration the lineage was created with.
        pub fn config(&self) -> &LineageConfig {
            &self.core.config
        }

        /// The number of inputs of every network.
        pub fn num_inputs(&self) -> usize {
            self.core.config.num_inputs
        }

        /// The number of outputs of every network.
        pub fn num_outputs(&self) -> usize {
            self.core.config.num_outputs
        }

        /// The number of individuals in every generation.
        pub fn population_size(&self) -> usize {
            self.core.config.population_size
        }

        /// Where the lineage was forked from, if it is a fork.
        pub fn forked_from(&self) -> Option<&ForkOrigin> {
            self.core.forked_from.as_ref()
        }

        /// The lineage as [`Project::lineages`](crate::Project::lineages) lists it.
        pub fn summary(&self) -> Result<LineageSummary, TyrosineError> {
            self.core.summary(self.num_evaluated()?, None)
        }

        /// An evaluated generation, read from disk, with its fitness and summary.
        /// [`GenerationNotFound`](TyrosineError::GenerationNotFound) unless
        /// `n < num_evaluated()`.
        pub fn generation(&self, n: u64) -> Result<Generation, TyrosineError> {
            if n >= self.num_evaluated()? {
                return Err(self.core.generation_not_found(n));
            }
            self.core.generation(n)
        }

        /// The ancestors of the individual `id`, through every evaluated generation:
        /// each one once, with its parents and the generations it was alive in.
        /// [`IndividualNotFound`](TyrosineError::IndividualNotFound) unless `id` is in
        /// an evaluated generation.
        pub fn ancestry(&self, id: IndividualId) -> Result<Ancestry, TyrosineError> {
            self.core.ancestry(self.num_evaluated()?, id, None)
        }

        /// Like [`ancestry`](Self::ancestry), but only the ancestors alive in the
        /// `generations_back` generations before the individual's first one. Their
        /// parents further back are named in [`Ancestor::parents`](crate::Ancestor) but
        /// not followed, so only the files of that window are read (and, for elites
        /// that lived longer, as far as needed to find when they were born and died).
        pub fn ancestry_within(
            &self,
            id: IndividualId,
            generations_back: u64,
        ) -> Result<Ancestry, TyrosineError> {
            self.core
                .ancestry(self.num_evaluated()?, id, Some(generations_back))
        }

        /// Every evaluated individual descending from `id`, in order of first
        /// appearance.
        pub fn descendants(&self, id: IndividualId) -> Result<Vec<IndividualId>, TyrosineError> {
            self.core.descendants(self.num_evaluated()?, id)
        }

        /// An evaluated generation as a file to give to someone else, who makes a
        /// lineage from it with [`Project::import`](crate::Project::import).
        ///
        /// The new lineage starts with this generation's networks, at the same positions
        /// and in the same species, but not yet scored. The file holds the networks, the
        /// configuration, and the lineage ID, generation, individual IDs and fitness for
        /// information. It does not say what the inputs and outputs mean: tell the other
        /// person.
        pub fn share_generation(&self, n: u64) -> Result<Vec<u8>, TyrosineError> {
            self.core.share(self.num_evaluated()?, n, None)
        }

        /// The same for one individual of generation `n`. The new lineage starts with it
        /// at position 0, and mutated copies of it.
        pub fn share_individual(&self, n: u64, id: IndividualId) -> Result<Vec<u8>, TyrosineError> {
            self.core.share(self.num_evaluated()?, n, Some(id))
        }

        /// A new lineage, opened for evolving, whose history is a copy of generations
        /// `0..=n` of this one; its current generation is `n + 1`. Submitting the same
        /// fitness as this lineage did reproduces it exactly; different fitness gives a
        /// new, equally deterministic branch. This lineage is not changed.
        /// [`GenerationNotFound`](TyrosineError::GenerationNotFound) unless
        /// `n < num_evaluated()`.
        pub fn fork_from(&self, n: u64) -> Result<Lineage, TyrosineError> {
            if n >= self.num_evaluated()? {
                return Err(self.core.generation_not_found(n));
            }
            self.core.fork_from(n)
        }
    };
}

impl Lineage {
    read_methods!();

    /// The number of evaluated generations, which is also the current generation's
    /// number. Never fails on a `Lineage`; it returns a `Result` to match
    /// [`LineageHistory::num_evaluated`].
    pub fn num_evaluated(&self) -> Result<u64, TyrosineError> {
        Ok(self.current.number())
    }

    /// The generation being evaluated. Its [`number`](Generation::number) is
    /// [`num_evaluated`](Lineage::num_evaluated), and its individuals have no fitness
    /// yet. Index it for a network: `lineage.current()[3].activate(&inputs)`.
    pub fn current(&self) -> &Generation {
        &self.current
    }

    /// Activate every network of the current generation once: `inputs[i]` goes to the
    /// network at position `i`.
    ///
    /// `inputs` must have one row per individual, and every row must have
    /// [`num_inputs`](Lineage::num_inputs) values. The result has one row of
    /// `num_outputs` values per individual, in the same order.
    ///
    /// With the `parallel` feature the networks are activated on several threads. The
    /// result is identical either way: every row is computed on its own and written to
    /// its own place, and all checks happen before any work starts.
    pub fn activate_all(&self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, TyrosineError> {
        let size = self.current.len();
        if inputs.len() != size {
            return Err(TyrosineError::BatchLength {
                expected: size,
                actual: inputs.len(),
            });
        }
        let num_inputs = self.num_inputs();
        let mut flat = Vec::with_capacity(size * num_inputs);
        for (row, input) in inputs.iter().enumerate() {
            if input.len() != num_inputs {
                return Err(TyrosineError::InputLength {
                    expected: num_inputs,
                    actual: input.len(),
                    row: Some(row),
                });
            }
            flat.extend_from_slice(input);
        }
        let mut outputs = vec![0.0; size * self.num_outputs()];
        self.activate_rows(&flat, &mut outputs);
        Ok(outputs
            .chunks(self.num_outputs())
            .map(<[f64]>::to_vec)
            .collect())
    }

    /// Like [`Lineage::activate_all`], with flat row-major buffers: `inputs` holds
    /// `population size × num_inputs` values and `outputs` has room for
    /// `population size × num_outputs`. The fastest way to activate, because nothing is
    /// allocated.
    pub fn activate_all_flat(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
    ) -> Result<(), TyrosineError> {
        let size = self.current.len();
        for (buffer, width) in [
            (inputs.len(), self.num_inputs()),
            (outputs.len(), self.num_outputs()),
        ] {
            let expected = size.saturating_mul(width);
            if buffer != expected {
                return Err(TyrosineError::BatchLength {
                    expected,
                    actual: buffer,
                });
            }
        }
        self.activate_rows(inputs, outputs);
        Ok(())
    }

    /// Row `r` of `inputs` goes through the network at position `r`, and its result to
    /// row `r` of `outputs`. The buffer sizes are checked already.
    fn activate_rows(&self, inputs: &[f64], outputs: &mut [f64]) {
        let (num_inputs, num_outputs) = (self.num_inputs(), self.num_outputs());
        let current = &self.current;
        let input = |row: usize| &inputs[row * num_inputs..(row + 1) * num_inputs];
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            outputs
                .par_chunks_mut(num_outputs)
                .enumerate()
                .with_min_len(16)
                .for_each(|(row, out)| current[row].activate_into(input(row), out));
        }
        // One borrow of the thread's scratch buffer for the whole population.
        #[cfg(not(feature = "parallel"))]
        crate::network::with_scratch(|scratch| {
            for (row, out) in outputs.chunks_mut(num_outputs).enumerate() {
                current[row].run(input(row), out, scratch);
            }
        });
    }

    /// Record the current generation's fitness and evolve the next generation.
    ///
    /// `fitness` has one finite value per individual, in position order; higher is
    /// better. The generation is saved before this returns (the commit), and the summary
    /// of the generation that was evaluated is returned. On any error nothing changed,
    /// on disk or in memory.
    pub fn evolve(&mut self, fitness: &[f64]) -> Result<GenerationSummary, TyrosineError> {
        let population = self.current.population();
        let next = population.evolved(fitness)?;
        let summary = summary_of(population, fitness)?;
        self.core.write_generation(population, fitness, &summary)?;
        self.current = Generation::current(next);
        self.core
            .update_manifest(self.current.number(), Some(&summary));
        Ok(summary)
    }

    /// Score every network of the current generation with `score`, then
    /// [`evolve`](Lineage::evolve) with the scores: the easy way to run a generation
    /// when each network can be scored on its own.
    ///
    /// `score` is called once per network, in position order (on this thread, also
    /// with the `parallel` feature), and returns its fitness. The result is the same as
    /// computing the fitness yourself and calling `evolve`.
    ///
    /// ```
    /// use tyrosine::{LineageConfig, Project};
    ///
    /// const XOR: [([f64; 2], f64); 4] =
    ///     [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];
    ///
    /// let project = Project::temporary().unwrap();
    /// let mut lineage = project.create_lineage(LineageConfig::new(2, 1).seed(1)).unwrap();
    /// for _ in 0..10 {
    ///     let summary = lineage
    ///         .evolve_with(|network| {
    ///             let error: f64 = XOR
    ///                 .iter()
    ///                 .map(|(input, target)| (network.activate(input)[0] - target).abs())
    ///                 .sum();
    ///             4.0 - error
    ///         })
    ///         .unwrap();
    ///     println!("generation {}: best {:.3}", summary.generation, summary.best_fitness);
    /// }
    /// assert_eq!(lineage.num_evaluated().unwrap(), 10);
    /// ```
    ///
    /// When networks cannot be scored one at a time (they compete with each other, or a
    /// simulation steps them all together), use [`Lineage::activate_all`] or
    /// [`Lineage::current`] and [`Lineage::evolve`] instead.
    pub fn evolve_with(
        &mut self,
        mut score: impl FnMut(&Network) -> f64,
    ) -> Result<GenerationSummary, TyrosineError> {
        let fitness: Vec<f64> = self.current.networks().map(&mut score).collect();
        self.evolve(&fitness)
    }

    /// Create a lineage: claim an ID, take the lock, write `lineage.msgpack`.
    pub(crate) fn create_in(
        storage: Arc<dyn Storage>,
        config: LineageConfig,
        founders: Vec<v1::FounderRecord>,
        temp: Option<Arc<TempDir>>,
    ) -> Result<Lineage, TyrosineError> {
        let population = new_population(&config, &founders)?; // checks everything first
        let id = claim_id(storage.as_ref())?;
        let lock = lock_lineage(storage.as_ref(), &id)?;
        let core = Core {
            storage,
            id,
            config,
            forked_from: None,
            created_at: now(),
            founders,
            temp,
        };
        core.write_lineage_file()?;
        core.update_manifest(0, None);
        Ok(Lineage {
            _lock: lock,
            current: Generation::current(population),
            core,
        })
    }

    /// Open a lineage to evolve it: take the lock, then compute the current generation.
    pub(crate) fn open_in(
        storage: Arc<dyn Storage>,
        id: &str,
        temp: Option<Arc<TempDir>>,
    ) -> Result<Lineage, TyrosineError> {
        Core::open(storage.clone(), id, temp.clone())?.check_activation()?;
        let lock = lock_lineage(storage.as_ref(), id)?;
        // Read it again now that nobody can delete it: meanwhile it may have been
        // deleted, and its ID used by a new lineage.
        let core = Core::open(storage, id, temp)?;
        core.check_activation()?;
        for dir in [core.dir(), format!("{}/generations", core.dir())] {
            core.storage
                .remove_stale_temp_files(&dir)
                .map_err(|e| io_error(&dir, e))?;
        }
        let population = core.population_after(core.newest_generation()?)?;
        Ok(Lineage {
            _lock: lock,
            current: Generation::current(population),
            core,
        })
    }
}

impl LineageHistory {
    read_methods!();

    /// The number of evaluated generations, read from disk on every call: it grows
    /// while the lineage is evolved elsewhere, and never shrinks.
    pub fn num_evaluated(&self) -> Result<u64, TyrosineError> {
        Ok(self.core.newest_generation()?.map_or(0, |g| g + 1))
    }

    pub(crate) fn open_in(
        storage: Arc<dyn Storage>,
        id: &str,
        temp: Option<Arc<TempDir>>,
    ) -> Result<LineageHistory, TyrosineError> {
        let core = Core::open(storage, id, temp)?;
        core.check_activation()?;
        Ok(LineageHistory { core })
    }
}

impl LineageHistory {
    /// The picked individual, for a new lineage to start from.
    pub(crate) fn candidate(
        &self,
        pick: &Pick<'_>,
        species: u32,
    ) -> Result<Candidate, TyrosineError> {
        self.core
            .candidate(pick.generation, pick.individual, species)
    }
}

/// Delete a lineage. Works on a damaged one too: only its `lineage.msgpack` must exist.
pub(crate) fn delete_lineage(storage: &dyn Storage, id: &str) -> Result<(), TyrosineError> {
    let path = format!("lineages/{id}/lineage.msgpack");
    let exists = || match storage.read(&path) {
        Ok(Some(_)) => Ok(()),
        Ok(None) => Err(TyrosineError::LineageNotFound { id: id.to_owned() }),
        Err(e) => Err(io_error(&path, e)),
    };
    if !is_plain_name(id) {
        return Err(TyrosineError::LineageNotFound { id: id.to_owned() });
    }
    exists()?;
    let lock = lock_lineage(storage, id)?;
    exists()?; // someone else may have deleted it before we had the lock
    storage.remove_file(&path).map_err(|e| io_error(&path, e))?; // the commit
    manifest::remove(storage, id);
    drop(lock); // on Windows, an open file cannot be deleted
    // The lineage is gone. If this fails, only a folder nobody looks at is left.
    let _ = storage.remove_dir_all(&format!("lineages/{id}"));
    Ok(())
}

/// Set the name and notes of a lineage.
pub(crate) fn set_label(
    storage: &dyn Storage,
    id: &str,
    name: &str,
    notes: &str,
) -> Result<(), TyrosineError> {
    read_lineage_file(storage, id)?; // it must exist
    let label = v1::LabelFile {
        name: name.to_owned(),
        notes: notes.to_owned(),
    };
    let path = label_path(id);
    storage
        .write_atomic(&path, &persist::encode_named(persist::KIND_LABEL, &label))
        .map_err(|e| io_error(&path, e))
}

fn label_path(id: &str) -> String {
    format!("lineages/{id}/label.msgpack")
}

/// Seconds since 1970 (UTC). Only shown to people: evolution never depends on it.
fn now() -> Option<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

impl Core {
    /// A lineage that exists on disk, from its `lineage.msgpack`.
    fn open(
        storage: Arc<dyn Storage>,
        id: &str,
        temp: Option<Arc<TempDir>>,
    ) -> Result<Core, TyrosineError> {
        let file = read_lineage_file(storage.as_ref(), id)?;
        Ok(Core {
            config: lineage_config(&file),
            forked_from: file.forked_from.map(|f| ForkOrigin {
                lineage: f.lineage,
                generation: f.generation,
            }),
            created_at: file.created_at,
            founders: file.founders,
            id: id.to_owned(),
            storage,
            temp,
        })
    }

    /// Refuse a lineage whose networks used another activation function than `tanh`.
    /// Not part of [`Core::open`], so [`Project::lineages`](crate::Project::lineages)
    /// still lists such a lineage, and one of them does not hide all the others.
    fn check_activation(&self) -> Result<(), TyrosineError> {
        let path = format!("{}/lineage.msgpack", self.dir());
        let bytes = self.storage.read(&path).map_err(|e| io_error(&path, e))?;
        let bytes = bytes.ok_or_else(|| TyrosineError::LineageNotFound {
            id: self.id.clone(),
        })?;
        match persist::v1_activation(&bytes) {
            Ok(None) => Ok(()),
            Ok(Some(name)) if name == "Tanh" => Ok(()),
            Ok(Some(activation)) => Err(TyrosineError::UnsupportedActivation {
                id: self.id.clone(),
                activation,
            }),
            Err(DecodeError::Corrupt(message)) => Err(TyrosineError::Corrupt { path, message }),
            Err(DecodeError::UnsupportedVersion(found)) => Err(TyrosineError::UnsupportedFormat {
                path,
                found,
                supported: persist::format_version(persist::KIND_LINEAGE),
            }),
        }
    }

    /// `lineages/<id>`
    fn dir(&self) -> String {
        format!("lineages/{}", self.id)
    }

    fn generation_not_found(&self, generation: u64) -> TyrosineError {
        TyrosineError::GenerationNotFound {
            lineage: self.id.clone(),
            generation,
        }
    }

    fn newest_generation(&self) -> Result<Option<u64>, TyrosineError> {
        newest_generation(self.storage.as_ref(), &self.id)
    }

    /// The current generation of a lineage whose newest evaluated generation is
    /// `newest`: that one evolved again with its saved fitness, or generation 0.
    fn population_after(&self, newest: Option<u64>) -> Result<Population, TyrosineError> {
        let Some(n) = newest else {
            return new_population(&self.config, &self.founders).map_err(|e| {
                TyrosineError::Corrupt {
                    path: format!("{}/lineage.msgpack", self.dir()),
                    message: e.to_string(),
                }
            });
        };
        let (population, fitness) = self.load(n)?;
        population
            .evolved(&fitness)
            .map_err(|e| TyrosineError::Corrupt {
                path: self.generation_path(n),
                message: e.to_string(),
            })
    }

    fn generation_path(&self, generation: u64) -> String {
        format!(
            "{}/generations/{}",
            self.dir(),
            persist::generation_file_name(generation)
        )
    }

    /// An evaluated generation's population and fitness, checked against the lineage.
    fn load(&self, generation: u64) -> Result<(Population, Vec<f64>), TyrosineError> {
        let path = self.generation_path(generation);
        let record: v1::GenerationFile =
            read_file(self.storage.as_ref(), &path, persist::KIND_GENERATION)?
                .ok_or_else(|| self.generation_not_found(generation))?;
        let corrupt = |message: String| TyrosineError::Corrupt {
            path: path.clone(),
            message,
        };
        let population = Population::from_state(
            self.config.neat.clone(),
            self.config.num_inputs as u32,
            self.config.num_outputs as u32,
            self.config.population_size,
            &record.state,
        )
        .map_err(corrupt)?;
        if population.generation() != generation {
            return Err(corrupt(
                "generation number does not match the file name".into(),
            ));
        }
        population
            .validate_fitness(&record.fitness)
            .map_err(|e| corrupt(e.to_string()))?;
        Ok((population, record.fitness))
    }

    fn generation(&self, n: u64) -> Result<Generation, TyrosineError> {
        let (population, fitness) = self.load(n)?;
        Generation::evaluated(population, fitness).map_err(|e| TyrosineError::Corrupt {
            path: self.generation_path(n),
            message: e.to_string(),
        })
    }

    /// The summary of this lineage with `num_evaluated` generations, taking the best
    /// fitness and species from `cached` (a manifest entry) if it agrees.
    fn summary(
        &self,
        num_evaluated: u64,
        cached: Option<&v1::ManifestEntry>,
    ) -> Result<LineageSummary, TyrosineError> {
        let (best_fitness, best_species) = match (num_evaluated, cached) {
            (0, _) => (None, None),
            (n, Some(entry)) if entry.num_evaluated == n => {
                (entry.best_fitness, entry.best_species)
            }
            (n, _) => {
                let s = read_summary(self.storage.as_ref(), &self.id, n - 1)?;
                (Some(s.best_fitness), Some(s.best_species))
            }
        };
        let label = read_file::<v1::LabelFile>(
            self.storage.as_ref(),
            &label_path(&self.id),
            persist::KIND_LABEL,
        )?
        .unwrap_or_default();
        Ok(LineageSummary {
            created_at: self.created_at,
            name: label.name,
            notes: label.notes,
            founders: self.founders.iter().map(Founder::from).collect(),
            id: self.id.clone(),
            config: self.config.clone(),
            num_evaluated,
            forked_from: self.forked_from.clone(),
            best_fitness,
            best_species,
        })
    }

    fn ids_reader(&self) -> impl FnMut(u64) -> Result<GenerationIds, TyrosineError> + '_ {
        |g| {
            let path = self.generation_path(g);
            let file: v1::GenerationIds =
                read_file(self.storage.as_ref(), &path, persist::KIND_GENERATION)?
                    .ok_or_else(|| self.generation_not_found(g))?;
            let mut individuals = Vec::with_capacity(file.state.individuals.len());
            for i in file.state.individuals {
                let parents = match i.parents[..] {
                    [] => Parents::None,
                    [a] => Parents::One(a),
                    [a, b] => Parents::Two(a, b),
                    _ => {
                        return Err(TyrosineError::Corrupt {
                            path,
                            message: format!("individual {} has more than two parents", i.id),
                        });
                    }
                };
                individuals.push((i.id, parents));
            }
            debug_assert_eq!(file.state.generation, g);
            Ok(GenerationIds {
                next_individual_id: file.state.next_individual_id,
                individuals,
            })
        }
    }

    fn ancestry(
        &self,
        num_evaluated: u64,
        id: IndividualId,
        generations_back: Option<u64>,
    ) -> Result<Ancestry, TyrosineError> {
        let mut read = self.ids_reader();
        ancestry::Reader::new(&self.id, num_evaluated, &mut read).ancestry(id, generations_back)
    }

    fn descendants(
        &self,
        num_evaluated: u64,
        id: IndividualId,
    ) -> Result<Vec<IndividualId>, TyrosineError> {
        let mut read = self.ids_reader();
        ancestry::Reader::new(&self.id, num_evaluated, &mut read).descendants(id)
    }

    /// An individual of an evaluated generation, for a new lineage to start from.
    fn candidate(
        &self,
        generation: u64,
        individual: IndividualId,
        species: u32,
    ) -> Result<Candidate, TyrosineError> {
        let (population, fitness) = self.load(generation)?;
        let position = population
            .individuals()
            .iter()
            .position(|i| i.id == individual)
            .ok_or_else(|| TyrosineError::IndividualNotFound {
                lineage: self.id.clone(),
                individual,
            })?;
        let genome = population.individuals()[position].genome.clone();
        let folder = self.storage.location();
        Ok(Candidate {
            num_inputs: self.config.num_inputs as u32,
            num_outputs: self.config.num_outputs as u32,
            record: v1::FounderRecord {
                project: folder
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                lineage: self.id.clone(),
                generation,
                individual,
                fitness: fitness[position],
                species,
                genome: genome_record(&genome),
            },
            source: (folder, self.id.clone()),
            genome,
        })
    }

    /// A shared file with one individual of generation `n`, or all of them.
    fn share(
        &self,
        num_evaluated: u64,
        n: u64,
        individual: Option<IndividualId>,
    ) -> Result<Vec<u8>, TyrosineError> {
        if n >= num_evaluated {
            return Err(self.generation_not_found(n));
        }
        let (population, fitness) = self.load(n)?;
        let mut individuals = Vec::new();
        for (k, species) in population.species().iter().enumerate() {
            for &m in &species.members {
                let i = &population.individuals()[m];
                if individual.is_none_or(|wanted| wanted == i.id) {
                    individuals.push(v1::SharedIndividual {
                        id: i.id,
                        fitness: fitness[m],
                        species: if individual.is_none() { k as u32 } else { 0 },
                        genome: genome_record(&i.genome),
                    });
                }
            }
        }
        if let (Some(individual), []) = (individual, &individuals[..]) {
            return Err(TyrosineError::IndividualNotFound {
                lineage: self.id.clone(),
                individual,
            });
        }
        let file = v1::SharedFile {
            num_inputs: self.config.num_inputs as u32,
            num_outputs: self.config.num_outputs as u32,
            population_size: self.config.population_size as u64,
            seed: self.config.seed,
            config: self.config.neat.clone(),
            lineage: self.id.clone(),
            generation: n,
            individuals,
        };
        Ok(persist::encode_named(persist::KIND_SHARED, &file))
    }

    /// Fork after generation `n`, which must exist.
    fn fork_from(&self, n: u64) -> Result<Lineage, TyrosineError> {
        // Compute the fork's current generation first: if the source is damaged,
        // nothing is written.
        let population = self.population_after(Some(n))?;
        let summary = read_summary(self.storage.as_ref(), &self.id, n)?;

        let id = claim_id(self.storage.as_ref())?;
        let lock = lock_lineage(self.storage.as_ref(), &id)?;
        let core = Core {
            storage: self.storage.clone(),
            id,
            config: self.config.clone(),
            forked_from: Some(ForkOrigin {
                lineage: self.id.clone(),
                generation: n,
            }),
            created_at: now(),
            founders: self.founders.clone(),
            temp: self.temp.clone(),
        };
        for g in 0..=n {
            let from = self.generation_path(g);
            let to = core.generation_path(g);
            let bytes = self
                .storage
                .read(&from)
                .map_err(|e| io_error(&from, e))?
                .ok_or_else(|| self.generation_not_found(g))?;
            self.storage
                .write_atomic(&to, &bytes)
                .map_err(|e| io_error(&to, e))?;
        }
        core.write_lineage_file()?; // the commit
        manifest::update(
            core.storage.as_ref(),
            v1::ManifestEntry {
                id: core.id.clone(),
                num_evaluated: n + 1,
                best_fitness: Some(summary.best_fitness),
                best_species: Some(summary.best_species),
            },
        );
        Ok(Lineage {
            _lock: lock,
            current: Generation::current(population),
            core,
        })
    }

    fn write_lineage_file(&self) -> Result<(), TyrosineError> {
        let file = v1::LineageFile {
            lineage_id: self.id.clone(),
            num_inputs: self.config.num_inputs as u32,
            num_outputs: self.config.num_outputs as u32,
            population_size: self.config.population_size as u64,
            seed: self.config.seed,
            config: self.config.neat.clone(),
            forked_from: self.forked_from.as_ref().map(|f| v1::ForkRecord {
                lineage: f.lineage.clone(),
                generation: f.generation,
            }),
            created_at: self.created_at,
            founders: self.founders.clone(),
        };
        let path = format!("{}/lineage.msgpack", self.dir());
        self.storage
            .write_atomic(&path, &persist::encode_lineage(&file))
            .map_err(|e| io_error(&path, e))
    }

    /// Record an evaluated generation: the commit of `evolve`.
    fn write_generation(
        &self,
        population: &Population,
        fitness: &[f64],
        summary: &GenerationSummary,
    ) -> Result<(), TyrosineError> {
        let record = v1::GenerationFile {
            fitness: fitness.to_vec(),
            summary: v1::Summary {
                best_fitness: summary.best_fitness,
                mean_fitness: summary.mean_fitness,
                num_species: summary.num_species as u64,
                best_species: summary.best_species,
                best_id: summary.best_id,
                best_position: summary.best_position as u64,
            },
            state: population.to_state(),
        };
        let path = self.generation_path(population.generation());
        self.storage
            .write_atomic(
                &path,
                &persist::encode_compact(persist::KIND_GENERATION, &record),
            )
            .map_err(|e| io_error(&path, e))
    }

    /// Best effort: the manifest is only a cache.
    fn update_manifest(&self, num_evaluated: u64, newest: Option<&GenerationSummary>) {
        manifest::update(
            self.storage.as_ref(),
            v1::ManifestEntry {
                id: self.id.clone(),
                num_evaluated,
                best_fitness: newest.map(|s| s.best_fitness),
                best_species: newest.map(|s| s.best_species),
            },
        );
    }
}

/// Take the exclusive lock on a lineage, or fail with `LineageBusy`.
fn lock_lineage(storage: &dyn Storage, id: &str) -> Result<LockGuard, TyrosineError> {
    let path = format!("lineages/{id}/lineage.lock");
    match storage.try_lock(&path) {
        Ok(Some(guard)) => Ok(guard),
        Ok(None) => Err(TyrosineError::LineageBusy { id: id.to_owned() }),
        Err(e) => Err(io_error(&path, e)),
    }
}

/// Claim the next free lineage ID by creating its folder.
fn claim_id(storage: &dyn Storage) -> Result<LineageId, TyrosineError> {
    let existing = storage
        .list("lineages")
        .map_err(|e| io_error("lineages", e))?;
    let no_id_left = || TyrosineError::Persistence {
        path: "lineages".into(),
        message: "no lineage ID left: a folder is named with the largest possible number".into(),
    };
    let mut number = match existing.iter().filter_map(|n| n.parse::<u64>().ok()).max() {
        None => 1,
        Some(m) => m.checked_add(1).ok_or_else(no_id_left)?,
    };
    loop {
        let id = format!("{number:06}");
        let dir = format!("lineages/{id}");
        if storage.create_dir(&dir).map_err(|e| io_error(&dir, e))? {
            return Ok(id);
        }
        number = number.checked_add(1).ok_or_else(no_id_left)?;
    }
}

fn lineage_config(file: &v1::LineageFile) -> LineageConfig {
    LineageConfig {
        num_inputs: file.num_inputs as usize,
        num_outputs: file.num_outputs as usize,
        population_size: file.population_size as usize,
        seed: file.seed,
        neat: file.config.clone(),
    }
}

/// Generation 0: made from the founders if there are any, otherwise random.
fn new_population(
    config: &LineageConfig,
    founders: &[v1::FounderRecord],
) -> Result<Population, TyrosineError> {
    if founders.is_empty() {
        return Population::new(
            config.num_inputs,
            config.num_outputs,
            config.population_size,
            config.seed,
            config.neat.clone(),
        );
    }
    let genomes = founders
        .iter()
        .map(|f| {
            Genome::from_record(
                config.num_inputs as u32,
                config.num_outputs as u32,
                &f.genome.hidden_nodes,
                &f.genome.connections,
            )
            .map(|genome| (genome, f.species))
        })
        .collect::<Result<Vec<_>, String>>()
        .map_err(TyrosineError::InvalidConfig)?;
    Population::founded(
        config.num_inputs,
        config.num_outputs,
        config.population_size,
        config.seed,
        config.neat.clone(),
        &genomes,
    )
}

/// Read and decode one file; `None` if it does not exist.
pub(crate) fn read_file<T: serde::de::DeserializeOwned>(
    storage: &dyn Storage,
    path: &str,
    kind: &str,
) -> Result<Option<T>, TyrosineError> {
    let Some(bytes) = storage.read(path).map_err(|e| io_error(path, e))? else {
        return Ok(None);
    };
    match persist::decode(kind, &bytes) {
        Ok(v) => Ok(Some(v)),
        Err(DecodeError::UnsupportedVersion(found)) => Err(TyrosineError::UnsupportedFormat {
            path: path.to_owned(),
            found,
            supported: persist::format_version(kind),
        }),
        Err(DecodeError::Corrupt(message)) => Err(TyrosineError::Corrupt {
            path: path.to_owned(),
            message,
        }),
    }
}

/// 1 to 64 ASCII letters, digits, `-` and `_`: safe as a folder name everywhere, and
/// unable to name anything outside its parent folder. Used for lineage IDs and project
/// names, which callers (such as the server's clients) choose.
pub(crate) fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// The `lineage.msgpack` of a lineage, or `LineageNotFound`.
pub(crate) fn read_lineage_file(
    storage: &dyn Storage,
    id: &str,
) -> Result<v1::LineageFile, TyrosineError> {
    let not_found = || TyrosineError::LineageNotFound { id: id.to_owned() };
    if !is_plain_name(id) {
        return Err(not_found());
    }
    read_file(
        storage,
        &format!("lineages/{id}/lineage.msgpack"),
        persist::KIND_LINEAGE,
    )?
    .ok_or_else(not_found)
}

/// The newest evaluated generation of a lineage, if it has any.
pub(crate) fn newest_generation(
    storage: &dyn Storage,
    id: &str,
) -> Result<Option<u64>, TyrosineError> {
    let dir = format!("lineages/{id}/generations");
    Ok(storage
        .list(&dir)
        .map_err(|e| io_error(&dir, e))?
        .iter()
        .filter_map(|n| persist::parse_generation_file_name(n))
        .max())
}

/// The saved summary of an evaluated generation, without decoding the rest of the file.
pub(crate) fn read_summary(
    storage: &dyn Storage,
    id: &str,
    generation: u64,
) -> Result<v1::Summary, TyrosineError> {
    let path = format!(
        "lineages/{id}/generations/{}",
        persist::generation_file_name(generation)
    );
    let file: v1::GenerationSummaryOnly = read_file(storage, &path, persist::KIND_GENERATION)?
        .ok_or_else(|| TyrosineError::GenerationNotFound {
            lineage: id.to_owned(),
            generation,
        })?;
    Ok(file.summary)
}

/// A lineage's summary for [`Project::lineages`](crate::Project::lineages).
pub(crate) fn lineage_summary(
    storage: &Arc<dyn Storage>,
    id: &str,
    cached: Option<&v1::ManifestEntry>,
) -> Result<LineageSummary, TyrosineError> {
    let core = Core::open(storage.clone(), id, None)?;
    let num_evaluated = core.newest_generation()?.map_or(0, |g| g + 1);
    core.summary(num_evaluated, cached)
}

pub(crate) fn io_error(path: &str, e: std::io::Error) -> TyrosineError {
    TyrosineError::Persistence {
        path: path.to_owned(),
        message: e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::project::Project;
    use crate::storage::{DirStorage, MemStorage};

    fn config() -> LineageConfig {
        LineageConfig::new(2, 1).population(40).seed(99)
    }

    /// Fitness depends only on the networks, so a replayed generation gets the same values.
    fn fitness(generation: &Generation) -> Vec<f64> {
        generation
            .networks()
            .map(|n| n.activate(&[1.0, -0.5])[0] * 8.0 - 3.0)
            .collect()
    }

    /// The population after `generations` evolutions, without any persistence.
    fn reference(generations: u64) -> Vec<u8> {
        let c = config();
        let mut generation = Generation::current(
            Population::new(
                c.num_inputs,
                c.num_outputs,
                c.population_size,
                c.seed,
                c.neat,
            )
            .unwrap(),
        );
        while generation.number() < generations {
            let f = fitness(&generation);
            generation = Generation::current(generation.population().evolved(&f).unwrap());
        }
        generation.population().state_bytes()
    }

    fn state(lineage: &Lineage) -> Vec<u8> {
        lineage.current().population().state_bytes()
    }

    fn step(lineage: &mut Lineage) -> Result<GenerationSummary, TyrosineError> {
        let f = fitness(lineage.current());
        lineage.evolve(&f)
    }

    fn project(storage: &Arc<MemStorage>) -> Project {
        Project::with_storage(storage.clone())
    }

    /// A lineage evolved `generations` times; returns its storage.
    fn evolved_lineage(generations: u64) -> Arc<MemStorage> {
        let storage = Arc::new(MemStorage::new());
        let mut lineage = project(&storage).create_lineage(config()).unwrap();
        while lineage.num_evaluated().unwrap() < generations {
            step(&mut lineage).unwrap();
        }
        storage
    }

    #[test]
    fn reopening_continues_exactly_where_it_left_off() {
        let storage = Arc::new(MemStorage::new());
        let mut lineage = project(&storage).create_lineage(config()).unwrap();
        assert_eq!(lineage.id(), "000001");
        assert_eq!(state(&lineage), reference(0));
        for _ in 0..4 {
            step(&mut lineage).unwrap();
        }
        let before = state(&lineage);
        drop(lineage);
        let mut lineage = project(&storage).lineage("000001").unwrap();
        assert_eq!(lineage.num_evaluated().unwrap(), 4);
        assert_eq!(state(&lineage), before);
        assert_eq!(before, reference(4));
        step(&mut lineage).unwrap();
        assert_eq!(state(&lineage), reference(5));
        // Nothing but the lineage file and the generations is stored.
        let mut files = storage.list("lineages/000001").unwrap();
        files.retain(|f| f != "lineage.lock");
        assert_eq!(files, ["generations", "lineage.msgpack"]);
        // A second lineage gets the next ID.
        let second = project(&storage).create_lineage(config()).unwrap();
        assert_eq!(second.id(), "000002");
    }

    #[test]
    fn evolve_returns_the_summary_that_is_saved() {
        let storage = evolved_lineage(0);
        let mut lineage = project(&storage).lineage("000001").unwrap();
        let before = lineage.current().clone();
        let f = fitness(&before);
        let summary = lineage.evolve(&f).unwrap();
        assert_eq!(summary.generation, 0);
        assert_eq!(summary.best_fitness, f[summary.best_position]);
        assert_eq!(
            summary.best_id,
            before.individual(summary.best_position).unwrap().id()
        );
        assert_eq!(summary.best, before[summary.best_position]);
        // The same as reading the generation back, and as the file's summary.
        let read = lineage.generation(0).unwrap();
        assert_eq!(read.summary(), Some(&summary));
        let saved = read_summary(storage.as_ref(), "000001", 0).unwrap();
        assert_eq!(saved.best_species, summary.best_species);
        assert_eq!(saved.best_position, summary.best_position as u64);
        assert_eq!(
            lineage.summary().unwrap().best_fitness,
            Some(summary.best_fitness)
        );
        // evolve_with gives the same as evolve.
        let mut other = project(&storage).create_lineage(config()).unwrap();
        let with = other
            .evolve_with(|n| n.activate(&[1.0, -0.5])[0] * 8.0 - 3.0)
            .unwrap();
        assert_eq!(with, summary);
    }

    #[test]
    fn species_statistics_explain_the_next_generation() {
        // Without interspecies mating, every child's parents are in one species.
        let mut c = config();
        c.neat.interspecies_mating_rate = 0.0;
        let storage = Arc::new(MemStorage::new());
        let mut lineage = project(&storage).create_lineage(c).unwrap();
        for _ in 0..30 {
            step(&mut lineage).unwrap();
        }
        for g in 0..29 {
            let evaluated = lineage.generation(g).unwrap();
            let next = if g + 1 < 30 {
                lineage.generation(g + 1).unwrap()
            } else {
                lineage.current().clone()
            };
            let species_of: BTreeMap<IndividualId, u64> = evaluated
                .individuals()
                .map(|i| (i.id(), i.species()))
                .collect();
            let mut children: BTreeMap<u64, u32> = BTreeMap::new();
            for child in next.individuals() {
                let parent = match child.parents() {
                    // An elite keeps its own ID; anyone else names a parent.
                    _ if species_of.contains_key(&child.id()) => child.id(),
                    p => p.ids().next().expect("a child has parents"),
                };
                *children.entry(species_of[&parent]).or_default() += 1;
            }
            let summary = evaluated.summary().unwrap();
            let mut best_share = f64::NEG_INFINITY;
            for s in evaluated.species() {
                assert_eq!(
                    s.offspring,
                    Some(children.get(&s.id).copied().unwrap_or(0)),
                    "species {} of generation {g}",
                    s.id
                );
                let total: f64 = s
                    .members
                    .iter()
                    .map(|&m| evaluated.individual(m).unwrap().fitness().unwrap())
                    .sum();
                assert_eq!(s.mean_fitness, Some(total / s.members.len() as f64));
                best_share = best_share.max(s.share.unwrap());
            }
            let best = evaluated.species_by_id(summary.best_species).unwrap();
            assert_eq!(best.share, Some(best_share));
            assert_eq!(summary.num_species, evaluated.species().len());
        }
        // The current generation has no statistics yet.
        assert!(
            lineage
                .current()
                .species()
                .iter()
                .all(|s| s.share.is_none())
        );
        assert!(lineage.current().summary().is_none());
        assert!(lineage.current().best().is_none());
    }

    #[test]
    fn fork_from_replays_or_branches_deterministically() {
        let storage = evolved_lineage(4);
        let source = project(&storage).inspect_lineage("000001").unwrap();

        let mut fork = source.fork_from(1).unwrap();
        assert_eq!(fork.id(), "000002");
        assert_eq!(
            fork.forked_from(),
            Some(&ForkOrigin {
                lineage: "000001".into(),
                generation: 1
            })
        );
        // Generations 0 and 1 are history, 2 is current.
        assert_eq!(fork.num_evaluated().unwrap(), 2);
        assert_eq!(state(&fork), reference(2));
        for g in 0..2 {
            let name = persist::generation_file_name(g);
            assert_eq!(
                storage
                    .read(&format!("lineages/000002/generations/{name}"))
                    .unwrap(),
                storage
                    .read(&format!("lineages/000001/generations/{name}"))
                    .unwrap()
            );
        }

        // The same fitness reproduces the source exactly.
        step(&mut fork).unwrap();
        assert_eq!(state(&fork), reference(3));

        // Different fitness branches off.
        let mut branch = source.fork_from(1).unwrap();
        let reversed: Vec<f64> = fitness(branch.current()).iter().map(|x| -x).collect();
        branch.evolve(&reversed).unwrap();
        assert_ne!(state(&branch), reference(3));

        // The source is untouched, and a reopened fork remembers its origin.
        assert_eq!(
            state(&project(&storage).lineage("000001").unwrap()),
            reference(4)
        );
        drop(fork);
        let fork = project(&storage).lineage("000002").unwrap();
        assert_eq!(fork.forked_from().map(|o| o.generation), Some(1));
        assert_eq!(state(&fork), reference(3));
        assert_eq!(
            fork.summary().unwrap().forked_from,
            fork.forked_from().cloned()
        );
    }

    #[test]
    fn fork_errors() {
        let storage = evolved_lineage(2);
        let source = project(&storage).lineage("000001").unwrap();
        // Generation 2 is current, not evaluated, so it cannot be forked yet.
        assert!(matches!(
            source.fork_from(2),
            Err(TyrosineError::GenerationNotFound { generation: 2, .. })
        ));
        // Forking an open lineage is fine: the source is only read.
        let fork = source.fork_from(0).unwrap();
        assert_eq!(state(&fork), reference(1));
    }

    #[test]
    fn a_lineage_can_only_be_open_once() {
        let storage = evolved_lineage(1);
        let p = project(&storage);
        let lineage = p.lineage("000001").unwrap();
        assert!(matches!(
            p.lineage("000001"),
            Err(TyrosineError::LineageBusy { id }) if id == "000001"
        ));
        // Reading is never blocked.
        assert_eq!(
            p.inspect_lineage("000001")
                .unwrap()
                .num_evaluated()
                .unwrap(),
            1
        );
        drop(lineage);
        let reopened = p.lineage("000001").unwrap();
        assert!(matches!(
            p.lineage("000001"),
            Err(TyrosineError::LineageBusy { .. })
        ));
        drop(reopened);
        assert!(p.lineage("000001").is_ok());
    }

    #[test]
    fn the_lock_works_between_real_directory_handles() {
        let root = std::env::temp_dir().join(format!("tyrosine-busy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let open = |storage: DirStorage| Project::with_storage(Arc::new(storage));
        let lineage = open(DirStorage::new(root.clone()))
            .create_lineage(config())
            .unwrap();
        // A second handle on the same folder is refused, as a second process would be.
        assert!(matches!(
            open(DirStorage::new(root.clone())).lineage(lineage.id()),
            Err(TyrosineError::LineageBusy { .. })
        ));
        let id = lineage.id().clone();
        drop(lineage);
        drop(open(DirStorage::new(root.clone())).lineage(&id).unwrap());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_manifest_tracks_lineages_and_can_be_rebuilt() {
        let storage = Arc::new(MemStorage::new());
        let p = project(&storage);
        let mut lineage = p.create_lineage(config()).unwrap();
        let manifest = || manifest::read(storage.as_ref()).expect("manifest exists");
        assert_eq!(manifest().lineages.len(), 1);
        assert_eq!(manifest().lineages[0].num_evaluated, 0);
        assert_eq!(manifest().lineages[0].best_fitness, None);

        let mut last = None;
        for _ in 0..3 {
            last = Some(step(&mut lineage).unwrap());
        }
        let last = last.unwrap();
        let entry = &manifest().lineages[0];
        assert_eq!(entry.num_evaluated, 3);
        assert_eq!(entry.best_fitness, Some(last.best_fitness));
        assert_eq!(entry.best_species, Some(last.best_species));

        let fork = lineage.fork_from(1).unwrap();
        let entries = manifest().lineages;
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].id, *fork.id());
        assert_eq!(entries[1].num_evaluated, 2);

        // Whatever the manifest says, rebuilding from the folders gives the same.
        let expected = manifest();
        assert_eq!(manifest::rebuild(storage.as_ref()), expected);

        // A stale entry is not believed: listing reads the generation files instead.
        let mut stale = manifest();
        stale.lineages[0].best_fitness = Some(-1.0);
        stale.lineages[0].num_evaluated = 2;
        storage
            .write_atomic(
                manifest::PATH,
                &persist::encode_named(persist::KIND_MANIFEST, &stale),
            )
            .unwrap();
        assert_eq!(
            p.lineages().unwrap()[0].best_fitness,
            Some(last.best_fitness)
        );

        // A deleted or corrupt manifest is repaired by the next commit, never an error.
        drop(fork);
        for damage in [None, Some(&b"garbage"[..])] {
            match damage {
                None => storage.delete(manifest::PATH),
                Some(bytes) => storage.write_atomic(manifest::PATH, bytes).unwrap(),
            }
            assert!(manifest::read(storage.as_ref()).is_none());
            assert_eq!(p.lineages().unwrap().len(), 2, "listing does not need it");
            let mut again = p.lineage("000002").unwrap();
            step(&mut again).unwrap();
            let entries = manifest().lineages;
            assert_eq!(entries.len(), 2, "rebuilt from the folders");
            assert_eq!(entries[0].id, "000001");
        }
    }

    #[test]
    fn a_failed_evolve_changes_nothing() {
        let storage = evolved_lineage(2);
        let mut lineage = project(&storage).lineage("000001").unwrap();
        let before = state(&lineage);
        storage.crash_after(0); // the next write fails
        assert!(matches!(
            step(&mut lineage),
            Err(TyrosineError::Persistence { .. })
        ));
        assert_eq!(state(&lineage), before, "unchanged in memory");
        let after = Arc::new(storage.restarted());
        assert_eq!(state(&project(&after).lineage("000001").unwrap()), before);
        // Bad fitness is refused before anything is written.
        let storage = evolved_lineage(1);
        let mut lineage = project(&storage).lineage("000001").unwrap();
        assert!(matches!(
            lineage.evolve(&[1.0]),
            Err(TyrosineError::FitnessLength { .. })
        ));
        let mut f = fitness(lineage.current());
        f[3] = f64::NAN;
        assert!(matches!(
            lineage.evolve(&f),
            Err(TyrosineError::NonFiniteFitness { position: 3, .. })
        ));
        assert_eq!(lineage.num_evaluated().unwrap(), 1);
        assert_eq!(
            newest_generation(storage.as_ref(), "000001").unwrap(),
            Some(0)
        );
    }

    #[test]
    fn crash_during_fork_leaves_no_visible_lineage() {
        for budget in 0.. {
            let storage = evolved_lineage(3);
            storage.crash_after(budget);
            let result = project(&storage)
                .inspect_lineage("000001")
                .unwrap()
                .fork_from(1);
            if !storage.crashed() {
                result.unwrap();
                break;
            }
            let after = Arc::new(storage.restarted());
            // Either the fork is complete and usable, or it is invisible.
            match project(&after).lineage("000002") {
                Ok(fork) => assert_eq!(state(&fork), reference(2)),
                Err(TyrosineError::LineageNotFound { .. }) => {
                    assert_eq!(project(&after).lineages().unwrap().len(), 1);
                }
                Err(e) => panic!("crash after {budget} operations: {e}"),
            }
            // The source is never affected.
            assert_eq!(
                state(&project(&after).lineage("000001").unwrap()),
                reference(3)
            );
        }
    }

    #[test]
    fn crash_during_delete_leaves_a_whole_lineage_or_none() {
        for budget in 0.. {
            let storage = evolved_lineage(3);
            project(&storage).lineage("000001").unwrap();
            storage.crash_after(budget);
            let _ = project(&storage).delete_lineage("000001");
            let crashed = storage.crashed();
            let after = Arc::new(storage.restarted());
            let p = project(&after);
            match p.lineage("000001") {
                Ok(lineage) => assert_eq!(state(&lineage), reference(3)),
                Err(TyrosineError::LineageNotFound { .. }) => {
                    assert!(p.lineages().unwrap().is_empty());
                    // What is left of the folder is never mistaken for a new lineage.
                    let new = p.create_lineage(config()).unwrap();
                    assert_eq!(state(&new), reference(0));
                    assert_eq!(new.num_evaluated().unwrap(), 0);
                }
                Err(e) => panic!("crash after {budget} operations: {e}"),
            }
            if !crashed {
                assert!(after.list("lineages/000002").unwrap().is_empty());
                break;
            }
        }
    }

    #[test]
    fn a_damaged_lineage_can_be_deleted() {
        let storage = evolved_lineage(1);
        storage
            .write_atomic("lineages/000001/lineage.msgpack", b"garbage")
            .unwrap();
        project(&storage).delete_lineage("000001").unwrap();
        assert!(project(&storage).lineages().unwrap().is_empty());
    }

    #[test]
    fn only_founded_lineages_use_the_newer_format() {
        let storage = evolved_lineage(2);
        let p = project(&storage);
        let source = p.inspect_lineage("000001").unwrap();
        let pick = Pick {
            source: &source,
            generation: 1,
            individual: source.generation(1).unwrap().best().unwrap().id(),
        };
        let founded = p.create_lineage_from(config(), &[pick]).unwrap();
        assert_eq!(founded.id(), "000002");
        #[derive(serde::Deserialize)]
        struct Header {
            format_version: u16,
        }
        for (id, version) in [("000001", 2), ("000002", 3)] {
            let path = format!("lineages/{id}/lineage.msgpack");
            let bytes = storage.read(&path).unwrap().unwrap();
            let header: Header = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(header.format_version, version);
        }
    }

    #[test]
    fn missing_lineages_and_bad_files() {
        let storage = Arc::new(MemStorage::new());
        let p = project(&storage);
        assert!(matches!(
            p.lineage("000001"),
            Err(TyrosineError::LineageNotFound { .. })
        ));
        assert!(matches!(
            p.lineage("../000001"),
            Err(TyrosineError::LineageNotFound { .. })
        ));
        let mut lineage = p.create_lineage(config()).unwrap();
        step(&mut lineage).unwrap();
        drop(lineage);
        storage
            .write_atomic(
                &format!(
                    "lineages/000001/generations/{}",
                    persist::generation_file_name(0)
                ),
                b"garbage",
            )
            .unwrap();
        assert!(matches!(
            p.lineage("000001"),
            Err(TyrosineError::Corrupt { .. })
        ));
    }

    #[test]
    fn lineages_with_another_activation_function_are_refused_but_listed() {
        let storage = evolved_lineage(2);
        let p = project(&storage);
        drop(p.create_lineage(config()).unwrap()); // 000002, a current one
        let before = state(&p.lineage("000001").unwrap());
        let file = read_lineage_file(storage.as_ref(), "000001").unwrap();
        let save_as_v1 = |activation: &str| {
            let bytes = persist::encode_v1_lineage(&file, activation);
            storage
                .write_atomic("lineages/000001/lineage.msgpack", &bytes)
                .unwrap();
        };

        save_as_v1("SteepSigmoid");
        let refused = |e: TyrosineError| {
            assert_eq!(e.code(), "unsupported_activation");
            assert!(e.to_string().contains("SteepSigmoid"), "{e}");
        };
        refused(p.lineage("000001").err().unwrap());
        refused(p.inspect_lineage("000001").err().unwrap());
        // It is still listed, and does not get in the way of the others.
        assert_eq!(p.lineages().unwrap().len(), 2);
        p.lineage("000002").unwrap();

        // The same file with tanh continues exactly as before.
        save_as_v1("Tanh");
        assert_eq!(state(&p.lineage("000001").unwrap()), before);
        assert_eq!(
            p.inspect_lineage("000001")
                .unwrap()
                .num_evaluated()
                .unwrap(),
            2
        );
    }

    /// Simulate a crash at every storage operation of a session, restart, finish the
    /// work, and check the result is identical to a lineage that was never interrupted.
    #[test]
    fn crash_at_every_step_recovers_exactly() {
        const TARGET: u64 = 5;

        /// The lineage that exists, if any. A crash right after claiming a folder leaves
        /// an empty folder, which is not a lineage.
        fn existing(storage: &MemStorage) -> Option<String> {
            storage.list("lineages").unwrap().into_iter().find(|id| {
                storage
                    .read(&format!("lineages/{id}/lineage.msgpack"))
                    .unwrap()
                    .is_some()
            })
        }

        /// Drive a lineage toward the target; stops at the first error (the crash).
        fn session(storage: &Arc<MemStorage>) -> Result<(), TyrosineError> {
            let mut lineage = match existing(storage) {
                Some(id) => project(storage).lineage(id)?,
                None => project(storage).create_lineage(config())?,
            };
            while lineage.num_evaluated()? < TARGET {
                step(&mut lineage)?;
            }
            Ok(())
        }

        let mut crash_points = 0;
        for budget in 0.. {
            let storage = Arc::new(MemStorage::new());
            storage.crash_after(budget);
            let result = session(&storage);
            if !storage.crashed() {
                result.unwrap();
                break;
            }
            crash_points += 1;
            let after = Arc::new(storage.restarted());
            session(&after).unwrap();
            let id = existing(&after).unwrap();
            let resumed = project(&after).lineage(&id).unwrap();
            assert_eq!(
                state(&resumed),
                reference(TARGET),
                "crash after {budget} operations"
            );
            // Every evaluated generation is complete and consistent.
            for g in 0..TARGET {
                assert_eq!(resumed.generation(g).unwrap().number(), g);
            }
        }
        assert!(
            crash_points > 10,
            "the test exercised every write ({crash_points} crash points)"
        );
    }

    #[test]
    fn works_on_a_real_directory() {
        let project = Project::temporary().unwrap();
        let mut lineage = project.create_lineage(config()).unwrap();
        for _ in 0..3 {
            step(&mut lineage).unwrap();
        }
        let id = lineage.id().clone();
        drop(lineage);
        let lineage = project.lineage(&id).unwrap();
        assert_eq!(state(&lineage), reference(3));
    }

    #[test]
    fn the_partial_decoders_agree_with_the_full_one() {
        let storage = evolved_lineage(3);
        let path = format!(
            "lineages/000001/generations/{}",
            persist::generation_file_name(2)
        );
        let bytes = storage.read(&path).unwrap().unwrap();
        let full: v1::GenerationFile = persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
        let summary: v1::GenerationSummaryOnly =
            persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
        assert_eq!(summary.summary, full.summary);
        let ids: v1::GenerationIds = persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
        assert_eq!(ids.state.generation, full.state.generation);
        assert_eq!(ids.state.next_individual_id, full.state.next_individual_id);
        let pairs: Vec<(u64, Vec<u64>)> = ids
            .state
            .individuals
            .into_iter()
            .map(|i| (i.id, i.parents))
            .collect();
        let expected: Vec<(u64, Vec<u64>)> = full
            .state
            .individuals
            .into_iter()
            .map(|i| (i.id, i.parents))
            .collect();
        assert_eq!(pairs, expected);
    }

    #[test]
    fn ancestry_of_a_real_lineage() {
        let storage = evolved_lineage(12);
        let history = project(&storage).inspect_lineage("000001").unwrap();
        let last = history.generation(11).unwrap();
        let best = last.best().unwrap();
        let ancestry = history.ancestry(best.id()).unwrap();
        assert_eq!(ancestry.parents, best.parents());
        assert!(ancestry.last_generation >= 11);
        // Every ancestor's parents are ancestors too, back to generation 0.
        for a in ancestry.ancestors.values() {
            for p in a.parents.ids() {
                assert!(ancestry.ancestors.contains_key(&p));
            }
        }
        assert!(!ancestry.in_generation(0).is_empty());
        // A window is the same, restricted to recent ancestors.
        let window = history.ancestry_within(best.id(), 3).unwrap();
        for (id, a) in &window.ancestors {
            assert_eq!(ancestry.ancestors[id], *a);
            assert!(a.last_generation + 3 >= ancestry.first_generation);
        }
        // Each ancestor in generation 0 has this individual among its descendants.
        for id in ancestry.in_generation(0) {
            assert!(history.descendants(id).unwrap().contains(&best.id()));
        }
    }

    #[test]
    fn a_history_sees_the_lineage_grow_from_another_thread() {
        let project = Project::temporary().unwrap();
        let mut lineage = project.create_lineage(config()).unwrap();
        let history = project.inspect_lineage(lineage.id()).unwrap();
        assert_eq!(history.num_evaluated().unwrap(), 0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..5 {
                    step(&mut lineage).unwrap();
                }
            });
        });
        assert_eq!(history.num_evaluated().unwrap(), 5);
        assert_eq!(history.generation(4).unwrap().number(), 4);
        assert_eq!(history.summary().unwrap().num_evaluated, 5);
    }
}
