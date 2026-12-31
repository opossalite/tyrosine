// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lineages: an evolving population and its history on disk.
//!
//! # Files
//!
//! ```text
//! <project>/lineages/<id>/lineage.msgpack                       metadata and configuration
//! <project>/lineages/<id>/lineage.lock                          held while a `Lineage` is open
//! <project>/lineages/<id>/generations/generation-NNNNNN.msgpack evaluated generations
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
//! - `create`: take the lock (which creates the folder), check that the ID is free, delete
//!   generations left over from a crash, write `lineage.msgpack`.
//!   That is the commit; the current generation is generation 0, made from the seed.
//! - `evolve`: compute the next generation in memory, then write generation file `k`.
//!   That is the commit; only then does the `Lineage` move on to `k + 1`.
//! - `open`: if the newest generation file is `L`, evolve it again with its saved
//!   fitness to get generation `L + 1`; with no generation files, make generation 0
//!   from the seed.
//! - Other programs, such as `tyrosine-manager`, may create, fork and delete lineages in the
//!   same way. A `lineage.msgpack` they write can also hold founders: evolved networks to
//!   start from. Generation 0 is then made from those and the seed.
//! - `delete`: take the lock, then delete `lineage.msgpack`. That is the commit: without it
//!   the folder is not a lineage. Then delete the rest of the folder.
//! - `fork_from(id, n)`: claim the ID like `create`, copy generation files `0..=n`, then
//!   write `lineage.msgpack`. Until that last write the folder is not a lineage, and
//!   listings skip it. `fork_from_with` can change the settings: generation `n` is then
//!   evolved with the new ones, after its networks got any new inputs and outputs. The file
//!   keeps the earlier settings, because reading generations up to `n` needs them.
//!
//! - Trimming (`LineageConfig::trim_history`): a generation file that need not be kept in full
//!   ([`is_kept`]) is replaced, in one atomic write, by a much smaller one without the genomes
//!   but with the same fitness. Both say the same, because evolving from the last full
//!   generation before it gives the genomes again. So this is never a commit: a reader, or a
//!   crash, sees one form or the other. `evolve` trims one generation after its commit, and
//!   ignores a failure. `fork_from` trims its copies, but writes generation `n` in full.
//!   `tyrosine-manager` can start trimming an existing lineage: holding the lock, it trims the
//!   generation files, then writes `lineage.msgpack` with the setting on.
//!
//! A crash at any point leaves either the old state or the committed one. Reopening
//! needs no repair beyond removing half-written temporary files, so a failed write
//! always means that nothing changed.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ancestry::{self, Ancestry, GenerationIds};
use crate::config::LineageConfig;
use crate::error::TyrosineError;
use crate::generation::{Generation, GenerationSummary, summary_of};
use crate::genome::Genome;
use crate::network::Network;
use crate::persist::{self, DecodeError, StoredGeneration, body};
use crate::population::{IndividualId, Parents, Population};
use crate::project::TempDir;
use crate::storage::{LockGuard, Storage};
use crate::views::{EarlierConfig, Founder, LineageSummary};

/// Identifies a lineage in its project, such as `walker`: 1 to 64 ASCII letters, digits, `-` or
/// `_`.
pub type LineageId = String;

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
    /// What the first generations evolved with, if a fork changed it; oldest first.
    earlier_configs: Vec<EarlierConfig>,
    forked_from: Option<ForkOrigin>,
    created_at: Option<u64>,
    /// What generation 0 is made from, if not from random networks.
    founders: Vec<body::FounderRecord>,
    /// The trimmed generation that was computed last, as it was evaluated. Reading the
    /// generations in order then takes one step for each.
    recomputed: Mutex<Option<Population>>,
    /// Keeps a temporary project's folder alive.
    temp: Option<Arc<TempDir>>,
}

/// How many of the newest evaluated generations are always kept in full. At least 1: the
/// current generation is computed from the newest one.
const KEPT_NEWEST: u64 = 10;

/// Whether trimming keeps a generation in full when `newest` is the newest evaluated one: 0 to
/// 9, every 10th until 100, every 100th until 1000, then every 1000th, and the newest ones. So
/// at most 999 generations have to be evolved to compute one again.
/// `tyrosine-manager` does the same (`is_kept` in `changes.py`).
fn is_kept(generation: u64, newest: u64) -> bool {
    let step = generation
        .checked_ilog10()
        .map_or(1, |n| 10u64.pow(n.min(3)));
    generation.is_multiple_of(step) || newest - generation < KEPT_NEWEST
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

        /// The configuration the lineage evolves with.
        pub fn config(&self) -> &LineageConfig {
            &self.core.config
        }

        /// The configuration that the offspring of evaluated generation `n` were made with.
        /// The same as [`config`](Self::config), unless a fork changed it later
        /// ([`fork_from_with`](Self::fork_from_with)).
        /// [`GenerationNotFound`](TyrosineError::GenerationNotFound) unless
        /// `n < num_evaluated()`.
        pub fn config_at(&self, n: u64) -> Result<&LineageConfig, TyrosineError> {
            if n >= self.count_evaluated()? {
                return Err(self.core.generation_not_found(n));
            }
            Ok(self.core.config_at(n))
        }

        /// The number of inputs of every network. A fork can add some: generations before
        /// that keep fewer.
        pub fn num_inputs(&self) -> usize {
            self.core.config.num_inputs
        }

        /// The number of outputs of every network. A fork can add some: generations before
        /// that keep fewer.
        pub fn num_outputs(&self) -> usize {
            self.core.config.num_outputs
        }

        /// The number of individuals in every generation. A fork can change it: generations
        /// before that keep their own [`len`](Generation::len).
        pub fn population_size(&self) -> usize {
            self.core.config.population_size
        }

        /// Where the lineage was forked from, if it is a fork.
        pub fn forked_from(&self) -> Option<&ForkOrigin> {
            self.core.forked_from.as_ref()
        }

        /// The lineage as [`Project::lineages`](crate::Project::lineages) lists it.
        pub fn summary(&self) -> Result<LineageSummary, TyrosineError> {
            self.core.summary(self.count_evaluated()?)
        }

        /// An evaluated generation, read from disk, with its fitness and summary.
        /// [`GenerationNotFound`](TyrosineError::GenerationNotFound) unless
        /// `n < num_evaluated()`.
        ///
        /// If it was trimmed ([`trim_history`](field@LineageConfig::trim_history)), its
        /// networks are computed again, which takes longer the further it is from the last
        /// kept generation before it. To read many, go from old to new: each one then
        /// continues from the one before.
        pub fn generation(&self, n: u64) -> Result<Generation, TyrosineError> {
            if n >= self.count_evaluated()? {
                return Err(self.core.generation_not_found(n));
            }
            self.core.generation(n)
        }

        /// The newest evaluated generation, read from disk like
        /// [`generation`](Self::generation), or `None` if there is none yet. For example, to
        /// let every network play against the last champion:
        ///
        /// ```
        /// # use tyrosine::{LineageConfig, Network, Project};
        /// # let mut lineage = Project::temporary()?.create_lineage("walker", LineageConfig::new(2, 1))?;
        /// # assert!(lineage.latest()?.is_none());
        /// # let summary = lineage.evolve(&[0.0; 150])?;
        /// let champion: Option<Network> = lineage
        ///     .latest()?
        ///     .and_then(|generation| generation.best().map(|best| best.network().clone()));
        /// # assert_eq!(champion, Some(summary.best));
        /// # Ok::<(), tyrosine::TyrosineError>(())
        /// ```
        pub fn latest(&self) -> Result<Option<Generation>, TyrosineError> {
            let newest = self.count_evaluated()?.checked_sub(1);
            newest.map(|n| self.core.generation(n)).transpose()
        }

        /// The ancestors of the individual `id`, through every evaluated generation:
        /// each one once, with its parents and the generations it was alive in.
        /// [`IndividualNotFound`](TyrosineError::IndividualNotFound) unless `id` is in
        /// an evaluated generation.
        pub fn ancestry(&self, id: IndividualId) -> Result<Ancestry, TyrosineError> {
            self.core.ancestry(self.count_evaluated()?, id, None)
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
                .ancestry(self.count_evaluated()?, id, Some(generations_back))
        }

        /// Every evaluated individual descending from `id`, in order of first
        /// appearance.
        pub fn descendants(&self, id: IndividualId) -> Result<Vec<IndividualId>, TyrosineError> {
            self.core.descendants(self.count_evaluated()?, id)
        }

        /// A new lineage called `id`, opened for evolving, whose history is a copy of generations
        /// `0..=n` of this one; its current generation is `n + 1`. Submitting the same
        /// fitness as this lineage did reproduces it exactly; different fitness gives a
        /// new, equally deterministic branch. This lineage is not changed.
        /// [`GenerationNotFound`](TyrosineError::GenerationNotFound) unless
        /// `n < num_evaluated()`. The ID is as for
        /// [`create_lineage`](crate::Project::create_lineage).
        pub fn fork_from(&self, id: impl AsRef<str>, n: u64) -> Result<Lineage, TyrosineError> {
            self.fork_from_with(id, n, |_| ())
        }

        /// Like [`fork_from`](Self::fork_from), with different settings from there on:
        /// `change` gets the configuration of generation `n` ([`config_at`](Self::config_at))
        /// to edit. The first generation made with the new settings is `n + 1`.
        ///
        /// ```
        /// # use tyrosine::{LineageConfig, Project};
        /// # let mut lineage = Project::temporary()?.create_lineage("walker", LineageConfig::new(2, 1))?;
        /// # lineage.evolve(&[0.0; 150])?;
        /// let fork = lineage.fork_from_with("fork", 0, |config| {
        ///     config.set_species_stagnation_limit(None);
        ///     config.set_add_node_rate(0.1);
        /// })?;
        /// # assert_eq!(fork.config().add_node_rate, 0.1);
        /// # Ok::<(), tyrosine::TyrosineError>(())
        /// ```
        ///
        /// If `species_compatibility_threshold` changes, a threshold that `target_species`
        /// has moved starts again from the new value.
        ///
        /// `population_size` can go up or down. `num_inputs` and `num_outputs` can only go
        /// up: the new ones come after the existing ones, and evolution connects them over
        /// time. Until then a network ignores its new inputs, and its new outputs are 0.
        /// Generations up to `n` keep their size and their networks.
        ///
        /// `trim_history` applies to the whole fork, also to the generations it copies. Unless you
        /// change it, it is that of this lineage. So a fork is also a way to trim a lineage
        /// that was not.
        ///
        /// `seed` and `initial_connectivity` can't change, because they only affect
        /// generation 0. That, fewer inputs or outputs, and values out of range are
        /// [`InvalidConfig`](TyrosineError::InvalidConfig).
        pub fn fork_from_with(
            &self,
            id: impl AsRef<str>,
            n: u64,
            change: impl FnOnce(&mut LineageConfig),
        ) -> Result<Lineage, TyrosineError> {
            let current = self.config_at(n)?;
            let mut config = current.clone();
            config.trim_history = self.core.config.trim_history;
            change(&mut config);
            current.validate_fork(&config)?;
            self.core.fork_from(id.as_ref(), n, config)
        }
    };
}

impl Lineage {
    read_methods!();

    /// The number of evaluated generations, which is also the current generation's
    /// number.
    pub fn num_evaluated(&self) -> u64 {
        self.current.number()
    }

    /// For `read_methods`: what `LineageHistory` has to read from disk.
    fn count_evaluated(&self) -> Result<u64, TyrosineError> {
        Ok(self.num_evaluated())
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
    /// The networks are activated on several threads. The result does not depend on how
    /// many: every row is computed on its own and written to its own place, and all checks
    /// happen before any work starts.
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
        outputs
            .par_chunks_mut(num_outputs)
            .enumerate()
            .with_min_len(16)
            .for_each(|(row, out)| current[row].activate_into(input(row), out));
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
        // The generation is saved. If trimming an old one fails, that one just stays larger.
        let _ = self.core.trim_after(population.generation());
        self.current = Generation::current(next);
        Ok(summary)
    }

    /// Score every network of the current generation with `score`, then
    /// [`evolve`](Lineage::evolve) with the scores: the easy way to run a generation
    /// when each network can be scored on its own.
    ///
    /// `score` is called once per network, in position order on this thread, and returns
    /// its fitness. The result is the same as computing the fitness yourself and calling
    /// `evolve`. To score on several threads, use [`Lineage::evolve_with_parallel`].
    ///
    /// ```
    /// use tyrosine::{LineageConfig, Project};
    ///
    /// const XOR: [([f64; 2], f64); 4] =
    ///     [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)];
    ///
    /// let project = Project::temporary().unwrap();
    /// let mut lineage = project.create_lineage("walker", LineageConfig::new(2, 1).seed(1)).unwrap();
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
    /// assert_eq!(lineage.num_evaluated(), 10);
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

    /// Like [`Lineage::evolve_with`], but `score` runs on several threads at once, in no
    /// particular order.
    ///
    /// `score` cannot change variables outside itself (it is `Fn + Sync`). As long as the
    /// fitness depends only on the network, the result is identical to `evolve_with`.
    /// Worth it when scoring takes a while, such as a simulation; for quick scoring of a
    /// small population, `evolve_with` is faster.
    ///
    /// ```
    /// use tyrosine::{LineageConfig, Project};
    ///
    /// let project = Project::temporary().unwrap();
    /// let mut lineage = project.create_lineage("walker", LineageConfig::new(2, 1)).unwrap();
    /// lineage
    ///     .evolve_with_parallel(|network| network.activate(&[1.0, 0.0])[0])
    ///     .unwrap();
    /// ```
    pub fn evolve_with_parallel(
        &mut self,
        score: impl Fn(&Network) -> f64 + Sync,
    ) -> Result<GenerationSummary, TyrosineError> {
        let current = &self.current;
        // Collecting keeps position order, whatever order the threads finish in.
        let fitness: Vec<f64> = (0..current.len())
            .into_par_iter()
            .map(|position| score(&current[position]))
            .collect();
        self.evolve(&fitness)
    }

    /// Create a lineage: claim an ID, take the lock, write `lineage.msgpack`.
    pub(crate) fn create_in(
        storage: Arc<dyn Storage>,
        id: &str,
        config: LineageConfig,
        temp: Option<Arc<TempDir>>,
    ) -> Result<Lineage, TyrosineError> {
        let population = new_population(&config, &[])?; // checks everything first
        let lock = claim(storage.as_ref(), id)?;
        let core = Core {
            storage,
            id: id.to_owned(),
            config,
            earlier_configs: Vec::new(),
            forked_from: None,
            created_at: now(),
            founders: Vec::new(),
            recomputed: Mutex::default(),
            temp,
        };
        core.write_lineage_file()?;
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
        Core::open(storage.clone(), id, temp.clone())?;
        let lock = lock_lineage(storage.as_ref(), id)?;
        // Read it again now that nobody can delete it: meanwhile it may have been
        // deleted, and its ID used by a new lineage.
        let core = Core::open(storage, id, temp)?;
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

    /// For `read_methods`.
    fn count_evaluated(&self) -> Result<u64, TyrosineError> {
        self.num_evaluated()
    }

    pub(crate) fn open_in(
        storage: Arc<dyn Storage>,
        id: &str,
        temp: Option<Arc<TempDir>>,
    ) -> Result<LineageHistory, TyrosineError> {
        Ok(LineageHistory {
            core: Core::open(storage, id, temp)?,
        })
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
    drop(lock); // on Windows, an open file cannot be deleted
    // The lineage is gone. If this fails, only a folder nobody looks at is left.
    let _ = storage.remove_dir_all(&format!("lineages/{id}"));
    Ok(())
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
            config: file.config,
            earlier_configs: file.earlier_configs,
            forked_from: file.forked_from.map(|f| ForkOrigin {
                lineage: f.lineage,
                generation: f.generation,
            }),
            created_at: file.created_at,
            founders: file.founders,
            id: id.to_owned(),
            storage,
            recomputed: Mutex::default(),
            temp,
        })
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

    /// The configuration the offspring of a generation are made with.
    fn config_at(&self, generation: u64) -> &LineageConfig {
        self.config_before(generation + 1)
    }

    /// The configuration a generation was made with, which its size and the shape of its
    /// networks follow from.
    fn config_before(&self, generation: u64) -> &LineageConfig {
        self.earlier_configs
            .iter()
            .find(|e| generation <= e.before)
            .map_or(&self.config, |e| &e.config)
    }

    /// The newest evaluated generation, if there is any.
    fn newest_generation(&self) -> Result<Option<u64>, TyrosineError> {
        let dir = format!("{}/generations", self.dir());
        Ok(self
            .storage
            .list(&dir)
            .map_err(|e| io_error(&dir, e))?
            .iter()
            .filter_map(|n| persist::parse_generation_file_name(n))
            .max())
    }

    /// Read a file of an evaluated generation, or only the parts of it that `T` has.
    fn read_generation<T: serde::de::DeserializeOwned>(&self, n: u64) -> Result<T, TyrosineError> {
        let path = self.generation_path(n);
        read_file(self.storage.as_ref(), &path, persist::KIND_GENERATION)?
            .ok_or_else(|| self.generation_not_found(n))
    }

    /// Read a whole file of an evaluated generation, full or trimmed.
    fn read_stored(&self, n: u64) -> Result<StoredGeneration, TyrosineError> {
        let bytes = self.generation_bytes(n)?;
        persist::decode_generation(&bytes)
            .map_err(|e| decode_error(&self.generation_path(n), persist::KIND_GENERATION, e))
    }

    fn generation_bytes(&self, n: u64) -> Result<Vec<u8>, TyrosineError> {
        let path = self.generation_path(n);
        self.storage
            .read(&path)
            .map_err(|e| io_error(&path, e))?
            .ok_or_else(|| self.generation_not_found(n))
    }

    fn corrupt_generation(&self, n: u64, message: impl Into<String>) -> TyrosineError {
        TyrosineError::Corrupt {
            path: self.generation_path(n),
            message: message.into(),
        }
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
        let (mut population, fitness) = self.load(n)?;
        let corrupt = |message| TyrosineError::Corrupt {
            path: self.generation_path(n),
            message,
        };
        population.grow().map_err(corrupt)?;
        population
            .evolved(&fitness)
            .map_err(|e| corrupt(e.to_string()))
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
        let (mut population, fitness) = match self.read_stored(generation)? {
            StoredGeneration::Full(file) => (self.restore(generation, &file.state)?, file.fitness),
            StoredGeneration::Trimmed(file) => {
                (self.recompute(generation, file.checksum)?, file.fitness)
            }
        };
        population.change_config(self.config_at(generation).clone());
        population
            .validate_fitness(&fitness)
            .map_err(|e| self.corrupt_generation(generation, e.to_string()))?;
        Ok((population, fitness))
    }

    /// The population in the file of a generation, as it was evaluated.
    fn restore(
        &self,
        generation: u64,
        state: &body::PopulationState,
    ) -> Result<Population, TyrosineError> {
        if state.generation != generation {
            return Err(self
                .corrupt_generation(generation, "generation number does not match the file name"));
        }
        Population::from_state(self.config_before(generation).clone(), state)
            .map_err(|e| self.corrupt_generation(generation, e))
    }

    fn lock_recomputed(&self) -> MutexGuard<'_, Option<Population>> {
        self.recomputed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The population of a trimmed generation, as it was evaluated: evolved again, with the
    /// saved fitness values, from the last full generation before it.
    fn recompute(&self, generation: u64, checksum: u32) -> Result<Population, TyrosineError> {
        let mut recomputed = self.lock_recomputed();
        let known = |g| recomputed.as_ref().filter(|p| p.generation() == g).cloned();
        if let Some(population) = known(generation) {
            return Ok(population);
        }
        // Go back to where to start, collecting the fitness of the generations on the way.
        let mut steps = Vec::new();
        let mut population = loop {
            let g = (generation - steps.len() as u64)
                .checked_sub(1)
                .ok_or_else(|| {
                    self.corrupt_generation(generation, "no generation before it is kept in full")
                })?;
            let (start, fitness) = match self.read_stored(g)? {
                StoredGeneration::Full(file) => (Some(self.restore(g, &file.state)?), file.fitness),
                StoredGeneration::Trimmed(file) => (known(g), file.fitness),
            };
            steps.push(fitness);
            if let Some(start) = start {
                break start;
            }
        };
        while let Some(fitness) = steps.pop() {
            let g = population.generation();
            population.change_config(self.config_at(g).clone());
            population
                .grow()
                .map_err(|e| self.corrupt_generation(g, e))?;
            population = population
                .evolved(&fitness)
                .map_err(|e| self.corrupt_generation(g, e.to_string()))?;
        }
        if persist::checksum(&population.to_state()) != checksum {
            return Err(self.corrupt_generation(
                generation,
                "computing this trimmed generation again gives other networks than it had: a \
                 file is damaged, or it was made by a version of Tyrosine that evolves \
                 differently",
            ));
        }
        *recomputed = Some(population.clone());
        Ok(population)
    }

    /// The file of a generation without its genomes, or `None` if it is trimmed already.
    fn trimmed_bytes(&self, n: u64) -> Result<Option<Vec<u8>>, TyrosineError> {
        Ok(match self.read_stored(n)? {
            StoredGeneration::Full(file) => Some(persist::encode_trimmed_generation(&file.into())),
            StoredGeneration::Trimmed(_) => None,
        })
    }

    /// The file of a generation with its genomes, computed again if it is trimmed.
    fn full_bytes(&self, n: u64) -> Result<Vec<u8>, TyrosineError> {
        match self.read_stored(n)? {
            StoredGeneration::Full(_) => self.generation_bytes(n),
            StoredGeneration::Trimmed(file) => {
                Ok(persist::encode_generation(&body::GenerationFile {
                    state: self.recompute(n, file.checksum)?.to_state(),
                    fitness: file.fitness,
                    summary: file.summary,
                }))
            }
        }
    }

    /// Trim the generation that is no longer one of the newest once `newest` is saved, if the
    /// lineage is to be trimmed.
    fn trim_after(&self, newest: u64) -> Result<(), TyrosineError> {
        let Some(n) = newest.checked_sub(KEPT_NEWEST) else {
            return Ok(());
        };
        if self.config.trim_history
            && !is_kept(n, newest)
            && let Some(bytes) = self.trimmed_bytes(n)?
        {
            let path = self.generation_path(n);
            self.storage
                .write_atomic(&path, &bytes)
                .map_err(|e| io_error(&path, e))?;
        }
        Ok(())
    }

    fn generation(&self, n: u64) -> Result<Generation, TyrosineError> {
        let (population, fitness) = self.load(n)?;
        Generation::evaluated(population, fitness).map_err(|e| TyrosineError::Corrupt {
            path: self.generation_path(n),
            message: e.to_string(),
        })
    }

    /// The summary of this lineage with `num_evaluated` generations.
    fn summary(&self, num_evaluated: u64) -> Result<LineageSummary, TyrosineError> {
        let (best_fitness, best_species) = match num_evaluated {
            0 => (None, None),
            n => {
                let file: body::GenerationSummaryOnly = self.read_generation(n - 1)?;
                (
                    Some(file.summary.best_fitness),
                    Some(file.summary.best_species),
                )
            }
        };
        Ok(LineageSummary {
            created_at: self.created_at,
            founders: self.founders.iter().map(Founder::from).collect(),
            id: self.id.clone(),
            config: self.config.clone(),
            earlier_configs: self.earlier_configs.clone(),
            num_evaluated,
            forked_from: self.forked_from.clone(),
            best_fitness,
            best_species,
        })
    }

    fn ids_reader(&self) -> impl FnMut(u64) -> Result<GenerationIds, TyrosineError> + '_ {
        |g| {
            let file: body::GenerationIds = self.read_generation(g)?;
            let mut individuals = Vec::with_capacity(file.state.individuals.len());
            for i in file.state.individuals {
                let parents = match i.parents[..] {
                    [] => Parents::None,
                    [a] => Parents::One(a),
                    [a, b] => Parents::Two(a, b),
                    _ => {
                        return Err(TyrosineError::Corrupt {
                            path: self.generation_path(g),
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

    /// Fork after generation `n`, which must exist, and evolve it with `config`.
    fn fork_from(&self, id: &str, n: u64, config: LineageConfig) -> Result<Lineage, TyrosineError> {
        // In full, so that opening the fork does not have to compute it every time.
        let newest = self.full_bytes(n)?;
        let mut earlier_configs = self.earlier_configs.clone();
        earlier_configs.retain(|e| e.before < n);
        let mut made_with = self.config_before(n).clone();
        // Trimming is about the files of the whole lineage, not about some generations.
        made_with.trim_history = config.trim_history;
        if made_with != config {
            earlier_configs.push(EarlierConfig {
                config: made_with,
                before: n,
            });
        }
        let mut core = Core {
            storage: self.storage.clone(),
            id: self.id.clone(), // for now
            config,
            earlier_configs,
            forked_from: Some(ForkOrigin {
                lineage: self.id.clone(),
                generation: n,
            }),
            created_at: now(),
            founders: self.founders.clone(),
            recomputed: Mutex::new(self.lock_recomputed().clone()),
            temp: self.temp.clone(),
        };
        // Compute the fork's current generation first, from the files of the source: if they
        // are damaged, nothing is written.
        let population = core.population_after(Some(n))?;

        let lock = claim(self.storage.as_ref(), id)?;
        core.id = id.to_owned();
        let write = |g, bytes: &[u8]| {
            let path = core.generation_path(g);
            self.storage
                .write_atomic(&path, bytes)
                .map_err(|e| io_error(&path, e))
        };
        for g in 0..n {
            let trimmed = if core.config.trim_history && !is_kept(g, n) {
                self.trimmed_bytes(g)?
            } else {
                None
            };
            let bytes = trimmed.map_or_else(|| self.generation_bytes(g), Ok)?;
            write(g, &bytes)?;
        }
        write(n, &newest)?;
        core.write_lineage_file()?; // the commit
        Ok(Lineage {
            _lock: lock,
            current: Generation::current(population),
            core,
        })
    }

    fn write_lineage_file(&self) -> Result<(), TyrosineError> {
        let file = body::LineageFile {
            lineage_id: self.id.clone(),
            config: self.config.clone(),
            earlier_configs: self.earlier_configs.clone(),
            forked_from: self.forked_from.as_ref().map(|f| body::ForkRecord {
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
        let record = body::GenerationFile {
            fitness: fitness.to_vec(),
            summary: body::Summary {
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
            .write_atomic(&path, &persist::encode_generation(&record))
            .map_err(|e| io_error(&path, e))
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

/// Whether there is a lineage with this ID, readable or not.
pub(crate) fn lineage_exists(storage: &dyn Storage, id: &str) -> Result<bool, TyrosineError> {
    let path = format!("lineages/{id}/lineage.msgpack");
    let file = is_plain_name(id).then(|| storage.read(&path));
    let file = file.transpose().map_err(|e| io_error(&path, e))?;
    Ok(file.flatten().is_some())
}

/// Lock the folder of a new lineage with this ID, and make sure that nothing is in it.
///
/// (Only a program that is deleting a lineage with the same ID at this very moment could still
/// remove files of the new one.)
fn claim(storage: &dyn Storage, id: &str) -> Result<LockGuard, TyrosineError> {
    let must_be_free = || {
        if lineage_exists(storage, id)? {
            return Err(TyrosineError::LineageExists { id: id.to_owned() });
        }
        Ok(())
    };
    if !is_plain_name(id) {
        return Err(TyrosineError::InvalidLineageId { id: id.to_owned() });
    }
    must_be_free()?;
    let lock = lock_lineage(storage, id)?;
    must_be_free()?; // someone else may have created it before we had the lock
    // A crash while forking or deleting leaves generations without a `lineage.msgpack`.
    let generations = format!("lineages/{id}/generations");
    storage
        .remove_dir_all(&generations)
        .map_err(|e| io_error(&generations, e))?;
    Ok(lock)
}

/// Generation 0: made from the founders if there are any, otherwise random.
fn new_population(
    config: &LineageConfig,
    founders: &[body::FounderRecord],
) -> Result<Population, TyrosineError> {
    if founders.is_empty() {
        return Population::new(config.clone());
    }
    config.validate()?; // before the counts are narrowed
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
    Population::founded(config.clone(), &genomes)
}

/// Read and decode one file; `None` if it does not exist.
fn read_file<T: serde::de::DeserializeOwned>(
    storage: &dyn Storage,
    path: &str,
    kind: &str,
) -> Result<Option<T>, TyrosineError> {
    let Some(bytes) = storage.read(path).map_err(|e| io_error(path, e))? else {
        return Ok(None);
    };
    persist::decode(kind, &bytes)
        .map(Some)
        .map_err(|e| decode_error(path, kind, e))
}

fn decode_error(path: &str, kind: &str, e: DecodeError) -> TyrosineError {
    let path = path.to_owned();
    match e {
        DecodeError::UnsupportedVersion(found) => TyrosineError::UnsupportedFormat {
            path,
            found,
            supported: persist::format_version(kind),
        },
        DecodeError::Corrupt(message) => TyrosineError::Corrupt { path, message },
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
fn read_lineage_file(storage: &dyn Storage, id: &str) -> Result<body::LineageFile, TyrosineError> {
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
        LineageConfig::new(2, 1).population_size(40).seed(99)
    }

    /// Fitness depends only on the networks, so a replayed generation gets the same values.
    fn fitness(generation: &Generation) -> Vec<f64> {
        generation
            .networks()
            .map(|n| {
                let mut inputs = vec![1.0, -0.5];
                inputs.resize(n.num_inputs(), 0.7); // if a fork added some
                n.activate(&inputs)[0] * 8.0 - 3.0
            })
            .collect()
    }

    /// The population after `generations` evolutions, without any persistence.
    fn reference(generations: u64) -> Vec<u8> {
        let mut generation = Generation::current(Population::new(config()).unwrap());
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
        let mut lineage = project(&storage)
            .create_lineage("000001", config())
            .unwrap();
        while lineage.num_evaluated() < generations {
            step(&mut lineage).unwrap();
        }
        storage
    }

    #[test]
    fn reopening_continues_exactly_where_it_left_off() {
        let storage = Arc::new(MemStorage::new());
        let mut lineage = project(&storage)
            .create_lineage("000001", config())
            .unwrap();
        assert_eq!(lineage.id(), "000001");
        assert_eq!(state(&lineage), reference(0));
        for _ in 0..4 {
            step(&mut lineage).unwrap();
        }
        let before = state(&lineage);
        drop(lineage);
        let mut lineage = project(&storage).lineage("000001").unwrap();
        assert_eq!(lineage.num_evaluated(), 4);
        assert_eq!(state(&lineage), before);
        assert_eq!(before, reference(4));
        step(&mut lineage).unwrap();
        assert_eq!(state(&lineage), reference(5));
        // Nothing but the lineage file and the generations is stored.
        let mut files = storage.list("lineages/000001").unwrap();
        files.retain(|f| f != "lineage.lock");
        assert_eq!(files, ["generations", "lineage.msgpack"]);
        // A second lineage gets the next ID.
        let second = project(&storage)
            .create_lineage("000002", config())
            .unwrap();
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
        let saved = lineage
            .core
            .read_generation::<body::GenerationSummaryOnly>(0)
            .unwrap()
            .summary;
        assert_eq!(saved.best_species, summary.best_species);
        assert_eq!(saved.best_position, summary.best_position as u64);
        assert_eq!(
            lineage.summary().unwrap().best_fitness,
            Some(summary.best_fitness)
        );
        // evolve_with gives the same as evolve.
        let mut other = project(&storage)
            .create_lineage("000002", config())
            .unwrap();
        let with = other
            .evolve_with(|n| n.activate(&[1.0, -0.5])[0] * 8.0 - 3.0)
            .unwrap();
        assert_eq!(with, summary);
    }

    #[test]
    fn species_statistics_explain_the_next_generation() {
        // Without interspecies mating, every child's parents are in one species.
        let mut c = config();
        c.interspecies_mating_rate = 0.0;
        let storage = Arc::new(MemStorage::new());
        let mut lineage = project(&storage).create_lineage("000001", c).unwrap();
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

        let mut fork = source.fork_from("000002", 1).unwrap();
        assert_eq!(fork.id(), "000002");
        assert_eq!(
            fork.forked_from(),
            Some(&ForkOrigin {
                lineage: "000001".into(),
                generation: 1
            })
        );
        // Generations 0 and 1 are history, 2 is current.
        assert_eq!(fork.num_evaluated(), 2);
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
        let mut branch = source.fork_from("000003", 1).unwrap();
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
    fn a_fork_can_change_settings() {
        let storage = evolved_lineage(5);
        let source = project(&storage).inspect_lineage("000001").unwrap();
        let old = source.config().clone();
        let offspring = |l: &LineageHistory, g: u64| -> Vec<_> {
            let info = l.generation(g).unwrap().info();
            info.species.iter().map(|s| s.offspring).collect()
        };

        // The new settings count from the offspring of generation 2, also after reopening.
        let mut fork = source
            .fork_from_with("000002", 2, |c| {
                c.set_target_species(Some(3));
                c.set_species_compatibility_threshold(1.0);
            })
            .unwrap();
        let new = fork.config().clone();
        assert_eq!((new.target_species, old.target_species), (Some(3), None));
        assert_ne!(state(&fork), reference(3));
        let before = state(&fork);
        drop(fork);
        fork = project(&storage).lineage("000002").unwrap();
        assert_eq!(state(&fork), before);
        step(&mut fork).unwrap();
        step(&mut fork).unwrap();
        let earlier = fork.summary().unwrap().earlier_configs;
        assert_eq!(earlier.len(), 1);
        assert_eq!((&earlier[0].config, earlier[0].before), (&old, 2));
        for (g, config) in [(0, &old), (1, &old), (2, &new), (4, &new)] {
            assert_eq!(fork.config_at(g).unwrap(), config);
        }
        assert!(fork.config_at(5).is_err());

        // Forks of the fork have the settings of the generation they start from.
        let history = project(&storage).inspect_lineage("000002").unwrap();
        assert_eq!(offspring(&history, 1), offspring(&source, 1));
        assert_eq!(
            state(&history.fork_from("000003", 1).unwrap()),
            reference(2)
        );
        assert_eq!(state(&history.fork_from("000004", 2).unwrap()), before);
        assert_eq!(
            state(&history.fork_from("000005", 4).unwrap()),
            state(&fork)
        );

        // A moved threshold continues, unless its setting changes.
        let moved = history
            .fork_from_with("000006", 3, |c| c.set_add_node_rate(0.5))
            .unwrap();
        assert_eq!(moved.summary().unwrap().earlier_configs.len(), 2);
        let restarted = history
            .fork_from_with("000007", 3, |c| c.set_species_compatibility_threshold(50.0))
            .unwrap();
        assert_eq!(restarted.current().info().species.len(), 1);

        // Changing back where they changed leaves no trace.
        let back = history
            .fork_from_with("000008", 2, |c| *c = old.clone())
            .unwrap();
        assert_eq!(state(&back), reference(3));
        assert!(back.summary().unwrap().earlier_configs.is_empty());
    }

    #[test]
    fn a_fork_can_grow_or_shrink() {
        let storage = Arc::new(MemStorage::new());
        let growing = config().add_node_rate(0.5).add_connection_rate(0.5);
        let mut source = project(&storage).create_lineage("000001", growing).unwrap();
        for _ in 0..6 {
            step(&mut source).unwrap();
        }
        let inputs = [0.3, -0.8];
        for (size, more_inputs, more_outputs) in [(90, 0, 0), (7, 2, 0), (40, 0, 3), (55, 3, 2)] {
            // Without mutation, so that the children's outputs can be compared.
            let mut fork = source
                .fork_from_with(format!("size-{size}"), 5, |c| {
                    c.set_population_size(size);
                    c.set_num_inputs(2 + more_inputs);
                    c.set_num_outputs(1 + more_outputs);
                    c.set_mutate_only_rate(1.0);
                    c.set_weight_mutation_rate(0.0);
                    c.set_add_node_rate(0.0);
                    c.set_add_connection_rate(0.0);
                })
                .unwrap();
            assert_eq!(fork.current().len(), size);
            let parents = source.generation(5).unwrap();
            let mut more = inputs.to_vec();
            more.resize(2 + more_inputs, 9.0);
            let find = |id| parents.individuals().find(|i| i.id() == id);
            for child in fork.current().individuals() {
                // An elite is its own parent here.
                let parent = find(child.id()).or_else(|| match child.parents() {
                    Parents::One(id) => find(id),
                    _ => None,
                });
                let mut expected = parent.unwrap().network().activate(&inputs);
                expected.resize(1 + more_outputs, 0.0);
                assert_eq!(child.network().activate(&more), expected);
            }

            // Generation 5 and before are as they were; its offspring fill the new size.
            let old = fork.generation(5).unwrap();
            assert_eq!((old.len(), old[0].num_inputs()), (40, 2));
            let offspring = old
                .info()
                .species
                .iter()
                .map(|s| s.offspring.unwrap())
                .sum::<u32>();
            assert_eq!(offspring as usize, size);

            // It evolves on, connects the new nodes, and can be reopened and forked.
            let id = fork.id().clone();
            step(&mut fork).unwrap();
            let mut fork = fork
                .fork_from_with(format!("again-{size}"), 6, |c| {
                    c.set_add_connection_rate(1.0);
                    c.set_add_node_rate(0.5);
                })
                .unwrap();
            for _ in 0..20 {
                step(&mut fork).unwrap();
            }
            if more_inputs > 0 {
                let uses_new = |i: &crate::Individual| {
                    i.genome()
                        .connections
                        .iter()
                        .any(|c| (3..=2 + more_inputs as u32).contains(&c.source))
                };
                assert!(fork.current().individuals().any(|i| uses_new(&i)));
            }
            let (before, last) = (state(&fork), fork.id().clone());
            drop(fork);
            assert_eq!(state(&project(&storage).lineage(&last).unwrap()), before);
            // From before the change, a fork has the old size and shape again.
            let back = project(&storage)
                .inspect_lineage(&id)
                .unwrap()
                .fork_from(format!("back-{size}"), 4)
                .unwrap();
            assert_eq!(
                state(&back),
                state(&source.fork_from(format!("same-{size}"), 4).unwrap())
            );
        }
    }

    #[test]
    fn settings_a_fork_refuses() {
        let storage = evolved_lineage(2);
        let source = project(&storage).inspect_lineage("000001").unwrap();
        let changes: [fn(&mut LineageConfig); 6] = [
            |c| c.num_inputs -= 1,
            |c| c.num_outputs -= 1,
            |c| c.population_size = 0,
            |c| c.seed += 1,
            |c| c.initial_connectivity = crate::InitialConnectivity::None,
            |c| c.survival_rate = 2.0,
        ];
        for change in changes {
            assert!(matches!(
                source.fork_from_with("000001", 1, change),
                Err(TyrosineError::InvalidConfig(_))
            ));
        }
        assert_eq!(project(&storage).lineages().unwrap().len(), 1);
    }

    #[test]
    fn fork_errors() {
        let storage = evolved_lineage(2);
        let source = project(&storage).lineage("000001").unwrap();
        // Generation 2 is current, not evaluated, so it cannot be forked yet.
        assert!(matches!(
            source.fork_from("000001", 2),
            Err(TyrosineError::GenerationNotFound { generation: 2, .. })
        ));
        // Forking an open lineage is fine: the source is only read.
        let fork = source.fork_from("000002", 0).unwrap();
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
            .create_lineage("000001", config())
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
        assert_eq!(lineage.num_evaluated(), 1);
        assert_eq!(lineage.core.newest_generation().unwrap(), Some(0));
    }

    #[test]
    fn crash_during_fork_leaves_no_visible_lineage() {
        for budget in 0.. {
            let storage = evolved_lineage(3);
            storage.crash_after(budget);
            let result = project(&storage)
                .inspect_lineage("000001")
                .unwrap()
                .fork_from("000002", 1);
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
                    let new = p.create_lineage("000001", config()).unwrap();
                    assert_eq!(state(&new), reference(0));
                    assert_eq!(new.num_evaluated(), 0);
                }
                Err(e) => panic!("crash after {budget} operations: {e}"),
            }
            if !crashed {
                break;
            }
        }
    }

    #[test]
    fn crash_during_fork_leaves_the_id_usable() {
        for budget in 0.. {
            let storage = evolved_lineage(3);
            storage.crash_after(budget);
            let _ = project(&storage)
                .inspect_lineage("000001")
                .unwrap()
                .fork_from("fork", 2);
            let crashed = storage.crashed();
            let p = project(&Arc::new(storage.restarted()));
            if !p.lineage_exists("fork") {
                // The generations that were copied already are not taken for its own.
                let new = p.create_lineage("fork", config()).unwrap();
                assert_eq!(new.num_evaluated(), 0);
                assert_eq!(state(&new), reference(0));
            }
            if !crashed {
                break;
            }
        }
    }

    #[test]
    fn ids_are_chosen_and_unique() {
        let storage = Arc::new(MemStorage::new());
        let p = project(&storage);
        for id in ["", "a/b", "..", "a b", &"x".repeat(65)] {
            assert!(!p.lineage_exists(id));
            assert!(
                matches!(
                    p.create_lineage(id, config()),
                    Err(TyrosineError::InvalidLineageId { .. })
                ),
                "{id:?}"
            );
        }
        assert!(
            p.create_lineage("bad", config().population_size(0))
                .is_err()
        );
        assert!(storage.list("lineages").unwrap().is_empty());

        assert!(!p.lineage_exists("walker"));
        let mut walker = p.create_lineage("walker", config()).unwrap();
        assert!(p.lineage_exists("walker"));
        assert_eq!(walker.id(), "walker");
        step(&mut walker).unwrap();
        let before = state(&walker);
        // Whether it is open or not, a new one never replaces it.
        let exists = |r: Result<Lineage, TyrosineError>| {
            assert!(matches!(r, Err(TyrosineError::LineageExists { .. })));
        };
        exists(p.create_lineage("walker", config()));
        exists(walker.fork_from("walker", 0));
        drop(walker);
        exists(p.create_lineage("walker", config()));
        let walker = p.lineage("walker").unwrap();
        assert_eq!(state(&walker), before);
        let fork = walker.fork_from("walker-b", 0).unwrap();
        assert_eq!(fork.id(), "walker-b");
        assert_eq!(fork.forked_from().unwrap().lineage, "walker");
        assert_eq!(state(&fork), before);

        // A damaged one is there too.
        drop(walker);
        storage
            .write_atomic("lineages/walker/lineage.msgpack", b"garbage")
            .unwrap();
        assert!(p.lineage_exists("walker"));
        exists(p.create_lineage("walker", config()));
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
        let mut lineage = p.create_lineage("000001", config()).unwrap();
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
                None => project(storage).create_lineage("000001", config())?,
            };
            while lineage.num_evaluated() < TARGET {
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
        // The folder, `lineage.msgpack`, and one file for each generation: no other writes.
        assert_eq!(crash_points, 2 + TARGET);
    }

    #[test]
    fn works_on_a_real_directory() {
        let project = Project::temporary().unwrap();
        let mut lineage = project.create_lineage("000001", config()).unwrap();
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
        let full: body::GenerationFile = persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
        let summary: body::GenerationSummaryOnly =
            persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
        assert_eq!(summary.summary, full.summary);
        let ids: body::GenerationIds = persist::decode(persist::KIND_GENERATION, &bytes).unwrap();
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
        let mut lineage = project.create_lineage("000001", config()).unwrap();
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

    // --- Trimming ---

    /// The generations of a lineage that are trimmed.
    fn trimmed(storage: &MemStorage, id: &str) -> Vec<u64> {
        let names = storage.list(&format!("lineages/{id}/generations")).unwrap();
        let read = |name: &String| {
            let path = format!("lineages/{id}/generations/{name}");
            storage.read(&path).unwrap().unwrap()
        };
        names
            .iter()
            .filter(|name| {
                matches!(
                    persist::decode_generation(&read(name)).unwrap(),
                    StoredGeneration::Trimmed(_)
                )
            })
            .map(|name| persist::parse_generation_file_name(name).unwrap())
            .collect()
    }

    /// The same generation in both: its networks, fitness, species and summary.
    fn assert_same_generation(a: &LineageHistory, b: &LineageHistory, n: u64) {
        let (a, b) = (a.generation(n).unwrap(), b.generation(n).unwrap());
        assert_eq!(a.population().state_bytes(), b.population().state_bytes());
        assert_eq!(a.info(), b.info(), "generation {n}");
    }

    #[test]
    fn which_generations_are_kept() {
        let kept = |newest| -> Vec<u64> { (0..=newest).filter(|&n| is_kept(n, newest)).collect() };
        assert_eq!(kept(9), Vec::from_iter(0..10));
        assert_eq!(kept(25), Vec::from_iter((0..=10).chain(16..=25)));
        let long: Vec<u64> = (0..10)
            .chain((10..100).step_by(10))
            .chain((100..1000).step_by(100))
            .chain((1000..=3000).step_by(1000))
            .chain(3446..=3455)
            .collect();
        assert_eq!(kept(3455), long);
        // From 1000 on, every 1000th.
        let later: Vec<u64> = (1000..=23_000)
            .step_by(1000)
            .chain(23_446..=23_455)
            .collect();
        assert_eq!(kept(23_455)[28..], later);
        assert!(is_kept(u64::MAX, u64::MAX));
    }

    #[test]
    fn a_trimmed_lineage_is_the_same_as_a_full_one() {
        const GENERATIONS: u64 = 125;
        for settings in [config(), config().target_species(Some(6))] {
            let storage = Arc::new(MemStorage::new());
            for (id, trim) in [("full", false), ("trimmed", true)] {
                let mut lineage = project(&storage)
                    .create_lineage(id, settings.clone().trim_history(trim))
                    .unwrap();
                for g in 0..GENERATIONS {
                    if g % 40 == 7 {
                        drop(lineage);
                        lineage = project(&storage).lineage(id).unwrap();
                    }
                    step(&mut lineage).unwrap();
                }
            }
            let expected: Vec<u64> = (0..GENERATIONS)
                .filter(|&n| !is_kept(n, GENERATIONS - 1))
                .collect();
            assert_eq!(trimmed(&storage, "trimmed"), expected);
            assert_eq!(trimmed(&storage, "full"), []);

            let open = |id| project(&storage).inspect_lineage(id).unwrap();
            let (full, small) = (open("full"), open("trimmed"));
            for n in (0..GENERATIONS).chain([115, 57, 57, 58, 56, 99, 11]) {
                assert_same_generation(&full, &small, n);
            }
            assert_same_generation(&full, &open("trimmed"), 119); // with nothing computed yet
            let last = full.latest().unwrap().unwrap().best().unwrap().id();
            assert_eq!(full.ancestry(last).unwrap(), small.ancestry(last).unwrap());
            assert_eq!(full.descendants(3).unwrap(), small.descendants(3).unwrap());
            assert_eq!(
                state(&project(&storage).lineage("full").unwrap()),
                state(&project(&storage).lineage("trimmed").unwrap())
            );
            let read = |id: &str| {
                let name = persist::generation_file_name(57);
                let path = format!("lineages/{id}/generations/{name}");
                storage.read(&path).unwrap().unwrap()
            };
            assert!(read("trimmed").len() * 5 < read("full").len());
        }
    }

    #[test]
    fn forks_of_and_to_trimmed_lineages() {
        let storage = Arc::new(MemStorage::new());
        let mut full = project(&storage)
            .create_lineage("full", config().trim_history(false))
            .unwrap();
        for _ in 0..60 {
            step(&mut full).unwrap();
        }
        // Forking is a way to trim a lineage that was not.
        let small = full
            .fork_from_with("small", 57, |c| c.set_trim_history(true))
            .unwrap();
        let expected = |newest| Vec::from_iter((0..=newest).filter(|&n| !is_kept(n, newest)));
        assert_eq!(trimmed(&storage, "small"), expected(57));
        assert!(small.summary().unwrap().earlier_configs.is_empty());
        assert_eq!(state(&small), reference(58));

        // From a trimmed generation. That one is full in the fork.
        let mut fork = small.fork_from("fork", 35).unwrap();
        assert_eq!(state(&fork), reference(36));
        let mut without_newest = expected(57);
        without_newest.retain(|&n| n < 35);
        assert_eq!(trimmed(&storage, "fork"), without_newest);
        for _ in 36..60 {
            step(&mut fork).unwrap();
        }
        assert_eq!(state(&fork), reference(60));
        assert_eq!(trimmed(&storage, "fork"), expected(59));

        // Computing generations again across a change of the settings, size and shape.
        let change = |c: &mut LineageConfig| {
            c.set_population_size(55);
            c.set_num_inputs(4);
            c.set_num_outputs(2);
            c.set_target_species(Some(5));
            c.set_add_connection_rate(0.5);
        };
        for (source, id, trim) in [(&full, "changed", false), (&small, "changed-small", true)] {
            let mut fork = source
                .fork_from_with(id, 33, |c| {
                    change(c);
                    c.set_trim_history(trim);
                })
                .unwrap();
            for _ in 0..27 {
                step(&mut fork).unwrap();
            }
        }
        assert_eq!(trimmed(&storage, "changed-small"), expected(60));
        let open = |id| project(&storage).inspect_lineage(id).unwrap();
        for n in (0..61).rev() {
            assert_same_generation(&open("changed"), &open("changed-small"), n);
        }
    }

    #[test]
    fn a_crash_while_trimming_loses_nothing() {
        const TARGET: u64 = 25; // generations 11 to 14 are trimmed
        let evolve = |storage: &Arc<MemStorage>| -> Result<(), TyrosineError> {
            let mut lineage = project(storage).lineage("walker")?;
            while lineage.num_evaluated() < TARGET {
                step(&mut lineage)?;
            }
            Ok(())
        };
        let start = Arc::new(MemStorage::new());
        let mut lineage = project(&start)
            .create_lineage("walker", config().trim_history(true))
            .unwrap();
        while lineage.num_evaluated() < 20 {
            step(&mut lineage).unwrap();
        }
        drop(lineage);
        let full = evolved_lineage(TARGET);
        let full = project(&full).inspect_lineage("000001").unwrap();
        for budget in 0.. {
            let storage = Arc::new(start.restarted());
            storage.crash_after(budget);
            let _ = evolve(&storage); // an error while trimming is not reported
            let crashed = storage.crashed();
            let after = Arc::new(storage.restarted());
            evolve(&after).unwrap();
            let history = project(&after).inspect_lineage("walker").unwrap();
            for n in 0..TARGET {
                assert_same_generation(&full, &history, n);
            }
            // At most the one that was being trimmed is still in full.
            assert!(trimmed(&after, "walker").len() >= 3);
            if !crashed {
                assert_eq!(budget, 5 + 4); // one write for each generation, saved or trimmed
                assert_eq!(trimmed(&after, "walker"), [11, 12, 13, 14]);
                break;
            }
        }
    }

    #[test]
    fn a_trimmed_generation_that_comes_out_differently_is_refused() {
        let storage = Arc::new(MemStorage::new());
        let mut lineage = project(&storage)
            .create_lineage("walker", config().trim_history(true))
            .unwrap();
        for _ in 0..30 {
            step(&mut lineage).unwrap();
        }
        drop(lineage);
        let path = format!(
            "lineages/walker/generations/{}",
            persist::generation_file_name(12)
        );
        let StoredGeneration::Trimmed(mut file) =
            persist::decode_generation(&storage.read(&path).unwrap().unwrap()).unwrap()
        else {
            panic!("generation 12 is trimmed");
        };
        file.fitness.reverse();
        let bytes = persist::encode_trimmed_generation(&file);
        storage.write_atomic(&path, &bytes).unwrap();
        let history = project(&storage).inspect_lineage("walker").unwrap();
        history.generation(12).unwrap(); // its own fitness is used for its offspring
        match history.generation(14) {
            Err(TyrosineError::Corrupt { path, message }) => {
                assert!(path.ends_with("000014.msgpack"), "{path}");
                assert!(message.contains("evolves differently"), "{message}");
            }
            other => panic!("{:?}", other.map(|g| g.number())),
        }
        history.generation(20).unwrap(); // kept, so it does not depend on it
    }
}
