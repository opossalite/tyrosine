// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Read-only access to everything a persistence root has recorded.
//!
//! [`History`] never writes and never takes a lock, so it can be used while runs are
//! active, in this or another process. Every file is replaced atomically, so it always
//! sees complete files; a generation that is being recorded right now is either there
//! or not yet.
//!
//! It always reads what is actually on disk. The manifest (a cache, see
//! `manifest.rs`) is not used, so a stale manifest can never show up here.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;
use crate::persist;
use crate::population::{IndividualId, Parents};
use crate::run::{
    ForkOrigin, LoadedGeneration, RunConfig, RunId, load_generation, read_run_file, run_config,
};
use crate::storage::{DirStorage, Storage};
use crate::views::{GenerationSummary, GenomeView, IndividualView, SpeciesView};

/// Read-only access to a persistence root.
///
/// Never writes, so it can be used while runs are active in other processes.
pub struct History {
    storage: Arc<dyn Storage>,
}

/// A run found under the persistence root.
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

impl History {
    /// Open a persistence root for reading.
    ///
    /// The directory is not touched: a root that does not exist (yet) simply has no
    /// runs.
    pub fn open(root: impl Into<PathBuf>) -> Result<History, TyrosineError> {
        Ok(History::with_storage(Arc::new(DirStorage::new(root))))
    }

    pub(crate) fn with_storage(storage: Arc<dyn Storage>) -> History {
        History { storage }
    }

    /// Every run under the root, by ID.
    ///
    /// Directories without a `run.msgpack` are skipped: they are left over from a crash
    /// during `Run::create`. A run whose `run.msgpack` exists but cannot be read is an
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
        let history = History::with_storage(storage.clone());
        let runs = history.runs().unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].latest_generation, Some(3));
        assert_eq!(history.generations(&id).unwrap(), vec![0, 1, 2, 3]);
        let record = history.generation(&id, 2).unwrap();
        assert_eq!(record.individuals.len(), 20);
        assert_eq!(record.summary.best_fitness, 6.0);
        let some = record.individuals[0].id;
        history.lineage(&id, some).unwrap();
        assert!(!storage.crashed(), "History must only read");
    }

    #[test]
    fn a_missing_or_future_generation_is_not_found() {
        let storage = memory_storage();
        let run = Run::create_in(storage.clone(), config()).unwrap();
        let history = History::with_storage(storage);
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
}
