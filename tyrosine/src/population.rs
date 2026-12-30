// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The population and the generation loop.

use serde::{Deserialize, Serialize};

use crate::config::LineageConfig;
use crate::error::TyrosineError;
use crate::genome::Genome;
use crate::innovation::InnovationTracker;
use crate::network::Network;
use crate::persist::body;
use crate::rng::{self, Rng};
use crate::selection::{apportion, rank_scores};
use crate::species::{Species, SpeciesId};

pub(crate) fn genome_record(genome: &Genome) -> body::GenomeRecord {
    let (hidden_nodes, connections) = genome.to_record();
    body::GenomeRecord {
        hidden_nodes,
        connections,
    }
}

/// Identifies an individual within a lineage. An ID always refers to one unchanging genome:
/// elites carried over unchanged keep their ID, every offspring gets a new one.
pub type IndividualId = u64;

/// The parents an individual was produced from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Parents {
    /// A member of generation 0.
    None,
    /// Produced by mutating a copy of one parent.
    One(IndividualId),
    /// Produced by crossover of two parents (the fitter one first), then mutation.
    Two(IndividualId, IndividualId),
}

#[derive(Debug, Clone)]
pub(crate) struct Individual {
    pub id: IndividualId,
    pub parents: Parents,
    pub species: SpeciesId,
    pub genome: Genome,
    pub network: Network,
}

/// An individual of the next generation before speciation.
struct Offspring {
    id: IndividualId,
    parents: Parents,
    genome: Genome,
    /// Elites keep their already compiled network.
    network: Option<Network>,
}

/// How an evaluated generation is turned into offspring: see [`Population::allocation`].
pub(crate) struct Allocation {
    /// The species, with this generation's fitness recorded (`best_fitness`,
    /// `last_improved_generation`).
    pub species: Vec<Species>,
    /// Members of each species, best first.
    ranked: Vec<Vec<usize>>,
    /// The mean rank score of each species, before the stagnation penalty.
    pub shares: Vec<f64>,
    /// The number of offspring each species gets in the next generation.
    pub slots: Vec<usize>,
    best_fitness: Option<f64>,
    last_improved_generation: u64,
}

/// A population of evolving networks.
///
/// The population has a fixed order within a generation: position `i` always refers to
/// the same individual until the next call to [`Population::evolve`]. Individuals of the
/// same species are next to each other.
///
/// Evolution is deterministic: the same seed, configuration and sequence of fitness
/// arrays always produce the same populations.
#[derive(Debug, Clone)]
pub(crate) struct Population {
    config: LineageConfig,
    generation: u64,
    rng: Rng,
    innovations: InnovationTracker,
    next_species_id: SpeciesId,
    next_individual_id: IndividualId,
    individuals: Vec<Individual>,
    /// In creation order (oldest first), which is also the order of speciation.
    species: Vec<Species>,
    best_fitness: Option<f64>,
    last_improved_generation: u64,
    /// The threshold for the next speciation. Always `config.species_compatibility_threshold`
    /// unless `config.target_species` is set (F5).
    compatibility_threshold: f64,
}

/// How far `target_species` moves the compatibility threshold per generation.
const THRESHOLD_STEP: f64 = 0.3;
/// The lowest compatibility threshold `target_species` may lead to.
const MIN_THRESHOLD: f64 = 0.3;

/// The number of inputs and outputs, which `LineageConfig::validate` has checked.
fn shape(config: &LineageConfig) -> (u32, u32) {
    (config.num_inputs as u32, config.num_outputs as u32)
}

impl Population {
    /// Create generation 0: random genomes.
    pub(crate) fn new(config: LineageConfig) -> Result<Self, TyrosineError> {
        config.validate()?;
        let (num_inputs, num_outputs) = shape(&config);
        let size = config.population_size;
        let mut rng = rng::from_seed(config.seed);
        let mut innovations =
            InnovationTracker::new(Genome::first_hidden_id(num_inputs, num_outputs));
        let offspring = (0..size as u64)
            .map(|id| Offspring {
                id,
                parents: Parents::None,
                genome: Genome::initial(
                    num_inputs,
                    num_outputs,
                    &config,
                    &mut innovations,
                    &mut rng,
                ),
                network: None,
            })
            .collect();

        let mut population = Population {
            compatibility_threshold: config.species_compatibility_threshold,
            config,
            generation: 0,
            rng,
            innovations,
            next_species_id: 0,
            next_individual_id: size as u64,
            individuals: Vec::new(),
            species: Vec::new(),
            best_fitness: None,
            last_improved_generation: 0,
        };
        let (individuals, species) = population.speciate(offspring, Vec::new(), 0);
        population.individuals = individuals;
        population.species = species;
        population.adjust_threshold();
        Ok(population)
    }

    /// Create generation 0 from chosen genomes, each with the index of its species.
    ///
    /// The founders come first, unchanged, with the IDs `0..n`. The rest of the
    /// population is mutated copies of them in turn, so individual `i` comes from founder
    /// `i % n` and belongs to the same species. The genomes must already have the shape
    /// and the innovation numbers of the new lineage (whoever writes
    /// the founders into `lineage.msgpack` renumbers them, such as `tyrosine-manager`).
    pub(crate) fn founded(
        config: LineageConfig,
        founders: &[(Genome, u32)],
    ) -> Result<Self, TyrosineError> {
        config.validate()?;
        let (num_inputs, num_outputs) = shape(&config);
        let size = config.population_size;
        let n = founders.len();
        if n == 0 || n > size {
            return Err(TyrosineError::InvalidConfig(format!(
                "a population of {size} cannot start from {n} individuals"
            )));
        }
        let mut rng = rng::from_seed(config.seed);
        let mut innovations = InnovationTracker::from_genomes(
            Genome::first_hidden_id(num_inputs, num_outputs),
            founders.iter().map(|(genome, _)| genome),
        )
        .map_err(TyrosineError::InvalidConfig)?;

        let num_species = founders
            .iter()
            .map(|&(_, s)| s as usize + 1)
            .max()
            .unwrap_or(0);
        let mut groups: Vec<Vec<(IndividualId, Genome)>> = Vec::new();
        if num_species <= n {
            groups.resize(num_species, Vec::new());
        }
        for i in 0..size {
            let (genome, species) = &founders[i % n];
            let mut genome = genome.clone();
            if i >= n {
                genome.mutate(&config, &mut innovations, &mut rng);
            }
            if let Some(group) = groups.get_mut(*species as usize) {
                group.push((i as u64, genome));
            }
        }
        if groups.is_empty() || groups.iter().any(Vec::is_empty) {
            return Err(TyrosineError::InvalidConfig(
                "the species of the founders are not numbered without gaps".into(),
            ));
        }

        let mut individuals = Vec::with_capacity(size);
        let mut species = Vec::with_capacity(num_species);
        for (k, group) in groups.into_iter().enumerate() {
            let mut s = Species::new(k as u64, group[0].1.clone(), 0);
            for (id, genome) in group {
                s.members.push(individuals.len());
                individuals.push(Individual {
                    id,
                    parents: Parents::None,
                    species: s.id,
                    network: Network::from_genome(&genome),
                    genome,
                });
            }
            species.push(s);
        }
        let mut population = Population {
            compatibility_threshold: config.species_compatibility_threshold,
            config,
            generation: 0,
            rng,
            innovations,
            next_species_id: num_species as u64,
            next_individual_id: size as u64,
            individuals,
            species,
            best_fitness: None,
            last_improved_generation: 0,
        };
        population.adjust_threshold();
        Ok(population)
    }

    /// The number of individuals.
    pub(crate) fn size(&self) -> usize {
        self.individuals.len()
    }

    /// The current generation number, starting at 0.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// The number of species in the current generation.
    #[cfg(test)]
    pub(crate) fn num_species(&self) -> usize {
        self.species.len()
    }

    /// Evolve to the next generation, given one finite fitness value per individual in
    /// population order. Higher is better; negative values are allowed.
    ///
    /// On error, the population is unchanged.
    #[cfg(test)]
    pub(crate) fn evolve(&mut self, fitness: &[f64]) -> Result<(), TyrosineError> {
        *self = self.evolved(fitness)?;
        Ok(())
    }

    pub(crate) fn validate_fitness(&self, fitness: &[f64]) -> Result<(), TyrosineError> {
        if fitness.len() != self.size() {
            return Err(TyrosineError::FitnessLength {
                expected: self.size(),
                actual: fitness.len(),
            });
        }
        if let Some((position, &value)) = fitness.iter().enumerate().find(|(_, f)| !f.is_finite()) {
            return Err(TyrosineError::NonFiniteFitness { position, value });
        }
        Ok(())
    }

    /// How this generation, evaluated with `fitness`, is turned into offspring counts:
    /// what `evolved` uses and what species statistics report. Never touches the RNG.
    pub(crate) fn allocation(&self, fitness: &[f64]) -> Result<Allocation, TyrosineError> {
        self.validate_fitness(fitness)?;
        Ok(self.allocate(fitness))
    }

    /// [`Population::allocation`] for fitness that has been validated.
    fn allocate(&self, fitness: &[f64]) -> Allocation {
        let generation = self.generation;
        let mut species = self.species.clone();

        // Members of each species, best first; ties go to the lower position.
        let ranked: Vec<Vec<usize>> = species
            .iter()
            .map(|s| {
                let mut members = s.members.clone();
                members.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]).then(a.cmp(&b)));
                members
            })
            .collect();

        // Stagnation records.
        let mut best_fitness = self.best_fitness;
        let mut last_improved_generation = self.last_improved_generation;
        for (s, members) in species.iter_mut().zip(&ranked) {
            let best = fitness[members[0]];
            s.record_fitness(best, generation);
            if best_fitness.is_none_or(|b| best > b) {
                best_fitness = Some(best);
                last_improved_generation = generation;
            }
        }

        // Offspring per species: explicit fitness sharing over rank scores ([P1] eq. 2).
        let scores = rank_scores(fitness);
        let shares: Vec<f64> = ranked
            .iter()
            .map(|members| members.iter().map(|&i| scores[i]).sum::<f64>() / members.len() as f64)
            .collect();
        let penalized = self.apply_stagnation(
            &species,
            &ranked,
            fitness,
            shares.clone(),
            &mut last_improved_generation,
        );
        let slots = apportion(&penalized, self.config.population_size);
        Allocation {
            species,
            ranked,
            shares,
            slots,
            best_fitness,
            last_improved_generation,
        }
    }

    /// The next generation, computed without changing `self` (plan §2.6, step 2).
    pub(crate) fn evolved(&self, fitness: &[f64]) -> Result<Population, TyrosineError> {
        self.validate_fitness(fitness)?;
        let config = &self.config;
        let generation = self.generation;
        let Allocation {
            mut species,
            ranked,
            slots,
            best_fitness,
            last_improved_generation,
            ..
        } = self.allocate(fitness);
        let mut rng = self.rng.clone();
        let mut innovations = self.innovations.clone();
        let mut next_individual_id = self.next_individual_id;

        // Representatives for the next speciation: a random member of each species.
        for s in &mut species {
            let pick = s.members[rng::index(&mut rng, s.members.len())];
            s.representative = self.individuals[pick].genome.clone();
            s.members.clear();
        }

        // Reproduction, species by species in a fixed order.
        let survivors: Vec<&[usize]> = ranked
            .iter()
            .map(|members| {
                let n = ((config.survival_rate * members.len() as f64).ceil() as usize)
                    .clamp(1, members.len());
                &members[..n]
            })
            .collect();
        let mut offspring: Vec<Offspring> = Vec::with_capacity(self.config.population_size);
        for (k, &count) in slots.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let members = &ranked[k];
            let mut remaining = count;

            if config
                .elitism_min_species_size
                .is_some_and(|size| members.len() >= size)
            {
                let champion = &self.individuals[members[0]];
                offspring.push(Offspring {
                    id: champion.id,
                    parents: champion.parents,
                    genome: champion.genome.clone(),
                    network: Some(champion.network.clone()),
                });
                remaining -= 1;
            }

            for _ in 0..remaining {
                let (mut genome, parents) = self.make_child(k, &survivors, fitness, &mut rng);
                genome.mutate(config, &mut innovations, &mut rng);
                offspring.push(Offspring {
                    id: next_individual_id,
                    parents,
                    genome,
                    network: None,
                });
                next_individual_id += 1;
            }
        }
        debug_assert_eq!(offspring.len(), self.config.population_size);

        let mut next = Population {
            config: self.config.clone(),
            generation: generation + 1,
            rng,
            innovations,
            next_species_id: self.next_species_id,
            next_individual_id,
            individuals: Vec::new(),
            species: Vec::new(),
            best_fitness,
            last_improved_generation,
            compatibility_threshold: self.compatibility_threshold,
        };
        let (individuals, species) = next.speciate(offspring, species, generation + 1);
        next.individuals = individuals;
        next.species = species;
        next.adjust_threshold();
        Ok(next)
    }

    /// Move the threshold for the next speciation towards `target_species` (F5): more
    /// species than the target raise it (genomes must differ more to found a species),
    /// fewer lower it. Does nothing without a target.
    fn adjust_threshold(&mut self) {
        let Some(target) = self.config.target_species else {
            return;
        };
        let count = self.species.len() as u64;
        if count > u64::from(target) {
            self.compatibility_threshold += THRESHOLD_STEP;
        } else if count < u64::from(target) {
            self.compatibility_threshold =
                libm::fmax(self.compatibility_threshold - THRESHOLD_STEP, MIN_THRESHOLD);
        }
    }

    /// Zero the shares of species that may not reproduce because of stagnation (\[P1\],
    /// \[P2\]). If the whole population has stagnated, only the two species with the best
    /// fitness this generation reproduce, and the population's stagnation counter
    /// restarts. The species with the best fitness this generation always reproduces.
    fn apply_stagnation(
        &self,
        species: &[Species],
        ranked: &[Vec<usize>],
        fitness: &[f64],
        mut shares: Vec<f64>,
        last_improved_generation: &mut u64,
    ) -> Vec<f64> {
        let config = &self.config;
        let generation = self.generation;
        // Species by this generation's best fitness, best first; ties go to the older species.
        let mut by_best: Vec<usize> = (0..species.len()).collect();
        by_best.sort_by(|&a, &b| {
            fitness[ranked[b][0]]
                .total_cmp(&fitness[ranked[a][0]])
                .then(a.cmp(&b))
        });

        let population_stagnant = config
            .population_stagnation_limit
            .is_some_and(|limit| generation - *last_improved_generation >= limit);
        if population_stagnant {
            *last_improved_generation = generation;
        }
        for (k, share) in shares.iter_mut().enumerate() {
            let eligible = if population_stagnant {
                by_best.iter().take(2).any(|&b| b == k)
            } else {
                k == by_best[0]
                    || config.species_stagnation_limit.is_none_or(|limit| {
                        generation - species[k].last_improved_generation < limit
                    })
            };
            if !eligible {
                *share = 0.0;
            }
        }
        shares
    }

    /// Produce one non-elite child for species `k` (\[P2\]): a mutated copy of one
    /// survivor (always, if the species has a single survivor, otherwise with
    /// probability `mutate_only_rate`), or a crossover child of two survivors. With
    /// probability `interspecies_mating_rate`, the second parent comes from another
    /// species. The caller decides whether to mutate the child.
    fn make_child(
        &self,
        k: usize,
        survivors: &[&[usize]],
        fitness: &[f64],
        rng: &mut Rng,
    ) -> (Genome, Parents) {
        let own = survivors[k];
        let interspecies =
            survivors.len() > 1 && rng::chance(rng, self.config.interspecies_mating_rate);
        if !interspecies && (own.len() == 1 || rng::chance(rng, self.config.mutate_only_rate)) {
            let parent = &self.individuals[own[rng::index(rng, own.len())]];
            return (parent.genome.clone(), Parents::One(parent.id));
        }

        let (a, b) = if interspecies {
            let a = own[rng::index(rng, own.len())];
            let mut other = rng::index(rng, survivors.len() - 1);
            if other >= k {
                other += 1;
            }
            let pool = survivors[other];
            (a, pool[rng::index(rng, pool.len())])
        } else {
            let (i, j) = rng::two_distinct(rng, own.len());
            (own[i], own[j])
        };
        // The fitter parent first; on a tie, the lower position.
        let (fit, other) = match fitness[a].total_cmp(&fitness[b]) {
            std::cmp::Ordering::Greater => (a, b),
            std::cmp::Ordering::Less => (b, a),
            std::cmp::Ordering::Equal => (a.min(b), a.max(b)),
        };
        let equal = fitness[a] == fitness[b];
        let (fit, other) = (&self.individuals[fit], &self.individuals[other]);
        (
            Genome::crossover(&fit.genome, &other.genome, equal, &self.config, rng),
            Parents::Two(fit.id, other.id),
        )
    }

    /// Place each offspring in the first species (oldest first) whose representative is
    /// closer than the compatibility threshold, or in a new species. Returns the
    /// individuals in population order (grouped by species) and the non-empty species.
    fn speciate(
        &mut self,
        offspring: Vec<Offspring>,
        mut species: Vec<Species>,
        generation: u64,
    ) -> (Vec<Individual>, Vec<Species>) {
        let mut buckets: Vec<Vec<Offspring>> = species.iter().map(|_| Vec::new()).collect();
        for o in offspring {
            let found = species.iter().position(|s| {
                Genome::distance(&o.genome, &s.representative, &self.config)
                    < self.compatibility_threshold
            });
            let k = match found {
                Some(k) => k,
                None => {
                    species.push(Species::new(
                        self.next_species_id,
                        o.genome.clone(),
                        generation,
                    ));
                    self.next_species_id += 1;
                    buckets.push(Vec::new());
                    species.len() - 1
                }
            };
            buckets[k].push(o);
        }

        let mut individuals = Vec::with_capacity(self.config.population_size);
        let mut kept = Vec::new();
        for (mut s, bucket) in species.into_iter().zip(buckets) {
            if bucket.is_empty() {
                continue;
            }
            for o in bucket {
                s.members.push(individuals.len());
                let network = o.network.unwrap_or_else(|| Network::from_genome(&o.genome));
                individuals.push(Individual {
                    id: o.id,
                    parents: o.parents,
                    species: s.id,
                    genome: o.genome,
                    network,
                });
            }
            kept.push(s);
        }
        (individuals, kept)
    }

    /// The stored form of the complete state (plan §2.2).
    pub(crate) fn to_state(&self) -> body::PopulationState {
        let (key, stream, word_pos) = rng::save(&self.rng);
        let (next_innovation, next_node_id, connections, splits) = self.innovations.to_record();
        body::PopulationState {
            generation: self.generation,
            rng: body::RngState {
                seed: key,
                stream,
                word_pos_high: (word_pos >> 64) as u64,
                word_pos_low: word_pos as u64,
            },
            innovations: body::InnovationState {
                next_innovation,
                next_node_id,
                connections,
                splits,
            },
            next_species_id: self.next_species_id,
            next_individual_id: self.next_individual_id,
            best_fitness: self.best_fitness,
            last_improved_generation: self.last_improved_generation,
            compatibility_threshold: self
                .config
                .target_species
                .map(|_| self.compatibility_threshold),
            individuals: self
                .individuals
                .iter()
                .map(|i| body::IndividualRecord {
                    id: i.id,
                    parents: match i.parents {
                        Parents::None => vec![],
                        Parents::One(a) => vec![a],
                        Parents::Two(a, b) => vec![a, b],
                    },
                    species_id: i.species,
                    genome: genome_record(&i.genome),
                })
                .collect(),
            species: self
                .species
                .iter()
                .map(|s| body::SpeciesRecord {
                    id: s.id,
                    representative: genome_record(&s.representative),
                    members: s.members.iter().map(|&m| m as u64).collect(),
                    created_generation: s.created_generation,
                    best_fitness: s.best_fitness,
                    last_improved_generation: s.last_improved_generation,
                })
                .collect(),
        }
    }

    /// Evolve from here on with other settings, for a fork. This generation keeps its size
    /// and its networks; [`grow`](Self::grow) gives those the new shape.
    pub(crate) fn change_config(&mut self, config: LineageConfig) {
        // A moving threshold continues, unless its setting changed.
        if config.target_species.is_none()
            || config.species_compatibility_threshold != self.config.species_compatibility_threshold
        {
            self.compatibility_threshold = config.species_compatibility_threshold;
        }
        self.config = config;
    }

    /// Give every network the number of inputs and outputs of the configuration, if a fork
    /// changed it. They come after the existing ones and are not connected yet.
    pub(crate) fn grow(&mut self) -> Result<(), String> {
        let (old, new) = (self.individuals[0].genome.shape(), shape(&self.config));
        if old == new {
            return Ok(());
        }
        let added = (new.0 - old.0) + (new.1 - old.1);
        self.innovations = self
            .innovations
            .renumber(added, |id| Genome::renumbered(old, new, id))
            .ok_or("there are too many nodes for more inputs or outputs")?;
        for i in &mut self.individuals {
            i.genome = i.genome.grown(new.0, new.1);
            i.network = Network::from_genome(&i.genome);
        }
        for s in &mut self.species {
            s.representative = s.representative.grown(new.0, new.1);
        }
        Ok(())
    }

    /// Rebuild a population from its stored form, checking that it is consistent.
    pub(crate) fn from_state(
        config: LineageConfig,
        state: &body::PopulationState,
    ) -> Result<Population, String> {
        config.validate().map_err(|e| e.to_string())?;
        let (num_inputs, num_outputs) = shape(&config);
        let size = config.population_size;
        if state.individuals.len() != size {
            return Err(format!(
                "expected {size} individuals, found {}",
                state.individuals.len()
            ));
        }
        let genome = |r: &body::GenomeRecord| {
            Genome::from_record(num_inputs, num_outputs, &r.hidden_nodes, &r.connections)
        };

        let mut individuals = Vec::with_capacity(size);
        for r in &state.individuals {
            let parents = match r.parents[..] {
                [] => Parents::None,
                [a] => Parents::One(a),
                [a, b] => Parents::Two(a, b),
                _ => return Err(format!("individual {} has more than two parents", r.id)),
            };
            let genome = genome(&r.genome).map_err(|e| format!("individual {}: {e}", r.id))?;
            let network = Network::from_genome(&genome);
            individuals.push(Individual {
                id: r.id,
                parents,
                species: r.species_id,
                genome,
                network,
            });
        }

        let mut seen = vec![false; size];
        let mut species = Vec::with_capacity(state.species.len());
        for r in &state.species {
            if r.members.is_empty() {
                return Err(format!("species {} has no members", r.id));
            }
            let mut members = Vec::with_capacity(r.members.len());
            for &m in &r.members {
                let m = usize::try_from(m).ok().filter(|&m| m < size && !seen[m]);
                let Some(m) = m else {
                    return Err(format!(
                        "species {} has an invalid or repeated member",
                        r.id
                    ));
                };
                if individuals[m].species != r.id {
                    return Err(format!("member {m} does not belong to species {}", r.id));
                }
                seen[m] = true;
                members.push(m);
            }
            species.push(Species {
                id: r.id,
                representative: genome(&r.representative)
                    .map_err(|e| format!("species {}: {e}", r.id))?,
                members,
                created_generation: r.created_generation,
                best_fitness: r.best_fitness,
                last_improved_generation: r.last_improved_generation,
            });
        }
        if seen.iter().any(|&s| !s) {
            return Err("an individual belongs to no species".into());
        }

        // A fixed threshold always comes from the configuration; a moving one from the
        // state, or from the configuration if the state predates it.
        let compatibility_threshold = match (config.target_species, state.compatibility_threshold) {
            (Some(_), Some(t)) if t.is_finite() && t > 0.0 => t,
            (Some(_), Some(t)) => return Err(format!("invalid compatibility threshold {t}")),
            _ => config.species_compatibility_threshold,
        };

        let i = &state.innovations;
        let word_pos = ((state.rng.word_pos_high as u128) << 64) | state.rng.word_pos_low as u128;
        Ok(Population {
            config,
            generation: state.generation,
            rng: rng::restore(state.rng.seed, state.rng.stream, word_pos),
            innovations: InnovationTracker::from_record(
                i.next_innovation,
                i.next_node_id,
                &i.connections,
                &i.splits,
            )?,
            next_species_id: state.next_species_id,
            next_individual_id: state.next_individual_id,
            individuals,
            species,
            best_fitness: state.best_fitness,
            last_improved_generation: state.last_improved_generation,
            compatibility_threshold,
        })
    }

    pub(crate) fn individuals(&self) -> &[Individual] {
        &self.individuals
    }

    pub(crate) fn species(&self) -> &[Species] {
        &self.species
    }

    /// A canonical byte encoding of the complete evolutionary state, used by the
    /// determinism tests. Equal bytes mean equal populations (and equal RNG state).
    #[cfg(test)]
    pub(crate) fn state_bytes(&self) -> Vec<u8> {
        use rand_chacha::rand_core::RngCore;
        let mut out = Vec::new();
        let mut put = |v: u64| out.extend_from_slice(&v.to_le_bytes());
        put(self.generation);
        put(self.next_species_id);
        put(self.next_individual_id);
        put(self.rng.clone().next_u64());
        for ind in &self.individuals {
            put(ind.id);
            match ind.parents {
                Parents::None => put(0),
                Parents::One(a) => {
                    put(1);
                    put(a)
                }
                Parents::Two(a, b) => {
                    put(2);
                    put(a);
                    put(b)
                }
            }
            put(ind.species);
            for n in ind.genome.nodes() {
                put(n.id as u64);
                put(n.kind as u64);
            }
            for c in ind.genome.connections() {
                put(c.innovation);
                put(c.source as u64);
                put(c.target as u64);
                put(c.weight.to_bits());
                put(c.enabled as u64);
            }
        }
        for s in &self.species {
            put(s.id);
            put(s.members.len() as u64);
            put(s.created_generation);
            put(s.best_fitness.map_or(u64::MAX, f64::to_bits));
            put(s.last_improved_generation);
        }
        // Only when it can move, so the bytes of fixed-threshold runs (and the golden
        // hash) did not change when F5 was added.
        if self.config.target_species.is_some() {
            put(self.compatibility_threshold.to_bits());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A fitness function that depends only on the networks, so runs can be replayed.
    fn fitness_of(pop: &Population) -> Vec<f64> {
        (0..pop.size())
            .map(|i| {
                let out = pop.individuals[i].network.activate(&[0.3, -0.7]);
                out[0] * 10.0 - 4.0 // spans negative and positive values
            })
            .collect()
    }

    fn run(seed: u64, generations: usize) -> Population {
        run_with(LineageConfig::new(2, 1).seed(seed), generations)
    }

    fn run_with(config: LineageConfig, generations: usize) -> Population {
        let mut pop = Population::new(config.population_size(60)).unwrap();
        for _ in 0..generations {
            let f = fitness_of(&pop);
            pop.evolve(&f).unwrap();
        }
        pop
    }

    #[test]
    fn founders_fill_any_population_they_fit_in() {
        let config = LineageConfig::new(4, 3);
        let mut tracker = InnovationTracker::new(Genome::first_hidden_id(4, 3));
        let mut rng = rng::from_seed(1);
        let mut genome = || Genome::initial(4, 3, &config, &mut tracker, &mut rng);
        let founders = [(genome(), 0), (genome(), 1)];
        let founded = |size, founders: &[(Genome, u32)]| {
            Population::founded(config.clone().population_size(size).seed(1), founders)
        };
        for size in 2..12 {
            let population = founded(size, &founders).unwrap();
            assert_eq!(population.individuals().len(), size);
            assert_eq!(population.species().len(), 2);
            for i in population.individuals() {
                assert_eq!(i.species, i.id % 2);
                if let Some((founder, _)) = founders.get(i.id as usize) {
                    assert_eq!(&i.genome, founder);
                }
            }
        }
        assert!(founded(1, &founders).is_err(), "no room for both");
        assert!(founded(9, &[]).is_err());
        let gap = [founders[0].clone(), (founders[1].0.clone(), 2)];
        assert!(founded(9, &gap).is_err(), "species 1 is missing");
    }

    #[test]
    fn state_round_trip_continues_identically() {
        let mut pop = run(4, 12);
        let state = pop.to_state();
        let bytes = rmp_serde::to_vec(&state).unwrap();
        let decoded: body::PopulationState = rmp_serde::from_slice(&bytes).unwrap();
        let mut copy =
            Population::from_state(LineageConfig::new(2, 1).population_size(60), &decoded).unwrap();
        assert_eq!(copy.state_bytes(), pop.state_bytes());
        for _ in 0..5 {
            let f = fitness_of(&pop);
            pop.evolve(&f).unwrap();
            copy.evolve(&f).unwrap();
        }
        assert_eq!(copy.state_bytes(), pop.state_bytes());
    }

    /// How well each network computes XOR. Unlike `fitness_of`, it does not soon reach a
    /// maximum. Then every species would stagnate, and a single one would remain.
    fn xor_fitness_of(pop: &Population) -> Vec<f64> {
        pop.individuals
            .iter()
            .map(|i| {
                let error: f64 = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
                    .iter()
                    .map(|x| (i.network.activate(x)[0] - (x[0] - x[1]).abs()).abs())
                    .sum();
                (4.0 - error) * (4.0 - error)
            })
            .collect()
    }

    /// Evolve a population of 150 with a species target, returning the species count and
    /// the threshold after each generation.
    fn targeted(config: LineageConfig, generations: usize) -> (Population, Vec<(usize, f64)>) {
        let mut pop = Population::new(config.population_size(150).seed(7)).unwrap();
        let mut trace = vec![(pop.num_species(), pop.compatibility_threshold)];
        for _ in 0..generations {
            let f = xor_fitness_of(&pop);
            pop.evolve(&f).unwrap();
            trace.push((pop.num_species(), pop.compatibility_threshold));
        }
        (pop, trace)
    }

    #[test]
    fn without_a_target_the_threshold_never_moves() {
        let pop = run(4, 30);
        assert_eq!(pop.compatibility_threshold, 3.0);
        assert_eq!(
            pop.to_state().compatibility_threshold,
            None,
            "nothing extra saved"
        );
        // Positionally, the state is the nine-element array it was before F5 existed.
        assert_eq!(rmp_serde::to_vec(&pop.to_state()).unwrap()[0], 0x99);
    }

    #[test]
    fn the_threshold_steers_the_species_count_to_the_target() {
        // Starting far too low (a species for nearly everyone) and far too high (one
        // species), the count must settle near the target.
        for start in [0.3, 20.0] {
            let config = LineageConfig {
                species_compatibility_threshold: start,
                target_species: Some(10),
                ..LineageConfig::new(2, 1)
            };
            let (_, trace) = targeted(config, 80);
            let late: Vec<usize> = trace[50..].iter().map(|&(n, _)| n).collect();
            let mean = late.iter().sum::<usize>() as f64 / late.len() as f64;
            assert!(
                (6.0..=14.0).contains(&mean),
                "starting at {start}: {mean} species on average late in the run: {trace:?}"
            );
            // Every step follows the rule exactly.
            for pair in trace.windows(2) {
                let ((_, before), (count, after)) = (pair[0], pair[1]);
                let expected = match count.cmp(&10) {
                    std::cmp::Ordering::Greater => before + 0.3,
                    std::cmp::Ordering::Less => libm::fmax(before - 0.3, 0.3),
                    std::cmp::Ordering::Equal => before,
                };
                assert_eq!(after, expected);
            }
        }
    }

    #[test]
    fn the_threshold_never_drops_below_its_minimum() {
        let config = LineageConfig {
            target_species: Some(149), // far more species than ever form
            ..LineageConfig::new(2, 1)
        };
        let (_, trace) = targeted(config, 15);
        assert!(trace.iter().all(|&(_, t)| t >= MIN_THRESHOLD));
        assert_eq!(
            trace.last().unwrap().1,
            MIN_THRESHOLD,
            "it reached the floor and stayed"
        );
    }

    #[test]
    fn a_moving_threshold_survives_saving_and_loading() {
        let config = LineageConfig {
            target_species: Some(5),
            ..LineageConfig::new(2, 1)
        };
        let (mut pop, _) = targeted(config.clone(), 10);
        assert_ne!(pop.compatibility_threshold, 3.0, "it has moved");
        let state = pop.to_state();
        assert_eq!(
            state.compatibility_threshold,
            Some(pop.compatibility_threshold)
        );
        // Positional, like generation files: now ten elements.
        let bytes = rmp_serde::to_vec(&state).unwrap();
        assert_eq!(bytes[0], 0x9a);
        let decoded: body::PopulationState = rmp_serde::from_slice(&bytes).unwrap();
        let mut copy = Population::from_state(config.clone(), &decoded).unwrap();
        assert_eq!(copy.state_bytes(), pop.state_bytes());
        for _ in 0..5 {
            let f = fitness_of(&pop);
            pop.evolve(&f).unwrap();
            copy.evolve(&f).unwrap();
        }
        assert_eq!(copy.state_bytes(), pop.state_bytes());

        // A state without the value (saved before F5) starts from the configured one, and
        // an impossible value is rejected.
        let mut old = pop.to_state();
        old.compatibility_threshold = None;
        let loaded = Population::from_state(config.clone(), &old).unwrap();
        assert_eq!(loaded.compatibility_threshold, 3.0);
        old.compatibility_threshold = Some(f64::NAN);
        assert!(Population::from_state(config, &old).is_err());
    }

    #[test]
    fn corrupt_state_is_rejected() {
        let pop = run(4, 3);
        let mut state = pop.to_state();
        state.individuals[0]
            .genome
            .connections
            .push((u64::MAX, 3, 1, 1.0, true)); // targets an input
        assert!(
            Population::from_state(LineageConfig::new(2, 1).population_size(60), &state).is_err()
        );
        let mut state = pop.to_state();
        state.species[0].members.push(0); // repeated member
        assert!(
            Population::from_state(LineageConfig::new(2, 1).population_size(60), &state).is_err()
        );
    }

    /// A population of 60 split into about 11 species of varied sizes.
    fn multi_species_pop(config: LineageConfig) -> Population {
        let cfg = LineageConfig {
            species_compatibility_threshold: 0.3,
            ..config
        };
        let pop = Population::new(cfg.population_size(60).seed(7)).unwrap();
        assert!(pop.num_species() >= 8, "test setup needs several species");
        pop
    }

    /// Members of each species, best first (what `evolved` computes internally).
    fn ranked_members(pop: &Population, fitness: &[f64]) -> Vec<Vec<usize>> {
        pop.species()
            .iter()
            .map(|s| {
                let mut m = s.members.clone();
                m.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]).then(a.cmp(&b)));
                m
            })
            .collect()
    }

    /// Distinct fitness values, so there are no ties.
    fn distinct_fitness(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i * 37) % n) as f64).collect()
    }

    #[test]
    fn stagnant_species_get_no_offspring() {
        let mut pop = multi_species_pop(LineageConfig::new(2, 1));
        pop.generation = 30;
        pop.best_fitness = Some(f64::MAX); // nothing counts as an improvement
        pop.last_improved_generation = 29; // the whole population is not stagnant
        let fitness = distinct_fitness(60);
        let stagnant = 2;
        for (k, s) in pop.species.iter_mut().enumerate() {
            s.best_fitness = Some(f64::MAX);
            s.last_improved_generation = if k == stagnant { 14 } else { 29 };
        }
        let stagnant_ids: Vec<IndividualId> = pop.species()[stagnant]
            .members
            .iter()
            .map(|&m| pop.individuals()[m].id)
            .collect();

        // The share of the stagnant species is zeroed; the others are untouched.
        let ranked = ranked_members(&pop, &fitness);
        let shares = vec![1.0; pop.species().len()];
        let mut counter = pop.last_improved_generation;
        let out = pop.apply_stagnation(
            pop.species(),
            &ranked,
            &fitness,
            shares.clone(),
            &mut counter,
        );
        assert_eq!(out[stagnant], 0.0);
        assert!(
            out.iter()
                .enumerate()
                .all(|(k, &x)| k == stagnant || x == 1.0)
        );
        assert_eq!(counter, 29, "the population counter is untouched");

        // End to end: nobody in the next generation descends from, or is, a member.
        let next = pop.evolved(&fitness).unwrap();
        for ind in next.individuals() {
            assert!(!stagnant_ids.contains(&ind.id));
            let parents = match ind.parents {
                Parents::None => vec![],
                Parents::One(a) => vec![a],
                Parents::Two(a, b) => vec![a, b],
            };
            assert!(parents.iter().all(|p| !stagnant_ids.contains(p)));
        }

        // The limit is exact: 15 generations without improvement is stagnant, 14 is not.
        for (last_improved, expected) in [(15, 0.0), (16, 1.0)] {
            pop.species[stagnant].last_improved_generation = last_improved;
            let mut counter = pop.last_improved_generation;
            let out = pop.apply_stagnation(
                pop.species(),
                &ranked,
                &fitness,
                shares.clone(),
                &mut counter,
            );
            assert_eq!(
                out[stagnant], expected,
                "last improved in generation {last_improved}"
            );
        }
    }

    #[test]
    fn stagnation_and_elitism_can_be_off() {
        let config = LineageConfig::new(2, 1)
            .species_stagnation_limit(None)
            .population_stagnation_limit(None)
            .elitism_min_species_size(None);
        let mut pop = multi_species_pop(config);
        pop.generation = 1000; // nothing has improved since generation 0
        let fitness = distinct_fitness(60);
        let ranked = ranked_members(&pop, &fitness);
        let shares = vec![1.0; pop.num_species()];
        let mut counter = 0;
        let out = pop.apply_stagnation(
            pop.species(),
            &ranked,
            &fitness,
            shares.clone(),
            &mut counter,
        );
        assert_eq!(out, shares);
        let old: BTreeSet<IndividualId> = pop.individuals().iter().map(|i| i.id).collect();
        let next = pop.evolved(&fitness).unwrap();
        assert!(next.individuals().iter().all(|i| !old.contains(&i.id)));
    }

    #[test]
    fn a_stagnant_population_keeps_only_its_best_species() {
        let mut pop =
            multi_species_pop(LineageConfig::new(2, 1).population_stagnation_limit(Some(20)));
        pop.generation = 40;
        pop.best_fitness = Some(f64::MAX);
        pop.last_improved_generation = 20; // 20 generations without improvement
        for s in pop.species.iter_mut() {
            s.best_fitness = Some(f64::MAX);
            s.last_improved_generation = 39; // no species is stagnant on its own
        }
        let fitness = distinct_fitness(60);
        let ranked = ranked_members(&pop, &fitness);
        let mut by_best: Vec<usize> = (0..ranked.len()).collect();
        by_best.sort_by(|&a, &b| fitness[ranked[b][0]].total_cmp(&fitness[ranked[a][0]]));

        let shares = vec![1.0; ranked.len()];
        let mut counter = pop.last_improved_generation;
        let out = pop.apply_stagnation(pop.species(), &ranked, &fitness, shares, &mut counter);
        let alive: Vec<usize> = (0..out.len()).filter(|&k| out[k] > 0.0).collect();
        let mut top_two = by_best[..2].to_vec();
        top_two.sort();
        assert_eq!(alive, top_two);
        assert_eq!(counter, 40, "the counter restarts");

        // The limit is exact: 20 generations without improvement is stagnant, 19 is not.
        pop.last_improved_generation = 21;
        let mut counter = 21;
        let out = pop.apply_stagnation(
            pop.species(),
            &ranked,
            &fitness,
            vec![1.0; ranked.len()],
            &mut counter,
        );
        assert!(out.iter().all(|&x| x == 1.0));
        assert_eq!(counter, 21);
    }

    #[test]
    fn the_best_species_reproduces_even_if_it_is_stagnant() {
        let mut pop = multi_species_pop(LineageConfig::new(2, 1));
        let fitness = distinct_fitness(60);
        let ranked = ranked_members(&pop, &fitness);
        let mut by_best: Vec<usize> = (0..ranked.len()).collect();
        by_best.sort_by(|&a, &b| fitness[ranked[b][0]].total_cmp(&fitness[ranked[a][0]]));
        pop.generation = 100;
        pop.best_fitness = Some(f64::MAX);
        for (k, s) in pop.species.iter_mut().enumerate() {
            s.best_fitness = Some(f64::MAX);
            // The two best are stagnant; the others are not.
            s.last_improved_generation = if by_best[..2].contains(&k) { 0 } else { 99 };
        }
        let shares = vec![1.0; ranked.len()];
        let out = pop.apply_stagnation(pop.species(), &ranked, &fitness, shares, &mut 99);
        for (k, &share) in out.iter().enumerate() {
            assert_eq!(share, if k == by_best[1] { 0.0 } else { 1.0 });
        }
    }

    #[test]
    fn the_last_species_always_reproduces() {
        let mut pop = multi_species_pop(LineageConfig::new(2, 1));
        pop.generation = 100;
        pop.best_fitness = Some(f64::MAX);
        pop.last_improved_generation = 99;
        for s in pop.species.iter_mut() {
            s.best_fitness = Some(f64::MAX);
            s.last_improved_generation = 0; // every species is stagnant
        }
        let fitness = distinct_fitness(60);
        let ranked = ranked_members(&pop, &fitness);
        let best = (0..ranked.len())
            .max_by(|&a, &b| fitness[ranked[a][0]].total_cmp(&fitness[ranked[b][0]]))
            .unwrap();
        let mut counter = 99;
        let out = pop.apply_stagnation(
            pop.species(),
            &ranked,
            &fitness,
            vec![1.0; ranked.len()],
            &mut counter,
        );
        assert_eq!(out.iter().filter(|&&x| x > 0.0).count(), 1);
        assert!(out[best] > 0.0);
        // The population still evolves to full size.
        assert_eq!(pop.evolved(&fitness).unwrap().individuals().len(), 60);
    }

    /// Children made by `make_child` for the largest species, with the given rates.
    fn make_children(mutate_only: f64, interspecies: f64, n: usize) -> (Population, Vec<Parents>) {
        let cfg = LineageConfig {
            mutate_only_rate: mutate_only,
            interspecies_mating_rate: interspecies,
            survival_rate: 1.0,
            ..LineageConfig::new(2, 1)
        };
        let pop = multi_species_pop(cfg);
        let fitness = distinct_fitness(60);
        let ranked = ranked_members(&pop, &fitness);
        let survivors: Vec<&[usize]> = ranked.iter().map(|m| m.as_slice()).collect();
        let k = (0..ranked.len()).max_by_key(|&k| ranked[k].len()).unwrap();
        let mut rng = rng::from_seed(77);
        let children = (0..n)
            .map(|_| pop.make_child(k, &survivors, &fitness, &mut rng).1)
            .collect();
        (pop, children)
    }

    fn species_of(pop: &Population, id: IndividualId) -> SpeciesId {
        pop.individuals()
            .iter()
            .find(|i| i.id == id)
            .unwrap()
            .species
    }

    #[test]
    fn mutate_only_rate_controls_single_parent_children() {
        for (rate, expected) in [(0.0, 0.0), (0.25, 0.25), (1.0, 1.0)] {
            let (_, children) = make_children(rate, 0.0, 4000);
            let one = children
                .iter()
                .filter(|p| matches!(p, Parents::One(_)))
                .count();
            let fraction = one as f64 / children.len() as f64;
            assert!(
                (fraction - expected).abs() < 0.03,
                "rate {rate}: got {fraction}"
            );
        }
    }

    #[test]
    fn interspecies_mating_rate_controls_cross_species_parents() {
        for (rate, expected) in [(0.0, 0.0), (0.3, 0.3), (1.0, 1.0)] {
            let (pop, children) = make_children(0.0, rate, 4000);
            let mixed = children
                .iter()
                .filter(|p| match p {
                    Parents::Two(a, b) => species_of(&pop, *a) != species_of(&pop, *b),
                    other => panic!("unexpected {other:?}"),
                })
                .count();
            let fraction = mixed as f64 / children.len() as f64;
            assert!(
                (fraction - expected).abs() < 0.03,
                "rate {rate}: got {fraction}"
            );
        }
    }

    #[test]
    fn interspecies_mating_needs_a_second_species() {
        let cfg = LineageConfig {
            interspecies_mating_rate: 1.0,
            mutate_only_rate: 0.0,
            ..LineageConfig::new(2, 1)
        };
        let pop = Population::new(cfg.population_size(20).seed(3)).unwrap();
        assert_eq!(pop.num_species(), 1);
        let fitness = distinct_fitness(20);
        let ranked = ranked_members(&pop, &fitness);
        let survivors: Vec<&[usize]> = ranked.iter().map(|m| m.as_slice()).collect();
        let mut rng = rng::from_seed(1);
        for _ in 0..100 {
            let (_, parents) = pop.make_child(0, &survivors, &fitness, &mut rng);
            assert!(matches!(parents, Parents::Two(a, b) if a != b));
        }
    }

    /// How many crossover children have only unchanged copies of their parents' connections,
    /// and how many do not.
    fn count_crossover_children(pop: &Population, next: &Population) -> (usize, usize) {
        let (mut unmutated, mut mutated) = (0, 0);
        for ind in next.individuals() {
            let Parents::Two(a, b) = ind.parents else {
                continue;
            };
            if pop.individuals().iter().any(|p| p.id == ind.id) {
                continue; // an elite, carried over unchanged
            }
            let parents: Vec<&Individual> = pop
                .individuals()
                .iter()
                .filter(|p| p.id == a || p.id == b)
                .collect();
            let copied = ind.genome.connections().iter().all(|c| {
                parents.iter().any(|p| {
                    p.genome
                        .connections()
                        .iter()
                        .any(|q| q.innovation == c.innovation && q.weight == c.weight)
                })
            });
            if copied { unmutated += 1 } else { mutated += 1 }
        }
        (unmutated, mutated)
    }

    #[test]
    fn crossover_children_are_mutated() {
        let base = LineageConfig {
            mutate_only_rate: 0.0,
            interspecies_mating_rate: 0.0,
            survival_rate: 1.0,
            weight_mutation_rate: 1.0,
            weight_perturb_rate: 1.0,
            add_node_rate: 0.0,
            add_connection_rate: 0.0,
            ..LineageConfig::new(2, 1)
        };
        let fitness = distinct_fitness(60);

        let pop = multi_species_pop(base);
        let next = pop.evolved(&fitness).unwrap();
        let (unmutated, mutated) = count_crossover_children(&pop, &next);
        assert!(
            mutated > 20 && unmutated == 0,
            "got {unmutated} unmutated, {mutated} mutated"
        );
    }

    #[test]
    fn same_seed_same_result() {
        let a = run(11, 30);
        let b = run(11, 30);
        assert_eq!(a.state_bytes(), b.state_bytes());
        let c = run(12, 30);
        assert_ne!(a.state_bytes(), c.state_bytes());
    }

    /// Golden fixture (plan §4, test (b)). If this fails, evolution results changed: a
    /// determinism break. Only update the expected hash on purpose, and say why in the
    /// commit message (for example: a deliberate algorithm change, or an RNG crate bump).
    #[test]
    fn golden_fixture() {
        use sha2::{Digest, Sha256};
        // With the population limit, which is off by default, so that it is covered too.
        let config = LineageConfig::new(2, 1)
            .seed(2026)
            .population_stagnation_limit(Some(20));
        let pop = run_with(config, 50);
        let hash: String = Sha256::digest(pop.state_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hash, GOLDEN_HASH,
            "evolution results changed (determinism break)"
        );
    }

    /// History of this value (each change was deliberate):
    ///
    /// - `acda935a…`: the first version (Phase 3/4).
    /// - `e369a41d…`: S2, faster add-connection sampling (Phase 8). `add_connection` now
    ///   tries a few random pairs before listing all valid ones. The distribution over
    ///   valid pairs is unchanged (tests: `add_connection_is_uniform_over_the_valid_pairs`),
    ///   only the random numbers consumed differ. XOR on 1000 seeds (2000..3000), within
    ///   100 generations: 93.6% before, 94.7% after, median generation 42 both times.
    /// - `95cd3434…`: every hidden and output node uses `tanh` instead of the steepened
    ///   sigmoid, and the activation function is no longer a setting (maintainer decision,
    ///   December 2026). XOR on the same 1000 seeds, within 100 generations: 94.7% before,
    ///   100% after, median generation 42 before, 22 after.
    /// - `75f3034d…`: the species with the best fitness of the generation always reproduces,
    ///   even if it is stagnant (maintainer decision, December 2026). Before, only if every
    ///   species was. Compared on the same seeds: pole balancing 30.3 generations before,
    ///   29.5 after (405 seeds); XOR 24.4 before, 24.1 after (147 seeds).
    const GOLDEN_HASH: &str = "75f3034d9fc414c35e0036f072f67b34466979c0a59afc04834a5ebf17d59242";

    #[test]
    fn invariants_hold_over_many_generations() {
        let cfg = LineageConfig {
            add_node_rate: 0.2,
            add_connection_rate: 0.3,
            connection_toggle_rate: 0.01,
            ..LineageConfig::new(3, 2)
        };
        let mut pop = Population::new(cfg.population_size(50).seed(5)).unwrap();
        let mut seen_ids: BTreeSet<IndividualId> = BTreeSet::new();
        for g in 0..60 {
            assert_eq!(pop.individuals().len(), 50);
            assert_eq!(
                pop.species().iter().map(|s| s.members.len()).sum::<usize>(),
                50
            );
            let ids: BTreeSet<_> = pop.individuals().iter().map(|i| i.id).collect();
            assert_eq!(ids.len(), 50, "IDs are unique");
            for (pos, ind) in pop.individuals().iter().enumerate() {
                ind.genome.check_invariants();
                let s = pop.species().iter().find(|s| s.id == ind.species).unwrap();
                assert!(s.members.contains(&pos));
                match ind.parents {
                    Parents::None => {
                        assert!(ind.id < 50, "only generation-0 individuals have no parents")
                    }
                    Parents::One(p) => assert!(seen_ids.contains(&p)),
                    Parents::Two(a, b) => {
                        assert!(a != b && seen_ids.contains(&a) && seen_ids.contains(&b))
                    }
                }
            }
            seen_ids.extend(ids);
            // Mixed signs, ties and zeros.
            let f: Vec<f64> = (0..50).map(|i| ((i * 7 + g) % 11) as f64 - 5.0).collect();
            pop.evolve(&f).unwrap();
        }
    }

    #[test]
    fn edge_case_fitness_never_panics() {
        let mut pop =
            Population::new(LineageConfig::new(2, 2).population_size(30).seed(3)).unwrap();
        let arrays = [
            vec![0.0; 30],
            vec![-1e300; 30],
            (0..30).map(|i| -(i as f64)).collect(),
            (0..30)
                .map(|i| if i == 0 { 1e308 } else { -1e308 })
                .collect::<Vec<_>>(),
        ];
        for _ in 0..10 {
            for f in &arrays {
                pop.evolve(f).unwrap();
                assert_eq!(pop.size(), 30);
            }
        }
    }

    #[test]
    fn bad_fitness_is_rejected_and_leaves_population_unchanged() {
        let mut pop =
            Population::new(LineageConfig::new(2, 1).population_size(10).seed(1)).unwrap();
        let before = pop.state_bytes();
        assert_eq!(
            pop.evolve(&[1.0; 9]),
            Err(TyrosineError::FitnessLength {
                expected: 10,
                actual: 9
            })
        );
        let mut f = vec![1.0; 10];
        f[4] = f64::NAN;
        assert!(matches!(
            pop.evolve(&f),
            Err(TyrosineError::NonFiniteFitness { position: 4, .. })
        ));
        f[4] = f64::NEG_INFINITY;
        assert!(pop.evolve(&f).is_err());
        assert_eq!(pop.state_bytes(), before);
    }

    #[test]
    fn refuses_no_outputs_or_no_individuals() {
        assert!(Population::new(LineageConfig::new(2, 0).population_size(5).seed(1)).is_err());
        assert!(Population::new(LineageConfig::new(2, 1).population_size(0).seed(1)).is_err());
    }

    #[test]
    fn initial_population_is_one_species_and_tiny_populations_work() {
        let pop = Population::new(LineageConfig::new(2, 1).population_size(150).seed(1)).unwrap();
        assert_eq!(
            pop.num_species(),
            1,
            "fully connected genomes with small weights are compatible"
        );
        let mut one = Population::new(LineageConfig::new(1, 1).population_size(1).seed(1)).unwrap();
        for _ in 0..5 {
            one.evolve(&[1.0]).unwrap();
        }
    }

    #[test]
    fn elites_keep_their_id() {
        let mut pop =
            Population::new(LineageConfig::new(2, 1).population_size(40).seed(2)).unwrap();
        let f: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let best = pop.individuals()[39].id;
        pop.evolve(&f).unwrap();
        let carried = pop
            .individuals()
            .iter()
            .find(|i| i.id == best)
            .expect("champion survives");
        assert_eq!(carried.parents, Parents::None);
    }
}
