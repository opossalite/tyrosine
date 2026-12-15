// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The population and the generation loop.

use serde::{Deserialize, Serialize};

use crate::config::NeatConfig;
use crate::error::TyrosineError;
use crate::genome::Genome;
use crate::innovation::InnovationTracker;
use crate::network::Network;
use crate::persist::v1;
use crate::rng::{self, Rng};
use crate::selection::{apportion, rank_scores};
use crate::species::{Species, SpeciesId};

fn genome_record(genome: &Genome) -> v1::GenomeRecord {
    let (hidden_nodes, connections) = genome.to_record();
    v1::GenomeRecord {
        hidden_nodes,
        connections,
    }
}

/// Identifies an individual within a run. An ID always refers to one unchanging genome:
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
    #[allow(dead_code, reason = "read by the inspection views planned for Phase 5")]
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

/// A population of evolving networks.
///
/// The population has a fixed order within a generation: position `i` always refers to
/// the same individual until the next call to [`Population::evolve`]. Individuals of the
/// same species are next to each other.
///
/// Evolution is deterministic: the same seed, configuration and sequence of fitness
/// arrays always produce the same populations.
#[derive(Debug, Clone)]
pub struct Population {
    config: NeatConfig,
    num_inputs: u32,
    num_outputs: u32,
    size: usize,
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
}

impl Population {
    /// Create generation 0: `size` random genomes with `num_inputs` inputs (plus a bias)
    /// and `num_outputs` outputs.
    pub fn new(
        num_inputs: usize,
        num_outputs: usize,
        size: usize,
        seed: u64,
        config: NeatConfig,
    ) -> Result<Self, TyrosineError> {
        config.validate()?;
        if size == 0 {
            return Err(TyrosineError::InvalidConfig(
                "population size must be at least 1".into(),
            ));
        }
        if num_outputs == 0 {
            return Err(TyrosineError::InvalidConfig(
                "a network needs at least one output".into(),
            ));
        }
        let (num_inputs, num_outputs) =
            match (u32::try_from(num_inputs), u32::try_from(num_outputs)) {
                (Ok(i), Ok(o)) if i.checked_add(o).is_some_and(|s| s < u32::MAX / 2) => (i, o),
                _ => {
                    return Err(TyrosineError::InvalidConfig(
                        "too many inputs or outputs".into(),
                    ));
                }
            };

        let mut rng = rng::from_seed(seed);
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
            config,
            num_inputs,
            num_outputs,
            size,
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
        Ok(population)
    }

    /// The number of individuals.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The current generation number, starting at 0.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The number of species in the current generation.
    pub fn num_species(&self) -> usize {
        self.species.len()
    }

    /// The configuration this population evolves with.
    pub fn config(&self) -> &NeatConfig {
        &self.config
    }

    /// The compiled network of the individual at `position`.
    pub fn network(&self, position: usize) -> Result<&Network, TyrosineError> {
        self.individuals.get(position).map(|i| &i.network).ok_or(
            TyrosineError::PositionOutOfRange {
                position,
                size: self.size,
            },
        )
    }

    /// Activate the individual at `position` on one input vector.
    pub fn activate(&self, position: usize, inputs: &[f64]) -> Result<Vec<f64>, TyrosineError> {
        self.network(position)?.activate(inputs)
    }

    /// Evolve to the next generation, given one finite fitness value per individual in
    /// population order. Higher is better; negative values are allowed.
    ///
    /// On error, the population is unchanged.
    pub fn evolve(&mut self, fitness: &[f64]) -> Result<(), TyrosineError> {
        *self = self.evolved(fitness)?;
        Ok(())
    }

    pub(crate) fn validate_fitness(&self, fitness: &[f64]) -> Result<(), TyrosineError> {
        if fitness.len() != self.size {
            return Err(TyrosineError::FitnessLength {
                expected: self.size,
                actual: fitness.len(),
            });
        }
        if let Some((position, &value)) = fitness.iter().enumerate().find(|(_, f)| !f.is_finite()) {
            return Err(TyrosineError::NonFiniteFitness { position, value });
        }
        Ok(())
    }

    /// The next generation, computed without changing `self` (plan §2.6, step 2).
    pub(crate) fn evolved(&self, fitness: &[f64]) -> Result<Population, TyrosineError> {
        self.validate_fitness(fitness)?;
        let config = &self.config;
        let generation = self.generation;
        let mut rng = self.rng.clone();
        let mut innovations = self.innovations.clone();
        let mut next_individual_id = self.next_individual_id;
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
        let shares = self.apply_stagnation(
            &species,
            &ranked,
            fitness,
            shares,
            &mut last_improved_generation,
        );
        let slots = apportion(&shares, self.size);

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
                let n = ((config.survival_threshold * members.len() as f64).ceil() as usize)
                    .clamp(1, members.len());
                &members[..n]
            })
            .collect();
        let mut offspring: Vec<Offspring> = Vec::with_capacity(self.size);
        for (k, &count) in slots.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let members = &ranked[k];
            let mut remaining = count;

            if members.len() > config.elitism_min_size {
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
        debug_assert_eq!(offspring.len(), self.size);

        let mut next = Population {
            config: self.config.clone(),
            num_inputs: self.num_inputs,
            num_outputs: self.num_outputs,
            size: self.size,
            generation: generation + 1,
            rng,
            innovations,
            next_species_id: self.next_species_id,
            next_individual_id,
            individuals: Vec::new(),
            species: Vec::new(),
            best_fitness,
            last_improved_generation,
        };
        let (individuals, species) = next.speciate(offspring, species, generation + 1);
        next.individuals = individuals;
        next.species = species;
        Ok(next)
    }

    /// Zero the shares of species that may not reproduce because of stagnation (\[P1\],
    /// \[P2\]). If the whole population has stagnated, only the two species with the best
    /// fitness this generation reproduce, and the population's stagnation counter
    /// restarts. At least one species always reproduces.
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

        let population_stagnant = config.population_stagnation_limit > 0
            && generation - *last_improved_generation >= config.population_stagnation_limit;
        let eligible: Vec<bool> = if population_stagnant {
            *last_improved_generation = generation;
            let top: Vec<usize> = by_best.iter().take(2).copied().collect();
            (0..species.len()).map(|k| top.contains(&k)).collect()
        } else {
            species
                .iter()
                .map(|s| {
                    config.species_stagnation_limit == 0
                        || generation - s.last_improved_generation < config.species_stagnation_limit
                })
                .collect()
        };

        if eligible.iter().any(|&e| e) {
            for (share, e) in shares.iter_mut().zip(eligible) {
                if !e {
                    *share = 0.0;
                }
            }
        } else {
            for (k, share) in shares.iter_mut().enumerate() {
                if k != by_best[0] {
                    *share = 0.0;
                }
            }
        }
        shares
    }

    /// Produce one non-elite child for species `k` (\[P2\]): a mutated copy of one
    /// survivor (always, if the species has a single survivor, otherwise with
    /// probability `mutate_only_rate`), or a crossover child of two survivors. With
    /// probability `interspecies_mating_rate`, the second parent comes from another
    /// species. The caller mutates the child.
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
                    < self.config.compatibility_threshold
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

        let mut individuals = Vec::with_capacity(self.size);
        let mut kept = Vec::new();
        for (mut s, bucket) in species.into_iter().zip(buckets) {
            if bucket.is_empty() {
                continue;
            }
            for o in bucket {
                s.members.push(individuals.len());
                let network = o
                    .network
                    .unwrap_or_else(|| Network::from_genome(&o.genome, self.config.activation));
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
    pub(crate) fn to_state(&self) -> v1::PopulationState {
        let (key, stream, word_pos) = rng::save(&self.rng);
        let (next_innovation, next_node_id, connections, splits) = self.innovations.to_record();
        v1::PopulationState {
            generation: self.generation,
            rng: v1::RngState {
                seed: key,
                stream,
                word_pos_high: (word_pos >> 64) as u64,
                word_pos_low: word_pos as u64,
            },
            innovations: v1::InnovationState {
                next_innovation,
                next_node_id,
                connections,
                splits,
            },
            next_species_id: self.next_species_id,
            next_individual_id: self.next_individual_id,
            best_fitness: self.best_fitness,
            last_improved_generation: self.last_improved_generation,
            individuals: self
                .individuals
                .iter()
                .map(|i| v1::IndividualRecord {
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
                .map(|s| v1::SpeciesRecord {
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

    /// Rebuild a population from its stored form, checking that it is consistent.
    pub(crate) fn from_state(
        config: NeatConfig,
        num_inputs: u32,
        num_outputs: u32,
        size: usize,
        state: &v1::PopulationState,
    ) -> Result<Population, String> {
        config.validate().map_err(|e| e.to_string())?;
        if state.individuals.len() != size {
            return Err(format!(
                "expected {size} individuals, found {}",
                state.individuals.len()
            ));
        }
        let genome = |r: &v1::GenomeRecord| {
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
            let network = Network::from_genome(&genome, config.activation);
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

        let i = &state.innovations;
        let word_pos = ((state.rng.word_pos_high as u128) << 64) | state.rng.word_pos_low as u128;
        Ok(Population {
            config,
            num_inputs,
            num_outputs,
            size,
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
        })
    }

    #[cfg(test)]
    pub(crate) fn individuals(&self) -> &[Individual] {
        &self.individuals
    }

    #[cfg(test)]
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
                let out = pop.activate(i, &[0.3, -0.7]).unwrap();
                out[0] * 10.0 - 4.0 // spans negative and positive values
            })
            .collect()
    }

    fn run(seed: u64, generations: usize) -> Population {
        let mut pop = Population::new(2, 1, 60, seed, NeatConfig::default()).unwrap();
        for _ in 0..generations {
            let f = fitness_of(&pop);
            pop.evolve(&f).unwrap();
        }
        pop
    }

    #[test]
    fn state_round_trip_continues_identically() {
        let mut pop = run(4, 12);
        let state = pop.to_state();
        let bytes = rmp_serde::to_vec(&state).unwrap();
        let decoded: v1::PopulationState = rmp_serde::from_slice(&bytes).unwrap();
        let mut copy = Population::from_state(NeatConfig::default(), 2, 1, 60, &decoded).unwrap();
        assert_eq!(copy.state_bytes(), pop.state_bytes());
        for _ in 0..5 {
            let f = fitness_of(&pop);
            pop.evolve(&f).unwrap();
            copy.evolve(&f).unwrap();
        }
        assert_eq!(copy.state_bytes(), pop.state_bytes());
    }

    #[test]
    fn corrupt_state_is_rejected() {
        let pop = run(4, 3);
        let mut state = pop.to_state();
        state.individuals[0]
            .genome
            .connections
            .push((u64::MAX, 3, 1, 1.0, true)); // targets an input
        assert!(Population::from_state(NeatConfig::default(), 2, 1, 60, &state).is_err());
        let mut state = pop.to_state();
        state.species[0].members.push(0); // repeated member
        assert!(Population::from_state(NeatConfig::default(), 2, 1, 60, &state).is_err());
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
        let pop = run(2026, 50);
        let hash: String = Sha256::digest(pop.state_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hash, GOLDEN_HASH,
            "evolution results changed (determinism break)"
        );
    }

    const GOLDEN_HASH: &str = "acda935a08fa0d84fb133ac88de251963b14c117bd4aa2be0767bb6f9c3e0b82";

    #[test]
    fn invariants_hold_over_many_generations() {
        let cfg = NeatConfig {
            add_node_rate: 0.2,
            add_connection_rate: 0.3,
            toggle_enable_rate: 0.01,
            ..NeatConfig::default()
        };
        let mut pop = Population::new(3, 2, 50, 5, cfg).unwrap();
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
        let mut pop = Population::new(2, 2, 30, 3, NeatConfig::default()).unwrap();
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
        let mut pop = Population::new(2, 1, 10, 1, NeatConfig::default()).unwrap();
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
    fn errors_for_bad_positions_and_inputs() {
        let pop = Population::new(2, 1, 5, 1, NeatConfig::default()).unwrap();
        assert_eq!(
            pop.activate(5, &[0.0, 0.0]),
            Err(TyrosineError::PositionOutOfRange {
                position: 5,
                size: 5
            })
        );
        assert_eq!(
            pop.activate(0, &[0.0]),
            Err(TyrosineError::InputLength {
                expected: 2,
                actual: 1
            })
        );
        assert!(Population::new(2, 0, 5, 1, NeatConfig::default()).is_err());
        assert!(Population::new(2, 1, 0, 1, NeatConfig::default()).is_err());
    }

    #[test]
    fn initial_population_is_one_species_and_tiny_populations_work() {
        let pop = Population::new(2, 1, 150, 1, NeatConfig::default()).unwrap();
        assert_eq!(
            pop.num_species(),
            1,
            "fully connected genomes with small weights are compatible"
        );
        let mut one = Population::new(1, 1, 1, 1, NeatConfig::default()).unwrap();
        for _ in 0..5 {
            one.evolve(&[1.0]).unwrap();
        }
    }

    #[test]
    fn elites_keep_their_id() {
        let mut pop = Population::new(2, 1, 40, 2, NeatConfig::default()).unwrap();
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
