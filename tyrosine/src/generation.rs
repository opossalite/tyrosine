// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Generations: the one a lineage is evaluating, and the ones it has evaluated.
//!
//! A [`Generation`] owns the population it describes, so the current generation of a
//! lineage is not a copy: [`Lineage::current`](crate::Lineage::current) returns a
//! reference to the population that will be evolved.

use std::ops::Index;

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;
use crate::network::Network;
use crate::population::{Allocation, IndividualId, Parents, Population};
use crate::species::SpeciesId;
use crate::views::{GenerationInfo, GenomeView, IndividualView, SpeciesStats, SpeciesView};

/// What evaluating a generation showed: returned by
/// [`Lineage::evolve`](crate::Lineage::evolve) and kept with every evaluated generation
/// ([`Generation::summary`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenerationSummary {
    /// The generation number.
    pub generation: u64,
    /// The highest fitness.
    pub best_fitness: f64,
    /// The mean fitness.
    pub mean_fitness: f64,
    /// The number of species.
    pub num_species: usize,
    /// The species with the highest [`share`](SpeciesView::share), the mean rank score
    /// that fitness sharing rewards; on a tie, the oldest of them.
    pub best_species: SpeciesId,
    /// The individual with the highest fitness; on a tie, the one at the lowest position.
    pub best_id: IndividualId,
    /// Its position.
    pub best_position: usize,
    /// A copy of its network, to keep or to draw.
    pub best: Network,
}

/// One generation of a lineage: its individuals and species, and for an evaluated
/// generation, their fitness and the [`GenerationSummary`].
///
/// Indexing gives the network at a position, and iterating a `&Generation` gives every
/// network in position order:
///
/// ```
/// use tyrosine::{LineageConfig, Project};
///
/// let project = Project::temporary().unwrap();
/// let lineage = project.create_lineage("walker", LineageConfig::new(2, 1).population_size(10)).unwrap();
/// let outputs = lineage.current()[3].activate(&[1.0, 0.0]);
/// for network in lineage.current() {
///     network.activate(&[0.0, 1.0]);
/// }
/// # assert_eq!(outputs.len(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct Generation {
    population: Population,
    /// `None` for the current generation.
    fitness: Option<Vec<f64>>,
    species: Vec<SpeciesView>,
    summary: Option<GenerationSummary>,
}

impl Generation {
    /// The generation a lineage is evaluating.
    pub(crate) fn current(population: Population) -> Generation {
        let species = population
            .species()
            .iter()
            .map(|s| SpeciesView::from_species(s, None))
            .collect();
        Generation {
            population,
            fitness: None,
            species,
            summary: None,
        }
    }

    /// An evaluated generation, from the population as it was evaluated and its fitness.
    pub(crate) fn evaluated(
        population: Population,
        fitness: Vec<f64>,
    ) -> Result<Generation, TyrosineError> {
        let allocation = population.allocation(&fitness)?;
        let summary = summarize(&population, &fitness, &allocation);
        let species = allocation
            .species
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let total: f64 = s.members.iter().map(|&m| fitness[m]).sum();
                let stats = SpeciesStats {
                    mean_fitness: total / s.members.len() as f64,
                    share: allocation.shares[k],
                    offspring: allocation.slots[k] as u32,
                };
                SpeciesView::from_species(s, Some(stats))
            })
            .collect();
        Ok(Generation {
            population,
            fitness: Some(fitness),
            species,
            summary: Some(summary),
        })
    }

    pub(crate) fn population(&self) -> &Population {
        &self.population
    }

    /// The generation number, starting at 0.
    pub fn number(&self) -> u64 {
        self.population.generation()
    }

    /// The number of individuals: the population size.
    pub fn len(&self) -> usize {
        self.population.size()
    }

    /// Always `false`: a population has at least one individual.
    pub fn is_empty(&self) -> bool {
        self.population.size() == 0
    }

    /// The network at `position`, or `None` if there is none. `generation[position]` is
    /// the same, but panics instead.
    pub fn network(&self, position: usize) -> Option<&Network> {
        self.population
            .individuals()
            .get(position)
            .map(|i| &i.network)
    }

    /// Every network, in position order.
    pub fn networks(&self) -> Networks<'_> {
        Networks(self.population.individuals().iter())
    }

    /// The individual at `position`, or `None` if there is none.
    pub fn individual(&self, position: usize) -> Option<Individual<'_>> {
        self.population
            .individuals()
            .get(position)
            .map(|_| self.individual_at(position))
    }

    /// Every individual, in position order.
    pub fn individuals(&self) -> impl ExactSizeIterator<Item = Individual<'_>> {
        (0..self.len()).map(|position| self.individual_at(position))
    }

    fn individual_at(&self, position: usize) -> Individual<'_> {
        let member = &self.population.individuals()[position];
        Individual {
            id: member.id,
            position,
            parents: member.parents,
            species: member.species,
            fitness: self.fitness.as_ref().map(|f| f[position]),
            genome: &member.genome,
            network: &member.network,
        }
    }

    /// The species, oldest first.
    pub fn species(&self) -> &[SpeciesView] {
        &self.species
    }

    /// The species with this ID, if it is in this generation.
    pub fn species_by_id(&self, id: SpeciesId) -> Option<&SpeciesView> {
        self.species.iter().find(|s| s.id == id)
    }

    /// What evaluating this generation showed. `None` for the current generation.
    pub fn summary(&self) -> Option<&GenerationSummary> {
        self.summary.as_ref()
    }

    /// The individual with the highest fitness (see [`GenerationSummary::best_id`]).
    /// `None` for the current generation.
    pub fn best(&self) -> Option<Individual<'_>> {
        let position = self.summary.as_ref()?.best_position;
        Some(self.individual_at(position))
    }

    /// Every individual, highest fitness first; on a tie, the one at the lower position
    /// first, so `ranked()[0]` is [`best`](Generation::best). `None` for the current
    /// generation.
    pub fn ranked(&self) -> Option<Vec<Individual<'_>>> {
        let fitness = self.fitness.as_ref()?;
        let mut ranked: Vec<Individual<'_>> = self.individuals().collect();
        // A stable sort keeps position order among equal fitness.
        ranked.sort_by(|a, b| fitness[b.position].total_cmp(&fitness[a.position]));
        Some(ranked)
    }

    /// The first `count` individuals of [`ranked`](Generation::ranked): the champions.
    /// All of them if `count` is at least the population size. `None` for the current
    /// generation.
    pub fn champions(&self, count: usize) -> Option<Vec<Individual<'_>>> {
        let mut ranked = self.ranked()?;
        ranked.truncate(count);
        Some(ranked)
    }

    /// The generation as plain data, without genomes and with no network except the
    /// best one in the summary.
    pub fn info(&self) -> GenerationInfo {
        GenerationInfo {
            number: self.number(),
            summary: self.summary.clone(),
            individuals: self.individuals().map(|i| i.info()).collect(),
            species: self.species.clone(),
        }
    }
}

impl Index<usize> for Generation {
    type Output = Network;

    /// The network at `position`.
    ///
    /// # Panics
    ///
    /// If there is no individual at `position`, like indexing a slice.
    fn index(&self, position: usize) -> &Network {
        &self.population.individuals()[position].network
    }
}

impl<'a> IntoIterator for &'a Generation {
    type Item = &'a Network;
    type IntoIter = Networks<'a>;

    fn into_iter(self) -> Networks<'a> {
        self.networks()
    }
}

/// The networks of a generation, in position order: see [`Generation::networks`].
#[derive(Debug, Clone)]
pub struct Networks<'a>(std::slice::Iter<'a, crate::population::Individual>);

impl<'a> Iterator for Networks<'a> {
    type Item = &'a Network;

    fn next(&mut self) -> Option<&'a Network> {
        self.0.next().map(|i| &i.network)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl ExactSizeIterator for Networks<'_> {}

/// One member of a [`Generation`]. A cheap handle that borrows from the generation.
#[derive(Debug, Clone, Copy)]
pub struct Individual<'a> {
    id: IndividualId,
    position: usize,
    parents: Parents,
    species: SpeciesId,
    fitness: Option<f64>,
    genome: &'a crate::genome::Genome,
    network: &'a Network,
}

impl<'a> Individual<'a> {
    /// The individual's ID, unique within the lineage. Elites carried over unchanged
    /// keep their ID from generation to generation.
    pub fn id(&self) -> IndividualId {
        self.id
    }

    /// The individual's position in the population.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The individuals this one was produced from.
    pub fn parents(&self) -> Parents {
        self.parents
    }

    /// The species the individual belongs to in this generation.
    pub fn species(&self) -> SpeciesId {
        self.species
    }

    /// The individual's fitness: `None` in the current generation, which has not been
    /// evaluated yet, and always set in an evaluated one.
    pub fn fitness(&self) -> Option<f64> {
        self.fitness
    }

    /// The individual's network.
    pub fn network(&self) -> &'a Network {
        self.network
    }

    /// The individual's genome: its nodes and connection genes. Built when asked for.
    pub fn genome(&self) -> GenomeView {
        GenomeView::from_genome(self.genome)
    }

    /// The individual as plain data.
    pub fn info(&self) -> IndividualView {
        IndividualView {
            id: self.id,
            position: self.position,
            parents: self.parents,
            species: self.species,
            fitness: self.fitness,
        }
    }
}

/// The highest and the mean fitness. Summed in position order, so the mean is the same
/// everywhere.
pub(crate) fn best_and_mean(fitness: &[f64]) -> (f64, f64) {
    let best = fitness.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = fitness.iter().sum::<f64>() / fitness.len() as f64;
    (best, mean)
}

/// The summary of `population` evaluated with `fitness`.
fn summarize(
    population: &Population,
    fitness: &[f64],
    allocation: &Allocation,
) -> GenerationSummary {
    let (best_fitness, mean_fitness) = best_and_mean(fitness);
    let best_position = fitness
        .iter()
        .position(|&f| f == best_fitness)
        .expect("a population is never empty");
    // Species are oldest first, so keeping the first of equal shares picks the oldest.
    let mut best_species = 0;
    for (k, share) in allocation.shares.iter().enumerate() {
        if *share > allocation.shares[best_species] {
            best_species = k;
        }
    }
    let best = &population.individuals()[best_position];
    GenerationSummary {
        generation: population.generation(),
        best_fitness,
        mean_fitness,
        num_species: allocation.species.len(),
        best_species: allocation.species[best_species].id,
        best_id: best.id,
        best_position,
        best: best.network.clone(),
    }
}

/// [`summarize`], for a population that is about to be evolved with valid `fitness`.
pub(crate) fn summary_of(
    population: &Population,
    fitness: &[f64],
) -> Result<GenerationSummary, TyrosineError> {
    let allocation = population.allocation(fitness)?;
    Ok(summarize(population, fitness, &allocation))
}
