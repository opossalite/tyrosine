// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Evolutionary hyper-parameters.
//!
//! Defaults follow the NEAT papers. \[P1\] is Stanley & Miikkulainen, *Efficient Evolution
//! of Neural Network Topologies* (CEC 2002); \[P2\] is *Evolving Neural Networks through
//! Augmenting Topologies* (Evolutionary Computation 10(2), 2002). Values marked \[P2\] come
//! from the journal paper because \[P1\] does not give them.

use serde::{Deserialize, Serialize};

use crate::error::TyrosineError;

/// The activation function applied by every hidden and output node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Activation {
    /// `1 / (1 + e^(-4.9x))`, the steepened sigmoid from \[P2\].
    SteepSigmoid,
    /// `1 / (1 + e^(-x))`.
    Sigmoid,
    /// `tanh(x)`.
    Tanh,
    /// `max(0, x)`.
    Relu,
    /// `x`.
    Identity,
}

impl Activation {
    /// Apply the function. Uses `libm`, so the result is identical on every platform.
    pub fn apply(self, x: f64) -> f64 {
        match self {
            Activation::SteepSigmoid => 1.0 / (1.0 + libm::exp(-4.9 * x)),
            Activation::Sigmoid => 1.0 / (1.0 + libm::exp(-x)),
            Activation::Tanh => libm::tanh(x),
            Activation::Relu => {
                if x > 0.0 {
                    x
                } else {
                    0.0
                }
            }
            Activation::Identity => x,
        }
    }
}

/// How the genomes of generation 0 are connected.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum InitialConnectivity {
    /// The bias and every input connect to every output (\[P2\]).
    Full,
    /// Each bias/input → output connection exists with the given probability.
    Partial(f64),
    /// No connections at all.
    None,
}

/// All hyper-parameters of the NEAT algorithm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NeatConfig {
    // --- Speciation ---
    /// c1 in the compatibility distance: weight of excess genes. \[P1\]: 1.0.
    pub excess_coefficient: f64,
    /// c2: weight of disjoint genes. \[P1\]: 1.0.
    pub disjoint_coefficient: f64,
    /// c3: weight of the mean weight difference of matching genes. \[P1\]: 0.4.
    pub weight_coefficient: f64,
    /// δt: genomes closer than this belong to the same species. \[P1\]: 3.0. With
    /// `target_species` set, this is only the starting value.
    pub compatibility_threshold: f64,
    /// Aim for this many species by adjusting the compatibility threshold after every
    /// generation: up by `compatibility_threshold_step` when there are more species, down
    /// when there are fewer (not below `min_compatibility_threshold`). The current
    /// threshold is saved with each generation. `None` (the default) keeps the threshold
    /// fixed, as in \[P1\]. Not in the papers; NEAT implementations commonly offer it.
    pub target_species: Option<u32>,
    /// How far the threshold moves per generation when `target_species` is set.
    pub compatibility_threshold_step: f64,
    /// The lowest threshold `target_species` may lead to.
    pub min_compatibility_threshold: f64,
    /// If the larger genome has fewer connection genes than this, the normaliser N is 1
    /// (\[P2\]: 20). Set to 0 to always normalise by the larger genome's size.
    pub small_genome_threshold: usize,

    // --- Initial population ---
    /// How generation 0 is connected. \[P2\]: fully connected.
    pub initial_connectivity: InitialConnectivity,
    /// New weights (initial, replaced, and new links) are drawn uniformly from
    /// `[-weight_init_range, weight_init_range)`. Not given by the papers; tuned on XOR.
    pub weight_init_range: f64,

    // --- Mutation ---
    /// Chance per genome that its weights are mutated. \[P2\]: 0.8.
    pub weight_mutation_rate: f64,
    /// When weights are mutated, the chance per connection of a uniform perturbation;
    /// otherwise the weight is replaced. \[P2\]: 0.9.
    pub weight_perturb_rate: f64,
    /// Perturbations are drawn uniformly from `[-weight_perturb_power, weight_perturb_power)`.
    /// Not given by the papers; tuned on XOR (the original NEAT code used 2.5).
    pub weight_perturb_power: f64,
    /// Weights are clamped to `[-weight_limit, weight_limit]` after every change.
    /// Not in the papers; it stops weights from drifting into permanent saturation.
    /// Tuned on XOR.
    pub weight_limit: f64,
    /// Chance per genome of an add-node mutation. \[P1\] (population 150): 0.03.
    pub add_node_rate: f64,
    /// Chance per genome of an add-connection mutation. \[P1\] (population 150): 0.05.
    pub add_connection_rate: f64,
    /// Chance per connection that its enabled flag is flipped. Not in the papers; 0 disables it.
    pub toggle_enable_rate: f64,

    // --- Reproduction ---
    /// When a matching gene is disabled in either parent, the chance that the child's
    /// copy is disabled too. \[P2\]: 0.75.
    pub disable_inherit_rate: f64,
    /// Whether crossover children are also mutated. Mutated copies of a single parent
    /// (`mutate_only_rate`) are always mutated. \[P2\] mutates every offspring.
    pub mutate_crossover_offspring: bool,
    /// Chance that an offspring is a mutated copy of one parent instead of a crossover
    /// child (when its species has two or more survivors). \[P2\]: 0.25.
    pub mutate_only_rate: f64,
    /// Chance that a crossover partner comes from another species. \[P2\]: 0.001.
    pub interspecies_mating_rate: f64,
    /// A species whose best fitness has not improved for this many generations gets no
    /// offspring. \[P2\]: 15. 0 disables the rule.
    pub species_stagnation_limit: u64,
    /// If the best fitness of the whole population has not improved for this many
    /// generations, only the two best species reproduce. \[P1\]: 20. 0 disables the rule.
    pub population_stagnation_limit: u64,
    /// Fraction of each species (best first) allowed to reproduce. At least one member
    /// always survives.
    pub survival_threshold: f64,
    /// The champion of a species with more than this many members is copied unchanged
    /// into the next generation. \[P2\]: 5.
    pub elitism_min_size: usize,

    // --- Network ---
    /// The activation function of hidden and output nodes. \[P2\]: steepened sigmoid.
    pub activation: Activation,
}

impl Default for NeatConfig {
    fn default() -> Self {
        NeatConfig {
            excess_coefficient: 1.0,
            disjoint_coefficient: 1.0,
            weight_coefficient: 0.4,
            compatibility_threshold: 3.0,
            target_species: None,
            compatibility_threshold_step: 0.3,
            min_compatibility_threshold: 0.3,
            small_genome_threshold: 20,
            initial_connectivity: InitialConnectivity::Full,
            weight_init_range: 2.0,
            weight_mutation_rate: 0.8,
            weight_perturb_rate: 0.9,
            weight_perturb_power: 3.0,
            weight_limit: 5.0,
            add_node_rate: 0.03,
            add_connection_rate: 0.05,
            toggle_enable_rate: 0.0,
            disable_inherit_rate: 0.75,
            mutate_crossover_offspring: true,
            mutate_only_rate: 0.25,
            interspecies_mating_rate: 0.001,
            species_stagnation_limit: 15,
            population_stagnation_limit: 20,
            survival_threshold: 0.2,
            elitism_min_size: 5,
            activation: Activation::SteepSigmoid,
        }
    }
}

impl NeatConfig {
    /// Read a configuration from TOML text.
    ///
    /// Settings that are missing keep their default values, so an empty string gives
    /// [`NeatConfig::default`]. Unknown settings are an error (a misspelled name must not
    /// be silently ignored), and so is any value that [`NeatConfig::validate`] rejects.
    /// Names are the field names of this struct:
    ///
    /// ```
    /// use tyrosine::{Activation, InitialConnectivity, NeatConfig};
    ///
    /// let config = NeatConfig::from_toml_str(
    ///     r#"
    ///     compatibility_threshold = 4.0
    ///     activation = "Tanh"
    ///     initial_connectivity = { Partial = 0.5 }
    ///     "#,
    /// )
    /// .unwrap();
    /// assert_eq!(config.compatibility_threshold, 4.0);
    /// assert_eq!(config.activation, Activation::Tanh);
    /// assert_eq!(config.initial_connectivity, InitialConnectivity::Partial(0.5));
    /// assert_eq!(config.add_node_rate, NeatConfig::default().add_node_rate);
    /// ```
    pub fn from_toml_str(text: &str) -> Result<NeatConfig, TyrosineError> {
        let table: toml::Table = text
            .parse()
            .map_err(|e| TyrosineError::InvalidConfig(format!("not valid TOML: {e}")))?;
        NeatConfig::from_toml_table(table)
    }

    pub(crate) fn from_toml_table(table: toml::Table) -> Result<NeatConfig, TyrosineError> {
        // The names of all settings, taken from the struct itself so they cannot drift.
        // Every optional setting is filled in, because TOML has no way to write `None`.
        let all_set = NeatConfig {
            target_species: Some(1),
            ..NeatConfig::default()
        };
        let known =
            toml::Table::try_from(all_set).expect("the configuration is representable as TOML");
        if let Some(name) = table.keys().find(|k| !known.contains_key(*k)) {
            return Err(TyrosineError::InvalidConfig(format!(
                "unknown setting `{name}`"
            )));
        }
        let config: NeatConfig = table
            .try_into()
            .map_err(|e| TyrosineError::InvalidConfig(e.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    /// Check that every value is in range.
    pub fn validate(&self) -> Result<(), TyrosineError> {
        fn non_negative(name: &str, v: f64) -> Result<(), TyrosineError> {
            if v.is_finite() && v >= 0.0 {
                Ok(())
            } else {
                Err(TyrosineError::InvalidConfig(format!(
                    "{name} must be finite and >= 0, got {v}"
                )))
            }
        }
        fn positive(name: &str, v: f64) -> Result<(), TyrosineError> {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(TyrosineError::InvalidConfig(format!(
                    "{name} must be finite and > 0, got {v}"
                )))
            }
        }
        fn probability(name: &str, v: f64) -> Result<(), TyrosineError> {
            if (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(TyrosineError::InvalidConfig(format!(
                    "{name} must be in [0, 1], got {v}"
                )))
            }
        }

        non_negative("excess_coefficient", self.excess_coefficient)?;
        non_negative("disjoint_coefficient", self.disjoint_coefficient)?;
        non_negative("weight_coefficient", self.weight_coefficient)?;
        positive("compatibility_threshold", self.compatibility_threshold)?;
        if self.target_species == Some(0) {
            return Err(TyrosineError::InvalidConfig(
                "target_species must be at least 1".into(),
            ));
        }
        positive(
            "compatibility_threshold_step",
            self.compatibility_threshold_step,
        )?;
        positive(
            "min_compatibility_threshold",
            self.min_compatibility_threshold,
        )?;
        if let InitialConnectivity::Partial(p) = self.initial_connectivity {
            probability("initial_connectivity", p)?;
        }
        positive("weight_init_range", self.weight_init_range)?;
        probability("weight_mutation_rate", self.weight_mutation_rate)?;
        probability("weight_perturb_rate", self.weight_perturb_rate)?;
        non_negative("weight_perturb_power", self.weight_perturb_power)?;
        if self.weight_limit.is_nan() || self.weight_limit <= 0.0 {
            return Err(TyrosineError::InvalidConfig(format!(
                "weight_limit must be > 0, got {}",
                self.weight_limit
            )));
        }
        probability("add_node_rate", self.add_node_rate)?;
        probability("add_connection_rate", self.add_connection_rate)?;
        probability("toggle_enable_rate", self.toggle_enable_rate)?;
        probability("disable_inherit_rate", self.disable_inherit_rate)?;
        probability("mutate_only_rate", self.mutate_only_rate)?;
        probability("interspecies_mating_rate", self.interspecies_mating_rate)?;
        if !(self.survival_threshold > 0.0 && self.survival_threshold <= 1.0) {
            return Err(TyrosineError::InvalidConfig(format!(
                "survival_threshold must be in (0, 1], got {}",
                self.survival_threshold
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        NeatConfig::default().validate().unwrap();
    }

    #[test]
    fn rejects_bad_values() {
        let cfg = NeatConfig {
            add_node_rate: 1.5,
            ..NeatConfig::default()
        };
        assert!(cfg.validate().is_err());
        let cfg = NeatConfig {
            compatibility_threshold: f64::NAN,
            ..NeatConfig::default()
        };
        assert!(cfg.validate().is_err());
        let cfg = NeatConfig {
            survival_threshold: 0.0,
            ..NeatConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn steep_sigmoid_midpoint() {
        assert_eq!(Activation::SteepSigmoid.apply(0.0), 0.5);
    }
}
