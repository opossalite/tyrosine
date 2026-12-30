// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The configuration of a lineage.
//!
//! Defaults follow the NEAT papers. \[P1\] is Stanley & Miikkulainen, *Efficient Evolution
//! of Neural Network Topologies* (CEC 2002); \[P2\] is *Evolving Neural Networks through
//! Augmenting Topologies* (Evolutionary Computation 10(2), 2002). Values marked \[P2\] come
//! from the journal paper because \[P1\] does not give them.

use serde::{Deserialize, Deserializer, Serialize};

use crate::error::TyrosineError;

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

/// Everything needed to create a lineage: the shape of its networks, its size and seed, and
/// how evolution behaves.
///
/// Only the number of inputs and outputs must be given; [`LineageConfig::new`] has a default
/// for the rest. Change settings by chaining, with a `set_` method, or as a field:
///
/// ```
/// use tyrosine::LineageConfig;
///
/// let chained = LineageConfig::new(2, 1).seed(7).species_stagnation_limit(None);
///
/// let mut config = LineageConfig::new(2, 1);
/// config.set_seed(7);
/// config.species_stagnation_limit = None;
/// assert_eq!(config, chained);
/// ```
///
/// A lineage stores its configuration, so later changes to the defaults never alter it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "Given")]
pub struct LineageConfig {
    // --- The lineage ---
    /// The number of inputs of every network (not counting the bias, which is added).
    pub num_inputs: usize,
    /// The number of outputs of every network. At least 1.
    pub num_outputs: usize,
    /// The number of individuals. At least 1.
    pub population_size: usize,
    /// The seed. The same seed, configuration and fitness values always give the same
    /// results.
    pub seed: u64,

    // --- Speciation ---
    /// Weight of the mean weight difference of matching genes in the difference
    /// between two genomes (c3 in \[P1\]: 0.4). Each connection that only one of them has
    /// weighs 1 (c1 and c2 in \[P1\]).
    pub species_weight_coefficient: f64,
    /// δt: genomes closer than this belong to the same species. \[P1\]: 3.0. With
    /// `target_species` set, this is only the starting value.
    pub species_compatibility_threshold: f64,
    /// Aim for this many species by adjusting the compatibility threshold after every
    /// generation: up by 0.3 when there are more species, down by 0.3 when there are fewer
    /// (not below 0.3). The current
    /// threshold is saved with each generation. `None` (the default) keeps the threshold
    /// fixed, as in \[P1\]. From a later paper by the same authors (Stanley and
    /// Miikkulainen, JAIR 21, 2004): 10 species for a population of 256.
    pub target_species: Option<u32>,
    /// In the difference between two genomes, the number of connections that only one of
    /// them has is divided by the size of the larger genome, if that has at least this many
    /// connections. \[P2\]: 20. `None`: never divided, like the original NEAT code. `Some(1)`:
    /// always, as in \[P1\].
    pub species_normalize_min_connections: Option<usize>,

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
    /// Perturbations are drawn uniformly from `[-weight_perturb_range, weight_perturb_range)`.
    /// Not given by the papers; tuned on XOR (the original NEAT code used 2.5).
    pub weight_perturb_range: f64,
    /// Weights are clamped to `[-weight_limit, weight_limit]` after every change.
    /// Not in the papers; it stops weights from drifting into permanent saturation.
    /// Tuned on XOR. `None`: no limit.
    pub weight_limit: Option<f64>,
    /// Chance per genome of an add-node mutation. \[P1\] (population 150): 0.03.
    pub add_node_rate: f64,
    /// Chance per genome of an add-connection mutation. \[P1\] (population 150): 0.05.
    pub add_connection_rate: f64,
    /// Chance per connection that its enabled flag is flipped. Not in the
    /// papers. 0 (the default) turns it off; to try it, start with 0.01, which solved double
    /// pole balancing in fewer generations but did slightly worse on some other tasks.
    pub connection_toggle_rate: f64,

    // --- Reproduction ---
    /// When a matching gene is disabled in either parent, the chance that the child's
    /// copy is disabled too. \[P2\]: 0.75.
    pub disable_inherit_rate: f64,
    /// Chance that an offspring is a mutated copy of one parent instead of a crossover
    /// child (when its species has two or more survivors). \[P2\]: 0.25.
    pub mutate_only_rate: f64,
    /// Chance that a crossover partner comes from another species. \[P2\]: 0.001.
    pub interspecies_mating_rate: f64,
    /// A species whose best fitness has not improved for this many generations gets no
    /// offspring, unless it has the best fitness of the generation. \[P2\]: 15 (without
    /// that exception). `None`: no limit.
    pub species_stagnation_limit: Option<u64>,
    /// If the best fitness of the whole population has not improved for this many
    /// generations, only the two best species reproduce, for one generation. \[P1\]: 20.
    /// `None` (the default): no limit. It did not help on pole balancing or a logic
    /// puzzle.
    pub population_stagnation_limit: Option<u64>,
    /// Fraction of each species (best first) allowed to reproduce. At least one member
    /// always survives.
    pub survival_rate: f64,
    /// The champion of a species with at least this many members is copied unchanged into
    /// the next generation. \[P2\]: 6 ("more than five"). `None`: never.
    pub elitism_min_species_size: Option<usize>,
}

impl LineageConfig {
    /// A configuration for networks with `num_inputs` inputs and `num_outputs` outputs,
    /// with everything else at its default: a population of 150, seed 0, and settings
    /// that follow the NEAT papers.
    pub fn new(num_inputs: usize, num_outputs: usize) -> LineageConfig {
        LineageConfig {
            num_inputs,
            num_outputs,
            population_size: 150,
            seed: 0,
            species_weight_coefficient: 0.4,
            species_compatibility_threshold: 3.0,
            target_species: None,
            species_normalize_min_connections: Some(20),
            initial_connectivity: InitialConnectivity::Full,
            weight_init_range: 2.0,
            weight_mutation_rate: 0.8,
            weight_perturb_rate: 0.9,
            weight_perturb_range: 3.0,
            weight_limit: Some(5.0),
            add_node_rate: 0.03,
            add_connection_rate: 0.05,
            connection_toggle_rate: 0.0,
            disable_inherit_rate: 0.75,
            mutate_only_rate: 0.25,
            interspecies_mating_rate: 0.001,
            species_stagnation_limit: Some(15),
            population_stagnation_limit: None,
            survival_rate: 0.2,
            elitism_min_species_size: Some(6),
        }
    }

    /// Check that every value is in range. [`Project::create_lineage`] does this too.
    ///
    /// [`Project::create_lineage`]: crate::Project::create_lineage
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

        non_negative(
            "species_weight_coefficient",
            self.species_weight_coefficient,
        )?;
        positive(
            "species_compatibility_threshold",
            self.species_compatibility_threshold,
        )?;
        for (name, is_zero) in [
            ("target_species", self.target_species == Some(0)),
            (
                "species_normalize_min_connections",
                self.species_normalize_min_connections == Some(0),
            ),
            (
                "species_stagnation_limit",
                self.species_stagnation_limit == Some(0),
            ),
            (
                "population_stagnation_limit",
                self.population_stagnation_limit == Some(0),
            ),
            (
                "elitism_min_species_size",
                self.elitism_min_species_size == Some(0),
            ),
        ] {
            if is_zero {
                return Err(TyrosineError::InvalidConfig(format!(
                    "{name} must be at least 1, or none to turn it off"
                )));
            }
        }
        if let InitialConnectivity::Partial(p) = self.initial_connectivity {
            probability("initial_connectivity", p)?;
        }
        positive("weight_init_range", self.weight_init_range)?;
        probability("weight_mutation_rate", self.weight_mutation_rate)?;
        probability("weight_perturb_rate", self.weight_perturb_rate)?;
        non_negative("weight_perturb_range", self.weight_perturb_range)?;
        if let Some(limit) = self.weight_limit {
            positive("weight_limit", limit)?;
        }
        probability("add_node_rate", self.add_node_rate)?;
        probability("add_connection_rate", self.add_connection_rate)?;
        probability("connection_toggle_rate", self.connection_toggle_rate)?;
        probability("disable_inherit_rate", self.disable_inherit_rate)?;
        probability("mutate_only_rate", self.mutate_only_rate)?;
        probability("interspecies_mating_rate", self.interspecies_mating_rate)?;
        if !(self.survival_rate > 0.0 && self.survival_rate <= 1.0) {
            return Err(TyrosineError::InvalidConfig(format!(
                "survival_rate must be in (0, 1], got {}",
                self.survival_rate
            )));
        }
        if self.population_size == 0 {
            return Err(TyrosineError::InvalidConfig(
                "population size must be at least 1".into(),
            ));
        }
        if self.num_outputs == 0 {
            return Err(TyrosineError::InvalidConfig(
                "a network needs at least one output".into(),
            ));
        }
        // Nodes are numbered with `u32`, and evolution needs room for more.
        match self.num_inputs.checked_add(self.num_outputs) {
            Some(nodes) if nodes < (u32::MAX / 2) as usize => Ok(()),
            _ => Err(TyrosineError::InvalidConfig(
                "too many inputs or outputs".into(),
            )),
        }
    }
}

impl LineageConfig {
    /// Refuse `changed` if a fork of a lineage with this configuration can't have it.
    pub(crate) fn validate_fork(&self, changed: &LineageConfig) -> Result<(), TyrosineError> {
        let invalid = |message: String| Err(TyrosineError::InvalidConfig(message));
        for (name, now, new) in [
            ("num_inputs", self.num_inputs, changed.num_inputs),
            ("num_outputs", self.num_outputs, changed.num_outputs),
        ] {
            if new < now {
                return invalid(format!(
                    "a fork cannot have fewer {name}: {new} instead of {now}"
                ));
            }
        }
        // These only shape generation 0, so a change would do nothing.
        for (name, same) in [
            ("seed", self.seed == changed.seed),
            (
                "initial_connectivity",
                self.initial_connectivity == changed.initial_connectivity,
            ),
        ] {
            if !same {
                return invalid(format!(
                    "a fork cannot change {name}, which only affects generation 0"
                ));
            }
        }
        changed.validate()
    }
}

/// Read a setting that is there. So for a setting that can be off, `Some(None)` is off, and
/// `None` is missing.
fn given<'de, D: Deserializer<'de>, T: Deserialize<'de>>(from: D) -> Result<Option<T>, D::Error> {
    T::deserialize(from).map(Some)
}

/// Generate what every setting needs: a chainable setter named after the field, a `set_` one
/// that changes the configuration in place, and reading it with everything but the `required`
/// settings optional. Leaving out a field does not compile.
macro_rules! settings {
    (
        required { $($required:ident, $set_required:ident: $required_type:ty;)+ }
        optional { $($optional:ident, $set_optional:ident: $optional_type:ty;)+ }
    ) => {
        /// Setters. Each setting has a chainable one with its own name, and a `set_` one
        /// that changes the configuration in place.
        impl LineageConfig {
            settings!(@setters
                $($required, $set_required: $required_type;)+
                $($optional, $set_optional: $optional_type;)+
            );
        }

        /// A [`LineageConfig`] as it is read: settings may be missing.
        #[derive(Deserialize)]
        #[serde(rename = "LineageConfig")]
        struct Given {
            $($required: $required_type,)+
            $(
                #[serde(default, deserialize_with = "given")]
                $optional: Option<$optional_type>,
            )+
        }

        impl From<Given> for LineageConfig {
            fn from(given: Given) -> LineageConfig {
                let mut config = LineageConfig::new($(given.$required),+);
                $(
                    if let Some(value) = given.$optional {
                        config.$optional = value;
                    }
                )+
                config
            }
        }

        // Fails to compile if a field is missing from the lists.
        const _: fn(LineageConfig) =
            |LineageConfig { $($required: _,)+ $($optional: _,)+ }| ();
    };
    (@setters $($name:ident, $set_name:ident: $type:ty;)+) => {
        $(
            #[doc = concat!("Set [`", stringify!($name), "`](field@LineageConfig::",
                stringify!($name), ") and return the configuration, for chaining.")]
            #[must_use = "this returns the changed configuration; to change it in place, use the `set_` method"]
            pub fn $name(mut self, $name: $type) -> LineageConfig {
                self.$name = $name;
                self
            }

            #[doc = concat!("Set [`", stringify!($name), "`](field@LineageConfig::",
                stringify!($name), ") in place.")]
            pub fn $set_name(&mut self, $name: $type) {
                self.$name = $name;
            }
        )+
    };
}

settings! {
    required {
        num_inputs, set_num_inputs: usize;
        num_outputs, set_num_outputs: usize;
    }
    optional {
        population_size, set_population_size: usize;
        seed, set_seed: u64;
        species_weight_coefficient, set_species_weight_coefficient: f64;
        species_compatibility_threshold, set_species_compatibility_threshold: f64;
        target_species, set_target_species: Option<u32>;
        species_normalize_min_connections, set_species_normalize_min_connections: Option<usize>;
        initial_connectivity, set_initial_connectivity: InitialConnectivity;
        weight_init_range, set_weight_init_range: f64;
        weight_mutation_rate, set_weight_mutation_rate: f64;
        weight_perturb_rate, set_weight_perturb_rate: f64;
        weight_perturb_range, set_weight_perturb_range: f64;
        weight_limit, set_weight_limit: Option<f64>;
        add_node_rate, set_add_node_rate: f64;
        add_connection_rate, set_add_connection_rate: f64;
        connection_toggle_rate, set_connection_toggle_rate: f64;
        disable_inherit_rate, set_disable_inherit_rate: f64;
        mutate_only_rate, set_mutate_only_rate: f64;
        interspecies_mating_rate, set_interspecies_mating_rate: f64;
        species_stagnation_limit, set_species_stagnation_limit: Option<u64>;
        population_stagnation_limit, set_population_stagnation_limit: Option<u64>;
        survival_rate, set_survival_rate: f64;
        elitism_min_species_size, set_elitism_min_species_size: Option<usize>;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        LineageConfig::new(2, 1).validate().unwrap();
    }

    #[test]
    fn both_kinds_of_setter_change_only_their_field() {
        let expected = LineageConfig {
            seed: 7,
            target_species: Some(10),
            ..LineageConfig::new(2, 1)
        };
        let chained = LineageConfig::new(2, 1).seed(7).target_species(Some(10));
        assert_eq!(chained, expected);
        let mut config = LineageConfig::new(2, 1);
        config.set_seed(7);
        config.set_target_species(Some(10));
        assert_eq!(config, expected);
    }

    #[test]
    fn missing_settings_get_their_default_except_the_shape() {
        fn read(settings: &[(&str, u32)]) -> Result<LineageConfig, rmp_serde::decode::Error> {
            let map: std::collections::BTreeMap<_, _> = settings.iter().copied().collect();
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&map).unwrap())
        }
        let config = read(&[("num_inputs", 2), ("num_outputs", 1), ("target_species", 9)]);
        assert_eq!(
            config.unwrap(),
            LineageConfig::new(2, 1).target_species(Some(9))
        );
        for missing in ["num_inputs", "num_outputs"] {
            let given = if missing == "num_inputs" {
                "num_outputs"
            } else {
                "num_inputs"
            };
            let error = read(&[(given, 1)]).unwrap_err().to_string();
            assert!(error.contains(missing), "{error}");
        }
    }

    #[test]
    fn settings_that_are_off_stay_off_when_saved() {
        let off = LineageConfig::new(2, 1)
            .species_normalize_min_connections(None)
            .weight_limit(None)
            .species_stagnation_limit(None)
            .population_stagnation_limit(None)
            .elitism_min_species_size(None);
        off.validate().unwrap();
        let bytes = rmp_serde::to_vec_named(&off).unwrap();
        assert_eq!(rmp_serde::from_slice::<LineageConfig>(&bytes).unwrap(), off);
        for zero in [
            off.clone().target_species(Some(0)),
            off.clone().species_normalize_min_connections(Some(0)),
            off.clone().weight_limit(Some(0.0)),
            off.clone().weight_limit(Some(f64::INFINITY)),
            off.clone().species_stagnation_limit(Some(0)),
            off.clone().population_stagnation_limit(Some(0)),
            off.clone().elitism_min_species_size(Some(0)),
        ] {
            assert!(zero.validate().is_err(), "{zero:?}");
        }
    }

    #[test]
    fn rejects_bad_values() {
        let cfg = LineageConfig {
            add_node_rate: 1.5,
            ..LineageConfig::new(2, 1)
        };
        assert!(cfg.validate().is_err());
        let cfg = LineageConfig {
            species_compatibility_threshold: f64::NAN,
            ..LineageConfig::new(2, 1)
        };
        assert!(cfg.validate().is_err());
        let cfg = LineageConfig {
            survival_rate: 0.0,
            ..LineageConfig::new(2, 1)
        };
        assert!(cfg.validate().is_err());
        let cfg = LineageConfig {
            target_species: Some(0),
            ..LineageConfig::new(2, 1)
        };
        assert!(cfg.validate().is_err());
    }
}
