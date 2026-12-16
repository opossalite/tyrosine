// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the TOML configuration readers.

use tyrosine::{Activation, InitialConnectivity, LineageConfig, NeatConfig, TyrosineError};

fn invalid(result: Result<impl std::fmt::Debug, TyrosineError>) -> String {
    match result {
        Err(TyrosineError::InvalidConfig(message)) => message,
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

#[test]
fn empty_text_gives_the_defaults() {
    assert_eq!(
        NeatConfig::from_toml_str("").unwrap(),
        NeatConfig::default()
    );
    assert_eq!(
        NeatConfig::from_toml_str("# only a comment\n").unwrap(),
        NeatConfig::default()
    );
}

#[test]
fn missing_settings_keep_their_defaults() {
    let config = NeatConfig::from_toml_str(
        "compatibility_threshold = 4.5\nspecies_stagnation_limit = 30\nmutate_crossover_offspring = false",
    )
    .unwrap();
    let expected = NeatConfig {
        compatibility_threshold: 4.5,
        species_stagnation_limit: 30,
        mutate_crossover_offspring: false,
        ..NeatConfig::default()
    };
    assert_eq!(config, expected);
}

#[test]
fn every_setting_round_trips_through_toml() {
    // Starting from values that differ from the defaults everywhere they can, so a field
    // that the reader forgets to read would show up.
    let config = NeatConfig {
        excess_coefficient: 1.5,
        disjoint_coefficient: 2.5,
        weight_coefficient: 0.7,
        compatibility_threshold: 3.5,
        target_species: Some(12),
        compatibility_threshold_step: 0.2,
        min_compatibility_threshold: 0.5,
        small_genome_threshold: 10,
        initial_connectivity: InitialConnectivity::Partial(0.25),
        weight_init_range: 1.5,
        weight_mutation_rate: 0.5,
        weight_perturb_rate: 0.5,
        weight_perturb_power: 1.5,
        weight_limit: 8.0,
        add_node_rate: 0.1,
        add_connection_rate: 0.2,
        toggle_enable_rate: 0.01,
        disable_inherit_rate: 0.5,
        mutate_crossover_offspring: false,
        mutate_only_rate: 0.5,
        interspecies_mating_rate: 0.01,
        species_stagnation_limit: 10,
        population_stagnation_limit: 30,
        survival_threshold: 0.5,
        elitism_min_size: 3,
        activation: Activation::Relu,
    };
    let text = toml::to_string(&config).unwrap();
    assert_eq!(NeatConfig::from_toml_str(&text).unwrap(), config);
    assert_eq!(
        NeatConfig::from_toml_str(&toml::to_string(&NeatConfig::default()).unwrap()).unwrap(),
        NeatConfig::default()
    );
}

#[test]
fn activations_and_connectivity() {
    for (name, expected) in [
        ("SteepSigmoid", Activation::SteepSigmoid),
        ("Sigmoid", Activation::Sigmoid),
        ("Tanh", Activation::Tanh),
        ("Relu", Activation::Relu),
        ("Identity", Activation::Identity),
    ] {
        let config = NeatConfig::from_toml_str(&format!("activation = \"{name}\"")).unwrap();
        assert_eq!(config.activation, expected);
    }
    assert_eq!(
        NeatConfig::from_toml_str("initial_connectivity = \"None\"")
            .unwrap()
            .initial_connectivity,
        InitialConnectivity::None
    );
    invalid(NeatConfig::from_toml_str("activation = \"Swish\""));
}

#[test]
fn bad_input_is_an_error_that_says_what_is_wrong() {
    // A misspelled name must not be silently ignored.
    let message = invalid(NeatConfig::from_toml_str("compatability_threshold = 4.0"));
    assert!(message.contains("compatability_threshold"), "{message}");

    // Wrong type, out of range, and broken TOML.
    invalid(NeatConfig::from_toml_str("add_node_rate = \"high\""));
    let message = invalid(NeatConfig::from_toml_str("survival_threshold = 5.0"));
    assert!(message.contains("survival_threshold"), "{message}");
    invalid(NeatConfig::from_toml_str("add_node_rate = "));
    invalid(NeatConfig::from_toml_str(
        "add_node_rate = 0.1\nadd_node_rate = 0.2",
    ));
}

const LINEAGE: &str = "num_inputs = 3\nnum_outputs = 2\npopulation_size = 100\nseed = 99\n";

#[test]
fn lineage_config_from_toml() {
    let config = LineageConfig::from_toml_str(LINEAGE).unwrap();
    assert_eq!(
        (
            config.num_inputs,
            config.num_outputs,
            config.population_size,
            config.seed
        ),
        (3, 2, 100, 99)
    );
    assert_eq!(config.neat, NeatConfig::default());

    let with_neat = LineageConfig::from_toml_str(&format!(
        "{LINEAGE}\n[neat]\nactivation = \"Tanh\"\nadd_connection_rate = 0.3\n"
    ))
    .unwrap();
    assert_eq!(with_neat.neat.activation, Activation::Tanh);
    assert_eq!(with_neat.neat.add_connection_rate, 0.3);
    assert_eq!(
        with_neat.neat.add_node_rate,
        NeatConfig::default().add_node_rate
    );
}

#[test]
fn lineage_config_errors() {
    // Required settings.
    for missing in ["num_inputs", "num_outputs", "population_size", "seed"] {
        let text: String = LINEAGE
            .lines()
            .filter(|l| !l.starts_with(missing))
            .collect::<Vec<_>>()
            .join("\n");
        let message = invalid(LineageConfig::from_toml_str(&text));
        assert!(message.contains(missing), "{missing}: {message}");
    }
    // Unknown names, at either level.
    let message = invalid(LineageConfig::from_toml_str(&format!(
        "{LINEAGE}popluation = 5"
    )));
    assert!(message.contains("popluation"), "{message}");
    let message = invalid(LineageConfig::from_toml_str(&format!(
        "{LINEAGE}[neat]\nadd_nod_rate = 0.1"
    )));
    assert!(message.contains("add_nod_rate"), "{message}");
    // `neat` must be a table; values in it are validated.
    invalid(LineageConfig::from_toml_str(&format!(
        "neat = 5\n{LINEAGE}"
    )));
    invalid(LineageConfig::from_toml_str(&format!(
        "{LINEAGE}[neat]\nsurvival_threshold = 0.0"
    )));
    // Negative numbers are not valid sizes or seeds.
    invalid(LineageConfig::from_toml_str(
        &LINEAGE.replace("100", "-100"),
    ));
    invalid(LineageConfig::from_toml_str(&LINEAGE.replace("99", "-1")));
}

#[test]
fn lineage_config_from_file() {
    let dir = std::env::temp_dir().join(format!("tyrosine-toml-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("lineage.toml");
    std::fs::write(&path, LINEAGE).unwrap();
    assert_eq!(LineageConfig::from_toml_file(&path).unwrap().seed, 99);

    match LineageConfig::from_toml_file(dir.join("missing.toml")) {
        Err(TyrosineError::Persistence { path, .. }) => {
            assert!(path.ends_with("missing.toml"), "{path}");
        }
        other => panic!("expected a Persistence error, got {other:?}"),
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn target_species_is_optional_and_checked() {
    let config = NeatConfig::from_toml_str("target_species = 8").unwrap();
    assert_eq!(config.target_species, Some(8));
    assert_eq!(NeatConfig::from_toml_str("").unwrap().target_species, None);
    for bad in [
        "target_species = 0",
        "target_species = -1",
        "compatibility_threshold_step = 0.0",
        "min_compatibility_threshold = -0.3",
    ] {
        assert!(
            matches!(
                NeatConfig::from_toml_str(bad),
                Err(TyrosineError::InvalidConfig(_))
            ),
            "{bad} was accepted"
        );
    }
}
