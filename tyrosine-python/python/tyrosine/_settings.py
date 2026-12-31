# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The settings of a lineage. What each does is in the user guide, under "Settings"."""

from typing import Literal, TypedDict

from tyrosine import _tyrosine


class Settings(TypedDict, total=False):
    """The settings that have a default. For those that can be `None`, that is off."""

    population_size: int
    seed: int
    species_weight_coefficient: float
    species_compatibility_threshold: float
    target_species: int | None
    species_normalize_min_connections: int | None
    initial_connectivity: Literal["Full", "None"] | dict[Literal["Partial"], float]
    weight_init_range: float
    weight_mutation_rate: float
    weight_perturb_rate: float
    weight_perturb_range: float
    weight_limit: float | None
    add_node_rate: float
    add_connection_rate: float
    connection_toggle_rate: float
    disable_inherit_rate: float
    mutate_only_rate: float
    interspecies_mating_rate: float
    species_stagnation_limit: int | None
    population_stagnation_limit: int | None
    survival_rate: float
    elitism_min_species_size: int | None
    trim_history: bool


class Changes(Settings, total=False):
    """The settings a fork can change."""

    num_inputs: int
    num_outputs: int


class Config(Settings):
    """Every setting of a lineage. `project.create_lineage(id, **config)` makes another one."""

    num_inputs: int
    num_outputs: int


def default_config() -> Config:
    """Every setting at its default, for 1 input and 1 output."""
    return _tyrosine.default_config()
