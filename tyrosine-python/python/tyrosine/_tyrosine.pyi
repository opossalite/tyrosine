# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The compiled part (`src/lib.rs`). Only `Network` and `TyrosineError` are for users."""

from collections.abc import Sequence
from typing import Any, final

class TyrosineError(Exception):
    """Any error of Tyrosine."""

    code: str
    """A short name for the kind of error, such as `lineage_busy`, that never changes."""

@final
class Network:
    """A neural network. It is independent of the lineage it comes from, so it can be kept, and
    pickled to use it in another process."""

    @property
    def num_inputs(self) -> int:
        """The number of inputs, not counting the bias."""

    @property
    def num_outputs(self) -> int:
        """The number of outputs."""

    def activate(self, inputs: Sequence[float]) -> list[float]:
        """The outputs for these inputs. Networks have no memory: every call starts afresh."""

RawProject: Any

def default_config() -> Any: ...
