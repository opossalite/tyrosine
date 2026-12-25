# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Colours for charts. The order of the series colours is chosen so that neighbours can be
told apart with every kind of colour blindness; don't reorder them or add to them."""

from PySide6.QtGui import QColor, QPalette

_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
SERIES = len(_LIGHT)


def is_dark(palette):
    return palette.color(QPalette.ColorRole.Base).lightness() < 128


def series(palette, slot):
    return QColor((_DARK if is_dark(palette) else _LIGHT)[slot])


def blend(color, surface, amount):
    """`amount` of `color` over `surface`, without transparency."""
    mix = (round(amount * a + (1 - amount) * b)
           for a, b in zip(color.getRgb()[:3], surface.getRgb()[:3]))
    return QColor(*mix)
