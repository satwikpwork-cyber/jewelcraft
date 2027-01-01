# SPDX-FileCopyrightText: 2015-2026 Mikhail Rachinskiy
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stone, cut, alloy and ring size tables: the Blender-free half of JewelCraft.

The values come from ``source/lib/gemlib.py``, ``source/lib/ringsizelib.py`` and
``source/assets/weighting/Precious.json``; the tests check they stay equal to them.
"""

from __future__ import annotations

import json
from math import pi
from pathlib import Path
from typing import NamedTuple


DATA = Path(__file__).parent / "data"

ROUND, SQUARE, RECTANGLE, TRIANGLE, FANTASY = "round", "square", "rectangle", "triangle", "fantasy"
CONE, PYRAMID, PRISM, TETRAHEDRON = "cone", "pyramid", "prism", "tetrahedron"


class Cut(NamedTuple):
    name: str
    shape: str
    vol_shape: str
    vol_correction: float


CUTS = {
    "ROUND": Cut("Round", ROUND, CONE, 1.3056),
    "OVAL": Cut("Oval", FANTASY, CONE, 1.34455),
    "CUSHION": Cut("Cushion", SQUARE, PYRAMID, 1.2852),
    "PEAR": Cut("Pear", FANTASY, CONE, 1.24936),
    "MARQUISE": Cut("Marquise", FANTASY, CONE, 1.20412),
    "PRINCESS": Cut("Princess", SQUARE, PYRAMID, 1.43301),
    "BAGUETTE": Cut("Baguette", RECTANGLE, PRISM, 1.197),
    "SQUARE": Cut("Square", SQUARE, PYRAMID, 1.6),
    "EMERALD": Cut("Emerald", RECTANGLE, PRISM, 1.025),
    "ASSCHER": Cut("Asscher", SQUARE, PYRAMID, 1.379),
    "RADIANT": Cut("Radiant", SQUARE, PYRAMID, 1.3494),
    "FLANDERS": Cut("Flanders", SQUARE, PYRAMID, 1.2407),
    "OCTAGON": Cut("Octagon", SQUARE, CONE, 1.479),
    "HEART": Cut("Heart", FANTASY, CONE, 1.29),
    "TRILLION": Cut("Trillion", TRIANGLE, TETRAHEDRON, 1.644),
    "TRILLIANT": Cut("Trilliant", TRIANGLE, TETRAHEDRON, 1.888),
    "TRIANGLE": Cut("Triangle", TRIANGLE, TETRAHEDRON, 1.531),
}

# g/cm3
STONES = {
    "DIAMOND": 3.53,
    "ALEXANDRITE": 3.73,
    "AMETHYST": 2.65,
    "AQUAMARINE": 2.76,
    "CITRINE": 2.65,
    "CUBIC_ZIRCONIA": 5.9,
    "EMERALD": 2.76,
    "GARNET": 4.3,
    "MORGANITE": 2.76,
    "PERIDOT": 3.34,
    "QUARTZ": 2.65,
    "RUBY": 4.1,
    "SAPPHIRE": 4.1,
    "SPINEL": 3.8,
    "TANZANITE": 3.38,
    "TOPAZ": 3.57,
    "TOURMALINE": 3.22,
    "ZIRCON": 4.73,
}

ALLOYS: dict[str, float] = {
    a["name"]: a["density"] for a in json.loads((DATA / "alloys.json").read_text(encoding="utf-8"))
}


def key(name: str, table: dict, what: str) -> str:
    """Look up ``name`` case-insensitively ("cubic zirconia" finds CUBIC_ZIRCONIA)."""
    k = name.strip().upper().replace(" ", "_")
    if k not in table:
        raise ValueError(f"Unknown {what} {name!r}; expected one of: {', '.join(table)}")
    return k


def carats(stone: str, cut: str, size: tuple[float, float, float]) -> float:
    """Carat weight of a stone of ``size`` (width, length, depth) in mm, as JewelCraft reports it."""
    density = STONES[key(stone, STONES, "stone")]
    _, _, vol_shape, correction = CUTS[key(cut, CUTS, "cut")]
    x, y, z = size
    vol = {
        CONE: pi * (x / 2) * (y / 2) * (z / 3),
        PYRAMID: x * y * z / 3,
        TETRAHEDRON: x * y * z / 6,
        PRISM: x * y * z / 2,
    }[vol_shape]
    return round(vol * correction * (density / 1000) * 5, 3)


def round_diamond_size(ct: float) -> float:
    """Diameter in mm of a round diamond of ``ct`` carats."""
    return round(ct ** (1 / 3) / 0.00365 ** (1 / 3), 2)


def metal_weight(volume_mm3: float, alloy: str = "Yellow Gold 18K") -> float:
    """Grams of ``alloy`` in ``volume_mm3``."""
    for name, density in ALLOYS.items():
        if name.lower() == alloy.strip().lower():
            return volume_mm3 * density / 1000
    raise ValueError(f"Unknown alloy {alloy!r}; expected one of: {', '.join(ALLOYS)}")


def ring_diameter(size: float, fmt: str = "US") -> float:
    """Inner diameter in mm. ``fmt`` is US, UK (A=0, B=1, ...) or CH."""
    cir = {"US": 36.5367 + 2.5535 * size, "UK": 37.5 + 1.25 * size, "CH": 40.0 + size}
    if fmt.upper() not in cir:
        raise ValueError(f"Unknown ring size format: {fmt!r}")
    return cir[fmt.upper()] / pi
