# SPDX-FileCopyrightText: 2015-2026 Mikhail Rachinskiy
# SPDX-License-Identifier: GPL-3.0-or-later
"""Faceted gems as exact solids, one planar CAD face per facet."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from build123d import Location, Solid, Vector

from . import library as lib
from .solids import faceted


@cache
def _mesh(cut: str) -> tuple[np.ndarray, list[list[int]]]:
    meshes = json.loads((lib.DATA / "gem_meshes.json").read_text(encoding="utf-8"))
    m = meshes[lib.CUTS[cut].name]
    return _flatten(np.array(m["verts"]), m["faces"]), m["faces"]


def _flatten(v: np.ndarray, faces: list[list[int]]) -> np.ndarray:
    """Nudge vertices so that every facet is flat to CAD precision.

    The Blender meshes are single precision, so facets with more than three corners miss their
    plane by up to 0.00003 of the stone's size, which is too much for a planar CAD face. Newton
    steps of least length find the nearest shape (in vertices and planes) with flat facets.
    """
    v = v.copy()
    planes = []
    for f in faces:
        c = v[f].mean(0)
        normal = np.linalg.svd(v[f] - c)[2][2]
        planes.append([*normal, normal @ c])
    planes = np.array(planes)
    rows = [(k, i) for k, f in enumerate(faces) if len(f) > 3 for i in f]
    for _ in range(6):
        miss = np.array([planes[k, :3] @ v[i] - planes[k, 3] for k, i in rows])
        if not rows or abs(miss).max() < 1e-12:
            break
        jac = np.zeros((len(rows), v.size + planes.size))
        for r, (k, i) in enumerate(rows):
            jac[r, 3 * i : 3 * i + 3] = planes[k, :3]
            jac[r, v.size + 4 * k : v.size + 4 * k + 4] = [*v[i], -1]
        step = jac.T @ np.linalg.lstsq(jac @ jac.T, -miss, rcond=1e-9)[0]
        v += step[: v.size].reshape(v.shape)
        planes += step[v.size :].reshape(planes.shape)
    return v


# Oval and pear widths per length, rounded to trade sizes (gem_ratio.py): {length: length - width}.
_WIDTH_DELTA = {
    "OVAL": {**dict.fromkeys(range(5, 13), 2), 14: 4, 16: 4, 18: 5, 20: 5},
    "PEAR": {5: 2, 6: 2, 7: 2, 9: 3, 10: 3, 12: 4, 13: 4, 16: 4, 14: 5, 15: 5, 18: 5, 20: 5},
}


@dataclass(frozen=True)
class Gem:
    """A stone: girdle centre at the origin of ``location``, table toward +Z, length along +Y.

    ``size`` is the JewelCraft "Size": the diameter of a round stone, the length of most others.
    """

    cut: str = "ROUND"
    size: float = 1.0
    stone: str = "DIAMOND"
    location: Location = field(default_factory=Location)

    def __post_init__(self):
        object.__setattr__(self, "cut", lib.key(self.cut, lib.CUTS, "cut"))
        object.__setattr__(self, "stone", lib.key(self.stone, lib.STONES, "stone"))
        if not self.size > 0:
            raise ValueError(f"Gem size must be positive, got {self.size!r}")

    @property
    def scale(self) -> tuple[float, float, float]:
        n = int(self.size + 0.5)
        delta = _WIDTH_DELTA.get(self.cut, {}).get(n)
        x = self.size if delta is None else (n - delta) * (self.size / n) * 1.6
        return x, self.size, self.size

    @property
    def dim(self) -> tuple[float, float, float]:
        """Width, length and depth in mm."""
        v, _ = _mesh(self.cut)
        return tuple(float(d) for d in (v.max(0) - v.min(0)) * self.scale)

    @property
    def carats(self) -> float:
        return lib.carats(self.stone, self.cut, self.dim)

    def solid(self) -> Solid:
        verts, faces = _mesh(self.cut)
        s = faceted([Vector(*p) for p in verts * self.scale], faces).moved(self.location)
        s.label = f"{self.stone.title()} {lib.CUTS[self.cut].name}"
        return s

    def moved(self, location: Location) -> Gem:
        return Gem(self.cut, self.size, self.stone, location * self.location)
