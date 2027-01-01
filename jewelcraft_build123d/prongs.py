# SPDX-FileCopyrightText: 2015-2026 Mikhail Rachinskiy
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prongs, ported from ``source/operators/add_prongs``, as exact cylinders or cones with domes."""

from __future__ import annotations

from dataclasses import dataclass, replace

from build123d import Axis, Edge, Face, Location, Plane, Solid, Wire

from . import library as lib
from .gems import Gem


@dataclass(frozen=True)
class ProngParams:
    """JewelCraft's Add Prongs settings: mm, degrees, and percent of diameter for intersection."""

    number: int
    diameter: float
    z1: float
    z2: float
    position: float = 45.0
    intersection: float = 0.0
    alignment: float = 0.0
    symmetry: bool = True
    symmetry_pivot: float = 0.0
    bump_scale: float = 0.5
    taper: float = 0.0


def prong_preset(cut: str, dim: tuple[float, float, float], **overrides) -> ProngParams:
    """JewelCraft's preset for ``cut`` at ``dim`` (width, length, depth), with any setting replaced."""
    cut = lib.key(cut, lib.CUTS, "cut")
    shape = lib.CUTS[cut].shape
    x, y, _ = dim
    diameter = 0.4 * y
    for least, d in ((2.5, 0.8), (1.7, 0.7), (1.5, 0.6), (1.2, 0.5), (1.0, 0.4)):
        if y >= least:
            diameter = d
            break
    p = {"number": 2, "diameter": diameter, "z1": 0.15 * y, "z2": 0.3 * y}

    if shape == lib.ROUND:
        p |= {"number": 1, "position": 60.0}
    elif shape == lib.TRIANGLE or cut == "HEART":
        p |= {"number": 3, "position": 60.0, "alignment": 10.0, "symmetry": False}
    elif shape == lib.SQUARE:
        p |= {"intersection": 0.0 if cut == "OCTAGON" else -20.0}
    elif shape == lib.RECTANGLE:
        baguette = cut == "BAGUETTE"
        p |= {"position": 29.0 if baguette else 36.0, "intersection": -10.0 if baguette else -20.0}
    else:
        p |= {"diameter": 0.28 * x, "z1": 0.15 * x, "z2": 0.3 * x}
        p |= {
            "OVAL": {"position": 30.0, "intersection": 40.0},
            "PEAR": {"number": 1, "position": 50.0, "intersection": 40.0, "symmetry_pivot": -90.0},
            "MARQUISE": {"position": 16.0, "intersection": 70.0},
        }[cut]
    return replace(ProngParams(**p), **overrides)


def prong_solid(p: ProngParams) -> Solid:
    """One prong, standing on the Z axis."""
    r = p.diameter / 2
    foot = r * (p.taper + 1)
    top = p.z1 + r * p.bump_scale
    edges = [
        Edge.make_line((0, 0, top), (0, 0, -p.z2)),
        Edge.make_line((0, 0, -p.z2), (foot, 0, -p.z2)),
        Edge.make_line((foot, 0, -p.z2), (r, 0, p.z1)),
    ]
    if p.bump_scale:
        # A quarter ellipse, drawn from the pole down to the shoulder. Revolved the other way the
        # solid looks the same here, but the dome comes back broken from a STEP file.
        plane = Plane(origin=(0, 0, p.z1), x_dir=(1, 0, 0), z_dir=(0, 1, 0))
        edges.append(Edge.make_ellipse(r, r * p.bump_scale, plane, 270, 360))
    else:
        edges.append(Edge.make_line((r, 0, p.z1), (0, 0, p.z1)))
    return Solid.revolve(Face(Wire(edges)), 360, Axis.Z)


def prong_solids(p: ProngParams, gem_size: float) -> list[Solid]:
    """Every prong of a gem whose length is ``gem_size``, with the girdle centre at the origin."""
    if p.number < 1:
        raise ValueError("At least one prong is needed")
    base = prong_solid(p)
    offset = gem_size / 2 + p.diameter / 2 - p.diameter * p.intersection / 100
    out = []
    for i in range(p.number):
        angle = -p.position - 360 * i / p.number
        place = Location((0, 0, 0), (0, 0, angle)) * Location((0, offset, 0), (-p.alignment, 0, 0))
        places = [place]
        if p.symmetry:
            # A prong is round, so its mirror image across XZ is the same solid placed elsewhere.
            places.append(Location((0, 0, 0), (0, 0, -angle)) * Location((0, -offset, 0), (p.alignment, 0, 0)))
            places = [Location((0, 0, 0), (0, 0, -p.symmetry_pivot)) * q for q in places]
        out += [base.moved(q) for q in places]
    return out


def prongs(gem: Gem, **overrides) -> list[Solid]:
    """The prongs of ``gem``, in place. ``overrides`` are :class:`ProngParams` settings.

    As in JewelCraft, ``number`` counts one side when ``symmetry`` is on: pass
    ``number=4, symmetry=False`` for four prongs evenly spaced.
    """
    out = [s.moved(gem.location) for s in prong_solids(prong_preset(gem.cut, gem.dim, **overrides), gem.dim[1])]
    for s in out:
        s.label = "Prong"
    return out
