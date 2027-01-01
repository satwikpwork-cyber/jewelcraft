# SPDX-FileCopyrightText: 2015-2026 Mikhail Rachinskiy
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gem seat cutters, ported from ``source/operators/add_cutter``.

JewelCraft approximates curves with segments; here round, oval, pear, marquise, heart and
cushion outlines are smooth curves. Cuts with straight sides come out identical.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import accumulate, pairwise
from math import acos, cos, dist, log, pi, sin, sqrt, tau

import numpy as np
from build123d import Axis, Edge, Face, Plane, Solid, Vector, Wire

from . import library as lib
from .gems import Gem
from .solids import Piece, curve, faceted, stacked


@dataclass(frozen=True)
class CutterParams:
    """JewelCraft's Add Cutter settings, in mm. Get one from :func:`cutter_preset`.

    Each ``*_z1`` is a height above the girdle for the handle and girdle, and a depth below it for
    the hole; likewise ``*_z2`` (handle bottom is above the girdle, girdle bottom and hole below).
    """

    cut: str
    handle_x: float
    handle_y: float
    handle_z1: float
    handle_z2: float
    girdle_x: float
    girdle_y: float
    girdle_z1: float
    hole_x: float
    hole_y: float
    hole_z1: float
    hole_z2: float
    table_z: float
    culet_z: float
    culet_size: float
    girdle_z2: float = 0.0
    handle: bool = True
    hole: bool = True
    handle_shift: float = 0.0
    hole_shift: float = 0.0
    seat_depth: float = 0.0
    curve_seat: bool = False
    curve_seat_profile: float = 0.5
    curve_seat_segments: int = 15
    curve_profile_factor: float = 0.0
    bevel_width: float = 0.0
    bevel_percent: float = 0.0
    bevel_segments: int = 1
    bevel_profile: float = 0.5
    mul_1: float = 1.0
    mul_2: float = 1.0
    mul_3: float = 1.0


def cutter_preset(cut: str, dim: tuple[float, float, float], **overrides) -> CutterParams:
    """JewelCraft's preset for ``cut`` at ``dim`` (width, length, depth), with any setting replaced."""
    cut = lib.key(cut, lib.CUTS, "cut")
    x, y, z = dim
    p = {
        "handle_x": x * 0.66,
        "handle_y": y * 0.66,
        "handle_z1": z * 1.5,
        "handle_z2": z * 0.3,
        "girdle_x": x * 0.01,
        "girdle_y": y * 0.01,
        "girdle_z1": z * 0.05,
        "hole_x": x * 0.66,
        "hole_y": y * 0.66,
        "hole_z1": z * 0.4,
        "hole_z2": z * 2,
        "table_z": z * 0.5,
        "culet_z": z * 0.8,
        "culet_size": y * 0.62,
    }
    p |= {
        "ROUND": {"hole_z1": y * 0.2},
        "OVAL": {"girdle_z1": z * 0.08, "hole_z1": z * 0.25},
        "CUSHION": {
            "handle_z2": z * 0.28,
            "hole_z1": z * 0.3,
            "hole_y": y * 0.76,
            "curve_seat": True,
            "curve_seat_segments": 10,
            "bevel_percent": 48.0,
            "bevel_segments": 28,
            "bevel_profile": 0.72,
        },
        "PEAR": {
            "handle_z2": z * 0.35,
            "girdle_z1": z * 0.08,
            "hole_z1": z * 0.3,
            "hole_shift": y * 0.07,
            "handle_shift": y * 0.07,
            "mul_1": 1.82,
            "mul_2": 0.64,
        },
        "MARQUISE": {
            "handle_z2": z * 0.32,
            "girdle_z1": z * 0.08,
            "hole_z1": z * 0.3,
            "mul_1": 0.47,
            "mul_2": 1.4,
        },
        "PRINCESS": {"handle_z2": z * 0.25},
        "BAGUETTE": {
            "handle_y": y * 0.83,
            "handle_z2": z * 0.35,
            "girdle_z1": z * 0.08,
            "hole_y": y * 0.83,
            "culet_z": z * 0.7,
        },
        "SQUARE": {"hole_y": y * 0.68},
        "EMERALD": {
            "handle_y": y * 0.75,
            "handle_z2": z * 0.25,
            "girdle_z1": z * 0.06,
            "hole_y": y * 0.77,
            "culet_size": y * 0.33,
            "bevel_width": y * 0.093,
        },
        "ASSCHER": {"bevel_percent": 18.0},
        "RADIANT": {"handle_z2": z * 0.25, "bevel_percent": 15.0},
        "FLANDERS": {"handle_y": y * 0.75, "bevel_percent": 22.0},
        "OCTAGON": {"girdle_z1": z * 0.08, "bevel_percent": 29.3},
        "HEART": {
            "handle_z2": z * 0.35,
            "girdle_z1": z * 0.08,
            "hole_shift": y * 0.03,
            "handle_shift": y * 0.03,
            "mul_1": 0.54,
            "mul_2": 0.45,
            "mul_3": z * 0.3,
        },
        "TRILLION": {
            "handle_y": y * 0.6,
            "handle_x": x * 0.6,
            "handle_z2": z * 0.28,
            "girdle_z1": z * 0.1,
            "girdle_y": -y * 0.1,
            "girdle_x": x * 0.005,
            "hole_z1": z * 0.28,
            "curve_profile_factor": 0.38,
        },
        "TRILLIANT": {
            "handle_y": y * 0.8,
            "handle_x": x * 0.8,
            "handle_z2": z * 0.4,
            "girdle_z1": z * 0.1,
            "girdle_y": y * 0.12,
            "girdle_x": x * 0.11,
            "hole_z1": z * 0.34,
            "curve_profile_factor": 0.1,
            "bevel_percent": 18.0,
            "bevel_segments": 10,
        },
        "TRIANGLE": {
            "handle_y": y * 0.6,
            "handle_x": x * 0.6,
            "girdle_z1": z * 0.1,
            "hole_y": y * 0.7,
            "hole_x": x * 0.7,
        },
    }[cut]
    return replace(CutterParams(cut=cut, **p), **overrides)


# Outlines
# ---------------------------

CURVE_POINTS = 64


def _profile_between(a: Vector, c: Vector, b: Vector, segments: int, profile: float) -> Piece:
    """Blender's bevel profile (a superellipse, 0.5 is an arc) from ``a`` to ``b`` around ``c``."""
    if segments == 1:
        return [a, b]
    r = -log(2) / log(sqrt(min(max(profile, 0.01), 0.999)))
    o = a + b - c
    return [o + (a - o) * u + (b - o) * v for u, v in _superellipse(r, segments)]


@cache
def _superellipse(r: float, segments: int) -> list[tuple[float, float]]:
    """Points on ``u^r + v^r = 1`` from (1, 0) to (0, 1), evenly spaced along the curve."""
    # Even steps of v up to the diagonal, then the mirror image.
    half = 0.5 ** (1 / r)
    fine = [((1 - v**r) ** (1 / r), v) for v in (half * i / 2000 for i in range(2001))]
    fine += [(v, u) for u, v in reversed(fine[:-1])]
    run = list(accumulate((dist(p, q) for p, q in pairwise(fine)), initial=0.0))
    return [
        tuple(float(np.interp(run[-1] * i / segments, run, axis)) for axis in zip(*fine)) for i in range(segments + 1)
    ]


def _bevel_corners(corners: list[Vector], width, segments: int, profile: float) -> list[Piece]:
    """``width(edge_length)`` is how far along an edge the corner is cut back."""
    arcs = []
    for prev, c, nxt in zip(corners[-1:] + corners[:-1], corners, corners[1:] + corners[:1]):
        a, b = (c + (q - c).normalized() * width((q - c).length) for q in (prev, nxt))
        arcs.append(_profile_between(a, c, b, segments, profile))
    return arcs


def _slerp(a: Vector, na: Vector, b: Vector, nb: Vector, along: Vector, t: float) -> Vector:
    """Point ``t`` of the arc from ``a`` to ``b`` that has those normals (interp_slerp_co_no_v3)."""
    side = (na + nb).cross(along).normalized()
    # The centre is where the planes across the arc at both ends meet.
    pa = side.cross(na)
    pb = side.cross(nb)
    det = pa.dot(pb.cross(side))
    if abs(det) < 1e-12:
        return a + (b - a) * t
    centre = (pb.cross(side) * pa.dot(a) + side.cross(pa) * pb.dot(b) + pa.cross(pb) * side.dot(b)) / det
    oa, ob = a - centre, b - centre
    ra, rb = oa.length, ob.length
    oa, ob = oa.normalized(), ob.normalized()
    om = acos(max(-1.0, min(1.0, oa.dot(ob))))
    if om < 1e-6:
        return a + (b - a) * t
    return centre + (oa * sin((1 - t) * om) + ob * sin(t * om)) / sin(om) * (ra + (rb - ra) * t)


def _bulge(a: Vector, b: Vector, factor: float, n: int = 24) -> Piece:
    """Blender's smooth subdivide of edge ``a b``, with end normals pointing away from the centre."""
    na, nb = a.normalized(), b.normalized()
    along = (a - b).normalized()

    def mirrored(v):
        return v - along * (2 * v.dot(along))

    pts = []
    for i in range(n + 1):
        t = i / n
        flat = a + (b - a) * t
        from_a = _slerp(a, na, b, mirrored(na), along, t)
        from_b = _slerp(a, mirrored(nb), b, nb, along, t)
        pts.append(flat + (from_a + (from_b - from_a) * t - flat) * factor)
    return pts


def _marquise(mul_1: float, mul_2: float) -> list[Piece]:
    res = CURVE_POINTS // 4 + 1
    m1 = m2 = 1.0
    quarter = []
    for i in range(res):
        t = pi / 2 * i / (res - 1)
        quarter.append((-sin(t), cos(t) * m1))
        m1 *= (mul_1 * m2 - 1) / res + 1
        m2 *= mul_2 / res + 1
    left = quarter + [(x, -y) for x, y in reversed(quarter[:-1])]
    return [[Vector(x, y) for x, y in left], [Vector(-x, y) for x, y in reversed(left)]]


def _pear(mul_1: float, mul_2: float) -> list[Piece]:
    res = CURVE_POINTS + 1
    left = []
    for i in range(res):
        t = pi * i / (res - 1)
        left.append((-sin(t) * ((res - i) / res * mul_1) ** mul_2, cos(t)))
    left[-1] = (0.0, -1.0)
    left[0] = (0.0, 1.0)
    # One curve from the tip, over the round end, back to the tip.
    return [[Vector(x, y) for x, y in reversed(left)] + [Vector(-x, y) for x, y in left[1:]]]


def _heart(mul_1: float, mul_2: float, mul_3: float) -> list[Piece]:
    res = CURVE_POINTS + 1
    left = []
    z, m1 = -mul_3, -mul_1
    for i in range(res):
        t = pi * i / (res - 1)
        left.append([-sin(t) if 0 < i < res - 1 else 0.0, cos(t) + m1 + 0.2, z])
        if m1 < 0:
            m1 -= m1 / (res / 5)
        if z < 0:
            z -= z / (res / 12)
    m2 = -mul_2
    for co in reversed(left):
        if m2 < 0:
            co[1] += m2
            m2 -= m2 / (res / 4)
    return [[Vector(*c) for c in left], [Vector(-x, y, z) for x, y, z in reversed(left)]]


def _outline(p: CutterParams):
    """Return ``outline(x, y, z, shift)`` giving the pieces of one horizontal section."""
    shape = lib.CUTS[p.cut].shape

    def ellipse(x, y, z, shift=0.0):
        # The major axis comes first, whichever way the stone is longer.
        x_dir = (0, 1, 0) if y >= x else (1, 0, 0)
        return Wire([Edge.make_ellipse(max(x, y), min(x, y), Plane((0, shift, z), x_dir=x_dir))])

    if p.cut == "OVAL" and not p.curve_seat:
        return ellipse

    if shape == lib.FANTASY:
        if p.cut == "MARQUISE":
            unit = _marquise(p.mul_1, p.mul_2)
        elif p.cut == "PEAR":
            unit = _pear(p.mul_1, p.mul_2)
        elif p.cut == "HEART":
            unit = _heart(p.mul_1, p.mul_2, p.mul_3)
        else:
            n = CURVE_POINTS
            unit = [[Vector(-sin(tau * i / n), cos(tau * i / n)) for i in range(n + 1)]]

        def fantasy(x, y, z, shift=0.0, follow_z=False):
            return [[Vector(c.X * x, c.Y * y + shift, c.Z - z if follow_z else z) for c in q] for q in unit]

        return fantasy

    def polygon(x, y, z, shift=0.0):
        if shape == lib.TRIANGLE:
            corners = [Vector(x, y / 3, 0), Vector(-x, y / 3, 0), Vector(0, -y / 1.5, 0)]
        else:
            corners = [Vector(x, y, 0), Vector(-x, y, 0), Vector(-x, -y, 0), Vector(x, -y, 0)]
        if shape == lib.RECTANGLE:
            bevel, width = p.bevel_width, lambda length: min(p.bevel_width, length / 2)
        else:
            bevel, width = p.bevel_percent, lambda length: length * p.bevel_percent / 100
        arcs = [[c] for c in corners]
        if bevel:
            arcs = _bevel_corners(corners, width, p.bevel_segments, p.bevel_profile)
        pieces = []
        for arc, nxt in zip(arcs, arcs[1:] + arcs[:1]):
            if len(arc) > 1:
                pieces.append(arc)
            a, b = arc[-1], nxt[0]
            if (b - a).length > 1e-7:
                curved = shape == lib.TRIANGLE and p.curve_profile_factor
                pieces.append(_bulge(a, b, p.curve_profile_factor) if curved else [a, b])
        return [[Vector(q.X, q.Y, z) for q in piece] for piece in pieces]

    return polygon


# Solids
# ---------------------------


def _ring(pieces: list[Piece]) -> list[Vector]:
    return [v for piece in pieces for v in piece[:-1]]


def _rect_ridge(levels: list[list[Piece]], depth: float, scale_y: float) -> Solid:
    """Close a rectangular seat along a ridge: each short side collapses to one point."""
    rings = [_ring(level) for level in levels]
    last = [Vector(v.X, v.Y * scale_y, depth) for v in rings[-1]]
    ends = {}
    for sign in (1, -1):
        mids = [(a + b) / 2 for a, b in zip(last, last[1:] + last[:1]) if a.Y * sign > 0 and b.Y * sign > 0]
        ends[sign] = sum(mids, Vector()) / len(mids)
    rings.append([ends[1 if v.Y > 0 else -1] for v in last])
    n = len(last)
    verts = [v for ring in rings for v in ring]
    faces = [list(range(n))]
    for k in range(len(rings) - 1):
        faces += [[k * n + i, (k + 1) * n + i, (k + 1) * n + (i + 1) % n, k * n + (i + 1) % n] for i in range(n)]
    return faceted(verts, faces)


def _revolved(profile: list[Piece]) -> Solid:
    """Revolve an XZ profile, given top to bottom as pieces that start and end on the axis."""
    # Curves are drawn from the axis outward; the other way they break in STEP files (see prongs.py).
    edges = [e for q in profile for e in ([Edge.make_line(*q)] if len(q) == 2 else curve(q[::-1]))]
    edges.append(Edge.make_line(profile[-1][-1], profile[0][0]))
    return Solid.revolve(Face(Wire(edges)), 360, Axis.Z)


def cutter_solid(p: CutterParams, dim: tuple[float, float, float]) -> Solid:
    """The cutter of a gem of ``dim``, with the girdle centre at the origin."""
    gx, gy, gz = dim
    shape = lib.CUTS[p.cut].shape
    depth = gz * p.seat_depth

    handle = [p.handle_x / 2, p.handle_y / 2]
    girdle = [gx / 2 + p.girdle_x, gy / 2 + p.girdle_y]
    hole = [p.hole_x / 2, (p.hole_y if p.hole else p.culet_size) / 2]
    girdle_top = p.girdle_z1 if p.handle else p.table_z
    girdle_bottom = -p.girdle_z2 - depth
    hole_top = -(p.hole_z1 if p.hole else p.culet_z) - depth

    if shape in {lib.SQUARE, lib.ROUND}:
        for s in (handle, girdle, hole):
            s[0] = s[1]
    elif shape == lib.TRIANGLE:
        handle[1], girdle[1], hole[1] = p.handle_y, gy + p.girdle_y, p.hole_y
    elif shape == lib.RECTANGLE or p.cut in {"OVAL", "MARQUISE", "PEAR"}:
        girdle[0] = gx / 2 + p.girdle_y

    corner_z = (girdle_bottom + hole_top) / 2 * 1.4

    if shape == lib.ROUND:
        pts = [Vector(0, 0, p.handle_z1), Vector(handle[0], 0, p.handle_z1), Vector(handle[0], 0, p.handle_z2)]
        if not p.handle:
            pts = [Vector(0, 0, girdle_top)]
        pts += [Vector(girdle[0], 0, girdle_top), Vector(girdle[0], 0, girdle_bottom)]
        below = [Vector(0, 0, hole_top)]
        if p.hole:
            below = [Vector(hole[0], 0, hole_top), Vector(hole[0], 0, -p.hole_z2), Vector(0, 0, -p.hole_z2)]
        profile = [[a, b] for a, b in pairwise(pts)]
        if p.curve_seat:
            corner = Vector(girdle[0], 0, corner_z)
            seat = _profile_between(pts[-1], corner, below[0], p.curve_seat_segments, p.curve_seat_profile)
        else:
            seat = [pts[-1], below[0]]
        return _revolved([*profile, seat, *([a, b] for a, b in pairwise(below))])

    outline = _outline(p)
    shifts = (p.handle_shift, p.hole_shift) if p.cut in {"PEAR", "HEART"} else (0.0, 0.0)
    levels = []
    if p.handle:
        levels += [outline(*handle, p.handle_z1, shifts[0]), outline(*handle, p.handle_z2, shifts[0])]
    levels.append(outline(*girdle, girdle_top))
    bottom = outline(*girdle, girdle_bottom, follow_z=True) if p.cut == "HEART" else outline(*girdle, girdle_bottom)
    levels.append(bottom)

    if not p.hole and shape == lib.RECTANGLE:
        if p.curve_seat:
            raise NotImplementedError("A curved seat on a rectangular cutter needs the hole switched on")
        return _rect_ridge(levels, hole_top, hole[1] / girdle[1])

    if p.hole:
        below = [outline(*hole, hole_top, shifts[1]), outline(*hole, -p.hole_z2, shifts[1])]
    else:
        below = [Vector(0, gy / 4 - p.hole_shift if p.cut == "PEAR" else 0, hole_top)]

    if p.curve_seat:
        rows = [
            [
                _profile_between(
                    v,
                    Vector(v.X, v.Y, corner_z),
                    below[0][i][j] if p.hole else below[0],
                    p.curve_seat_segments,
                    p.curve_seat_profile,
                )
                for j, v in enumerate(piece)
            ]
            for i, piece in enumerate(bottom)
        ]
        levels += [[[col[k] for col in piece] for piece in rows] for k in range(1, p.curve_seat_segments)]

    return stacked(levels + below, periodic=p.cut == "OVAL")


def cutter(gem: Gem, **overrides) -> Solid:
    """The seat cutter of ``gem``, in place. ``overrides`` are :class:`CutterParams` settings."""
    s = cutter_solid(cutter_preset(gem.cut, gem.dim, **overrides), gem.dim).moved(gem.location)
    s.label = f"Cutter {lib.CUTS[gem.cut].name}"
    return s
