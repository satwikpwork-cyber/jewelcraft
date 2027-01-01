# SPDX-License-Identifier: GPL-3.0-or-later
"""The two solid builders everything else is made of: faceted solids and stacked outlines."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from build123d import Edge, Face, Shell, Solid, Vector, Vertex, Wire


# A piece of an outline: two points make a straight edge, more make one smooth curve through them.
Piece = list[Vector]


def _check(solid: Solid, what: str) -> Solid:
    if solid.volume < 0:
        solid = Solid(Shell([-f for f in solid.faces()]))
    if not solid.is_valid or solid.volume <= 0:
        raise ValueError(f"{what}: these parameters do not make a valid solid")
    return solid


def _planar(pts: list[Vector], tol: float) -> bool:
    n = sum((a.cross(b) for a, b in zip(pts, pts[1:] + pts[:1])), Vector()).normalized()
    return all(abs((p - pts[0]).dot(n)) <= tol for p in pts)


def faceted(verts: Sequence[Vector], faces: Sequence[Sequence[int]], tol: float = 1e-6) -> Solid:
    """A solid from a closed polygon mesh. A polygon that is not flat is split into triangles."""
    out = []
    for f in faces:
        pts = [verts[i] for i in f]
        pts = [p for i, p in enumerate(pts) if (p - pts[i - 1]).length > 1e-7]
        if len(pts) < 3:
            continue
        polys = [pts] if _planar(pts, tol) else [[pts[0], a, b] for a, b in pairwise(pts[1:])]
        out += [Face(Wire.make_polygon(p, close=True)) for p in polys]
    return _check(Solid(Shell(out)), "faceted")


def _slopes(pts: list[Vector], periodic: bool) -> list[Vector]:
    """Derivatives of the curve through evenly parametrised ``pts`` (fourth order differences)."""
    n = len(pts) - 1
    central = {-2: 1, -1: -8, 1: 8, 2: -1}
    edge = {0: -25, 1: 48, 2: -36, 3: 16, 4: -3}
    inner = {-1: -3, 0: -10, 1: 18, 2: -6, 3: 1}
    out = []
    for i in range(n + 1):
        sign = 1
        if periodic:
            stencil = central
        else:
            near = min(i, n - i)
            stencil = (edge, inner)[near] if near < 2 else central
            if near < 2 and i > near:
                sign = -1
        total = Vector()
        for k, weight in stencil.items():
            j = i + sign * k
            total += pts[j % n if periodic else j] * (weight * sign / 12)
        out.append(total)
    return out


def curve(pts: list[Vector], spans: int = 4, periodic: bool = False) -> list[Edge]:
    """A smooth curve through evenly parametrised points, as ``spans`` cubic Bezier edges.

    Not one B-spline edge, because the kernel's volume integral is a few percent off on faces that
    hold many spline spans. That would silently corrupt metal weights.
    """
    n = len(pts) - 1
    d = _slopes(pts, periodic)
    knots = sorted({round(n * i / spans) for i in range(spans + 1)})
    return [
        Edge.make_bezier(pts[a], pts[a] + d[a] * (b - a) / 3, pts[b] - d[b] * (b - a) / 3, pts[b])
        for a, b in pairwise(knots)
    ]


def _wire(pieces: list[Piece], periodic: bool) -> Wire:
    edges = []
    for pts in pieces:
        if len(pts) == 2:
            edges.append(Edge.make_line(*pts))
        else:
            # About 22 degrees per span: whole outlines, then half outlines, then corner arcs.
            n = len(pts) - 1
            edges += curve(pts, 16 if periodic or n > 64 else 8 if n >= 32 else 4, periodic)
    return Wire(edges)


def stacked(levels: Sequence[list[Piece] | Wire | Vector], periodic: bool = False) -> Solid:
    """Join outlines top to bottom with straight walls. The last level may be a single point.

    ``periodic`` closes one-curve outlines without a corner (an oval, as opposed to a pear).
    """
    sections = [
        q if isinstance(q, Wire) else Vertex(*q) if isinstance(q, Vector) else _wire(q, periodic) for q in levels
    ]
    return _check(Solid.loft(sections, ruled=True), "stacked")
