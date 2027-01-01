# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with ``pytest jewelcraft_build123d``. Needs build123d, not Blender.

``data/blender_reference.json`` holds volumes and bounds made by JewelCraft's own mesh code in
Blender (see ``blender_reference.py``), so the port is checked against the original add-on.
"""

import ast
import json
from math import pi
from pathlib import Path

import pytest
from build123d import Location, export_step, import_step

from jewelcraft_build123d import (
    Gem,
    carats,
    cutter,
    cutter_preset,
    cutter_solid,
    library,
    metal_weight,
    prong_preset,
    prong_solids,
    prongs,
    ring_diameter,
    round_diamond_size,
)
from jewelcraft_build123d.examples.solitaire import solitaire


SOURCE = Path(__file__).parents[2] / "source"
REF = json.loads((Path(__file__).parent / "blender_reference.json").read_text())
CUTS = list(library.CUTS)


def step_round_trip(solid, path):
    export_step(solid, path / "s.step")
    return import_step(path / "s.step").solids()


def bounds(*shapes):
    """Measured on a fine mesh: the kernel's own box is loose around a tilted dome."""
    pts = [tuple(v) for s in shapes for v in s.tessellate(1e-3, 0.1)[0]]
    return [*map(min, zip(*pts)), *map(max, zip(*pts))]


@pytest.mark.parametrize("key", list(REF))
def test_matches_blender(key):
    cut, _, mode = key.split("|")
    ref = REF[key]
    dim = tuple(ref["dim"])
    options = {"hole": False, "handle": False} if mode == "closed" else {}
    got = cutter_solid(cutter_preset(cut, dim, **options), dim)
    assert got.is_valid
    # Blender draws circles as 32 to 64 sides, which loses up to 0.65% of the volume. Outlines
    # with straight sides, and circles drawn with 512 sides, have to agree closely.
    flat = library.CUTS[cut].shape in {library.SQUARE, library.RECTANGLE} and cut != "CUSHION" or cut == "TRIANGLE"
    tol = 1e-5 if flat else 1e-4 if mode == "fine" else 7e-3
    assert got.volume == pytest.approx(ref["cutter"]["vol"], rel=tol)
    assert bounds(got) == pytest.approx(ref["cutter"]["lo"] + ref["cutter"]["hi"], abs=2e-3 * dim[1])

    claws = prong_solids(prong_preset(cut, dim), dim[1])
    assert sum(s.volume for s in claws) == pytest.approx(ref["prongs"]["vol"], rel=2e-4 if mode == "fine" else 8e-3)
    assert bounds(*claws) == pytest.approx(ref["prongs"]["lo"] + ref["prongs"]["hi"], abs=5e-3 * dim[1])


@pytest.mark.parametrize("cut", CUTS)
def test_gem(cut, tmp_path):
    gem = Gem(cut, 1.3)
    solid = gem.solid()
    assert solid.is_valid
    assert solid.volume == pytest.approx(REF[f"{cut}|1.3|preset"]["gem_vol"], rel=1e-5)
    assert tuple(solid.bounding_box().size) == pytest.approx(gem.dim, abs=1e-6)
    (back,) = step_round_trip(solid, tmp_path)
    assert back.is_valid and back.volume == pytest.approx(solid.volume, rel=1e-5)


@pytest.mark.parametrize("cut", CUTS)
def test_step_keeps_settings(cut, tmp_path):
    """A STEP file that opens elsewhere with a broken dome or seat is worse than none."""
    gem = Gem(cut, 5)
    for solid in (cutter(gem), cutter(gem, hole=False, handle=False), prongs(gem, taper=0.3)[0]):
        (back,) = step_round_trip(solid, tmp_path)
        assert back.is_valid and back.volume == pytest.approx(solid.volume, rel=1e-4)


@pytest.mark.parametrize("cut", ["ROUND", "OVAL", "PEAR", "SQUARE", "EMERALD"])
@pytest.mark.parametrize("hole", [True, False])
def test_curved_seat(cut, hole, tmp_path):
    gem = Gem(cut, 5)
    if cut == "EMERALD" and not hole:
        with pytest.raises(NotImplementedError):
            cutter(gem, curve_seat=True, hole=False)
        return
    curved = cutter(gem, curve_seat=True, hole=hole)
    assert curved.volume > cutter(gem, hole=hole).volume
    (back,) = step_round_trip(curved, tmp_path)
    assert back.is_valid and back.volume == pytest.approx(curved.volume, rel=1e-4)


def test_gem_ratio():
    # JewelCraft makes a 6 mm oval 4 mm wide, and leaves a 4 mm one at its drawn 0.625 ratio.
    assert Gem("oval", 6).dim[:2] == pytest.approx((4, 6), abs=1e-5)
    assert Gem("oval", 4).dim[:2] == pytest.approx((2.5, 4), abs=1e-5)


def test_solitaire(tmp_path):
    metal, gem = solitaire()
    assert metal.is_valid and len(metal.solids()) == 1
    assert (metal & gem.solid()).volume == pytest.approx(0, abs=1e-6)
    (back,) = step_round_trip(metal, tmp_path)
    assert back.is_valid and back.volume == pytest.approx(metal.volume, rel=1e-5)


def test_placement():
    gem = Gem("pear", 5, location=Location((3, 4, 5), (0, 90, 0)))
    moved = gem.moved(Location((1, 0, 0)))
    for a, b in ((gem.solid(), moved.solid()), (cutter(gem), cutter(moved)), (prongs(gem)[1], prongs(moved)[1])):
        assert tuple(b.center() - a.center()) == pytest.approx((1, 0, 0), abs=1e-6)


def test_weights_and_sizes():
    assert round_diamond_size(1) == 6.49
    assert Gem("round", 6.49).carats == 0.999
    assert carats("ruby", "oval", (4, 6, 2.6)) == pytest.approx(0.451, abs=2e-3)
    assert metal_weight(1000, "yellow gold 18k") == pytest.approx(15.53)
    assert ring_diameter(7) * pi == pytest.approx(54.4112)
    for bad in (lambda: Gem("rond"), lambda: Gem(stone="glass"), lambda: Gem(size=0), lambda: metal_weight(1, "mud")):
        with pytest.raises(ValueError):
            bad()


def _table(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return node.value
    raise KeyError(name)


def test_tables_follow_the_addon():
    """Fails when JewelCraft changes a density, a cut or an alloy that this package copied."""
    path = SOURCE / "lib" / "gemlib.py"
    consts = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            consts[node.targets[0].id] = node.value.value

    def value(node):
        return consts[node.id] if isinstance(node, ast.Name) else node.value

    stones = _table(path, "STONES")
    assert {k.value: value(v.args[1]) for k, v in zip(stones.keys, stones.values)} == library.STONES
    cuts = _table(path, "CUTS")
    theirs = {
        k.value: (v.args[0].value, v.args[1].id[6:].lower(), v.args[2].id[4:].lower(), v.args[3].value)
        for k, v in zip(cuts.keys, cuts.values)
    }
    assert theirs == {k: tuple(v) for k, v in library.CUTS.items()}
    alloys = json.loads((SOURCE / "assets" / "weighting" / "Precious.json").read_text(encoding="utf-8"))
    assert {a["name"]: a["density"] for a in alloys} == library.ALLOYS
