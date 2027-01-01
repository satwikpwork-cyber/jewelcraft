# SPDX-License-Identifier: GPL-3.0-or-later
"""Regenerate ``blender_reference.json`` with JewelCraft's own mesh code.

Run from the repository root with Blender's Python module: ``pip install bpy`` and then
``python jewelcraft_build123d/tests/blender_reference.py``. Only needed after the add-on's prong or
cutter code changes.
"""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import bpy  # noqa: F401  (has to come first: it provides bmesh and mathutils)


# isort: split
import bmesh
from mathutils import Vector


HERE = Path(__file__).parent
SOURCE = HERE.parents[1] / "source"

# Empty packages, so that the geometry modules load without registering the add-on.
for name in ("", ".lib", ".operators", ".operators.add_cutter", ".operators.add_prongs"):
    module = ModuleType("jc" + name)
    module.__path__ = [str(SOURCE.joinpath(*name.split(".")))]
    sys.modules[module.__name__] = module

cutter_mesh = importlib.import_module("jc.operators.add_cutter.cutter_mesh")
cutter_presets = importlib.import_module("jc.operators.add_cutter.cutter_presets")
prongs_mesh = importlib.import_module("jc.operators.add_prongs.prongs_mesh")
prongs_presets = importlib.import_module("jc.operators.add_prongs.prongs_presets")
gemlib = importlib.import_module("jc.lib.gemlib")

GEMS = json.loads((HERE.parent / "data" / "gem_meshes.json").read_text())


def measure(bm):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    co = [v.co for v in bm.verts]
    lo, hi = ([f(c[i] for c in co) for i in range(3)] for f in (min, max))
    return {"vol": abs(bm.calc_volume()), "lo": lo, "hi": hi}


def gem(cut, size):
    data = GEMS[gemlib.CUTS[cut].name]
    bm = bmesh.new()
    verts = [bm.verts.new(v) for v in data["verts"]]
    for f in data["faces"]:
        bm.faces.new([verts[i] for i in f])
    m = measure(bm)
    return Vector([(b - a) * size for a, b in zip(m["lo"], m["hi"])]), m["vol"] * size**3


def reference(cut, size, mode):
    shape = gemlib.CUTS[cut].shape
    dim, gem_vol = gem(cut, size)

    op = SimpleNamespace(cut=cut, shape=shape, mul_1=1.0, mul_2=1.0, mul_3=1.0)
    op.handle_dim, op.girdle_dim, op.hole_dim = (SimpleNamespace() for _ in range(3))
    cutter_presets.init_presets(op, dim)
    if mode == "closed":
        # What the operator's update callbacks do when Handle and Hole are switched off.
        op.use_handle = op.use_hole = False
        op.girdle_dim.z1, op.table_z = op.table_z, op.girdle_dim.z1
        op.hole_dim.z1, op.culet_z = op.culet_z, op.hole_dim.z1
        op.hole_dim.y, op.culet_size = op.culet_size, op.hole_dim.y

    prong = SimpleNamespace()
    prongs_presets.init_presets(prong, dim, cut, shape)
    if mode == "fine":
        op.detalization, prong.detalization = 512, 256

    return {
        "dim": list(dim),
        "gem_vol": gem_vol,
        "cutter": measure(cutter_mesh.get(op, dim, dim)),
        "prongs": measure(prongs_mesh.get(prong, dim.y)),
    }


out = {
    f"{cut}|{size}|{mode}": reference(cut, size, mode)
    for cut in gemlib.CUTS
    for size in (1.3, 5.0)
    for mode in (("preset", "closed", "fine") if cut in {"ROUND", "OVAL"} else ("preset", "closed"))
}
(HERE / "blender_reference.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"{len(out)} reference shapes written")
