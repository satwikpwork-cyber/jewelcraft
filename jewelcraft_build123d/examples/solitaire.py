# SPDX-License-Identifier: GPL-3.0-or-later
"""A solitaire ring: band, head with a cut seat, four notched prongs and a round diamond.

Run: python -m jewelcraft_build123d.examples.solitaire out_dir [ring_size_us] [carats]
"""

import sys
from pathlib import Path

from build123d import Color, Compound, Location, Plane, Solid, export_gltf, export_step, export_stl

from jewelcraft_build123d import Gem, cutter, metal_weight, prongs, ring_diameter, round_diamond_size


def solitaire(size_us: float = 7, ct: float = 1.0, wire: float = 1.1) -> tuple[Solid, Gem]:
    """Return the metal and the stone. ``wire`` is the radius of the band's cross-section."""
    hole = ring_diameter(size_us) / 2
    d = round_diamond_size(ct)
    # High enough that the point of the seat stays above the band.
    girdle = hole + 2 * wire + d * 0.49
    gem = Gem("round", d, location=Location((0, 0, girdle)))

    band = Solid.make_torus(hole + wire, wire, Plane.XZ)
    foot = hole + 0.85 * wire
    top = girdle - 0.3
    head = Solid.make_cone(d * 0.2, d * 0.54, top - foot, Plane.XY.offset(foot))
    seat = cutter(gem, hole=False)
    claws = prongs(gem, number=4, symmetry=False, position=45, intersection=30)

    # Cutting the stone out last notches the prongs around its girdle.
    metal = (band + (head - seat)).fuse(*claws) - gem.solid()
    return metal.solid(), gem


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    size = float(sys.argv[2]) if len(sys.argv) > 2 else 7
    ct = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    out.mkdir(parents=True, exist_ok=True)

    metal, gem = solitaire(size, ct)
    stone = gem.solid()
    metal.label, metal.color = "Metal", Color(0.95, 0.78, 0.35)
    stone.color = Color(0.85, 0.93, 1.0, 0.6)
    ring = Compound(label="Solitaire", children=[metal, stone])
    export_step(ring, out / "solitaire.step")
    export_gltf(ring, out / "solitaire.glb", binary=True, linear_deflection=0.01, angular_deflection=0.1)
    export_stl(metal, out / "solitaire_metal.stl", tolerance=0.005, angular_tolerance=0.1)

    print(f"Ring size US {size:g}, inner diameter {ring_diameter(size):.2f} mm")
    print(f"{gem.stone.title()} {gem.dim[0]:.2f} mm, {gem.carats:g} ct")
    print(f"Metal {metal.volume:.2f} mm3, {metal_weight(metal.volume):.2f} g in 18K yellow gold")


if __name__ == "__main__":
    main()
