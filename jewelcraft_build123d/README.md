# JewelCraft for build123d

JewelCraft's gems, seat cutters, prongs and weights as exact CAD solids in
[build123d](https://github.com/gumyr/build123d). It needs Python 3.12+ and `pip install build123d`,
not Blender, and exports STEP files.

```python
from build123d import Location
from jewelcraft_build123d import Gem, cutter, prongs

gem = Gem("round", 6.5, stone="diamond", location=Location((0, 0, 14)))
seat = cutter(gem, hole=False)  # any Add Cutter setting
claws = prongs(gem, number=4, symmetry=False)  # any Add Prongs setting
print(gem.carats)
```

A full ring: `python -m jewelcraft_build123d.examples.solitaire out_dir 7 1.0` (US size, carats).

Presets are JewelCraft's own. Round, oval and curved outlines are true curves instead of 32 to 64
segments, so those parts are up to 0.75% larger in volume than the Blender meshes.

## What carries over

| JewelCraft feature | Status | Effort |
| --- | --- | --- |
| Gems: 17 cuts, 18 stones, carats | Done | |
| Add Cutter, all cuts and presets | Done, except a curved seat with no hole on baguette and emerald | |
| Add Prongs, all presets | Done | |
| Metal weight, ring diameter from US, UK, CH sizes | Done | |
| JP and HK ring sizes, sizes from a measured ring | Not started | Small |
| Gem overlap check, design report, gem map | Not started | Small: calculations and drawing |
| Distribute on curve, size curve, instance on faces | Not started | Medium |
| Microprongs, auto prongs, spacing tool | Not started | Medium |
| Asset library, viewport overlays, panels | Blender interface only | Not portable |

## Limits seen in tests (build123d 0.15.0)

- A band with 42 stones, their seats and 84 prongs built in 4 to 7 seconds and was valid.
- Twelve filigree scrolls whose wires overlap themselves took 13 seconds and gave an invalid solid.
  Four clean scrolls joined correctly in 2 seconds.
- A 100 x 100 point relief took 9 seconds to fit, and then cutting it returned an empty solid with
  no error. A 40 x 40 one worked. Use a mesh tool for dense relief and filigree.
- `volume` is off by up to 3% on faces that hold long splines, so outlines here are short Bezier
  curves. Keep that in mind when weighing your own spline shapes.

## Tests

`pytest jewelcraft_build123d`. Volumes and bounds are compared with JewelCraft's own code run in
Blender (`tests/blender_reference.py`).

GPL-3.0-or-later, like JewelCraft.
