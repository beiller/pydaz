# pydaz2

Clean-room DAZ Studio (`.dsf`/`.duf`) parser and layer-based glTF 2.0
character exporter.

See **ARCHITECTURE.md** for format facts, the layer model, pipeline details,
and glTF conventions.

## Layout

```
pydaz/data_types.py          all pydaz dataclasses (DAZ schema, state, conform)
pydaz/daz_schema.py          functional parsers for DAZ JSON
pydaz/daz_state.py           evaluated DAZ character state from base + layers
pydaz/conform.py             barycentric conforming for secondary meshes
pydaz/iray_material.py       Iray material extraction (base color, alpha, PBR factors)
pydaz/exporters/gltf_min.py  glTF 2.0 writer and CLI entry point
pydaz/tests/test_parsing.py  schema/data-type tests (synthetic, no DAZ library needed)
pydaz/tests/test_exporter.py glTF exporter tests (synthetic, no DAZ library needed)
```

## Install

```bash
pip install .
```

For development:

```bash
pip install -e .
```

## Quick start

```bash
export DAZ_LIBRARY="/path/to/your/DAZ/My Library"
daz2gltf \
    "/data/<Your Figure>/<Figure>.dsf" \
    --out /tmp/out.glb
```

From a source checkout, the module form also works:

```bash
python3 -m pydaz \
    "/data/<Your Figure>/<Figure>.dsf" \
    --out /tmp/out.glb
```

Tests (synthetic fixtures, no DAZ library required):

```bash
python3 -m pytest pydaz/tests
# or run a single suite directly:
python3 -m pydaz.tests.test_parsing
python3 -m pydaz.tests.test_exporter
```

Flags:
- `--layer PATH` (repeatable): apply a DAZ layer asset after the base.
  Layers may be morph `.dsf` files, character/shape `.duf` files, material
  `.duf` files, or pose `.duf` files.
- `--conform PATH` (repeatable): explicitly load a clothing `.dsf`, apply scene
  morphs for that asset, conform it to the base figure, and export it as an
  extra mesh.
- If the base asset is a scene `.duf`, the selected top-level object is exported
  as the base figure, and conforming meshes under that object are exported as
  extra meshes.
- `--object N`: top-level scene object index to export (default `0`).
- `--list-objects`: list top-level scene objects as `0..n-1` and exit.
- `--frame N`: animation frame sampled from layer presets (default `0`).
- `--tex-size N`: max embedded texture dimension (`0` disables textures).
  Base color comes from the Iray `diffuse` slot; `Cutout Opacity` is composited
  into the texture alpha channel and exported with `alphaMode: MASK`.
- `--out X.glb` (single file) or `--out X.gltf` (split .gltf + .bin).
- `--library PATH`: DAZ library root (default `$DAZ_LIBRARY`).
- `--verbose`: print morph, pose, and geometry diagnostics.

Example layered character export:

```bash
daz2gltf \
    "/data/<Your Figure>/<Figure>.dsf" \
    --layer "/data/<Shape Layer>/<Shape>.duf" \
    --layer "/data/<Skin Layer>/<Skin>.duf" \
    --layer "/data/<Pose Layer>/<Pose>.duf" \
    --frame 0 \
    --tex-size 2048 \
    --out /tmp/out.glb
```

Example scene export. List top-level scene objects, then export one:

```bash
daz2gltf --list-objects "/Scenes/<Your Scene>/<scene>.duf"
daz2gltf \
    "/Scenes/<Your Scene>/<scene>.duf" \
    --object 0 \
    --tex-size 2048 \
    --out /tmp/out.glb
```

A bare figure `.dsf` has no scene materials and falls back to placeholder colors.
Textures and posed characters come from layer assets (scene/character/pose
`.duf` files).

Requires Python 3.10+, numpy, and Pillow.
