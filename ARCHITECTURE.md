# Architecture

Current state of `pydaz2`: a clean-room DAZ Studio (`.dsf`/`.duf`) parser and
layer-based glTF 2.0 character exporter. Everything below was verified
against real files in a local DAZ Studio library, not against documentation.

## Layout

- **`pydaz/data_types.py`** - all pydaz dataclasses: DAZ asset schema types
  (`DazFile`, `Geometry`, `Node`, `Skin`, `Material`, ...), character state,
  conformed mesh, Iray material, and conform context.
- **`pydaz/daz_schema.py`** - functional parsers that turn decoded DAZ JSON
  dicts into the dataclasses in `data_types.py`.
- **`pydaz/daz_state.py`** - DAZ character state builder: loads a base figure
  plus repeatable layer assets, evaluates morphs/pose/materials, and computes
  the shaped rest bind, posed local transforms, and root transforms. Also
   discovers conforming geometry nodes under the selected top-level scene
   object, evaluates scene morphs/formulas targeting each node, and loads them
   as conformed meshes.
- **`pydaz/conform.py`** - barycentric conforming: transfers base-figure morph
  deltas to secondary meshes using grid-accelerated closest-point barycentric
  weights.
- **`pydaz/iray_material.py`** - small Iray material model: extracts base color,
  cutout opacity, normal map path, and scalar metallic/roughness factors from
  DAZ `studio_material_channels`.
- **`pydaz/exporters/gltf_min.py`** - glTF 2.0 writer and CLI: converts a
  `DazCharacterState` into mesh arrays, skinning, one-frame pose animation,
  material groups, and embedded base-color textures. Supports single-character
  export and multi-mesh scene export with conformed clothing/hair/prop meshes.
- **`pydaz/tests/test_parsing.py`** - schema/data-type tests over synthetic DAZ
  JSON (no DAZ library needed). Run: `python3 -m pydaz.tests.test_parsing`.
- **`pydaz/tests/test_exporter.py`** - glTF exporter tests that build a
  synthetic character state and assert the emitted GLB (no DAZ library needed).

## DAZ format facts (verified, non-obvious)

- A **figure `.dsf`** has `file_version`, `asset_info`, `geometry_library`,
  `node_library`, `modifier_library`. No scene. A **scene `.duf`** has
  `scene.nodes` / `scene.materials` referencing figures/geometries *by URL*.
- All numeric arrays are wrapped in `{count, values}` dicts. Transforms are
  channel lists: `center_point`, `orientation`, `scale`, `translation` are
  each lists of `{id: x|y|z, value}` objects.
- Geometry `polylist` entries are `[face_id, material_group_index, v0, v1,
   ...]`; base figures are typically all quads, other assets contain triangles
   and n-gons.
- **Rest transforms are absolute figure-space, not parent-relative.**
  `center_point`, `orientation`, and `scale` describe the node's rest world
  matrix directly: `T(center_point) @ R(orientation) @ S(scale *
  general_scale)`. The glTF rest local transform is derived as
  `inv(parent_world) @ child_world`. `orientation` is in **degrees** and is
  applied in the node's `rotation_order` (e.g. `YZX`).
- **Pose channels are local offsets, not absolute transforms.** The animated
  `translation`, `rotation`, and `scale` channels are zero at rest and form a
  per-bone local pose offset
  `P = T(translation) @ R(rotation) @ S(scale)`, where `rotation` is in
  degrees and uses the same `rotation_order`. Do **not** combine
  `orientation` and `rotation` into one Euler angle, and do **not** rebuild
  posed world matrices from `center_point` alone: child bones would stop
  following posed parents. Posed world transforms must compose through the
  rest hierarchy:
  `world_posed(child) = world_posed(parent) @ local_rest(child) @ P(child)`.
   The exporter keeps the shaped rest bind for `inverseBindMatrices` and
   exports the resulting posed local transforms as a one-frame glTF
   animation.
- `end_point` channels are supported for shape/pose deltas. An end-point
  change is converted into a local scale/rotation offset that moves the bone
  tip from `center_point + end_point_delta - center_point_delta` while keeping
  the rest bind matrix unchanged at zero delta.
- **UVs live in separate `.dsf` files**, referenced by
  `geometry.default_uv_set`. Their `uvs.count` (18332) exceeds the vertex
  count (16556) because of seam/hard-edge splits; `polygon_vertex_indices`
  (`[face_array_index, vertex_index, uv_index]`) are sparse per-corner
  overrides.
- Skin bindings hide inside `modifier_library` as a modifier whose `extra`
  contains `type: skin_settings`. Joint ids are bone **names**; weights are
  `(vertex, weight)` pairs per joint.
- Morphs are separate `.dsf` files whose modifiers carry `morph.deltas`
  (`[vid, dx, dy, dz]`) and/or `formulas`. Apply as `vert += delta * amount`.
- Scene `.duf` files may also store local modifiers in their top-level
  `modifier_library` and attach them to nodes/geometries through
  `scene.modifiers` entries whose `url` is a local `#fragment` reference.
  These local morphs/formulas target the named `parent` and must be evaluated
  per conforming mesh. Formula presets count: if a scene morph has no direct
  vertex deltas but formulas drive other morphs, the driven morphs are applied
  when their modifier `parent` targets the mesh.
- Hidden base morphs in an asset's `Morphs/DAZ 3D/Base/` directory can be
  default-on (`group: /Hidden`, non-zero channel value). DAZ applies them
  implicitly, so the exporter applies them to conforming meshes before scene
  morphs.
- Uber-material texture slots appear in `extra` entries of type
  `studio_material_channels`. The top-level `diffuse` key holds the albedo: a
   `float_color` channel with `value` (tint) and `image_file`. Body textures
   live in a scene `.duf`, not the body `.dsf`.
- Files are gzip or plain JSON - check the `\x1f\x8b` magic before
  `json.load`. URLs are percent-encoded; resolve paths **case-insensitively**
  (`DAZ%203D` vs `Daz 3D` both occur on disk).

## Layer export model

The exporter has one content surface: repeatable `--layer` assets. There is
no separate `--morph`, `--texture`, `--shape`, or `--skin` option.

- The **base** argument is a figure `.dsf` or a scene `.duf`. For a scene,
  `--object N` selects the top-level geometry node (`0..n-1`, default `0`);
  `--list-objects` prints those nodes. The selected node provides geometry,
  rest skeleton, skin bind, and base materials.
- Each **layer** is a DAZ asset (`.dsf` or `.duf`) applied after the base, in
  command-line order. A layer may contribute:
  - morph values and formula outputs (vertex deltas and node shape deltas);
  - material channel animations (skin/texture overrides);
  - node transform animations (`translation`, `rotation`, `scale`), which are
    sampled at `--frame` and exported as a one-frame glTF pose animation.
- `--frame` is an evaluation parameter, not a layer. It selects the keyframe
  sampled from every layer's animations.
- Shape deltas (from morph formulas) are baked into the rest bind skeleton
  and vertex positions. Pose deltas (from layer transform animations) are
  exported as an animation over that shaped rest bind; they are not baked
  into `inverseBindMatrices`.
- Local morph names are resolved by globbing the DAZ library
  (`data/**/Morphs/**/<name>.dsf`, then `data/**/<name>.dsf`) so formula
  outputs that reference bare morph ids can be evaluated.
- Formula references may carry stale asset paths. If the referenced file does
  not resolve, the evaluator indexes the same top-level DAZ asset directory by
  modifier id and falls back to a filename glob before skipping the formula.

## Mesh pipeline

`build_mesh_arrays()` produces shared attribute arrays plus one index array
per material group (primitives share vertex attributes). A base vertex is
duplicated only where a `polygon_vertex_indices` override gives a corner a
different UV (a base figure typically duplicates a few thousand verts for UV
seams). Duplicated vertices copy position, normal and skin from their base
vertex, so they are identical except for the UV.

Mesh assembly is fully vectorized (numpy) and takes well under a second for a
base figure.
Per-corner UVs on a shared vertex are impossible in indexed formats such as
glTF, so UV seams require duplicated vertices.

Conforming meshes use the un-morphed rest positions to look up the base-figure
conform offset. Hidden/scene/local morphs are applied to the mesh vertices,
and the rest-based offset is added to those morphed vertices. This avoids a
morph moving a vertex to a different base triangle before conforming.

All conforming meshes are surface-conformed. Each conforming vertex is moved
by the displacement of its closest point on the base figure's rest surface,
interpolated over the closest rest triangle. This keeps off-surface vertices
(hair, props) stable while the base surface deforms.

 Conforming meshes may have local/graft bones that are not present on the base
figure. Those bones are added to the shared glTF skeleton with per-mesh
disambiguated names, so two grafts with the same DAZ bone name become separate
armature bones and vertex groups. Their one-frame transform deltas are exported
on the extra bone nodes, and their skin weights keep pointing at the extra
bones.

 A **graft** (geometry with a `graft` block) merges into the base figure. Its
`vertex_pairs` (`[graft_vert, root_vert]`) are weld vertices: at load time the
graft vertex is snapped to the base figure vertex position, and at export time
its normal is set to the base surface's normal so the graft blends seamlessly.
Its `hidden_polys` are base-figure face indices that the graft replaces; those
faces are dropped from the body mesh (and their `polygon_vertex_indices` seam
entries remapped to the renumbered face array). Normals are always computed from
the full airtight geometry (before hidden-face deletion), so seam/boundary
vertices keep their smooth normals while UV seams are still split for rendering;
graft weld normals use the same airtight base surface so multiple grafts compose.

`--bake-morphs` bakes the weighted morphs into the base positions of the body
and conforming meshes and drops all morph targets. Baked normals are not a
sum of per-target normal deltas: normals are non-linear in position, so they
are recomputed once on the baked positions from the full airtight geometry.
Graft weld normals use the same baked base surface.

The exporter self-checks by asserting the hip's exported world position
equals its `center_point` (cm -> m).

## glTF conventions followed

- Triangles only; quads fan-split `[0,1,2],[0,2,3]`.
- One parent per node; bones whose DAZ parent is the figure node hang off a
  `root` joint.
- GLB container: header `(magic, version, total_length)`;
  `total = 12 + 8 + len(json) + 8 + len(bin)`; JSON chunk pads with spaces,
  BIN with zeros; no `uri` on the buffer in GLB mode.
- `inverseBindMatrices` is column-major float32 MAT4 and is the inverse of
  each bone's **shaped rest bind** transform in unscaled figure space (bone
  scale removed, because bone scales are flattened into child translations).
  The `root` joint's IBM is identity. Poses are not baked into the bind; they
  are exported as a separate one-frame glTF animation on the joint nodes.
- Figure-root shape/pose transforms are exported on the `root` joint at the
  figure origin. Vertex positions and bone local transforms are in unscaled
  figure space; the `root` joint applies the figure-root transform to the
  character through the skeleton. The glTF node layout is:
  `Z_UP -> Armature -> Mesh` and `Z_UP -> Armature -> root -> top-level
  bones`.
- `skins.joints` lists the real bones first and `root` last. This keeps the
  exported `JOINTS_0` values (which index the original DAZ bone order) valid
  without shifting every skin weight. The root joint carries no vertex
  weights.
- Units: DAZ centimeters -> multiply by 0.01. UVs: flip V (`1 - v`).
- Textures: glTF buffers accept only PNG or basis; DAZ ships JPEGs, so they
  are re-encoded via PIL, capped at `--tex-size` (default 2048), and deduped
  by resolved `(base_color, alpha)` path pair. The Iray `diffuse` slot is used
  as base color; `Cutout Opacity` is composited into the PNG alpha channel.
  DAZ opacity maps are treated as linear data and encoded to sRGB before being
  stored in the sRGB `baseColorTexture`. `alphaMode` / `alphaCutoff` are
  top-level glTF material properties (not inside `pbrMetallicRoughness`);
  cutout opacity uses `MASK` with `alphaCutoff: 0.5`.
- `KHR_materials_transmission` (from Iray `Refraction Weight`) is exported only
  for opaque materials: a cutout opacity texture or scalar < 1 makes the
  material BLEND/MASK and suppresses transmission + `ior`, because a
  masked/blended surface cannot refract as a solid volume. This keeps DAZ hair
  (refraction weight ~0.6 + cutout opacity map) from exporting as glass while
  eye materials (opaque, refraction weight 1) keep their glass.
- Skinning: every exported vertex gets at least one joint weight. Vertices with
  no skin weights fall back to `hip`; meshes with no skin fall back to the root
  joint. Graft/prop bones that are missing from the base figure are exported as
  extra disambiguated bones rather than being remapped away.

## Deferred (intentionally)

- Other PBR slots: `Normal Map` -> `normalTexture`,
  `Glossy Roughness`/`Metallic Weight` texture maps -> metallic/roughness
  textures.
- Multi-frame animation: layer transform channels are currently sampled at a
  single `--frame` and exported as a one-frame glTF animation. Writing out
  full keyframe tracks (multiple samplers/times) is not implemented.

## Usage

```bash
export DAZ_LIBRARY="/path/to/your/DAZ/My Library"   # or pass --library

# synthetic tests (no DAZ library required)
python3 -m pytest pydaz/tests

# export a bare figure
python3 -m pydaz.exporters.gltf_min \
    "/data/<Your Figure>/<Figure>.dsf" \
    --out /tmp/out.glb

# textured export from a scene .duf with small textures
python3 -m pydaz.exporters.gltf_min \
    "/Scenes/<Your Scene>/<scene>.duf" \
    --out /tmp/out.glb --tex-size 512

# layer-based character: base figure + shape layer + skin layer + pose layer
python3 -m pydaz.exporters.gltf_min \
    "/data/<Your Figure>/<Figure>.dsf" \
    --layer "/data/<Shape Layer>/<Shape>.duf" \
    --layer "/data/<Skin Layer>/<Skin>.duf" \
    --layer "/data/<Pose Layer>/<Pose>.duf" \
    --frame 0 \
    --tex-size 2048 \
    --out /tmp/out.glb
```

Layer paths may be absolute or library-relative. The same `--layer` mechanism
accepts morph `.dsf` files, character/shape `.duf` files, material `.duf`
files, and pose `.duf` files; the exporter inspects each layer's contents.

Requires Python 3.10+, numpy, and Pillow (textures only). `pip install .` puts
`pydaz` on the path; the modules also self-insert their parent dir, so running
them from a source checkout works too.
