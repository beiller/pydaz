"""Minimal DAZ -> glTF 2.0 exporter."""

from __future__ import annotations

import argparse
import colorsys
import dataclasses
import io
import json
import os
import struct
from collections.abc import Callable
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING

import numpy as np

from pydaz import data_types as T
from pydaz.conform import compute_normals
from pydaz.data_types import ConformedMesh, DazCharacterState, MorphTarget, fan_triangles
from pydaz.daz_state import (
    DEFAULT_LIBRARY,
    _apply_node_deltas,
    build_skeleton,
    collect_materials,
    load_character_state,
    load_conformed_clothing,
    load_daz_path,
    load_scene_conforms,
    mat4_to_quat,
    resolve_path,
    scene_base_geometry_fragment,
    scene_morph_state,
    top_level_scene_nodes,
    trs_no_scale,
)
from pydaz.iray_material import iray_material

if TYPE_CHECKING:
    from PIL import Image

def _apply_root_to_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:3, :3].T + m[:3, 3]


def _apply_root_to_vectors(m: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    return vecs @ m[:3, :3].T


def _scale_base_bones_by_root(
    bones: list[T.Bone], local_by_id: dict[str, np.ndarray], bind_by_id: dict[str, np.ndarray], root_m: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    bone_ids = {b.id for b in bones}
    local_out = dict(local_by_id)
    bind_out = dict(bind_by_id)
    for b in bones:
        bind_out[b.id] = root_m @ bind_out[b.id]
        if b.parent is None or b.parent not in bone_ids:
            local_out[b.id] = root_m @ local_out[b.id]
    return local_out, bind_out


def _triangulate_faces(faces: list, material_groups: list[str]):
    """Split quads/tris/n-gons into triangles, grouped by material group."""
    tri_lists: list[list[int]] = []
    group_tris: dict[str, list[list[int]]] = {}
    for _fid, mg, vs in faces:
        name = material_groups[mg] if 0 <= mg < len(material_groups) else f"group{mg}"
        tris = fan_triangles(vs)
        tri_lists.extend(tris)
        group_tris.setdefault(name, []).extend(tris)
    return tri_lists, group_tris


def _boundary_edge_fraction(faces: list) -> float:
    """Fraction of edges owned by a single face. Hair cards, shells and other open
    surfaces score high (DAZ hair ~0.9); closed meshes score near zero."""
    rings = [vs for _, _, vs in faces if len(vs) > 1]
    if not rings:
        return 0.0
    lengths = np.fromiter((len(r) + 1 for r in rings), dtype=np.int64, count=len(rings))
    total = int(lengths.sum())
    flat = np.fromiter(chain.from_iterable((r + (r[0],) for r in rings)), dtype=np.int64, count=total)
    face_of = np.repeat(np.arange(len(rings), dtype=np.int64), lengths)
    starts = np.zeros(len(rings), dtype=np.int64)
    np.cumsum(lengths[:-1], out=starts[1:])
    keep = (np.arange(total, dtype=np.int64) - starts[face_of]) < lengths[face_of] - 1
    idx = np.flatnonzero(keep)
    a, b = flat[idx], flat[idx + 1]
    n_verts = int(flat.max()) + 1
    key = np.minimum(a, b) * np.int64(n_verts) + np.maximum(a, b)
    _, counts = np.unique(key, return_counts=True)
    return float((counts == 1).mean()) if counts.size else 0.0


def _is_open_surfaced(faces: list | None, threshold: float) -> bool:
    """Open surfaces (hair cards, shells, capes) are rendered from both faces in DAZ."""
    return threshold > 0.0 and faces is not None and _boundary_edge_fraction(faces) > threshold


def _skin_influences(n_verts: int, skin: T.Skin | None, bone_list: list[T.Bone]) -> tuple[np.ndarray, np.ndarray]:
    """Top-4 skin influences per base vertex (weights normalized to sum 1)."""
    jw_base = np.zeros((n_verts, 4), dtype=np.float32)
    ji_base = np.zeros((n_verts, 4), dtype=np.uint16)
    if skin is None:
        ji_base[:, 0] = len(bone_list)
        jw_base[:, 0] = 1.0
        return jw_base, ji_base
    hip_index = next((i for i, b in enumerate(bone_list) if b.name == "hip" or b.id == "hip"), 0)
    joint_index = {b.name: i for i, b in enumerate(bone_list)}
    joint_index.update({b.id: i for i, b in enumerate(bone_list) if b.id not in joint_index})
    per_vert: list[list[tuple[int, float]]] = [[] for _ in range(n_verts)]
    for j in skin.joints:
        ji_id = joint_index.get(j.id)
        if ji_id is None:
            continue
        for vid, w in j.weights:
            if 0 <= vid < n_verts:
                per_vert[vid].append((ji_id, w))
    for v in range(n_verts):
        top = sorted(per_vert[v], key=lambda x: -x[1])[:4]
        for k, (bone, w) in enumerate(top):
            ji_base[v, k] = bone
            jw_base[v, k] = w
    zero = jw_base.sum(axis=1) == 0
    ji_base[zero, 0] = hip_index
    jw_base[zero, 0] = 1.0
    total = jw_base.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    return jw_base / total, ji_base


def _uv_corner_slots(
    g: T.Geometry,
    uv: T.UVSet | None,
    n_verts: int,
    verts_m: np.ndarray,
    uvs_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    face_of_parts: list[np.ndarray] = []
    vert_of_parts: list[np.ndarray] = []
    for _fid, _mg, vs in g.faces:
        arr = np.asarray(vs, dtype=np.int64)
        face_of_parts.append(np.full(len(arr), len(face_of_parts), dtype=np.int64))
        vert_of_parts.append(arr)
    face_of = np.concatenate(face_of_parts)
    vert_of = np.concatenate(vert_of_parts)

    slot = vert_of.copy()
    uvs_list = uv.uvs if uv is not None else []
    pvi = uv.polygon_vertex_indices if uv is not None else []
    if pvi:
        fi = np.array([p[0] for p in pvi], dtype=np.int64)
        vi = np.array([p[1] for p in pvi], dtype=np.int64)
        ui = np.array([p[2] for p in pvi], dtype=np.int64)
        order = np.lexsort((vi, fi))
        fi, vi, ui = fi[order], vi[order], ui[order]
        uniq_f, start_idx = np.unique(fi * n_verts + vi, return_index=True)
        ov_vert = uniq_f % n_verts
        ov_uv = ui[start_idx]
        n_uv = len(uvs_list)
        pair_uq, inv = np.unique(ov_vert * n_uv + ov_uv, return_inverse=True)
        dup_id = n_verts + inv
        hit = np.clip(np.searchsorted(uniq_f, face_of * n_verts + vert_of), 0, len(uniq_f) - 1)
        match = uniq_f[hit] == face_of * n_verts + vert_of
        slot = np.where(match, dup_id[hit], slot)
        uvs_all = np.array([[a, 1.0 - b] for a, b in uvs_list], dtype=np.float32)
        positions = np.concatenate([verts_m, verts_m[pair_uq // n_uv]])
        uvs = np.concatenate([uvs_base, uvs_all[pair_uq % n_uv]])
        src_of_out = np.concatenate([np.arange(n_verts), pair_uq // n_uv])
    else:
        positions = verts_m
        uvs = uvs_base
        src_of_out = np.arange(n_verts)
    return positions, uvs, slot, src_of_out


def _corner_triangle_groups(g: T.Geometry) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    tri_rows: list[np.ndarray] = []
    group_corner_tris: dict[str, list[np.ndarray]] = {}
    c0 = 0
    for _fid, mg, vs in g.faces:
        n = len(vs)
        rows = np.array(fan_triangles(range(c0, c0 + n)), dtype=np.int64)
        name = g.material_groups[mg] if 0 <= mg < len(g.material_groups) else f"group{mg}"
        group_corner_tris.setdefault(name, []).append(rows)
        tri_rows.append(rows)
        c0 += n
    return np.vstack(tri_rows), group_corner_tris


def _remove_hidden_faces(g: T.Geometry, uv: T.UVSet | None, hidden_faces: set[int]) -> tuple[T.Geometry, T.UVSet | None]:
    faces = g.faces
    n = len(faces)
    is_hidden = np.zeros(n, dtype=bool)
    for h in hidden_faces:
        if 0 <= h < n:
            is_hidden[h] = True
    if not is_hidden.any():
        return g, uv
    new_idx = np.arange(n, dtype=np.int64) - (np.cumsum(is_hidden) - is_hidden)
    new_faces = [f for i, f in enumerate(faces) if not is_hidden[i]]
    if uv is not None and uv.polygon_vertex_indices:
        new_pvi = [
            (int(new_idx[fi]) if 0 <= fi < n else fi, vi, ui)
            for fi, vi, ui in uv.polygon_vertex_indices
            if not (0 <= fi < n and is_hidden[fi])
        ]
        uv = dataclasses.replace(uv, polygon_vertex_indices=new_pvi)
    return dataclasses.replace(g, faces=new_faces), uv


def build_mesh_arrays(
    figure: T.DazFile,
    uvset: T.DazFile,
    verts_m: np.ndarray,
    *,
    geometry: T.Geometry | None = None,
    skin: T.Skin | None = None,
    bones: list[T.Bone] | None = None,
    morph_targets: list[MorphTarget] | None = None,
    morph_normals: bool = False,
    weld_normals: dict[int, np.ndarray] | None = None,
    weld_weights: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    hidden_faces: set[int] | None = None,
    bake_morphs: bool = False,
) -> dict:
    g = geometry or figure.geometry
    if g is None:
        raise ValueError("no geometry to export")
    uv = uvset.uv_set
    full_g = g
    if hidden_faces:
        g, uv = _remove_hidden_faces(g, uv, hidden_faces)
    n_verts = len(verts_m)

    if skin is None:
        skin = figure.skin
    bone_list = bones if bones is not None else figure.bones
    jw_base, ji_base = _skin_influences(n_verts, skin, bone_list)
    # Graft weld vertices must deform exactly like the base vertex they merge with, so
    # their skin influences are replaced by the base vertex's (applied before src_of_out
    # so UV-duplicated copies of a weld vertex inherit them).
    if weld_weights:
        for gv, (ji, jw) in weld_weights.items():
            ji_base[gv] = ji
            jw_base[gv] = jw

    if bake_morphs and morph_targets:
        # Normals are non-linear in position, so a baked mesh needs one
        # recompute on the baked positions, not a sum of per-target deltas.
        verts_m = verts_m + sum(
            np.asarray(t.position, dtype=np.float64) * t.weight for t in morph_targets
        )

    full_tris = np.array(_triangulate_faces(full_g.faces, full_g.material_groups)[0], dtype=np.int64)
    norms_base = compute_normals(verts_m, full_tris)
    if weld_normals:
        for gv, n in weld_normals.items():
            norms_base[gv] = n
    uvs_base = (
        np.array([[uv.uvs[v][0], 1.0 - uv.uvs[v][1]] for v in range(n_verts)], dtype=np.float32)
        if uv is not None
        else np.zeros((n_verts, 2), dtype=np.float32)
    )

    positions, uvs, slot, src_of_out = _uv_corner_slots(g, uv, n_verts, verts_m, uvs_base)

    tri_c, group_corner_tris = _corner_triangle_groups(g)
    indices = slot[tri_c].ravel()
    idx_dtype = np.uint32 if len(positions) > 0xFFFF else np.uint16
    groups = [(name, slot[np.vstack(arrs)].ravel().astype(idx_dtype)) for name, arrs in group_corner_tris.items()]

    targets: list[dict] = []
    if morph_targets and not bake_morphs:
        for mt in morph_targets:
            target: dict = {
                "name": mt.name,
                "position": np.asarray(mt.position[src_of_out], dtype=np.float32),
                "weight": float(mt.weight),
            }
            if morph_normals:
                target["normal"] = (
                    compute_normals(verts_m + mt.position, full_tris)[src_of_out] - norms_base[src_of_out]
                ).astype(np.float32)
            targets.append(target)

    return {
        "positions": positions.astype(np.float32),
        "normals": norms_base[src_of_out].astype(np.float32),
        "uvs": uvs,
        "joints": ji_base[src_of_out],
        "weights": jw_base[src_of_out],
        "indices": indices.astype(idx_dtype),
        "groups": groups,
        "targets": targets,
    }


def _pad(buf: bytearray, align: int) -> int:
    while len(buf) % align != 0:
        buf.append(0)
    return len(buf)


def _min_max(arr: np.ndarray) -> tuple[list, list]:
    if arr.ndim == 1:
        return [float(arr.min())], [float(arr.max())]
    return [float(v) for v in arr.min(axis=0)], [float(v) for v in arr.max(axis=0)]


COMPONENT_TYPE = {np.dtype(np.float32): 5126, np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125}
DEFAULT_TEX_SIZE = 256
# boundary-edge fraction above which a mesh is treated as open-surfaced (hair cards are ~0.7,
# closed clothing/props < 0.05) and therefore rendered from both faces
DEFAULT_DOUBLE_SIDED_BOUNDARY = 0.4


class _ViewWriter:
    """Accumulates the binary buffer plus its glTF bufferViews and accessors."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def add_view(self, arr: np.ndarray, target: int | None, accessor_type: str, with_minmax: bool = False) -> int:
        off = _pad(self.buf, 4)
        raw = arr.tobytes()
        self.buf.extend(raw)
        self.views.append(
            {"buffer": 0, "byteOffset": off, "byteLength": len(raw), **({"target": target} if target else {})}
        )
        acc = {
            "bufferView": len(self.views) - 1,
            "componentType": COMPONENT_TYPE[arr.dtype],
            "count": arr.shape[0] if arr.ndim > 1 else arr.size,
            "type": accessor_type,
        }
        if with_minmax:
            mn, mx = _min_max(arr)
            acc["min"] = mn
            acc["max"] = mx
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add_index_view(self, idx_arr: np.ndarray) -> int:
        is32 = idx_arr.dtype == np.uint32
        off = _pad(self.buf, 4 if is32 else 2)
        raw = idx_arr.tobytes()
        self.buf.extend(raw)
        self.views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": 34963})
        self.accessors.append(
            {
                "bufferView": len(self.views) - 1,
                "componentType": 5125 if is32 else 5123,
                "count": len(idx_arr),
                "type": "SCALAR",
            }
        )
        return len(self.accessors) - 1


def _build_target_defs(arrays: dict, add_view: Callable[..., int]) -> tuple[list[dict], list[dict]]:
    target_defs: list[dict] = []
    for t in arrays.get("targets", []):
        target: dict = {"POSITION": add_view(t["position"], 34962, "VEC3")}
        if "normal" in t:
            target["NORMAL"] = add_view(t["normal"], 34962, "VEC3")
        target_defs.append({"name": t["name"], "weight": t["weight"], "target": target})
    return target_defs, [td["target"] for td in target_defs]


def _mesh_attribute_views(writer: _ViewWriter, arrays: dict) -> tuple[dict, list[dict], list[dict]]:
    pos_acc = writer.add_view(arrays["positions"], 34962, "VEC3", with_minmax=True)
    norm_acc = writer.add_view(arrays["normals"], 34962, "VEC3")
    uv_acc = writer.add_view(arrays["uvs"], 34962, "VEC2")
    ji_acc = writer.add_view(arrays["joints"], 34962, "VEC4")
    jw_acc = writer.add_view(arrays["weights"], 34962, "VEC4")
    target_defs, primitive_targets = _build_target_defs(arrays, writer.add_view)
    attrs = {
        "POSITION": pos_acc,
        "NORMAL": norm_acc,
        "TEXCOORD_0": uv_acc,
        "JOINTS_0": ji_acc,
        "WEIGHTS_0": jw_acc,
    }
    return attrs, target_defs, primitive_targets


def _mesh_primitives(
    writer: _ViewWriter,
    groups: list[tuple[str | None, np.ndarray]],
    attrs: dict,
    primitive_targets: list[dict],
    material_for: Callable[[str | None], int],
) -> list[dict]:
    primitives: list[dict] = []
    for gname, gidx in groups:
        if len(gidx) == 0:
            continue
        primitive: dict = {
            "attributes": attrs,
            "indices": writer.add_index_view(gidx),
            "material": material_for(gname),
            "mode": 4,
        }
        if primitive_targets:
            primitive["targets"] = primitive_targets
        primitives.append(primitive)
    return primitives


def _mesh_entry(name: str | None, primitives: list[dict], target_defs: list[dict]) -> dict:
    mesh: dict = {}
    if name is not None:
        mesh["name"] = name
    mesh["primitives"] = primitives
    if target_defs:
        mesh["weights"] = [td["weight"] for td in target_defs]
        mesh["extras"] = {"targetNames": [td["name"] for td in target_defs]}
    return mesh


def _bone_node_index(bones: list[T.Bone], start: int) -> dict[str, int]:
    return {b.id: start + i for i, b in enumerate(bones)}


def _bone_children(bones: list[T.Bone], node_index: dict[str, int]) -> tuple[dict[int, list[int]], list[int]]:
    bone_children: dict[int, list[int]] = {}
    root_children: list[int] = []
    for b in bones:
        node_idx = node_index[b.id]
        if b.parent is not None and b.parent in node_index:
            bone_children.setdefault(node_index[b.parent], []).append(node_idx)
        else:
            root_children.append(node_idx)
    return bone_children, root_children


def _bone_node_entries(
    bones: list[T.Bone],
    local_by_id: dict[str, np.ndarray],
    node_index: dict[str, int],
    bone_children: dict[int, list[int]],
) -> list[dict]:
    entries: list[dict] = []
    for b in bones:
        entry: dict = {"name": b.name}
        m = local_by_id.get(b.id, np.eye(4))
        entry["translation"] = [float(v) for v in m[:3, 3]]
        entry["rotation"] = mat4_to_quat(m[:3, :3])
        s = np.linalg.norm(m[:3, :3], axis=0)
        if not np.allclose(s, 1.0, atol=1e-6):
            entry["scale"] = [float(v) for v in s]
        kids = bone_children.get(node_index[b.id])
        if kids:
            entry["children"] = kids
        entries.append(entry)
    return entries


def _add_ibm_view(bones: list[T.Bone], bind_by_id: dict[str, np.ndarray], writer: _ViewWriter) -> int:
    ibm_mats = [np.linalg.inv(bind_by_id.get(b.id, np.eye(4))) for b in bones]
    ibm_mats.append(np.eye(4))
    ibm = np.stack(ibm_mats).transpose(0, 2, 1).astype(np.float32)
    return writer.add_view(ibm, 34962, "MAT4")


def _write_gltf_file(out_json: str, out_bin: str, buf: bytearray, gltf: dict) -> None:
    if out_json.lower().endswith(".glb"):
        json_bytes = json.dumps(gltf).encode("utf-8")
        while len(json_bytes) % 4:
            json_bytes += b" "
        bin_bytes = bytes(buf)
        while len(bin_bytes) % 4:
            bin_bytes += b"\x00"
        with open(out_json, "wb") as glb:
            glb.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)))
            glb.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            glb.write(json_bytes)
            glb.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
            glb.write(bin_bytes)
    else:
        with open(out_bin, "wb") as bin_fh:
            bin_fh.write(bytes(buf))
        with open(out_json, "w") as json_fh:
            json.dump(gltf, json_fh, indent=1)


def _pose_animation(
    writer: _ViewWriter,
    pose_frame: float,
    bones: list[T.Bone],
    node_index: dict[str, int],
    local_by_id: dict[str, np.ndarray],
    pose_local_by_id: dict[str, np.ndarray],
    root_pose_trs: np.ndarray | None,
    root_node_idx: int,
) -> list[dict]:
    times = np.array([float(pose_frame)], dtype=np.float32)
    time_acc = writer.add_view(times, None, "SCALAR")
    samplers: list[dict] = []
    channels: list[dict] = []

    def add_channel(node_idx: int, path: str, values: np.ndarray) -> None:
        acc = writer.add_view(values, None, "VEC3" if values.shape[1] == 3 else "VEC4")
        samplers.append({"input": time_acc, "output": acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node_idx, "path": path}})

    if root_pose_trs is not None and not np.allclose(root_pose_trs, np.eye(4), atol=1e-6):
        add_channel(root_node_idx, "translation", root_pose_trs[:3, 3].astype(np.float32).reshape(1, 3))
        add_channel(
            root_node_idx, "rotation", np.array(mat4_to_quat(root_pose_trs[:3, :3]), dtype=np.float32).reshape(1, 4)
        )
        s = np.linalg.norm(root_pose_trs[:3, :3], axis=0)
        if not np.allclose(s, 1.0, atol=1e-6):
            add_channel(root_node_idx, "scale", s.astype(np.float32).reshape(1, 3))

    for b in bones:
        rest_m = local_by_id.get(b.id)
        posed_m = pose_local_by_id.get(b.id)
        if rest_m is None or posed_m is None:
            continue
        if np.allclose(rest_m, posed_m, atol=1e-6):
            continue
        node_idx = node_index[b.id]
        add_channel(node_idx, "translation", posed_m[:3, 3].astype(np.float32).reshape(1, 3))
        add_channel(node_idx, "rotation", np.array(mat4_to_quat(posed_m[:3, :3]), dtype=np.float32).reshape(1, 4))
        s = np.linalg.norm(posed_m[:3, :3], axis=0)
        if not np.allclose(s, 1.0, atol=1e-6):
            add_channel(node_idx, "scale", s.astype(np.float32).reshape(1, 3))
    if samplers:
        return [{"samplers": samplers, "channels": channels}]
    return []


def _srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)


def _fit_image(im: Image.Image, tex_size: int) -> Image.Image:
    from PIL import Image

    if max(im.size) > tex_size:
        im.thumbnail((tex_size, tex_size), Image.LANCZOS)
    return im


def embed_roughness_metallic(
    rough_path: str,
    invert_rough: bool,
    rough_factor: float,
    metal_path: str,
    metal_factor: float,
    buf: bytearray,
    views: list,
    accessors: list,
    images: list,
    tex_size: int,
) -> int:
    """glTF metallicRoughness texture: G = roughness, B = metallic, both linear."""
    from PIL import Image, ImageOps

    def band(path: str):
        if not path:
            return None
        im = Image.open(path)
        im.draft("L", (tex_size, tex_size))
        im = _fit_image(im.convert("L"), tex_size)
        return ImageOps.invert(im) if invert_rough else im

    rough_band = band(rough_path)
    metal_band = band(metal_path)
    src = rough_band or metal_band
    size = src.size if src is not None else (max(1, int(tex_size)), max(1, int(tex_size)))

    def fill(b, const: float) -> Image.Image:
        if b is None:
            return Image.new("L", size, int(round(min(max(const, 0.0), 1.0) * 255.0)))
        return b if b.size == size else b.resize(size, Image.LANCZOS)

    im = Image.merge(
        "RGB",
        (
            Image.new("L", size, 0),
            fill(rough_band, rough_factor),
            fill(metal_band, metal_factor),
        ),
    )

    bio = io.BytesIO()
    im.save(bio, "PNG")
    raw = bio.getvalue()
    off = _pad(buf, 4)
    buf.extend(raw)
    views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
    accessors.append({"bufferView": len(views) - 1, "componentType": 5121, "count": len(raw), "type": "SCALAR"})
    images.append(
        {
            "name": os.path.splitext(os.path.basename(rough_path or metal_path))[0] + "_ORM",
            "mimeType": "image/png",
            "bufferView": len(views) - 1,
        }
    )
    return len(images) - 1


# Iray 'Bump Strength' 3 reproduces the artist's own normal map amplitude on measured
# products (regression gain 2.9-3.2), so one strength unit is one gradient unit.
BUMP_GAIN = 1.0


def _load_map(path: str, tex_size: int):
    from PIL import Image

    im = Image.open(path)
    im.draft(None, (tex_size, tex_size))
    return _fit_image(im.convert("RGB"), tex_size)


def _is_height_map(im) -> bool:
    """Grey maps are height/bump data; tangent-space normal maps are blue dominant."""
    a = np.asarray(im.resize((64, 64)), dtype=np.float32).reshape(-1, 3)
    return float(np.abs(a[:, 2] - a[:, 0]).mean()) < 40.0


def _height_gradients(im):
    """Height maps are sRGB encoded, so they are differenced in linear light."""
    v = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    h = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    gx = np.zeros_like(h)
    gy = np.zeros_like(h)
    gx[:, 1:-1] = (h[:, :-2] - h[:, 2:]) * 0.5
    gy[1:-1, :] = (h[:-2, :] - h[2:, :]) * 0.5
    return gx, gy


def embed_normal_map(
    normal_path: str,
    bump_path: str,
    normal_weight: float,
    bump_weight: float,
    flip_green: bool,
    buf: bytearray,
    views: list,
    accessors: list,
    images: list,
    tex_size: int,
) -> int:
    """Tangent-space normal map. DAZ authors a normal map and a height map for the same
    surface, so both are summed in gradient space (their channel weights set the balance)."""
    from PIL import Image

    size = None
    nx = None
    ny = None
    nz = None

    for path, weight in ((normal_path, normal_weight), (bump_path, bump_weight)):
        if not path or weight <= 0.0:
            continue
        im = _load_map(path, tex_size)
        if size is None:
            size = im.size
        elif im.size != size:
            im = im.resize(size, Image.LANCZOS)
        if _is_height_map(im):
            gx, gy = _height_gradients(im)
            cx, cy, cz = gx * weight, gy * weight, None
        else:
            a = np.asarray(im, dtype=np.float32) / 255.0
            cx = (a[..., 0] * 2.0 - 1.0) * weight
            cy = (a[..., 1] * 2.0 - 1.0) * weight
            cz = np.maximum(a[..., 2] * 2.0 - 1.0, 1e-3)
        if nx is None:
            nx, ny, nz = cx, cy, cz
        else:
            nx, ny = nx + cx, ny + cy
            if cz is not None and nz is not None:
                nz = np.maximum(nz, cz)

    if nx is None:
        raise ValueError("no normal or bump map given")
    if flip_green:
        ny = -ny
    z = np.ones_like(nx) if nz is None else nz
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + z * z)
    arr = np.stack([(nx * inv + 1.0) * 127.5, (ny * inv + 1.0) * 127.5, (z * inv + 1.0) * 127.5], -1)

    bio = io.BytesIO()
    Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), "RGB").save(bio, "PNG")
    raw = bio.getvalue()
    off = _pad(buf, 4)
    buf.extend(raw)
    views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
    accessors.append({"bufferView": len(views) - 1, "componentType": 5121, "count": len(raw), "type": "SCALAR"})
    images.append(
        {
            "name": os.path.splitext(os.path.basename(normal_path or bump_path))[0] + "_NRM",
            "mimeType": "image/png",
            "bufferView": len(views) - 1,
        }
    )
    return len(images) - 1


def embed_texture(
    base_path: str,
    alpha_path: str,
    buf: bytearray,
    views: list,
    accessors: list,
    images: list,
    tex_size: int,
    alpha_srgb: bool = False,
    alpha_gain: float = 1.0,
) -> int:
    from PIL import Image

    if base_path:
        im = _fit_image(Image.open(base_path), tex_size)
    elif alpha_path:
        probe = _fit_image(Image.open(alpha_path), tex_size)
        im = Image.new("RGB", probe.size, (255, 255, 255))
    else:
        size = max(1, int(tex_size))
        im = Image.new("RGB", (size, size), (255, 255, 255))

    if alpha_path:
        # glTF baseColorTexture alpha is linear: DAZ opacity maps are linear data
        # (image_library map_gamma 1) and are stored as-is; a gamma-0 map is decoded.
        # Iray also scales the map by the Cutout Opacity value (>1 amplifies thin strands)
        alpha = Image.open(alpha_path).convert("L")
        if alpha.size != im.size:
            alpha = alpha.resize(im.size, Image.BOX)
        vals = np.asarray(alpha, dtype=np.float32) / 255.0
        if alpha_srgb:
            vals = _srgb_to_linear(vals)
        if alpha_gain != 1.0:
            vals = vals * float(alpha_gain)
        alpha = Image.fromarray((np.clip(vals, 0.0, 1.0) * 255.0).astype(np.uint8), "L")
        im = im.convert("RGBA")
        im.putalpha(alpha)
    elif im.mode != "RGB":
        im = im.convert("RGB")

    bio = io.BytesIO()
    im.save(bio, "PNG")
    raw = bio.getvalue()
    off = _pad(buf, 4)
    buf.extend(raw)
    views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
    accessors.append({"bufferView": len(views) - 1, "componentType": 5121, "count": len(raw), "type": "SCALAR"})
    images.append(
        {
            "name": os.path.splitext(os.path.basename(base_path or alpha_path))[0],
            "mimeType": "image/png",
            "bufferView": len(views) - 1,
        }
    )
    return len(images) - 1


GROUP_COLORS = {
    "Torso": (0.87, 0.68, 0.55),
    "Face": (0.90, 0.72, 0.58),
    "Lips": (0.75, 0.35, 0.35),
    "Teeth": (0.95, 0.95, 0.92),
    "Ears": (0.88, 0.69, 0.56),
    "Legs": (0.87, 0.68, 0.55),
    "EyeSocket": (0.55, 0.45, 0.40),
    "Mouth": (0.55, 0.25, 0.25),
    "Arms": (0.87, 0.68, 0.55),
    "Pupils": (0.05, 0.05, 0.05),
    "EyeMoisture": (0.9, 0.9, 0.95),
    "Fingernails": (0.92, 0.88, 0.85),
    "Cornea": (0.85, 0.88, 0.92),
    "Irises": (0.35, 0.55, 0.65),
    "Sclera": (0.96, 0.96, 0.97),
    "Toenails": (0.92, 0.88, 0.85),
    "Eyelashes": (0.15, 0.10, 0.08),
}


def group_color(name: str | None, idx: int) -> tuple[float, float, float]:
    if name in GROUP_COLORS:
        return GROUP_COLORS[name]
    h = (idx * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.45, 0.85)
    return (r, g, b)


# Eye shells are authored inconsistently across products (refraction off, cutout maps,
# SSS on), but they are always the cornea / tear film, so they export as plain glass.
EYE_GLASS = (("cornea", 1.376), ("moist", 1.337))


def _eye_glass(iray: T.IrayMaterial, name: str | None) -> T.IrayMaterial:
    lname = (name or "").lower()
    ior = next((i for key, i in EYE_GLASS if key in lname), None)
    if ior is None:
        return iray
    return dataclasses.replace(
        iray,
        base_color="",
        base_color_factor=[1.0, 1.0, 1.0, 1.0],
        alpha="",
        alpha_mode="OPAQUE",
        alpha_factor=1.0,
        normal="",
        bump_map="",
        metallic_factor=0.0,
        roughness_factor=0.05,
        roughness_map="",
        metallic_map="",
        transmission_factor=1.0,
        transmission_color=[1.0, 1.0, 1.0],
        ior=ior,
        thickness=0.0,
        ss_base_color=None,
    )


def _extensions_used(materials: list[dict]) -> list[str]:
    exts: set[str] = set()
    for m in materials:
        exts.update((m.get("extensions") or {}).keys())
    return sorted(exts)


def _gltf_pbr(
    mat_def: T.Material | None,
    name: str | None,
    mat_count: int,
    library: str,
    tex_size: int,
    buf: bytearray,
    views: list,
    accessors: list,
    images: list,
    textures: list,
    img_cache: dict[tuple, int],
    normal_strength: float = 1.0,
    flip_green: bool = False,
    open_surface: bool = False,
) -> dict:
    iray = _eye_glass(iray_material(mat_def), name)
    base_full = ""
    alpha_full = ""
    if tex_size > 0:
        if iray.base_color:
            base_full = resolve_path(iray.base_color, library, required=False) or ""
        if iray.alpha:
            alpha_full = resolve_path(iray.alpha, library, required=False) or ""

    pbr: dict = {
        "metallicFactor": iray.metallic_factor if iray.metallic_factor is not None else 0.0,
        "roughnessFactor": iray.roughness_factor if iray.roughness_factor is not None else 0.8,
    }
    tex_idx = None
    if base_full or alpha_full:
        gain = round(iray.alpha_gain, 3)
        key = ("pbr", base_full, alpha_full, iray.alpha_srgb, gain)
        if key in img_cache:
            tex_idx = img_cache[key]
        else:
            tex_idx = embed_texture(
                base_full,
                alpha_full,
                buf,
                views,
                accessors,
                images,
                tex_size,
                alpha_srgb=iray.alpha_srgb,
                alpha_gain=iray.alpha_gain,
            )
            img_cache[key] = tex_idx

    tint = iray.transmission_color or [1.0, 1.0, 1.0]
    diffuse_factor = iray.base_color_factor or [1.0, 1.0, 1.0, 1.0]
    if tex_idx is not None:
        textures.append({"source": tex_idx})
        pbr["baseColorTexture"] = {"index": len(textures) - 1}
        # the DAZ diffuse tint multiplies the map, so it exports as the glTF factor
        base_factor = diffuse_factor
    else:
        if iray.base_color_factor is not None:
            base_factor = iray.base_color_factor
        elif iray.transmission_factor is not None:
            base_factor = [tint[0], tint[1], tint[2], 1.0]
        else:
            color = group_color(name, mat_count)
            base_factor = [color[0], color[1], color[2], 1.0]
    alpha = iray.alpha_factor if iray.alpha_factor is not None else base_factor[3]
    pbr["baseColorFactor"] = [base_factor[0] * tint[0], base_factor[1] * tint[1], base_factor[2] * tint[2], alpha]

    orm_idx = None
    if tex_size > 0 and (iray.roughness_map or iray.metallic_map):
        rough_full = resolve_path(iray.roughness_map, library, required=False) if iray.roughness_map else ""
        metal_full = resolve_path(iray.metallic_map, library, required=False) if iray.metallic_map else ""
        rough_full = rough_full or ""
        metal_full = metal_full or ""
        if rough_full or metal_full:
            key = ("orm", rough_full, metal_full, iray.roughness_map_is_gloss)
            if key in img_cache:
                orm_idx = img_cache[key]
            else:
                orm_idx = embed_roughness_metallic(
                    rough_full,
                    iray.roughness_map_is_gloss,
                    0.8 if iray.roughness_factor is None else iray.roughness_factor,
                    metal_full,
                    0.0 if iray.metallic_factor is None else iray.metallic_factor,
                    buf,
                    views,
                    accessors,
                    images,
                    tex_size,
                )
                img_cache[key] = orm_idx
    if orm_idx is not None:
        textures.append({"source": orm_idx})
        pbr["metallicRoughnessTexture"] = {"index": len(textures) - 1}
        # an inverted gloss map already is the roughness; a roughness map keeps its
        # channel multiplier (Iray scales the map by the channel value, glTF too)
        pbr["roughnessFactor"] = 1.0 if iray.roughness_map_is_gloss else iray.roughness_map_factor
        pbr["metallicFactor"] = 1.0

    nrm_idx = None
    if tex_size > 0 and normal_strength > 0.0 and (iray.normal or iray.bump_map):
        normal_full = (resolve_path(iray.normal, library, required=False) or "") if iray.normal else ""
        bump_full = (resolve_path(iray.bump_map, library, required=False) or "") if iray.bump_map else ""
        n_weight = min(max(iray.normal_strength, 0.0), 2.0)
        b_weight = min(max(iray.bump_strength, 0.0), 6.0) * BUMP_GAIN
        if (normal_full and n_weight > 0.0) or (bump_full and b_weight > 0.0):
            key = ("nrm", normal_full, bump_full, round(n_weight, 2), round(b_weight, 2), flip_green)
            nrm_idx = img_cache.get(key)
            if nrm_idx is None:
                nrm_idx = embed_normal_map(
                    normal_full,
                    bump_full,
                    n_weight,
                    b_weight,
                    flip_green,
                    buf,
                    views,
                    accessors,
                    images,
                    tex_size,
                )
                img_cache[key] = nrm_idx

    mat: dict = {"name": name or f"group{mat_count}", "pbrMetallicRoughness": pbr}
    if open_surface:
        # cards and shells are single-sided planes in DAZ but render from both sides
        mat["doubleSided"] = True
    if nrm_idx is not None:
        textures.append({"source": nrm_idx})
        mat["normalTexture"] = {"index": len(textures) - 1, "scale": round(min(max(normal_strength, 0.0), 2.0), 3)}
    if iray.alpha_mode != "OPAQUE":
        mat["alphaMode"] = iray.alpha_mode
    exts: dict = {}
    if iray.transmission_factor is not None:
        exts["KHR_materials_transmission"] = {"transmissionFactor": iray.transmission_factor}
    if iray.ior is not None:
        exts["KHR_materials_ior"] = {"ior": iray.ior}
    if iray.ss_base_color is not None:
        exts["KHR_materials_volume"] = {"baseColorTransmission": iray.ss_base_color}
    if exts:
        mat["extensions"] = exts
    return mat


def write_gltf(
    out_json: str,
    out_bin: str,
    arrays: dict,
    state: DazCharacterState,
    *,
    tex_size: int = DEFAULT_TEX_SIZE,
    single_primitive: bool = False,
    base_materials: dict[str, T.Material] | None = None,
    normal_strength: float = 1.0,
    flip_green: bool = False,
    open_surface: bool = False,
) -> dict:
    bones = state.bones
    local_by_id = dict(state.local_by_id)
    bind_by_id = dict(state.bind_by_id)
    root_m = state.root_local_trs
    if not np.allclose(root_m, np.eye(4), atol=1e-9):
        local_by_id, bind_by_id = _scale_base_bones_by_root(bones, local_by_id, bind_by_id, root_m)
        if state.pose_local_by_id is not None:
            pose_local_by_id = dict(state.pose_local_by_id)
            bone_ids = {b.id for b in bones}
            for b in bones:
                if b.parent is None or b.parent not in bone_ids:
                    pose_local_by_id[b.id] = root_m @ pose_local_by_id[b.id]
        else:
            pose_local_by_id = None
    else:
        pose_local_by_id = state.pose_local_by_id
    library = state.library
    materials_by_group = base_materials if base_materials is not None else state.materials
    root_pose_trs = state.root_pose_trs
    writer = _ViewWriter()
    images: list[dict] = []
    textures: list[dict] = []
    img_cache: dict[tuple, int] = {}

    attrs, target_defs, primitive_targets = _mesh_attribute_views(writer, arrays)

    groups: list[tuple[str | None, np.ndarray]]
    if single_primitive:
        groups = [(None, arrays["indices"])]
    else:
        groups = arrays.get("groups") or [(None, arrays["indices"])]
    materials: list[dict] = []

    def material_for(gname: str | None) -> int:
        mat_def = materials_by_group.get(gname) if gname is not None else None
        mat_idx = len(materials)
        materials.append(
            _gltf_pbr(
                mat_def,
                gname,
                mat_idx,
                library,
                tex_size,
                writer.buf,
                writer.views,
                writer.accessors,
                images,
                textures,
                img_cache,
                normal_strength,
                flip_green,
                open_surface,
            )
        )
        return mat_idx

    primitives = _mesh_primitives(writer, groups, attrs, primitive_targets, material_for)

    ibm_acc = _add_ibm_view(bones, bind_by_id, writer)

    zup_node: dict = {"name": "Z_UP"}
    arm_node: dict = {"name": "Armature"}
    mesh_node: dict = {"name": "Mesh", "mesh": 0, "skin": 0}
    root_node: dict = {"name": "root"}
    nodes_out: list[dict] = [zup_node, arm_node, mesh_node, root_node]
    zup_node["children"] = [1]
    arm_node["children"] = [2, 3]
    node_index = _bone_node_index(bones, 4)
    bone_children, root_children = _bone_children(bones, node_index)
    if root_children:
        root_node["children"] = root_children
    nodes_out.extend(_bone_node_entries(bones, local_by_id, node_index, bone_children))

    root_animated = root_pose_trs is not None and not np.allclose(root_pose_trs, np.eye(4), atol=1e-6)
    animations: list[dict] = []
    if pose_local_by_id or root_animated:
        animations = _pose_animation(
            writer, state.frame, bones, node_index, local_by_id, pose_local_by_id or {}, root_pose_trs, 3
        )

    mesh = _mesh_entry(None, primitives, target_defs)
    exts = _extensions_used(materials)
    gltf = {
        "asset": {"version": "2.0", "generator": "pydaz gltf_min"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes_out,
        **({"extensionsUsed": exts} if exts else {}),
        "materials": materials,
        "images": images,
        "textures": textures,
        "meshes": [mesh],
        "skins": [
            {
                "joints": list(range(4, 4 + len(bones))) + [3],
                "inverseBindMatrices": ibm_acc,
            }
        ],
        **({"animations": animations} if animations else {}),
        "buffers": (
            [{"byteLength": len(writer.buf)}]
            if out_json.lower().endswith(".glb")
            else [{"byteLength": len(writer.buf), "uri": os.path.basename(out_bin)}]
        ),
        "bufferViews": writer.views,
        "accessors": writer.accessors,
    }

    _write_gltf_file(out_json, out_bin, writer.buf, gltf)
    return gltf


def _bin_path(out_path: str) -> str:
    return "" if out_path.lower().endswith(".glb") else out_path.rsplit(".", 1)[0] + ".bin"


def _base_body_arrays(
    state: DazCharacterState,
    bones: list[T.Bone],
    morph_normals: bool,
    hidden_faces: set[int] | None = None,
    bake_morphs: bool = False,
) -> dict:
    root_m = state.root_local_trs
    base_verts = _apply_root_to_points(root_m, state.rest_vertices)
    base_morphs = [
        MorphTarget(name=t.name, position=_apply_root_to_vectors(root_m, t.position), weight=t.weight)
        for t in state.morph_targets
    ]
    return build_mesh_arrays(
        state.figure,
        state.uvset,
        base_verts,
        bones=bones,
        morph_targets=base_morphs,
        morph_normals=morph_normals,
        hidden_faces=hidden_faces,
        bake_morphs=bake_morphs,
    )


def write_character(
    state: DazCharacterState,
    out_path: str,
    *,
    tex_size: int = DEFAULT_TEX_SIZE,
    single_primitive: bool = False,
    morph_normals: bool = False,
    bake_morphs: bool = False,
    base_materials: dict[str, T.Material] | None = None,
    normal_strength: float = 1.0,
    flip_green: bool = False,
    double_sided_boundary: float = DEFAULT_DOUBLE_SIDED_BOUNDARY,
) -> dict:
    body_faces = state.figure.geometry.faces if state.figure.geometry else None
    arrays = _base_body_arrays(state, state.bones, morph_normals, bake_morphs=bake_morphs)
    write_gltf(
        out_path,
        _bin_path(out_path),
        arrays,
        state,
        tex_size=tex_size,
        single_primitive=single_primitive,
        base_materials=base_materials,
        normal_strength=normal_strength,
        flip_green=flip_green,
        open_surface=_is_open_surfaced(body_faces, double_sided_boundary),
    )
    return {"vertices": len(state.rest_vertices), "faces": len(body_faces or []), "bones": len(state.bones)}


def write_gltf_multi(
    out_json: str,
    out_bin: str,
    mesh_specs: list[tuple[str, dict]],
    state: DazCharacterState,
    *,
    tex_size: int = DEFAULT_TEX_SIZE,
    mesh_materials: list[dict[str, T.Material]] | None = None,
    bones: list[T.Bone] | None = None,
    local_by_id: dict[str, np.ndarray] | None = None,
    bind_by_id: dict[str, np.ndarray] | None = None,
    normal_strength: float = 1.0,
    flip_green: bool = False,
    open_surfaces: list[bool] | None = None,
) -> dict:
    if mesh_materials is None:
        mesh_materials = [state.materials for _ in mesh_specs]
    if open_surfaces is None:
        open_surfaces = [False] * len(mesh_specs)
    writer = _ViewWriter()
    images: list[dict] = []
    textures: list[dict] = []
    materials: list[dict] = []
    img_cache: dict[tuple, int] = {}
    mat_cache: dict[tuple[int, str | None], int] = {}

    def material_index(mesh_idx: int, group_name: str | None) -> int:
        key = (mesh_idx, group_name)
        if key in mat_cache:
            return mat_cache[key]
        mat_def = mesh_materials[mesh_idx].get(group_name) if group_name is not None else None
        materials.append(
            _gltf_pbr(
                mat_def,
                group_name,
                len(materials),
                state.library,
                tex_size,
                writer.buf,
                writer.views,
                writer.accessors,
                images,
                textures,
                img_cache,
                normal_strength,
                flip_green,
                open_surfaces[mesh_idx],
            )
        )
        mat_cache[key] = len(materials) - 1
        return mat_cache[key]

    meshes: list[dict] = []
    for i, (name, arrays) in enumerate(mesh_specs):
        attrs, target_defs, primitive_targets = _mesh_attribute_views(writer, arrays)
        groups: list[tuple[str | None, np.ndarray]] = arrays.get("groups") or [(None, arrays["indices"])]
        primitives = _mesh_primitives(writer, groups, attrs, primitive_targets, partial(material_index, i))
        meshes.append(_mesh_entry(name, primitives, target_defs))

    if bones is None:
        bones = state.bones
    if local_by_id is None:
        local_by_id = dict(state.local_by_id)
    if bind_by_id is None:
        bind_by_id = dict(state.bind_by_id)
    root_m = state.root_local_trs if state.root_local_trs is not None else np.eye(4)
    if not np.allclose(root_m, np.eye(4), atol=1e-9):
        base_bones = [b for b in bones if b.id in {x.id for x in state.bones}]
        local_by_id, bind_by_id = _scale_base_bones_by_root(base_bones, local_by_id, bind_by_id, root_m)
    ibm_acc = _add_ibm_view(bones, bind_by_id, writer)

    root_index = 2
    mesh_start = 3
    bone_start = mesh_start + len(mesh_specs)

    root_node: dict = {"name": "root"}

    nodes_out: list[dict] = [
        {"name": "Z_UP", "children": [1]},
        {"name": "Armature", "children": [root_index] + list(range(mesh_start, bone_start))},
        root_node,
    ]
    for i, (name, _arrays) in enumerate(mesh_specs):
        nodes_out.append({"name": name or f"Mesh{i}", "mesh": i, "skin": 0})

    node_index = _bone_node_index(bones, bone_start)
    bone_children, root_children = _bone_children(bones, node_index)
    if root_children:
        root_node["children"] = root_children
    nodes_out.extend(_bone_node_entries(bones, local_by_id, node_index, bone_children))

    exts = _extensions_used(materials)
    gltf = {
        "asset": {"version": "2.0", "generator": "pydaz gltf_min"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes_out,
        **({"extensionsUsed": exts} if exts else {}),
        "meshes": meshes,
        "materials": materials,
        "images": images,
        "textures": textures,
        "skins": [
            {
                "joints": list(range(bone_start, bone_start + len(bones))) + [root_index],
                "inverseBindMatrices": ibm_acc,
            }
        ],
        "buffers": (
            [{"byteLength": len(writer.buf)}]
            if out_json.lower().endswith(".glb")
            else [{"byteLength": len(writer.buf), "uri": os.path.basename(out_bin)}]
        ),
        "bufferViews": writer.views,
        "accessors": writer.accessors,
    }

    _write_gltf_file(out_json, out_bin, writer.buf, gltf)
    return gltf


def _missing_bone_ids(mesh: ConformedMesh, skin: T.Skin, existing: set[str]) -> dict[str, str]:
    missing: dict[str, str] = {}
    for j in skin.joints:
        if j.id in existing or j.id in missing:
            continue
        uid = f"{mesh.name} {j.id}"
        while uid in existing:
            uid = f"{uid} 2"
        missing[j.id] = uid
        existing.add(uid)
    return missing


def _local_node_to_bone(
    mesh: ConformedMesh, missing: dict[str, str], name_to_id: dict[str, str], base_ids: set[str]
) -> dict[str, str]:
    local_node_to_bone: dict[str, str] = {}
    for n in mesh.nodes:
        if n.name in missing:
            local_node_to_bone[n.id] = missing[n.name]
        elif n.id in missing:
            local_node_to_bone[n.id] = missing[n.id]
        elif n.name in name_to_id:
            local_node_to_bone[n.id] = name_to_id[n.name]
        elif n.id in base_ids:
            local_node_to_bone[n.id] = n.id
        elif n.name in base_ids:
            local_node_to_bone[n.id] = n.name
    return local_node_to_bone


def _extra_bone_worlds(
    mesh: ConformedMesh,
    missing: dict[str, str],
    state: DazCharacterState,
    base_ids: set[str],
    name_to_id: dict[str, str],
    extra_world: dict[str, np.ndarray],
    extra_parent_of: dict[str, str | None],
    extra_base_morph: dict[str, np.ndarray],
    static_worlds: dict[str, np.ndarray],
    base_statics: dict[str, np.ndarray],
) -> list[tuple[str, str | None, np.ndarray, np.ndarray]]:
    eye = np.eye(4)
    rest_world, _ = build_skeleton(mesh.nodes) if mesh.nodes else ({}, {})
    posed_nodes = _apply_node_deltas(mesh.nodes, mesh.node_deltas) if mesh.nodes else []
    posed_world, _ = build_skeleton(posed_nodes) if posed_nodes else ({}, {})
    node_by_id = {n.id: n for n in mesh.nodes}
    node_by_name = {n.name: n for n in mesh.nodes if n.name}
    local_node_to_bone = _local_node_to_bone(mesh, missing, name_to_id, base_ids)

    def resolve(pid: str | None) -> str | None:
        if not pid:
            return None
        n = node_by_id.get(pid) or node_by_name.get(pid)
        if n is not None and n.id in local_node_to_bone:
            return local_node_to_bone[n.id]
        if pid in missing:
            return missing[pid]
        if pid in name_to_id:
            return name_to_id[pid]
        if pid in base_ids or pid in extra_world:
            return pid
        return None

    parent_of: dict[str, str | None] = {}
    node_pose: dict[str, np.ndarray] = {}
    for jid, uid in missing.items():
        node = node_by_name.get(jid) or node_by_id.get(jid)
        nid = node.id if node is not None else jid
        cr = rest_world.get(nid, eye)
        cp = posed_world.get(nid, cr)
        parent = resolve(node.parent if node else None)
        if parent is None:
            parent = "hip" if "hip" in base_ids else None
        parent_of[uid] = parent
        extra_parent_of[uid] = parent
        node_pose[uid] = trs_no_scale(cp)

    def base_morph_for(pid: str | None) -> np.ndarray:
        if pid is None:
            return eye
        if pid in extra_base_morph:
            return extra_base_morph[pid]
        if pid in static_worlds:
            bw = trs_no_scale(static_worlds[pid])
            br = trs_no_scale(base_statics.get(pid, bw))
        else:
            bw = trs_no_scale(base_statics.get(pid, eye))
            br = bw
        bm = bw @ np.linalg.inv(br)
        extra_base_morph[pid] = bm
        return bm

    def world_for(pid: str | None) -> np.ndarray:
        if pid is None:
            return eye
        if pid in extra_world:
            return extra_world[pid]
        if pid in static_worlds:
            return trs_no_scale(static_worlds[pid])
        if pid in base_statics:
            return trs_no_scale(base_statics[pid])
        return eye

    def ensure_world(uid: str) -> np.ndarray:
        if uid in extra_world:
            return extra_world[uid]
        p = extra_parent_of[uid]
        if p is not None and p in extra_parent_of:
            ensure_world(p)
        bm = base_morph_for(p)
        w = bm @ node_pose[uid]
        extra_world[uid] = w
        extra_base_morph[uid] = bm
        return w

    out: list[tuple[str, str | None, np.ndarray, np.ndarray]] = []
    for uid in missing.values():
        w = ensure_world(uid)
        parent = parent_of[uid]
        if parent is not None and parent in extra_parent_of:
            pw = ensure_world(parent)
        else:
            pw = world_for(parent)
        out.append((uid, parent, np.linalg.inv(pw) @ w, state.root_local_trs @ w))
    return out


def _remap_joints(skin: T.Skin, missing: dict[str, str]) -> T.Skin:
    joints = []
    for j in skin.joints:
        if j.id in missing:
            joints.append(T.Joint(id=missing[j.id], node=j.node, weights=j.weights))
        else:
            joints.append(j)
    return T.Skin(node=skin.node, geometry=skin.geometry, vertex_count=skin.vertex_count, joints=joints)


def _combine_extra_bones(
    state: DazCharacterState, meshes: list[ConformedMesh]
) -> tuple[list[T.Bone], list[T.Skin | None], dict[str, np.ndarray], dict[str, np.ndarray]]:
    bones = list(state.bones)
    base_ids = {b.id for b in state.bones}
    base_names = {b.name for b in state.bones}
    name_to_id = {b.name: b.id for b in state.bones}
    existing = base_ids | base_names
    local_by_id = dict(state.local_by_id)
    bind_by_id = dict(state.bind_by_id)
    static_worlds = dict(state.static_world_by_id)
    base_world, _ = build_skeleton(state.figure.nodes) if state.figure.nodes else ({}, {})
    base_statics = {b.id: base_world[b.id] for b in state.bones if b.id in base_world}
    extra_world: dict[str, np.ndarray] = {}
    extra_parent_of: dict[str, str | None] = {}
    extra_base_morph: dict[str, np.ndarray] = {}
    remapped_skins: list[T.Skin | None] = []

    for mesh in meshes:
        skin = mesh.skin
        if skin is None:
            remapped_skins.append(None)
            continue
        missing = _missing_bone_ids(mesh, skin, existing)
        for uid, parent, local_m, bind_m in _extra_bone_worlds(
            mesh,
            missing,
            state,
            base_ids,
            name_to_id,
            extra_world,
            extra_parent_of,
            extra_base_morph,
            static_worlds,
            base_statics,
        ):
            bones.append(T.Bone(id=uid, name=uid, parent=parent))
            local_by_id[uid] = local_m
            bind_by_id[uid] = bind_m
        remapped_skins.append(_remap_joints(skin, missing))
    return bones, remapped_skins, local_by_id, bind_by_id


def _graft_only(meshes: list[ConformedMesh]) -> list[ConformedMesh]:
    """Keep only meshes whose geometry declares a graft block."""
    return [m for m in meshes if m.geometry.graft is not None]


def write_multi_character(
    state: DazCharacterState,
    extra_meshes: list[ConformedMesh],
    out_path: str,
    *,
    tex_size: int = DEFAULT_TEX_SIZE,
    base_materials: dict[str, T.Material] | None = None,
    morph_normals: bool = False,
    bake_morphs: bool = False,
    normal_strength: float = 1.0,
    flip_green: bool = False,
    double_sided_boundary: float = DEFAULT_DOUBLE_SIDED_BOUNDARY,
) -> dict:
    bones, remapped_skins, local_by_id, bind_by_id = _combine_extra_bones(state, extra_meshes)
    hidden_faces: set[int] = set()
    for mesh in extra_meshes:
        if mesh.geometry.graft:
            hidden_faces.update(mesh.geometry.graft.hidden_polys)

    grafts = [m for m in extra_meshes if m.geometry.graft and m.geometry.graft.vertex_pairs]
    if grafts:
        base_verts = _apply_root_to_points(state.root_local_trs, state.rest_vertices)
        if bake_morphs:
            for t in state.morph_targets:
                base_verts = base_verts + _apply_root_to_vectors(state.root_local_trs, t.position) * t.weight
        base_geom = state.figure.geometry
        base_tri_lists, _ = _triangulate_faces(base_geom.faces, base_geom.material_groups)
        base_normals = compute_normals(base_verts, np.array(base_tri_lists, dtype=np.int64))
        # Base bones keep their indices in the combined `bones` list, so these joint
        # indices are directly valid in a graft mesh's JOINTS_0.
        base_jw, base_ji = _skin_influences(len(state.rest_vertices), state.figure.skin, bones)
        for mesh in grafts:
            weld: dict[int, np.ndarray] = {}
            weld_w: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for gv, rv in mesh.geometry.graft.vertex_pairs:
                if 0 <= gv < len(mesh.rest_vertices) and 0 <= rv < len(base_normals):
                    weld[gv] = base_normals[rv].copy()
                    weld_w[gv] = (base_ji[rv].copy(), base_jw[rv].copy())
            mesh.weld_normals = weld
            mesh.weld_weights = weld_w

    body_arrays = _base_body_arrays(state, bones, morph_normals, hidden_faces or None, bake_morphs=bake_morphs)
    body_faces = state.figure.geometry.faces if state.figure.geometry else None
    open_surfaces = [_is_open_surfaced(body_faces, double_sided_boundary)]
    specs: list[tuple[str, dict]] = [("Mesh", body_arrays)]
    mesh_materials: list[dict[str, T.Material]] = [base_materials if base_materials is not None else state.materials]
    for mesh, skin in zip(extra_meshes, remapped_skins):
        mesh_materials.append(mesh.materials)
        open_surfaces.append(_is_open_surfaced(mesh.geometry.faces, double_sided_boundary))
        arrays = build_mesh_arrays(
            state.figure,
            mesh.uvset,
            mesh.rest_vertices,
            geometry=mesh.geometry,
            skin=skin,
            bones=bones,
            morph_targets=mesh.morph_targets,
            morph_normals=morph_normals,
            weld_normals=mesh.weld_normals,
            weld_weights=mesh.weld_weights,
            bake_morphs=bake_morphs,
        )
        specs.append((mesh.name, arrays))
    write_gltf_multi(
        out_path,
        _bin_path(out_path),
        specs,
        state,
        tex_size=tex_size,
        mesh_materials=mesh_materials,
        bones=bones,
        local_by_id=local_by_id,
        bind_by_id=bind_by_id,
        normal_strength=normal_strength,
        flip_green=flip_green,
        open_surfaces=open_surfaces,
    )
    return {"vertices": len(state.rest_vertices), "meshes": len(specs), "bones": len(bones)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal DAZ -> glTF exporter")
    ap.add_argument("base", help="base figure/scene .dsf/.duf (library-relative or absolute)")
    ap.add_argument(
        "--object",
        type=int,
        default=0,
        dest="object_index",
        help="top-level scene object index to export (0..n-1)",
    )
    ap.add_argument("--list-objects", action="store_true", help="list top-level scene objects and exit")
    ap.add_argument(
        "--layer", action="append", default=[], help="arbitrary DAZ layer asset to apply after the base (repeatable)"
    )
    ap.add_argument(
        "--conform",
        action="append",
        default=[],
        help="clothing .dsf to conform to the base figure and export as an extra mesh",
    )
    ap.add_argument(
        "--conform-edge-smooth",
        type=float,
        default=0.30,
        help="topology-only Laplacian smoothing of conform transfer (0 disables)",
    )
    ap.add_argument(
        "--conform-edge-smooth-iterations", type=int, default=8, help="Laplacian passes for --conform-edge-smooth"
    )
    ap.add_argument(
        "--conform-edge-smooth-only",
        action="append",
        default=None,
        help="only smooth conform meshes whose name contains this substring (repeatable; default: hair)",
    )
    ap.add_argument(
        "--conform-edge-smooth-all",
        action="store_true",
        help="smooth all conform meshes, ignoring --conform-edge-smooth-only",
    )
    ap.add_argument(
        "--out",
        default="/tmp/daz_export/character.glb",
        help="output path (.glb for single-file, or .gltf/.json for split files)",
    )
    ap.add_argument("--library", default=DEFAULT_LIBRARY)
    ap.add_argument("--frame", type=float, default=0.0, help="animation frame sampled from layer presets")
    ap.add_argument(
        "--tex-size", type=int, default=DEFAULT_TEX_SIZE, help="max texture dimension when embedding (0 disables textures)"
    )
    ap.add_argument(
        "--normal-strength",
        type=float,
        default=1.0,
        help="global normalTexture scale; 0 skips normal/bump maps entirely",
    )
    ap.add_argument(
        "--flip-green", action="store_true", help="invert the green channel (DirectX convention normal maps)"
    )
    ap.add_argument(
        "--single-primitive", action="store_true", help="export all faces as one glTF primitive (one material)"
    )
    ap.add_argument(
        "--morph-normals", action="store_true", help="export morph-target NORMAL deltas (larger and slower)"
    )
    ap.add_argument(
        "--bake-morphs",
        action="store_true",
        help="bake weighted morphs into the base mesh positions and drop morph targets "
        "(normals are recomputed on the baked positions)",
    )
    ap.add_argument(
        "--base-only",
        action="store_true",
        help="export only the base figure mesh (skip conforming clothing/hair and grafts; wins over --conform)",
    )
    ap.add_argument(
        "--base-only-with-grafts",
        action="store_true",
        help="export the base figure mesh plus graft meshes only, merged into the base "
        "(skip non-graft conforming clothing/hair; wins over --conform)",
    )
    ap.add_argument(
        "--double-sided-boundary",
        type=float,
        default=DEFAULT_DOUBLE_SIDED_BOUNDARY,
        help="meshes whose boundary-edge fraction exceeds this (hair cards ~0.7) are open surfaces "
        "and export as doubleSided; DAZ renders both faces of cards and shells (0 disables)",
    )
    ap.add_argument("--verbose", action="store_true", help="print morph, pose, and geometry diagnostics")
    args = ap.parse_args()

    if args.list_objects:
        char_data = load_daz_path(args.base, args.library)
        for i, n in enumerate(top_level_scene_nodes(char_data)):
            print(f"{i}  {n.get('id') or n.get('name')}  {n.get('url', '')}")
        return

    state = load_character_state(
        args.base, args.layer, library=args.library, frame=args.frame, verbose=args.verbose, top_level_index=args.object_index
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    is_scene = bool((state.char_data or {}).get("scene"))
    base_fragment = scene_base_geometry_fragment(state) if is_scene else None
    base_materials = collect_materials(state.char_data, base_fragment) if base_fragment else state.materials

    edge_smooth = args.conform_edge_smooth if args.conform_edge_smooth > 0 else None
    edge_iterations = max(1, args.conform_edge_smooth_iterations)
    edge_only: tuple[str, ...]
    if args.conform_edge_smooth_all:
        edge_only = ()
    elif args.conform_edge_smooth_only is not None:
        edge_only = tuple(args.conform_edge_smooth_only)
    else:
        edge_only = ("hair",)

    def smooth_for_name(name: str) -> float | None:
        if edge_smooth is None or not edge_only:
            return edge_smooth
        lname = str(name).lower()
        return edge_smooth if any(t.lower() in lname for t in edge_only) else None

    grafts_only = args.base_only_with_grafts
    extra: list[ConformedMesh] | None = None
    if args.conform and not args.base_only:
        morph_state = scene_morph_state(state.char_data, state.library)
        loaded = [
            load_conformed_clothing(
                state,
                path,
                scene_data=state.char_data,
                library=args.library,
                frame=args.frame,
                morph_state=morph_state,
                edge_smooth=smooth_for_name(os.path.basename(path)),
                edge_smooth_iterations=edge_iterations,
                grafts_only=grafts_only,
            )
            for path in args.conform
        ]
        extra = [m for m in loaded if m is not None]
    elif is_scene and not args.base_only:
        extra = load_scene_conforms(
            state,
            frame=args.frame,
            edge_smooth=edge_smooth,
            edge_smooth_iterations=edge_iterations,
            edge_smooth_only=edge_only,
            grafts_only=grafts_only,
        )

    if grafts_only:
        extra = _graft_only(extra or [])
        if not extra:
            print("warning: --base-only-with-grafts: no graft meshes found, exporting base only")
            extra = None

    if extra is not None:
        write_multi_character(
            state,
            extra,
            args.out,
            tex_size=args.tex_size,
            base_materials=base_materials,
            morph_normals=args.morph_normals,
            bake_morphs=args.bake_morphs,
            normal_strength=args.normal_strength,
            flip_green=args.flip_green,
            double_sided_boundary=args.double_sided_boundary,
        )
    else:
        write_character(
            state,
            args.out,
            tex_size=args.tex_size,
            single_primitive=args.single_primitive,
            morph_normals=args.morph_normals,
            bake_morphs=args.bake_morphs,
            base_materials=base_materials,
            normal_strength=args.normal_strength,
            flip_green=args.flip_green,
            double_sided_boundary=args.double_sided_boundary,
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
