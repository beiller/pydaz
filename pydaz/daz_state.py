"""Evaluated DAZ character state used by exporters."""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import os
import urllib.parse
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pydaz import data_types as T
from pydaz import daz_schema as S
from pydaz.conform import conform_transfer, make_conform_context, make_conform_mapping
from pydaz.data_types import (
    ConformContext,
    ConformedMesh,
    DazCharacterState,
    MorphTarget,
)

DAZ_TO_METERS = 0.01
DEFAULT_LIBRARY = os.environ.get("DAZ_LIBRARY", "")


def _strip_trailing_commas(text: str) -> str:
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if j < len(text) and text[j] in "]}":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _load_daz_text(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(_strip_trailing_commas(text))


def resolve_path(path: str, library: str, *, required: bool = True) -> str | None:
    """Resolve a DAZ asset path, case-insensitively under the library."""
    if os.path.isabs(path) and os.path.exists(path):
        return path
    if not library:
        if required:
            raise FileNotFoundError(
                f"cannot resolve {path!r}: no DAZ library (set $DAZ_LIBRARY or pass --library)"
            )
        return None
    p = urllib.parse.unquote(path.lstrip("/"))
    full = os.path.join(library, p)
    if os.path.exists(full):
        return full
    parts = p.split("/")

    def dfs(cur: str, idx: int) -> str | None:
        if idx == len(parts):
            return cur if os.path.exists(cur) else None
        target = parts[idx].lower()
        try:
            entries = os.listdir(cur)
        except OSError:
            return None
        for entry in entries:
            if entry.lower() == target:
                res = dfs(os.path.join(cur, entry), idx + 1)
                if res is not None:
                    return res
        return None

    res = dfs(library, 0)
    if res is None and required:
        raise FileNotFoundError(f"cannot resolve {path!r} under {library}")
    return res


def load_daz_path(path: str, library: str) -> dict:
    """Load a .dsf/.duf given a library-relative (or absolute) path."""
    full = resolve_path(path, library)
    if full is None:
        raise FileNotFoundError(path)
    with open(full, "rb") as fh:
        head = fh.read(2)
    if head == b"\x1f\x8b":
        with gzip.open(full, "rt", encoding="utf-8-sig") as gf:
            return _load_daz_text(gf.read())
    with open(full, encoding="utf-8-sig") as fh:
        return _load_daz_text(fh.read())


def _is_figure_data(data: T.RawDict | None) -> bool:
    if not data:
        return False
    info = data.get("asset_info") or {}
    typ = info.get("type", "")
    if typ == "scene":
        return False
    geoms = data.get("geometry_library") or []
    if not geoms or not (geoms[0].get("vertices") or {}).get("values"):
        return False
    if typ:
        return typ == "figure"
    return "scene" not in data


def top_level_scene_nodes(char_data: T.RawDict) -> list[T.RawDict]:
    nodes = (char_data or {}).get("scene", {}).get("nodes", []) or []
    return [n for n in nodes if n.get("geometries") and not n.get("parent")]


def _scene_parent_id(n: T.RawDict) -> str | None:
    parent = n.get("parent")
    if not parent:
        return None
    return parent.lstrip("#")


def scene_node_subtree_ids(char_data: T.RawDict, root_id: str) -> set[str]:
    nodes = (char_data or {}).get("scene", {}).get("nodes", []) or []
    children: dict[str, list[str]] = {}
    for n in nodes:
        nid = n.get("id")
        pid = _scene_parent_id(n)
        if nid and pid:
            children.setdefault(pid, []).append(nid)
    out: set[str] = set()
    stack = [root_id]
    while stack:
        nid = stack.pop()
        if nid in out:
            continue
        out.add(nid)
        stack.extend(children.get(nid, []))
    return out


def resolve_figure_data(char_data: T.RawDict, library: str, top_level_index: int = 0) -> tuple[T.RawDict, T.RawDict, str]:
    """Return (figure_dict, uvset_dict, base_node_id) for a character file.

    If the file is a figure .dsf, use it directly. If it's a .duf scene,
    use the top-level geometry node at `top_level_index`.
    """
    if _is_figure_data(char_data):
        figure = char_data
        base_node_id = ""
    else:
        tops = top_level_scene_nodes(char_data)
        if not tops:
            raise ValueError("scene has no top-level geometry node to load")
        if not 0 <= top_level_index < len(tops):
            raise ValueError(f"top_level_index {top_level_index} out of range (0..{len(tops) - 1})")
        node = tops[top_level_index]
        base_node_id = node.get("id", "")
        u = S.parse_url(node.get("url", ""))
        if not u.asset_path:
            raise ValueError(f"top-level node {base_node_id!r} has no asset url")
        figure = load_daz_path(u.asset_path, library)
        if figure is None or not _is_figure_data(figure):
            raise ValueError(f"top-level node {base_node_id!r} does not point at a loadable figure")

    geom = figure["geometry_library"][0]
    uv_url = S.parse_url(geom.get("default_uv_set", ""))
    if uv_url.asset_path:
        uvset = load_daz_path(uv_url.asset_path, library)
        if uvset is None:
            raise ValueError(f"uv set not found: {uv_url.asset_path}")
    else:
        uvset = figure
    return figure, uvset, base_node_id


def _morph_delta_meters(mod: T.RawDict, n_verts: int) -> np.ndarray | None:
    m = mod.get("morph")
    if not m:
        return None
    deltas = m.get("deltas", {}).get("values", [])
    if not deltas:
        return None
    arr = np.zeros((n_verts, 3), dtype=np.float32)
    for vid, dx, dy, dz in deltas:
        if 0 <= vid < n_verts:
            arr[vid] = (dx * DAZ_TO_METERS, dy * DAZ_TO_METERS, dz * DAZ_TO_METERS)
    return arr


def _morph_name(mod: T.RawDict, key: tuple) -> str:
    return mod.get("name") or mod.get("id") or key[1] or "morph"


def _norm_path(p: str) -> str:
    """Case-insensitive relative path key (DAZ filesystem is case-insensitive;
    URL form 'DAZ 3D' and disk form 'Daz 3D' must match)."""
    p = urllib.parse.unquote(p.lstrip("/"))
    return "/".join(part.lower() for part in p.split("/"))


TRANSFORM_FIELDS = {"translation", "rotation", "scale", "orientation", "center_point"}
_AXIS = {"x": 0, "y": 1, "z": 2}
_CHAN_FIELD = {
    "center_point": "cp",
    "translation": "trans",
    "rotation": "rot",
    "orientation": "rot",
    "scale": "scale",
}
_POSE_FIELD = {"center_point": "cp", "translation": "trans", "rotation": "rot", "scale": "scale"}


def _new_node_delta(scale: T.Vec3 = (0.0, 0.0, 0.0), general: float = 0.0) -> T.NodeDelta:
    return {
        "cp": (0.0, 0.0, 0.0),
        "trans": (0.0, 0.0, 0.0),
        "rot": (0.0, 0.0, 0.0),
        "scale": scale,
        "general": general,
    }


def _formula_channel(url: str) -> tuple[str, str, str]:
    u = S.parse_url(url)
    field = u.field_path
    field = field.removesuffix("/value")
    path = u.asset_path if u.asset_path.startswith("/") else ""
    return _norm_path(path), u.fragment, field


def _parse_formula(f: T.RawDict, resolve_ref: Callable, src_path: str) -> tuple | None:
    ops = f.get("operations") or []
    if not ops or ops[0].get("op") != "push":
        return None
    op0 = ops[0]
    inp: tuple = ()
    if op0.get("url"):
        in_path, in_frag, in_field = _formula_channel(op0["url"])
        if in_field == "value":
            key = resolve_ref(in_path, in_frag, src_path)
            if key is None:
                return None
            inp = ("morph", key)
        elif in_field.partition("/")[0] in TRANSFORM_FIELDS:
            inp = ("scene", in_path, in_frag, in_field)
        else:
            return None
    else:
        try:
            inp = ("const", float(op0.get("val", 0.0) or 0.0))
        except (TypeError, ValueError):
            return None
    if len(ops) == 1:
        const = 1.0
    elif len(ops) >= 3 and ops[-1].get("op") == "mult" and ops[1].get("op") == "push" and not ops[1].get("url"):
        try:
            const = float(ops[1].get("val", 1.0) or 1.0)
        except (TypeError, ValueError):
            return None
    else:
        return None
    out_path, out_frag, out_field = _formula_channel(f.get("output", ""))
    if out_field == "value":
        key = resolve_ref(out_path, out_frag, src_path)
        if key is None:
            return None
        return (inp, ("morph", key), const)
    if out_field.partition("/")[0] in TRANSFORM_FIELDS and out_frag:
        if not out_path:
            out_path = src_path
        return (inp, ("chan", out_path, out_frag, out_field), const)
    return None


def _scene_modifier_value(m: T.RawDict, char_data: T.RawDict) -> float:
    ch = m.get("channel")
    if isinstance(ch, dict):
        val = ch.get("current_value", ch.get("value", 0.0))
        try:
            return float(val) if val is not None else 0.0
        except (TypeError, ValueError):
            return 0.0
    u = S.parse_url(m.get("url", ""))
    if not u.asset_path and u.fragment:
        for mod in (char_data or {}).get("modifier_library", []) or []:
            if mod.get("id") == u.fragment:
                val = (mod.get("channel") or {}).get("current_value", 0.0)
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return 0.0
    return 0.0


def scene_morph_items(char_data: dict) -> list[tuple[str, str, float, str]]:
    items = []
    for m in (char_data or {}).get("scene", {}).get("modifiers", []) or []:
        mid = m.get("id")
        url = m.get("url")
        if not mid or not url:
            continue
        u = S.parse_url(url)
        if not u.asset_path and not u.fragment:
            continue
        val = _scene_modifier_value(m, char_data)
        parent = (m.get("parent") or "").lstrip("#")
        items.append((u.asset_path, u.fragment, val, parent))
    return items


def evaluate_morphs(
    items: list[tuple[str, str, float]],
    char_data: T.RawDict,
    library: str,
    file_cache: dict | None = None,
) -> tuple[dict[tuple, float], dict[tuple, T.NodeDelta], list[list[tuple]], dict[tuple, dict]]:
    files: dict[str, dict | None] = dict(file_cache or {})

    def load_file(path: str):
        key = _norm_path(path)
        if key not in files:
            if not path:
                files[key] = char_data
            else:
                p = resolve_path(path, library, required=False)
                files[key] = load_daz_path(p, library) if p else None
        return files[key]

    def find_mod(data: dict | None, frag: str) -> dict | None:
        mods = (data or {}).get("modifier_library", []) or []
        if frag:
            for mod in mods:
                if mod.get("id") == frag:
                    return mod
        for mod in mods:
            if mod.get("morph") or mod.get("formulas"):
                return mod
        return None

    nodes: dict[tuple, dict] = {}
    pending: list[tuple] = []

    def add_node(path: str, frag: str, base: float):
        data = load_file(path)
        mod = find_mod(data, frag)
        if data is None or mod is None:
            return None
        key = (_norm_path(path), mod.get("id", frag))
        if key not in nodes:
            nodes[key] = {"base": base, "data": data, "mod": mod}
            pending.append(key)
        return key

    keys: list[list] = []
    for path, frag, base in items:
        if frag:
            k = add_node(path, frag, base)
            keys.append([k] if k is not None else [])
        else:  # whole file: every morph/formula modifier at the same amount
            data = load_file(path)
            ks = [
                add_node(path, m.get("id", ""), base)
                for m in (data or {}).get("modifier_library", []) or []
                if m.get("morph") or m.get("formulas")
            ]
            keys.append([k for k in ks if k is not None])

    def resolve_ref(path: str, frag: str, src_path: str):
        """A field-'value' channel reference -> graph node key (created if new,
        base 0: an unapplied morph has value 0 in the scene)."""
        if not path:
            path = src_path
        key = add_node(path, frag, 0.0)
        if key is None and frag:
            fb = _fallback_morph_path(path, frag, library)
            if fb:
                key = add_node(fb, frag, 0.0)
        return key

    edges: dict[tuple, list] = {}
    while pending:
        key = pending.pop()
        if key in edges:
            continue
        src_path = key[0]
        edges[key] = []
        for f in nodes[key]["mod"].get("formulas") or []:
            e = _parse_formula(f, resolve_ref, src_path)
            if e:
                edges[key].append(e)

    scene_nodes = (char_data or {}).get("scene", {}).get("nodes", []) or []

    def scene_channel(norm_path: str, frag: str, field: str) -> float:
        """Saved value of a scene node transform channel (rest pose = 0)."""
        for n in scene_nodes:
            u = S.parse_url(n.get("url", ""))
            if norm_path:
                if _norm_path(u.asset_path) != norm_path or u.fragment != frag:
                    continue
            elif n.get("id") != frag:
                continue
            chan_key, _, sub = field.partition("/")
            for c in n.get(chan_key) or []:
                if c.get("id") == sub:
                    v = c.get("current_value", c.get("value", 0.0))
                    try:
                        return float(v or 0.0)
                    except (TypeError, ValueError):
                        return 0.0
        return 0.0

    def input_value(inp, vals: dict) -> float:
        if inp[0] == "morph":
            return vals[inp[1]]
        if inp[0] == "const":
            return inp[1]
        return scene_channel(inp[1], inp[2], inp[3])

    # value = base + sum of driving formula contributions (fixed point).
    # The stored channel value is the channel's own value; formulas add to it.
    values = {k: n["base"] for k, n in nodes.items()}
    for _ in range(len(nodes) + 2):
        new_values = {k: n["base"] for k, n in nodes.items()}
        for es in edges.values():
            for inp, out, const in es:
                contrib = input_value(inp, values) * const
                if out[0] == "morph":
                    new_values[out[1]] = new_values[out[1]] + contrib
        if all(abs(new_values[k] - values[k]) <= 1e-12 for k in values):
            values = new_values
            break
        values = new_values

    chan: dict[tuple, float] = {}
    for es in edges.values():
        for inp, out, const in es:
            if out[0] != "morph":
                ck = (out[1], out[2], out[3])
                chan[ck] = chan.get(ck, 0.0) + input_value(inp, values) * const

    node_deltas: dict[tuple, T.NodeDelta] = {}
    for (norm_path, node_id, field), dv in chan.items():
        if abs(dv) < 1e-12:
            continue
        kind, _, sub = field.partition("/")
        d = node_deltas.setdefault((norm_path, node_id), _new_node_delta())
        if kind == "scale" and sub == "general":
            d["general"] += dv
            continue
        fld = _CHAN_FIELD.get(kind)
        if fld is None or sub not in _AXIS:
            continue
        v = list(d[fld])
        v[_AXIS[sub]] += dv
        d[fld] = tuple(v)
    return values, node_deltas, keys, nodes


def _channel_clone(src: T.Channel) -> T.Channel:
    return dataclasses.replace(src)


def _merge_material_channels(dst: T.Material, base: T.Material) -> None:
    """Append `base` channels to `dst`; channels already present in `dst` win."""
    have = {mc.channel.id for mc in dst.channels}
    for mc in base.channels:
        if mc.channel.id in have:
            continue
        dst.channels.append(T.MaterialChannel(channel=_channel_clone(mc.channel)))
    if dst.diffuse is None and base.diffuse is not None:
        dst.diffuse = _copy_channel(base.diffuse)


def _image_library_index(char_data: T.RawDict) -> dict[str, str]:
    """Scene image_library maps a texture id to its file; some material channels
    reference that id ('#id') instead of the path."""
    out: dict[str, str] = {}
    for e in char_data.get("image_library", []) or []:
        if not isinstance(e, dict):
            continue
        eid = str(e.get("id") or "").lower()
        maps = e.get("map") or []
        url = str(maps[0].get("url") or "") if maps and isinstance(maps[0], dict) else ""
        if eid and url:
            out.setdefault(eid, url)
    return out


def _image_gamma_index(char_data: T.RawDict) -> dict[str, int]:
    """`map_gamma` per texture key from `image_library`: DAZ marks data maps (opacity,
    normal, roughness) gamma 1 = linear and colour maps (diffuse, SSS) gamma 0 = sRGB."""
    out: dict[str, int] = {}
    for e in char_data.get("image_library", []) or []:
        if not isinstance(e, dict) or not isinstance(e.get("map_gamma"), int):
            continue
        g = int(e["map_gamma"])
        keys = [str(e.get("id") or ""), str(e.get("name") or "")]
        maps = e.get("map") or []
        if maps and isinstance(maps[0], dict):
            url = str(maps[0].get("url") or "")
            keys += [url, os.path.basename(url)]
        for k in keys:
            k = urllib.parse.unquote(k).lower()
            if k:
                out.setdefault(k, g)
    return out


def _resolve_image_refs(
    mats: Iterable[T.Material], images: dict[str, str], gammas: dict[str, int] | None = None
) -> None:
    """Replace '#imageId' texture references with library paths and stamp each mapped
    channel with its `map_gamma` (1 = linear data, 0 = sRGB colour)."""
    for mat in mats:
        channels = [mc.channel for mc in mat.channels]
        if mat.diffuse is not None:
            channels.append(mat.diffuse)
        for ch in channels:
            for attr in ("image_file", "image"):
                v = getattr(ch, attr, "")
                if not isinstance(v, str) or not v.startswith("#"):
                    continue
                hit = images.get(urllib.parse.unquote(v[1:]).lower())
                if hit:
                    setattr(ch, attr, hit)
            if gammas and ch.map_gamma < 0:
                for attr in ("image_file", "image"):
                    v = getattr(ch, attr, "")
                    if not isinstance(v, str) or not v or v.startswith("#"):
                        continue
                    u = urllib.parse.unquote(v).lower()
                    g = gammas.get(u, gammas.get(os.path.basename(u)))
                    if g is not None:
                        ch.map_gamma = g
                        break


def collect_materials(char_data: T.RawDict | None, fragment: str | None = None) -> dict[str, T.Material]:
    out: dict[str, T.Material] = {}
    if not char_data:
        return out
    lib_by_name: dict[str, T.Material] = {}
    for m in char_data.get("material_library", []) or []:
        mm = S.parse_material(m)
        name = mm.url.fragment or mm.id.split("-")[0]
        if name:
            lib_by_name.setdefault(name, mm)

    for m in (char_data.get("scene", {}) or {}).get("materials", []) or []:
        mm = S.parse_material(m)
        lib = lib_by_name.get(mm.url.fragment) or lib_by_name.get(mm.id.split("-")[0])
        if lib is not None:
            _merge_material_channels(mm, lib)
            if not mm.shader_type:
                mm.shader_type = lib.shader_type
        if fragment is not None and (mm.geometry.fragment or mm.geometry.asset_id) != fragment:
            continue
        for grp in mm.groups:
            out.setdefault(grp, mm)
    _resolve_image_refs(out.values(), _image_library_index(char_data), _image_gamma_index(char_data))
    return out


_LOCAL_MORPH_CACHE: dict[str, str | None] = {}


def _anim_value_at(anim: T.RawDict, frame: float = 0.0) -> Any:
    keys = anim.get("keys", []) or []
    if not keys:
        return None
    try:
        if frame <= keys[0][0]:
            return keys[0][1]
        if frame >= keys[-1][0]:
            return keys[-1][1]
    except (TypeError, IndexError):
        return keys[-1][1]
    for i in range(len(keys) - 1):
        t0, v0 = keys[i]
        t1, v1 = keys[i + 1]
        if t0 <= frame <= t1:
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) and t1 > t0:
                return v0 + (v1 - v0) * (frame - t0) / (t1 - t0)
            return v0
    return keys[-1][1]


def _local_morph_path(name: str, library: str) -> str | None:
    name = (name or "").rstrip(":")
    if not name:
        return None
    if name in _LOCAL_MORPH_CACHE:
        return _LOCAL_MORPH_CACHE[name]
    result = None
    root = Path(library)
    for pattern in (f"data/**/Morphs/**/{name}.dsf", f"data/**/{name}.dsf"):
        for match in root.glob(pattern):
            if match.is_file():
                result = str(match)
                break
        if result:
            break
    _LOCAL_MORPH_CACHE[name] = result
    return result


_MORPH_ROOT_INDEX_CACHE: dict[str, dict[str, str]] = {}


def _morph_index_for_root(root: str, library: str) -> dict[str, str]:
    key = _norm_path(root)
    if key in _MORPH_ROOT_INDEX_CACHE:
        return _MORPH_ROOT_INDEX_CACHE[key]
    out: dict[str, str] = {}
    full = resolve_path(root, library, required=False)
    if full:
        for p in Path(full).rglob("*.dsf"):
            if not p.is_file():
                continue
            try:
                data = load_daz_path(str(p), library)
            except (OSError, ValueError):
                continue
            for mod in data.get("modifier_library", []) or []:
                mid = mod.get("id")
                if mid and (mod.get("morph") or mod.get("formulas")):
                    out.setdefault(mid, str(p))
    _MORPH_ROOT_INDEX_CACHE[key] = out
    return out


def _fallback_morph_path(norm_path: str, frag: str, library: str) -> str | None:
    if not frag:
        return None
    parts = (norm_path or "").split("/")
    if len(parts) >= 3 and parts[0] == "data":
        for n in (3, 2):
            root = "/".join(parts[:n])
            idx = _morph_index_for_root(root, library)
            if frag in idx:
                return idx[frag]
    return _local_morph_path(frag, library)


def _is_real_asset_path(path: str) -> bool:
    return bool(path) and path.startswith("/") and not path.startswith("//")


def _is_transform_field(field: str) -> bool:
    parts = (field or "").split("/")
    return len(parts) >= 3 and parts[0] in TRANSFORM_FIELDS and parts[-1] == "value"


def _material_target(url: str):
    u = S.parse_url(url)
    frag = u.fragment.rstrip(":")
    if not frag.startswith("materials/"):
        return None
    mat_id = frag.split("/", 1)[1]
    field = u.field_path
    if field.startswith("extra/studio_material_channels/channels/"):
        rest = field.split("channels/", 1)[1]
    else:
        rest = field
    cid, _, sub = rest.partition("/")
    if not cid:
        return None
    return mat_id, cid, sub


def _set_material_channel(mat: T.Material, cid: str, sub: str, value) -> None:
    if value is None:
        return
    if cid == "diffuse":
        if mat.diffuse is None:
            mat.diffuse = T.Channel(id="diffuse", type="float_color")
        ch = mat.diffuse or T.Channel(id="diffuse")
    else:
        existing = next((mc.channel for mc in mat.channels if mc.channel.id == cid), None)
        if existing is None:
            existing = T.Channel(id=cid)
            mat.channels.append(T.MaterialChannel(channel=existing))
        ch = existing
    if sub in ("image_file", "image"):
        if value:
            attr = "image_file" if sub == "image_file" else "image"
            setattr(ch, attr, str(value))
    elif sub == "value":
        ch.value = value
        ch.current_value = value


def _copy_channel(dst: T.Channel, src: T.Channel) -> None:
    if src.image_file:
        dst.image_file = src.image_file
    if src.image:
        dst.image = src.image
    if src.value is not None:
        dst.value = src.value
    if src.current_value is not None:
        dst.current_value = src.current_value


def _overlay_material(dst: T.Material, src: T.Material) -> None:
    if src.diffuse is not None:
        if dst.diffuse is None:
            dst.diffuse = src.diffuse
        else:
            _copy_channel(dst.diffuse, src.diffuse)
    for mc in src.channels:
        target = next((dm.channel for dm in dst.channels if dm.channel.id == mc.channel.id), None)
        if target is None:
            dst.channels.append(T.MaterialChannel(channel=mc.channel))
        else:
            _copy_channel(target, mc.channel)


def layer_materials(data: T.RawDict, frame: float = 0.0) -> dict[str, T.Material]:
    mats = collect_materials(data)
    for anim in data.get("scene", {}).get("animations", []) or []:
        tgt = _material_target(anim.get("url", ""))
        if not tgt:
            continue
        mat_id, cid, sub = tgt
        if mat_id not in mats:
            mats[mat_id] = T.Material(
                id=mat_id,
                url=S.parse_url(f"#{mat_id}"),
                geometry=S.parse_url(""),
                groups=[mat_id],
            )
        value = _anim_value_at(anim, frame)
        if value is None:
            continue
        _set_material_channel(mats[mat_id], cid, sub, value)
    _resolve_image_refs(mats.values(), _image_library_index(data), _image_gamma_index(data))
    return mats


def merge_materials(base_data: T.RawDict, layers: list[T.RawDict], frame: float = 0.0) -> dict[str, T.Material]:
    out = collect_materials(base_data)
    for layer in layers or []:
        lm = layer_materials(layer, frame)
        for grp, mat in lm.items():
            if grp in out:
                _overlay_material(out[grp], mat)
            else:
                out[grp] = mat
    return out


def _dedupe_items(items: list[tuple]) -> list[tuple]:
    out: list[tuple] = []
    index: dict[tuple, int] = {}
    for item in items:
        key = (item[0], item[1])
        if key in index:
            out[index[key]] = item
        else:
            index[key] = len(out)
            out.append(item)
    return out


def layer_morph_items(data: T.RawDict, library: str, frame: float = 0.0) -> list[tuple[str, str, float, str | None]]:
    items: list[tuple[str, str, float, str | None]] = list(scene_morph_items(data))
    scene = data.get("scene", {}) or {}
    is_bare_morph = (data.get("asset_info") or {}).get("type") == "modifier"
    if data.get("modifier_library") and (not scene or is_bare_morph):
        path = (data.get("asset_info") or {}).get("id", "")
        if path and any(
            (m or {}).get("morph") or (m or {}).get("formulas") for m in data.get("modifier_library", []) or []
        ):
            items.append((path, "", 1.0, None))
    for anim in scene.get("animations", []) or []:
        u = S.parse_url(anim.get("url", ""))
        frag = u.fragment.rstrip(":")
        field = u.field_path
        if not frag or frag.startswith("materials/") or _is_transform_field(field):
            continue
        if not (field == "value/value" or field.endswith("/value")):
            continue
        val = _anim_value_at(anim, frame)
        if val is None:
            continue
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue
        if _is_real_asset_path(u.asset_path):
            path = u.asset_path
            item_frag = frag
        else:
            path = _local_morph_path(frag, library)
            item_frag = ""
        if not path:
            continue
        items.append((path, item_frag, val, None))
    return items


def layer_pose_values(
    data: T.RawDict, figure: T.DazFile, frame: float = 0.0, fig_id: str = ""
) -> dict[str, T.NodeDelta]:
    rest = {n.id: (n.transform, n.general_scale) for n in figure.nodes}
    fig_norm = _norm_path(fig_id) if fig_id else ""
    out: dict[str, T.NodeDelta] = {}

    def new() -> T.NodeDelta:
        d = _new_node_delta(scale=(1.0, 1.0, 1.0), general=1.0)
        d["has"] = set()
        return d

    for anim in data.get("scene", {}).get("animations", []) or []:
        u = S.parse_url(anim.get("url", ""))
        if _is_real_asset_path(u.asset_path) and fig_norm and _norm_path(u.asset_path) != fig_norm:
            continue
        frag = u.fragment.rstrip(":")
        parts = u.field_path.split("/")
        if len(parts) < 3 or parts[0] not in TRANSFORM_FIELDS or parts[-1] != "value":
            continue
        kind, axis = parts[0], parts[1]
        if frag not in rest or kind == "orientation":
            continue
        val = _anim_value_at(anim, frame)
        if val is None:
            continue
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue
        if kind == "scale" and axis == "general":
            d = out.setdefault(frag, new())
            d["general"] = val
            d["has"].add("scale/general")
            continue
        key = _POSE_FIELD.get(kind)
        if key is None or axis not in _AXIS:
            continue
        d = out.setdefault(frag, new())
        v = list(d[key])
        v[_AXIS[axis]] = val
        d[key] = tuple(v)
        d["has"].add(f"{kind}/{axis}")
    return out


def euler_to_quat(x: float, y: float, z: float, order: str) -> tuple[float, float, float, float]:
    """Euler angles (radians) with DAZ rotation_order string -> (x,y,z,w)."""
    q = {a: _axis_quat(a, v) for a, v in zip("XYZ", (x, y, z))}
    qs = [q[c] for c in order.upper()]
    out = qs[0]
    for other in qs[1:]:
        out = _quat_mul(out, other)
    return out


def _axis_quat(axis: str, ang: float) -> tuple[float, float, float, float]:
    s, c = math.sin(ang / 2), math.cos(ang / 2)
    if axis == "X":
        return (s, 0.0, 0.0, c)
    if axis == "Y":
        return (0.0, s, 0.0, c)
    return (0.0, 0.0, s, c)


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_to_mat4(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1],
        ]
    )


def _node_matrix(n: T.Node) -> np.ndarray:
    t = n.transform
    orient = np.radians(np.array(t.rotation, dtype=np.float64))
    q_orient = euler_to_quat(float(orient[0]), float(orient[1]), float(orient[2]), t.rotation_order)
    R_orient = quat_to_mat4(q_orient)
    offset = np.radians(np.array(t.rotation_offset, dtype=np.float64))
    q_offset = euler_to_quat(float(offset[0]), float(offset[1]), float(offset[2]), t.rotation_order)
    R_offset = quat_to_mat4(q_offset)
    S = np.diag([*np.array(t.scale) * float(n.general_scale), 1.0])
    Tt = np.eye(4)
    Tt[:3, 3] = np.array(t.translation) * DAZ_TO_METERS
    Tc = np.eye(4)
    Tc[:3, 3] = np.array(t.location) * DAZ_TO_METERS
    m = Tc @ R_orient @ Tt @ R_offset @ S
    return m


def _pose_offset_matrix(n: T.Bone | T.Node, d: T.NodeDelta) -> np.ndarray:
    """Local pose offset P = T @ R @ S for one node's DAZ pose channels."""
    Tt = np.eye(4)
    Tt[:3, 3] = np.array(d.get("trans", (0.0, 0.0, 0.0)), dtype=np.float64) * DAZ_TO_METERS
    ang = np.radians(np.array(d.get("rot", (0.0, 0.0, 0.0)), dtype=np.float64))
    q = euler_to_quat(float(ang[0]), float(ang[1]), float(ang[2]), n.transform.rotation_order)
    Ro = quat_to_mat4(q)
    scl = np.array(d.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64) * float(d.get("general", 1.0))
    S = np.diag([*scl, 1.0])
    return Tt @ Ro @ S


def build_skeleton(nodes: list[T.Node]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    world = {n.id: _node_matrix(n) for n in nodes}
    local: dict[str, np.ndarray] = {}
    for n in nodes:
        if n.parent is None or n.parent not in world:
            local[n.id] = world[n.id]
        else:
            local[n.id] = np.linalg.inv(world[n.parent]) @ world[n.id]
    return world, local


def _add3(a: T.Vec3, b: T.Vec3) -> T.Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _apply_delta_to_transform(t: T.Transform, d: T.NodeDelta, general_scale: float = 1.0):
    cp = _add3(t.location, d.get("cp", (0.0, 0.0, 0.0)))
    trans = _add3(t.translation, d.get("trans", (0.0, 0.0, 0.0)))
    rot_off = _add3(t.rotation_offset, d.get("rot", (0.0, 0.0, 0.0)))
    scl = _add3(t.scale, d.get("scale", (0.0, 0.0, 0.0)))
    gs = general_scale + d.get("general", 0.0)
    if cp == t.location and trans == t.translation and rot_off == t.rotation_offset and scl == t.scale and gs == general_scale:
        return t, general_scale
    return (
        T.Transform(
            location=cp,
            rotation=t.rotation,
            scale=scl,
            rotation_order=t.rotation_order,
            translation=trans,
            rotation_offset=rot_off,
        ),
        gs,
    )


def _apply_node_deltas(nodes: list[T.Node], node_deltas: dict) -> list[T.Node]:
    """Copy of nodes with per-node transform deltas applied."""
    out = []
    for n in nodes:
        d = node_deltas.get(n.id)
        if not d:
            out.append(n)
            continue
        t2, gs = _apply_delta_to_transform(n.transform, d, n.general_scale)
        if t2 is n.transform and gs == n.general_scale:
            out.append(n)
            continue
        out.append(dataclasses.replace(n, transform=t2, general_scale=gs))
    return out


def _figure_node_deltas(raw: dict, nodes: list[T.Node], fig_norm: str) -> dict:
    ids = {n.id for n in nodes}
    out: dict[str, T.NodeDelta] = {}
    for (path, nid), d in raw.items():
        if nid not in ids or (path and path != fig_norm):
            continue
        acc = out.get(nid)
        if acc is None:
            acc = out[nid] = _new_node_delta()
        for k in ("cp", "trans", "rot", "scale"):
            acc[k] = tuple(a + b for a, b in zip(acc[k], d[k]))
        acc["general"] += d["general"]
    return out


def trs_no_scale(m: np.ndarray) -> np.ndarray:
    """A TRS matrix with its scale component removed (translation + rotation kept)."""
    u, _, vt = np.linalg.svd(m[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    out = quat_to_mat4(mat4_to_quat(rot))
    out[:3, 3] = m[:3, 3]
    return out


def _bone_hierarchy(bones: list[T.Bone]) -> tuple[dict[str, list[str]], list[T.Bone]]:
    """(parent_id -> child ids, roots) for a bone list."""
    bone_ids = {b.id for b in bones}
    children: dict[str, list[str]] = {b.id: [] for b in bones}
    roots: list[T.Bone] = []
    for b in bones:
        if b.parent is not None and b.parent in bone_ids:
            children[b.parent].append(b.id)
        else:
            roots.append(b)
    return children, roots


def _scaleless_locals(bones: list[T.Bone], world_by_id: dict) -> dict:
    bone_ids = {b.id for b in bones}
    by_id = {b.id: b for b in bones}
    children, roots = _bone_hierarchy(bones)
    out: dict[str, np.ndarray] = {}

    def visit(b: T.Bone):
        p = world_by_id[b.id][:3, 3]
        r = trs_no_scale(world_by_id[b.id])[:3, :3]
        if b.parent is not None and b.parent in bone_ids:
            pp = world_by_id[b.parent][:3, 3]
            pr = trs_no_scale(world_by_id[b.parent])[:3, :3]
            d = pr.T @ (p - pp)
            rot = pr.T @ r
        else:
            d = p
            rot = r
        m = np.eye(4)
        m[:3, :3] = rot
        m[:3, 3] = d
        out[b.id] = m
        for cid in children[b.id]:
            visit(by_id[cid])

    for b in roots:
        visit(b)
    return out


def mat4_to_quat(m: np.ndarray) -> list[float]:
    m = m / np.sqrt(np.sum(m[:3, :3] ** 2, axis=0))
    t = m.trace()
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return [x / n, y / n, z / n, w / n]


def _pose_delta_text(d: T.NodeDelta) -> str | None:
    """Human-readable summary of a node's non-default pose channels (verbose)."""
    pose_like = "has" in d
    scale_default = (1.0, 1.0, 1.0) if pose_like else (0.0, 0.0, 0.0)
    general_default = 1.0 if pose_like else 0.0
    parts = [
        f"cp {d['cp']} cm" if any(d.get("cp", (0, 0, 0))) else None,
        f"trans {d['trans']} cm" if any(d["trans"]) else None,
        f"rot {d['rot']} deg" if any(d["rot"]) else None,
        f"scale {d['scale']} (general {d['general']:g})"
        if (d["scale"] != scale_default or d["general"] != general_default)
        else None,
    ]
    text = ", ".join(p for p in parts if p is not None)
    return text or None


def load_character_state(
    base_path: str,
    layer_paths: Sequence[str] = (),
    *,
    library: str = DEFAULT_LIBRARY,
    frame: float = 0.0,
    verbose: bool = False,
    top_level_index: int = 0,
) -> DazCharacterState:
    char_data = load_daz_path(base_path, library)
    figure_raw, uvset_raw, base_node_id = resolve_figure_data(char_data, library, top_level_index)
    figure = S.parse_daz(figure_raw)
    uvset = S.parse_daz(uvset_raw)

    g = figure.geometry
    if g is None:
        raise ValueError("figure has no geometry")
    verts = np.array(g.vertices, dtype=np.float64)

    fig_id = (figure_raw.get("asset_info") or {}).get("id", "")
    fig_norm = _norm_path(fig_id) if fig_id else ""
    fig_node_id = figure.nodes[0].id if figure.nodes else ""
    layers = [load_daz_path(p, library) for p in layer_paths]

    items: list[tuple[str, str, float, str | None]] = list(scene_morph_items(char_data))
    for layer in layers:
        items.extend(layer_morph_items(layer, library, frame))
    items = _dedupe_items(items)

    raw_node_deltas: dict[tuple[str, str], T.NodeDelta] = {}
    base_targets: dict[tuple, tuple[str, np.ndarray, float]] = {}
    if items:
        file_cache = {_norm_path(fig_id): figure_raw} if fig_id else {}
        values, raw_node_deltas, keys, mnodes = evaluate_morphs(
            [(p, f, v) for p, f, v, _par in items], char_data, library, file_cache
        )
        allowed_parent_ids = {x for x in (fig_node_id, g.id) if x}
        direct_keys: set = set()
        for ks in keys:
            for k in ks:
                if k is not None:
                    direct_keys.add(k)
        for key, node in mnodes.items():
            mod = node["mod"]
            if not mod.get("morph"):
                continue
            v = values.get(key, 0.0)
            parent_url = S.parse_url(mod.get("parent", ""))
            if parent_url.fragment:
                if parent_url.asset_path and (not fig_id or _norm_path(parent_url.asset_path) != fig_norm):
                    continue
                if parent_url.fragment not in allowed_parent_ids:
                    continue
            elif key not in direct_keys:
                continue
            if v == 0.0 and key not in direct_keys:
                continue
            delta = _morph_delta_meters(mod, len(verts))
            if delta is None:
                continue
            name = _morph_name(mod, key)
            base_targets[key] = (name, delta, v)
            if verbose:
                print(f"  morph {name}: weight {v:g}")

    pose_node_deltas: dict[str, T.NodeDelta] = {}
    for layer in layers:
        for nid, d in layer_pose_values(layer, figure, frame, fig_id).items():
            pose_node_deltas[nid] = d
    if verbose:
        for nid, d in pose_node_deltas.items():
            text = _pose_delta_text(d)
            if text:
                print(f"  pose -> node {nid}: {text}")

    rest_m = verts * DAZ_TO_METERS
    morph_targets = [
        MorphTarget(name=name, position=delta, weight=weight) for name, delta, weight in base_targets.values()
    ]

    morph_node_deltas = _figure_node_deltas(raw_node_deltas, figure.nodes, fig_norm)
    morphed_nodes = _apply_node_deltas(figure.nodes, morph_node_deltas) if morph_node_deltas else figure.nodes
    rest_world, rest_local = build_skeleton(morphed_nodes)
    root = morphed_nodes[0] if morphed_nodes else None
    bones = figure.bones
    root_id = root.id if root is not None else ""

    pose_no_root = {k: v for k, v in pose_node_deltas.items() if k != root_id}

    root_local_trs = np.eye(4)
    if root is not None:
        root_scale = np.array(root.transform.scale, dtype=np.float64) * float(root.general_scale)
        root_local_trs[:3, :3] = np.diag(root_scale)
        if verbose and not np.allclose(root_scale, 1.0, atol=1e-6):
            print(f"  figure root scale={np.round(root_scale, 4).tolist()}")

    base_root_world = np.eye(4)
    if figure.nodes:
        unmorphed_world, _ = build_skeleton(figure.nodes)
        base_root_node = figure.nodes[0]
        if base_root_node.id in unmorphed_world:
            base_root_world = root_local_trs @ unmorphed_world[base_root_node.id]

    root_pose_trs = None
    if root is not None and root_id in pose_node_deltas:
        root_pose_trs = _pose_offset_matrix(root, pose_node_deltas[root_id])
        if np.allclose(root_pose_trs, np.eye(4), atol=1e-9):
            root_pose_trs = None

    bind_by_id = {b.id: rest_world[b.id] for b in bones}
    static_world_by_id = {b.id: rest_world[b.id] for b in bones}

    pose_local_by_id = None
    if pose_no_root:
        bone_ids = {b.id for b in bones}
        by_id = {b.id: b for b in bones}
        children, pose_roots = _bone_hierarchy(bones)
        pose_world_no_root: dict[str, np.ndarray] = {}

        def pose_visit(b: T.Bone):
            d = pose_no_root.get(b.id)
            P = _pose_offset_matrix(b, d) if d else np.eye(4)
            if b.parent is not None and b.parent in bone_ids:
                pose_world_no_root[b.id] = pose_world_no_root[b.parent] @ rest_local[b.id] @ P
            else:
                pose_world_no_root[b.id] = rest_world[b.id] @ P
            for cid in children[b.id]:
                pose_visit(by_id[cid])

        for b in pose_roots:
            pose_visit(b)
        pose_local_by_id = _scaleless_locals(bones, pose_world_no_root)

    local_by_id = _scaleless_locals(bones, rest_world)
    if verbose:
        print(f"  {g.vertex_count} verts, {g.face_count} faces, {len(bones)} bones")

    if "hip" in rest_world and verbose:
        hip_node = next((n for n in morphed_nodes if n.id == "hip" or n.name == "hip"), None)
        if hip_node is not None:
            hip_w = rest_world["hip"][:3, 3]
            print(f"  hip rest world={np.round(hip_w, 4)}")

    materials = merge_materials(char_data, layers, frame)
    if materials and verbose:
        print(f"  materials: {len(materials)} groups with scene materials")

    return DazCharacterState(
        base_path=base_path,
        layer_paths=list(layer_paths),
        library=library,
        frame=frame,
        char_data=char_data,
        figure=figure,
        uvset=uvset,
        rest_vertices=rest_m,
        morph_targets=morph_targets,
        bones=bones,
        local_by_id=local_by_id,
        bind_by_id=bind_by_id,
        static_world_by_id=static_world_by_id,
        base_root_world=base_root_world,
        root_local_trs=root_local_trs,
        root_pose_trs=root_pose_trs,
        pose_local_by_id=pose_local_by_id,
        materials=materials,
        base_node_id=base_node_id,
    )


def scene_base_geometry_fragment(state: DazCharacterState) -> str | None:
    scene = (state.char_data or {}).get("scene")
    if not scene:
        return None
    for n in scene.get("nodes", []) or []:
        if state.base_node_id and n.get("id") == state.base_node_id:
            geoms = n.get("geometries")
            return geoms[0].get("id", "geometry") if geoms else None
    return None


def scene_morph_state(scene_data: dict | None, library: str, file_cache: dict | None = None):
    if scene_data is None:
        return None
    items = scene_morph_items(scene_data)
    if not items:
        return None
    values, node_deltas, keys, mnodes = evaluate_morphs(
        [(p, f, v) for p, f, v, _par in items], scene_data, library, file_cache
    )
    return items, values, keys, mnodes, node_deltas


def _scene_morphs_for_parents(
    scene_data: dict | None, parent_ids: set[str], library: str, morph_state: tuple | None = None
) -> list[tuple[tuple, T.RawDict, float]]:
    if scene_data is None or not parent_ids:
        return []
    if morph_state is None:
        morph_state = scene_morph_state(scene_data, library)
    if not morph_state:
        return []
    _items, values, _keys, mnodes, _node_deltas = morph_state
    normalized = {_norm_path(p) for p in parent_ids if p}
    out: list[tuple[tuple, T.RawDict, float]] = []
    for key, node in mnodes.items():
        mod = node["mod"]
        if not mod.get("morph"):
            continue
        v = values.get(key, 0.0)
        if v == 0.0:
            continue
        parent_url = S.parse_url(mod.get("parent", ""))
        parent_norm = _norm_path(parent_url.asset_path.replace("%20", " ")) if parent_url.asset_path else ""
        if (parent_url.fragment and parent_url.fragment in parent_ids) or (parent_norm and parent_norm in normalized):
            out.append((key, mod, v))
    return out


def _hidden_default_morphs(
    asset_path: str, geom: T.Geometry, library: str, n_verts: int
) -> list[tuple[tuple, str, np.ndarray, float]]:
    if not asset_path:
        return []
    for sub in ("Morphs/DAZ 3D/Base", "Morphs/Daz 3D/Base"):
        base = os.path.join(os.path.dirname(asset_path), sub)
        if os.path.isdir(base):
            break
    else:
        return []
    out: list[tuple[tuple, str, np.ndarray, float]] = []
    for fn in sorted(os.listdir(base)):
        if not fn.endswith(".dsf"):
            continue
        path = os.path.join(base, fn)
        data = load_daz_path(path, library)
        rel_key = _norm_path(os.path.relpath(path, library))
        for mod in data.get("modifier_library", []) or []:
            if S.parse_url(mod.get("parent", "")).fragment != geom.id:
                continue
            if mod.get("group") != "/Hidden":
                continue
            ch = mod.get("channel") or {}
            value = ch.get("current_value", ch.get("value", 0.0))
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if not value:
                continue
            delta = _morph_delta_meters(mod, n_verts)
            if delta is None:
                continue
            key = (rel_key, mod.get("id", ""))
            out.append((key, _morph_name(mod, key), delta, value))
    return out


def load_conformed_clothing(
    base_state: DazCharacterState,
    clothing_path: str,
    *,
    scene_data: dict | None = None,
    library: str | None = None,
    frame: float = 0.0,
    name: str | None = None,
    geometry_fragment: str | None = None,
    context: ConformContext | None = None,
    morph_state: tuple | None = None,
    edge_smooth: float | None = None,
    edge_smooth_iterations: int = 1,
    grafts_only: bool = False,
) -> ConformedMesh | None:
    library = library or base_state.library
    data = load_daz_path(clothing_path, library)
    file = S.parse_daz(data)
    geom = file.geometry
    if grafts_only and (geom is None or geom.graft is None):
        return None
    if geom is None:
        raise ValueError(f"clothing has no geometry: {clothing_path}")

    asset_id = (data.get("asset_info") or {}).get("id", "")
    asset_path = resolve_path(clothing_path, library, required=False) or ""
    if name is None:
        name = os.path.splitext(os.path.basename(asset_id or clothing_path))[0]
    rest_m = np.array(geom.vertices, dtype=np.float64) * DAZ_TO_METERS

    base_geom = base_state.figure.geometry
    if base_geom is None:
        raise ValueError("base figure has no geometry")
    base_rest = np.array(base_geom.vertices, dtype=np.float64) * DAZ_TO_METERS
    base_root_m = base_state.base_root_world
    base_rest = base_rest @ base_root_m[:3, :3].T + base_root_m[:3, 3]
    rest_m = rest_m @ base_root_m[:3, :3].T + base_root_m[:3, 3]
    base_tris = np.array(base_geom.triangles(), dtype=np.int64)
    if context is None:
        context = make_conform_context(base_rest, base_tris)
    cloth_tris = np.array(geom.triangles(), dtype=np.int64) if edge_smooth and base_state.morph_targets else None

    rigidity = np.zeros(len(rest_m), dtype=np.float32)
    if geom.rigidity:
        rigidity = np.clip(np.asarray(geom.rigidity, dtype=np.float32), 0.0, 1.0)
    graft_pairs = list(geom.graft.vertex_pairs) if geom.graft else []
    use_graft = bool(graft_pairs) and bool(np.any(rigidity > 0.0))

    # Graft weld vertices: snap to the base figure vertex position so the graft
    # surface merges seamlessly with the base mesh. Weld normals are resolved at
    # export time from the base surface (with graft-hidden faces removed).
    if graft_pairs:
        for gv, rv in graft_pairs:
            if 0 <= gv < len(rest_m) and 0 <= rv < len(base_rest):
                rest_m[gv] = base_rest[rv]

    targets: list[MorphTarget] = []
    if base_state.morph_targets:
        mapping = make_conform_mapping(rest_m, context)
        for bt in base_state.morph_targets:
            base_delta = np.asarray(bt.position, dtype=np.float64) @ base_root_m[:3, :3].T
            transfer = conform_transfer(
                mapping,
                context,
                base_delta,
                cloth_triangles=cloth_tris,
                edge_smooth=edge_smooth,
                edge_smooth_iterations=edge_smooth_iterations,
            )
            if use_graft:
                transfer = transfer * (1.0 - rigidity)[:, None]
            targets.append(
                MorphTarget(
                    name=bt.name,
                    position=np.asarray(transfer, dtype=np.float32),
                    weight=bt.weight,
                )
            )

    own_targets: dict[tuple, tuple[str, np.ndarray, float]] = {}
    for key, target_name, delta, value in _hidden_default_morphs(asset_path, geom, library, len(rest_m)):
        own_targets[key] = (target_name, delta, value)
    if scene_data is not None:
        parent_ids = {x for x in (name, geometry_fragment, asset_id) if x}
        for key, mod, value in _scene_morphs_for_parents(scene_data, parent_ids, library, morph_state):
            delta = _morph_delta_meters(mod, len(rest_m))
            if delta is None:
                continue
            own_targets[key] = (_morph_name(mod, key), delta, value)

    used_names = {t.name for t in targets}
    for target_name, delta, value in own_targets.values():
        unique_name = target_name
        i = 2
        while unique_name in used_names:
            unique_name = f"{target_name} {i}"
            i += 1
        used_names.add(unique_name)
        delta = np.asarray(delta, dtype=np.float64) @ base_root_m[:3, :3].T
        targets.append(MorphTarget(name=unique_name, position=delta, weight=value))

    node_deltas = morph_state[4] if morph_state is not None else {}
    norm_asset = _norm_path(asset_id) if asset_id else ""
    mesh_node_deltas = {
        nid: d for (path, nid), d in node_deltas.items() if d and (not norm_asset or _norm_path(path) == norm_asset)
    }

    uv_url = geom.default_uv_set
    if uv_url.asset_path:
        uvset = S.parse_daz(load_daz_path(uv_url.asset_path, library))
    else:
        uvset = file

    materials = collect_materials(scene_data, geometry_fragment)
    for mat in file.material_library:
        for grp in mat.groups:
            materials.setdefault(grp, mat)

    return ConformedMesh(
        name=name,
        geometry=geom,
        uvset=uvset,
        skin=file.skin,
        rest_vertices=rest_m,
        morph_targets=targets,
        materials=materials,
        nodes=file.nodes,
        asset_id=asset_id,
        node_deltas=mesh_node_deltas,
    )


def load_scene_conforms(
    state: DazCharacterState,
    *,
    context: ConformContext | None = None,
    frame: float = 0.0,
    edge_smooth: float | None = None,
    edge_smooth_iterations: int = 1,
    edge_smooth_only: tuple[str, ...] = (),
    grafts_only: bool = False,
) -> list[ConformedMesh]:
    scene = (state.char_data or {}).get("scene")
    if not scene:
        return []

    base_geom = state.figure.geometry
    if base_geom is None:
        raise ValueError("base figure has no geometry")
    base_rest = np.array(base_geom.vertices, dtype=np.float64) * DAZ_TO_METERS
    base_root_m = state.base_root_world
    base_rest = base_rest @ base_root_m[:3, :3].T + base_root_m[:3, 3]
    base_tris = np.array(base_geom.triangles(), dtype=np.int64)
    if context is None:
        context = make_conform_context(base_rest, base_tris)
    morph_state = scene_morph_state(state.char_data, state.library)

    nodes = scene.get("nodes", []) or []
    subtree = scene_node_subtree_ids(state.char_data, state.base_node_id) if state.base_node_id else None

    out: list[ConformedMesh] = []
    for n in nodes:
        geoms = n.get("geometries")
        if not geoms or not n.get("conform_target"):
            continue
        if subtree is not None:
            nid = n.get("id", "")
            conform_target = n.get("conform_target", "")
            conform_id = conform_target.lstrip("#") if conform_target else ""
            if nid not in subtree and conform_id not in subtree:
                continue
        if state.base_node_id and n.get("id") == state.base_node_id:
            continue
        u = S.parse_url(n.get("url", ""))
        if not u.asset_path or not u.asset_path.endswith(".dsf"):
            continue
        fragment = geoms[0].get("id", "geometry")
        name = n.get("name") or n.get("id")
        mesh_smooth = edge_smooth
        if edge_smooth_only:
            lname = str(name).lower()
            if not any(t.lower() in lname for t in edge_smooth_only):
                mesh_smooth = None
        mesh = load_conformed_clothing(
            state,
            u.asset_path,
            scene_data=state.char_data,
            library=state.library,
            frame=frame,
            name=name,
            geometry_fragment=fragment,
            context=context,
            morph_state=morph_state,
            edge_smooth=mesh_smooth,
            edge_smooth_iterations=edge_smooth_iterations,
            grafts_only=grafts_only,
        )
        if mesh is not None:
            out.append(mesh)
    return out
