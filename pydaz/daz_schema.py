"""Typed schema for DAZ Studio JSON assets (.dsf / .duf)."""

from __future__ import annotations

import urllib.parse
from typing import Any

from pydaz.data_types import (
    AssetInfo,
    Channel,
    DazFile,
    DazUrl,
    Formula,
    FormulaOp,
    Geometry,
    Graft,
    Joint,
    Material,
    MaterialChannel,
    Modifier,
    Morph,
    Node,
    Scene,
    SceneNode,
    Skin,
    Transform,
    UVSet,
)


def parse_url(url: str) -> DazUrl:
    url = (url or "").strip()
    if not url:
        return DazUrl()
    field_path = ""
    if "?" in url:
        url, field_path = url.rsplit("?", 1)
    fragment = ""
    if "#" in url:
        url, fragment = url.split("#", 1)
    # Grammar: <asset_id>:<asset_path>  (id before the colon, e.g. 'hip:/data/...')
    head, sep, tail = url.partition(":")
    if sep and tail.startswith("/"):
        asset_id, asset_path = head, tail
    else:
        asset_id, asset_path = "", url
    return DazUrl(
        asset_path=urllib.parse.unquote(asset_path),
        asset_id=urllib.parse.unquote(asset_id),
        fragment=urllib.parse.unquote(fragment),
        field_path=field_path,
    )


def channel_vec(channels: list[Channel], axis: str) -> float:
    for c in channels:
        if c.id == axis:
            return float(c.effective_value or 0.0)
    return 0.0


def channel_xyz(channels: list[Channel]) -> tuple[float, float, float]:
    return (channel_vec(channels, "x"), channel_vec(channels, "y"), channel_vec(channels, "z"))


def _as_channel_list(v: Any) -> list[Channel]:
    if isinstance(v, list):
        return [Channel.from_dict(x) for x in v if isinstance(x, dict)]
    if isinstance(v, dict):
        return [Channel.from_dict(v)]
    return []


def _parent(d: dict[str, Any]) -> str | None:
    p = d.get("parent")
    return None if p is None else urllib.parse.unquote(p).lstrip("#")


def _parse_node(d: dict[str, Any]) -> Node:
    n = Node(
        id=d["id"],
        name=d.get("name", d["id"]),
        type=d.get("type", "bone"),
        parent=_parent(d),
    )
    t = Transform(
        location=channel_xyz(_as_channel_list(d.get("center_point"))),
        rotation=channel_xyz(_as_channel_list(d.get("orientation"))),
        scale=channel_xyz(_as_channel_list(d.get("scale"))),
        rotation_order=(d.get("rotation_order") or "XYZ").upper(),
        translation=channel_xyz(_as_channel_list(d.get("translation"))),
    )
    gs = d.get("general_scale")
    if isinstance(gs, dict):
        n.general_scale = float(Channel.from_dict(gs).effective_value or 1.0)
    n.transform = t
    return n


def _parse_geometry(d: dict[str, Any]) -> Geometry:
    g = Geometry(
        id=d.get("id", "geometry"),
        name=d.get("name", d.get("id", "geometry")),
        type=d.get("type", "polygon_mesh"),
    )
    g.vertices = [(float(x[0]), float(x[1]), float(x[2])) for x in d.get("vertices", {}).get("values", [])]
    for fid, mg, *vs in d.get("polylist", {}).get("values", []):
        g.faces.append((int(fid), int(mg), tuple(int(v) for v in vs)))
    g.material_groups = list(d.get("polygon_material_groups", {}).get("values", []))
    uv = d.get("default_uv_set")
    if uv:
        g.default_uv_set = parse_url(uv)
    graft = d.get("graft")
    if graft:
        g.graft = Graft.from_dict(graft)
    rig = d.get("rigidity")
    if isinstance(rig, dict):
        n = len(d.get("vertices", {}).get("values", []))
        vals = [0.0] * n
        for item in rig.get("weights", {}).get("values", []) or []:
            try:
                idx = int(item[0])
                val = float(item[1])
            except (TypeError, ValueError, IndexError):
                continue
            if 0 <= idx < n:
                vals[idx] = val
        g.rigidity = vals
    return g


def _parse_uv_set(d: dict[str, Any]) -> UVSet:
    return UVSet(
        id=d.get("id", ""),
        name=d.get("name", d.get("id", "")),
        uvs=[(float(u[0]), float(u[1])) for u in d.get("uvs", {}).get("values", [])],
        polygon_vertex_indices=[(int(a), int(b), int(c)) for a, b, c in d.get("polygon_vertex_indices", [])],
    )


def _parse_skin(d: dict[str, Any]) -> Skin:
    s = Skin(
        node=d.get("node", ""),
        geometry=d.get("geometry", ""),
        vertex_count=int(d.get("vertex_count", 0)),
    )
    for j in d.get("joints", []):
        s.joints.append(
            Joint(
                id=j.get("id", ""),
                node=j.get("node", ""),
                weights=[(int(v), float(w)) for v, w in j.get("node_weights", {}).get("values", [])],
            )
        )
    return s


def _parse_modifier(d: dict[str, Any]) -> Modifier:
    m = Modifier(
        id=d.get("id", ""),
        name=d.get("name", d.get("id", "")),
        parent=parse_url(d.get("parent", "")),
    )
    if isinstance(d.get("channel"), dict):
        m.channel = Channel.from_dict(d["channel"])
    if d.get("morph"):
        m.morph = Morph.from_dict(d["morph"])
    for f in d.get("formulas", []) or []:
        m.formulas.append(
            Formula(
                output=parse_url(f.get("output", "")),
                operations=[
                    FormulaOp(op=o.get("op", ""), url=o.get("url", ""), val=o.get("val"))
                    for o in f.get("operations", [])
                ],
            )
        )
    if d.get("skin"):
        m.skin = _parse_skin(d["skin"])
    return m


def parse_material(d: dict[str, Any]) -> Material:
    m = Material(
        id=d.get("id", ""),
        url=parse_url(d.get("url", "")),
        geometry=parse_url(d.get("geometry", "")),
        groups=list(d.get("groups", [])),
        uv_set=parse_url(d.get("uv_set", "")),
    )
    diff = d.get("diffuse")
    if isinstance(diff, dict) and isinstance(diff.get("channel"), dict):
        m.diffuse = Channel.from_dict(diff["channel"])
    for e in d.get("extra") or []:
        etype = e.get("type", "")
        if etype.startswith("studio/material/"):
            m.shader_type = etype
        if etype == "studio_material_channels":
            for c in e.get("channels", []):
                if isinstance(c.get("channel"), dict):
                    m.channels.append(MaterialChannel(channel=Channel.from_dict(c["channel"])))
    return m


def _parse_scene_node(d: dict[str, Any]) -> SceneNode:
    geoms: list[DazUrl] = []
    gd = d.get("geometries")
    if isinstance(gd, list):
        for g in gd:
            if isinstance(g, dict) and g.get("url"):
                geoms.append(parse_url(g["url"]))
    elif isinstance(gd, str) and gd:
        geoms.append(parse_url(gd))
    return SceneNode(
        id=d.get("id", ""),
        name=d.get("name", d.get("id", "")),
        url=parse_url(d.get("url", "")),
        parent=_parent(d),
        geometry_urls=geoms,
    )


def _parse_scene(d: dict[str, Any]) -> Scene:
    return Scene(
        nodes=[_parse_scene_node(n) for n in d.get("nodes", [])],
        modifiers=[_parse_modifier(m) for m in d.get("modifiers", [])],
        materials=[parse_material(m) for m in d.get("materials", [])],
        animations=d.get("animations", []) or [],
    )


def _parse_asset_info(d: dict[str, Any]) -> AssetInfo:
    return AssetInfo(
        id=urllib.parse.unquote(d.get("id", "")),
        type=d.get("type", ""),
    )


def parse_daz(data: dict[str, Any]) -> DazFile:
    """Parse a decoded DAZ JSON dict into a DazFile. Tolerant of missing keys."""
    f = DazFile(
        file_version=data.get("file_version", ""),
        asset_info=_parse_asset_info(data.get("asset_info", {}) or {}),
        raw=data,
    )
    if "scene" in data:
        f.scene = _parse_scene(data["scene"])
    for g in data.get("geometry_library", []) or []:
        f.geometries.append(_parse_geometry(g))
    for n in data.get("node_library", []) or []:
        f.nodes.append(_parse_node(n))
    for m in data.get("modifier_library", []) or []:
        f.modifiers.append(_parse_modifier(m))
    for u in data.get("uv_set_library", []) or []:
        f.uv_sets.append(_parse_uv_set(u))
    for m in data.get("material_library", []) or []:
        f.material_library.append(parse_material(m))
    return f
