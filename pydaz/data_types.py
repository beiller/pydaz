"""Data types for DAZ assets and pydaz state."""

from __future__ import annotations

import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Face = tuple[int, int, tuple[int, ...]]
Vec3 = tuple[float, float, float]
RawDict = dict[str, Any]
NodeDelta = dict[str, Any]


def fan_triangles(indices: Sequence[int]) -> list[list[int]]:
    """Fan-triangulate one polygon's vertex indices."""
    n = len(indices)
    if n < 3:
        return []
    if n == 3:
        return [list(indices)]
    return [list(indices[0:1]) + list(indices[i : i + 2]) for i in range(1, n - 1)]


@dataclass(frozen=True)
class DazUrl:
    """Parsed DAZ URL. See module docstring for the grammar."""

    asset_path: str = ""  # /data/Daz 3D/.../Foo.dsf  (unquoted)
    asset_id: str = ""  # id of the asset inside the file
    fragment: str = ""  # node/material/uvset id ('#' part, unquoted)
    field_path: str = ""  # e.g. 'translation/x/value'

    @property
    def is_local(self) -> bool:
        return self.asset_path == ""

    def __str__(self) -> str:
        s = ""
        if self.asset_id:
            s += self.asset_id
        if self.asset_path:
            s += (":" if s else "") + self.asset_path
        if self.fragment:
            s += "#" + self.fragment
        if self.field_path:
            s += "?" + self.field_path
        return s


@dataclass
class Channel:
    """A single animatable value. Scalar channels appear as dicts;
    vector channels (rotation, translation, ...) appear as lists of these."""

    id: str = ""
    type: str = "float"
    value: Any = None
    current_value: Any = None
    image_file: str = ""
    image: str = ""
    # DAZ image_library map_gamma: 1 = linear data, 0 = sRGB colour, -1 = unknown
    map_gamma: int = -1

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Channel:
        return cls(
            id=d.get("id", ""),
            type=d.get("type", "float"),
            value=d.get("value"),
            current_value=d.get("current_value", d.get("value")),
            image_file=d.get("image_file", "") or "",
            image=d.get("image", "") or "",
            map_gamma=int(d["map_gamma"]) if isinstance(d.get("map_gamma"), int) else -1,
        )

    @property
    def effective_value(self) -> Any:
        return self.current_value if self.current_value is not None else self.value


@dataclass
class Transform:
    location: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    rotation_order: str = "XYZ"
    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation_offset: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class Bone:
    id: str
    name: str
    parent: str | None  # node id, '#' stripped
    transform: Transform = field(default_factory=Transform)
    general_scale: float = 1.0


@dataclass
class Node:
    id: str
    name: str
    type: str = "bone"
    parent: str | None = None
    transform: Transform = field(default_factory=Transform)
    general_scale: float = 1.0


@dataclass
class Graft:
    vertex_pairs: list[tuple[int, int]] = field(default_factory=list)  # (graft_vert, root_vert)
    hidden_polys: list[int] = field(default_factory=list)  # base figure face indices to delete

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Graft:
        g = cls()
        if not d:
            return g
        g.vertex_pairs = [(int(a), int(b)) for a, b in d.get("vertex_pairs", {}).get("values", [])]
        g.hidden_polys = [int(v) for v in d.get("hidden_polys", {}).get("values", [])]
        return g


@dataclass
class Geometry:
    id: str
    name: str
    type: str = "polygon_mesh"  # subdivision_surface | polygon_mesh
    vertices: list[tuple[float, float, float]] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)
    material_groups: list[str] = field(default_factory=list)  # indexed by face.material_group_index
    default_uv_set: DazUrl = field(default_factory=DazUrl)
    graft: Graft | None = None
    rigidity: list[float] = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def triangles(self) -> list[tuple[int, int, int]]:
        """Triangulate quads/n-gons (fan). Returns flat triangle tuples."""
        tris: list[tuple[int, int, int]] = []
        for _fid, _mg, vs in self.faces:
            for t in fan_triangles(vs):
                tris.append((t[0], t[1], t[2]))
        return tris


@dataclass
class UVSet:
    id: str
    name: str
    uvs: list[tuple[float, float]] = field(default_factory=list)
    polygon_vertex_indices: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def uv_count(self) -> int:
        return len(self.uvs)


@dataclass
class Joint:
    id: str  # == bone NAME
    node: str = ""  # '#boneName'
    weights: list[tuple[int, float]] = field(default_factory=list)  # (vertex, weight)


@dataclass
class Skin:
    node: str = ""
    geometry: str = ""
    vertex_count: int = 0
    joints: list[Joint] = field(default_factory=list)

    def joints_by_bone_name(self) -> dict[str, Joint]:
        return {j.id: j for j in self.joints}


@dataclass
class Morph:
    vertex_count: int = 0
    deltas: list[tuple[int, float, float, float]] = field(default_factory=list)  # (vid, dx, dy, dz)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Morph:
        return cls(
            vertex_count=int(d.get("vertex_count", 0)),
            deltas=[(int(a), float(b), float(c), float(e)) for a, b, c, e in d.get("deltas", {}).get("values", [])],
        )


@dataclass
class FormulaOp:
    op: str  # push | mult | spline_tcb | ...
    url: str = ""
    val: Any = None


@dataclass
class Formula:
    output: DazUrl
    operations: list[FormulaOp] = field(default_factory=list)


@dataclass
class Modifier:
    id: str
    name: str
    parent: DazUrl = field(default_factory=DazUrl)
    channel: Channel | None = None
    morph: Morph | None = None
    formulas: list[Formula] = field(default_factory=list)
    skin: Skin | None = None

    @property
    def is_morph(self) -> bool:
        return self.morph is not None or bool(self.formulas)


@dataclass
class MaterialChannel:
    channel: Channel


@dataclass
class Material:
    id: str
    url: DazUrl  # usually '#BaseMaterialName'
    geometry: DazUrl  # which geometry this applies to
    groups: list[str] = field(default_factory=list)  # polygon_material_groups names
    diffuse: Channel | None = None
    uv_set: DazUrl = field(default_factory=DazUrl)
    channels: list[MaterialChannel] = field(default_factory=list)
    shader_type: str = ""

    @property
    def base_name(self) -> str:
        return self.id.split("-")[0]  # 'Torso-1' -> 'Torso'

    def channel(self, cid: str) -> Channel | None:
        for mc in self.channels:
            if mc.channel.id == cid:
                return mc.channel
        if self.diffuse and self.diffuse.id == cid:
            return self.diffuse
        return None

    def texture(self, cid: str) -> str:
        """Texture file path for a channel id ('diffuse', 'Normal Map', ...)."""
        ch = self.channel(cid)
        if ch is None:
            return ""
        if ch.image_file:
            return urllib.parse.unquote(ch.image_file)
        if ch.image:
            return urllib.parse.unquote(ch.image)
        return ""


@dataclass
class SceneNode:
    id: str
    name: str
    url: DazUrl
    parent: str | None = None
    geometry_urls: list[DazUrl] = field(default_factory=list)

    @property
    def is_figure_instance(self) -> bool:
        return bool(self.geometry_urls)


@dataclass
class Scene:
    nodes: list[SceneNode] = field(default_factory=list)
    modifiers: list[Modifier] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    animations: list[dict[str, Any]] = field(default_factory=list)

    def materials_for_geometry(self, geom_fragment: str) -> list[Material]:
        """Materials whose geometry url points at '#<geom_fragment>'."""
        out = []
        for m in self.materials:
            frag = m.geometry.fragment or m.geometry.asset_id
            if frag == geom_fragment:
                out.append(m)
        return out


@dataclass
class AssetInfo:
    id: str = ""  # file path of the asset
    type: str = ""


@dataclass
class DazFile:
    """One parsed .dsf/.duf. Only the sections present in the file are set."""

    file_version: str = ""
    asset_info: AssetInfo = field(default_factory=AssetInfo)
    scene: Scene | None = None
    geometries: list[Geometry] = field(default_factory=list)
    nodes: list[Node] = field(default_factory=list)
    modifiers: list[Modifier] = field(default_factory=list)
    uv_sets: list[UVSet] = field(default_factory=list)
    material_library: list[Material] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    # -- convenience -------------------------------------------------------

    @property
    def geometry(self) -> Geometry | None:
        return self.geometries[0] if self.geometries else None

    @property
    def uv_set(self) -> UVSet | None:
        return self.uv_sets[0] if self.uv_sets else None

    @property
    def skin(self) -> Skin | None:
        for m in self.modifiers:
            if m.skin is not None:
                return m.skin
        return None

    @property
    def bones(self) -> list[Bone]:
        return [
            Bone(
                id=n.id,
                name=n.name,
                parent=n.parent,
                transform=n.transform,
                general_scale=n.general_scale,
            )
            for n in self.nodes
            if n.type == "bone"
        ]

    def node_by_id(self, nid: str) -> Node | None:
        for n in self.nodes:
            if n.id == nid:
                return n
        return None

    def node_by_name(self, name: str) -> Node | None:
        for n in self.nodes:
            if n.name == name:
                return n
        return None

    def morph_modifiers(self) -> list[Modifier]:
        return [m for m in self.modifiers if m.is_morph]


@dataclass
class IrayMaterial:
    base_color: str = ""
    base_color_factor: list[float] | None = None
    alpha: str = ""
    alpha_mode: str = "OPAQUE"
    alpha_factor: float | None = None
    alpha_gain: float = 1.0
    alpha_srgb: bool = False
    normal: str = ""
    bump_map: str = ""
    normal_strength: float = 1.0
    bump_strength: float = 1.0
    metallic_factor: float | None = None
    roughness_factor: float | None = None
    roughness_map: str = ""
    roughness_map_is_gloss: bool = False
    roughness_map_factor: float = 1.0
    metallic_map: str = ""
    diffuse_weight: float | None = None
    transmission_factor: float | None = None
    transmission_color: list[float] | None = None
    ior: float | None = None
    thickness: float | None = None
    ss_base_color: list[float] | None = None


@dataclass
class MorphTarget:
    name: str
    position: np.ndarray
    weight: float = 0.0


@dataclass
class DazCharacterState:
    base_path: str
    layer_paths: list[str]
    library: str
    frame: float
    char_data: RawDict
    figure: DazFile
    uvset: DazFile
    rest_vertices: np.ndarray
    morph_targets: list[MorphTarget]
    bones: list[Bone]
    local_by_id: dict[str, np.ndarray]
    bind_by_id: dict[str, np.ndarray]
    static_world_by_id: dict[str, np.ndarray]
    base_root_world: np.ndarray
    root_local_trs: np.ndarray
    root_pose_trs: np.ndarray | None
    pose_local_by_id: dict[str, np.ndarray] | None
    materials: dict[str, Material]
    base_node_id: str = ""


@dataclass
class ConformedMesh:
    name: str
    geometry: Geometry
    uvset: DazFile
    skin: Skin | None
    rest_vertices: np.ndarray
    morph_targets: list[MorphTarget]
    materials: dict[str, Material]
    nodes: list[Node] = field(default_factory=list)
    asset_id: str = ""
    node_deltas: dict[str, NodeDelta] = field(default_factory=dict)
    # graft weld vertices: graft vertex index -> base figure normal (matched at export)
    weld_normals: dict[int, np.ndarray] | None = None
    # graft weld vertices: graft vertex index -> (joints[4], weights[4]) copied from the base vertex
    weld_weights: dict[int, tuple[np.ndarray, np.ndarray]] | None = None


@dataclass
class ConformContext:
    base_rest: np.ndarray
    base_triangles: np.ndarray
    origin: np.ndarray
    cell_size: np.ndarray
    cells: dict[tuple[int, int, int], list[int]] = field(default_factory=dict)
    vertex_tris: list[list[int]] = field(default_factory=list)
