"""glTF exporter tests using a synthetic character state (no DAZ library needed).

Run:  python3 -m pydaz.tests.test_exporter   (or pytest)
"""

import io
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pydaz import data_types as T
from pydaz import daz_schema as S
from pydaz.exporters.gltf_min import _graft_only, write_character, write_multi_character


def _figure_doc() -> dict:
    return {
        "file_version": "0.6.0.0",
        "asset_info": {"id": "/data/Test/Figure.dsf", "type": "figure"},
        "geometry_library": [
            {
                "id": "geometry",
                "name": "geometry",
                "type": "polygon_mesh",
                "vertices": {"values": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]},
                "polylist": {"values": [[0, 0, 0, 1, 2, 3]]},
                "polygon_material_groups": {"values": ["Skin"]},
            }
        ],
        "node_library": [
            {
                "id": "figure",
                "name": "Figure",
                "type": "figure",
                "scale": [{"id": "x", "value": 1.0}, {"id": "y", "value": 1.0}, {"id": "z", "value": 1.0}],
            },
            {
                "id": "hip",
                "name": "hip",
                "type": "bone",
                "parent": "#figure",
                "center_point": [
                    {"id": "x", "value": 0.0},
                    {"id": "y", "value": 100.0},
                    {"id": "z", "value": 0.0},
                ],
                "scale": [{"id": "x", "value": 1.0}, {"id": "y", "value": 1.0}, {"id": "z", "value": 1.0}],
            },
            {
                "id": "spine",
                "name": "spine",
                "type": "bone",
                "parent": "#hip",
                "scale": [{"id": "x", "value": 1.0}, {"id": "y", "value": 1.0}, {"id": "z", "value": 1.0}],
            },
        ],
        "modifier_library": [
            {
                "id": "Skin",
                "name": "Skin",
                "parent": "#figure",
                "skin": {
                    "node": "#figure",
                    "geometry": "#geometry",
                    "vertex_count": 4,
                    "joints": [
                        {"id": "hip", "node": "#hip", "node_weights": {"values": [[0, 1.0], [1, 1.0], [2, 1.0], [3, 1.0]]}},
                        {"id": "spine", "node": "#spine", "node_weights": {"values": [[2, 0.5], [3, 0.5]]}},
                    ],
                },
            }
        ],
    }


def _uvset_doc() -> dict:
    return {
        "file_version": "0.6.0.0",
        "asset_info": {"id": "/data/Test/UV.dsf", "type": "uv_set"},
        "uv_set_library": [
            {
                "id": "uv",
                "name": "TestUV",
                "uvs": {"values": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                "polygon_vertex_indices": [],
            }
        ],
    }


def make_state(
    doc: dict | None = None, uvset_doc: dict | None = None, verts: np.ndarray | None = None
) -> T.DazCharacterState:
    figure = S.parse_daz(doc or _figure_doc())
    uvset = S.parse_daz(uvset_doc or _uvset_doc())
    if verts is None:
        verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    bones = figure.bones
    mat = T.Material(
        id="Skin-1",
        url=T.DazUrl(),
        geometry=T.DazUrl(),
        groups=["Skin"],
        diffuse=T.Channel(id="diffuse", type="float", value=[0.8, 0.6, 0.5, 1.0]),
    )
    return T.DazCharacterState(
        base_path="/data/Test/Figure.dsf",
        layer_paths=[],
        library="",
        frame=0.0,
        char_data={},
        figure=figure,
        uvset=uvset,
        rest_vertices=verts,
        morph_targets=[],
        bones=bones,
        local_by_id={b.id: np.eye(4) for b in bones},
        bind_by_id={b.id: np.eye(4) for b in bones},
        static_world_by_id={},
        base_root_world=np.eye(4),
        root_local_trs=np.eye(4),
        root_pose_trs=None,
        pose_local_by_id=None,
        materials={"Skin": mat},
        base_node_id="figure",
    )


def make_conformed() -> T.ConformedMesh:
    uvset = S.parse_daz(_uvset_doc())
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    geom = T.Geometry(
        id="pgeom",
        name="Cloth",
        vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        faces=[(0, 0, (0, 1, 2, 3))],
        material_groups=["Cloth"],
    )
    skin = T.Skin(
        node="#Cloth",
        geometry="#pgeom",
        vertex_count=4,
        joints=[T.Joint(id="hip", node="#hip", weights=[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)])],
    )
    return T.ConformedMesh(
        name="Cloth",
        geometry=geom,
        uvset=uvset,
        skin=skin,
        rest_vertices=verts,
        morph_targets=[T.MorphTarget(name="Fit", position=np.zeros((4, 3), dtype=np.float32), weight=1.0)],
        materials={},
    )


def _figure_doc_two_faces() -> dict:
    """Figure with two adjacent quads so a graft can hide one face and leave the body non-empty."""
    doc = _figure_doc()
    geom = doc["geometry_library"][0]
    geom["vertices"] = {"values": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]]}
    geom["polylist"] = {"values": [[0, 0, 0, 1, 4, 3], [1, 0, 1, 2, 5, 4]]}
    skin = doc["modifier_library"][0]["skin"]
    skin["vertex_count"] = 6
    skin["joints"][0]["node_weights"] = {
        "values": [[0, 1.0], [1, 1.0], [2, 1.0], [3, 1.0], [4, 1.0], [5, 1.0]]
    }
    skin["joints"][1]["node_weights"] = {"values": [[2, 0.5], [3, 0.5], [4, 0.5], [5, 0.5]]}
    return doc


def _uvset_doc_six() -> dict:
    doc = _uvset_doc()
    doc["uv_set_library"][0]["uvs"] = {"values": [[i / 5, 0] for i in range(6)]}
    return doc


def _state_two_faces() -> T.DazCharacterState:
    verts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]], dtype=np.float32)
    return make_state(_figure_doc_two_faces(), _uvset_doc_six(), verts)


def read_glb(path: str) -> tuple[dict, bytes]:
    with open(path, "rb") as fh:
        data = fh.read()
    magic, version, length = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67, "not a GLB file"
    assert version == 2, "unsupported GLB version"
    assert length == len(data), "GLB length header mismatch"
    json_len, json_type = struct.unpack("<II", data[12:20])
    assert json_type == 0x4E4F534A, "missing JSON chunk"
    gltf = json.loads(data[20 : 20 + json_len])
    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack("<II", data[bin_offset : bin_offset + 8])
    assert bin_type == 0x004E4942, "missing BIN chunk"
    assert bin_len == len(data) - bin_offset - 8, "BIN length header mismatch"
    return gltf, data[bin_offset + 8 : bin_offset + 8 + bin_len]


def accessor_values(gltf: dict, bin_data: bytes, idx: int, dtype, shape: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    view = gltf["bufferViews"][acc["bufferView"]]
    arr = np.frombuffer(bin_data, dtype=dtype, count=acc["count"] * shape, offset=view.get("byteOffset", 0))
    return arr.reshape(acc["count"], shape)


def test_write_character() -> None:
    state = make_state()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "figure.glb")
        summary = write_character(state, out, tex_size=0)
        gltf, bin_data = read_glb(out)

        assert summary["vertices"] == 4
        assert summary["bones"] == 2

        nodes = gltf["nodes"]
        assert [nodes[i]["name"] for i in range(4)] == ["Z_UP", "Armature", "Mesh", "root"]
        assert nodes[0].get("children") == [1]
        assert nodes[1].get("children") == [2, 3]

        mesh = nodes[2]
        assert mesh.get("mesh") == 0 and mesh.get("skin") == 0
        assert all(k not in mesh for k in ("translation", "rotation", "scale"))

        root_children = nodes[3].get("children", [])
        assert len(root_children) == 1 and root_children[0] >= 4

        skin = gltf["skins"][0]
        expected_joints = [4, 5, 3]
        assert skin["joints"] == expected_joints
        ibm_count = gltf["accessors"][skin["inverseBindMatrices"]]["count"]
        assert ibm_count == len(expected_joints)

        prim = gltf["meshes"][0]["primitives"][0]
        attrs = set(prim["attributes"])
        assert {"POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"} <= attrs
        assert "targets" not in prim
        assert "animations" not in gltf

        weights = accessor_values(gltf, bin_data, prim["attributes"]["WEIGHTS_0"], np.float32, 4)
        weighted = weights.sum(axis=1) > 0.0
        assert int(weighted.sum()) > 0
        assert bool(np.allclose(weights.sum(axis=1)[weighted], 1.0, atol=1e-4))

        factor = gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
        assert [round(v, 6) for v in factor] == [0.8, 0.6, 0.5, 1.0]


def test_write_character_base_materials() -> None:
    state = make_state()
    override = T.Material(
        id="Skin-2",
        url=T.DazUrl(),
        geometry=T.DazUrl(),
        groups=["Skin"],
        diffuse=T.Channel(id="diffuse", type="float", value=[0.1, 0.2, 0.3, 1.0]),
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "base_mats.glb")
        write_character(state, out, tex_size=0, base_materials={"Skin": override})
        gltf, _ = read_glb(out)

        factor = gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
        assert [round(v, 6) for v in factor] == [0.1, 0.2, 0.3, 1.0]


def _state_with_sss(weight: float | None) -> T.DazCharacterState:
    state = make_state()
    channels = [
        T.MaterialChannel(
            channel=T.Channel(
                id="Translucency Color",
                type="float_color",
                value=[0.576, 0.192, 0.133],
                current_value=[0.576, 0.192, 0.133],
                image_file="/Runtime/Textures/SSS.jpg",
            )
        )
    ]
    if weight is not None:
        channels.append(
            T.MaterialChannel(
                channel=T.Channel(id="Translucency Weight", type="float", value=weight, current_value=weight)
            )
        )
    state.materials["Skin"] = T.Material(
        id="Skin-1", url=T.DazUrl(), geometry=T.DazUrl(), groups=["Skin"], channels=channels
    )
    return state


def test_sss_base_color_export() -> None:
    state = _state_with_sss(0.5)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "sss.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)

        mat = gltf["materials"][0]
        # weight 0.5 x the 3-channel color
        assert [round(v, 3) for v in mat["extensions"]["KHR_materials_volume"]["baseColorTransmission"]] == [
            0.288,
            0.096,
            0.067,
        ]
        assert "KHR_materials_volume" in gltf["extensionsUsed"]
        assert "KHR_materials_transmission" not in (mat.get("extensions") or {})


def test_sss_layer_off_when_weight_zero() -> None:
    state = _state_with_sss(0.0)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "sss_off.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)

        assert "KHR_materials_volume" not in (gltf["materials"][0].get("extensions") or {})


def _state_with_refraction(cutout_value: float | None, cutout_texture: bool) -> T.DazCharacterState:
    state = make_state()
    channels = [
        T.MaterialChannel(channel=T.Channel(id="Refraction Weight", type="float", value=0.6, current_value=0.6)),
        T.MaterialChannel(channel=T.Channel(id="Refraction Index", type="float", value=1.38, current_value=1.38)),
    ]
    if cutout_value is not None:
        channels.append(
            T.MaterialChannel(
                channel=T.Channel(
                    id="Cutout Opacity",
                    type="float",
                    value=cutout_value,
                    current_value=cutout_value,
                    image_file="/Runtime/Textures/Cutout.jpg" if cutout_texture else "",
                )
            )
        )
    state.materials["Skin"] = T.Material(
        id="Skin-1", url=T.DazUrl(), geometry=T.DazUrl(), groups=["Skin"], channels=channels
    )
    return state


def test_transmission_suppressed_by_cutout_texture() -> None:
    # A cutout opacity map makes the material non-opaque (BLEND); transmission
    # models a solid volume, so it must be suppressed (e.g. DAZ hair assets).
    state = _state_with_refraction(cutout_value=1.2, cutout_texture=True)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "cutout_tex.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)

        mat = gltf["materials"][0]
        assert mat.get("alphaMode") == "BLEND"
        assert "KHR_materials_transmission" not in (mat.get("extensions") or {})
        assert "KHR_materials_ior" not in (mat.get("extensions") or {})


def test_boundary_edge_fraction_separates_cards_from_closed_meshes() -> None:
    from pydaz.exporters.gltf_min import _boundary_edge_fraction

    # 2x2 quad card grid: open surface, most edges on the boundary
    card = [
        (0, 0, (0, 1, 4, 3)),
        (1, 0, (1, 2, 5, 4)),
        (2, 0, (3, 4, 7, 6)),
        (3, 0, (4, 5, 8, 7)),
    ]
    # cube: closed manifold, no boundary edges
    box = [
        (0, 0, (0, 1, 2, 3)),
        (1, 0, (4, 7, 6, 5)),
        (2, 0, (0, 4, 5, 1)),
        (3, 0, (3, 2, 6, 7)),
        (4, 0, (0, 3, 7, 4)),
        (5, 0, (1, 5, 6, 2)),
    ]
    assert abs(_boundary_edge_fraction(card) - 8 / 12) < 1e-9
    assert _boundary_edge_fraction(box) == 0.0


def test_open_surface_mesh_is_double_sided() -> None:
    # hair cards are open surfaces: DAZ renders both faces of every card and shell
    state = _state_channels([_chan("Cutout Opacity", 1.0, image_file="/Runtime/Textures/Cut.jpg")])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "double.glb")
        write_character(state, out, tex_size=0)
        mat = read_glb(out)[0]["materials"][0]
        assert mat.get("doubleSided") is True
        assert mat.get("alphaMode") == "BLEND"
        assert "alphaCutoff" not in mat

        closed = os.path.join(tmp, "single.glb")
        write_character(state, closed, tex_size=0, double_sided_boundary=0.0)
        other = read_glb(closed)[0]["materials"][0]
        assert not other.get("doubleSided")
        assert other.get("alphaMode") == "BLEND"


def _exported_alpha(gltf: dict, bin_data: bytes, mat_idx: int = 0) -> np.ndarray:
    from PIL import Image

    pbr = gltf["materials"][mat_idx]["pbrMetallicRoughness"]
    src = gltf["textures"][pbr["baseColorTexture"]["index"]]["source"]
    return np.asarray(Image.open(io.BytesIO(_image_bytes(gltf, bin_data, src))))[..., 3]


def test_cutout_alpha_is_stored_linear() -> None:
    # glTF baseColorTexture alpha is linear and DAZ marks opacity maps map_gamma 1,
    # so the stored values must pass through untouched (no sRGB re-encode)
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        op = os.path.join(tmp, "op.png")
        ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        Image.fromarray(ramp, "L").save(op)

        state = _state_channels([_chan("Cutout Opacity", 1.0, image_file=op)])
        out = os.path.join(tmp, "linear.glb")
        write_character(state, out, tex_size=64)
        gltf, bin_data = read_glb(out)
        assert abs(int(_exported_alpha(gltf, bin_data).mean()) - int(ramp.mean())) <= 2


def test_srgb_marked_opacity_map_is_decoded() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        op = os.path.join(tmp, "op.png")
        ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        Image.fromarray(ramp, "L").save(op)

        chan = T.Channel(id="Cutout Opacity", type="float", value=1.0, current_value=1.0, image_file=op, map_gamma=0)
        state = _state_channels([chan])
        out = os.path.join(tmp, "srgb.glb")
        write_character(state, out, tex_size=64)
        gltf, bin_data = read_glb(out)
        mean = float(_exported_alpha(gltf, bin_data).mean()) / 255.0
        x = ramp.astype(np.float32) / 255.0
        expected = float(np.mean(((x + 0.055) / 1.055) ** 2.4))
        assert abs(mean - expected) < 0.02 and mean < 0.4


def test_cutout_scalar_multiplies_opacity_map() -> None:
    # Iray scales the opacity map by the channel value; the factor must survive in baseColorFactor.a
    state = _state_channels([_chan("Cutout Opacity", 0.6, image_file="/Runtime/Textures/Cut.jpg")])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "scalar_map.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)
        assert round(gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3], 3) == 0.6


def test_cutout_scalar_above_one_amplifies_alpha() -> None:
    # DAZ hair cards set Cutout Opacity to 2-3x to fatten thin strands; a glTF factor cannot
    # exceed 1, so the amplifier is baked into the stored alpha (Iray scales the map the same way)
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        op = os.path.join(tmp, "op.png")
        ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        Image.fromarray(ramp, "L").save(op)

        state = _state_channels([_chan("Cutout Opacity", 3.0, image_file=op)])
        out = os.path.join(tmp, "gain.glb")
        write_character(state, out, tex_size=64)
        gltf, bin_data = read_glb(out)
        got = _exported_alpha(gltf, bin_data).astype(np.float32) / 255.0
        expected = np.clip(ramp.astype(np.float32) / 255.0 * 3.0, 0.0, 1.0)
        assert float(np.abs(got - expected).mean()) < 0.02


def test_transmission_suppressed_by_cutout_scalar() -> None:
    state = _state_with_refraction(cutout_value=0.5, cutout_texture=False)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "cutout_scalar.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)

        mat = gltf["materials"][0]
        assert mat.get("alphaMode") == "BLEND"
        assert "KHR_materials_transmission" not in (mat.get("extensions") or {})


def test_transmission_exported_when_opaque() -> None:
    # Control: refraction on an opaque material (cutout = 1.0, no texture) keeps glass.
    state = _state_with_refraction(cutout_value=1.0, cutout_texture=False)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "glass.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)

        mat = gltf["materials"][0]
        assert mat.get("alphaMode", "OPAQUE") == "OPAQUE"
        ext = mat.get("extensions") or {}
        assert ext["KHR_materials_transmission"]["transmissionFactor"] == 0.6
        assert ext["KHR_materials_ior"]["ior"] == 1.38


def _state_channels(channels: list[T.Channel]) -> T.DazCharacterState:
    state = make_state()
    state.materials["Skin"] = T.Material(
        id="Skin-1",
        url=T.DazUrl(),
        geometry=T.DazUrl(),
        groups=["Skin"],
        diffuse=T.Channel(id="diffuse", type="float", value=[0.8, 0.6, 0.5, 1.0]),
        channels=[T.MaterialChannel(channel=c) for c in channels],
    )
    return state


def _chan(cid: str, value=None, image_file: str = "") -> T.Channel:
    return T.Channel(id=cid, type="float", value=value, current_value=value, image_file=image_file)


def _ramp_png(path: str, size: int = 64):
    from PIL import Image

    arr = np.tile(np.linspace(0, 255, size, dtype=np.uint8), (size, 1))
    Image.fromarray(arr, "L").save(path)
    return path


def _image_bytes(gltf: dict, bin_data: bytes, image_idx: int) -> bytes:
    bv = gltf["bufferViews"][gltf["images"][image_idx]["bufferView"]]
    off = bv.get("byteOffset", 0)
    return bin_data[off : off + bv["byteLength"]]


def test_roughness_from_dual_lobe_specular() -> None:
    # DAZ skin: the glossy layer is off (Glossy Roughness 0) and all specular lives
    # in the dual-lobe layer, so roughness must come from Specular Lobe 1 Roughness.
    state = _state_channels(
        [
            _chan("Dual Lobe Specular Weight", 0.119),
            _chan("Specular Lobe 1 Roughness", 0.498),
            _chan("Glossy Layered Weight", 0.0),
            _chan("Glossy Roughness", 0.0),
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rough.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)
        assert round(gltf["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"], 3) == 0.498


def test_matte_when_no_specular_layers() -> None:
    state = _state_channels(
        [_chan("Dual Lobe Specular Weight", 0.0), _chan("Glossy Layered Weight", 0.0), _chan("Glossy Roughness", 0.0)]
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "matte.glb")
        write_character(state, out, tex_size=0)
        gltf, _ = read_glb(out)
        assert gltf["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] == 0.8


def test_roughness_map_exported() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        rough_map = _ramp_png(os.path.join(tmp, "rough.png"))
        state = _state_channels(
            [_chan("Dual Lobe Specular Weight", 1.0), _chan("Specular Lobe 1 Roughness", 0.7, image_file=rough_map)]
        )
        out = os.path.join(tmp, "orm.glb")
        write_character(state, out, tex_size=32)
        gltf, bin_data = read_glb(out)

        pbr = gltf["materials"][0]["pbrMetallicRoughness"]
        src = gltf["textures"][pbr["metallicRoughnessTexture"]["index"]]["source"]
        assert gltf["images"][src]["name"] == "rough_ORM"
        # a roughness map keeps its channel multiplier, metallic stays unset
        assert pbr["roughnessFactor"] == 0.7 and pbr["metallicFactor"] == 1.0

        im = Image.open(io.BytesIO(_image_bytes(gltf, bin_data, src)))
        arr = np.asarray(im)
        assert arr.shape[2] == 3
        assert int(arr[:, :, 0].max()) == 0
        assert abs(int(arr[:, :, 1].mean()) - 127) < 8
        assert int(arr[:, :, 2].max()) == 0


def test_gloss_map_inverted_to_roughness() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        gloss_map = _ramp_png(os.path.join(tmp, "gloss.png"))
        state = _state_channels(
            [
                _chan("Dual Lobe Specular Weight", 1.0),
                _chan("Dual Lobe Specular Reflectivity", 0.5, image_file=gloss_map),
            ]
        )
        out = os.path.join(tmp, "gloss.glb")
        write_character(state, out, tex_size=32)
        gltf, bin_data = read_glb(out)

        pbr = gltf["materials"][0]["pbrMetallicRoughness"]
        src = gltf["textures"][pbr["metallicRoughnessTexture"]["index"]]["source"]
        assert pbr["roughnessFactor"] == 1.0
        arr = np.asarray(Image.open(io.BytesIO(_image_bytes(gltf, bin_data, src))))
        # white gloss (shiny) must become low roughness: the ramp runs backwards
        assert int(arr[0, 0, 1]) > int(arr[0, -1, 1])


def _normal_png(path: str, size: int = 64, rgb=(160, 128, 255)) -> str:
    from PIL import Image

    Image.new("RGB", (size, size), rgb).save(path)
    return path


def test_bump_map_converted_to_normal() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        bump = _ramp_png(os.path.join(tmp, "bump.png"))
        state = _state_channels([_chan("Bump Strength", 3.0, image_file=bump)])
        out = os.path.join(tmp, "nrm.glb")
        write_character(state, out, tex_size=64)
        gltf, bin_data = read_glb(out)

        mat = gltf["materials"][0]
        src = gltf["textures"][mat["normalTexture"]["index"]]["source"]
        assert gltf["images"][src]["name"] == "bump_NRM"
        assert mat["normalTexture"]["scale"] == 1.0

        arr = np.asarray(Image.open(io.BytesIO(_image_bytes(gltf, bin_data, src))), dtype=np.int32)
        # height rises left to right so the surface tilts towards -U; rows stay flat
        assert 110 < int(arr[32, 32, 0]) <= 126
        assert abs(int(arr[:, 32, 1].mean()) - 128) < 4
        assert int(arr[:, :, 2].min()) > 200


def test_normal_and_bump_are_composited() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        bump = _ramp_png(os.path.join(tmp, "bump.png"))
        nrm = _normal_png(os.path.join(tmp, "nrm.png"))
        out = os.path.join(tmp, "both.glb")

        both = _state_channels([_chan("Normal Map", 1.0, image_file=nrm), _chan("Bump Strength", 3.0, image_file=bump)])
        write_character(both, out, tex_size=64)
        gltf, bin_data = read_glb(out)
        mat = gltf["materials"][0]
        src = gltf["textures"][mat["normalTexture"]["index"]]["source"]
        assert gltf["images"][src]["name"] == "nrm_NRM"
        composited = int(np.asarray(Image.open(io.BytesIO(_image_bytes(gltf, bin_data, src))))[32, 32, 0])

        only = _state_channels([_chan("Normal Map", 1.0, image_file=nrm)])
        write_character(only, out, tex_size=64)
        gltf, bin_data = read_glb(out)
        src = gltf["textures"][gltf["materials"][0]["normalTexture"]["index"]]["source"]
        alone = int(np.asarray(Image.open(io.BytesIO(_image_bytes(gltf, bin_data, src))))[32, 32, 0])

        # the bump map leans towards -U, so it must pull the supplied +U map back
        assert composited < alone


def test_normal_maps_can_be_disabled() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        nrm = _normal_png(os.path.join(tmp, "nrm.png"))
        state = _state_channels([_chan("Normal Map", 1.0, image_file=nrm)])
        out = os.path.join(tmp, "off.glb")
        write_character(state, out, tex_size=64, normal_strength=0.0)
        gltf, _ = read_glb(out)
        assert "normalTexture" not in gltf["materials"][0]
        assert not gltf["images"]


def test_height_map_classification() -> None:
    from PIL import Image

    from pydaz.exporters.gltf_min import _is_height_map

    assert _is_height_map(Image.new("RGB", (64, 64), (128, 128, 128)))
    assert not _is_height_map(Image.new("RGB", (64, 64), (128, 128, 255)))


def test_image_library_ref_resolved() -> None:
    # DAZ stores some textures as '#id' keys into the scene image_library, not as paths.
    from pydaz.daz_state import collect_materials

    doc = {
        "image_library": [{"id": "EyeTex 1-2", "map": [{"url": "/Runtime/Textures/eye.jpg"}]}],
        "scene": {
            "materials": [
                {
                    "id": "Irises-1",
                    "url": "#Irises",
                    "geometry": "#geometry",
                    "groups": ["Irises"],
                    "diffuse": {
                        "channel": {
                            "id": "diffuse",
                            "type": "float_color",
                            "value": [0.9, 0.2, 0.2],
                            "image": "#EyeTex%201-2",
                        }
                    },
                }
            ]
        },
    }
    mats = collect_materials(doc)
    assert mats["Irises"].diffuse.image == "/Runtime/Textures/eye.jpg"


def test_unresolved_image_ref_falls_back_to_tint() -> None:
    from pydaz.iray_material import iray_material

    mat = T.Material(
        id="Irises-1",
        url=T.DazUrl(),
        geometry=T.DazUrl(),
        groups=["Irises"],
        diffuse=T.Channel(id="diffuse", type="float_color", value=[0.9, 0.2, 0.2], image="#Missing-1"),
    )
    iray = iray_material(mat)
    assert iray.base_color == ""
    assert [round(v, 3) for v in iray.base_color_factor] == [0.9, 0.2, 0.2, 1.0]


def test_diffuse_tint_multiplies_base_color_texture() -> None:
    # hair caps author a grayscale opacity map in the diffuse slot and tint it dark;
    # the tint must survive as baseColorFactor (the texture stays shared/deduped)
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        tex = os.path.join(tmp, "cap.png")
        Image.new("RGB", (8, 8), (97, 97, 97)).save(tex)
        state = make_state()
        state.materials["Skin"] = T.Material(
            id="Skin-1",
            url=T.DazUrl(),
            geometry=T.DazUrl(),
            groups=["Skin"],
            diffuse=T.Channel(
                id="diffuse",
                type="float_color",
                value=[0.753, 0.753, 0.753],
                current_value=[0.137, 0.098, 0.063],
                image_file=tex,
            ),
        )
        out = os.path.join(tmp, "tint.glb")
        write_character(state, out, tex_size=32)
        gltf, _ = read_glb(out)

        pbr = gltf["materials"][0]["pbrMetallicRoughness"]
        assert "baseColorTexture" in pbr
        assert [round(v, 3) for v in pbr["baseColorFactor"]] == [0.137, 0.098, 0.063, 1.0]


def _state_group(group: str, channels: list[T.Channel]) -> T.DazCharacterState:
    doc = _figure_doc()
    doc["geometry_library"][0]["polygon_material_groups"] = {"values": [group]}
    state = make_state(doc)
    state.materials = {
        group: T.Material(
            id=f"{group}-1",
            url=T.DazUrl(),
            geometry=T.DazUrl(),
            groups=[group],
            channels=[T.MaterialChannel(channel=c) for c in channels],
        )
    }
    return state


def test_eye_shells_export_as_glass() -> None:
    # authored with refraction off and a cutout map; cornea/tear film are always glass
    for group, ior in (("Cornea", 1.376), ("EyeMoisture", 1.337), ("Eye Moisture Left", 1.337)):
        state = _state_group(
            group,
            [_chan("Refraction Weight", 0.0), _chan("Cutout Opacity", 0.5, image_file="/Runtime/Textures/Cut.jpg")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "eye.glb")
            write_character(state, out, tex_size=0)
            gltf, _ = read_glb(out)

            mat = gltf["materials"][0]
            assert mat.get("alphaMode", "OPAQUE") == "OPAQUE"
            ext = mat.get("extensions") or {}
            assert ext["KHR_materials_transmission"]["transmissionFactor"] == 1.0
            assert ext["KHR_materials_ior"]["ior"] == ior
            assert mat["pbrMetallicRoughness"]["roughnessFactor"] == 0.05
            assert "baseColorTexture" not in mat["pbrMetallicRoughness"]


def test_collect_materials_merge() -> None:
    from pydaz.daz_state import collect_materials

    def scene_mat(mid: str, grp: str, cid: str, val: float) -> dict:
        return {
            "id": mid,
            "url": "#Skin",
            "groups": [grp],
            "extra": [
                {
                    "type": "studio_material_channels",
                    "channels": [{"channel": {"id": cid, "type": "float", "current_value": val}}],
                }
            ],
        }

    char_data = {
        "material_library": [
            {
                "id": "Skin",
                "url": "#Skin",
                "extra": [
                    {
                        "type": "studio_material_channels",
                        "channels": [
                            {"channel": {"id": "Glossy Roughness", "type": "float", "value": 0.5}},
                            {"channel": {"id": "Metallic Weight", "type": "float", "value": 0.25}},
                        ],
                    }
                ],
            }
        ],
        "scene": {
            "materials": [
                scene_mat("Skin-1", "Skin", "Glossy Roughness", 0.9),
                scene_mat("Skin-2", "Skin2", "Metallic Weight", 0.75),
            ]
        },
    }
    mats = collect_materials(char_data)
    m1, m2 = mats["Skin"], mats["Skin2"]
    assert m1.channel("Glossy Roughness").effective_value == 0.9  # scene wins
    assert m1.channel("Metallic Weight").effective_value == 0.25  # library base
    assert m2.channel("Glossy Roughness").effective_value == 0.5  # library base
    m1.channel("Metallic Weight").value = 1.0
    assert m2.channel("Metallic Weight").effective_value == 0.75  # no shared objects


def test_write_multi_character() -> None:
    state = make_state()
    conformed = make_conformed()
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "multi.glb")
        summary = write_multi_character(state, [conformed], out, tex_size=0)
        gltf, bin_data = read_glb(out)

        assert summary["meshes"] == 2
        assert summary["bones"] == 2

        nodes = gltf["nodes"]
        assert [n.get("name") for n in nodes[:5]] == ["Z_UP", "Armature", "root", "Mesh", "Cloth"]
        assert nodes[1].get("children") == [2, 3, 4]
        assert nodes[3].get("mesh") == 0 and nodes[3].get("skin") == 0
        assert nodes[4].get("mesh") == 1 and nodes[4].get("skin") == 0

        skin = gltf["skins"][0]
        assert skin["joints"] == [5, 6, 2]
        ibm_count = gltf["accessors"][skin["inverseBindMatrices"]]["count"]
        assert ibm_count == 3

        panty_prim = gltf["meshes"][1]["primitives"][0]
        attrs = set(panty_prim["attributes"])
        assert {"POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"} <= attrs
        assert len(panty_prim.get("targets", [])) == 1

        panty_mesh = gltf["meshes"][1]
        assert panty_mesh.get("weights") == [1.0]
        assert panty_mesh.get("extras", {}).get("targetNames") == ["Fit"]

        joints = accessor_values(gltf, bin_data, panty_prim["attributes"]["JOINTS_0"], np.uint16, 4)
        assert int(joints.max()) < summary["bones"]


def _state_with_morphs() -> T.DazCharacterState:
    state = make_state()
    # lifts verts 2/3 out of plane so baked normals differ from rest normals
    delta = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    state.morph_targets = [T.MorphTarget(name="Lift", position=delta, weight=0.5)]
    return state


def _quad_tris() -> np.ndarray:
    return np.array([[0, 1, 2], [0, 2, 3]])


def _baked_body(state: T.DazCharacterState) -> np.ndarray:
    return (
        state.rest_vertices.astype(np.float64)
        + sum(t.position.astype(np.float64) * t.weight for t in state.morph_targets)
    )


def test_bake_morphs_character() -> None:
    from pydaz.conform import compute_normals

    state = _state_with_morphs()
    baked = _baked_body(state)
    expected_normals = compute_normals(baked, _quad_tris())
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "baked.glb")
        write_character(state, out, tex_size=0, bake_morphs=True)
        gltf, bin_data = read_glb(out)

        mesh = gltf["meshes"][0]
        prim = mesh["primitives"][0]
        assert "targets" not in prim
        assert "weights" not in mesh

        positions = accessor_values(gltf, bin_data, prim["attributes"]["POSITION"], np.float32, 3)
        assert np.allclose(positions, baked, atol=1e-4)

        normals = accessor_values(gltf, bin_data, prim["attributes"]["NORMAL"], np.float32, 3)
        rest = state.rest_vertices.astype(np.float64)
        rest_normals = compute_normals(rest, _quad_tris())
        assert np.allclose(normals, expected_normals, atol=1e-4)
        # baked normals are a single recompute, not rest + weighted target-normal deltas
        assert not np.allclose(normals, rest_normals, atol=1e-3)
        target_delta = compute_normals(rest + state.morph_targets[0].position.astype(np.float64), _quad_tris()) - rest_normals
        assert not np.allclose(normals, rest_normals + target_delta * 0.5, atol=1e-3)


def test_bake_morphs_multi() -> None:
    state = _state_with_morphs()
    conformed = make_conformed()
    conformed.morph_targets[0].position = np.array(
        [[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 2]], dtype=np.float32
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "multi_baked.glb")
        write_multi_character(state, [conformed], out, tex_size=0, bake_morphs=True)
        gltf, bin_data = read_glb(out)

        body_prim = gltf["meshes"][0]["primitives"][0]
        assert "targets" not in body_prim
        assert "weights" not in gltf["meshes"][0]
        body_pos = accessor_values(gltf, bin_data, body_prim["attributes"]["POSITION"], np.float32, 3)
        assert np.allclose(body_pos, _baked_body(state), atol=1e-4)

        cloth_prim = gltf["meshes"][1]["primitives"][0]
        assert "targets" not in cloth_prim
        assert "weights" not in gltf["meshes"][1]
        cloth_pos = accessor_values(gltf, bin_data, cloth_prim["attributes"]["POSITION"], np.float32, 3)
        cloth_baked = conformed.rest_vertices.astype(np.float64) + conformed.morph_targets[0].position.astype(np.float64)
        assert np.allclose(cloth_pos, cloth_baked, atol=1e-4)


def test_bake_morphs_graft_weld_normals() -> None:
    from pydaz.conform import compute_normals

    state = _state_with_morphs()
    conformed = make_conformed()
    conformed.geometry.graft = T.Graft(vertex_pairs=[(0, 0)])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "graft_baked.glb")
        write_multi_character(state, [conformed], out, tex_size=0, bake_morphs=True)
        gltf, bin_data = read_glb(out)

        expected_weld = compute_normals(_baked_body(state), _quad_tris())[0]
        cloth_prim = gltf["meshes"][1]["primitives"][0]
        normals = accessor_values(gltf, bin_data, cloth_prim["attributes"]["NORMAL"], np.float32, 3)
        assert np.allclose(normals[0], expected_weld, atol=1e-4)


def test_graft_weld_weights_copied_from_base() -> None:
    state = make_state()
    conformed = make_conformed()
    # graft v2 welds to base v2, which blends hip+spine; the graft skin weights v2 to hip only
    conformed.geometry.graft = T.Graft(vertex_pairs=[(2, 2)])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "graft_weld.glb")
        write_multi_character(state, [conformed], out, tex_size=0)
        gltf, bin_data = read_glb(out)

        body_prim = gltf["meshes"][0]["primitives"][0]
        graft_prim = gltf["meshes"][1]["primitives"][0]
        body_j = accessor_values(gltf, bin_data, body_prim["attributes"]["JOINTS_0"], np.uint16, 4)
        body_w = accessor_values(gltf, bin_data, body_prim["attributes"]["WEIGHTS_0"], np.float32, 4)
        graft_j = accessor_values(gltf, bin_data, graft_prim["attributes"]["JOINTS_0"], np.uint16, 4)
        graft_w = accessor_values(gltf, bin_data, graft_prim["attributes"]["WEIGHTS_0"], np.float32, 4)

        # weld vertex must carry the base vertex's influences (hip+spine blend), not the graft skin's
        assert np.array_equal(graft_j[2], body_j[2])
        assert np.allclose(graft_w[2], body_w[2], atol=1e-4)
        assert len(np.nonzero(graft_w[2])[0]) == 2
        # non-weld graft vertices keep their own skin weights (v3 is not welded)
        assert not np.array_equal(graft_j[3], body_j[3]) or not np.allclose(graft_w[3], body_w[3])


def test_graft_only_filter() -> None:
    cloth = make_conformed()
    graft = make_conformed()
    graft.name = "Graft"
    graft.geometry.graft = T.Graft(vertex_pairs=[(0, 0)], hidden_polys=[1])
    kept = _graft_only([cloth, graft])
    assert [m.name for m in kept] == ["Graft"]
    assert _graft_only([]) == []


def test_write_multi_character_graft_hidden_faces() -> None:
    state = _state_two_faces()
    conformed = make_conformed()
    conformed.geometry.graft = T.Graft(vertex_pairs=[(0, 0)], hidden_polys=[1])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "graft_only.glb")
        summary = write_multi_character(state, [conformed], out, tex_size=0)
        gltf, _ = read_glb(out)

        assert summary["meshes"] == 2
        body_prim = gltf["meshes"][0]["primitives"][0]
        # base has two quads (4 tris / 12 indices); the graft hides face 1, leaving one quad
        assert gltf["accessors"][body_prim["indices"]]["count"] == 6


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
        except AssertionError as e:
            failed += 1
            print(f" FAIL {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f" ERROR {fn.__name__}: {type(e).__name__}: {e}")
        else:
            passed += 1
            print(f"  ok  {fn.__name__}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
