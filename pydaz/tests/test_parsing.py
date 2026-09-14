"""Schema and data-type tests using synthetic DAZ JSON (no DAZ library needed).

Run:  python3 -m pydaz.tests.test_parsing   (or pytest)
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pydaz import data_types as T
from pydaz import daz_schema as S
from pydaz.daz_state import _strip_trailing_commas

# --- synthetic DAZ documents ------------------------------------------------


def _quad_figure() -> dict:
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
                "default_uv_set": "/data/Test/UV.dsf#uv",
            }
        ],
        "node_library": [
            {"id": "figure", "name": "Figure", "type": "figure"},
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
                "rotation_order": "YZX",
            },
            {"id": "spine", "name": "spine", "type": "bone", "parent": "#hip"},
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
        "uv_set_library": [
            {
                "id": "uv",
                "name": "TestUV",
                "uvs": {"values": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                "polygon_vertex_indices": [[0, 0, 0], [0, 1, 1], [0, 2, 2], [0, 3, 3]],
            }
        ],
    }


def _quad_uvset() -> dict:
    return {
        "file_version": "0.6.0.0",
        "asset_info": {"id": "/data/Test/UV.dsf", "type": "uv_set"},
        "uv_set_library": [
            {
                "id": "uv",
                "name": "TestUV",
                "uvs": {"values": [[0, 0], [1, 0], [1, 1], [0, 1]]},
                "polygon_vertex_indices": [[0, 0, 0], [0, 1, 1], [0, 2, 2], [0, 3, 3]],
            }
        ],
    }


def _morph() -> dict:
    return {
        "file_version": "0.6.0.0",
        "asset_info": {"id": "/data/Test/Morph.dsf", "type": "morph"},
        "modifier_library": [
            {
                "id": "morph",
                "name": "Mouth Wrinkles",
                "parent": "/data/Test/Figure.dsf#geometry",
                "channel": {"id": "morph", "type": "float", "value": 0.0},
                "morph": {
                    "vertex_count": 4,
                    "deltas": {"values": [[0, 0.1, 0.0, 0.0], [1, 0.0, 0.1, 0.0]]},
                },
            }
        ],
        "scene": {
            "modifiers": [
                {
                    "id": "s1",
                    "name": "SceneMorph",
                    "parent": "#morph",
                    "morph": {"vertex_count": 4, "deltas": {"values": [[0, 0.0, 0.0, 0.1]]}},
                }
            ]
        },
    }


def _scene() -> dict:
    return {
        "file_version": "0.6.0.0",
        "asset_info": {"id": "/data/Test/Scene.duf", "type": "scene"},
        "scene": {
            "nodes": [
                {"id": "root", "name": "Root", "type": "scene"},
                {
                    "id": "fig",
                    "name": "Figure",
                    "parent": "#root",
                    "url": "/data/Test/Figure.dsf",
                    "geometries": [{"url": "#geometry"}],
                },
            ],
            "materials": [
                {
                    "id": "Skin-1",
                    "url": "#Skin",
                    "geometry": "#geometry",
                    "groups": ["Skin"],
                    "diffuse": {"channel": {"id": "diffuse", "type": "float", "value": [0.8, 0.6, 0.5, 1.0]}},
                }
            ],
            "modifiers": [
                {
                    "id": "m1",
                    "name": "Morph",
                    "parent": "#fig",
                    "morph": {"vertex_count": 4, "deltas": {"values": [[0, 0.1, 0.0, 0.0]]}},
                }
            ],
        },
    }


# --- tests ------------------------------------------------------------------


def test_parse_url() -> None:
    u = S.parse_url("hip:/data/Daz%203D/Foo.dsf#hip?translation/x/value")
    assert u.asset_path == "/data/Daz 3D/Foo.dsf"
    assert u.fragment == "hip"
    assert u.field_path == "translation/x/value"
    assert u.asset_id == "hip"

    u = S.parse_url("#Torso")
    assert u.is_local and u.fragment == "Torso"

    u = S.parse_url("/data/DAZ%203D/Foo.dsf#geometry")
    assert u.asset_id == "" and u.fragment == "geometry"

    u = S.parse_url("")
    assert u.is_local and u.fragment == ""

    u = S.parse_url("name://@selection/hip:?rotation/y/value")
    assert u.field_path == "rotation/y/value"


def test_fan_triangles() -> None:
    assert T.fan_triangles([0, 1, 2]) == [[0, 1, 2]]
    assert T.fan_triangles([0, 1, 2, 3]) == [[0, 1, 2], [0, 2, 3]]
    assert T.fan_triangles([0, 1, 2, 3, 4]) == [[0, 1, 2], [0, 2, 3], [0, 3, 4]]
    assert T.fan_triangles([0, 1]) == []


def test_strip_trailing_commas() -> None:
    assert json.loads(_strip_trailing_commas('{"a": 1,}')) == {"a": 1}
    assert json.loads(_strip_trailing_commas('{"a": [1, 2,], "b": {}}')) == {"a": [1, 2], "b": {}}
    assert json.loads(_strip_trailing_commas('{"a": "x,]"}')) == {"a": "x,]"}
    assert _strip_trailing_commas('{"a": 1}') == '{"a": 1}'


def test_parse_figure() -> None:
    f = S.parse_daz(_quad_figure())
    g = f.geometry
    assert g is not None
    assert g.vertex_count == 4
    assert g.face_count == 1
    assert g.faces == [(0, 0, (0, 1, 2, 3))]
    assert g.triangles() == [(0, 1, 2), (0, 2, 3)]
    assert g.material_groups == ["Skin"]
    assert g.default_uv_set.fragment == "uv"

    assert len(f.nodes) == 3
    bones = f.bones
    assert len(bones) == 2
    hip = next(b for b in bones if b.name == "hip")
    assert hip.parent == "figure"
    assert tuple(round(c, 6) for c in hip.transform.location) == (0.0, 100.0, 0.0)
    assert hip.transform.rotation_order == "YZX"

    skin = f.skin
    assert skin is not None
    assert len(skin.joints) == 2
    by_name = skin.joints_by_bone_name()
    assert len(by_name["hip"].weights) == 4
    vid, w = by_name["hip"].weights[0]
    assert 0 <= vid < g.vertex_count and 0.0 <= w <= 1.0

    uv = f.uv_set
    assert uv is not None
    assert uv.uv_count == 4
    assert len(uv.polygon_vertex_indices) == 4


def test_parse_uvset() -> None:
    u = S.parse_daz(_quad_uvset())
    uv = u.uv_set
    assert uv is not None
    assert uv.name == "TestUV"
    assert uv.uv_count == 4
    face_idx, vert_idx, ui = uv.polygon_vertex_indices[0]
    assert ui < uv.uv_count and vert_idx < 4
    assert max(x[2] for x in uv.polygon_vertex_indices) < uv.uv_count


def test_parse_morph() -> None:
    m = S.parse_daz(_morph())
    mods = m.morph_modifiers()
    assert len(mods) >= 1
    mod = mods[0]
    assert mod.morph is not None
    assert len(mod.morph.deltas) == 2
    vid, dx, dy, dz = mod.morph.deltas[0]
    assert isinstance(vid, int) and isinstance(dx, float)
    assert mod.channel is not None and mod.channel.type == "float"
    assert m.scene is not None and len(m.scene.modifiers) >= 1


def test_parse_scene() -> None:
    s = S.parse_daz(_scene())
    assert s.scene is not None
    nodes = s.scene.nodes
    assert len(nodes) == 2
    fig = next(n for n in nodes if n.is_figure_instance)
    assert fig.url.asset_path == "/data/Test/Figure.dsf"
    assert fig.geometry_urls[0].fragment == "geometry"

    mats = s.scene.materials
    assert len(mats) == 1
    assert mats[0].base_name == "Skin"
    assert mats[0].groups == ["Skin"]
    assert s.scene.materials_for_geometry("geometry") == mats
    assert s.scene.materials_for_geometry("other") == []


def test_from_dict_helpers() -> None:
    m = T.Morph.from_dict({"vertex_count": 4, "deltas": {"values": [[0, 0.1, 0.2, 0.3]]}})
    assert m.vertex_count == 4
    assert m.deltas == [(0, 0.1, 0.2, 0.3)]

    g = T.Graft.from_dict({"vertex_pairs": {"values": [[0, 1]]}, "hidden_polys": {"values": [3]}})
    assert g.vertex_pairs == [(0, 1)]
    assert g.hidden_polys == [3]

    c = T.Channel.from_dict({"id": "diffuse", "type": "float", "value": [0.5, 0.5, 0.5]})
    assert c.effective_value == [0.5, 0.5, 0.5]
    assert c.id == "diffuse"


def test_material_helpers() -> None:
    mat = T.Material(
        id="Skin-1",
        url=T.DazUrl(fragment="Skin"),
        geometry=T.DazUrl(fragment="geometry"),
        groups=["Skin"],
        diffuse=T.Channel(id="diffuse", type="float", value=[0.8, 0.6, 0.5, 1.0]),
        channels=[T.MaterialChannel(channel=T.Channel(id="diffuse", type="float", image_file="Tex%20A.png"))],
    )
    assert mat.base_name == "Skin"
    assert mat.channel("diffuse") is not None
    assert mat.texture("diffuse") == "Tex A.png"
    assert mat.texture("missing") == ""

    scene = T.Scene(materials=[mat])
    assert scene.materials_for_geometry("geometry") == [mat]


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
