"""Small Iray-Uber material model for glTF export."""

from __future__ import annotations

from pydaz import data_types as T
from pydaz.data_types import IrayMaterial


def _texture(mat: T.Material, *ids: str) -> tuple[str, str]:
    for cid in ids:
        path = mat.texture(cid)
        if path:
            return path, cid
    return "", ""


def _scalar(mat: T.Material, *ids: str) -> float | None:
    for cid in ids:
        ch = mat.channel(cid)
        if ch is None or ch.image_file or ch.image:
            continue
        val = ch.effective_value
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _scalar_raw(mat: T.Material, *ids: str) -> float | None:
    """Scalar value even when a texture is attached (a global approximation
    of a textured layer; the renderer takes scalar factors only)."""
    for cid in ids:
        ch = mat.channel(cid)
        if ch is None:
            continue
        val = ch.effective_value
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _vector(mat: T.Material, *ids: str) -> list[float] | None:
    for cid in ids:
        ch = mat.channel(cid)
        if ch is None or ch.image_file or ch.image:
            continue
        val = ch.effective_value
        if isinstance(val, list):
            rgb = [float(x) for x in val[:3]]
            while len(rgb) < 3:
                rgb.append(1.0)
            return rgb
    return None


def _vector_raw(mat: T.Material, *ids: str) -> list[float] | None:
    """Color channel value even when a texture is attached (the map is not
    embedded; the value is the exported setting)."""
    for cid in ids:
        ch = mat.channel(cid)
        if ch is None:
            continue
        val = ch.effective_value
        if isinstance(val, list) and val:
            rgb = [float(x) for x in val[:3]]
            while len(rgb) < 3:
                rgb.append(1.0)
            return rgb
    return None


def iray_material(mat: T.Material | None) -> IrayMaterial:
    if mat is None:
        return IrayMaterial()

    base_color, _ = _texture(mat, "diffuse", "baseColor", "Base Color")
    alpha, _ = _texture(mat, "Cutout Opacity", "Opacity", "opacity", "alpha")
    normal, _ = _texture(mat, "Normal Map", "normal", "Normal")

    cutout = _scalar(mat, "Cutout Opacity", "Opacity", "opacity", "alpha")
    if cutout is not None:
        alpha_factor = min(max(cutout, 0.0), 1.0)
        alpha_mode = "OPAQUE" if alpha_factor >= 1.0 else "BLEND"
    else:
        alpha_factor = None
        alpha_mode = "BLEND" if alpha else "OPAQUE"

    base_factor = None
    if not base_color:
        rgb = _vector(mat, "diffuse")
        if rgb is not None:
            base_factor = [*rgb, 1.0]

    metallic = _scalar(mat, "Metallic Weight", "Metallic", "metallic")
    diffuse_weight = _scalar(mat, "Diffuse Weight")
    roughness = _scalar(mat, "Glossy Roughness", "Roughness", "roughness")
    if roughness is None:
        glossy = _scalar(mat, "Glossiness", "Glossy", "glossy")
        if glossy is not None:
            roughness = 1.0 - glossy
    if roughness is not None:
        roughness = min(max(roughness, 0.0), 1.0)

    refraction_weight = _scalar_raw(mat, "Refraction Weight")
    refraction_index = _scalar(mat, "Refraction Index")
    transmitted_distance = _scalar(mat, "Transmitted Measurement Distance")
    thin_walled = _scalar(mat, "Thin Walled")
    transmission_color = _vector(mat, "Refraction Color")

    # Iray layered shading: each effect is a layer scaled by its weight
    # (0 = off, 0..1 continuous); layers add non-energy-conservatively.
    # One SSS lobe per material: the SSS section when its mode is on,
    # else the translucency lobe. Export = weight x color, clamped to 1.
    ss_mode = _scalar(mat, "SSS Mode")
    if ss_mode is not None and ss_mode > 0.0:
        ss_weight = _scalar(mat, "SSS Amount")
        ss_base_color = _vector_raw(mat, "SSS Color")
    else:
        ss_weight = _scalar(mat, "Translucency Weight", "Subsurface Weight")
        ss_base_color = _vector_raw(mat, "Translucency Color", "Subsurface Color")
    if ss_base_color is None or ss_weight is None or ss_weight <= 0.0:
        ss_base_color = None
    else:
        global_ss_scale = 0.5 # turn down the effect globally
        ss_base_color = [min(ss_weight * c * global_ss_scale, 1.0) for c in ss_base_color]
        if max(ss_base_color) <= 0.0:
            ss_base_color = None

    # Transmission models light passing through a solid volume; a cutout
    # (masked/blended) surface cannot refract, so it disables transmission.
    transmission_factor = None
    ior = None
    thickness = None
    if refraction_weight is not None and refraction_weight > 0.0 and alpha_mode == "OPAQUE":
        transmission_factor = min(max(refraction_weight, 0.0), 1.0)
        ior = refraction_index if refraction_index is not None else 1.0
        thickness = 0.0 if thin_walled else (transmitted_distance if transmitted_distance is not None else 0.0)
        if diffuse_weight is not None and diffuse_weight <= 0.0 and not base_color:
            tc = transmission_color or [1.0, 1.0, 1.0]
            base_factor = [tc[0], tc[1], tc[2], 1.0]

    return IrayMaterial(
        base_color=base_color,
        base_color_factor=base_factor,
        alpha=alpha,
        alpha_mode=alpha_mode,
        alpha_factor=alpha_factor,
        normal=normal,
        metallic_factor=metallic,
        roughness_factor=roughness,
        diffuse_weight=diffuse_weight,
        transmission_factor=transmission_factor,
        transmission_color=transmission_color,
        ior=ior,
        thickness=thickness,
        ss_base_color=ss_base_color,
    )
