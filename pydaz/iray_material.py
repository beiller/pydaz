"""Small Iray-Uber material model for glTF export."""

from __future__ import annotations

from pydaz import data_types as T
from pydaz.data_types import IrayMaterial


def _mapped(ch: T.Channel | None) -> bool:
    """True when the channel carries a real texture; a leftover '#id' is an unresolved
    image_library reference, not a file."""
    if ch is None:
        return False
    return any(bool(v) and not v.startswith("#") for v in (ch.image_file, ch.image))


def _texture(mat: T.Material, *ids: str) -> tuple[str, str]:
    for cid in ids:
        path = mat.texture(cid)
        if path and not path.startswith("#"):
            return path, cid
    return "", ""


def _is_srgb_map(mat: T.Material, cid: str) -> bool:
    """DAZ tags each texture's colour space in image_library: map_gamma 0 = sRGB colour,
    1 = linear data (opacity, normal, roughness). Unknown defaults to linear."""
    ch = mat.channel(cid)
    return ch is not None and ch.map_gamma == 0


def _scalar(mat: T.Material, *ids: str) -> float | None:
    for cid in ids:
        ch = mat.channel(cid)
        if ch is None or _mapped(ch):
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
        if ch is None or _mapped(ch):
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


# Iray Uber stacks specular as independent additive layers, each gated by its own
# weight and optionally mapped. A layer map is either a roughness map (used as-is)
# or a gloss/strength map (white = shiny), which the writer inverts into roughness.
SPEC_LAYERS = (
    (
        ("Dual Lobe Specular Weight",),
        ("Specular Lobe 1 Roughness", "Specular Lobe 2 Roughness"),
        ("Dual Lobe Specular Reflectivity",),
    ),
    (("Glossy Layered Weight",), ("Glossy Roughness",), ("Glossy Reflectivity",)),
    (("Top Coat Weight",), ("Top Coat Roughness",), ()),
)


def _specular_roughness(mat: T.Material) -> tuple[float | None, str, bool, float]:
    """Mean roughness of the switched-on specular layers, plus the map driving it and
    that map's channel multiplier (Iray scales a roughness map by its channel value)."""
    if not any(mat.channel(cid) is not None for weights, _, _ in SPEC_LAYERS for cid in weights):
        # no layer stack to read weights from (not an Uber material): plain value
        plain = _scalar_raw(mat, "Glossy Roughness", "Roughness", "roughness")
        return (None if plain is None else min(max(plain, 0.0), 1.0), "", False, 1.0)
    weight_sum = rough_sum = 0.0
    rough_map = ""
    rough_map_factor = 1.0
    gloss_map = ""
    for weights, roughs, strengths in SPEC_LAYERS:
        weight = _scalar_raw(mat, *weights)
        layer_rough_map, _ = _texture(mat, *roughs)
        strength_map, _ = _texture(mat, *strengths)
        weight_map, _ = _texture(mat, *weights)
        mapped = bool(layer_rough_map or strength_map or weight_map)
        rough = _scalar_raw(mat, *roughs)
        strength = _scalar_raw(mat, *strengths)
        if rough is None and strength is not None:
            rough = 1.0 - min(max(strength, 0.0), 1.0)
        # a mapped weight varies per pixel; half-on is the only honest scalar for it
        w = 0.5 if weight is None else min(max(weight, 0.0), 1.0)
        if rough is None or (w <= 0.0 and not mapped):
            continue
        w = max(w, 0.5) if mapped else w
        weight_sum += w
        rough_sum += w * min(max(rough, 0.0), 1.0)
        if layer_rough_map and not rough_map:
            rough_map = layer_rough_map
            mult = _scalar_raw(mat, *roughs)
            rough_map_factor = 1.0 if mult is None or mult <= 0.0 else min(mult, 1.0)
        if (strength_map or weight_map) and not gloss_map:
            gloss_map = strength_map or weight_map
    if weight_sum <= 0.0:
        return None, "", False, 1.0
    roughness = min(max(rough_sum / weight_sum, 0.05), 1.0)
    if rough_map:
        return roughness, rough_map, False, rough_map_factor
    return roughness, gloss_map, True, 1.0


def iray_material(mat: T.Material | None) -> IrayMaterial:
    if mat is None:
        return IrayMaterial()

    base_color, _ = _texture(mat, "diffuse", "baseColor", "Base Color")
    alpha, alpha_cid = _texture(mat, "Cutout Opacity", "Opacity", "opacity", "alpha")
    normal, _ = _texture(mat, "Normal Map", "normal", "Normal")
    bump, _ = _texture(mat, "Bump Strength", "Bump Map", "Bump Height", "Height Map", "bump")
    normal_strength = _scalar_raw(mat, "Normal Map", "Normal Bump Strength")
    bump_strength = _scalar_raw(mat, "Bump Strength", "Bump Height", "Bump Map")

    cutout = _scalar_raw(mat, "Cutout Opacity", "Opacity", "opacity", "alpha")
    alpha_gain = 1.0
    if cutout is not None and cutout < 1.0:
        # Iray scales the opacity map by the channel value, so both can apply at once
        alpha_factor = min(max(cutout, 0.0), 1.0)
        alpha_mode = "BLEND"
    else:
        alpha_factor = None
        alpha_mode = "BLEND" if alpha else "OPAQUE"
        if cutout is not None and cutout > 1.0 and alpha:
            # an opacity amplifier (DAZ hair cards commonly use 2-3x): a glTF factor cannot
            # exceed 1, so the gain has to be baked into the stored alpha instead
            alpha_gain = float(cutout)

    # Iray multiplies the diffuse tint by the diffuse map, so the tint applies
    # whether or not a map is present
    rgb = _vector_raw(mat, "diffuse")
    base_factor = [*rgb, 1.0] if rgb is not None else None

    metallic = _scalar(mat, "Metallic Weight", "Metallic", "metallic")
    metallic_map, _ = _texture(mat, "Metallic Weight", "Metallic", "metallic")
    diffuse_weight = _scalar(mat, "Diffuse Weight")
    roughness, rough_map, rough_map_is_gloss, rough_map_factor = _specular_roughness(mat)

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
        alpha_gain=alpha_gain,
        alpha_srgb=_is_srgb_map(mat, alpha_cid) if alpha else False,
        normal=normal,
        bump_map=bump,
        normal_strength=1.0 if normal_strength is None else normal_strength,
        bump_strength=1.0 if bump_strength is None else bump_strength,
        metallic_factor=metallic,
        roughness_factor=roughness,
        roughness_map=rough_map,
        roughness_map_is_gloss=rough_map_is_gloss,
        roughness_map_factor=rough_map_factor,
        metallic_map=metallic_map,
        diffuse_weight=diffuse_weight,
        transmission_factor=transmission_factor,
        transmission_color=transmission_color,
        ior=ior,
        thickness=thickness,
        ss_base_color=ss_base_color,
    )
