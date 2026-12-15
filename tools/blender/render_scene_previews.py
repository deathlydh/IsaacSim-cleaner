"""Headless Blender 5.0 OpenUSD Scene Preview Renderer for CleanBot S1.

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" --background --python tools/blender/render_scene_previews.py

Imports the ACTUAL generated OpenUSD stages (`scenes/street_plaza.usda` and
`scenes/campus_hall.usda`) via `bpy.ops.wm.usd_import(...)`, validates & resolves
all PBR textures from `assets/textures/`, applies physically balanced Cycles
architectural lighting with AgX color management and OpenImageDenoise, and
outputs two high-resolution 3-panel architectural overview sheets (2000 x 1250):
  - `reports/scene_preview/street_plaza_overview.png`
  - `reports/scene_preview/campus_hall_overview.png`
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Iterable

import bpy
from mathutils import Euler, Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENES_DIR = ROOT / "scenes"
TEX_DIR = ROOT / "assets" / "textures"
MESH_TEX_DIR = ROOT / "assets" / "meshes" / "textures"
PREVIEW_DIR = ROOT / "reports" / "scene_preview"


# ---------------------------------------------------------------------------
# Crisp 5x7 bitmap font for self-contained multi-panel sheet headers & badges
# ---------------------------------------------------------------------------
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "00000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
}


def _draw_text_rgb(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    scale: int = 2,
) -> None:
    h, w, _ = img.shape
    cx = int(x)
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_i, row in enumerate(glyph):
            for col_i, bit in enumerate(row):
                if bit == "1":
                    y0 = y + row_i * scale
                    x0 = cx + col_i * scale
                    if 0 <= y0 < h - scale and 0 <= x0 < w - scale:
                        img[y0 : y0 + scale, x0 : x0 + scale] = color
        cx += 6 * scale


def _load_png_rgb(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    bpy.data.images.remove(img)
    return np.clip(px[::-1, :, :3] * 255.0, 0, 255).astype(np.uint8)


def _save_png_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = rgb.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb[::-1, :, :].astype(np.float32) / 255.0
    img = bpy.data.images.new("ScenePreviewSheet", width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


# ---------------------------------------------------------------------------
# USD Import, Texture Resolution & Cycles Material Polishing
# ---------------------------------------------------------------------------
def _import_usda_stage(usda_path: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    abs_path = str(usda_path.resolve())
    bpy.ops.wm.usd_import(
        filepath=abs_path,
        read_mesh_uvs=True,
        import_materials=True,
        import_usd_preview=True,
        set_material_blend=True,
        import_lights=True,
        import_cameras=False,
    )


def _make_architectural_glass_shader(
    nt: bpy.types.NodeTree,
    tint_rgb: tuple[float, float, float],
    reflect_scale: float = 0.50,
    roughness: float = 0.04,
) -> None:
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
    fresnel = nt.nodes.new("ShaderNodeLayerWeight")
    math_mul = nt.nodes.new("ShaderNodeMath")
    light_path = nt.nodes.new("ShaderNodeLightPath")
    mix_shadow = nt.nodes.new("ShaderNodeMixShader")

    transp.inputs["Color"].default_value = (*tint_rgb, 1.0)
    glossy.inputs["Color"].default_value = (0.86, 0.92, 0.98, 1.0)
    glossy.inputs["Roughness"].default_value = float(roughness)
    fresnel.inputs["Blend"].default_value = 0.24
    math_mul.operation = "MULTIPLY"
    math_mul.inputs[1].default_value = float(reflect_scale)

    nt.links.new(fresnel.outputs["Facing"], math_mul.inputs[0])
    nt.links.new(math_mul.outputs["Value"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(light_path.outputs["Is Shadow Ray"], mix_shadow.inputs["Fac"])
    nt.links.new(mix_sh.outputs["Shader"], mix_shadow.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_shadow.inputs[2])
    nt.links.new(mix_shadow.outputs["Shader"], out.inputs["Surface"])


def _ensure_all_textures_resolved() -> dict[str, int]:
    """Verify every imported image texture resolves cleanly from assets/textures/ with zero missing pink maps."""
    resolved = 0
    rebound = 0
    missing = 0

    for img in list(bpy.data.images):
        if img.size[0] > 0 and img.size[1] > 0:
            resolved += 1
            continue
        fname = Path(img.filepath or img.name).name
        candidates = [TEX_DIR / fname, MESH_TEX_DIR / fname]
        found = next((c for c in candidates if c.is_file()), None)
        if found is not None:
            img.filepath = str(found.resolve())
            img.reload()
            if img.size[0] > 0:
                rebound += 1
                continue
        missing += 1
        print(f"[WARN] Unresolved image texture: {img.name} ({img.filepath})")

    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        mlow = mat.name.lower()

        for node in nt.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                iname = node.image.name.lower()
                if any(k in iname for k in ("normal", "roughness", "metallic")):
                    try:
                        node.image.colorspace_settings.name = "Non-Color"
                    except Exception:
                        pass

        # Architectural transparent glass with realistic Fresnel reflection
        if "curtain_glass" in mlow:
            _make_architectural_glass_shader(nt, tint_rgb=(0.88, 0.94, 0.98), reflect_scale=0.46, roughness=0.03)
            continue
        if "window_glass" in mlow:
            # Semi-transparent reflective exterior glazing so warm robotics lab interiors shine through!
            _make_architectural_glass_shader(nt, tint_rgb=(0.68, 0.78, 0.88), reflect_scale=0.58, roughness=0.05)
            continue

        # Enhance glossy specular sheen on water puddles and ice patches
        if "wet_puddle" in mlow:
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 1.0
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.025
            if "IOR" in bsdf.inputs:
                bsdf.inputs["IOR"].default_value = 1.333
        elif "ice_patch" in mlow:
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.95
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.04
        elif "lamp_glow" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 6.5
        elif "warm_pendant_glow" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 4.5
        elif "warm_lab_interior" in mlow or "outdoor_win_glow" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 2.15
        elif "cool_lab_interior" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 1.05
        elif "ceiling_diffuser" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 2.8
        elif "pos_screen" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 1.6
        elif "mat_ledwhite" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 5.5
        elif "sign" in mlow:
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 0.55 if "campus_building" not in mlow else 0.25

    return {"resolved": resolved, "rebound": rebound, "missing": missing}


def _configure_cycles_renderer(samples: int = 40, exposure: float = -0.15) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.022
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.sample_clamp_indirect = 8.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_percentage = 100

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = float(exposure)


def _clear_imported_lights() -> None:
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)


def _add_sun(
    name: str,
    rot_deg: tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float],
    angle_deg: float = 1.5,
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="SUN")
    ld.energy = float(energy)
    ld.color = color
    ld.angle = math.radians(float(angle_deg))
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return lo


def _add_point(
    name: str,
    loc: tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float],
    radius: float = 0.20,
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="POINT")
    ld.energy = float(energy)
    ld.color = color
    ld.shadow_soft_size = float(radius)
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    return lo


def _add_area(
    name: str,
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    size_x: float,
    size_y: float,
    color: tuple[float, float, float],
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="AREA")
    ld.shape = "RECTANGLE"
    ld.size = float(size_x)
    ld.size_y = float(size_y)
    ld.energy = float(energy)
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lo


def _setup_world_gradient(
    name: str,
    horizon_rgb: tuple[float, float, float],
    zenith_rgb: tuple[float, float, float],
    strength: float,
) -> None:
    world = bpy.data.worlds.new(name)
    bpy.context.scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*horizon_rgb, 1.0)
    ramp.color_ramp.elements[1].position = 0.55
    ramp.color_ramp.elements[1].color = (*zenith_rgb, 1.0)
    bg.inputs["Strength"].default_value = float(strength)

    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _setup_street_plaza_lighting() -> None:
    """Crisp late-afternoon golden-hour winter daylight + warm glowing street lamps & heated dock IR glow."""
    _clear_imported_lights()
    _setup_world_gradient(
        "WinterPlazaSky",
        horizon_rgb=(0.78, 0.85, 0.96),
        zenith_rgb=(0.20, 0.38, 0.70),
        strength=0.82,
    )
    # Crisp low-angle winter afternoon sun from SW casting warm-gold facade light & cool-blue snow shadows
    _add_sun("WinterKeySun", rot_deg=(60.0, 12.0, -32.0), energy=3.8, color=(1.0, 0.92, 0.80), angle_deg=1.3)
    # Soft cool winter sky bounce fill from opposite quadrant
    _add_sun("WinterSkyRim", rot_deg=(44.0, -16.0, 148.0), energy=0.42, color=(0.68, 0.83, 1.0), angle_deg=16.0)

    # Warm amber street lamp light pools along the pedestrian alley (y=3.8 -> diffuser at y=2.98, z=4.22)
    for idx, lx in enumerate((-11.0, 0.0, 11.0), start=1):
        _add_point(f"CyclesLampGlow_{idx}", (lx, 2.98, 4.18), energy=720.0, color=(1.0, 0.74, 0.36), radius=0.20)

    # Warm orange-red infrared de-icing heater light inside DOCK_WINTER (-17.2, -10.8)
    _add_area(
        "CyclesDockIR",
        (-17.10, -10.8, 1.72),
        (-17.10, -10.8, 0.0),
        energy=160.0,
        size_x=0.95,
        size_y=0.35,
        color=(1.0, 0.34, 0.12),
    )

    # Illuminated Robotics Lab entrance portico downlight
    _add_area(
        "CyclesLabPorchLight",
        (-1.2, 13.5, 3.36),
        (-1.2, 12.4, 0.0),
        energy=260.0,
        size_x=4.6,
        size_y=1.2,
        color=(1.0, 0.88, 0.68),
    )


def _setup_campus_hall_lighting() -> None:
    """Bright architectural indoor campus atrium lighting + winter sunlight streaming through panoramic glazing."""
    _clear_imported_lights()
    _setup_world_gradient(
        "CampusWinterOutsideSky",
        horizon_rgb=(0.80, 0.88, 0.98),
        zenith_rgb=(0.30, 0.52, 0.82),
        strength=0.95,
    )
    # Crisp winter sunlight streaming diagonally across the atrium through North & East panoramic glazing
    _add_sun("AtriumWindowSun", rot_deg=(54.0, 16.0, 132.0), energy=2.9, color=(1.0, 0.95, 0.88), angle_deg=2.0)

    # 12 physically calibrated recessed ceiling architectural LED troffers
    fixture_coords = [(fx, fy) for fx in (-11.0, -3.5, 4.0, 11.0) for fy in (-7.0, 0.0, 7.0)]
    for i, (fx, fy) in enumerate(fixture_coords):
        _add_area(
            f"CyclesAtriumTroffer_{i}",
            (fx, fy, 6.22),
            (fx, fy, 0.0),
            energy=195.0,
            size_x=2.3,
            size_y=0.55,
            color=(0.98, 0.98, 1.0),
        )

    # Warm inviting pendant pools inside the CAMPUS COFFEE kiosk counter (12.6, -4.0)
    for pi, py_p in enumerate((-4.95, -4.0, -3.05)):
        _add_point(f"CyclesKioskPendant_{pi}", (12.24, py_p, 2.08), energy=85.0, color=(1.0, 0.78, 0.46), radius=0.12)

    # Soft violet-white dock status illumination at DOCK_CAMPUS (-13.8, -9.6)
    _add_area(
        "CyclesCampusDockLight",
        (-13.6, -9.6, 1.72),
        (-13.6, -9.6, 0.0),
        energy=85.0,
        size_x=0.9,
        size_y=0.4,
        color=(0.86, 0.78, 1.0),
    )


def _create_camera(name: str = "PreviewCam") -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 350.0
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def _aim_perspective(
    cam_obj: bpy.types.Object,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    lens_mm: float = 28.0,
) -> None:
    cam_obj.data.type = "PERSP"
    cam_obj.data.lens = float(lens_mm)
    cam_obj.location = Vector(eye)
    direction = Vector(target) - Vector(eye)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _aim_topdown_ortho(
    cam_obj: bpy.types.Object,
    center_xy: tuple[float, float],
    ortho_scale: float,
    z_height: float = 42.0,
) -> None:
    cam_obj.data.type = "ORTHO"
    cam_obj.data.ortho_scale = float(ortho_scale)
    cam_obj.location = Vector((center_xy[0], center_xy[1], z_height))
    cam_obj.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")


def _pose_robot_in_blender(x: float, y: float, yaw_deg: float) -> None:
    """Move imported /World/Robot inside Blender ONLY for hero preview shots (never alters .usda)."""
    robot = bpy.data.objects.get("Robot")
    if robot is None:
        print("[WARN] Robot object not found in imported stage")
        return
    robot.location = Vector((float(x), float(y), 0.0))
    robot.rotation_mode = "XYZ"
    robot.rotation_euler = Euler((0.0, 0.0, math.radians(float(yaw_deg))), "XYZ")
    bpy.context.view_layer.update()


def _set_objects_hidden_by_prefix(prefixes: Iterable[str], hidden: bool) -> list[str]:
    matched: list[str] = []
    pref_tuple = tuple(prefixes)
    for obj in bpy.data.objects:
        if obj.name.startswith(pref_tuple):
            obj.hide_render = hidden
            obj.hide_viewport = hidden
            matched.append(obj.name)
    return matched


def _render_panel(
    cam_obj: bpy.types.Object,
    width: int,
    height: int,
    tmp_path: Path,
    label: str,
    accent_rgb: tuple[int, int, int],
) -> np.ndarray:
    scene = bpy.context.scene
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.filepath = str(tmp_path)
    bpy.ops.render.render(write_still=True)
    panel = _load_png_rgb(tmp_path)
    try:
        tmp_path.unlink()
    except OSError:
        pass

    bar_h = 34
    panel[0:bar_h, :, :] = (
        panel[0:bar_h, :, :].astype(np.float32) * 0.22 + np.array([15, 20, 30], dtype=np.float32) * 0.78
    ).astype(np.uint8)
    panel[bar_h : bar_h + 2, :, :] = accent_rgb
    panel[0:bar_h, 0:6, :] = accent_rgb
    _draw_text_rgb(panel, 16, 10, label, (242, 247, 255), scale=2)
    return panel


def _compose_3panel_sheet(
    hero_panel: np.ndarray,
    plan_panel: np.ndarray,
    closeup_panel: np.ndarray,
    *,
    title: str,
    subtitle: str,
    accent_rgb: tuple[int, int, int],
    out_path: Path,
) -> None:
    """Compose a crisp 2000 x 1250 3-panel architectural overview sheet."""
    sheet_w, sheet_h = 2000, 1250
    banner_h = 54
    gap = 4

    canvas = np.full((sheet_h, sheet_w, 3), (12, 16, 24), dtype=np.uint8)
    canvas[0:banner_h, :, :] = (16, 22, 34)
    canvas[0:banner_h, 0:8, :] = accent_rgb
    canvas[banner_h - 2 : banner_h, :, :] = accent_rgb

    _draw_text_rgb(canvas, 22, 11, title, (244, 248, 255), scale=2)
    _draw_text_rgb(canvas, 22, 32, subtitle, accent_rgb, scale=2)

    hh, hw, _ = hero_panel.shape
    canvas[banner_h + 2 : banner_h + 2 + hh, 2 : 2 + hw] = hero_panel

    ph, pw, _ = plan_panel.shape
    rx0 = 2 + hw + gap
    canvas[banner_h + 2 : banner_h + 2 + ph, rx0 : rx0 + pw] = plan_panel

    ch, cw, _ = closeup_panel.shape
    cy0 = banner_h + 2 + ph + gap
    canvas[cy0 : cy0 + ch, rx0 : rx0 + cw] = closeup_panel

    _save_png_rgb(out_path, canvas)
    print(f"Saved overview sheet: {out_path} ({sheet_w}x{sheet_h}, {out_path.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Site Render Workflows
# ---------------------------------------------------------------------------
def render_street_plaza_overview(samples: int = 40) -> Path:
    usda = SCENES_DIR / "street_plaza.usda"
    _import_usda_stage(usda)
    tex_stats = _ensure_all_textures_resolved()
    print(f"[street_plaza] textures: {tex_stats}")

    _configure_cycles_renderer(samples=samples, exposure=-0.22)
    _setup_street_plaza_lighting()
    cam = _create_camera("StreetPlazaCam")

    # Pose CleanBot S1 in active winter snow-clearing 3/4 stance on central plaza (in Blender only!)
    # Clear of bench_s1 (2.0, -9.0) & snow_03 (-1.5, -6.0), facing SE so Panel 3 sees full 3/4 scoop + E-STOP + Lab portico!
    _pose_robot_in_blender(x=1.05, y=-6.65, yaw_deg=-24.0)

    accent = (56, 189, 248)  # Winter sky cyan
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    # Panel 1: Large Hero 3/4 Isometric filling frame with 40x28 m plaza, detailed Robotics Lab facade, DOCK_WINTER & CleanBot S1
    _aim_perspective(cam, eye=(-24.4, -23.4, 15.0), target=(0.2, 1.4, 1.4), lens_mm=28.0)
    p1 = _render_panel(
        cam,
        1216,
        1192,
        PREVIEW_DIR / "_tmp_sp_hero.png",
        "1. HERO 3/4 ISOMETRIC | 40X28 M WINTER CAMPUS PLAZA & ROBOTICS LAB",
        accent,
    )

    # Panel 2: Top-Down Architectural Plan View (full 40x28 m layout + brick building + snow dump banks)
    _aim_topdown_ortho(cam, center_xy=(0.0, 1.0), ortho_scale=48.5, z_height=46.0)
    p2 = _render_panel(
        cam,
        776,
        594,
        PREVIEW_DIR / "_tmp_sp_plan.png",
        "2. ARCHITECTURAL PLAN VIEW (40X28 M)",
        accent,
    )

    # Panel 3: Close-up Hero Shot (CleanBot S1 3/4 angle + snow-dusted bench + snowdrifts + winter spruce + street lamp + Lab portico!)
    _aim_perspective(cam, eye=(3.35, -10.85, 1.50), target=(-0.15, -4.60, 0.92), lens_mm=28.0)
    p3 = _render_panel(
        cam,
        776,
        594,
        PREVIEW_DIR / "_tmp_sp_closeup.png",
        "3. CLEANBOT S1 HERO | SNOW PLOW + AUGER (1.42X0.92X1.04 M)",
        accent,
    )

    out_path = PREVIEW_DIR / "street_plaza_overview.png"
    _compose_3panel_sheet(
        p1,
        p2,
        p3,
        title="CLEANBOT S1 | STREET_PLAZA.USDA (PRIORITY #1 - OUTDOOR WINTER SNOW CLEARING)",
        subtitle="40X28 M CAMPUS PLAZA | SNOW PLOW + ROTARY AUGER (0.92 M) | DOCK_WINTER | DUMP_SOUTH & DUMP_NORTH",
        accent_rgb=accent,
        out_path=out_path,
    )
    return out_path


def render_campus_hall_overview(samples: int = 40) -> Path:
    usda = SCENES_DIR / "campus_hall.usda"
    _import_usda_stage(usda)
    tex_stats = _ensure_all_textures_resolved()
    print(f"[campus_hall] textures: {tex_stats}")

    _configure_cycles_renderer(samples=samples, exposure=-0.18)
    _setup_campus_hall_lighting()
    cam = _create_camera("CampusHallCam")

    # Pose CleanBot S1 (with indoor_vacuum active from campus_hall.usda!) in dynamic 3/4 stance near coffee kiosk & debris
    _pose_robot_in_blender(x=8.10, y=-5.15, yaw_deg=-116.0)

    accent = (167, 139, 250)  # CleanBot indoor vacuum violet
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    ceiling_prefixes = ("Ceiling", "LedPanel_", "Skylight", "RoofTruss", "AcousticBaffle")
    cutaway_wall_prefixes = ("WallSouth", "WallWest", "BaseboardSouth", "BaseboardWest")

    # Panel 1: Large Hero 3/4 Cutaway Isometric (hide ceiling + front South/West walls; DOCK_CAMPUS & winter courtyard framed cleanly!)
    _set_objects_hidden_by_prefix(ceiling_prefixes + cutaway_wall_prefixes, True)
    _aim_perspective(cam, eye=(-21.2, -20.2, 14.8), target=(0.6, 0.6, 0.9), lens_mm=28.5)
    p1 = _render_panel(
        cam,
        1216,
        1192,
        PREVIEW_DIR / "_tmp_ch_hero.png",
        "1. HERO 3/4 CUTAWAY | 32X24 M INDOOR CAMPUS ATRIUM & COFFEE KIOSK",
        accent,
    )

    # Panel 2: Top-Down Cutaway Architectural Plan View (restore exterior walls, keep ceiling hidden)
    _set_objects_hidden_by_prefix(cutaway_wall_prefixes, False)
    _aim_topdown_ortho(cam, center_xy=(0.0, 0.0), ortho_scale=36.5, z_height=38.0)
    p2 = _render_panel(
        cam,
        776,
        594,
        PREVIEW_DIR / "_tmp_ch_plan.png",
        "2. ARCHITECTURAL PLAN VIEW (32X24 M)",
        accent,
    )

    # Panel 3: Interior Eye-Level Close-up Hero Shot (full ceiling trusses, wood baffles, stocked espresso kiosk & winter courtyard!)
    _set_objects_hidden_by_prefix(ceiling_prefixes + cutaway_wall_prefixes, False)
    _aim_perspective(cam, eye=(4.85, -7.85, 1.48), target=(9.65, -3.95, 1.08), lens_mm=29.0)
    p3 = _render_panel(
        cam,
        776,
        594,
        PREVIEW_DIR / "_tmp_ch_closeup.png",
        "3. CLEANBOT S1 HERO | INDOOR VACUUM + COFFEE KIOSK",
        accent,
    )

    out_path = PREVIEW_DIR / "campus_hall_overview.png"
    _compose_3panel_sheet(
        p1,
        p2,
        p3,
        title="CLEANBOT S1 | CAMPUS_HALL.USDA (MODULE #2 - INDOOR CAMPUS ATRIUM VACUUM)",
        subtitle="32X24 M PORCELAIN ATRIUM | DRY VACUUM + DUAL BRUSHES (35L) | COFFEE KIOSK | WET_HAZARD PUDDLE",
        accent_rgb=accent,
        out_path=out_path,
    )
    return out_path


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("street_plaza", "campus_hall", "all"), default="all")
    parser.add_argument("--samples", type=int, default=40)
    args = parser.parse_args(argv)

    if args.site in ("street_plaza", "all"):
        render_street_plaza_overview(samples=args.samples)
    if args.site in ("campus_hall", "all"):
        render_campus_hall_overview(samples=args.samples)


if __name__ == "__main__":
    main()
