"""Headless Blender 5.0 industrial 3D asset generator & 4-view visual QA renderer for CleanBot S1.

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" --background --python tools/blender/build_cleanbot_assets.py

Generates production-grade `.usdc` meshes under `assets/meshes/` in commercial Yarbo Core
industrial styling (`docs/concept_render_yarbo.jpg`) while preserving the full-size campus
dimensions (`robots/cleanbot_s1.json`: 1.42 x 0.92 x 1.04 m) and proven 4WD d=38 cm chained
wheels & CPU PhysX suspension:
  - `drive_base_shell.usdc`: monolithic matte-black industrial chassis with chamfered upper
    collar, sculpted wheel-arch eyebrows, bolted side armor panels, visible yellow/red E-STOP
    mushroom + warning plate, and twin-arm heavy front Quick-Hitch with hydraulic pistons.
  - `wheel_chained.usdc`: rugged 38 cm off-road 4WD wheel with chevron lugs & steel snow chains.
  - `perception_deck_shell.usdc`: squat, wide, smoothly beveled matte-burgundy "PERCEPTION MODULE"
    automotive hull (`height ~0.275 m` above `z_bottom=0.52`, `roughness=0.58`, `metallic=0.08`,
    5-segment bevels + smooth weighted normals, sloped front hood), full-width convex glossy-black
    panoramic front sensor mask with recessed frame and 5 distinct round glass lenses (2 corner
    wide-angle + center stereo pair + central ToF; left corner = `FrontCamera` with ZERO mast),
    thin central LED status bar beneath the mask, prominent EV-style recessed side camera pods
    (`LeftCamera`/`RightCamera`), 2 white RTK-GNSS mushrooms, front 360-deg Ouster LiDAR, and
    compact orange safety beacon.
  - `snow_plow_auger_shell.usdc`, `snow_auger.usdc`, `snow_chute.usdc`, `plow_blade.usdc`:
    deep royal/indigo-purple satin-metallic 0.92 m rotary scoop with diagonal yellow-black cheek
    hazard stripes, 2 square quad-LED floodlights on top brackets, open serrated spiral steel auger
    with cast-metal central reducer gearbox, and off-center rotating chute (`y = -0.22 m`, clear of
    `FrontCamera`) with silver linear deflector actuator and clean forward-upward nozzle exit
    (`ChuteNozzle` in USD for ballistic snow ejecta particles; zero static snow plume cone).
  - `indoor_vacuum_shell.usdc`, `side_brush.usdc`: matching deep-purple metallic 0.76 m campus
    vacuum deck + faceted 35 L hopper + dual sweeping side brushes.
  - Service dock + street/campus props (`service_dock`, `street_lamp`, `bench`, `planter`,
    `trash_bin`, `traffic_cone`, `backpack`, `snow_mound`, `debris_cluster`).
  - Renders 4 studio Cycles views (`iso_34`, `front`, `side`, `top`) for BOTH configurations
    into `reports/scene_preview/cleanbot_snow_views.png` and
    `reports/scene_preview/cleanbot_vacuum_views.png`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MESH_DIR = ROOT / "assets" / "meshes"
TEX_DIR = ROOT / "assets" / "textures"
PREVIEW_DIR = ROOT / "reports" / "scene_preview"
ROBOT_CFG_PATH = ROOT / "robots" / "cleanbot_s1.json"


# ---------------------------------------------------------------------------
# Minimal crisp 5x7 bitmap font for self-contained 2x2 preview sheet headers
# ---------------------------------------------------------------------------
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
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
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
}


def _draw_text_rgb(img: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int], scale: int = 2) -> None:
    h, w, _ = img.shape
    cx = x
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


# ---------------------------------------------------------------------------
# Scene & Material Helpers
# ---------------------------------------------------------------------------
def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def make_material(
    name: str,
    color: tuple[float, float, float],
    *,
    metallic: float = 0.0,
    roughness: float = 0.45,
    emission: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    coat: float = 0.0,
    alpha: float = 1.0,
    image_path: Path | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Coat Weight" in bsdf.inputs and coat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = float(coat)
    if "Alpha" in bsdf.inputs and alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = float(alpha)
    if emission is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (emission[0], emission[1], emission[2], 1.0)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    if image_path is not None and image_path.is_file():
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(image_path), check_existing=True)
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_material_library() -> dict[str, bpy.types.Material]:
    return {
        # Monolithic Yarbo matte-black / dark-graphite industrial chassis palette (zero plastic glare)
        "graphite": make_material("Mat_GraphiteBlack", (0.018, 0.020, 0.024), metallic=0.14, roughness=0.56, coat=0.0),
        "chassis_dark": make_material("Mat_ChassisDark", (0.009, 0.010, 0.013), metallic=0.12, roughness=0.62, coat=0.0),
        "panel_slate": make_material("Mat_PanelSlate", (0.036, 0.040, 0.046), metallic=0.22, roughness=0.48, coat=0.0),
        "visor_black": make_material("Mat_VisorBlack", (0.005, 0.006, 0.009), metallic=0.08, roughness=0.07, coat=0.92),
        "visor_trim": make_material("Mat_VisorTrim", (0.020, 0.022, 0.027), metallic=0.26, roughness=0.42),
        "cable_rubber": make_material("Mat_CableRubber", (0.015, 0.016, 0.019), metallic=0.0, roughness=0.68),
        # Metals (cast aluminum reducer, brushed titanium, chrome rods, snow chains)
        "alu_profile": make_material("Mat_AluMachined", (0.62, 0.65, 0.69), metallic=0.88, roughness=0.26),
        "cast_alu": make_material("Mat_CastAluminum", (0.52, 0.55, 0.59), metallic=0.84, roughness=0.32),
        "alu_slot": make_material("Mat_AluSlot", (0.05, 0.06, 0.08), metallic=0.60, roughness=0.46),
        "steel_brushed": make_material("Mat_SteelBrushed", (0.62, 0.65, 0.70), metallic=0.94, roughness=0.22),
        "chrome": make_material("Mat_ChromeRod", (0.84, 0.87, 0.91), metallic=0.98, roughness=0.10),
        "steel_dark": make_material("Mat_SteelDark", (0.065, 0.072, 0.085), metallic=0.82, roughness=0.36),
        "chain_steel": make_material("Mat_ChainSteel", (0.78, 0.81, 0.86), metallic=0.96, roughness=0.20),
        "rubber": make_material("Mat_RubberTire", (0.014, 0.015, 0.017), metallic=0.0, roughness=0.86),
        "rim_silver": make_material("Mat_RimSilver", (0.54, 0.57, 0.62), metallic=0.88, roughness=0.24),
        # Safety & Branding accents
        "estop_yellow": make_material("Mat_EstopYellow", (0.94, 0.66, 0.012), metallic=0.05, roughness=0.32, coat=0.15),
        "estop_red": make_material("Mat_EstopRed", (0.70, 0.014, 0.012), metallic=0.06, roughness=0.26, coat=0.30),
        "text_white": make_material("Mat_TextWhite", (0.90, 0.91, 0.93), metallic=0.02, roughness=0.40),
        # Noble Yarbo Matte Burgundy-Red Perception Module (deep wine-burgundy powder-coat, ZERO plastic gloss!)
        "crimson_red": make_material("Mat_BurgundyYarbo", (0.145, 0.009, 0.012), metallic=0.08, roughness=0.58, coat=0.0),
        "crimson_dark": make_material("Mat_BurgundyDark", (0.068, 0.005, 0.007), metallic=0.08, roughness=0.66, coat=0.0),
        # Deep Yarbo Royal/Indigo-Purple Satin-Metallic Attachments (rich deep hue matching concept)
        "violet_steel": make_material("Mat_VioletMetallic", (0.032, 0.010, 0.148), metallic=0.35, roughness=0.40, coat=0.14),
        "violet_dark": make_material("Mat_VioletDark", (0.016, 0.005, 0.082), metallic=0.32, roughness=0.48, coat=0.06),
        "auger_violet": make_material("Mat_AugerVioletSteel", (0.026, 0.009, 0.122), metallic=0.52, roughness=0.36, coat=0.12),
        # Optics & Lighting (distinct coated glass lenses + titanium rings + dark pupils)
        "lidar_glass": make_material("Mat_LidarGlass", (0.012, 0.032, 0.068), metallic=0.28, roughness=0.05, coat=0.95),
        "lens_glass": make_material("Mat_LensGlass", (0.014, 0.048, 0.128), metallic=0.18, roughness=0.03, coat=1.0),
        "lens_pupil": make_material("Mat_LensPupil", (0.002, 0.003, 0.006), metallic=0.04, roughness=0.06, coat=0.80),
        "lens_ring": make_material("Mat_LensRing", (0.28, 0.31, 0.36), metallic=0.88, roughness=0.22),
        "led_white": make_material(
            "Mat_LedWhite", (0.98, 0.99, 1.0), roughness=0.12, emission=(0.96, 0.98, 1.0), emission_strength=7.0
        ),
        "led_cyan": make_material(
            "Mat_LedCyan", (0.10, 0.88, 0.96), roughness=0.14, emission=(0.12, 0.90, 0.98), emission_strength=4.8
        ),
        "led_amber": make_material(
            "Mat_LedAmber", (1.0, 0.42, 0.02), roughness=0.16, emission=(1.0, 0.44, 0.02), emission_strength=4.5
        ),
        "led_green": make_material(
            "Mat_LedGreen", (0.28, 0.98, 0.56), roughness=0.14, emission=(0.35, 0.98, 0.62), emission_strength=5.2
        ),
        "led_ir": make_material(
            "Mat_LedInfrared", (1.0, 0.18, 0.04), roughness=0.18, emission=(1.0, 0.22, 0.06), emission_strength=5.5
        ),
        # Texture-backed & Prop materials (kept 100% compatible for dock & scene props)
        "hazard": make_material(
            "Mat_HazardStripes",
            (0.9, 0.7, 0.05),
            roughness=0.40,
            image_path=TEX_DIR / "safety_stripes_albedo.png",
        ),
        "label_base": make_material(
            "Mat_LabelBase", (0.9, 0.9, 0.9), roughness=0.40, image_path=TEX_DIR / "robot_label_base.png"
        ),
        "label_sensors": make_material(
            "Mat_LabelSensors", (0.9, 0.9, 0.9), roughness=0.40, image_path=TEX_DIR / "robot_label_sensors.png"
        ),
        "label_snow": make_material(
            "Mat_LabelSnow", (0.9, 0.9, 0.9), roughness=0.40, image_path=TEX_DIR / "robot_label_snow.png"
        ),
        "label_vacuum": make_material(
            "Mat_LabelVacuum", (0.9, 0.9, 0.9), roughness=0.40, image_path=TEX_DIR / "robot_label_vacuum.png"
        ),
        "gnss_white": make_material("Mat_GnssWhite", (0.91, 0.92, 0.94), metallic=0.02, roughness=0.22, coat=0.45),
        "hopper_glass": make_material("Mat_HopperGlass", (0.06, 0.08, 0.12), metallic=0.16, roughness=0.06, coat=0.92),
        "brush_bristle": make_material("Mat_BrushBristle", (0.14, 0.56, 0.86), metallic=0.0, roughness=0.58),
        "copper": make_material("Mat_CopperPad", (0.82, 0.42, 0.16), metallic=0.95, roughness=0.22),
        "wood": make_material("Mat_WoodSlats", (0.42, 0.24, 0.11), roughness=0.68, image_path=TEX_DIR / "wood_slats_albedo.png"),
        "granite": make_material("Mat_Granite", (0.42, 0.44, 0.47), roughness=0.74),
        "pine_green": make_material("Mat_PineGreen", (0.07, 0.20, 0.09), roughness=0.78),
        "snow_white": make_material("Mat_SnowWhite", (0.92, 0.94, 0.98), roughness=0.82),
        "cone_orange": make_material("Mat_ConeOrange", (0.94, 0.20, 0.01), roughness=0.34),
        "reflective_white": make_material(
            "Mat_ReflectiveWhite", (0.96, 0.97, 0.98), roughness=0.22, emission=(0.8, 0.8, 0.85), emission_strength=0.25
        ),
        "fabric_navy": make_material("Mat_FabricNavy", (0.04, 0.08, 0.20), roughness=0.86),
        "fabric_accent": make_material("Mat_FabricAccent", (0.85, 0.30, 0.06), roughness=0.76),
        "paper_crumb": make_material("Mat_PaperCrumb", (0.86, 0.82, 0.74), roughness=0.85),
        "cup_brown": make_material("Mat_CupBrown", (0.56, 0.36, 0.20), roughness=0.74),
        "bottle_cyan": make_material("Mat_BottleCyan", (0.36, 0.74, 0.86), roughness=0.14, coat=0.8),
    }


# ---------------------------------------------------------------------------
# Fast BMesh Parametric Geometry Primitives
# ---------------------------------------------------------------------------
def _finish_mesh(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    bevel: float = 0.0,
    bevel_segments: int = 2,
    bevel_profile: float = 0.5,
    smooth: bool = False,
    weighted_normals: bool = False,
    planar_uv: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel > 0.0 and len(bm.edges) > 0:
        try:
            bmesh.ops.bevel(
                bm,
                geom=list(bm.edges),
                offset=float(bevel),
                segments=int(bevel_segments),
                affect="EDGES",
                clamp_overlap=True,
                profile=float(bevel_profile),
            )
        except RuntimeError:
            pass
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        if planar_uv:
            coords = []
            for loop in face.loops:
                v = loop.vert.co
                if ax >= ay and ax >= az:
                    coords.append((v.y, v.z))
                elif ay >= ax and ay >= az:
                    coords.append((v.x, v.z))
                else:
                    coords.append((v.x, v.y))
            us = [c[0] for c in coords]
            vs = [c[1] for c in coords]
            du = max(1e-5, max(us) - min(us))
            dv = max(1e-5, max(vs) - min(vs))
            u0, v0 = min(us), min(vs)
            for loop, (u, v) in zip(face.loops, coords):
                loop[uv_layer].uv = ((u - u0) / du, (v - v0) / dv)
        else:
            for loop in face.loops:
                v = loop.vert.co
                if ax >= ay and ax >= az:
                    loop[uv_layer].uv = (v.y * 2.0, v.z * 2.0)
                elif ay >= ax and ay >= az:
                    loop[uv_layer].uv = (v.x * 2.0, v.z * 2.0)
                else:
                    loop[uv_layer].uv = (v.x * 2.0, v.y * 2.0)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    if smooth and weighted_normals:
        try:
            mod = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
            mod.mode = "FACE_AREA"
            mod.weight = 50
            mod.keep_sharp = False
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.modifier_apply(modifier=mod.name)
            obj.select_set(False)
        except Exception:
            pass
    if parent is not None:
        obj.parent = parent
    return obj


def add_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel: float = 0.004,
    bevel_segments: int = 2,
    planar_uv: bool = False,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    scale_m = Matrix.Diagonal((float(size[0]), float(size[1]), float(size[2]), 1.0))
    bmesh.ops.transform(bm, matrix=scale_m, verts=bm.verts)
    obj = _finish_mesh(name, bm, mat, parent, bevel=bevel, bevel_segments=bevel_segments, planar_uv=planar_uv)
    obj.location = Vector(center)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return obj


def add_cylinder(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    depth: float,
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    axis: str = "Z",
    segments: int = 32,
    bevel: float = 0.002,
    radius2: float | None = None,
    rot_deg: tuple[float, float, float] | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    r1 = float(radius)
    r2 = float(radius if radius2 is None else radius2)
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=int(segments),
        radius1=r1,
        radius2=r2,
        depth=float(depth),
    )
    obj = _finish_mesh(name, bm, mat, parent, bevel=bevel, bevel_segments=2, smooth=True)
    obj.location = Vector(center)
    if rot_deg is not None:
        obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    elif axis == "X":
        obj.rotation_euler = Euler((0.0, math.pi / 2.0, 0.0), "XYZ")
    elif axis == "Y":
        obj.rotation_euler = Euler((math.pi / 2.0, 0.0, 0.0), "XYZ")
    return obj


def add_sphere(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    u_seg: int = 24,
    v_seg: int = 16,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=float(radius))
    bmesh.ops.transform(bm, matrix=Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0)), verts=bm.verts)
    obj = _finish_mesh(name, bm, mat, parent, smooth=True)
    obj.location = Vector(center)
    return obj


def add_lofted_hull(
    name: str,
    rings_xyz: list[list[tuple[float, float, float]]],
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    bevel: float = 0.006,
    bevel_segments: int = 2,
    bevel_profile: float = 0.5,
    smooth: bool = False,
    weighted_normals: bool = False,
) -> bpy.types.Object:
    """Create a closed lofted multi-station industrial hull from ordered 3D profile rings."""
    bm = bmesh.new()
    v_rings = [[bm.verts.new(pt) for pt in ring] for ring in rings_xyz]
    n_p = len(v_rings[0])
    for r_i in range(len(v_rings) - 1):
        a = v_rings[r_i]
        b = v_rings[r_i + 1]
        for k in range(n_p):
            k2 = (k + 1) % n_p
            bm.faces.new((a[k], b[k], b[k2], a[k2]))
    bm.faces.new(tuple(reversed(v_rings[0])))
    bm.faces.new(tuple(v_rings[-1]))
    return _finish_mesh(
        name,
        bm,
        mat,
        parent,
        bevel=bevel,
        bevel_segments=bevel_segments,
        bevel_profile=bevel_profile,
        smooth=smooth,
        weighted_normals=weighted_normals,
    )


def add_camera_lens(
    name: str,
    center: tuple[float, float, float],
    aim_dir: tuple[float, float, float],
    r_bezel: float,
    mats: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    *,
    depth: float = 0.012,
) -> bpy.types.Object:
    """Build a crisp multi-element round optical camera lens (titanium bezel + dark barrel + convex glass + pupil).

    `aim_dir` points outward along the optical axis (local `+Z` of the lens assembly).
    """
    holder = bpy.data.objects.new(f"{name}_Assembly", None)
    bpy.context.collection.objects.link(holder)
    holder.parent = parent
    holder.location = Vector(center)
    d_vec = Vector(aim_dir).normalized()
    up_axis = "X" if abs(d_vec.y) > 0.82 else "Y"
    holder.rotation_euler = d_vec.to_track_quat("Z", up_axis).to_euler()

    r_b = float(r_bezel)
    r_barrel = r_b * 0.80
    r_glass = r_b * 0.68
    r_pupil = r_b * 0.34

    # Outer machined anodized titanium bezel ring (catches specular rim light cleanly!)
    add_cylinder(f"{name}_Ring", (0.0, 0.0, 0.0), r_b, depth, mats["lens_ring"], holder, axis="Z", segments=32, bevel=r_b * 0.14)
    # Recessed matte-black inner lens barrel
    add_cylinder(
        f"{name}_Barrel",
        (0.0, 0.0, depth * 0.14),
        r_barrel,
        depth * 0.88,
        mats["chassis_dark"],
        holder,
        axis="Z",
        segments=28,
        bevel=0.001,
    )
    # Convex multi-coated optical glass dome protruding gently from barrel
    add_sphere(
        f"{name}_Glass",
        (0.0, 0.0, depth * 0.34),
        r_glass,
        mats["lens_glass"],
        holder,
        scale=(1.0, 1.0, 0.44),
        u_seg=28,
        v_seg=14,
    )
    # Inner dark optical aperture pupil slightly behind dome crest for unmistakable lens depth
    add_cylinder(
        f"{name}_Pupil",
        (0.0, 0.0, depth * 0.44),
        r_pupil,
        0.0025,
        mats["lens_pupil"],
        holder,
        axis="Z",
        segments=20,
        bevel=0.0,
    )
    return holder


def add_octagonal_hull(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    chamfer: float,
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    *,
    bevel: float = 0.008,
    bevel_segments: int = 3,
    bevel_profile: float = 0.52,
    smooth: bool = True,
    weighted_normals: bool = True,
) -> bpy.types.Object:
    """Create a chamfered armored enclosure (beveled octagonal cross-section along X)."""
    lx, ly, lz = size
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
    c = min(float(chamfer), hy * 0.45, hz * 0.45)

    profile_yz = [
        (-hy + c, -hz),
        (hy - c, -hz),
        (hy, -hz + c),
        (hy, hz - c),
        (hy - c, hz),
        (-hy + c, hz),
        (-hy, hz - c),
        (-hy, -hz + c),
    ]
    rings_x = [
        (-hx, 0.90),
        (-hx + 0.055, 1.0),
        (hx - 0.065, 1.0),
        (hx, 0.88),
    ]
    rings_xyz = [[(rx, py * sc, pz * sc) for (py, pz) in profile_yz] for rx, sc in rings_x]
    obj = add_lofted_hull(
        name,
        rings_xyz,
        mat,
        parent,
        bevel=bevel,
        bevel_segments=bevel_segments,
        bevel_profile=bevel_profile,
        smooth=smooth,
        weighted_normals=weighted_normals,
    )
    obj.location = Vector(center)
    return obj


def add_curved_cable(
    name: str,
    points: list[tuple[float, float, float]],
    radius: float,
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    sides: int = 10,
) -> bpy.types.Object:
    """Create a smooth tubular flexible power/control cable along 3D polyline control points."""
    bm = bmesh.new()
    vecs = [Vector(p) for p in points]
    rings: list[list[bmesh.types.BMVert]] = []
    for idx, p in enumerate(vecs):
        if idx == 0:
            tang = (vecs[1] - vecs[0]).normalized()
        elif idx == len(vecs) - 1:
            tang = (vecs[-1] - vecs[-2]).normalized()
        else:
            tang = (vecs[idx + 1] - vecs[idx - 1]).normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        side_v = tang.cross(up).normalized()
        norm_v = side_v.cross(tang).normalized()
        ring = []
        for s in range(sides):
            ang = s * math.tau / sides
            pt = p + (side_v * math.cos(ang) + norm_v * math.sin(ang)) * float(radius)
            ring.append(bm.verts.new(pt))
        rings.append(ring)
    for r_i in range(len(rings) - 1):
        a, b = rings[r_i], rings[r_i + 1]
        for s in range(sides):
            s2 = (s + 1) % sides
            bm.faces.new((a[s], b[s], b[s2], a[s2]))
    bm.faces.new(tuple(reversed(rings[0])))
    bm.faces.new(tuple(rings[-1]))
    return _finish_mesh(name, bm, mat, parent, smooth=True)


def add_3d_text_mesh(
    name: str,
    text: str,
    location: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    size: float,
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    *,
    extrude: float = 0.0012,
    space_char: float = 1.06,
    scale_x: float = 0.78,
) -> bpy.types.Object:
    """Create crisp condensed industrial typography converted to a real USD-exportable Mesh."""
    font_curve = bpy.data.curves.new(name=f"{name}_Curve", type="FONT")
    font_curve.body = text
    font_curve.size = float(size)
    font_curve.extrude = float(extrude)
    font_curve.align_x = "CENTER"
    font_curve.align_y = "CENTER"
    font_curve.space_character = float(space_char)
    font_curve.resolution_u = 6

    tmp_obj = bpy.data.objects.new(f"{name}_TmpFont", font_curve)
    bpy.context.collection.objects.link(tmp_obj)
    tmp_obj.scale = (float(scale_x), 1.0, 1.0)
    bpy.context.view_layer.update()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = tmp_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=False, depsgraph=depsgraph)
    mesh.name = name

    # Bake condensed X scale into mesh vertices so USD has unit scale & crisp UVs
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.transform(bm, matrix=Matrix.Diagonal((float(scale_x), 1.0, 1.0, 1.0)), verts=bm.verts)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.curves.remove(font_curve, do_unlink=True)
    bpy.data.meshes.remove(mesh, do_unlink=True)

    obj = _finish_mesh(name, bm, mat, parent, bevel=0.0, smooth=False)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return obj


def add_hazard_stripe_panel(
    name: str,
    center: tuple[float, float, float],
    width_x: float,
    height_z: float,
    thickness_y: float,
    side_sign: float,
    mats: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    *,
    num_stripes: int = 7,
) -> bpy.types.Object:
    """Crisp geometric yellow-and-black diagonal warning stripe badge (razor-sharp in Cycles & RTX)."""
    cx, cy, cz = center
    # Backing dark border plate
    backing = add_box(
        f"{name}_Plate",
        (cx, cy, cz),
        (width_x, thickness_y, height_z),
        mats["chassis_dark"],
        parent,
        bevel=0.001,
    )
    # Build clipped diagonal yellow stripes cleanly inside [-hx, hx] x [-hz, hz]
    hx = width_x * 0.5 - 0.003
    hz = height_z * 0.5 - 0.004
    bm = bmesh.new()
    # Slope: diagonal bars inclined ~40 deg (z = s*x + b)
    slope = -0.82
    b_min = -hz - abs(slope) * hx
    b_max = hz + abs(slope) * hx
    pitch = (b_max - b_min) / max(1, num_stripes)
    bar_h = pitch * 0.52
    y_face = side_sign * (thickness_y * 0.5 + 0.0012)
    y_back = side_sign * (thickness_y * 0.35)

    def _clip_polygon_box(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
        def _clip_edge(pts: list[tuple[float, float]], inside_fn, intersect_fn) -> list[tuple[float, float]]:
            if not pts:
                return []
            out: list[tuple[float, float]] = []
            prev = pts[-1]
            prev_in = inside_fn(prev)
            for curr in pts:
                curr_in = inside_fn(curr)
                if curr_in:
                    if not prev_in:
                        out.append(intersect_fn(prev, curr))
                    out.append(curr)
                elif prev_in:
                    out.append(intersect_fn(prev, curr))
                prev, prev_in = curr, curr_in
            return out

        def _ix(a: tuple[float, float], b: tuple[float, float], x_lim: float) -> tuple[float, float]:
            dx = b[0] - a[0]
            if abs(dx) < 1e-12:
                return (x_lim, a[1])
            return (x_lim, a[1] + (b[1] - a[1]) * (x_lim - a[0]) / dx)

        def _iz(a: tuple[float, float], b: tuple[float, float], z_lim: float) -> tuple[float, float]:
            dz = b[1] - a[1]
            if abs(dz) < 1e-12:
                return (a[0], z_lim)
            return (a[0] + (b[0] - a[0]) * (z_lim - a[1]) / dz, z_lim)

        pts = poly
        pts = _clip_edge(pts, lambda p: p[0] >= -hx, lambda a, b: _ix(a, b, -hx))
        pts = _clip_edge(pts, lambda p: p[0] <= hx, lambda a, b: _ix(a, b, hx))
        pts = _clip_edge(pts, lambda p: p[1] >= -hz, lambda a, b: _iz(a, b, -hz))
        pts = _clip_edge(pts, lambda p: p[1] <= hz, lambda a, b: _iz(a, b, hz))
        return pts

    for i in range(num_stripes + 1):
        b0 = b_min + i * pitch
        b1 = b0 + bar_h
        x0, x1 = -hx - 0.05, hx + 0.05
        quad = [
            (x0, slope * x0 + b0),
            (x1, slope * x1 + b0),
            (x1, slope * x1 + b1),
            (x0, slope * x0 + b1),
        ]
        clipped = _clip_polygon_box(quad)
        if len(clipped) >= 3:
            v_f = [bm.verts.new((px, y_face, pz)) for (px, pz) in clipped]
            v_b = [bm.verts.new((px, y_back, pz)) for (px, pz) in clipped]
            bm.faces.new(tuple(v_f if side_sign > 0 else reversed(v_f)))
            bm.faces.new(tuple(reversed(v_b) if side_sign > 0 else v_b))
            n_v = len(clipped)
            for k in range(n_v):
                k2 = (k + 1) % n_v
                if side_sign > 0:
                    bm.faces.new((v_b[k], v_f[k], v_f[k2], v_b[k2]))
                else:
                    bm.faces.new((v_f[k], v_b[k], v_b[k2], v_f[k2]))

    _finish_mesh(f"{name}_YellowBars", bm, mats["estop_yellow"], backing, bevel=0.0)
    return backing


def add_warning_triangle_badge(
    name: str,
    center: tuple[float, float, float],
    side_sign: float,
    mats: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Industrial yellow/black warning triangle badge placed right beside the side E-STOP."""
    cx, cy, cz = center
    badge = add_box(f"{name}_Card", (cx, cy, cz), (0.044, 0.005, 0.044), mats["text_white"], parent, bevel=0.001)
    # Yellow triangle
    bm = bmesh.new()
    y_out = side_sign * 0.0040
    y_in = side_sign * 0.0022
    tri = [(-0.016, -0.013), (0.016, -0.013), (0.0, 0.015)]
    vf = [bm.verts.new((px, y_out, pz)) for (px, pz) in tri]
    vb = [bm.verts.new((px, y_in, pz)) for (px, pz) in tri]
    bm.faces.new(tuple(vf if side_sign > 0 else reversed(vf)))
    for k in range(3):
        k2 = (k + 1) % 3
        if side_sign > 0:
            bm.faces.new((vb[k], vf[k], vf[k2], vb[k2]))
        else:
            bm.faces.new((vf[k], vb[k], vb[k2], vf[k2]))
    _finish_mesh(f"{name}_Tri", bm, mats["estop_yellow"], badge, bevel=0.0)
    # Black exclamation mark inside triangle
    add_box(f"{name}_ExclBar", (0.0, side_sign * 0.0046, 0.001), (0.004, 0.0016, 0.011), mats["chassis_dark"], badge, bevel=0.0)
    add_box(f"{name}_ExclDot", (0.0, side_sign * 0.0046, -0.008), (0.004, 0.0016, 0.004), mats["chassis_dark"], badge, bevel=0.0)
    return badge


# ---------------------------------------------------------------------------
# Module 1: DriveBase (Monolithic Yarbo Matte-Black Chassis + E-STOP + Quick-Hitch)
# ---------------------------------------------------------------------------
def build_drive_base_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("DriveBaseShell", None)
    bpy.context.collection.objects.link(root)

    dims = cfg["modules"]["drive_base"]["dimensions_m"]
    z_bot = float(dims["z_bottom"])  # 0.12
    height = float(dims["height"])  # 0.40
    z_top = z_bot + height  # 0.52

    # 1. Monolithic Lower Armored Drivetrain Tub (clears 38 cm chained wheels at |y| >= 0.277)
    tub_rings = [
        [(-0.470, -0.220, 0.165), (-0.470, 0.220, 0.165), (-0.470, 0.245, 0.260), (-0.470, 0.245, 0.425), (-0.470, -0.245, 0.425), (-0.470, -0.245, 0.260)],
        [(-0.400, -0.235, 0.122), (-0.400, 0.235, 0.122), (-0.400, 0.258, 0.210), (-0.400, 0.258, 0.425), (-0.400, -0.258, 0.425), (-0.400, -0.258, 0.210)],
        [(0.400, -0.235, 0.122), (0.400, 0.235, 0.122), (0.400, 0.258, 0.210), (0.400, 0.258, 0.425), (0.400, -0.258, 0.425), (0.400, -0.258, 0.210)],
        [(0.468, -0.220, 0.170), (0.468, 0.220, 0.170), (0.468, 0.245, 0.265), (0.468, 0.245, 0.425), (0.468, -0.245, 0.425), (0.468, -0.245, 0.265)],
    ]
    add_lofted_hull(
        "ChassisArmoredTub",
        tub_rings,
        mats["chassis_dark"],
        root,
        bevel=0.012,
        bevel_segments=4,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )
    add_box("UnderbellySkidPlate", (0.0, 0.0, 0.124), (0.78, 0.42, 0.018), mats["steel_dark"], root, bevel=0.004)

    # 2. Monolithic Upper Industrial Chassis Collar & Deck Skirt (Yarbo Core black body z=0.415..0.522)
    # Sits cleanly ABOVE the 0.392 m wheel crowns with smoothly beveled automotive nose/tail and belt groove!
    collar_rings = [
        [(-0.490, -0.285, 0.432), (-0.490, 0.285, 0.432), (-0.490, 0.312, 0.475), (-0.490, 0.292, 0.516), (-0.490, -0.292, 0.516), (-0.490, -0.312, 0.475)],
        [(-0.435, -0.340, 0.418), (-0.435, 0.340, 0.418), (-0.435, 0.358, 0.472), (-0.435, 0.338, 0.520), (-0.435, -0.338, 0.520), (-0.435, -0.358, 0.472)],
        [(0.425, -0.340, 0.418), (0.425, 0.340, 0.418), (0.425, 0.358, 0.472), (0.425, 0.338, 0.520), (0.425, -0.338, 0.520), (0.425, -0.358, 0.472)],
        [(0.478, -0.275, 0.430), (0.478, 0.275, 0.430), (0.478, 0.308, 0.475), (0.478, 0.288, 0.516), (0.478, -0.288, 0.516), (0.478, -0.308, 0.475)],
    ]
    add_lofted_hull(
        "ChassisUpperCollar",
        collar_rings,
        mats["graphite"],
        root,
        bevel=0.012,
        bevel_segments=4,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )

    # Recessed shadow-gap trim groove & dark top seating flange under PerceptionDeck
    add_box("CollarBeltGroove", (-0.005, 0.0, 0.474), (0.915, 0.716, 0.012), mats["chassis_dark"], root, bevel=0.002)
    add_box("TopDeckSeatingFlange", (0.0, 0.0, z_top + 0.004), (0.85, 0.62, 0.012), mats["chassis_dark"], root, bevel=0.003)

    # Sculpted matte-black wheel-arch eyebrow fender flares over all 4 wheels (clears r=0.202 chains cleanly!)
    for ax_name, ax_x in (("Front", 0.30), ("Rear", -0.30)):
        for side in (-1.0, 1.0):
            s_tag = "L" if side > 0 else "R"
            add_box(
                f"FenderFlare_{ax_name}_{s_tag}",
                (ax_x, side * 0.362, 0.440),
                (0.32, 0.070, 0.036),
                mats["panel_slate"],
                root,
                bevel=0.008,
            )
            # Subtle brushed Torx deck fasteners along upper collar shoulder
            add_cylinder(
                f"CollarBolt_{ax_name}_{s_tag}",
                (ax_x, side * 0.354, 0.496),
                0.006,
                0.006,
                mats["steel_brushed"],
                root,
                axis="Y",
                segments=10,
                bevel=0.001,
            )

    # 3. Armored Side Protective Panels & Prominent E-STOP Mushroom (+ Warning Plate) between Wheels
    # Strictly inside x in [-0.082, +0.082] so chained front/rear wheels (|x| >= 0.098) have generous clearance!
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        # Monolithic recessed side armor housing bridging between front & rear wheels
        add_box(f"SideArmorPod_{s_tag}", (0.0, side * 0.292, 0.290), (0.164, 0.072, 0.250), mats["graphite"], root, bevel=0.008)
        # Bolted industrial side inspection plate (Yarbo track-frame aesthetic)
        add_box(f"SideArmorCover_{s_tag}", (0.0, side * 0.330, 0.282), (0.146, 0.012, 0.175), mats["panel_slate"], root, bevel=0.004)
        for bx in (-0.058, 0.058):
            for bz in (0.212, 0.352):
                add_cylinder(
                    f"SideArmorBolt_{s_tag}_{int((bx+1)*100)}_{int(bz*100)}",
                    (bx, side * 0.338, bz),
                    0.005,
                    0.006,
                    mats["steel_brushed"],
                    root,
                    axis="Y",
                    segments=8,
                    bevel=0.001,
                )

        # Prominent Yellow-Collar + Red-Mushroom Hardware E-STOP (clearly visible in ISO & SIDE views!)
        estop_x = 0.032
        estop_z = 0.285
        # Circular/beveled yellow guard shroud (matching Yarbo E-STOP!)
        add_cylinder(f"EstopYellowBase_{s_tag}", (estop_x, side * 0.342, estop_z), 0.032, 0.018, mats["estop_yellow"], root, axis="Y", segments=24, bevel=0.003)
        add_cylinder(f"EstopStem_{s_tag}", (estop_x, side * 0.354, estop_z), 0.013, 0.012, mats["chassis_dark"], root, axis="Y", segments=18, bevel=0.001)
        add_cylinder(f"EstopMushroom_{s_tag}", (estop_x, side * 0.367, estop_z), 0.025, 0.020, mats["estop_red"], root, axis="Y", segments=24, bevel=0.007)

        # Crisp Yellow/Black Warning Triangle Plate right beside E-STOP
        add_warning_triangle_badge(f"EstopWarn_{s_tag}", (-0.036, side * 0.338, estop_z), side, mats, root)

        # Subtle industrial lower chassis side rocker beam
        add_box(f"SideRockerSkirt_{s_tag}", (0.0, side * 0.305, 0.165), (0.160, 0.056, 0.036), mats["steel_dark"], root, bevel=0.005)

    # 4. 4WD Heavy-Duty Axle Tubes, Machined Hub Carriers & Suspension Struts
    for ax_name, ax_x in (("Front", 0.30), ("Rear", -0.30)):
        add_cylinder(f"{ax_name}AxleHousing", (ax_x, 0.0, 0.19), 0.036, 0.56, mats["steel_dark"], root, axis="Y", segments=24, bevel=0.002)
        for side in (-1.0, 1.0):
            s_tag = "L" if side > 0 else "R"
            add_cylinder(f"{ax_name}HubCarrier_{s_tag}", (ax_x, side * 0.262, 0.19), 0.054, 0.048, mats["panel_slate"], root, axis="Y", segments=20, bevel=0.003)
            add_cylinder(
                f"{ax_name}Shock_{s_tag}",
                (ax_x - 0.03 * (1 if ax_x > 0 else -1), side * 0.232, 0.31),
                0.017,
                0.20,
                mats["steel_dark"],
                root,
                rot_deg=(side * 10.0, 0.0, 0.0),
                segments=16,
            )

    # 5. Sculpted Rear Monolithic Bumper, Flush Taillights & Charging Port
    add_box("RearBumper", (-0.484, 0.0, 0.335), (0.044, 0.50, 0.175), mats["graphite"], root, bevel=0.010)
    add_box("RearRecessPanel", (-0.504, 0.0, 0.335), (0.010, 0.38, 0.095), mats["chassis_dark"], root, bevel=0.003)
    add_box("RearChargePort", (-0.507, 0.0, 0.310), (0.012, 0.11, 0.046), mats["steel_dark"], root, bevel=0.003)
    for side in (-1.0, 1.0):
        add_box(f"RearTaillight_{'L' if side > 0 else 'R'}", (-0.505, side * 0.175, 0.385), (0.010, 0.10, 0.018), mats["estop_red"], root, bevel=0.003)

    # 6. Heavy-Duty Yarbo-Style Front Quick-Hitch Bulkhead + Twin Forged Power Lift Arms ([0.50, 0.0, 0.28])
    hx_m, hy_m, hz_m = cfg["modules"]["drive_base"]["front_hitch_xyz_m"]
    # Massive matte-black bolted front hitch bulkhead integrating into the chassis nose
    add_box("QuickHitchBulkhead", (hx_m - 0.028, hy_m, hz_m + 0.025), (0.068, 0.44, 0.29), mats["graphite"], root, bevel=0.008)
    add_box("QuickHitchFacePlate", (hx_m + 0.006, hy_m, hz_m + 0.015), (0.024, 0.38, 0.24), mats["steel_dark"], root, bevel=0.004)
    # Cross stabilizer bar between the two hitch arms
    add_cylinder("HitchCrossShaft", (hx_m + 0.072, 0.0, hz_m + 0.088), 0.018, 0.36, mats["steel_dark"], root, axis="Y", segments=20, bevel=0.002)

    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        arm_y = side * 0.155
        # Forged side clevis mounting ears
        add_box(f"HitchClevisTop_{s_tag}", (hx_m + 0.016, arm_y, hz_m + 0.095), (0.056, 0.044, 0.056), mats["panel_slate"], root, bevel=0.004)
        add_box(f"HitchClevisBot_{s_tag}", (hx_m + 0.016, arm_y, hz_m - 0.075), (0.056, 0.048, 0.056), mats["panel_slate"], root, bevel=0.004)
        # Two powerful forged parallel lift arms (upper + lower angled beams)
        add_box(f"HitchUpperArm_{s_tag}", (hx_m + 0.068, arm_y, hz_m + 0.068), (0.165, 0.034, 0.042), mats["steel_dark"], root, rot_deg=(0, 18, 0), bevel=0.005)
        add_box(f"HitchLowerArm_{s_tag}", (hx_m + 0.070, arm_y, hz_m - 0.082), (0.175, 0.038, 0.046), mats["steel_dark"], root, rot_deg=(0, 10, 0), bevel=0.005)
        # Diagonal hydraulic lift cylinder (matte-black barrel + gleaming chrome piston rod)
        add_cylinder(f"HitchHydroBarrel_{s_tag}", (hx_m + 0.012, side * 0.095, hz_m + 0.105), 0.022, 0.145, mats["chassis_dark"], root, rot_deg=(0, 56, 0), segments=18)
        add_cylinder(f"HitchHydroRod_{s_tag}", (hx_m + 0.068, side * 0.095, hz_m + 0.055), 0.012, 0.105, mats["chrome"], root, rot_deg=(0, 56, 0), segments=16)
        # Machined steel pivot pins + yellow quick-lock release pin
        add_cylinder(f"HitchPivotPinTop_{s_tag}", (hx_m + 0.016, arm_y, hz_m + 0.095), 0.013, 0.062, mats["steel_brushed"], root, axis="Y", segments=16)
        add_cylinder(f"HitchLockPin_{s_tag}", (hx_m + 0.125, arm_y, hz_m - 0.088), 0.014, 0.064, mats["estop_yellow"], root, axis="Y", segments=16)

    # Curved flexible black power/data umbilical conduit running from front bulkhead to attachment coupler
    add_curved_cable(
        "HitchUmbilicalCable_R",
        [
            (hx_m - 0.01, -0.05, hz_m + 0.14),
            (hx_m + 0.03, -0.07, hz_m + 0.18),
            (hx_m + 0.08, -0.06, hz_m + 0.16),
            (hx_m + 0.11, -0.04, hz_m + 0.11),
        ],
        0.011,
        mats["cable_rubber"],
        root,
    )

    return root


# ---------------------------------------------------------------------------
# Off-Road 38 cm Wheel with Deep Treads + Winter Steel Snow Chains (Preserved!)
# ---------------------------------------------------------------------------
def build_wheel_chained(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    dims = cfg["modules"]["drive_base"]["dimensions_m"]
    r_outer = float(dims["wheel_radius_m"])  # 0.19
    width = float(dims["wheel_width_m"])     # 0.11
    r_tire = r_outer - 0.010                 # 0.180 carcass + 0.010 tread lugs -> 0.190
    r_rim = r_outer * 0.54                   # 0.103

    root = bpy.data.objects.new("WheelChained", None)
    bpy.context.collection.objects.link(root)

    # Main rubber tire carcass
    add_cylinder("TireCarcass", (0.0, 0.0, 0.0), r_tire, width * 0.92, mats["rubber"], root, axis="Y", segments=36, bevel=0.018)

    # Deep-dish 5-spoke machined alloy rim
    add_cylinder("RimInnerDrum", (0.0, 0.0, 0.0), r_rim * 0.96, width * 0.62, mats["chassis_dark"], root, axis="Y", segments=28, bevel=0.002)
    for s_tag, sy in (("L", width * 0.42), ("R", -width * 0.42)):
        bm_lip = bmesh.new()
        n_lip = 32
        r_lip_mid = r_rim * 0.95
        lip_r = 0.010
        lip_loops = []
        for i in range(n_lip):
            th = i * math.tau / n_lip
            cx, cz = math.cos(th) * r_lip_mid, math.sin(th) * r_lip_mid
            rad_dir = Vector((math.cos(th), 0.0, math.sin(th)))
            y_dir = Vector((0.0, 1.0, 0.0))
            lip_loops.append([
                bm_lip.verts.new(Vector((cx, sy, cz)) + rad_dir * (math.cos(j * math.tau / 8) * lip_r) + y_dir * (math.sin(j * math.tau / 8) * lip_r))
                for j in range(8)
            ])
        for i in range(n_lip):
            a, b = lip_loops[i], lip_loops[(i + 1) % n_lip]
            for j in range(8):
                j2 = (j + 1) % 8
                bm_lip.faces.new((a[j], b[j], b[j2], a[j2]))
        _finish_mesh(f"RimLip_{s_tag}", bm_lip, mats["rim_silver"], root, smooth=True)
    for sp_i in range(5):
        ang = sp_i * math.tau / 5.0
        sx = math.cos(ang) * (r_rim * 0.54)
        sz = math.sin(ang) * (r_rim * 0.54)
        add_box(
            f"RimSpoke_{sp_i}",
            (sx, 0.0, sz),
            (r_rim * 0.80, width * 0.86, 0.024),
            mats["rim_silver"],
            root,
            rot_deg=(0.0, -math.degrees(ang), 0.0),
            bevel=0.003,
        )
    add_cylinder("HubCap", (0.0, 0.0, 0.0), r_rim * 0.36, width * 0.96, mats["graphite"], root, axis="Y", segments=24, bevel=0.004)
    add_cylinder("HubCenterBolt", (0.0, 0.0, 0.0), r_rim * 0.14, width * 1.01, mats["steel_brushed"], root, axis="Y", segments=6, bevel=0.001)
    for k in range(5):
        ang = k * math.tau / 5.0 + math.pi / 5.0
        lx = math.cos(ang) * r_rim * 0.25
        lz = math.sin(ang) * r_rim * 0.25
        add_cylinder(f"LugBolt_{k}", (lx, 0.0, lz), 0.006, width * 0.98, mats["chain_steel"], root, axis="Y", segments=6, bevel=0.001)

    # 18 sculpted knobby off-road tire tread lugs around circumference
    n_lugs = 18
    for i in range(n_lugs):
        ang = i * math.tau / n_lugs
        for side in (-1.0, 1.0):
            a_off = ang + (0.07 if side > 0 else -0.07)
            tx = math.cos(a_off) * (r_tire + 0.004)
            tz = math.sin(a_off) * (r_tire + 0.004)
            ty = side * (width * 0.24)
            pitch_deg = -math.degrees(a_off)
            add_box(
                f"TreadLug_{i}_{'L' if side > 0 else 'R'}",
                (tx, ty, tz),
                (0.016, width * 0.44, 0.026),
                mats["rubber"],
                root,
                rot_deg=(side * 16.0, pitch_deg, 0.0),
                bevel=0.002,
            )

    # Metallic winter snow chains: 2 tensioning sidewall rings + 10 diagonal steel cross-chains
    for s_tag, sy in (("SideL", width * 0.505), ("SideR", -width * 0.505)):
        bm = bmesh.new()
        n_ring = 28
        r_ring = r_outer * 0.76
        tube_r = 0.0055
        ring_loops = []
        for i in range(n_ring):
            th = i * math.tau / n_ring
            cx, cz = math.cos(th) * r_ring, math.sin(th) * r_ring
            rad_dir = Vector((math.cos(th), 0.0, math.sin(th)))
            y_dir = Vector((0.0, 1.0, 0.0))
            pts = []
            for j in range(6):
                ph = j * math.tau / 6.0
                p = Vector((cx, sy, cz)) + rad_dir * (math.cos(ph) * tube_r) + y_dir * (math.sin(ph) * tube_r)
                pts.append(bm.verts.new(p))
            ring_loops.append(pts)
        for i in range(n_ring):
            a = ring_loops[i]
            b = ring_loops[(i + 1) % n_ring]
            for j in range(6):
                j2 = (j + 1) % 6
                bm.faces.new((a[j], b[j], b[j2], a[j2]))
        _finish_mesh(f"SnowChainRing_{s_tag}", bm, mats["chain_steel"], root, smooth=True)

    n_chains = 10
    for c_i in range(n_chains):
        ang = c_i * math.tau / n_chains
        cx = math.cos(ang) * (r_outer + 0.002)
        cz = math.sin(ang) * (r_outer + 0.002)
        add_box(
            f"ChainCross_{c_i}",
            (cx, 0.0, cz),
            (0.011, width * 1.04, 0.014),
            mats["chain_steel"],
            root,
            rot_deg=(0.0, -math.degrees(ang), 20.0 * (1 if c_i % 2 == 0 else -1)),
            bevel=0.002,
        )
        for side in (-1.0, 1.0):
            rx = math.cos(ang) * (r_outer * 0.88)
            rz = math.sin(ang) * (r_outer * 0.88)
            add_box(
                f"ChainLink_{c_i}_{'L' if side > 0 else 'R'}",
                (rx, side * width * 0.51, rz),
                (0.050, 0.008, 0.010),
                mats["chain_steel"],
                root,
                rot_deg=(0.0, -math.degrees(ang), 0.0),
                bevel=0.001,
            )

    return root


# ---------------------------------------------------------------------------
# Module 2: PerceptionDeck (Squat Smooth Matte-Burgundy Yarbo Hull + Panoramic Visor + EV Side Cams)
# ---------------------------------------------------------------------------
def build_perception_deck_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("PerceptionDeckShell", None)
    bpy.context.collection.objects.link(root)

    p_cfg = cfg["modules"]["perception_deck"]
    dims = p_cfg["dimensions_m"]
    z_bot = float(dims["z_bottom"])  # 0.520
    z_roof = z_bot + 0.275           # 0.795 (~0.275 m squat automotive Yarbo silhouette!)

    # 1. Squat, Wide, Smoothly Beveled Automotive Matte-Burgundy Hull (Yarbo Core profile!)
    # Every edge >= 6.5 cm so 5-segment bevel (offset=0.020, profile=0.55) + WEIGHTED_NORMAL stays velvety smooth!
    # Stays strictly inside x <= 0.434 so FrontCamera at [0.46, +0.25, 0.725] is 100% clear,
    # and |y| <= 0.336 so EV side cameras at [0.12, +-0.34, 0.72] sit cleanly with zero occlusion!
    def _yarbo_ring(
        x_val: float,
        y_bot: float,
        y_mid: float,
        y_sh: float,
        y_top: float,
        z0: float,
        z_chine: float,
        z_sh_lo: float,
        z_hi: float,
    ) -> list[tuple[float, float, float]]:
        return [
            (x_val, -y_bot, z0),
            (x_val, y_bot, z0),
            (x_val, y_mid, z_chine),
            (x_val, y_sh, z_sh_lo),
            (x_val, y_top, z_hi),
            (x_val, -y_top, z_hi),
            (x_val, -y_sh, z_sh_lo),
            (x_val, -y_mid, z_chine),
        ]

    hull_rings = [
        # Station 0: Smoothly tapered rear tail
        _yarbo_ring(-0.440, 0.226, 0.274, 0.268, 0.210, z_bot + 0.026, 0.578, 0.722, z_roof - 0.024),
        # Station 1: Rear full-width automotive shoulder (|y| <= 0.326 so EV side lens clears Left/RightCamera at +-0.340!)
        _yarbo_ring(-0.362, 0.278, 0.326, 0.323, 0.254, z_bot + 0.006, 0.562, 0.738, z_roof),
        # Station 2: Front-roof crest right at 360 Ouster LiDAR (x=0.24)
        _yarbo_ring(0.248, 0.278, 0.326, 0.323, 0.256, z_bot + 0.006, 0.562, 0.738, z_roof),
        # Station 3: Sloped automotive hood/bonnet shoulder sweeping down toward wraparound visor
        _yarbo_ring(0.352, 0.258, 0.316, 0.310, 0.254, z_bot + 0.012, 0.570, 0.732, z_roof - 0.018),
        # Station 4: Tucked raked front nose cleanly behind unbroken wraparound panoramic visor (x=0.418)
        _yarbo_ring(0.418, 0.210, 0.254, 0.250, 0.224, z_bot + 0.042, 0.594, 0.720, z_roof - 0.041),
    ]
    add_lofted_hull(
        "BurgundyYarboHull",
        hull_rings,
        mats["crimson_red"],
        root,
        bevel=0.020,
        bevel_segments=5,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )

    # Continuous matte-black perimeter waist belt / seating gasket & sculpted dark front chin recess
    waist_rings = [
        [(-0.442, -0.258, z_bot - 0.002), (-0.442, 0.258, z_bot - 0.002), (-0.442, 0.272, z_bot + 0.024), (-0.442, -0.272, z_bot + 0.024)],
        [(-0.382, -0.312, z_bot - 0.002), (-0.382, 0.312, z_bot - 0.002), (-0.382, 0.324, z_bot + 0.028), (-0.382, -0.324, z_bot + 0.028)],
        [(0.370, -0.312, z_bot - 0.002), (0.370, 0.312, z_bot - 0.002), (0.370, 0.324, z_bot + 0.028), (0.370, -0.324, z_bot + 0.028)],
        [(0.418, -0.232, z_bot - 0.002), (0.418, 0.232, z_bot - 0.002), (0.418, 0.244, z_bot + 0.026), (0.418, -0.244, z_bot + 0.026)],
    ]
    add_lofted_hull(
        "LowerBlackTrimCollar",
        waist_rings,
        mats["chassis_dark"],
        root,
        bevel=0.005,
        bevel_segments=3,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )

    # Angled dark recessed front chin bumper inset with 4 ultrasonic bumper sensors (exact Yarbo front lower detail!)
    add_box("FrontChinInset", (0.396, 0.0, 0.562), (0.056, 0.395, 0.068), mats["chassis_dark"], root, rot_deg=(0, 16, 0), bevel=0.010, bevel_segments=3)
    add_box("FrontChinLip", (0.410, 0.0, 0.594), (0.026, 0.408, 0.010), mats["visor_trim"], root, rot_deg=(0, 12, 0), bevel=0.003)
    for cy_dot in (-0.14, -0.048, 0.048, 0.14):
        add_cylinder(f"ChinSensor_{int((cy_dot + 1.0) * 100)}", (0.422, cy_dot, 0.566), 0.0085, 0.007, mats["visor_black"], root, axis="X", segments=16)

    # Side automotive parting seam, crisp "PERCEPTION MODULE" typography, and PROMINENT EV-style Side Camera Pods!
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        # Clean vertical service-bay parting groove cleanly between lettering and EV side camera pod
        add_box(f"SidePanelSeamV_{s_tag}", (0.012, side * 0.3250, 0.648), (0.004, 0.004, 0.165), mats["crimson_dark"], root, bevel=0.001)

        # Crisp satin-white 3D embossed lettering "PERCEPTION MODULE" on lower rear burgundy flank (matching Yarbo!)
        txt_rot = (90.0, 0.0, 0.0) if side < 0 else (90.0, 0.0, 180.0)
        add_3d_text_mesh(
            f"PerceptionLabel_{s_tag}",
            "PERCEPTION MODULE",
            (-0.185, side * 0.3275, 0.614),
            txt_rot,
            0.036,
            mats["text_white"],
            root,
            extrude=0.0011,
            space_char=1.08,
            scale_x=0.72,
        )

        # PROMINENT EV-Style Recessed Side Camera Pod (`LeftCamera`/`RightCamera` at [0.12, +-0.34, 0.72], -15 deg)
        # Sculpted aerodynamic dark nacelle + glossy black optical recess + LARGE 48 mm protruding optical glass lens!
        sc_key = "left_camera" if side > 0 else "right_camera"
        sc_cfg = p_cfg["sensors"].get(sc_key, {})
        scx, scy, scz = [float(v) for v in sc_cfg.get("mount_xyz_m", [0.12, side * 0.34, 0.72])]
        sc_pitch_rad = math.radians(abs(float(sc_cfg.get("pitch_deg", -15.0))))

        # Sculpted dark-gunmetal aerodynamic EV nacelle loft hugging the burgundy flank (`|y_outer| <= 0.325`)
        y_in = side * 0.298
        y_mid_pod = side * 0.321
        y_peak = side * 0.325
        pod_rings = [
            [(scx - 0.092, y_in, scz - 0.024), (scx - 0.092, y_mid_pod * 0.992, scz - 0.018), (scx - 0.092, y_mid_pod * 0.992, scz + 0.016), (scx - 0.092, y_in, scz + 0.022)],
            [(scx - 0.044, y_in, scz - 0.038), (scx - 0.044, y_peak, scz - 0.030), (scx - 0.044, y_peak, scz + 0.024), (scx - 0.044, y_in, scz + 0.030)],
            [(scx + 0.046, y_in, scz - 0.038), (scx + 0.046, y_peak, scz - 0.030), (scx + 0.046, y_peak, scz + 0.024), (scx + 0.046, y_in, scz + 0.030)],
            [(scx + 0.084, y_in, scz - 0.026), (scx + 0.084, y_mid_pod, scz - 0.020), (scx + 0.084, y_mid_pod, scz + 0.016), (scx + 0.084, y_in, scz + 0.022)],
        ]
        if side < 0:
            pod_rings = [list(reversed(r)) for r in pod_rings]
        add_lofted_hull(
            f"SideCamPod_{s_tag}",
            pod_rings,
            mats["visor_trim"],
            root,
            bevel=0.006,
            bevel_segments=3,
            bevel_profile=0.55,
            smooth=True,
            weighted_normals=True,
        )
        # Recessed glossy smoked-black optical window backing (`|y| = 0.3225` -> strictly behind lens ring!)
        add_box(
            f"SideCamGlossWindow_{s_tag}",
            (scx + 0.002, side * 0.3225, scz - 0.002),
            (0.122, 0.005, 0.048),
            mats["visor_black"],
            root,
            bevel=0.002,
            bevel_segments=2,
        )
        # LARGE, UNMISTAKABLE multi-element EV optical camera lens sitting PROUD of the black window!
        # Convex glass crest stays at `|y| <= 0.3373 < 0.340` USD camera origin -> ZERO camera self-occlusion!
        aim_side = (0.0, side * math.cos(sc_pitch_rad), -math.sin(sc_pitch_rad))
        add_camera_lens(
            f"SideCamOptic_{s_tag}",
            (scx + 0.012, side * 0.3235, scz - 0.002),
            aim_side,
            r_bezel=0.024,
            mats=mats,
            parent=root,
            depth=0.008,
        )
        # Crisp thin cyan optical activity bar tucked behind the lens inside the EV nacelle
        add_box(
            f"SideCamAccentBar_{s_tag}",
            (scx - 0.044, side * 0.3255, scz - 0.002),
            (0.022, 0.003, 0.006),
            mats["led_cyan"],
            root,
            bevel=0.001,
        )

    # 2. Unbroken Full-Width Convex Glossy-Black Panoramic Front Sensor Mask (Visor) + 5 Crisp Lenses!
    # Wraps seamlessly outside `BurgundyYarboHull` from `-0.338` to `+0.338` with ZERO red cheek bleed-through,
    # while staying strictly inside `x <= 0.442` (`x <= 0.428` at `|y|=0.25`) -> `FrontCamera` `[0.46, +0.25, 0.725]` is 100% clear!
    def _build_curved_visor_band(
        name: str,
        profile_xy: list[tuple[float, float]],
        z_lo: float,
        z_hi: float,
        depth_in: float,
        mat: bpy.types.Material,
        *,
        bevel: float = 0.005,
        bevel_segments: int = 3,
        top_x_rake: float = -0.006,
    ) -> bpy.types.Object:
        bm_v = bmesh.new()
        rings_v = []
        for px, py in profile_xy:
            in_dir = Vector((0.20 - px, -py)).normalized()
            ix_b, iy_b = px + in_dir.x * depth_in, py + in_dir.y * depth_in
            px_t, py_t = px + top_x_rake, py * 0.990
            ix_t, iy_t = px_t + in_dir.x * depth_in, py_t + in_dir.y * depth_in
            xm = 0.5 * (px + px_t) + 0.0035 * (1.0 - min(1.0, abs(py) / 0.35))
            ym = 0.5 * (py + py_t)
            zm = 0.5 * (z_lo + z_hi)
            rings_v.append([
                bm_v.verts.new((ix_b, iy_b, z_lo)),
                bm_v.verts.new((px, py, z_lo + 0.004)),
                bm_v.verts.new((xm, ym, zm)),
                bm_v.verts.new((px_t, py_t, z_hi - 0.004)),
                bm_v.verts.new((ix_t, iy_t, z_hi)),
            ])
        for i in range(len(rings_v) - 1):
            a, b = rings_v[i], rings_v[i + 1]
            for k in range(5):
                k2 = (k + 1) % 5
                bm_v.faces.new((a[k], b[k], b[k2], a[k2]))
        bm_v.faces.new(tuple(reversed(rings_v[0])))
        bm_v.faces.new(tuple(rings_v[-1]))
        return _finish_mesh(
            name,
            bm_v,
            mat,
            root,
            bevel=bevel,
            bevel_segments=bevel_segments,
            bevel_profile=0.55,
            smooth=True,
            weighted_normals=True,
        )

    # Outer recessed satin-graphite automotive visor bezel surround (wraps flush into cheeks, ZERO side ear overhang!)
    frame_arc = [
        (0.364, -0.298),
        (0.394, -0.294),
        (0.420, -0.258),
        (0.434, -0.150),
        (0.438, 0.000),
        (0.434, 0.150),
        (0.420, 0.258),
        (0.394, 0.294),
        (0.364, 0.298),
    ]
    _build_curved_visor_band(
        "VisorRecessedFrame",
        frame_arc,
        z_lo=0.656,
        z_hi=0.744,
        depth_in=0.064,
        mat=mats["visor_trim"],
        bevel=0.005,
        bevel_segments=3,
        top_x_rake=-0.007,
    )

    # Inner wide unbroken convex glossy smoked-black panoramic optical shield (proud of recessed frame pocket!)
    glass_arc = [
        (0.372, -0.300),
        (0.398, -0.296),
        (0.423, -0.260),
        (0.437, -0.150),
        (0.441, 0.000),
        (0.437, 0.150),
        (0.423, 0.260),
        (0.398, 0.296),
        (0.372, 0.300),
    ]
    _build_curved_visor_band(
        "PanoramicSensorMask",
        glass_arc,
        z_lo=0.666,
        z_hi=0.734,
        depth_in=0.048,
        mat=mats["visor_black"],
        bevel=0.004,
        bevel_segments=3,
        top_x_rake=-0.006,
    )

    # 5 Distinct Crisp Round Glass Optical Lenses sitting cleanly ON the unbroken Panoramic Mask (`z = 0.700`):
    # (1-2) Wide-angle corner lenses (`y = +-0.232`; left corner `+0.232` = `FrontCamera` physical lens!)
    z_lens = 0.700
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        aim_corner = (math.cos(math.radians(22.0)), side * math.sin(math.radians(22.0)), -0.07)
        add_camera_lens(
            f"VisorCornerCam_{s_tag}",
            (0.422, side * 0.232, z_lens),
            aim_corner,
            r_bezel=0.0235,
            mats=mats,
            parent=root,
            depth=0.011,
        )

    # (3-4) Twin Center Stereo Depth Lenses + (5) Center ToF/IR Depth Lens inside sleek recessed center bay
    add_box("VisorCenterBayTrim", (0.435, 0.0, z_lens), (0.012, 0.215, 0.050), mats["chassis_dark"], root, bevel=0.004, bevel_segments=2)
    for dy in (-0.068, 0.068):
        c_tag = "L" if dy > 0 else "R"
        add_camera_lens(
            f"VisorStereoCam_{c_tag}",
            (0.437, dy, z_lens),
            (1.0, 0.0, -0.04),
            r_bezel=0.021,
            mats=mats,
            parent=root,
            depth=0.010,
        )
    add_camera_lens(
        "VisorCenterTofCam",
        (0.439, 0.0, z_lens),
        (1.0, 0.0, -0.04),
        r_bezel=0.015,
        mats=mats,
        parent=root,
        depth=0.009,
    )

    # 3. Sleek Thin Central LED Status Bar directly beneath the Panoramic Mask (synced with USD `LedStatusBar`!)
    add_box("LedBarHousing", (0.420, 0.0, 0.628), (0.018, 0.194, 0.019), mats["visor_trim"], root, bevel=0.003, bevel_segments=2)
    add_box("LedStatusBarVisual", (0.428, 0.0, 0.628), (0.006, 0.172, 0.010), mats["led_green"], root, bevel=0.002)

    # 4. Clean Smooth Matte-Burgundy Roof Suite (`z_roof = 0.795`, matching docs/concept_render_yarbo.jpg!):
    # (A) Front 360-deg Ouster LiDAR at `mount_xyz_m = [0.24, 0.0, 0.83]`
    lx, ly, lz = [float(v) for v in p_cfg["sensors"]["lidar_360"]["mount_xyz_m"]]
    add_cylinder("LidarMountCollar", (lx, ly, z_roof + 0.004), 0.056, 0.016, mats["visor_trim"], root, axis="Z", segments=32, bevel=0.003)
    add_cylinder("LidarLowerRing", (lx, ly, lz - 0.016), 0.049, 0.012, mats["alu_profile"], root, axis="Z", segments=36, bevel=0.002)
    add_cylinder("LidarOpticalWindow", (lx, ly, lz + 0.004), 0.047, 0.032, mats["lidar_glass"], root, axis="Z", segments=36, bevel=0.001)
    add_cylinder("LidarStatusRing", (lx, ly, lz + 0.021), 0.0482, 0.004, mats["led_green"], root, axis="Z", segments=36, bevel=0.0)
    add_cylinder("LidarTopCap", (lx, ly, lz + 0.030), 0.049, 0.016, mats["alu_profile"], root, axis="Z", segments=36, bevel=0.004)

    # (B) Twin White Mushroom RTK-GNSS Domes seated cleanly on the smooth roof plateau
    for r_tag, rx, ry in (("RearL", -0.22, 0.145), ("MidR", -0.02, -0.145)):
        add_cylinder(f"RtkGrommet_{r_tag}", (rx, ry, z_roof + 0.004), 0.026, 0.012, mats["chassis_dark"], root, axis="Z", segments=24, bevel=0.003)
        add_cylinder(f"RtkStem_{r_tag}", (rx, ry, z_roof + 0.024), 0.014, 0.038, mats["visor_trim"], root, axis="Z", segments=20, bevel=0.002)
        add_cylinder(f"RtkRing_{r_tag}", (rx, ry, z_roof + 0.043), 0.017, 0.006, mats["alu_profile"], root, axis="Z", segments=20, bevel=0.001)
        add_cylinder(f"RtkDomeBase_{r_tag}", (rx, ry, z_roof + 0.050), 0.055, 0.012, mats["gnss_white"], root, axis="Z", segments=32, radius2=0.060, bevel=0.003)
        add_sphere(f"RtkDomeCap_{r_tag}", (rx, ry, z_roof + 0.056), 0.060, mats["gnss_white"], root, scale=(1.0, 1.0, 0.38), u_seg=28, v_seg=14)

    # (C) Compact Low-Profile Orange Safety Beacon (synced with USD `SafetyBeacon` at `(-0.31, -0.125, 0.822)`)
    bx, by = -0.31, -0.125
    add_cylinder("BeaconBase", (bx, by, z_roof + 0.005), 0.030, 0.016, mats["chassis_dark"], root, axis="Z", segments=24, bevel=0.003)
    add_cylinder("BeaconDomeVisual", (bx, by, z_roof + 0.027), 0.025, 0.030, mats["led_amber"], root, axis="Z", segments=24, bevel=0.009, radius2=0.021)

    # Rear subtle cooling exhaust louver panel on back of matte-burgundy shell
    add_box("RearVentRecess", (-0.432, 0.0, 0.655), (0.016, 0.34, 0.115), mats["chassis_dark"], root, bevel=0.004)
    for k in range(4):
        add_box(f"RearVentSlat_{k}", (-0.438, 0.0, 0.616 + k * 0.026), (0.008, 0.30, 0.008), mats["panel_slate"], root, rot_deg=(0, 18, 0), bevel=0.001)

    return root


# ---------------------------------------------------------------------------
# Module 3A: Deep Purple Metallic Yarbo Snow Blower Attachment (0.92 m wide!)
# ---------------------------------------------------------------------------
def build_snow_plow_auger_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("SnowPlowAugerShell", None)
    bpy.context.collection.objects.link(root)

    snow_cfg = cfg["modules"]["attachments"]["snow_plow_auger"]
    w = float(snow_cfg["clearing_width_m"])  # 0.92
    hw = w * 0.5                             # 0.46
    ch_x, ch_y, ch_z = [float(v) for v in snow_cfg.get("chute_mount_xyz_m", [0.68, -0.22, 0.48])]

    # 1. Rear Quick-Hitch Receiver L-Frame & Drive Gearbox Housing (mates cleanly to DriveBase hitch at x=0.50..0.60)
    add_box("SnowHitchCoupler", (0.560, 0.0, 0.275), (0.072, 0.42, 0.28), mats["steel_dark"], root, bevel=0.006)
    add_box("SnowMainGearbox", (0.608, 0.0, 0.240), (0.115, 0.26, 0.23), mats["graphite"], root, bevel=0.008)

    # 2. Deep Royal-Purple Satin-Metallic Curved C-Shaped Snow Scoop Shroud (x: 0.59..0.91, z: 0.04..0.460, w=0.92 m)
    bm = bmesh.new()
    arc_xz = [
        (0.912, 0.456),
        (0.765, 0.462),
        (0.640, 0.430),
        (0.592, 0.340),
        (0.584, 0.230),
        (0.605, 0.120),
        (0.655, 0.055),
        (0.760, 0.038),
    ]
    thick = 0.020
    inner_y = hw - 0.016
    outer_pts_l, inner_pts_l = [], []
    outer_pts_r, inner_pts_r = [], []
    for px, pz in arc_xz:
        dv = Vector((0.76 - px, 0.24 - pz))
        if dv.length > 1e-6:
            dv.normalize()
        ox, oz = px - dv.x * thick, pz - dv.y * thick
        outer_pts_l.append(bm.verts.new((ox, inner_y, oz)))
        inner_pts_l.append(bm.verts.new((px, inner_y, pz)))
        outer_pts_r.append(bm.verts.new((ox, -inner_y, oz)))
        inner_pts_r.append(bm.verts.new((px, -inner_y, pz)))

    n_a = len(arc_xz)
    for i in range(n_a - 1):
        bm.faces.new((outer_pts_r[i], outer_pts_l[i], outer_pts_l[i + 1], outer_pts_r[i + 1]))
        bm.faces.new((inner_pts_l[i], inner_pts_r[i], inner_pts_r[i + 1], inner_pts_l[i + 1]))
    bm.faces.new((outer_pts_r[0], inner_pts_r[0], inner_pts_l[0], outer_pts_l[0]))
    bm.faces.new((inner_pts_r[-1], outer_pts_r[-1], outer_pts_l[-1], inner_pts_l[-1]))
    for i in range(n_a - 1):
        bm.faces.new((outer_pts_l[i], inner_pts_l[i], inner_pts_l[i + 1], outer_pts_l[i + 1]))
        bm.faces.new((inner_pts_r[i], outer_pts_r[i], outer_pts_r[i + 1], inner_pts_r[i + 1]))
    _finish_mesh(
        "ScoopCurvedShroud",
        bm,
        mats["violet_steel"],
        root,
        bevel=0.005,
        bevel_segments=3,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )

    # Folded front top structural lip flange + 6 black carriage bolts (iconic Yarbo detail!)
    add_box("ScoopTopFlange", (0.896, 0.0, 0.444), (0.036, w - 0.032, 0.042), mats["violet_steel"], root, rot_deg=(0, 8, 0), bevel=0.005)
    for b_idx, by in enumerate((-0.34, -0.20, -0.07, 0.07, 0.20, 0.34)):
        add_cylinder(f"ScoopTopBolt_{b_idx}", (0.916, by, 0.448), 0.007, 0.008, mats["chassis_dark"], root, axis="X", segments=8, bevel=0.001)

    # 3. Sculpted Contoured Side Cheek Plates (at y = +-0.46) with Diagonal Yellow-Black Hazard Stripes & Skid Shoes
    cheek_xz = [
        (0.585, 0.048),
        (0.750, 0.030),
        (0.915, 0.055),
        (0.935, 0.145),
        (0.928, 0.355),
        (0.908, 0.462),
        (0.725, 0.468),
        (0.605, 0.425),
        (0.578, 0.280),
    ]
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        bm = bmesh.new()
        y_in = side * (hw - 0.022)
        y_out = side * hw
        v_in = [bm.verts.new((px, y_in, pz)) for (px, pz) in cheek_xz]
        v_out = [bm.verts.new((px, y_out, pz)) for (px, pz) in cheek_xz]
        bm.faces.new(tuple(v_out if side > 0 else reversed(v_out)))
        bm.faces.new(tuple(reversed(v_in) if side > 0 else v_in))
        n_c = len(cheek_xz)
        for i in range(n_c):
            i2 = (i + 1) % n_c
            if side > 0:
                bm.faces.new((v_in[i], v_out[i], v_out[i2], v_in[i2]))
            else:
                bm.faces.new((v_out[i], v_in[i], v_in[i2], v_out[i2]))
        _finish_mesh(
            f"ScoopCheek_{s_tag}",
            bm,
            mats["violet_steel"],
            root,
            bevel=0.006,
            bevel_segments=3,
            bevel_profile=0.55,
            smooth=True,
            weighted_normals=True,
        )

        # Heavy black bolted lower wear skid shoe curving up the front bottom corner (matching Yarbo!)
        add_box(f"SkidShoeBottom_{s_tag}", (0.765, side * (hw - 0.008), 0.022), (0.31, 0.034, 0.028), mats["chassis_dark"], root, bevel=0.005)
        add_box(f"SkidShoeCorner_{s_tag}", (0.875, side * (hw + 0.005), 0.072), (0.095, 0.016, 0.095), mats["chassis_dark"], root, rot_deg=(0, -14, 0), bevel=0.005)
        for k_b, (bx, bz) in enumerate(((0.855, 0.055), (0.892, 0.088))):
            add_cylinder(f"SkidBolt_{s_tag}_{k_b}", (bx, side * (hw + 0.014), bz), 0.0065, 0.008, mats["steel_brushed"], root, axis="Y", segments=8)

        # Auger outer bearing hub boss with 3 perimeter bolts
        add_cylinder(f"AugerBearing_{s_tag}", (0.76, side * (hw + 0.008), 0.23), 0.044, 0.022, mats["steel_dark"], root, axis="Y", segments=24, bevel=0.003)
        add_cylinder(f"AugerBearingCap_{s_tag}", (0.76, side * (hw + 0.017), 0.23), 0.022, 0.010, mats["panel_slate"], root, axis="Y", segments=20, bevel=0.002)

        # Crisp Yellow-and-Black Diagonal Hazard Marking along the front vertical edge of BOTH cheek plates!
        add_hazard_stripe_panel(
            f"ScoopHazard_{s_tag}",
            (0.892, side * (hw + 0.004), 0.275),
            0.056,
            0.265,
            0.005,
            side,
            mats,
            root,
            num_stripes=7,
        )

    # 4. Asymmetric Off-Center Impeller Volute & Rotary Turret Collar (`chute_mount_xyz_m = [0.68, -0.22, 0.48]`)
    add_box("ImpellerVolute", (ch_x - 0.046, ch_y, 0.315), (0.128, 0.198, 0.285), mats["violet_dark"], root, bevel=0.014)
    add_cylinder("ImpellerTurret", (ch_x, ch_y, ch_z - 0.012), 0.100, 0.056, mats["violet_steel"], root, axis="Z", segments=32, bevel=0.006)
    add_cylinder("ChuteMountFlange", (ch_x, ch_y, ch_z + 0.014), 0.106, 0.018, mats["steel_dark"], root, axis="Z", segments=32, bevel=0.002)

    # 5. Low-Profile Dark Flush FloorCamera Pod on Scoop Front Lip (for `FloorCamera` at [0.94, +0.24, 0.56], -42 deg)
    fl_cfg = cfg["modules"]["perception_deck"]["sensors"]["floor_camera"]
    flx, fly, _flz = [float(v) for v in fl_cfg["mount_xyz_m"]]
    fl_pitch = abs(float(fl_cfg.get("pitch_deg", -42.0)))
    add_box("FloorCamBasePad", (flx - 0.048, fly, 0.466), (0.052, 0.062, 0.014), mats["chassis_dark"], root, bevel=0.003)
    add_box(
        "FloorCamBody",
        (flx - 0.036, fly, 0.482),
        (0.034, 0.056, 0.020),
        mats["visor_trim"],
        root,
        rot_deg=(0.0, fl_pitch, 0.0),
        bevel=0.004,
    )
    add_cylinder(
        "FloorCamLens",
        (flx - 0.022, fly, 0.476),
        0.0085,
        0.007,
        mats["lens_glass"],
        root,
        rot_deg=(0.0, 90.0 + fl_pitch, 0.0),
        segments=20,
    )

    # 6. Two Rugged Square Quad-LED Work Floodlights on Top Brackets (EXACT Yarbo signature!)
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        lx, ly, lz = 0.858, side * 0.392, 0.510
        # Compact vertical steel riser & U-bracket on scoop top
        add_box(f"HeadlightFoot_{s_tag}", (lx, ly, 0.464), (0.046, 0.056, 0.012), mats["steel_dark"], root, bevel=0.002)
        add_box(f"HeadlightStem_{s_tag}", (lx - 0.005, ly, 0.483), (0.020, 0.044, 0.032), mats["steel_dark"], root, bevel=0.002)
        # Rugged matte-black die-cast square floodlight housing
        add_box(f"HeadlightBody_{s_tag}", (lx, ly, lz), (0.048, 0.066, 0.064), mats["chassis_dark"], root, rot_deg=(0, 6, 0), bevel=0.006)
        # Cooling fins on rear of floodlight
        for f_i in range(3):
            add_box(f"HeadlightFin_{s_tag}_{f_i}", (lx - 0.025, ly, lz - 0.016 + f_i * 0.016), (0.008, 0.054, 0.006), mats["steel_dark"], root, bevel=0.001)
        # Recessed bezel + 2x2 quad bright white LED flood optics
        add_box(f"HeadlightFace_{s_tag}", (lx + 0.023, ly, lz - 0.002), (0.006, 0.054, 0.052), mats["led_white"], root, rot_deg=(0, 6, 0), bevel=0.002)
        # Thin cross-divider framing the 4 quad LED cells
        add_box(f"HeadlightGridH_{s_tag}", (lx + 0.0265, ly, lz - 0.002), (0.002, 0.054, 0.004), mats["chassis_dark"], root, rot_deg=(0, 6, 0), bevel=0.0)
        add_box(f"HeadlightGridV_{s_tag}", (lx + 0.0265, ly, lz - 0.002), (0.002, 0.004, 0.052), mats["chassis_dark"], root, rot_deg=(0, 6, 0), bevel=0.0)

    return root


def build_snow_auger(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    """Heavy open serrated spiral auger with cast-metal central reducer gearbox (pivoted at `(0, 0, 0)`)."""
    snow_cfg = cfg["modules"]["attachments"]["snow_plow_auger"]
    w = float(snow_cfg["clearing_width_m"])  # 0.92
    ch_y = float(snow_cfg.get("chute_mount_xyz_m", [0.68, -0.22, 0.48])[1])  # -0.22 m
    span = w - 0.055  # 0.865 m
    r_blade = 0.168

    root = bpy.data.objects.new("SnowAuger", None)
    bpy.context.collection.objects.link(root)

    # 1. Heavy horizontal brushed-steel main axle shaft
    add_cylinder("AugerShaft", (0.0, 0.0, 0.0), 0.028, span, mats["steel_brushed"], root, axis="Y", segments=24, bevel=0.002)

    # 2. Prominent Cast-Aluminum Central Reducer Gearbox (EXACT signature detail from docs/concept_render_yarbo.jpg!)
    add_cylinder("AugerGearboxCore", (0.0, 0.0, 0.0), 0.068, 0.072, mats["cast_alu"], root, axis="Y", segments=24, bevel=0.008)
    add_box("AugerGearboxFlange", (0.0, 0.0, 0.0), (0.148, 0.020, 0.156), mats["cast_alu"], root, bevel=0.006)
    add_cylinder("AugerGearboxCollarL", (0.0, 0.044, 0.0), 0.044, 0.022, mats["cast_alu"], root, axis="Y", segments=20, bevel=0.003)
    add_cylinder("AugerGearboxCollarR", (0.0, -0.044, 0.0), 0.044, 0.022, mats["cast_alu"], root, axis="Y", segments=20, bevel=0.003)
    # 6 perimeter steel hex bolts around cast-aluminum gearbox split flange
    for b_i in range(6):
        ang = b_i * math.tau / 6.0 + math.pi / 6.0
        bx = math.cos(ang) * 0.060
        bz = math.sin(ang) * 0.060
        add_cylinder(f"GearboxBolt_{b_i}", (bx, 0.0, bz), 0.0065, 0.028, mats["steel_dark"], root, axis="Y", segments=6, bevel=0.001)

    # 3. Powerful Open Deep-Purple/Steel Serrated Spiral Auger Ribbons flanking the central reducer!
    # Left wing (+Y: +0.065..+0.425) and Right wing (-Y: -0.065..-0.425) with aggressive ice-breaking sawtooth notches!
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        y_start = side * 0.062
        y_end = side * (span * 0.485)
        seg_len = abs(y_end - y_start)
        turns = 1.65
        n_steps = 42
        for start_i, phase0 in enumerate((0.0, math.pi)):
            bm = bmesh.new()
            r_in = 0.095  # Open-ribbon style (hollow space around shaft -> dramatic open spiral look like Yarbo!)
            thick = 0.011
            prev_ring = None
            for step in range(n_steps + 1):
                u = step / float(n_steps)
                y = y_start + (y_end - y_start) * u
                ang = phase0 + side * u * turns * math.tau
                # Pronounced sawtooth ice-breaker notches along the outer spiral rim
                tooth = 0.022 if (step % 3 == 1) else -0.006
                r_out = r_blade - 0.012 + tooth
                ca, sa = math.cos(ang), math.sin(ang)
                p_in_a = bm.verts.new((ca * r_in, y - thick * 0.5, sa * r_in))
                p_in_b = bm.verts.new((ca * r_in, y + thick * 0.5, sa * r_in))
                p_out_a = bm.verts.new((ca * r_out, y - thick * 0.5, sa * r_out))
                p_out_b = bm.verts.new((ca * r_out, y + thick * 0.5, sa * r_out))
                ring = (p_in_a, p_out_a, p_out_b, p_in_b)
                if prev_ring is not None:
                    for k in range(4):
                        k2 = (k + 1) % 4
                        bm.faces.new((prev_ring[k], prev_ring[k2], ring[k2], ring[k]))
                prev_ring = ring
            _finish_mesh(f"AugerHelix_{s_tag}_{start_i}", bm, mats["auger_violet"], root, bevel=0.001)

    # Radial steel spider struts connecting the open spiral ribbons cleanly to the steel axle
    for sp_idx, spoke_y in enumerate((-0.38, -0.24, -0.11, 0.11, 0.24, 0.38)):
        for k in range(2):
            add_box(
                f"AugerSpoke_{sp_idx}_{k}",
                (0.0, spoke_y, 0.0),
                (r_blade * 1.62, 0.012, 0.022),
                mats["steel_brushed"],
                root,
                rot_deg=(0.0, k * 90.0 + (sp_idx * 25.0), 0.0),
                bevel=0.002,
            )

    # 4 Impeller throwing paddles aligned cleanly under the off-center DischargeChute (y = -0.22 m)
    for p_i in range(4):
        ang = p_i * 90.0 + 45.0
        rad = math.radians(ang)
        px = math.cos(rad) * 0.072
        pz = math.sin(rad) * 0.072
        add_box(
            f"ImpellerPaddle_{p_i}",
            (px, ch_y, pz),
            (0.095, 0.088, 0.012),
            mats["steel_dark"],
            root,
            rot_deg=(0.0, -ang, 0.0),
            bevel=0.002,
        )

    return root


def build_snow_chute(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Sculpted Yarbo deep-purple rotating snow chute with prominent silver linear deflector actuator."""
    root = bpy.data.objects.new("DischargeChute", None)
    bpy.context.collection.objects.link(root)

    # 1. Rotary gear turntable ring at z = 0.0..0.034
    add_cylinder("ChuteTurntable", (0.0, 0.0, 0.017), 0.094, 0.034, mats["steel_dark"], root, axis="Z", segments=32, bevel=0.003)

    # 2. Sleek smoothly curved deep-purple U-channel chute neck (open forward +X, rising z = 0.028..0.415)
    bm = bmesh.new()
    u_xy = [
        (0.056, -0.056),
        (-0.028, -0.064),
        (-0.064, -0.034),
        (-0.064, 0.034),
        (-0.028, 0.064),
        (0.056, 0.056),
    ]
    wall_t = 0.011
    z_levels = [
        (0.026, 0.000, 1.05),
        (0.115, 0.005, 1.02),
        (0.215, 0.018, 0.98),
        (0.315, 0.038, 0.95),
        (0.415, 0.068, 0.92),
    ]
    rings_out, rings_in = [], []
    for z, x_shift, sc in z_levels:
        ro, ri = [], []
        for ux, uy in u_xy:
            ox, oy = ux * sc + x_shift, uy * sc
            dv = Vector((x_shift + 0.018 - ox, -oy))
            if dv.length > 1e-6:
                dv.normalize()
            ro.append(bm.verts.new((ox, oy, z)))
            ri.append(bm.verts.new((ox + dv.x * wall_t, oy + dv.y * wall_t, z)))
        rings_out.append(ro)
        rings_in.append(ri)

    n_u = len(u_xy)
    for zi in range(len(z_levels) - 1):
        for i in range(n_u - 1):
            bm.faces.new((rings_out[zi][i], rings_out[zi][i + 1], rings_out[zi + 1][i + 1], rings_out[zi + 1][i]))
            bm.faces.new((rings_in[zi][i + 1], rings_in[zi][i], rings_in[zi + 1][i], rings_in[zi + 1][i + 1]))
        bm.faces.new((rings_in[zi][0], rings_out[zi][0], rings_out[zi + 1][0], rings_in[zi + 1][0]))
        bm.faces.new((rings_out[zi][-1], rings_in[zi][-1], rings_in[zi + 1][-1], rings_out[zi + 1][-1]))
    for i in range(n_u - 1):
        bm.faces.new((rings_out[-1][i], rings_out[-1][i + 1], rings_in[-1][i + 1], rings_in[-1][i]))
        bm.faces.new((rings_in[0][i], rings_in[0][i + 1], rings_out[0][i + 1], rings_out[0][i]))
    _finish_mesh(
        "ChuteNeck",
        bm,
        mats["violet_steel"],
        root,
        bevel=0.003,
        bevel_segments=3,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )

    # 3. Seamless Articulated Upper Snow Deflector Hood — smooth curved Yarbo discharge arch!
    # Wraps cleanly down over `ChuteNeck` hinge (`z=0.398..0.415`) with ZERO gap and opens forward-upward (+18 deg)
    # at exact local nozzle mouth center `(0.175, 0.0, 0.490)` (`ChuteNozzle` in USD!), world top ~1.028 m.
    add_box("ChuteDeflectorTop", (0.102, 0.0, 0.514), (0.172, 0.128, 0.015), mats["violet_steel"], root, rot_deg=(0, -18, 0), bevel=0.004, bevel_segments=2)
    add_box("ChuteDeflectorBack", (0.024, 0.0, 0.448), (0.015, 0.124, 0.106), mats["violet_steel"], root, rot_deg=(0, 14, 0), bevel=0.003, bevel_segments=2)
    for side in (-1.0, 1.0):
        add_box(
            f"ChuteDeflectorSide_{'L' if side > 0 else 'R'}",
            (0.094, side * 0.061, 0.466),
            (0.156, 0.013, 0.118),
            mats["violet_steel"],
            root,
            rot_deg=(0, -14, 0),
            bevel=0.003,
            bevel_segments=2,
        )
    add_cylinder("ChuteHingePin", (0.048, 0.0, 0.415), 0.009, 0.148, mats["chrome"], root, axis="Y", segments=16)

    # 4. Prominent Silver Electric Linear Actuator / Hydraulic Cylinder on Chute Back (EXACT Yarbo detail!)
    add_box("ActuatorLowerClevis", (-0.074, 0.0, 0.115), (0.042, 0.044, 0.036), mats["steel_dark"], root, bevel=0.003)
    add_box("ActuatorMotorBox", (-0.100, 0.0, 0.145), (0.038, 0.042, 0.068), mats["chassis_dark"], root, rot_deg=(0, 14, 0), bevel=0.004)
    # Prominent brushed silver anodized linear actuator barrel + chrome rod reaching deflector hood clevis
    add_cylinder("ChuteActuatorBarrel", (-0.056, 0.0, 0.258), 0.019, 0.240, mats["alu_profile"], root, rot_deg=(0, 14, 0), segments=24, bevel=0.002)
    add_cylinder("ChuteActuatorCap", (-0.027, 0.0, 0.368), 0.0215, 0.018, mats["chassis_dark"], root, rot_deg=(0, 14, 0), segments=24, bevel=0.002)
    add_cylinder("ChuteActuatorRod", (-0.004, 0.0, 0.438), 0.010, 0.155, mats["chrome"], root, rot_deg=(0, 14, 0), segments=18, bevel=0.001)
    add_box("ActuatorUpperClevis", (0.022, 0.0, 0.504), (0.038, 0.036, 0.028), mats["steel_dark"], root, bevel=0.003)
    add_cylinder("ActuatorUpperPin", (0.022, 0.0, 0.504), 0.007, 0.044, mats["chrome"], root, axis="Y", segments=12)

    # Curved flexible black actuator power cable arcing cleanly down the rear of the chute
    add_curved_cable(
        "ChuteActuatorCable",
        [
            (-0.102, 0.016, 0.112),
            (-0.132, 0.024, 0.068),
            (-0.122, 0.020, 0.022),
            (-0.092, 0.010, -0.005),
        ],
        0.0065,
        mats["cable_rubber"],
        root,
    )

    return root


def build_plow_blade(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    """Hardened steel bottom scraper/cutting blade centered at `(0, 0, 0)`."""
    w = float(cfg["modules"]["attachments"]["snow_plow_auger"]["clearing_width_m"])  # 0.92
    root = bpy.data.objects.new("PlowBlade", None)
    bpy.context.collection.objects.link(root)
    add_box("CuttingEdge", (0.02, 0.0, 0.0), (0.095, w + 0.01, 0.022), mats["steel_dark"], root, rot_deg=(0, 12, 0), bevel=0.003)
    add_box("ScraperLip", (0.070, 0.0, -0.012), (0.038, w + 0.012, 0.014), mats["steel_brushed"], root, rot_deg=(0, 20, 0), bevel=0.002)
    return root


# ---------------------------------------------------------------------------
# Module 3B: Premium Yarbo-Styled Indoor Campus Vacuum Attachment (0.76 m, 35L Hopper)
# ---------------------------------------------------------------------------
def build_indoor_vacuum_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("IndoorVacuumShell", None)
    bpy.context.collection.objects.link(root)

    w = float(cfg["modules"]["attachments"]["indoor_vacuum"]["clearing_width_m"])  # 0.76

    # 1. Rear quick-hitch coupler plate (identical Yarbo quick-hitch mount at x = 0.50..0.58)
    add_box("VacHitchCoupler", (0.560, 0.0, 0.275), (0.072, 0.42, 0.28), mats["steel_dark"], root, bevel=0.006)

    # 2. Sculpted Deep-Purple Metallic Low-Profile Suction Deck (x: 0.54..0.92, w=0.76 m, z: 0.025..0.21)
    add_box("VacDeckBody", (0.740, 0.0, 0.125), (0.355, w - 0.025, 0.160), mats["violet_steel"], root, bevel=0.022, bevel_segments=3)
    add_box("VacDeckTopAccent", (0.755, 0.0, 0.204), (0.28, w - 0.14, 0.012), mats["violet_dark"], root, bevel=0.004)
    # Protective matte-black wraparound rubber bumper skirt
    add_box("VacBumperSkirt", (0.758, 0.0, 0.058), (0.380, w, 0.052), mats["rubber"], root, bevel=0.014)
    # Dry suction intake mouth & front floor squeegee
    add_box("VacSuctionNozzle", (0.805, 0.0, 0.028), (0.090, w * 0.78, 0.034), mats["chassis_dark"], root, bevel=0.004)
    # Sleek Yarbo wraparound front LED floor inspection lightbars (inside recessed dark bezel)
    add_box("VacLedBezel", (0.916, 0.0, 0.138), (0.014, 0.52, 0.036), mats["visor_trim"], root, bevel=0.004)
    for side in (-1.0, 1.0):
        add_box(f"VacFloorLed_{'L' if side > 0 else 'R'}", (0.922, side * 0.165, 0.138), (0.008, 0.155, 0.016), mats["led_white"], root, bevel=0.002)

    # 3. Low-Profile Automotive-Beveled 35L Dry Debris Hopper (top <= 0.48 m -> 100% clear of squat FrontCamera!)
    add_octagonal_hull(
        "VacHopperMain",
        (0.668, 0.0, 0.335),
        (0.280, 0.64, 0.285),
        chamfer=0.046,
        mat=mats["violet_steel"],
        parent=root,
        bevel=0.012,
        bevel_segments=4,
        bevel_profile=0.55,
        smooth=True,
        weighted_normals=True,
    )
    # Recessed dark metallic top lid + sleek brushed aluminum quick-release carry handle
    add_box("VacHopperLid", (0.668, 0.0, 0.482), (0.230, 0.44, 0.024), mats["graphite"], root, bevel=0.006)
    add_cylinder("VacTopHandleBar", (0.668, 0.0, 0.518), 0.010, 0.25, mats["alu_profile"], root, axis="Y", segments=18)
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        add_cylinder(f"VacHandlePost_{s_tag}", (0.668, side * 0.120, 0.502), 0.009, 0.032, mats["steel_dark"], root, axis="Z", segments=12)
        # Twin faceted HEPA cyclone pods flanking the 35L bin
        add_octagonal_hull(
            f"VacCyclonePod_{s_tag}",
            (0.640, side * 0.278, 0.402),
            (0.200, 0.125, 0.175),
            chamfer=0.024,
            mat=mats["violet_steel"],
            parent=root,
            bevel=0.008,
            bevel_segments=3,
            bevel_profile=0.55,
            smooth=True,
            weighted_normals=True,
        )
        # Flush dark HEPA exhaust louvers
        add_box(f"VacHepaRecess_{s_tag}", (0.640, side * 0.338, 0.404), (0.140, 0.010, 0.105), mats["chassis_dark"], root, bevel=0.002)
        for k in range(4):
            add_box(f"VacHepaLouver_{s_tag}_{k}", (0.640, side * 0.343, 0.368 + k * 0.024), (0.125, 0.008, 0.009), mats["panel_slate"], root, bevel=0.001)
        # Crisp diagonal yellow-black safety stripes matching snow attachment family language!
        add_hazard_stripe_panel(
            f"VacHazard_{s_tag}",
            (0.845, side * (w * 0.5 - 0.008), 0.135),
            0.095,
            0.044,
            0.005,
            side,
            mats,
            root,
            num_stripes=5,
        )
        # Embossed crisp white "VACUUM 35L" branding on side of hopper
        txt_rot = (90.0, 0.0, 0.0) if side < 0 else (90.0, 0.0, 180.0)
        add_3d_text_mesh(
            f"VacText_{s_tag}",
            "VACUUM 35L",
            (0.668, side * 0.322, 0.270),
            txt_rot,
            0.032,
            mats["text_white"],
            root,
            extrude=0.0010,
            space_char=1.06,
            scale_x=0.74,
        )

    # Smoked panoramic fill-level sight window + machined bezel + yellow quick-dump latch lever
    add_box("VacWindowBezel", (0.805, 0.0, 0.352), (0.018, 0.255, 0.155), mats["visor_trim"], root, bevel=0.005)
    add_box("VacSightWindow", (0.812, 0.0, 0.352), (0.010, 0.228, 0.130), mats["hopper_glass"], root, bevel=0.003)
    add_box("VacDumpLatch", (0.811, 0.0, 0.238), (0.022, 0.185, 0.024), mats["estop_yellow"], root, bevel=0.005)
    add_cylinder("VacSuctionDuct", (0.755, 0.0, 0.212), 0.062, 0.125, mats["chassis_dark"], root, rot_deg=(0, -24, 0), segments=24, bevel=0.004)

    return root


def build_side_brush(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Rotating sweeping side brush centered at Z-rotation pivot `(0, 0, 0)`."""
    root = bpy.data.objects.new("SideBrush", None)
    bpy.context.collection.objects.link(root)

    add_cylinder("BrushHub", (0.0, 0.0, 0.016), 0.060, 0.030, mats["chassis_dark"], root, axis="Z", segments=24, bevel=0.004)
    add_cylinder("BrushCap", (0.0, 0.0, 0.002), 0.028, 0.014, mats["violet_steel"], root, axis="Z", segments=16, bevel=0.002)
    for arm_i in range(3):
        ang = arm_i * math.tau / 3.0
        for t_i in range(5):
            a = ang + (t_i - 2.0) * 0.09
            bx = math.cos(a) * 0.118
            by = math.sin(a) * 0.118
            add_box(
                f"BristleTuft_{arm_i}_{t_i}",
                (bx, by, -0.016),
                (0.135, 0.015, 0.028),
                mats["brush_bristle"],
                root,
                rot_deg=(0.0, 14.0, math.degrees(a)),
                bevel=0.002,
            )
        ax = math.cos(ang) * 0.072
        ay = math.sin(ang) * 0.072
        add_box(
            f"BrushArm_{arm_i}",
            (ax, ay, 0.008),
            (0.095, 0.022, 0.014),
            mats["chassis_dark"],
            root,
            rot_deg=(0.0, 0.0, math.degrees(ang)),
            bevel=0.002,
        )
    return root


# ---------------------------------------------------------------------------
# Service Dock & Street/Campus Props (Preserved 100% for Scene Compatibility)
# ---------------------------------------------------------------------------
def build_service_dock(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Universal charging + IR sensor-deicing / hopper-dump service dock (`DOCK_WINTER` / `DOCK_CAMPUS`)."""
    root = bpy.data.objects.new("ServiceDock", None)
    bpy.context.collection.objects.link(root)

    add_box("DockPlatform", (0.0, 0.0, 0.018), (1.90, 1.45, 0.036), mats["graphite"], root, bevel=0.006)
    add_box("DockRamp", (1.08, 0.0, 0.010), (0.34, 1.40, 0.022), mats["steel_dark"], root, rot_deg=(0, 5.5, 0), bevel=0.003)
    for sy in (-0.22, 0.22):
        add_box(f"ChargePad_{'L' if sy > 0 else 'R'}", (-0.10, sy, 0.039), (0.55, 0.16, 0.008), mats["copper"], root, bevel=0.002)
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        add_box(f"GuideRail_{s_tag}", (0.05, side * 0.66, 0.085), (1.75, 0.085, 0.10), mats["hazard"], root, bevel=0.006, planar_uv=True)
        add_box(f"GantryPost_{s_tag}", (-0.78, side * 0.64, 0.92), (0.14, 0.14, 1.80), mats["graphite"], root, bevel=0.008)
        add_box(f"CanopyArm_{s_tag}", (-0.22, side * 0.64, 1.76), (1.18, 0.10, 0.10), mats["alu_profile"], root, bevel=0.005)
    add_box("DockCanopyRoof", (-0.20, 0.0, 1.84), (1.32, 1.48, 0.07), mats["graphite"], root, bevel=0.010)
    add_box("RearCabinet", (-0.82, 0.0, 0.68), (0.28, 1.16, 1.30), mats["steel_dark"], root, bevel=0.010)
    add_box("IRHeaterBar", (0.12, 0.0, 1.78), (0.14, 0.96, 0.045), mats["led_ir"], root, bevel=0.004)
    add_box("DockStatusStrip", (0.45, 0.0, 1.84), (0.025, 1.18, 0.032), mats["led_green"], root, bevel=0.003)
    return root


def build_street_lamp(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    root = bpy.data.objects.new("StreetLamp", None)
    bpy.context.collection.objects.link(root)
    add_cylinder("LampPlinth", (0.0, 0.0, 0.20), 0.18, 0.40, mats["graphite"], root, axis="Z", segments=16, radius2=0.14, bevel=0.01)
    add_cylinder("LampPole", (0.0, 0.0, 2.35), 0.085, 4.10, mats["steel_dark"], root, axis="Z", segments=20, radius2=0.055)
    add_box("LampArm", (0.42, 0.0, 4.35), (0.95, 0.08, 0.08), mats["steel_dark"], root, rot_deg=(0, -8, 0), bevel=0.006)
    add_box("LampHead", (0.82, 0.0, 4.42), (0.44, 0.24, 0.09), mats["graphite"], root, bevel=0.012)
    add_box("LampDiffuser", (0.82, 0.0, 4.37), (0.36, 0.18, 0.018), mats["led_white"], root, bevel=0.002)
    return root


def build_bench(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    root = bpy.data.objects.new("Bench", None)
    bpy.context.collection.objects.link(root)
    for lx in (-0.90, 0.0, 0.90):
        add_box(f"BenchLeg_{int(lx*10)}", (lx, 0.0, 0.22), (0.07, 0.56, 0.44), mats["graphite"], root, bevel=0.006)
        add_box(f"BenchBackSupport_{int(lx*10)}", (lx, -0.26, 0.60), (0.06, 0.06, 0.42), mats["graphite"], root, rot_deg=(-14, 0, 0), bevel=0.004)
    for side in (-1.0, 1.0):
        add_box(f"BenchArmrest_{'L' if side > 0 else 'R'}", (side * 1.04, 0.0, 0.58), (0.05, 0.54, 0.04), mats["graphite"], root, bevel=0.005)
    for i, sy in enumerate((-0.18, -0.06, 0.06, 0.18)):
        add_box(f"SeatSlat_{i}", (0.0, sy, 0.455), (2.25, 0.095, 0.036), mats["wood"], root, bevel=0.004)
    for i, (sy, sz) in enumerate(((-0.24, 0.62), (-0.27, 0.74), (-0.30, 0.85))):
        add_box(f"BackSlat_{i}", (0.0, sy, sz), (2.25, 0.032, 0.092), mats["wood"], root, rot_deg=(-14, 0, 0), bevel=0.004)
    return root


def build_planter(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    root = bpy.data.objects.new("Planter", None)
    bpy.context.collection.objects.link(root)
    add_box("PlanterWall", (0.0, 0.0, 0.26), (1.76, 1.76, 0.52), mats["granite"], root, bevel=0.025)
    add_box("PlanterRim", (0.0, 0.0, 0.53), (1.84, 1.84, 0.06), mats["granite"], root, bevel=0.012)
    add_box("PlanterSoilSnow", (0.0, 0.0, 0.50), (1.56, 1.56, 0.10), mats["snow_white"], root, bevel=0.02)
    add_cylinder("TreeTrunk", (0.0, 0.0, 0.95), 0.10, 0.95, mats["wood"], root, axis="Z", segments=12, radius2=0.07)
    for idx, (z, r_bot, h) in enumerate(((1.20, 0.72, 0.85), (1.72, 0.56, 0.78), (2.18, 0.38, 0.68), (2.56, 0.22, 0.48))):
        add_cylinder(f"PineTier_{idx}", (0.0, 0.0, z), r_bot, h, mats["pine_green"], root, axis="Z", segments=14, radius2=0.03)
        add_cylinder(f"PineSnowCap_{idx}", (0.0, 0.0, z + 0.07), r_bot * 0.86, h * 0.62, mats["snow_white"], root, axis="Z", segments=14, radius2=0.02)
    return root


def build_trash_bin(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    root = bpy.data.objects.new("TrashBin", None)
    bpy.context.collection.objects.link(root)
    add_cylinder("BinBody", (0.0, 0.0, 0.42), 0.24, 0.82, mats["graphite"], root, axis="Z", segments=20, bevel=0.01)
    add_cylinder("BinRim", (0.0, 0.0, 0.84), 0.26, 0.06, mats["alu_profile"], root, axis="Z", segments=20, bevel=0.008)
    add_cylinder("BinHood", (0.0, 0.0, 0.98), 0.25, 0.14, mats["steel_dark"], root, axis="Z", segments=20, radius2=0.14, bevel=0.01)
    return root


def build_traffic_cone(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    root = bpy.data.objects.new("TrafficCone", None)
    bpy.context.collection.objects.link(root)
    add_box("ConeBase", (0.0, 0.0, 0.028), (0.42, 0.42, 0.056), mats["rubber"], root, bevel=0.008)
    add_cylinder("ConeBody", (0.0, 0.0, 0.39), 0.165, 0.68, mats["cone_orange"], root, axis="Z", segments=24, radius2=0.038, bevel=0.004)
    add_cylinder("ConeBand1", (0.0, 0.0, 0.48), 0.102, 0.11, mats["reflective_white"], root, axis="Z", segments=24, radius2=0.082)
    add_cylinder("ConeBand2", (0.0, 0.0, 0.29), 0.138, 0.09, mats["reflective_white"], root, axis="Z", segments=24, radius2=0.122)
    return root


def build_backpack(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Realistic campus backpack (`large_obstacle` in `campus_hall`)."""
    root = bpy.data.objects.new("Backpack", None)
    bpy.context.collection.objects.link(root)
    add_box("PackMain", (0.0, 0.0, 0.22), (0.34, 0.24, 0.42), mats["fabric_navy"], root, bevel=0.055, bevel_segments=3)
    add_box("PackFrontPocket", (0.0, 0.13, 0.15), (0.26, 0.09, 0.22), mats["fabric_navy"], root, bevel=0.030, bevel_segments=2)
    add_box("PackZipAccent", (0.0, 0.178, 0.22), (0.22, 0.014, 0.024), mats["fabric_accent"], root, bevel=0.003)
    add_box("PackHandle", (0.0, 0.0, 0.455), (0.12, 0.035, 0.045), mats["rubber"], root, bevel=0.008)
    for side in (-1.0, 1.0):
        add_box(f"PackStrap_{'L' if side > 0 else 'R'}", (side * 0.09, -0.135, 0.22), (0.055, 0.032, 0.34), mats["chassis_dark"], root, bevel=0.008)
    return root


def build_snow_mound(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Organic wind-sculpted undulating 3D snow drift mesh (unit radius 1.0 m, peak height 0.26 m)."""
    root = bpy.data.objects.new("SnowMound", None)
    bpy.context.collection.objects.link(root)
    bm = bmesh.new()
    rings = 10
    segs = 28
    center_top = bm.verts.new((0.0, 0.0, 0.25))
    ring_verts = []
    for ri in range(1, rings + 1):
        u = ri / float(rings)
        rv = []
        for si in range(segs):
            th = si * math.tau / segs
            lobe = 1.0 + 0.14 * math.sin(th * 2.0 + 0.4) + 0.09 * math.cos(th * 3.0 - 0.7)
            r = u * lobe
            bell = math.cos(u * math.pi * 0.5) ** 1.35
            ridge = 0.035 * math.sin(th * 2.0 + u * 4.0) * (1.0 - u)
            z = max(0.0, 0.25 * bell + ridge) if ri < rings else 0.0
            rv.append(bm.verts.new((math.cos(th) * r, math.sin(th) * r, z)))
        ring_verts.append(rv)
    for si in range(segs):
        bm.faces.new((center_top, ring_verts[0][si], ring_verts[0][(si + 1) % segs]))
    for ri in range(rings - 1):
        a = ring_verts[ri]
        b = ring_verts[ri + 1]
        for si in range(segs):
            s2 = (si + 1) % segs
            bm.faces.new((a[si], b[si], b[s2], a[s2]))
    bm.faces.new(tuple(reversed(ring_verts[-1])))
    _finish_mesh("SnowDriftMesh", bm, mats["snow_white"], root, smooth=True)
    return root


def build_debris_cluster(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Indoor dry trash cluster (crumpled papers, coffee cup, plastic bottle) within ~0.35 m radius."""
    root = bpy.data.objects.new("DebrisCluster", None)
    bpy.context.collection.objects.link(root)
    for idx, (px, py, r) in enumerate(((-0.14, 0.08, 0.042), (0.09, -0.11, 0.036), (0.18, 0.06, 0.032), (-0.05, -0.15, 0.028))):
        add_sphere(f"Paper_{idx}", (px, py, r * 0.75), r, mats["paper_crumb"], root, scale=(1.2, 0.9, 0.7), u_seg=10, v_seg=8)
    add_cylinder("CoffeeCup", (0.04, 0.06, 0.048), 0.044, 0.12, mats["cup_brown"], root, rot_deg=(78, 12, 32), segments=16, radius2=0.030)
    add_cylinder("PlasticBottle", (-0.10, -0.05, 0.034), 0.032, 0.19, mats["bottle_cyan"], root, rot_deg=(88, 0, -28), segments=16, bevel=0.006)
    return root


# ---------------------------------------------------------------------------
# Export Helper & Full-Robot 4-View Visual QA Studio Renderer
# ---------------------------------------------------------------------------
def select_hierarchy(root_obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")

    def _rec(obj: bpy.types.Object) -> None:
        obj.select_set(True)
        for child in obj.children:
            _rec(child)

    _rec(root_obj)
    bpy.context.view_layer.objects.active = root_obj


def export_usdc(root_obj: bpy.types.Object, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    select_hierarchy(root_obj)
    bpy.ops.wm.usd_export(
        filepath=str(out_path),
        selected_objects_only=True,
        export_materials=True,
        generate_preview_surface=True,
        export_uvmaps=True,
        export_normals=True,
        export_meshes=True,
        export_lights=False,
        export_cameras=False,
        convert_scene_units="METERS",
        relative_paths=True,
    )
    print(f"Exported {out_path.name} ({out_path.stat().st_size:,} bytes)")


def _setup_studio_scene(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Create crisp neutral commercial studio cyclorama & 3-point lighting for Cycles QA renders."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 28
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.15

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.76, 0.80, 0.86, 1.0)
        bg.inputs[1].default_value = 0.62

    floor_mat = make_material("Mat_StudioFloor", (0.80, 0.83, 0.87), roughness=0.48)
    add_box("StudioFloor", (0.20, 0.0, -0.015), (9.0, 9.0, 0.03), floor_mat, None, bevel=0.0)
    grid_mat = make_material("Mat_GridLine", (0.60, 0.64, 0.70), roughness=0.70)
    for g in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        add_box(f"GridX_{g}", (g, 0.0, 0.0005), (0.006, 2.6, 0.001), grid_mat, None, bevel=0.0)
    for g in (-1.0, -0.5, 0.0, 0.5, 1.0):
        add_box(f"GridY_{g}", (0.2, g, 0.0005), (2.6, 0.006, 0.001), grid_mat, None, bevel=0.0)

    def add_area_light(
        name: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        energy: float,
        size: float,
        color: tuple[float, float, float],
    ) -> None:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    target_c = (0.22, 0.0, 0.48)
    add_area_light("KeyLight", (2.8, -2.5, 3.1), target_c, 390.0, 2.4, (1.0, 0.98, 0.96))
    add_area_light("FillLight", (-2.2, 2.6, 2.4), target_c, 190.0, 2.8, (0.86, 0.93, 1.0))
    add_area_light("RimLight", (-2.4, -1.8, 2.1), target_c, 220.0, 1.8, (0.96, 0.98, 1.0))
    add_area_light("FrontLowFill", (2.5, -0.6, 0.95), (0.55, 0.0, 0.35), 95.0, 1.6, (0.94, 0.97, 1.0))

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 42.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def _aim_camera(cam_obj: bpy.types.Object, eye: tuple[float, float, float], target: tuple[float, float, float], lens: float = 42.0) -> None:
    cam_obj.data.lens = lens
    cam_obj.location = Vector(eye)
    direction = Vector(target) - Vector(eye)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _load_png_rgb(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size[0], img.size[1]
    px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    bpy.data.images.remove(img)
    rgb = np.clip(px[::-1, :, :3] * 255.0, 0, 255).astype(np.uint8)
    return rgb


def _save_png_rgb(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb[::-1, :, :].astype(np.float32) / 255.0
    img = bpy.data.images.new("CompositeOut", width=w, height=h, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def render_robot_4views(config_name: str, title_banner: str, cfg: dict[str, Any], out_grid_path: Path) -> None:
    clear_scene()
    mats = create_material_library()
    cam_obj = _setup_studio_scene(mats)

    build_drive_base_shell(mats, cfg)
    dims = cfg["modules"]["drive_base"]["dimensions_m"]
    wb = float(dims["wheelbase_m"]) * 0.5   # 0.30
    wt = float(dims["wheel_track_m"]) * 0.5 # 0.34
    wr = float(dims["wheel_radius_m"])      # 0.19
    for w_name, wx, wy in (
        ("WheelFL", wb, wt),
        ("WheelFR", wb, -wt),
        ("WheelRL", -wb, wt),
        ("WheelRR", -wb, -wt),
    ):
        w_obj = build_wheel_chained(mats, cfg)
        w_obj.name = w_name
        w_obj.location = Vector((wx, wy, wr))

    build_perception_deck_shell(mats, cfg)

    if config_name == "snow":
        build_snow_plow_auger_shell(mats, cfg)
        auger = build_snow_auger(mats, cfg)
        auger.location = Vector((0.76, 0.0, 0.23))
        chute_xyz = cfg["modules"]["attachments"]["snow_plow_auger"].get("chute_mount_xyz_m", [0.68, -0.22, 0.48])
        chute = build_snow_chute(mats)
        chute.location = Vector((float(chute_xyz[0]), float(chute_xyz[1]), float(chute_xyz[2])))
        chute.rotation_euler = Euler((0.0, 0.0, math.radians(-26.0)), "XYZ")
        blade = build_plow_blade(mats, cfg)
        blade.location = Vector((0.72, 0.0, 0.032))
    else:
        build_indoor_vacuum_shell(mats, cfg)
        for bname, by in (("LeftSideBrush", 0.31), ("RightSideBrush", -0.31)):
            br = build_side_brush(mats)
            br.name = bname
            br.location = Vector((0.82, by, 0.045))

    center = (0.20, 0.0, 0.46)
    views = [
        ("iso_34", "ISO 3/4 VIEW (YARBO HERO)", (2.18, -1.82, 1.02), center, 45.0),
        ("front", "FRONT VIEW (+X / PANORAMIC MASK)", (2.75, 0.0, 0.56), (0.20, 0.0, 0.48), 44.0),
        ("side", "SIDE VIEW (RIGHT / EV CAM + E-STOP)", (0.20, -2.70, 0.52), (0.20, 0.0, 0.46), 45.0),
        ("top", "TOP VIEW (PLAN / ROOF SUITE)", (0.20, -0.02, 2.90), (0.20, 0.0, 0.40), 45.0),
    ]

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rendered_panels: list[tuple[str, np.ndarray]] = []
    for key, label, eye, tgt, lens in views:
        _aim_camera(cam_obj, eye, tgt, lens=lens)
        tmp_png = PREVIEW_DIR / f"_tmp_{config_name}_{key}.png"
        bpy.context.scene.render.filepath = str(tmp_png)
        bpy.ops.render.render(write_still=True)
        panel = _load_png_rgb(tmp_png)
        panel[0:32, :, :] = (panel[0:32, :, :].astype(np.float32) * 0.25 + np.array([18, 24, 34]) * 0.75).astype(np.uint8)
        _draw_text_rgb(panel, 12, 9, label, (240, 246, 255), scale=2)
        rendered_panels.append((key, panel))
        try:
            tmp_png.unlink()
        except OSError:
            pass

    ph, pw, _ = rendered_panels[0][1].shape
    banner_h = 44
    grid = np.full((banner_h + ph * 2, pw * 2, 3), (16, 20, 28), dtype=np.uint8)
    _draw_text_rgb(grid, 20, 14, title_banner, (110, 210, 255), scale=2)
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for (_, panel), (r, c) in zip(rendered_panels, positions):
        y0 = banner_h + r * ph
        x0 = c * pw
        grid[y0 : y0 + ph, x0 : x0 + pw] = panel
    grid[banner_h + ph - 1 : banner_h + ph + 1, :, :] = (40, 52, 68)
    grid[banner_h:, pw - 1 : pw + 1, :] = (40, 52, 68)

    out_grid_path.parent.mkdir(parents=True, exist_ok=True)
    _save_png_rgb(out_grid_path, grid)
    print(f"Saved 4-view preview: {out_grid_path} ({grid.shape[1]}x{grid.shape[0]})")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = json.loads(ROBOT_CFG_PATH.read_text(encoding="utf-8"))
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    asset_builders = [
        ("drive_base_shell.usdc", lambda m: build_drive_base_shell(m, cfg)),
        ("wheel_chained.usdc", lambda m: build_wheel_chained(m, cfg)),
        ("perception_deck_shell.usdc", lambda m: build_perception_deck_shell(m, cfg)),
        ("snow_plow_auger_shell.usdc", lambda m: build_snow_plow_auger_shell(m, cfg)),
        ("snow_auger.usdc", lambda m: build_snow_auger(m, cfg)),
        ("snow_chute.usdc", lambda m: build_snow_chute(m)),
        ("plow_blade.usdc", lambda m: build_plow_blade(m, cfg)),
        ("indoor_vacuum_shell.usdc", lambda m: build_indoor_vacuum_shell(m, cfg)),
        ("side_brush.usdc", lambda m: build_side_brush(m)),
        ("service_dock.usdc", lambda m: build_service_dock(m)),
        ("street_lamp.usdc", lambda m: build_street_lamp(m)),
        ("bench.usdc", lambda m: build_bench(m)),
        ("planter.usdc", lambda m: build_planter(m)),
        ("trash_bin.usdc", lambda m: build_trash_bin(m)),
        ("traffic_cone.usdc", lambda m: build_traffic_cone(m)),
        ("backpack.usdc", lambda m: build_backpack(m)),
        ("snow_mound.usdc", lambda m: build_snow_mound(m)),
        ("debris_cluster.usdc", lambda m: build_debris_cluster(m)),
    ]

    for fname, fn in asset_builders:
        clear_scene()
        mats = create_material_library()
        obj = fn(mats)
        export_usdc(obj, MESH_DIR / fname)

    render_robot_4views(
        "snow",
        "CLEANBOT S1 YARBO CORE | SNOW BLOWER (1.42 X 0.92 X 1.04 M)",
        cfg,
        PREVIEW_DIR / "cleanbot_snow_views.png",
    )
    render_robot_4views(
        "vacuum",
        "CLEANBOT S1 YARBO CORE | CAMPUS VACUUM + 35L HOPPER (0.76 M)",
        cfg,
        PREVIEW_DIR / "cleanbot_vacuum_views.png",
    )
    print("ALL BLENDER ASSETS AND 4-VIEW RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
