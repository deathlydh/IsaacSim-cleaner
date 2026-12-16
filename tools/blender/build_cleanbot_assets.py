"""Headless Blender 5.0 industrial 3D asset generator & 4-view visual QA renderer for CleanBot S1.

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" --background --python tools/blender/build_cleanbot_assets.py

Generates production-grade `.usdc` meshes under `assets/meshes/` strictly matching the
full-size campus robot dimensions in `robots/cleanbot_s1.json`:
  - Total length: 1.42 m, Snow scoop width: 0.92 m, Height: 1.04 m, Wheels: d = 0.38 m
  - V1 -> V2 aesthetic blending `docs/concept_render_proto.jpg` (40x40 extruded aluminum
    profile frame, yellow/red hardware E-STOP mushroom, strapped batteries, wheel snow chains,
    red armored sensor box, violet rotary snow scoop with serrated spiral steel auger,
    2 corner LED work headlights, tall curved discharge chute) with `docs/concept_render.jpg`
    (clean beveled commercial panels and machined details).
  - Swappable Module #2: 0.76 m violet indoor campus vacuum deck + dual side brushes + 35L hopper.
  - Service dock + street/campus props (`street_lamp`, `bench`, `planter`, `trash_bin`,
    `traffic_cone`, `backpack`, `snow_mound`, `debris_cluster`).
  - Renders 4 studio Cycles views (`front`, `side`, `iso_34`, `top`) for BOTH configurations
    into `reports/scene_preview/cleanbot_snow_views.png` and
    `reports/scene_preview/cleanbot_vacuum_views.png`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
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
        "graphite": make_material("Mat_GraphiteBlack", (0.022, 0.026, 0.032), metallic=0.48, roughness=0.38),
        "chassis_dark": make_material("Mat_ChassisDark", (0.012, 0.014, 0.018), metallic=0.28, roughness=0.48),
        "alu_profile": make_material("Mat_Alu4040", (0.64, 0.68, 0.72), metallic=0.90, roughness=0.24),
        "alu_slot": make_material("Mat_AluSlot", (0.06, 0.07, 0.09), metallic=0.65, roughness=0.45),
        "steel_brushed": make_material("Mat_SteelBrushed", (0.56, 0.59, 0.64), metallic=0.94, roughness=0.22),
        "steel_dark": make_material("Mat_SteelDark", (0.08, 0.09, 0.11), metallic=0.84, roughness=0.34),
        "chain_steel": make_material("Mat_ChainSteel", (0.78, 0.81, 0.86), metallic=0.96, roughness=0.20),
        "rubber": make_material("Mat_RubberTire", (0.014, 0.015, 0.017), metallic=0.0, roughness=0.86),
        "rim_silver": make_material("Mat_RimSilver", (0.52, 0.55, 0.60), metallic=0.88, roughness=0.25),
        "estop_yellow": make_material("Mat_EstopYellow", (0.94, 0.66, 0.01), metallic=0.05, roughness=0.30, coat=0.2),
        "estop_red": make_material("Mat_EstopRed", (0.72, 0.015, 0.012), metallic=0.05, roughness=0.24, coat=0.4),
        "battery_blue": make_material("Mat_BatteryBlue", (0.025, 0.16, 0.68), metallic=0.14, roughness=0.34),
        "crimson_red": make_material("Mat_CrimsonRed", (0.54, 0.018, 0.012), metallic=0.26, roughness=0.26, coat=0.55),
        "crimson_dark": make_material("Mat_CrimsonDark", (0.30, 0.010, 0.008), metallic=0.24, roughness=0.36),
        "violet_steel": make_material("Mat_VioletSteel", (0.14, 0.032, 0.42), metallic=0.42, roughness=0.25, coat=0.55),
        "violet_dark": make_material("Mat_VioletDark", (0.075, 0.016, 0.24), metallic=0.38, roughness=0.34),
        "lidar_glass": make_material("Mat_LidarGlass", (0.02, 0.10, 0.28), metallic=0.28, roughness=0.06, coat=0.9),
        "lens_glass": make_material("Mat_LensGlass", (0.015, 0.04, 0.09), metallic=0.18, roughness=0.04, coat=0.95),
        "led_white": make_material(
            "Mat_LedWhite", (0.98, 0.99, 1.0), roughness=0.12, emission=(0.95, 0.98, 1.0), emission_strength=6.5
        ),
        "led_cyan": make_material(
            "Mat_LedCyan", (0.06, 0.84, 1.0), roughness=0.16, emission=(0.08, 0.88, 1.0), emission_strength=4.5
        ),
        "led_amber": make_material(
            "Mat_LedAmber", (1.0, 0.56, 0.02), roughness=0.16, emission=(1.0, 0.58, 0.03), emission_strength=4.5
        ),
        "led_green": make_material(
            "Mat_LedGreen", (0.08, 0.92, 0.34), roughness=0.16, emission=(0.10, 0.95, 0.38), emission_strength=4.2
        ),
        "led_ir": make_material(
            "Mat_LedInfrared", (1.0, 0.18, 0.04), roughness=0.18, emission=(1.0, 0.22, 0.06), emission_strength=5.5
        ),
        "hazard": make_material(
            "Mat_HazardStripes",
            (0.9, 0.7, 0.05),
            roughness=0.42,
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
        "gnss_white": make_material("Mat_GnssWhite", (0.88, 0.90, 0.92), roughness=0.30),
        "hopper_glass": make_material("Mat_HopperGlass", (0.10, 0.13, 0.19), metallic=0.15, roughness=0.08, coat=0.85),
        "brush_bristle": make_material("Mat_BrushBristle", (0.16, 0.62, 0.88), metallic=0.0, roughness=0.60),
        "copper": make_material("Mat_CopperPad", (0.82, 0.42, 0.16), metallic=0.95, roughness=0.22),
        "wood": make_material("Mat_WoodSlats", (0.42, 0.24, 0.11), roughness=0.68, image_path=TEX_DIR / "wood_slats_albedo.png"),
        "granite": make_material("Mat_Granite", (0.42, 0.44, 0.47), roughness=0.74),
        "pine_green": make_material("Mat_PineGreen", (0.07, 0.20, 0.09), roughness=0.78),
        "snow_white": make_material("Mat_SnowWhite", (0.92, 0.94, 0.98), roughness=0.82),
        "cone_orange": make_material("Mat_ConeOrange", (0.94, 0.20, 0.01), roughness=0.34),
        "reflective_white": make_material("Mat_ReflectiveWhite", (0.96, 0.97, 0.98), roughness=0.22, emission=(0.8, 0.8, 0.85), emission_strength=0.25),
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
    smooth: bool = False,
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
                profile=0.5,
            )
        except RuntimeError:
            pass
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        if planar_uv:
            # Map face bounding box neatly to [0, 1] x [0, 1] for crisp decals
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


def add_alu_profile_4040(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    mats: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    width: float = 0.040,
) -> bpy.types.Object:
    """Create a 40x40 extruded aluminum profile beam with dark recessed T-slot grooves."""
    v0, v1 = Vector(p0), Vector(p1)
    diff = v1 - v0
    length = diff.length
    mid = (v0 + v1) * 0.5
    quat = diff.normalized().to_track_quat("X", "Z")
    rot_e = quat.to_euler("XYZ")

    beam = add_box(
        name,
        (mid.x, mid.y, mid.z),
        (length, width, width),
        mats["alu_profile"],
        parent,
        rot_deg=(math.degrees(rot_e.x), math.degrees(rot_e.y), math.degrees(rot_e.z)),
        bevel=0.003,
    )
    # Recessed dark T-slot stripes on sides & top/bottom for unmistakable 40x40 extrusion look
    slot_w = width * 0.24
    for sname, dy, dz, sy, sz in (
        ("SlotYPos", width * 0.502, 0.0, 0.002, slot_w),
        ("SlotYNeg", -width * 0.502, 0.0, 0.002, slot_w),
        ("SlotZPos", 0.0, width * 0.502, slot_w, 0.002),
    ):
        add_box(f"{name}_{sname}", (0.0, dy, dz), (max(0.01, length - 0.004), sy, sz), mats["alu_slot"], beam, bevel=0.0)
    return beam


def add_octagonal_hull(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    chamfer: float,
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    *,
    bevel: float = 0.008,
) -> bpy.types.Object:
    """Create a V2 chamfered armored enclosure (beveled octagonal cross-section along X)."""
    lx, ly, lz = size
    hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
    c = min(float(chamfer), hy * 0.45, hz * 0.45)

    # 8-point octagonal cross-section in YZ plane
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
    bm = bmesh.new()
    # Slight nose & tail taper for crisp V2 industrial silhouette
    rings_x = [
        (-hx, 0.90),
        (-hx + 0.06, 1.0),
        (hx - 0.07, 1.0),
        (hx, 0.88),
    ]
    ring_verts = []
    for rx, sc in rings_x:
        rv = [bm.verts.new((rx, py * sc, pz * sc)) for (py, pz) in profile_yz]
        ring_verts.append(rv)
    n_p = len(profile_yz)
    for r_i in range(len(ring_verts) - 1):
        a = ring_verts[r_i]
        b = ring_verts[r_i + 1]
        for k in range(n_p):
            k2 = (k + 1) % n_p
            bm.faces.new((a[k], b[k], b[k2], a[k2]))
    bm.faces.new(tuple(reversed(ring_verts[0])))
    bm.faces.new(tuple(ring_verts[-1]))
    obj = _finish_mesh(name, bm, mat, parent, bevel=bevel, bevel_segments=2)
    obj.location = Vector(center)
    return obj


# ---------------------------------------------------------------------------
# Module 1: DriveBase (40x40 Aluminum Frame + Armored Chassis + E-STOP + Hitch)
# ---------------------------------------------------------------------------
def build_drive_base_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("DriveBaseShell", None)
    bpy.context.collection.objects.link(root)

    dims = cfg["modules"]["drive_base"]["dimensions_m"]
    length = float(dims["length"])  # 0.98
    z_bot = float(dims["z_bottom"])  # 0.12
    height = float(dims["height"])  # 0.40
    z_top = z_bot + height  # 0.52
    hx = length * 0.5  # 0.49

    # 1. Core armored matte-graphite electronics/drivetrain tub (clears wheels at |y|>=0.285)
    add_box("ChassisCore", (0.0, 0.0, 0.30), (0.86, 0.48, 0.32), mats["graphite"], root, bevel=0.014)
    add_box("UnderbellySkid", (0.0, 0.0, 0.132), (0.82, 0.44, 0.024), mats["steel_dark"], root, bevel=0.004)
    # Angled front & rear skid ramps
    add_box("FrontSkidRamp", (0.445, 0.0, 0.175), (0.12, 0.44, 0.020), mats["steel_dark"], root, rot_deg=(0, -35, 0), bevel=0.003)
    add_box("RearSkidRamp", (-0.445, 0.0, 0.175), (0.12, 0.44, 0.020), mats["steel_dark"], root, rot_deg=(0, 35, 0), bevel=0.003)

    # 2. V2 sloped dark armored side skirts & battery bay between front/rear wheels (x = -0.10..+0.10)
    for side in (-1.0, 1.0):
        tag = "L" if side > 0 else "R"
        # Side battery bay housing protruding gently between wheels
        add_box(f"SideBay_{tag}", (-0.01, side * 0.275, 0.295), (0.20, 0.075, 0.26), mats["chassis_dark"], root, bevel=0.008)
        # Visible blue LiFePO4 battery pack tucked in bay with retention straps (V1 prototype signature!)
        add_box(f"BatteryPack_{tag}", (-0.055, side * 0.295, 0.33), (0.095, 0.055, 0.145), mats["battery_blue"], root, bevel=0.006)
        add_box(f"BatteryStrap1_{tag}", (-0.055, side * 0.324, 0.365), (0.100, 0.008, 0.018), mats["rubber"], root, bevel=0.001)
        add_box(f"BatteryStrap2_{tag}", (-0.055, side * 0.324, 0.295), (0.100, 0.008, 0.018), mats["rubber"], root, bevel=0.001)
        # Side badge plate ("БАЗА (ПРИВОД)")
        add_box(
            f"BaseLabel_{tag}",
            (-0.02, side * 0.316, 0.215),
            (0.165, 0.005, 0.052),
            mats["label_base"],
            root,
            bevel=0.001,
            planar_uv=True,
        )
        # Prominent yellow switch housing + red mushroom E-STOP button!
        estop_x = 0.055
        estop_y = side * 0.315
        estop_z = 0.345
        add_box(f"EstopBox_{tag}", (estop_x, estop_y, estop_z), (0.078, 0.055, 0.078), mats["estop_yellow"], root, bevel=0.005)
        add_cylinder(f"EstopCollar_{tag}", (estop_x, side * 0.348, estop_z), 0.017, 0.016, mats["chassis_dark"], root, axis="Y", segments=20, bevel=0.001)
        add_cylinder(f"EstopMushroom_{tag}", (estop_x, side * 0.365, estop_z), 0.026, 0.022, mats["estop_red"], root, axis="Y", segments=24, bevel=0.006)

    # 3. 40x40 Extruded Aluminum Structural Frame Deck (z = 0.48..0.52, iconic V1 detail!)
    rx0, rx1 = -hx + 0.02, hx - 0.02  # -0.47 .. +0.47
    ry = 0.335
    rz_top = z_top - 0.020  # 0.50
    rz_mid = 0.445
    # Top longitudinal & transverse 40x40 rails
    add_alu_profile_4040("FrameTopRail_L", (rx0, ry, rz_top), (rx1, ry, rz_top), mats, root)
    add_alu_profile_4040("FrameTopRail_R", (rx0, -ry, rz_top), (rx1, -ry, rz_top), mats, root)
    add_alu_profile_4040("FrameTopCross_F", (rx1 - 0.02, -ry - 0.02, rz_top), (rx1 - 0.02, ry + 0.02, rz_top), mats, root)
    add_alu_profile_4040("FrameTopCross_R", (rx0 + 0.02, -ry - 0.02, rz_top), (rx0 + 0.02, ry + 0.02, rz_top), mats, root)
    add_alu_profile_4040("FrameTopCross_M", (0.0, -ry, rz_top), (0.0, ry, rz_top), mats, root)
    # Vertical 40x40 support uprights & lower side rails connecting to core
    for ux in (-0.43, 0.0, 0.43):
        for side in (-1.0, 1.0):
            tag = f"{'L' if side > 0 else 'R'}_{int((ux + 0.5) * 10)}"
            add_alu_profile_4040(f"FramePost_{tag}", (ux, side * 0.24, 0.16), (ux, side * 0.24, rz_top), mats, root, width=0.036)
            # Corner steel L-gusset brackets
            add_box(f"FrameGusset_{tag}", (ux, side * 0.29, rz_top - 0.035), (0.038, 0.08, 0.035), mats["steel_dark"], root, bevel=0.002)
    # Recessed anodized deck plate under PerceptionDeck
    add_box("TopDeckPlate", (0.0, 0.0, rz_mid + 0.032), (0.90, 0.64, 0.014), mats["graphite"], root, bevel=0.002)

    # 4. 4WD Heavy-Duty Axle Tubes, Suspension Hub Carriers & Fender Flare Guards
    for ax_name, ax_x in (("Front", 0.30), ("Rear", -0.30)):
        add_cylinder(f"{ax_name}AxleHousing", (ax_x, 0.0, 0.19), 0.036, 0.56, mats["steel_dark"], root, axis="Y", segments=24, bevel=0.002)
        for side in (-1.0, 1.0):
            s_tag = "L" if side > 0 else "R"
            add_cylinder(f"{ax_name}HubCarrier_{s_tag}", (ax_x, side * 0.265, 0.19), 0.056, 0.050, mats["alu_profile"], root, axis="Y", segments=20, bevel=0.003)
            # Suspension shock strut from axle to frame
            add_cylinder(
                f"{ax_name}Shock_{s_tag}",
                (ax_x - 0.03 * (1 if ax_x > 0 else -1), side * 0.235, 0.33),
                0.018,
                0.24,
                mats["estop_red"],
                root,
                rot_deg=(side * 12.0, 0.0, 0.0),
                segments=16,
            )
            # Amber corner position marker LEDs on front/rear deck corners
            add_box(
                f"{ax_name}MarkerLed_{s_tag}",
                (ax_x + (0.175 if ax_x > 0 else -0.175), side * 0.352, rz_top),
                (0.045, 0.010, 0.018),
                mats["led_amber"],
                root,
                bevel=0.002,
            )

    # 5. Rear Industrial Bumper, Power Port & Red Taillight Bar
    add_box("RearBumper", (-0.485, 0.0, 0.29), (0.045, 0.56, 0.15), mats["graphite"], root, bevel=0.008)
    add_box("RearHazardBar", (-0.509, 0.0, 0.25), (0.008, 0.44, 0.045), mats["hazard"], root, bevel=0.001, planar_uv=True)
    for side in (-1.0, 1.0):
        add_box(f"RearTaillight_{'L' if side > 0 else 'R'}", (-0.509, side * 0.19, 0.335), (0.012, 0.09, 0.024), mats["estop_red"], root, bevel=0.002)

    # 6. Heavy-Duty Front Quick-Hitch & Dual Hydraulic Lift Linkage ([0.50, 0.0, 0.28])
    hx_m, hy_m, hz_m = cfg["modules"]["drive_base"]["front_hitch_xyz_m"]
    add_box("QuickHitchPlate", (hx_m - 0.01, hy_m, hz_m + 0.02), (0.036, 0.40, 0.26), mats["steel_dark"], root, bevel=0.005)
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        # Lower & upper twin quick-hitch parallel arms
        add_box(f"HitchLowerArm_{s_tag}", (hx_m + 0.045, side * 0.15, hz_m - 0.075), (0.15, 0.032, 0.038), mats["steel_dark"], root, rot_deg=(0, 8, 0), bevel=0.003)
        add_box(f"HitchUpperArm_{s_tag}", (hx_m + 0.045, side * 0.15, hz_m + 0.085), (0.14, 0.028, 0.032), mats["steel_dark"], root, rot_deg=(0, -6, 0), bevel=0.003)
        # Hydraulic lift piston cylinder (black barrel + bright chrome rod)
        add_cylinder(f"HitchHydroBarrel_{s_tag}", (hx_m - 0.01, side * 0.10, hz_m + 0.115), 0.020, 0.15, mats["chassis_dark"], root, rot_deg=(0, 52, 0), segments=18)
        add_cylinder(f"HitchHydroRod_{s_tag}", (hx_m + 0.05, side * 0.10, hz_m + 0.065), 0.011, 0.11, mats["chain_steel"], root, rot_deg=(0, 52, 0), segments=16)
        # Quick-lock clevis pins
        add_cylinder(f"HitchPin_{s_tag}", (hx_m + 0.095, side * 0.15, hz_m - 0.08), 0.014, 0.06, mats["estop_yellow"], root, axis="Y", segments=16)

    return root


# ---------------------------------------------------------------------------
# Off-Road 38 cm Wheel with Deep Treads + Winter Steel Snow Chains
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

    # Deep-dish 5-spoke silver alloy rim (dark inner drum + outer silver lip + 5 bold spokes + chrome lugs!)
    add_cylinder("RimInnerDrum", (0.0, 0.0, 0.0), r_rim * 0.96, width * 0.62, mats["chassis_dark"], root, axis="Y", segments=28, bevel=0.002)
    # Outer silver rim bead ring on both sides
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
    # 5 bold sculpted alloy spokes spanning both sides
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

    # 18 sculpted knobby off-road tire tread lugs around circumference (alternating chevron pairs)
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

    # Metallic winter snow chains: 2 tensioning sidewall rings + 10 diagonal steel cross-chains!
    for s_tag, sy in (("SideL", width * 0.505), ("SideR", -width * 0.505)):
        bm = bmesh.new()
        n_ring = 28
        r_ring = r_outer * 0.76
        tube_r = 0.0055
        # Build clean polygonal torus ring around Y axis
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
        # Diagonal cross-chain bar across tread + sidewall radial tension link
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
# Module 2: PerceptionDeck (Red Armored Box + 360 LiDAR + Heated Cameras + LED)
# ---------------------------------------------------------------------------
def build_perception_deck_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("PerceptionDeckShell", None)
    bpy.context.collection.objects.link(root)

    p_cfg = cfg["modules"]["perception_deck"]
    dims = p_cfg["dimensions_m"]
    length = float(dims["length"])  # 0.88
    width = float(dims["width"])    # 0.66
    height = float(dims["height"])  # 0.34
    z_bot = float(dims["z_bottom"]) # 0.52
    zc = z_bot + height * 0.5       # 0.69

    # 1. Four black vibration-isolator feet seating PerceptionDeck cleanly onto the 40x40 frame
    for fx in (-0.34, 0.34):
        for fy in (-0.27, 0.27):
            add_cylinder(f"IsoMount_{int(fx*10)}_{int(fy*10)}", (fx, fy, z_bot + 0.008), 0.032, 0.022, mats["rubber"], root, axis="Z", segments=16)

    # 2. Main V2 chamfered armored crimson enclosure
    add_octagonal_hull(
        "RedArmoredHull",
        (0.0, 0.0, zc),
        (length, width, height - 0.02),
        chamfer=0.068,
        mat=mats["crimson_red"],
        parent=root,
        bevel=0.008,
    )

    # Lower dark aluminum skid trim skirt around bottom of red box
    add_box("LowerBezelSkirt", (0.0, 0.0, z_bot + 0.028), (length * 0.94, width * 0.95, 0.044), mats["graphite"], root, bevel=0.006)

    # 3. Recessed black front sensor grille & optical bay (matches concept_render.jpg + proto)
    add_box("FrontSensorBay", (length * 0.485, 0.0, zc - 0.02), (0.045, 0.42, 0.16), mats["chassis_dark"], root, bevel=0.005)
    # Cooling fins inside front bay
    for k in range(-3, 4):
        add_box(f"FrontGrilleFin_{k}", (length * 0.506, k * 0.038, zc - 0.02), (0.012, 0.010, 0.115), mats["steel_dark"], root, bevel=0.001)

    # 4. Side recessed maintenance doors, black latches, flush side cameras, hazard stripes & badges
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        # Side dark panel seam / latch housings (positioned clear of x=0.12 side camera bay!)
        add_box(f"SideLatch1_{s_tag}", (-0.24, side * (width * 0.495), zc + 0.01), (0.062, 0.016, 0.11), mats["chassis_dark"], root, bevel=0.003)
        add_box(f"SideLatch2_{s_tag}", (-0.04, side * (width * 0.495), zc + 0.01), (0.062, 0.016, 0.11), mats["chassis_dark"], root, bevel=0.003)
        # Side hazard warning strip
        add_box(
            f"SideHazard_{s_tag}",
            (-0.04, side * (width * 0.498), z_bot + 0.072),
            (0.24, 0.006, 0.032),
            mats["hazard"],
            root,
            bevel=0.001,
            planar_uv=True,
        )
        # Sensor badge plate ("АНАЛИЗАТОР / SENSORS"), tucked cleanly ahead of flush side camera
        add_box(
            f"SensorLabel_{s_tag}",
            (0.29, side * (width * 0.496), zc + 0.005),
            (0.155, 0.006, 0.064),
            mats["label_sensors"],
            root,
            bevel=0.001,
            planar_uv=True,
        )
        # Side RGB status bar indicator
        add_box(f"SideStatusLed_{s_tag}", (0.29, side * (width * 0.48), zc + 0.088), (0.105, 0.012, 0.014), mats["led_cyan"], root, bevel=0.002)

        # Flush Side Camera housing embedded into left/right bevel & side wall at [0.12, ±0.34, 0.72] (-15 deg down)
        sc_key = "left_camera" if side > 0 else "right_camera"
        sc_cfg = p_cfg["sensors"].get(sc_key, {})
        scx, scy, scz = sc_cfg.get("mount_xyz_m", [0.12, side * 0.34, 0.72])
        sc_pitch = abs(float(sc_cfg.get("pitch_deg", -15.0)))
        # Recessed matte-graphite bezel embedded flush in side armor (stops inside |y|=0.335, behind cam origin ±0.34)
        add_box(
            f"SideCamBezel_{s_tag}",
            (scx, side * (width * 0.489), scz + 0.018),
            (0.084, 0.026, 0.086),
            mats["chassis_dark"],
            root,
            bevel=0.004,
        )
        # Flush upper chamfer fairing fused seamlessly from bezel top into the 45-deg octagonal roof bevel
        add_box(
            f"SideCamChamferCowl_{s_tag}",
            (scx, side * (width * 0.468), scz + 0.056),
            (0.082, 0.036, 0.028),
            mats["chassis_dark"],
            root,
            rot_deg=(side * 45.0, 0.0, 0.0),
            bevel=0.003,
        )
        # Machined brushed-aluminum lens ring & recessed wide-angle optical glass aimed outward & -15 deg down
        lens_rot_x = 90.0 - side * sc_pitch
        add_cylinder(
            f"SideCamRing_{s_tag}",
            (scx, side * (abs(scy) - 0.010), scz),
            0.021,
            0.010,
            mats["alu_profile"],
            root,
            rot_deg=(lens_rot_x, 0.0, 0.0),
            segments=24,
            bevel=0.002,
        )
        add_cylinder(
            f"SideCamLens_{s_tag}",
            (scx, side * (abs(scy) - 0.008), scz),
            0.015,
            0.008,
            mats["lens_glass"],
            root,
            rot_deg=(lens_rot_x, 0.0, 0.0),
            segments=24,
            bevel=0.001,
        )
        # Subtle cyan optical-heater indicator dot right beside the side lens
        add_box(
            f"SideCamStatusDot_{s_tag}",
            (scx - 0.026, side * (abs(scy) - 0.008), scz + 0.024),
            (0.008, 0.006, 0.008),
            mats["led_cyan"],
            root,
            bevel=0.001,
        )

    # Front nose badge plate
    add_box("FrontSensorLabel", (length * 0.48, 0.0, zc + 0.095), (0.006, 0.24, 0.056), mats["label_sensors"], root, rot_deg=(0, -14, 0), bevel=0.001, planar_uv=True)

    # 5. Top anodized compute deck plate + CNC heatsink + GNSS dome + RTK whip antenna + corner cameras
    z_roof = z_bot + height - 0.005  # ~0.855
    add_box("TopEquipmentPlate", (-0.02, 0.0, z_roof), (0.72, 0.46, 0.016), mats["graphite"], root, bevel=0.003)
    # Compute heatsink fins
    for i in range(7):
        add_box(f"ComputeFin_{i}", (-0.16 + i * 0.024, 0.0, z_roof + 0.018), (0.009, 0.16, 0.024), mats["alu_profile"], root, bevel=0.001)
    # GNSS ceramic puck & RTK vertical antenna
    add_cylinder("GnssPuck", (-0.06, -0.15, z_roof + 0.018), 0.045, 0.024, mats["gnss_white"], root, axis="Z", segments=24, bevel=0.005)
    add_cylinder("RtkBase", (0.04, 0.15, z_roof + 0.020), 0.018, 0.032, mats["steel_dark"], root, axis="Z", segments=16)
    add_cylinder("RtkAntenna", (0.04, 0.15, z_roof + 0.105), 0.006, 0.165, mats["chassis_dark"], root, axis="Z", segments=12, radius2=0.004)
    # Rear auxiliary perception camera pod (matching concept_render_proto.jpg)
    add_box("RearAuxCamPod", (-0.34, 0.14, z_roof + 0.028), (0.070, 0.085, 0.044), mats["chassis_dark"], root, bevel=0.005)
    add_cylinder("RearAuxCamLens", (-0.376, 0.14, z_roof + 0.028), 0.014, 0.012, mats["lens_glass"], root, axis="X", segments=18)

    # 6. 360-deg Ouster/Velodyne LiDAR Turret at mount_xyz_m [0.24, 0.0, 0.92]
    lx, ly, lz = p_cfg["sensors"]["lidar_360"]["mount_xyz_m"]
    add_cylinder("LidarPedestal", (lx, ly, z_roof + 0.022), 0.046, 0.036, mats["steel_dark"], root, axis="Z", segments=28, bevel=0.003)
    add_cylinder("LidarBaseRing", (lx, ly, lz - 0.026), 0.052, 0.018, mats["alu_profile"], root, axis="Z", segments=32, bevel=0.002)
    add_cylinder("LidarOpticalWindow", (lx, ly, lz), 0.049, 0.038, mats["lidar_glass"], root, axis="Z", segments=36, bevel=0.001)
    add_cylinder("LidarTopCap", (lx, ly, lz + 0.028), 0.052, 0.018, mats["alu_profile"], root, axis="Z", segments=32, bevel=0.004)
    # Glowing cyan LiDAR accent ring
    add_cylinder("LidarStatusRing", (lx, ly, lz + 0.019), 0.0525, 0.005, mats["led_cyan"], root, axis="Z", segments=32, bevel=0.0)

    # 7. Low-Profile Corner Roof RealSense D455 (`FrontCamera` at [0.46, +0.26, 0.86], pitch -20 deg, NO tall mast!)
    fc_cfg = p_cfg["sensors"]["front_camera"]
    fcx, fcy, fcz = [float(v) for v in fc_cfg["mount_xyz_m"]]
    fc_pitch = abs(float(fc_cfg.get("pitch_deg", -20.0)))
    # Integrated low-profile machined corner plinth sitting cleanly inside the red roof bevel (behind camera origin x=0.46)
    add_box(
        "FrontCamRoofSaddle",
        (fcx - 0.084, fcy - 0.034, z_roof - 0.010),
        (0.092, 0.112, 0.044),
        mats["graphite"],
        root,
        bevel=0.006,
    )
    add_box(
        "FrontCamNeckSupport",
        (fcx - 0.052, fcy - 0.010, z_roof - 0.002),
        (0.044, 0.096, 0.042),
        mats["chassis_dark"],
        root,
        rot_deg=(0.0, 12.0, 0.0),
        bevel=0.004,
    )
    # Compact Intel RealSense D455 stereo bar (front face sits ~1.5 cm behind USD camera origin x=0.46!)
    pod_x = fcx - 0.044
    pod_z = fcz + 0.006
    add_box(
        "FrontCamBody",
        (pod_x, fcy, pod_z),
        (0.044, 0.116, 0.032),
        mats["chassis_dark"],
        root,
        rot_deg=(0.0, fc_pitch, 0.0),
        bevel=0.005,
    )
    add_box(
        "FrontCamFrontPlate",
        (pod_x + 0.020, fcy, pod_z - 0.007),
        (0.008, 0.104, 0.024),
        mats["alu_profile"],
        root,
        rot_deg=(0.0, fc_pitch, 0.0),
        bevel=0.002,
    )
    # Sleek low-profile heated crimson rain/snow brow hood (stops at x <= 0.445, zero lens occlusion!)
    add_box(
        "FrontCamVisor",
        (pod_x + 0.005, fcy, pod_z + 0.018),
        (0.052, 0.122, 0.007),
        mats["crimson_red"],
        root,
        rot_deg=(0.0, fc_pitch, 0.0),
        bevel=0.002,
    )
    for dy in (-0.034, 0.0, 0.034):
        add_cylinder(
            f"FrontCamLens_{int(round(dy * 1000))}",
            (pod_x + 0.023, fcy + dy, pod_z - 0.008),
            0.0095,
            0.008,
            mats["lens_glass"],
            root,
            rot_deg=(0.0, 90.0 + fc_pitch, 0.0),
            segments=20,
        )
    add_box(
        "FrontCamHeaterLed",
        (pod_x + 0.022, fcy + 0.046, pod_z - 0.006),
        (0.006, 0.007, 0.007),
        mats["led_cyan"],
        root,
        rot_deg=(0.0, fc_pitch, 0.0),
        bevel=0.001,
    )

    # 8. Front Upper LedStatusBar housing & Top Rear SafetyBeacon mount
    add_box("LedBarHousing", (0.425, 0.0, z_roof - 0.025), (0.036, 0.34, 0.026), mats["chassis_dark"], root, bevel=0.004)
    add_box("LedStatusBarVisual", (0.442, 0.0, z_roof - 0.025), (0.010, 0.30, 0.016), mats["led_cyan"], root, bevel=0.002)
    add_cylinder("BeaconBase", (-0.30, 0.0, z_roof + 0.018), 0.042, 0.028, mats["chassis_dark"], root, axis="Z", segments=24, bevel=0.003)
    add_cylinder("BeaconDomeVisual", (-0.30, 0.0, z_roof + 0.052), 0.034, 0.046, mats["led_amber"], root, axis="Z", segments=24, bevel=0.012, radius2=0.028)

    return root


# ---------------------------------------------------------------------------
# Module 3A: Snow Plow + Rotary Auger Attachment (Priority #1, 0.92 m wide!)
# ---------------------------------------------------------------------------
def build_snow_plow_auger_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("SnowPlowAugerShell", None)
    bpy.context.collection.objects.link(root)

    w = float(cfg["modules"]["attachments"]["snow_plow_auger"]["clearing_width_m"])  # 0.92
    hw = w * 0.5  # 0.46

    # 1. Rear quick-hitch coupler L-frame (mates seamlessly to DriveBase hitch at [0.50, 0.0, 0.28])
    add_box("SnowHitchCoupler", (0.555, 0.0, 0.28), (0.065, 0.42, 0.28), mats["steel_dark"], root, bevel=0.005)
    add_box("SnowGearbox", (0.605, 0.0, 0.24), (0.11, 0.26, 0.22), mats["graphite"], root, bevel=0.008)

    # 2. Curved heavy-gauge violet steel snow scoop shroud (x: 0.60..0.90, z: 0.04..0.47, width 0.92 m!)
    bm = bmesh.new()
    # Curved C-shaped scoop profile in XZ plane (10 arc points from top front lip -> curved back -> bottom rear)
    arc_xz = [
        (0.905, 0.465),
        (0.760, 0.470),
        (0.640, 0.435),
        (0.595, 0.340),
        (0.585, 0.230),
        (0.605, 0.125),
        (0.655, 0.058),
        (0.755, 0.040),
    ]
    thick = 0.020
    # Create extruded curved shell spanning y in [-hw + 0.015, +hw - 0.015]
    inner_y = hw - 0.015
    outer_pts_l, inner_pts_l = [], []
    outer_pts_r, inner_pts_r = [], []
    for i, (px, pz) in enumerate(arc_xz):
        # Compute inward normal toward scoop center (0.76, 0.24)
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
        # Outer back/top face
        bm.faces.new((outer_pts_r[i], outer_pts_l[i], outer_pts_l[i + 1], outer_pts_r[i + 1]))
        # Inner scoop cavity face
        bm.faces.new((inner_pts_l[i], inner_pts_r[i], inner_pts_r[i + 1], inner_pts_l[i + 1]))
    # Cap top-front lip and bottom-front lip
    bm.faces.new((outer_pts_r[0], inner_pts_r[0], inner_pts_l[0], outer_pts_l[0]))
    bm.faces.new((inner_pts_r[-1], outer_pts_r[-1], outer_pts_l[-1], inner_pts_l[-1]))
    # Side edges of shell
    for i in range(n_a - 1):
        bm.faces.new((outer_pts_l[i], inner_pts_l[i], inner_pts_l[i + 1], outer_pts_l[i + 1]))
        bm.faces.new((inner_pts_r[i], outer_pts_r[i], outer_pts_r[i + 1], inner_pts_r[i + 1]))
    _finish_mesh("ScoopCurvedShroud", bm, mats["violet_steel"], root, bevel=0.004, bevel_segments=2)

    # 3. Heavy Flanged Side Cheek Plates (at y = ±0.452) with sculpted snow-cutter forward edge!
    cheek_xz = [
        (0.585, 0.045),
        (0.750, 0.032),
        (0.922, 0.055),
        (0.930, 0.165),
        (0.915, 0.365),
        (0.895, 0.472),
        (0.720, 0.476),
        (0.605, 0.430),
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
        _finish_mesh(f"ScoopCheek_{s_tag}", bm, mats["violet_steel"], root, bevel=0.004, bevel_segments=2)

        # Heavy black hardened steel bottom skid shoe (wear runner)
        add_box(f"SkidShoe_{s_tag}", (0.76, side * (hw - 0.010), 0.022), (0.30, 0.032, 0.028), mats["steel_dark"], root, bevel=0.005)
        # Auger outer bearing hub boss on cheek plate
        add_cylinder(f"AugerBearing_{s_tag}", (0.76, side * (hw + 0.008), 0.23), 0.042, 0.024, mats["steel_dark"], root, axis="Y", segments=20, bevel=0.003)
        # Yellow/black safety stripe accent + Cyrillic decal ("СНЕГООЧИСТИТЕЛЬ")
        add_box(
            f"ScoopHazard_{s_tag}",
            (0.86, side * (hw + 0.003), 0.15),
            (0.055, 0.005, 0.17),
            mats["hazard"],
            root,
            bevel=0.001,
            planar_uv=True,
        )
        add_box(
            f"ScoopLabel_{s_tag}",
            (0.73, side * (hw + 0.003), 0.365),
            (0.21, 0.005, 0.068),
            mats["label_snow"],
            root,
            bevel=0.001,
            planar_uv=True,
        )

    # 4. Asymmetric Off-Center Impeller Volute & Turret Collar (DischargeChute at [0.68, -0.22, 0.48])
    snow_cfg = cfg["modules"]["attachments"]["snow_plow_auger"]
    ch_x, ch_y, ch_z = [float(v) for v in snow_cfg.get("chute_mount_xyz_m", [0.68, -0.22, 0.48])]
    add_box("ImpellerVolute", (ch_x - 0.052, ch_y, 0.315), (0.125, 0.195, 0.275), mats["violet_dark"], root, bevel=0.012)
    add_cylinder("ImpellerTurret", (ch_x, ch_y, ch_z - 0.012), 0.098, 0.052, mats["violet_dark"], root, axis="Z", segments=32, bevel=0.005)
    add_cylinder("ChuteMountFlange", (ch_x, ch_y, ch_z + 0.014), 0.104, 0.016, mats["steel_dark"], root, axis="Z", segments=32, bevel=0.002)

    # 5. Low-Profile Front-Lip Heated FloorCamera Visor Pod (for `FloorCamera` at [0.94, +0.24, 0.56], pitch -42 deg)
    # Kept sleek & flush on the purple scoop front lip (z <= 0.515) so it never protrudes into FrontCamera's view!
    fl_cfg = cfg["modules"]["perception_deck"]["sensors"]["floor_camera"]
    flx, fly, _flz = [float(v) for v in fl_cfg["mount_xyz_m"]]
    fl_pitch = abs(float(fl_cfg.get("pitch_deg", -42.0)))
    add_box("FloorCamBasePad", (flx - 0.048, fly, 0.478), (0.056, 0.068, 0.018), mats["steel_dark"], root, bevel=0.003)
    add_box(
        "FloorCamBody",
        (flx - 0.036, fly, 0.496),
        (0.036, 0.060, 0.022),
        mats["chassis_dark"],
        root,
        rot_deg=(0.0, fl_pitch, 0.0),
        bevel=0.004,
    )
    add_box(
        "FloorCamVisor",
        (flx - 0.030, fly, 0.508),
        (0.040, 0.064, 0.005),
        mats["violet_dark"],
        root,
        rot_deg=(0.0, fl_pitch, 0.0),
        bevel=0.002,
    )
    add_cylinder(
        "FloorCamLens",
        (flx - 0.022, fly, 0.490),
        0.0085,
        0.007,
        mats["lens_glass"],
        root,
        rot_deg=(0.0, 90.0 + fl_pitch, 0.0),
        segments=20,
    )

    # 6. Two Top-Corner LED Work Headlights (signature detail from concept_render_proto.jpg & concept_render.jpg!)
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        lx, ly, lz = 0.845, side * 0.390, 0.515
        # Mounting U-bracket
        add_box(f"HeadlightBracket_{s_tag}", (lx, ly, lz - 0.034), (0.044, 0.068, 0.026), mats["steel_dark"], root, bevel=0.002)
        # Finned black aluminum lamp body
        add_box(f"HeadlightBody_{s_tag}", (lx, ly, lz), (0.058, 0.082, 0.062), mats["chassis_dark"], root, rot_deg=(0, 8, 0), bevel=0.005)
        # Bright glowing white LED lens face
        add_box(f"HeadlightLens_{s_tag}", (lx + 0.030, ly, lz - 0.003), (0.008, 0.068, 0.048), mats["led_white"], root, rot_deg=(0, 8, 0), bevel=0.002)

    return root


def build_snow_auger(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    """Serrated steel helical rotary auger centered at its Y-rotation pivot `(0, 0, 0)`."""
    snow_cfg = cfg["modules"]["attachments"]["snow_plow_auger"]
    w = float(snow_cfg["clearing_width_m"])  # 0.92
    ch_y = float(snow_cfg.get("chute_mount_xyz_m", [0.68, -0.22, 0.48])[1])  # -0.22 m asymmetric impeller
    span = w - 0.06  # 0.86 m
    r_blade = 0.165

    root = bpy.data.objects.new("SnowAuger", None)
    bpy.context.collection.objects.link(root)

    # Heavy horizontal brushed steel main axle shaft
    add_cylinder("AugerShaft", (0.0, 0.0, 0.0), 0.030, span, mats["steel_brushed"], root, axis="Y", segments=24, bevel=0.002)

    # 4 serrated spiral steel auger flighting helices feeding snow directly into the off-center impeller at y = ch_y!
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        y_start = ch_y + side * 0.068
        y_end = side * (span * 0.48)
        seg_len = abs(y_end - y_start)
        turns = max(0.55, seg_len * 3.8)
        n_steps = max(14, int(round(turns * 24)))
        for start_i, phase0 in enumerate((0.0, math.pi)):
            bm = bmesh.new()
            r_in = 0.032
            thick = 0.009
            prev_ring = None
            for step in range(n_steps + 1):
                u = step / float(n_steps)
                y = y_start + (y_end - y_start) * u
                ang = phase0 + side * u * turns * math.tau
                # Sawtooth/serrated ice-breaking teeth along outer auger edge!
                tooth = 0.020 if (step % 3 == 1) else 0.0
                r_out = r_blade - 0.015 + tooth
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
            _finish_mesh(f"AugerHelix_{s_tag}_{start_i}", bm, mats["steel_brushed"], root, bevel=0.001)

    # Rigid steel reinforcement spider spokes tying helices to axle
    for sp_idx, spoke_y in enumerate((-0.36, -0.02, 0.16, 0.34)):
        for k in range(2):
            add_box(
                f"AugerSpoke_{sp_idx}_{k}",
                (0.0, spoke_y, 0.0),
                (r_blade * 1.65, 0.012, 0.024),
                mats["steel_dark"],
                root,
                rot_deg=(0.0, k * 90.0, 0.0),
                bevel=0.002,
            )

    # 4 Impeller throwing paddles aligned cleanly under the off-center DischargeChute (y = -0.22 m)
    for p_i in range(4):
        ang = p_i * 90.0
        rad = math.radians(ang)
        px = math.cos(rad) * 0.085
        pz = math.sin(rad) * 0.085
        add_box(
            f"ImpellerPaddle_{p_i}",
            (px, ch_y, pz),
            (0.112, 0.098, 0.014),
            mats["steel_dark"],
            root,
            rot_deg=(0.0, -ang, 0.0),
            bevel=0.002,
        )

    return root


def build_snow_chute(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Compact rotating violet snow discharge chute centered at Z-rotation pivot `(0, 0, 0)`."""
    root = bpy.data.objects.new("DischargeChute", None)
    bpy.context.collection.objects.link(root)

    # Compact rotary gear turntable ring at z = 0.0..0.034
    add_cylinder("ChuteTurntable", (0.0, 0.0, 0.017), 0.092, 0.034, mats["steel_dark"], root, axis="Z", segments=32, bevel=0.003)

    # Compact curved U-channel violet steel chute neck (open forward +X, rising z = 0.028..0.395)
    bm = bmesh.new()
    # Sleek compact U-channel profile (~22% slimmer cross-section to preserve camera sightlines)
    u_xy = [
        (0.052, -0.056),
        (-0.035, -0.062),
        (-0.064, -0.033),
        (-0.064, 0.033),
        (-0.035, 0.062),
        (0.052, 0.056),
    ]
    wall_t = 0.011
    z_levels = [
        (0.028, 0.000, 1.04),
        (0.155, 0.008, 0.99),
        (0.285, 0.026, 0.95),
        (0.395, 0.050, 0.93),
    ]
    rings_out, rings_in = [], []
    for z, x_shift, sc in z_levels:
        ro, ri = [], []
        for ux, uy in u_xy:
            ox, oy = ux * sc + x_shift, uy * sc
            dv = Vector((x_shift + 0.016 - ox, -oy))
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
    _finish_mesh("ChuteNeck", bm, mats["violet_steel"], root, bevel=0.002)

    # Compact curved hinged top snow deflector visor (seamless overlap with neck -> world top ~1.01 m)
    add_box("ChuteDeflectorTop", (0.068, 0.0, 0.480), (0.142, 0.126, 0.015), mats["violet_steel"], root, rot_deg=(0, 30, 0), bevel=0.004)
    add_box("ChuteDeflectorBack", (0.010, 0.0, 0.440), (0.015, 0.124, 0.090), mats["violet_steel"], root, rot_deg=(0, 18, 0), bevel=0.003)
    for side in (-1.0, 1.0):
        add_box(f"ChuteDeflectorSide_{'L' if side > 0 else 'R'}", (0.058, side * 0.060, 0.442), (0.126, 0.012, 0.098), mats["violet_steel"], root, rot_deg=(0, 22, 0), bevel=0.003)
    # Rear deflection actuator cylinder & hinge pin
    add_cylinder("ChuteActuator", (-0.058, 0.0, 0.24), 0.013, 0.26, mats["chassis_dark"], root, rot_deg=(0, 16, 0), segments=16)
    add_cylinder("ChuteActuatorRod", (-0.026, 0.0, 0.38), 0.0075, 0.13, mats["chain_steel"], root, rot_deg=(0, 18, 0), segments=12)
    add_cylinder("ChuteHingePin", (0.028, 0.0, 0.395), 0.009, 0.142, mats["steel_brushed"], root, axis="Y", segments=16)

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
# Module 3B: Indoor Campus Vacuum Attachment (0.76 m wide, 35L vertical hopper)
# ---------------------------------------------------------------------------
def build_indoor_vacuum_shell(mats: dict[str, bpy.types.Material], cfg: dict[str, Any]) -> bpy.types.Object:
    root = bpy.data.objects.new("IndoorVacuumShell", None)
    bpy.context.collection.objects.link(root)

    w = float(cfg["modules"]["attachments"]["indoor_vacuum"]["clearing_width_m"])  # 0.76

    # 1. Rear quick-hitch coupler plate (identical mount at x = 0.50..0.56!)
    add_box("VacHitchCoupler", (0.555, 0.0, 0.28), (0.065, 0.40, 0.28), mats["steel_dark"], root, bevel=0.005)

    # 2. Low-profile rounded violet front vacuum suction deck (x: 0.54..0.91, width 0.76 m, z: 0.025..0.21)
    add_box("VacDeckBody", (0.735, 0.0, 0.125), (0.35, w - 0.03, 0.165), mats["violet_steel"], root, bevel=0.024, bevel_segments=3)
    # Protective wrap-around dark rubber bumper skirt
    add_box("VacBumperSkirt", (0.755, 0.0, 0.062), (0.375, w, 0.056), mats["rubber"], root, bevel=0.014)
    # Dry vacuum suction intake mouth & front floor squeegee strip
    add_box("VacSuctionNozzle", (0.80, 0.0, 0.028), (0.09, w * 0.78, 0.034), mats["chassis_dark"], root, bevel=0.004)
    # Twin front LED floor inspection lights
    for side in (-1.0, 1.0):
        add_box(f"VacFloorLed_{'L' if side > 0 else 'R'}", (0.918, side * 0.20, 0.135), (0.012, 0.11, 0.022), mats["led_white"], root, bevel=0.003)

    # 3. Low-shoulder 35L dry debris hopper (keeps FrontCamera sightline at z=0.74 pitch -22 deg 100% unobstructed!)
    # Interior usable volume: ~0.26 x 0.64 x 0.32 m (~53 L outer shell -> 35L internal dry bin) + twin side HEPA cyclone pods!
    add_octagonal_hull(
        "VacHopperMain",
        (0.665, 0.0, 0.365),
        (0.27, 0.64, 0.35),
        chamfer=0.042,
        mat=mats["violet_steel"],
        parent=root,
        bevel=0.008,
    )
    # Recessed sloped lid & top quick-release handle sitting at z=0.54..0.59 (clear of FrontCamera optical ray!)
    add_box("VacHopperLid", (0.665, 0.0, 0.548), (0.23, 0.44, 0.030), mats["violet_dark"], root, bevel=0.007)
    add_cylinder("VacTopHandleBar", (0.665, 0.0, 0.592), 0.011, 0.26, mats["alu_profile"], root, axis="Y", segments=16)
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        add_cylinder(f"VacHandlePost_{s_tag}", (0.665, side * 0.125, 0.572), 0.010, 0.040, mats["steel_dark"], root, axis="Z", segments=12)
        # Twin raised side cyclone / HEPA filter pods (keeps FrontCamera sightline at [0.46, 0.26, 0.86] unobstructed!)
        add_octagonal_hull(
            f"VacCyclonePod_{s_tag}",
            (0.640, side * 0.275, 0.480),
            (0.20, 0.13, 0.24),
            chamfer=0.025,
            mat=mats["violet_steel"],
            parent=root,
            bevel=0.006,
        )
        # HEPA side exhaust louver grilles
        for k in range(4):
            add_box(f"VacHepaLouver_{s_tag}_{k}", (0.640, side * 0.342, 0.425 + k * 0.032), (0.12, 0.010, 0.012), mats["chassis_dark"], root, bevel=0.001)
        # Side decal ("ПЫЛЕСОС КАМПУС") & hazard strip
        add_box(f"VacLabel_{s_tag}", (0.665, side * 0.324, 0.325), (0.18, 0.005, 0.062), mats["label_vacuum"], root, bevel=0.001, planar_uv=True)
        add_box(f"VacHazard_{s_tag}", (0.76, side * (w * 0.5 - 0.008), 0.135), (0.15, 0.005, 0.032), mats["hazard"], root, bevel=0.001, planar_uv=True)

    # Front tinted fill-level sight window + quick-dump latch lever + suction transfer duct
    add_box("VacSightWindow", (0.802, 0.0, 0.385), (0.014, 0.22, 0.18), mats["hopper_glass"], root, bevel=0.004)
    add_box("VacDumpLatch", (0.808, 0.0, 0.245), (0.022, 0.18, 0.030), mats["estop_yellow"], root, bevel=0.004)
    add_cylinder("VacSuctionDuct", (0.75, 0.0, 0.21), 0.064, 0.13, mats["chassis_dark"], root, rot_deg=(0, -24, 0), segments=24, bevel=0.004)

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
        # Molded brush spider arm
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
# Service Dock & Street/Campus Props
# ---------------------------------------------------------------------------
def build_service_dock(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Universal charging + IR sensor-deicing / hopper-dump service dock (`DOCK_WINTER` / `DOCK_CAMPUS`)."""
    root = bpy.data.objects.new("ServiceDock", None)
    bpy.context.collection.objects.link(root)

    # Base steel platform + beveled entry ramp (robot drives in from +X facing -X or spawns facing +X)
    add_box("DockPlatform", (0.0, 0.0, 0.018), (1.90, 1.45, 0.036), mats["graphite"], root, bevel=0.006)
    add_box("DockRamp", (1.08, 0.0, 0.010), (0.34, 1.40, 0.022), mats["steel_dark"], root, rot_deg=(0, 5.5, 0), bevel=0.003)
    # Copper inductive/contact charging pads on deck
    for sy in (-0.22, 0.22):
        add_box(f"ChargePad_{'L' if sy > 0 else 'R'}", (-0.10, sy, 0.039), (0.55, 0.16, 0.008), mats["copper"], root, bevel=0.002)
    # Side wheel guide rails with hazard striping
    for side in (-1.0, 1.0):
        s_tag = "L" if side > 0 else "R"
        add_box(f"GuideRail_{s_tag}", (0.05, side * 0.66, 0.085), (1.75, 0.085, 0.10), mats["hazard"], root, bevel=0.006, planar_uv=True)
        # Rear vertical gantry columns
        add_box(f"GantryPost_{s_tag}", (-0.78, side * 0.64, 0.92), (0.14, 0.14, 1.80), mats["graphite"], root, bevel=0.008)
        # Side roof heater arm
        add_box(f"CanopyArm_{s_tag}", (-0.22, side * 0.64, 1.76), (1.18, 0.10, 0.10), mats["alu_profile"], root, bevel=0.005)
    # Overhead canopy & IR sensor-deicing / auger-defrost heater bar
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
    # Cast-iron frame legs (2.2 m wide along X, 0.72 m deep along Y)
    for lx in (-0.90, 0.0, 0.90):
        add_box(f"BenchLeg_{int(lx*10)}", (lx, 0.0, 0.22), (0.07, 0.56, 0.44), mats["graphite"], root, bevel=0.006)
        add_box(f"BenchBackSupport_{int(lx*10)}", (lx, -0.26, 0.60), (0.06, 0.06, 0.42), mats["graphite"], root, rot_deg=(-14, 0, 0), bevel=0.004)
    for side in (-1.0, 1.0):
        add_box(f"BenchArmrest_{'L' if side > 0 else 'R'}", (side * 1.04, 0.0, 0.58), (0.05, 0.54, 0.04), mats["graphite"], root, bevel=0.005)
    # Wooden seat & backrest slats
    for i, sy in enumerate((-0.18, -0.06, 0.06, 0.18)):
        add_box(f"SeatSlat_{i}", (0.0, sy, 0.455), (2.25, 0.095, 0.036), mats["wood"], root, bevel=0.004)
    for i, (sy, sz) in enumerate(((-0.24, 0.62), (-0.27, 0.74), (-0.30, 0.85))):
        add_box(f"BackSlat_{i}", (0.0, sy, sz), (2.25, 0.032, 0.092), mats["wood"], root, rot_deg=(-14, 0, 0), bevel=0.004)
    return root


def build_planter(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    root = bpy.data.objects.new("Planter", None)
    bpy.context.collection.objects.link(root)
    # Granite concrete planter box (1.8 x 1.8 x 0.55 m)
    add_box("PlanterWall", (0.0, 0.0, 0.26), (1.76, 1.76, 0.52), mats["granite"], root, bevel=0.025)
    add_box("PlanterRim", (0.0, 0.0, 0.53), (1.84, 1.84, 0.06), mats["granite"], root, bevel=0.012)
    add_box("PlanterSoilSnow", (0.0, 0.0, 0.50), (1.56, 1.56, 0.10), mats["snow_white"], root, bevel=0.02)
    # Multi-tier winter evergreen spruce/pine tree with snow dusting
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
            # Organic non-circular perimeter & wind-carved ripple ridge
            lobe = 1.0 + 0.14 * math.sin(th * 2.0 + 0.4) + 0.09 * math.cos(th * 3.0 - 0.7)
            r = u * lobe
            # Smooth bell falloff to z=0.0 at edge
            bell = math.cos(u * math.pi * 0.5) ** 1.35
            ridge = 0.035 * math.sin(th * 2.0 + u * 4.0) * (1.0 - u)
            z = max(0.0, 0.25 * bell + ridge) if ri < rings else 0.0
            rv.append(bm.verts.new((math.cos(th) * r, math.sin(th) * r, z)))
        ring_verts.append(rv)
    # Center fan
    for si in range(segs):
        bm.faces.new((center_top, ring_verts[0][si], ring_verts[0][(si + 1) % segs]))
    for ri in range(rings - 1):
        a = ring_verts[ri]
        b = ring_verts[ri + 1]
        for si in range(segs):
            s2 = (si + 1) % segs
            bm.faces.new((a[si], b[si], b[s2], a[s2]))
    # Bottom cap
    bm.faces.new(tuple(reversed(ring_verts[-1])))
    _finish_mesh("SnowDriftMesh", bm, mats["snow_white"], root, smooth=True)
    return root


def build_debris_cluster(mats: dict[str, bpy.types.Material]) -> bpy.types.Object:
    """Indoor dry trash cluster (crumpled papers, coffee cup, plastic bottle) within ~0.35 m radius."""
    root = bpy.data.objects.new("DebrisCluster", None)
    bpy.context.collection.objects.link(root)
    # Crumpled paper balls
    for idx, (px, py, r) in enumerate(((-0.14, 0.08, 0.042), (0.09, -0.11, 0.036), (0.18, 0.06, 0.032), (-0.05, -0.15, 0.028))):
        add_sphere(f"Paper_{idx}", (px, py, r * 0.75), r, mats["paper_crumb"], root, scale=(1.2, 0.9, 0.7), u_seg=10, v_seg=8)
    # Fallen paper coffee cup
    add_cylinder("CoffeeCup", (0.04, 0.06, 0.048), 0.044, 0.12, mats["cup_brown"], root, rot_deg=(78, 12, 32), segments=16, radius2=0.030)
    # Fallen plastic bottle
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
    """Create neutral high-contrast studio cyclorama floor & 3-point lighting for Cycles renders."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Crisp high-contrast studio sky & AgX contrast look
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.25

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.72, 0.77, 0.84, 1.0)
        bg.inputs[1].default_value = 0.55

    # Studio floor plane at z = 0 with subtle metric grid lines
    floor_mat = make_material("Mat_StudioFloor", (0.78, 0.81, 0.85), roughness=0.52)
    add_box("StudioFloor", (0.20, 0.0, -0.015), (9.0, 9.0, 0.03), floor_mat, None, bevel=0.0)
    # 1.0 m & 0.5 m subtle studio floor grid reference bars around robot
    grid_mat = make_material("Mat_GridLine", (0.58, 0.62, 0.68), roughness=0.7)
    for g in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        add_box(f"GridX_{g}", (g, 0.0, 0.0005), (0.006, 2.6, 0.001), grid_mat, None, bevel=0.0)
    for g in (-1.0, -0.5, 0.0, 0.5, 1.0):
        add_box(f"GridY_{g}", (0.2, g, 0.0005), (2.6, 0.006, 0.001), grid_mat, None, bevel=0.0)

    # 3-point studio area lights
    def add_area_light(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], energy: float, size: float, color: tuple[float, float, float]) -> None:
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
    add_area_light("KeyLight", (2.8, -2.4, 3.2), target_c, 340.0, 2.2, (1.0, 0.98, 0.95))
    add_area_light("FillLight", (-2.2, 2.6, 2.4), target_c, 160.0, 2.6, (0.85, 0.92, 1.0))
    add_area_light("RimLight", (-2.4, -1.8, 2.0), target_c, 180.0, 1.8, (0.95, 0.97, 1.0))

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
    # Blender stores pixels bottom-to-top; flip vertically for standard top-to-bottom RGB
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

    # Assemble full CleanBot S1 in Blender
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
        chute.rotation_euler = Euler((0.0, 0.0, math.radians(-28.0)), "XYZ")
        blade = build_plow_blade(mats, cfg)
        blade.location = Vector((0.72, 0.0, 0.032))
    else:
        build_indoor_vacuum_shell(mats, cfg)
        for bname, by in (("LeftSideBrush", 0.31), ("RightSideBrush", -0.31)):
            br = build_side_brush(mats)
            br.name = bname
            br.location = Vector((0.82, by, 0.045))

    center = (0.22, 0.0, 0.50)
    views = [
        ("iso_34", "ISO 3/4 VIEW (HERO)", (2.25, -1.85, 1.42), center, 44.0),
        ("front", "FRONT VIEW (+X)", (2.90, 0.0, 0.56), (0.22, 0.0, 0.52), 42.0),
        ("side", "SIDE VIEW (RIGHT / E-STOP)", (0.22, -2.80, 0.56), (0.22, 0.0, 0.50), 44.0),
        ("top", "TOP VIEW (PLAN)", (0.22, -0.02, 3.00), (0.22, 0.0, 0.40), 44.0),
    ]

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rendered_panels: list[tuple[str, np.ndarray]] = []
    for key, label, eye, tgt, lens in views:
        _aim_camera(cam_obj, eye, tgt, lens=lens)
        tmp_png = PREVIEW_DIR / f"_tmp_{config_name}_{key}.png"
        bpy.context.scene.render.filepath = str(tmp_png)
        bpy.ops.render.render(write_still=True)
        panel = _load_png_rgb(tmp_png)
        # Draw crisp header bar on each panel
        panel[0:32, :, :] = (panel[0:32, :, :].astype(np.float32) * 0.25 + np.array([18, 24, 34]) * 0.75).astype(np.uint8)
        _draw_text_rgb(panel, 12, 9, label, (240, 246, 255), scale=2)
        rendered_panels.append((key, panel))
        try:
            tmp_png.unlink()
        except OSError:
            pass

    # Composite 2x2 grid (1600 x 1244 with top title banner)
    ph, pw, _ = rendered_panels[0][1].shape
    banner_h = 44
    grid = np.full((banner_h + ph * 2, pw * 2, 3), (16, 20, 28), dtype=np.uint8)
    _draw_text_rgb(grid, 20, 14, title_banner, (110, 210, 255), scale=2)
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for (_, panel), (r, c) in zip(rendered_panels, positions):
        y0 = banner_h + r * ph
        x0 = c * pw
        grid[y0 : y0 + ph, x0 : x0 + pw] = panel
    # Crisp 2px separator lines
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

    # Render mandatory 4-view studio QA sheets for BOTH robot configurations
    render_robot_4views(
        "snow",
        "CLEANBOT S1 | SNOW PLOW + ROTARY AUGER (1.42 X 0.92 X 1.04 M)",
        cfg,
        PREVIEW_DIR / "cleanbot_snow_views.png",
    )
    render_robot_4views(
        "vacuum",
        "CLEANBOT S1 | INDOOR CAMPUS VACUUM + 35L HOPPER (0.76 M DECK)",
        cfg,
        PREVIEW_DIR / "cleanbot_vacuum_views.png",
    )
    print("ALL BLENDER ASSETS AND 4-VIEW RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
