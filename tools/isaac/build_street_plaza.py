"""PBR OpenUSD Builder for `street_plaza` (Priority #1: Outdoor Winter Snow Plaza, 40 x 28 m).

Reads `sites/street_plaza/site.json` strictly so every zone, snow dump zone, dock station,
static obstacle, pedestrian patrol start, and default snow/ice/obstacle target matches the
planner and SCADA map coordinates to the millimeter.

Outputs: `scenes/street_plaza.usda`
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ISAAC_DIR = Path(__file__).resolve().parent
ROOT = ISAAC_DIR.parents[1]
for _p in (str(ROOT), str(ISAAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cleanbot import author_cleanbot_into_stage
from generate_textures import ensure_textures
from humanoid_actor import add_pedestrian_actor
from usd_env import import_pxr
from usd_helpers import (
    define_pbr_material,
    ensure_cpu_physics_scene,
    export_stage_with_relative_paths,
    textured_disc_mesh,
    textured_ground_quad,
    textured_vertical_sign,
    uv_box_mesh,
)

SITE_JSON_PATH = ROOT / "sites" / "street_plaza" / "site.json"
DEFAULT_OUTPUT_USD = ROOT / "scenes" / "street_plaza.usda"

# Parked sidewalk position right in front of the main campus entrance portico (outside zone P1!)
PEDESTRIAN_PARK_POS: tuple[float, float, float] = (-1.2, 12.6, 0.0)
PEDESTRIAN_PARK_YAW_DEG: float = -90.0


def _add_review_camera(
    stage: Any,
    name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    focal: float = 20.0,
    ortho_span: float | None = None,
) -> None:
    Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
    cam = UsdGeom.Camera.Define(stage, f"/World/Review/{name}")
    up = Gf.Vec3d(0.0, 1.0, 0.0) if ortho_span else Gf.Vec3d(0.0, 0.0, 1.0)
    view = Gf.Matrix4d(1).SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), up)
    cam.AddTransformOp().Set(view.GetInverse())
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 160.0))
    if ortho_span:
        cam.CreateProjectionAttr("orthographic")
        cam.CreateHorizontalApertureAttr(float(ortho_span) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_span) * 10.0 / 1.42)
    else:
        cam.CreateFocalLengthAttr(float(focal))


def _tapered_cylinder_mesh(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float],
    r_bottom: float,
    r_top: float,
    height: float,
    material: Any,
    *,
    segments: int = 16,
    jagged: float = 0.0,
    seed: int = 1,
    yaw_deg: float = 0.0,
    tile_m: float = 1.0,
) -> Any:
    """Author a UV-mapped tapered cylinder/cone mesh (optionally organic/jagged for winter boughs)."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, *_ = import_pxr()
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    rb, rt, h = float(r_bottom), float(r_top), float(height)
    z0, z1 = cz - h * 0.5, cz + h * 0.5
    yaw_r = math.radians(float(yaw_deg))
    tm = max(0.05, float(tile_m))

    pts: list[Any] = []
    uvs: list[Any] = []
    counts: list[int] = []
    indices: list[int] = []

    bot_ring: list[int] = []
    top_ring: list[int] = []
    for i in range(segments):
        th = yaw_r + i * math.tau / segments
        mod = 1.0 + jagged * (
            0.60 * math.sin(th * 5.0 + seed * 1.7)
            + 0.40 * math.cos(th * 3.0 - seed * 0.9)
        )
        rbi = max(0.005, rb * mod)
        rti = max(0.005, rt * (1.0 + jagged * 0.35 * math.sin(th * 4.0 + seed)))
        u = (i / float(segments)) * (math.tau * max(rb, rt) / tm)
        bot_ring.append(len(pts))
        pts.append(Gf.Vec3f(cx + math.cos(th) * rbi, cy + math.sin(th) * rbi, z0))
        uvs.append(Gf.Vec2f(u, 0.0))
        top_ring.append(len(pts))
        pts.append(Gf.Vec3f(cx + math.cos(th) * rti, cy + math.sin(th) * rti, z1))
        uvs.append(Gf.Vec2f(u, h / tm))

    for i in range(segments):
        i2 = (i + 1) % segments
        counts.append(4)
        indices.extend([bot_ring[i], bot_ring[i2], top_ring[i2], top_ring[i]])

    # Top and bottom caps
    c_top = len(pts)
    pts.append(Gf.Vec3f(cx, cy, z1 + (0.04 * h if rt < 0.08 else 0.0)))
    uvs.append(Gf.Vec2f(0.5, 0.5))
    c_bot = len(pts)
    pts.append(Gf.Vec3f(cx, cy, z0))
    uvs.append(Gf.Vec2f(0.5, 0.5))
    for i in range(segments):
        i2 = (i + 1) % segments
        counts.append(3)
        indices.extend([c_top, top_ring[i], top_ring[i2]])
        counts.append(3)
        indices.extend([c_bot, bot_ring[i2], bot_ring[i]])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _sculpted_snow_pillow(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float],
    rx: float,
    ry: float,
    height: float,
    material: Any,
    *,
    rings: int = 6,
    segments: int = 20,
    seed: int = 3,
    yaw_deg: float = 0.0,
) -> Any:
    """Author a soft multi-ring organic wind-drifted snow mound or curb bank."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, *_ = import_pxr()
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    rx_f, ry_f, h_f = float(rx), float(ry), float(height)
    yaw_r = math.radians(float(yaw_deg))
    cyaw, syaw = math.cos(yaw_r), math.sin(yaw_r)

    def _to_world(lx: float, ly: float, lz: float) -> Any:
        wx = cx + lx * cyaw - ly * syaw
        wy = cy + lx * syaw + ly * cyaw
        return Gf.Vec3f(wx, wy, cz + lz)

    pts = [_to_world(0.0, 0.0, h_f)]
    uvs = [Gf.Vec2f(0.5, 0.5)]
    ring_idx: list[list[int]] = []

    for ri in range(1, rings + 1):
        u = ri / float(rings)
        row: list[int] = []
        for si in range(segments):
            th = si * math.tau / segments
            lobe = 1.0 + 0.14 * math.sin(th * 2.0 + seed * 1.1) + 0.09 * math.cos(th * 3.0 - seed * 0.7)
            lx = math.cos(th) * rx_f * u * lobe
            ly = math.sin(th) * ry_f * u * lobe
            bell = math.cos(u * math.pi * 0.5) ** 1.25
            ripple = 0.10 * h_f * math.sin(th * 2.0 + u * 3.8 + seed) * (1.0 - u)
            lz = max(0.0, h_f * bell + ripple) if ri < rings else 0.0
            row.append(len(pts))
            pts.append(_to_world(lx, ly, lz))
            uvs.append(Gf.Vec2f(0.5 + lx * 0.45, 0.5 + ly * 0.45))
        ring_idx.append(row)

    counts: list[int] = []
    indices: list[int] = []
    for si in range(segments):
        s2 = (si + 1) % segments
        counts.append(3)
        indices.extend([0, ring_idx[0][si], ring_idx[0][s2]])
    for ri in range(rings - 1):
        a, b = ring_idx[ri], ring_idx[ri + 1]
        for si in range(segments):
            s2 = (si + 1) % segments
            counts.append(4)
            indices.extend([a[si], b[si], b[s2], a[s2]])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _author_snow_blanket_tile(
    stage: Any,
    prim_path: str,
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    height_m: float,
    material: Any,
    *,
    tile_index: int,
    zone_id: str,
    micro_z_offset: float = 0.0,
    segments: int = 12,
) -> Any:
    """Author a soft-beveled organic 3D snow blanket slab (NO CollisionAPI so 4WD wheels roll on cobblestone)."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, *_ = import_pxr()

    cx, cy = float(center_xy[0]), float(center_xy[1])
    sx, sy = float(size_xy[0]), float(size_xy[1])
    hx, hy = sx * 0.5, sy * 0.5
    h0 = float(height_m) + float(micro_z_offset)
    seed = tile_index + 17

    def _undulation(wx: float, wy: float) -> float:
        return (
            0.055 * math.sin(wx * 0.42 + wy * 0.28 + 0.5)
            + 0.040 * math.cos(wx * 0.23 - wy * 0.51 + 1.2)
        )

    def _squircle_xy(th: float, scale_u: float) -> tuple[float, float]:
        ct, st_v = math.cos(th), math.sin(th)
        # Superellipse exponent p=3.2 yields a soft-cornered square tile that overlaps cleanly
        exp = 2.0 / 3.2
        sq_x = math.copysign(abs(ct) ** exp, ct)
        sq_y = math.copysign(abs(st_v) ** exp, st_v)
        wobble = 1.0 + 0.045 * math.sin(th * 3.0 + seed * 1.3) + 0.030 * math.cos(th * 2.0 - seed * 0.8)
        return (sq_x * hx * scale_u * wobble, sq_y * hy * scale_u * wobble)

    h_center = max(0.055, min(0.095, h0 * (1.0 + _undulation(cx, cy))))
    pts: list[Any] = [Gf.Vec3f(0.0, 0.0, h_center)]
    uvs: list[Any] = [Gf.Vec2f(cx / 2.4, cy / 2.4)]

    # 3 concentric rings: inner plateau (0.58), soft beveled shoulder (0.84), grounded outer skirt (1.00)
    ring_specs = (
        (0.58, 0.97),
        (0.84, 0.72),
        (1.00, None),  # sunk -4mm into cobblestone slab to prevent any floating edge seam
    )
    rings: list[list[int]] = []
    for u_rad, z_frac in ring_specs:
        row: list[int] = []
        for si in range(segments):
            th = (si / float(segments)) * math.tau
            lx, ly = _squircle_xy(th, u_rad)
            wx, wy = cx + lx, cy + ly
            if z_frac is None:
                lz = -0.004
            else:
                lz = max(0.012, min(0.094, h0 * z_frac * (1.0 + _undulation(wx, wy))))
            row.append(len(pts))
            pts.append(Gf.Vec3f(lx, ly, lz))
            uvs.append(Gf.Vec2f(wx / 2.4, wy / 2.4))
        rings.append(row)

    counts: list[int] = []
    indices: list[int] = []
    for si in range(segments):
        s2 = (si + 1) % segments
        counts.append(3)
        indices.extend([0, rings[0][si], rings[0][s2]])
    for ri in range(len(rings) - 1):
        a, b = rings[ri], rings[ri + 1]
        for si in range(segments):
            s2 = (si + 1) % segments
            counts.append(4)
            indices.extend([a[si], b[si], b[s2], a[s2]])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    UsdGeom.XformCommonAPI(mesh).SetTranslate(Gf.Vec3d(cx, cy, 0.0))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    prim = mesh.GetPrim()
    prim.CreateAttribute("cleaner:tileIndex", Sdf.ValueTypeNames.Int, custom=True).Set(int(tile_index))
    prim.CreateAttribute("cleaner:zoneId", Sdf.ValueTypeNames.String, custom=True).Set(str(zone_id))
    prim.CreateAttribute("cleaner:centerXY", Sdf.ValueTypeNames.Double2, custom=True).Set(Gf.Vec2d(cx, cy))
    prim.CreateAttribute("cleaner:sizeXY", Sdf.ValueTypeNames.Double2, custom=True).Set(Gf.Vec2d(sx, sy))
    prim.CreateAttribute("cleaner:heightM", Sdf.ValueTypeNames.Double, custom=True).Set(round(h0, 4))
    prim.CreateAttribute("cleaner:cleared", Sdf.ValueTypeNames.Bool, custom=True).Set(False)
    return mesh


def _author_winter_spruce(
    stage: Any,
    parent_path: str,
    base_xyz: tuple[float, float, float],
    scale: float,
    mats: dict[str, Any],
    seed: int = 1,
) -> None:
    """Author a realistic organic snow-flocked winter evergreen spruce tree."""
    _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
    UsdGeom.Xform.Define(stage, parent_path)
    bx, by, bz = (float(base_xyz[0]), float(base_xyz[1]), float(base_xyz[2]))
    s = float(scale)

    # Tapered bark trunk
    _tapered_cylinder_mesh(
        stage,
        f"{parent_path}/Trunk",
        (bx, by, bz + 0.72 * s),
        0.13 * s,
        0.05 * s,
        1.44 * s,
        mats["bark_wood"],
        segments=10,
        seed=seed,
    )
    # 5 irregular rotated pine bough tiers with wind-drifted snow caps on top
    tiers = (
        (0.95, 0.98, 0.18, 0.90),
        (1.52, 0.80, 0.14, 0.82),
        (2.04, 0.62, 0.10, 0.72),
        (2.50, 0.44, 0.06, 0.62),
        (2.90, 0.26, 0.02, 0.48),
    )
    for ti, (tz, rb, rt, th) in enumerate(tiers):
        yaw = (seed * 37 + ti * 29) % 360
        _tapered_cylinder_mesh(
            stage,
            f"{parent_path}/Bough_{ti}",
            (bx, by, bz + tz * s),
            rb * s,
            rt * s,
            th * s,
            mats["pine_needles"] if ti % 2 == 0 else mats["pine_needles_dark"],
            segments=12,
            jagged=0.18,
            seed=seed * 13 + ti,
            yaw_deg=yaw,
        )
        # Flocked snow mantle sitting slightly higher on each bough tier
        _tapered_cylinder_mesh(
            stage,
            f"{parent_path}/SnowCap_{ti}",
            (bx, by, bz + (tz + 0.09) * s),
            rb * 0.84 * s,
            max(0.015, rt * 0.78 * s),
            th * 0.56 * s,
            mats["dry_snow"],
            segments=12,
            jagged=0.15,
            seed=seed * 13 + ti + 5,
            yaw_deg=yaw + 11.0,
            tile_m=1.4,
        )


def _author_winter_shrub_cluster(
    stage: Any,
    parent_path: str,
    center_xyz: tuple[float, float, float],
    width_x: float,
    mats: dict[str, Any],
    seed: int = 1,
) -> None:
    """Author snow-dusted evergreen foundation bushes (inspired by docs/concept_render_proto.jpg)."""
    _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
    UsdGeom.Xform.Define(stage, parent_path)
    cx, cy, cz = center_xyz
    n_bushes = max(2, int(round(width_x / 0.85)))
    for i in range(n_bushes):
        u = (i / max(1, n_bushes - 1) - 0.5) if n_bushes > 1 else 0.0
        px = cx + u * (width_x - 0.55)
        py = cy + 0.12 * math.sin(i * 1.9 + seed)
        rad = 0.42 + 0.10 * ((i + seed) % 3)
        h = 0.58 + 0.12 * ((i * 2 + seed) % 3)
        _sculpted_snow_pillow(
            stage,
            f"{parent_path}/Foliage_{i}",
            (px, py, cz),
            rad,
            rad * 0.85,
            h,
            mats["pine_needles_dark"] if i % 2 == 0 else mats["pine_needles"],
            rings=4,
            segments=12,
            seed=seed * 7 + i,
            yaw_deg=(i * 41) % 360,
        )
        _sculpted_snow_pillow(
            stage,
            f"{parent_path}/BushSnow_{i}",
            (px, py, cz + h * 0.54),
            rad * 0.76,
            rad * 0.65,
            h * 0.48,
            mats["dry_snow"],
            rings=4,
            segments=12,
            seed=seed * 11 + i,
            yaw_deg=(i * 53 + 17) % 360,
        )


def _author_bollard(
    stage: Any,
    prim_path: str,
    xy: tuple[float, float],
    mats: dict[str, Any],
) -> None:
    _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
    UsdGeom.Xform.Define(stage, prim_path)
    x, y = xy
    _tapered_cylinder_mesh(stage, f"{prim_path}/Post", (x, y, 0.36), 0.065, 0.060, 0.72, mats["dark_graphite"], segments=12)
    _tapered_cylinder_mesh(stage, f"{prim_path}/Reflector", (x, y, 0.58), 0.067, 0.067, 0.10, mats["safety_stripes"], segments=12, tile_m=0.35)
    _tapered_cylinder_mesh(stage, f"{prim_path}/Cap", (x, y, 0.74), 0.062, 0.048, 0.05, mats["brushed_aluminum"], segments=12)


def build_street_plaza_stage(
    *,
    root: Path = ROOT,
    out_path: Path = DEFAULT_OUTPUT_USD,
    isaac_assets_root: str | None = None,
) -> Path:
    Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    site = json.loads((root / "sites" / "street_plaza" / "site.json").read_text(encoding="utf-8"))
    tex_info = ensure_textures(root, size=1024, force=False)
    pbr = tex_info["pbr"]
    signs = tex_info["signs"]
    mesh_dir = root / "assets" / "meshes"

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().documentation = "CleanBot S1 — Street Plaza Winter Snow-Clearing PBR Scene (40x28 m)."

    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("cleaner:siteId", Sdf.ValueTypeNames.String, custom=True).Set(str(site["site_id"]))
    world.CreateAttribute("cleaner:environment", Sdf.ValueTypeNames.String, custom=True).Set(str(site["environment"]))
    world.CreateAttribute("cleaner:defaultAttachment", Sdf.ValueTypeNames.String, custom=True).Set(str(site["attachment_type"]))

    ensure_cpu_physics_scene(stage)

    # ------------------------------------------------------------------
    # Materials Library
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Materials", "Scope")
    mats: dict[str, Any] = {}
    for key in (
        "wet_cobblestone",
        "tactile_paving",
        "dry_snow",
        "wet_snow",
        "ice_patch",
        "campus_brick",
        "brushed_aluminum",
        "dark_graphite",
        "safety_stripes",
        "wood_slats",
    ):
        slots = pbr[key]
        mats[key] = define_pbr_material(
            stage,
            f"/World/Materials/{key}",
            albedo_path=slots["albedo"],
            normal_path=slots.get("normal"),
            roughness_path=slots.get("roughness"),
            metallic_path=slots.get("metallic"),
            wrap="repeat",
        )

    def _tune_rtx_pbr(
        mat_path: str,
        *,
        albedo_scale: tuple[float, float, float] | None = None,
        roughness_scale: float | None = None,
        roughness_bias: float | None = None,
        ior: float | None = None,
        clearcoat: float | None = None,
    ) -> None:
        if albedo_scale is not None:
            alb_prim = stage.GetPrimAtPath(f"{mat_path}/AlbedoTex")
            if alb_prim and alb_prim.IsValid():
                UsdShade.Shader(alb_prim).CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(float(albedo_scale[0]), float(albedo_scale[1]), float(albedo_scale[2]), 1.0)
                )
        if roughness_scale is not None or roughness_bias is not None:
            rgh_prim = stage.GetPrimAtPath(f"{mat_path}/RoughnessTex")
            if rgh_prim and rgh_prim.IsValid():
                r_sh = UsdShade.Shader(rgh_prim)
                if roughness_scale is not None:
                    rs = float(roughness_scale)
                    r_sh.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(rs, rs, rs, 1.0))
                if roughness_bias is not None:
                    rb = float(roughness_bias)
                    r_sh.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(rb, rb, rb, 0.0))
        surf_prim = stage.GetPrimAtPath(f"{mat_path}/Surface")
        if surf_prim and surf_prim.IsValid():
            s_sh = UsdShade.Shader(surf_prim)
            if ior is not None:
                s_sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
            if clearcoat is not None:
                s_sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))

    # RTX anti-glare calibration: keep wet_cobblestone confidently dark charcoal-gray so CV never confuses it with snow!
    # Maps roughness [0.26..0.88] -> [0.86..0.96], lowers F0 via ior=1.12, and darkens basalt albedo by 45%.
    _tune_rtx_pbr(
        "/World/Materials/wet_cobblestone",
        albedo_scale=(0.55, 0.55, 0.58),
        roughness_scale=0.16,
        roughness_bias=0.82,
        ior=1.12,
        clearcoat=0.0,
    )
    # Keep wet_snow distinct mid-gray slush (prevent specular sun blowout into dry_snow white)
    _tune_rtx_pbr(
        "/World/Materials/wet_snow",
        albedo_scale=(0.94, 0.96, 1.00),
        roughness_scale=0.55,
        roughness_bias=0.35,
        ior=1.24,
        clearcoat=0.0,
    )
    # Preserve glossy blue-cyan ice_patch contrast under toned-down winter daylight
    _tune_rtx_pbr(
        "/World/Materials/ice_patch",
        albedo_scale=(0.80, 0.98, 1.14),
        ior=1.31,
    )
    # Crisp bright white fresh snow blanket material contrasting strongly with dark wet_cobblestone
    snow_slots = pbr["dry_snow"]
    mats["snow_blanket"] = define_pbr_material(
        stage,
        "/World/Materials/snow_blanket",
        albedo_path=snow_slots["albedo"],
        normal_path=snow_slots.get("normal"),
        roughness_path=snow_slots.get("roughness"),
        metallic_path=snow_slots.get("metallic"),
        wrap="repeat",
    )
    _tune_rtx_pbr(
        "/World/Materials/snow_blanket",
        albedo_scale=(1.12, 1.14, 1.18),
        roughness_scale=0.35,
        roughness_bias=0.60,
        ior=1.18,
        clearcoat=0.0,
    )
    mats["granite_curb"] = define_pbr_material(stage, "/World/Materials/granite_curb", diffuse_color=(0.38, 0.40, 0.43), roughness=0.72)
    mats["concrete_trim"] = define_pbr_material(stage, "/World/Materials/concrete_trim", diffuse_color=(0.68, 0.69, 0.67), roughness=0.76)
    mats["sidewalk_stone"] = define_pbr_material(stage, "/World/Materials/sidewalk_stone", diffuse_color=(0.48, 0.50, 0.54), roughness=0.70)
    mats["window_glass"] = define_pbr_material(stage, "/World/Materials/window_glass", diffuse_color=(0.14, 0.22, 0.32), metallic=0.18, roughness=0.06, opacity=0.52)
    mats["warm_lab_interior"] = define_pbr_material(
        stage,
        "/World/Materials/warm_lab_interior",
        diffuse_color=(0.94, 0.82, 0.62),
        roughness=0.65,
        emissive_color=(0.95, 0.78, 0.52),
    )
    mats["cool_lab_interior"] = define_pbr_material(
        stage,
        "/World/Materials/cool_lab_interior",
        diffuse_color=(0.74, 0.84, 0.92),
        roughness=0.65,
        emissive_color=(0.38, 0.50, 0.64),
    )
    mats["lamp_glow"] = define_pbr_material(
        stage,
        "/World/Materials/lamp_glow",
        diffuse_color=(1.0, 0.92, 0.72),
        roughness=0.14,
        emissive_color=(3.2, 2.4, 1.3),
    )
    mats["pine_needles"] = define_pbr_material(stage, "/World/Materials/pine_needles", diffuse_color=(0.08, 0.22, 0.10), roughness=0.82)
    mats["pine_needles_dark"] = define_pbr_material(stage, "/World/Materials/pine_needles_dark", diffuse_color=(0.05, 0.16, 0.08), roughness=0.86)
    mats["bark_wood"] = define_pbr_material(stage, "/World/Materials/bark_wood", diffuse_color=(0.24, 0.15, 0.09), roughness=0.88)
    mats["zone_line"] = define_pbr_material(stage, "/World/Materials/zone_line", diffuse_color=(0.24, 0.58, 0.78), roughness=0.55)
    mats["dock_winter_sign"] = define_pbr_material(
        stage,
        "/World/Materials/dock_winter_sign",
        albedo_path=signs["dock_winter_sign"],
        emissive_texture_path=signs["dock_winter_sign"],
        emissive_scale=0.35,
        roughness=0.38,
        wrap="clamp",
    )
    mats["campus_building_sign"] = define_pbr_material(
        stage,
        "/World/Materials/campus_building_sign",
        albedo_path=signs["campus_building_sign"],
        emissive_texture_path=signs["campus_building_sign"],
        emissive_scale=0.18,
        roughness=0.38,
        wrap="clamp",
    )

    # ------------------------------------------------------------------
    # 1. Ground: 40x28 m Dark Wet Winter Cobblestone + Surrounding Winter Campus
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Environment", "Xform")
    b = site["bounds_m"]
    w_m = float(b["width"])
    h_m = float(b["height"])
    cx = 0.5 * (float(b["x_min"]) + float(b["x_max"]))
    cy = 0.5 * (float(b["y_min"]) + float(b["y_max"]))

    # Expansive surrounding snowy university campus grounds (eliminates floating diorama edge!)
    uv_box_mesh(stage, "/World/Environment/CampusSnowGround", (cx, cy + 4.0, -0.22), (120.0, 96.0, 0.28), mats["dry_snow"], tile_m=4.5, solid=True)

    # Thick solid slab below z=0 with PBR wet cobblestone top at z=0.0
    uv_box_mesh(stage, "/World/Environment/PlazaGroundSlab", (cx, cy, -0.15), (w_m + 2.0, h_m + 2.0, 0.30), mats["wet_cobblestone"], tile_m=2.2, solid=True)

    # Perimeter winter stone walkways outside the curbs (West, South, East)
    uv_box_mesh(stage, "/World/Environment/OuterWalkSouth", (cx, float(b["y_min"]) - 1.6, -0.02), (w_m + 5.6, 2.4, 0.10), mats["sidewalk_stone"], tile_m=2.0)
    uv_box_mesh(stage, "/World/Environment/OuterWalkEast", (float(b["x_max"]) + 1.6, cy, -0.02), (2.4, h_m + 3.0, 0.10), mats["sidewalk_stone"], tile_m=2.0)
    uv_box_mesh(stage, "/World/Environment/OuterWalkWest", (float(b["x_min"]) - 1.6, cy, -0.02), (2.4, h_m + 3.0, 0.10), mats["sidewalk_stone"], tile_m=2.0)

    # Tactile yellow paving strips bordering the pedestrian alley (P1) and entrance (E1)
    textured_ground_quad(stage, "/World/Environment/TactileStripAlleySouth", (0.0, 4.2), (35.5, 0.45), 0.004, mats["tactile_paving"], tile_m=0.6, no_shadow=True)
    textured_ground_quad(stage, "/World/Environment/TactileStripAlleyNorth", (0.0, 11.6), (35.5, 0.45), 0.004, mats["tactile_paving"], tile_m=0.6, no_shadow=True)
    textured_ground_quad(stage, "/World/Environment/TactileStripEntrance", (-7.3, -2.5), (0.45, 11.2), 0.004, mats["tactile_paving"], tile_m=0.6, no_shadow=True)

    # Granite perimeter curbs framing the 40x28 m plaza + winter snow drift aprons hugging outer curb edges
    uv_box_mesh(stage, "/World/Environment/CurbNorth", (cx, float(b["y_max"]) + 0.25, 0.12), (w_m + 1.0, 0.50, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurbSouth", (cx, float(b["y_min"]) - 0.25, 0.12), (w_m + 1.0, 0.50, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurbWest", (float(b["x_min"]) - 0.25, cy, 0.12), (0.50, h_m + 1.0, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurbEast", (float(b["x_max"]) + 0.25, cy, 0.12), (0.50, h_m + 1.0, 0.24), mats["granite_curb"], solid=True)

    # Natural wind-drifted snow banks hugging outer plaza borders (outside navigable zones!)
    outer_drifts = [
        ("DriftOuterE1", (21.4, -7.5, 0.0), 2.2, 4.8, 0.48, 12.0),
        ("DriftOuterE2", (21.8, 3.5, 0.0), 2.5, 5.4, 0.56, -8.0),
        ("DriftOuterE3", (21.5, 11.5, 0.0), 2.4, 3.6, 0.52, 18.0),
        ("DriftOuterW1", (-21.5, 5.5, 0.0), 2.2, 4.8, 0.46, -10.0),
        ("DriftOuterW2", (-21.6, -4.5, 0.0), 2.0, 4.2, 0.40, 14.0),
        ("DriftOuterS1", (-13.5, -16.8, 0.0), 5.2, 2.2, 0.44, 5.0),
        ("DriftOuterS2", (2.5, -17.0, 0.0), 6.4, 2.4, 0.52, -6.0),
        ("DriftOuterS3", (15.5, -16.6, 0.0), 4.8, 2.1, 0.46, 8.0),
        # Soft drifted snow along inner East/West curb edges (outside zone bounds x=-18..17.5)
        ("DriftEdgeE1", (19.1, -6.2, 0.0), 0.95, 3.4, 0.24, 4.0),
        ("DriftEdgeE2", (19.1, 6.8, 0.0), 0.95, 3.6, 0.26, -6.0),
        ("DriftEdgeW1", (-19.1, 8.0, 0.0), 0.95, 3.2, 0.24, 5.0),
        ("DriftEdgeS1", (-11.8, -13.1, 0.0), 2.4, 0.85, 0.22, 0.0),
        ("DriftEdgeS2", (12.8, -13.1, 0.0), 3.1, 0.90, 0.25, -4.0),
    ]
    for idx_d, (dname, dpos, drx, dry, dh, dyaw) in enumerate(outer_drifts):
        _sculpted_snow_pillow(
            stage,
            f"/World/Environment/{dname}",
            dpos,
            drx,
            dry,
            dh,
            mats["dry_snow"],
            seed=40 + idx_d,
            yaw_deg=dyaw,
        )

    # ------------------------------------------------------------------
    # 1B. Hero Campus Red-Brick Robotics Laboratory Building (North Edge)
    # ------------------------------------------------------------------
    facade_y = float(b["y_max"]) + 0.50  # y = 14.50 front brick plane
    uv_box_mesh(stage, "/World/Environment/CampusFacadeNorth", (0.0, facade_y + 3.0, 4.85), (w_m + 6.0, 6.0, 9.7), mats["campus_brick"], tile_m=2.6, solid=True)
    # Granite foundation plinth, floor stringcourse band, and upper parapet cornice
    uv_box_mesh(stage, "/World/Environment/FacadeBasePlinth", (0.0, facade_y - 0.05, 0.48), (w_m + 6.2, 0.26, 0.96), mats["granite_curb"], tile_m=2.0)
    uv_box_mesh(stage, "/World/Environment/FacadeFloorBand", (0.0, facade_y - 0.06, 4.55), (w_m + 6.2, 0.26, 0.34), mats["concrete_trim"], tile_m=2.4)
    uv_box_mesh(stage, "/World/Environment/FacadeCornice", (0.0, facade_y - 0.14, 9.52), (w_m + 6.5, 0.48, 0.42), mats["concrete_trim"], tile_m=2.4)
    uv_box_mesh(stage, "/World/Environment/FacadeRoofSnowCap", (0.0, facade_y + 2.9, 9.84), (w_m + 6.4, 6.3, 0.26), mats["dry_snow"], tile_m=3.2)

    # Architectural brick pilasters dividing the facade rhythmically
    for p_idx, px in enumerate((-21.5, -17.2, -12.8, -8.2, -4.4, 2.0, 5.8, 10.2, 14.6, 18.8, 22.0)):
        uv_box_mesh(stage, f"/World/Environment/FacadePilaster_{p_idx}", (px, facade_y - 0.08, 5.10), (0.58, 0.20, 8.6), mats["campus_brick"], tile_m=2.4)

    # 14 Detailed recessed mullioned windows with granite sills, lintels & warm glowing robotics lab interiors!
    window_xs = (-19.4, -15.0, -10.5, -6.3, 3.9, 8.0, 12.4, 16.7, 20.4)
    for idx, wx in enumerate(window_xs):
        for floor_i, wz in enumerate((2.55, 6.70)):
            # Granite sill & concrete top lintel
            uv_box_mesh(stage, f"/World/Environment/WindowSill_{idx}_{floor_i}", (wx, facade_y - 0.16, wz - 1.38), (2.72, 0.30, 0.16), mats["concrete_trim"])
            uv_box_mesh(stage, f"/World/Environment/WindowLintel_{idx}_{floor_i}", (wx, facade_y - 0.12, wz + 1.38), (2.72, 0.22, 0.22), mats["concrete_trim"])
            # Dark aluminum outer surround frame (recessed behind glowing lab interior & glass!)
            uv_box_mesh(stage, f"/World/Environment/WindowFrame_{idx}_{floor_i}", (wx, facade_y - 0.01, wz), (2.54, 0.08, 2.66), mats["dark_graphite"])
            # Warm/cool lit robotics lab interior backing plane visibly glowing behind glass!
            lit_mat = mats["warm_lab_interior"] if (idx + floor_i) % 3 != 1 else mats["cool_lab_interior"]
            uv_box_mesh(stage, f"/World/Environment/WindowInterior_{idx}_{floor_i}", (wx, facade_y - 0.06, wz), (2.30, 0.02, 2.42), lit_mat, no_shadow=True)
            # Reflective architectural glass pane in front of interior glow
            uv_box_mesh(stage, f"/World/Environment/WindowGlass_{idx}_{floor_i}", (wx, facade_y - 0.095, wz), (2.30, 0.02, 2.42), mats["window_glass"])
            # Vertical center mullion + horizontal transom bar + perimeter reveal trim
            uv_box_mesh(stage, f"/World/Environment/WindowMullionV_{idx}_{floor_i}", (wx, facade_y - 0.12, wz), (0.09, 0.08, 2.48), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Environment/WindowTransomH_{idx}_{floor_i}", (wx, facade_y - 0.12, wz + 0.42), (2.38, 0.08, 0.09), mats["dark_graphite"])

    # Grand Illuminated Robotics Lab Entrance Portico (`x = -1.2 m`, matching concept_render_proto.jpg!)
    ex = -1.2
    # Raised granite portico entry landing & steps
    uv_box_mesh(stage, "/World/Environment/EntranceLanding", (ex, facade_y - 0.72, 0.12), (5.6, 1.55, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/EntranceStep", (ex, facade_y - 1.62, 0.06), (5.2, 0.42, 0.12), mats["concrete_trim"])
    # Recessed glazed vestibule doors + glowing lobby backing + aluminum framing
    uv_box_mesh(stage, "/World/Environment/EntranceDoorFrame", (ex, facade_y - 0.01, 1.85), (4.24, 0.08, 3.20), mats["dark_graphite"])
    uv_box_mesh(stage, "/World/Environment/EntranceLobbyGlow", (ex, facade_y - 0.06, 1.85), (3.88, 0.02, 2.96), mats["warm_lab_interior"], no_shadow=True)
    uv_box_mesh(stage, "/World/Environment/EntranceGlassDoors", (ex, facade_y - 0.10, 1.85), (3.88, 0.02, 2.96), mats["window_glass"])
    for d_i, dx_off in enumerate((-1.10, 0.0, 1.10)):
        uv_box_mesh(stage, f"/World/Environment/EntranceDoorMullion_{d_i}", (ex + dx_off, facade_y - 0.12, 1.85), (0.09, 0.14, 3.04), mats["brushed_aluminum"])
    for h_i, hx_off in enumerate((-0.18, 0.18)):
        uv_box_mesh(stage, f"/World/Environment/EntranceDoorHandle_{h_i}", (ex + hx_off, facade_y - 0.17, 1.25), (0.04, 0.06, 0.56), mats["brushed_aluminum"])
    # Brushed-aluminum portico canopy + twin structural steel columns + thick snow blanket + sign
    uv_box_mesh(stage, "/World/Environment/EntranceCanopy", (ex, facade_y - 0.92, 3.68), (5.6, 2.05, 0.42), mats["brushed_aluminum"])
    uv_box_mesh(stage, "/World/Environment/EntranceCanopySoffit", (ex, facade_y - 0.92, 3.45), (5.0, 1.65, 0.05), mats["lamp_glow"], no_shadow=True)
    uv_box_mesh(stage, "/World/Environment/EntranceCanopySnow", (ex, facade_y - 0.92, 3.96), (5.5, 1.98, 0.16), mats["dry_snow"], tile_m=2.0)
    for c_i, col_x in enumerate((ex - 2.45, ex + 2.45)):
        _tapered_cylinder_mesh(stage, f"/World/Environment/EntranceColumn_{c_i}", (col_x, facade_y - 1.65, 1.86), 0.11, 0.11, 3.32, mats["dark_graphite"], segments=16)
    textured_vertical_sign(stage, "/World/Environment/CampusLabSign", (ex, facade_y - 1.96, 3.68), 5.1, 0.78, -90.0, mats["campus_building_sign"])

    # Snow-dusted foundation evergreen shrubs hugging the brick lab facade (just like concept_render_proto.jpg!)
    _author_winter_shrub_cluster(stage, "/World/Environment/FoundationShrubsW1", (-15.0, facade_y - 0.55, 0.0), 4.2, mats, seed=1)
    _author_winter_shrub_cluster(stage, "/World/Environment/FoundationShrubsW2", (-7.6, facade_y - 0.55, 0.0), 3.6, mats, seed=2)
    _author_winter_shrub_cluster(stage, "/World/Environment/FoundationShrubsE1", (5.2, facade_y - 0.55, 0.0), 4.4, mats, seed=3)
    _author_winter_shrub_cluster(stage, "/World/Environment/FoundationShrubsE2", (14.4, facade_y - 0.55, 0.0), 4.6, mats, seed=4)

    # Low campus architectural brick side-wing & evergreen campus grove along East/North-West background
    # (Kept clear of SW hero camera sightline!)
    uv_box_mesh(stage, "/World/Environment/EastCourtyardWall", (24.8, 4.5, 1.35), (0.65, 22.0, 2.70), mats["campus_brick"], tile_m=2.4)
    uv_box_mesh(stage, "/World/Environment/EastCourtyardWallCap", (24.8, 4.5, 2.78), (0.82, 22.2, 0.16), mats["concrete_trim"])
    uv_box_mesh(stage, "/World/Environment/EastCourtyardWallSnow", (24.8, 4.5, 2.91), (0.76, 22.0, 0.12), mats["dry_snow"], tile_m=2.2)

    bg_spruces = [
        ("BgSpruce_NW1", (-25.0, 12.2, 0.0), 1.75),
        ("BgSpruce_NW2", (-24.2, 4.8, 0.0), 1.45),
        ("BgSpruce_NE1", (26.5, 14.5, 0.0), 1.90),
        ("BgSpruce_E1", (27.4, 7.2, 0.0), 1.60),
        ("BgSpruce_E2", (26.8, -1.5, 0.0), 1.50),
        ("BgSpruce_E3", (25.6, -9.8, 0.0), 1.35),
        ("BgSpruce_SE1", (21.8, -16.8, 0.0), 1.25),
    ]
    for s_idx, (sname, spos, ssc) in enumerate(bg_spruces, start=10):
        _author_winter_spruce(stage, f"/World/Environment/{sname}", spos, ssc, mats, seed=s_idx)

    # ------------------------------------------------------------------
    # 2. Cleaning Zones (`/World/Zones/<zone_id>`)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Zones", "Scope")
    for z in site["zones"]:
        zid = str(z["id"])
        x0, y0, x1, y1 = [float(v) for v in z["rect_m"]]
        zx, zy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        zw, zh = (x1 - x0), (y1 - y0)
        z_xf = UsdGeom.Xform.Define(stage, f"/World/Zones/{zid}")
        UsdGeom.XformCommonAPI(z_xf).SetTranslate(Gf.Vec3d(zx, zy, 0.0))
        zp = z_xf.GetPrim()
        zp.CreateAttribute("cleaner:zoneId", Sdf.ValueTypeNames.String, custom=True).Set(zid)
        zp.CreateAttribute("cleaner:zoneName", Sdf.ValueTypeNames.String, custom=True).Set(str(z["name"]))
        zp.CreateAttribute("cleaner:defaultMode", Sdf.ValueTypeNames.String, custom=True).Set(str(z["default_mode"]))
        zp.CreateAttribute("cleaner:priority", Sdf.ValueTypeNames.Int, custom=True).Set(int(z["priority"]))
        zp.CreateAttribute("cleaner:rectM", Sdf.ValueTypeNames.Double4, custom=True).Set(Gf.Vec4d(x0, y0, x1, y1))

        # Crisp architectural zone guide markings flush at z=0.003 m
        t = 0.06
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderN", (0.0, zh * 0.5), (zw, t), 0.003, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderS", (0.0, -zh * 0.5), (zw, t), 0.003, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderW", (-zw * 0.5, 0.0), (t, zh), 0.003, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderE", (zw * 0.5, 0.0), (t, zh), 0.003, mats["zone_line"], no_shadow=True)

    # ------------------------------------------------------------------
    # 3. Snow Dump Zones (`/World/SnowDumps/DUMP_SOUTH`, `DUMP_NORTH`)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/SnowDumps", "Scope")
    for dump_idx, dump in enumerate(site.get("snow_dump_zones", [])):
        did = str(dump["id"])
        x0, y0, x1, y1 = [float(v) for v in dump["rect_m"]]
        dx, dy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        dw, dh = (x1 - x0), (y1 - y0)
        d_xf = UsdGeom.Xform.Define(stage, f"/World/SnowDumps/{did}")
        UsdGeom.XformCommonAPI(d_xf).SetTranslate(Gf.Vec3d(dx, dy, 0.0))
        dp = d_xf.GetPrim()
        dp.CreateAttribute("cleaner:dumpId", Sdf.ValueTypeNames.String, custom=True).Set(did)
        dp.CreateAttribute("cleaner:rectM", Sdf.ValueTypeNames.Double4, custom=True).Set(Gf.Vec4d(x0, y0, x1, y1))
        dp.CreateAttribute("cleaner:clearedSnowCount", Sdf.ValueTypeNames.Int, custom=True).Set(0)

        # Base snow bed + dynamic 3D snow bank that grows in Z as CleanBot clears snow targets!
        textured_ground_quad(stage, f"/World/SnowDumps/{did}/SnowBed", (0.0, 0.0), (dw, dh), 0.012, mats["dry_snow"], tile_m=2.0)
        bank = UsdGeom.Xform.Define(stage, f"/World/SnowDumps/{did}/SnowBank")
        bank_api = UsdGeom.XformCommonAPI(bank)
        bank_api.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
        bank_api.SetScale(Gf.Vec3f(dw * 0.44, dh * 0.46, 1.55))
        bank.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
        UsdShade.MaterialBindingAPI.Apply(bank.GetPrim()).Bind(
            mats["dry_snow"], bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )
        # Sculpted flanking snow piles & industrial safety bollards marking dump zone corners
        for s_i, sx_frac in enumerate((-0.34, 0.34)):
            _sculpted_snow_pillow(
                stage,
                f"/World/SnowDumps/{did}/FlankBank_{s_i}",
                (dw * sx_frac, 0.0, 0.0),
                dw * 0.20,
                dh * 0.46,
                0.38 + 0.08 * s_i,
                mats["dry_snow"],
                seed=80 + dump_idx * 10 + s_i,
            )
        for c_i, (bx_off, by_off) in enumerate(((-dw * 0.49, 0.0), (dw * 0.49, 0.0))):
            _author_bollard(stage, f"/World/SnowDumps/{did}/DumpBollard_{c_i}", (bx_off, by_off), mats)

    # ------------------------------------------------------------------
    # 4. Heated Winter Service Dock (`/World/Dock/DOCK_WINTER`)
    # ------------------------------------------------------------------
    dock = site["dock_station"]
    dock_id = str(dock["id"])
    stage.DefinePrim("/World/Dock", "Scope")
    dock_xf = UsdGeom.Xform.Define(stage, f"/World/Dock/{dock_id}")
    d_api = UsdGeom.XformCommonAPI(dock_xf)
    d_api.SetTranslate(Gf.Vec3d(float(dock["x"]), float(dock["y"]), 0.0))
    d_api.SetRotate(Gf.Vec3f(0.0, 0.0, float(dock.get("yaw_deg", 0.0))))
    dock_xf.GetPrim().GetReferences().AddReference((mesh_dir / "service_dock.usdc").resolve().as_posix())
    dock_xf.GetPrim().CreateAttribute("cleaner:dockId", Sdf.ValueTypeNames.String, custom=True).Set(dock_id)
    dock_xf.GetPrim().CreateAttribute("cleaner:capabilities", Sdf.ValueTypeNames.StringArray, custom=True).Set(list(dock.get("capabilities", [])))
    textured_vertical_sign(stage, f"/World/Dock/{dock_id}/SignPanel", (0.48, 0.0, 1.98), 1.44, 0.42, 0.0, mats["dock_winter_sign"])
    # Winter snow pillow resting on top of the dock canopy roof
    _sculpted_snow_pillow(stage, f"/World/Dock/{dock_id}/RoofSnow", (-0.22, 0.0, 1.87), 0.62, 0.70, 0.14, mats["dry_snow"], rings=4, segments=14, seed=7)
    # Overhead warm infrared de-icing lamp glow inside winter dock
    ir_light = UsdLux.RectLight.Define(stage, f"/World/Dock/{dock_id}/DockHeaterLight")
    ir_light.CreateWidthAttr(0.90)
    ir_light.CreateHeightAttr(0.20)
    ir_light.CreateIntensityAttr(1800.0)
    ir_light.CreateColorAttr(Gf.Vec3f(1.0, 0.48, 0.22))
    UsdGeom.XformCommonAPI(ir_light).SetTranslate(Gf.Vec3d(0.10, 0.0, 1.72))

    # ------------------------------------------------------------------
    # 5. Static Obstacles (`/World/Obstacles/<obstacle_id>`, exact site.json XY)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Obstacles", "Scope")
    lamp_positions: list[tuple[str, float, float]] = []
    for obs_idx, obs in enumerate(site["static_obstacles"]):
        oid = str(obs["id"])
        kind = str(obs["kind"])
        ox, oy = float(obs["x"]), float(obs["y"])
        ow, oh = float(obs["w"]), float(obs["h"])

        o_xf = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}")
        o_api = UsdGeom.XformCommonAPI(o_xf)
        o_api.SetTranslate(Gf.Vec3d(ox, oy, 0.0))
        op = o_xf.GetPrim()
        op.CreateAttribute("cleaner:obstacleId", Sdf.ValueTypeNames.String, custom=True).Set(oid)
        op.CreateAttribute("cleaner:kind", Sdf.ValueTypeNames.String, custom=True).Set(kind)
        op.CreateAttribute("cleaner:sizeXY", Sdf.ValueTypeNames.Double2, custom=True).Set(Gf.Vec2d(ow, oh))

        vis = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}/Visuals")
        v_api = UsdGeom.XformCommonAPI(vis)
        col_h = 1.2
        if kind == "street_lamp":
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "street_lamp.usdc").resolve().as_posix())
            v_api.SetRotate(Gf.Vec3f(0.0, 0.0, -90.0))
            # Warm glowing lantern diffuser lens & winter snow dusting atop lamp hood
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/WarmGlowLens", (0.0, -0.82, 4.35), (0.20, 0.38, 0.045), mats["lamp_glow"], no_shadow=True)
            _sculpted_snow_pillow(stage, f"/World/Obstacles/{oid}/LampSnow", (0.0, -0.82, 4.46), 0.14, 0.22, 0.05, mats["dry_snow"], rings=3, segments=10, seed=obs_idx + 3)
            col_h = 4.4
            lamp_positions.append((oid, ox, oy - 0.82))
        elif kind == "tree_planter":
            # Detailed granite architectural planter box + organic snow-flocked winter spruce (replaces simple cone!)
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Visuals/PlanterBody", (0.0, 0.0, 0.28), (ow - 0.10, oh - 0.10, 0.56), mats["granite_curb"], tile_m=1.2)
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Visuals/PlanterCapRim", (0.0, 0.0, 0.59), (ow, oh, 0.08), mats["concrete_trim"], tile_m=1.2)
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Visuals/PlanterBaseKick", (0.0, 0.0, 0.04), (ow - 0.18, oh - 0.18, 0.08), mats["dark_graphite"])
            _sculpted_snow_pillow(stage, f"/World/Obstacles/{oid}/Visuals/PlanterSnowBed", (0.0, 0.0, 0.58), ow * 0.42, oh * 0.42, 0.18, mats["dry_snow"], rings=4, segments=16, seed=obs_idx + 11)
            _author_winter_spruce(stage, f"/World/Obstacles/{oid}/Visuals/WinterSpruce", (0.0, 0.0, 0.58), 1.12, mats, seed=obs_idx + 21)
            col_h = 3.6
        elif kind == "bench":
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "bench.usdc").resolve().as_posix())
            v_api.SetScale(Gf.Vec3f(ow / 2.25, oh / 0.72, 1.0))
            # Organic snow dusting pillow on winter bench seat & top backrest
            _sculpted_snow_pillow(stage, f"/World/Obstacles/{oid}/BenchSnowCap", (0.0, 0.04, 0.475), ow * 0.43, oh * 0.24, 0.065, mats["dry_snow"], rings=4, segments=14, seed=obs_idx + 5)
            _sculpted_snow_pillow(stage, f"/World/Obstacles/{oid}/BenchBackSnow", (0.0, -0.30, 0.89), ow * 0.40, 0.055, 0.045, mats["dry_snow"], rings=3, segments=12, seed=obs_idx + 9)
            col_h = 0.92
        elif kind == "trash_bin":
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "trash_bin.usdc").resolve().as_posix())
            _sculpted_snow_pillow(stage, f"/World/Obstacles/{oid}/BinSnowCap", (0.0, 0.0, 1.04), 0.16, 0.16, 0.05, mats["dry_snow"], rings=3, segments=10, seed=obs_idx + 7)
            col_h = 1.05
        else:
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/FallbackBox", (0.0, 0.0, 0.5), (ow, oh, 1.0), mats["granite_curb"])

        # Analytical solid LiDAR collider matching site.json footprint
        col = uv_box_mesh(stage, f"/World/Obstacles/{oid}/Collider", (0.0, 0.0, col_h * 0.5), (ow, oh, col_h), None, solid=True)
        UsdGeom.Imageable(col).MakeInvisible()

    # ------------------------------------------------------------------
    # 5B. Continuous Clearable 3D Snow Blanket (`/World/SnowBlanket/Tile_<i>`)
    # ------------------------------------------------------------------
    # Covers all 4 cleaning zones (E1, S1, G1, P1) with ~240-260 slightly overlapping
    # organic 3D snow slabs (no CollisionAPI!), keeping DOCK_WINTER, planters, benches,
    # bins, lamps, traffic cone, and exposed ice patches cleanly clear.
    blanket_scope = stage.DefinePrim("/World/SnowBlanket", "Scope")
    dock_x, dock_y = float(dock["x"]), float(dock["y"])
    app_x = float(dock.get("approach_x", dock_x + 2.4))
    app_y = float(dock.get("approach_y", dock_y))
    static_obstacles = list(site.get("static_obstacles", []))
    default_targets = list(site.get("default_targets", []))
    target_pitch_m = 1.56
    tile_idx = 0

    for z in site["zones"]:
        zid = str(z["id"])
        x0, y0, x1, y1 = [float(v) for v in z["rect_m"]]
        nx = max(1, int(round((x1 - x0) / target_pitch_m)))
        ny = max(1, int(round((y1 - y0) / target_pitch_m)))
        step_x = (x1 - x0) / nx
        step_y = (y1 - y0) / ny
        # Outer bevel skirt overlaps neighbors ~18% so no dark cobblestone cracks show before plowing
        tile_w = step_x * 1.18
        tile_h = step_y * 1.18

        for ix in range(nx):
            for iy in range(ny):
                tx = x0 + (ix + 0.5) * step_x
                ty = y0 + (iy + 0.5) * step_y

                # Keep DOCK_WINTER pad and approach corridor completely snow-free
                if math.hypot(tx - dock_x, ty - dock_y) < 3.2 or math.hypot(tx - app_x, ty - app_y) < 2.0:
                    continue

                # Avoid static obstacles (tree planters, benches, trash bins, street lamps)
                blocked = False
                for obs in static_obstacles:
                    ox, oy = float(obs["x"]), float(obs["y"])
                    okind = str(obs.get("kind", ""))
                    margin = 0.70 if okind == "tree_planter" else (0.62 if okind == "bench" else 0.55)
                    if abs(tx - ox) < (float(obs["w"]) * 0.5 + margin) and abs(ty - oy) < (float(obs["h"]) * 0.5 + margin):
                        blocked = True
                        break
                if blocked:
                    continue

                # Avoid traffic cone (large_obstacle) & keep glossy blue ice_patch exposed for CV
                for tgt in default_targets:
                    tkind = str(tgt.get("kind", ""))
                    rad_t = float(tgt.get("radius_m", 0.5))
                    if tkind == "large_obstacle":
                        if math.hypot(tx - float(tgt["x"]), ty - float(tgt["y"])) < rad_t + 0.75:
                            blocked = True
                            break
                    elif tkind == "ice_patch":
                        if math.hypot(tx - float(tgt["x"]), ty - float(tgt["y"])) < rad_t + 0.25:
                            blocked = True
                            break
                if blocked:
                    continue

                # Organic height variation strictly in 0.06..0.09 m + tiny checkerboard z-offset (zero z-fighting)
                wave = 0.5 + 0.5 * math.sin(tx * 0.37 + ty * 0.29 + tile_idx * 0.19)
                h_tile = 0.064 + 0.022 * wave
                micro_z = 0.0025 if ((ix + iy) % 2 == 0) else -0.0025

                _author_snow_blanket_tile(
                    stage,
                    f"/World/SnowBlanket/Tile_{tile_idx}",
                    (tx, ty),
                    (tile_w, tile_h),
                    h_tile,
                    mats["snow_blanket"],
                    tile_index=tile_idx,
                    zone_id=zid,
                    micro_z_offset=micro_z,
                )
                tile_idx += 1

    blanket_scope.CreateAttribute("cleaner:tileCount", Sdf.ValueTypeNames.Int, custom=True).Set(tile_idx)

    # ------------------------------------------------------------------
    # 6. Dynamic Winter Targets (`/World/Targets/<target_id>`, exact site.json XY)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Targets", "Scope")
    for idx, tgt in enumerate(site["default_targets"]):
        tid = str(tgt["id"])
        tkind = str(tgt["kind"])
        tx, ty = float(tgt["x"]), float(tgt["y"])
        rad = float(tgt.get("radius_m", 1.0))
        depth_cm = float(tgt.get("depth_cm", 10.0))

        t_xf = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}")
        UsdGeom.XformCommonAPI(t_xf).SetTranslate(Gf.Vec3d(tx, ty, 0.0))
        tp = t_xf.GetPrim()
        tp.CreateAttribute("cleaner:targetId", Sdf.ValueTypeNames.String, custom=True).Set(tid)
        tp.CreateAttribute("cleaner:zoneId", Sdf.ValueTypeNames.String, custom=True).Set(str(tgt.get("zone_id", "")))
        tp.CreateAttribute("cleaner:kind", Sdf.ValueTypeNames.String, custom=True).Set(tkind)
        tp.CreateAttribute("cleaner:radiusM", Sdf.ValueTypeNames.Double, custom=True).Set(rad)
        tp.CreateAttribute("cleaner:depthCm", Sdf.ValueTypeNames.Double, custom=True).Set(depth_cm)
        tp.CreateAttribute("cleaner:cleared", Sdf.ValueTypeNames.Bool, custom=True).Set(False)

        if tkind in ("dry_snow", "wet_snow"):
            m_xf = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/Mesh")
            m_api = UsdGeom.XformCommonAPI(m_xf)
            # Stand clearly proud above the 0.06..0.09 m fresh snow blanket as deeper wind-drifted mounds
            z_scale = max(0.72, (depth_cm / 100.0) / 0.15)
            yaw_m = float((idx * 47) % 360)
            m_api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_m))
            m_api.SetScale(Gf.Vec3f(rad, rad * 0.90, z_scale))
            m_xf.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            # strongerThanDescendants ensures dry_snow vs wet_snow PBR overrides internal Mat_SnowWhite!
            UsdShade.MaterialBindingAPI.Apply(m_xf.GetPrim()).Bind(
                mats[tkind], bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            # Multi-layer wind-sculpted secondary shoulder drifts (grouped under target prim so clear_target hides all!)
            ang1 = math.radians(yaw_m + 35.0)
            ang2 = math.radians(yaw_m + 195.0)
            pk_h = max(0.14, (depth_cm / 100.0) * 1.15)
            _sculpted_snow_pillow(
                stage,
                f"/World/Targets/{tid}/DriftLobeA",
                (math.cos(ang1) * rad * 0.42, math.sin(ang1) * rad * 0.42, 0.0),
                rad * 0.62,
                rad * 0.48,
                pk_h * 0.85,
                mats[tkind],
                rings=5,
                segments=18,
                seed=idx * 5 + 3,
                yaw_deg=yaw_m + 22.0,
            )
            _sculpted_snow_pillow(
                stage,
                f"/World/Targets/{tid}/DriftLobeB",
                (math.cos(ang2) * rad * 0.36, math.sin(ang2) * rad * 0.36, 0.0),
                rad * 0.54,
                rad * 0.44,
                pk_h * 0.72,
                mats[tkind],
                rings=5,
                segments=18,
                seed=idx * 7 + 9,
                yaw_deg=yaw_m - 30.0,
            )
            if tkind == "wet_snow":
                # Subtle damp meltwater-slush skirt around heavy wet snow drifts
                textured_disc_mesh(
                    stage,
                    f"/World/Targets/{tid}/SlushSkirt",
                    (0.0, 0.0, 0.004),
                    rad * 1.12,
                    0.010,
                    mats["wet_snow"],
                    seed=idx + 41,
                )
        elif tkind == "ice_patch":
            textured_disc_mesh(
                stage,
                f"/World/Targets/{tid}/IceDisc",
                (0.0, 0.0, 0.005),
                rad * 1.05,
                max(0.014, depth_cm / 100.0),
                mats["ice_patch"],
                seed=idx + 11,
            )
        elif tkind == "large_obstacle":
            cone = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/ConeMesh")
            cone.GetPrim().GetReferences().AddReference((mesh_dir / "traffic_cone.usdc").resolve().as_posix())
            base_snow = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/SnowBase")
            UsdGeom.XformCommonAPI(base_snow).SetScale(Gf.Vec3f(rad * 1.35, rad * 1.25, 0.48))
            base_snow.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            UsdShade.MaterialBindingAPI.Apply(base_snow.GetPrim()).Bind(
                mats["dry_snow"], bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            col = uv_box_mesh(stage, f"/World/Targets/{tid}/Collider", (0.0, 0.0, 0.38), (rad * 1.2, rad * 1.2, 0.76), None, solid=True)
            UsdGeom.Imageable(col).MakeInvisible()

    # ------------------------------------------------------------------
    # 7. 3-Module CleanBot S1 at `robot_spawn` & 101-Joint NVIDIA Pedestrian
    # ------------------------------------------------------------------
    spawn = site["robot_spawn"]
    author_cleanbot_into_stage(
        stage,
        robot_root_path="/World/Robot",
        root=root,
        default_attachment=str(site["attachment_type"]),
        isaac_assets_root=isaac_assets_root,
        spawn_xyz=(float(spawn["x"]), float(spawn["y"]), 0.0),
        spawn_yaw_deg=float(spawn.get("yaw_deg", 0.0)),
    )

    ped = site["pedestrian_patrol"]
    actor_id = str(ped.get("actor_id", "Pedestrian01"))
    # Park Pedestrian01 on the sidewalk by the main campus entrance (outside zone P1, never blocks snow_09!)
    ped_prim = add_pedestrian_actor(
        stage,
        prim_path=f"/World/Actors/{actor_id}",
        position=PEDESTRIAN_PARK_POS,
        yaw_deg=PEDESTRIAN_PARK_YAW_DEG,
        active=False,
        animation="idle",
        waypoints=ped["waypoints"],
    )
    ped_prim.CreateAttribute("cleaner:parkPosition", Sdf.ValueTypeNames.Double3, custom=True).Set(
        Gf.Vec3d(*PEDESTRIAN_PARK_POS)
    )
    ped_prim.CreateAttribute("cleaner:parkYawDeg", Sdf.ValueTypeNames.Double, custom=True).Set(
        float(PEDESTRIAN_PARK_YAW_DEG)
    )

    # ------------------------------------------------------------------
    # 8. 3 USD Lighting Variants (`day`, `dusk`, `night`) on `/World`
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Lights", "Scope")

    def _author_lighting_preset(preset: str) -> None:
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/SkyDome")
        sun = UsdLux.DistantLight.Define(stage, "/World/Lights/SunLight")
        dome_api = UsdLux.LightAPI(dome.GetPrim())
        sun_api = UsdLux.LightAPI(sun.GetPrim())
        sun_xf = UsdGeom.XformCommonAPI(sun)

        if preset == "day":
            # Balanced winter RTX daylight: prevents sky/sun specular blowout on dark wet cobblestone while keeping dry_snow crisp white
            dome.CreateIntensityAttr(420.0)
            dome.CreateExposureAttr(-0.35)
            dome.CreateColorAttr(Gf.Vec3f(0.80, 0.88, 1.0))
            dome_api.CreateSpecularAttr(0.08)
            sun.CreateIntensityAttr(1600.0)
            sun.CreateExposureAttr(-0.30)
            sun.CreateColorAttr(Gf.Vec3f(0.98, 0.95, 0.90))
            sun.CreateAngleAttr(2.4)
            sun_api.CreateSpecularAttr(0.18)
            sun_xf.SetRotate(Gf.Vec3f(-50.0, 22.0, -35.0))
            lamp_intensity = 0.0
        elif preset == "dusk":
            dome.CreateIntensityAttr(130.0)
            dome.CreateExposureAttr(-0.20)
            dome.CreateColorAttr(Gf.Vec3f(0.36, 0.44, 0.72))
            dome_api.CreateSpecularAttr(0.08)
            sun.CreateIntensityAttr(420.0)
            sun.CreateExposureAttr(-0.20)
            sun.CreateColorAttr(Gf.Vec3f(1.0, 0.58, 0.30))
            sun.CreateAngleAttr(2.8)
            sun_api.CreateSpecularAttr(0.22)
            sun_xf.SetRotate(Gf.Vec3f(-18.0, 34.0, -68.0))
            lamp_intensity = 15000.0
        else:  # night
            dome.CreateIntensityAttr(26.0)
            dome.CreateExposureAttr(0.0)
            dome.CreateColorAttr(Gf.Vec3f(0.14, 0.22, 0.42))
            dome_api.CreateSpecularAttr(0.06)
            sun.CreateIntensityAttr(32.0)
            sun.CreateExposureAttr(0.0)
            sun.CreateColorAttr(Gf.Vec3f(0.55, 0.68, 0.95))
            sun.CreateAngleAttr(1.4)
            sun_api.CreateSpecularAttr(0.18)
            sun_xf.SetRotate(Gf.Vec3f(-62.0, 10.0, 40.0))
            lamp_intensity = 36000.0

        for oid, lx, ly in lamp_positions:
            sl = UsdLux.SphereLight.Define(stage, f"/World/Lights/StreetLamp_{oid}")
            sl.CreateRadiusAttr(0.22)
            sl.CreateIntensityAttr(lamp_intensity)
            sl.CreateColorAttr(Gf.Vec3f(1.0, 0.84, 0.58))
            UsdLux.LightAPI(sl.GetPrim()).CreateSpecularAttr(0.35)
            UsdGeom.XformCommonAPI(sl).SetTranslate(Gf.Vec3d(lx, ly, 4.25))

    lset = world.GetVariantSets().AddVariantSet("lighting")
    for preset in ("day", "dusk", "night"):
        lset.AddVariant(preset)
        lset.SetVariantSelection(preset)
        with lset.GetVariantEditContext():
            _author_lighting_preset(preset)
    lset.SetVariantSelection("day")

    # ------------------------------------------------------------------
    # 9. Review Cameras
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Review", "Scope")
    _add_review_camera(stage, "Overview", (-21.0, -18.0, 12.5), (1.0, 1.0, 0.6), focal=18.0)
    _add_review_camera(stage, "Plan", (0.0, 0.0, 32.0), (0.0, 0.0, 0.0), ortho_span=42.0)
    _add_review_camera(stage, "Dock", (-12.5, -6.8, 2.1), (-17.2, -10.8, 0.65), focal=22.0)
    _add_review_camera(stage, "Plaza", (15.5, -13.0, 6.5), (-2.0, 2.0, 0.5), focal=20.0)

    export_stage_with_relative_paths(stage, out_path, root)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_USD)
    parser.add_argument("--isaac-assets-root", type=str, default=None)
    args = parser.parse_args()
    out = build_street_plaza_stage(root=ROOT, out_path=args.output, isaac_assets_root=args.isaac_assets_root)
    print(f"Built Street Plaza OpenUSD: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
