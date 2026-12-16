"""PBR OpenUSD Builder for `campus_hall` (Module #2: Indoor Campus Vacuum Hall, 32 x 24 m).

Reads `sites/campus_hall/site.json` strictly so every zone, dock station, column, bench,
coffee kiosk, planter, trash bin, pedestrian patrol start, and default dry-trash / wet-hazard /
backpack target matches the planner and SCADA map coordinates to the millimeter.

Outputs: `scenes/campus_hall.usda`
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

SITE_JSON_PATH = ROOT / "sites" / "campus_hall" / "site.json"
DEFAULT_OUTPUT_USD = ROOT / "scenes" / "campus_hall.usda"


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
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 120.0))
    if ortho_span:
        cam.CreateProjectionAttr("orthographic")
        cam.CreateHorizontalApertureAttr(float(ortho_span) * 10.0)
        cam.CreateVerticalApertureAttr(float(ortho_span) * 10.0 / 1.35)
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
    """Author a UV-mapped tapered cylinder/cone mesh (pendant shades, cups, trunks, spruces)."""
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
        rbi = max(0.004, rb * mod)
        rti = max(0.004, rt * (1.0 + jagged * 0.35 * math.sin(th * 4.0 + seed)))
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

    c_top = len(pts)
    pts.append(Gf.Vec3f(cx, cy, z1))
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


def _foliage_cluster_mesh(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    material: Any,
    *,
    u_seg: int = 12,
    v_seg: int = 8,
    bump: float = 0.14,
    seed: int = 1,
) -> Any:
    """Author an organic bumpy ellipsoid canopy cluster for indoor atrium trees & plants."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, *_ = import_pxr()
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    rx, ry, rz = (float(radii[0]), float(radii[1]), float(radii[2]))

    pts: list[Any] = []
    uvs: list[Any] = []
    rings: list[list[int]] = []

    top_idx = len(pts)
    pts.append(Gf.Vec3f(cx, cy, cz + rz))
    uvs.append(Gf.Vec2f(0.5, 1.0))

    for vi in range(1, v_seg):
        phi = (vi / float(v_seg)) * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        row: list[int] = []
        for ui in range(u_seg):
            th = (ui / float(u_seg)) * math.tau
            mod = 1.0 + bump * (
                0.55 * math.sin(th * 3.0 + phi * 2.0 + seed)
                + 0.45 * math.cos(th * 5.0 - phi * 3.0 + seed * 1.7)
            )
            px = cx + rx * sp * math.cos(th) * mod
            py = cy + ry * sp * math.sin(th) * mod
            pz = cz + rz * cp * mod
            row.append(len(pts))
            pts.append(Gf.Vec3f(px, py, pz))
            uvs.append(Gf.Vec2f(ui / float(u_seg), 1.0 - vi / float(v_seg)))
        rings.append(row)

    bot_idx = len(pts)
    pts.append(Gf.Vec3f(cx, cy, cz - rz))
    uvs.append(Gf.Vec2f(0.5, 0.0))

    counts: list[int] = []
    indices: list[int] = []
    for ui in range(u_seg):
        u2 = (ui + 1) % u_seg
        counts.append(3)
        indices.extend([top_idx, rings[0][ui], rings[0][u2]])
    for ri in range(len(rings) - 1):
        a, b = rings[ri], rings[ri + 1]
        for ui in range(u_seg):
            u2 = (ui + 1) % u_seg
            counts.append(4)
            indices.extend([a[ui], b[ui], b[u2], a[u2]])
    last = rings[-1]
    for ui in range(u_seg):
        u2 = (ui + 1) % u_seg
        counts.append(3)
        indices.extend([bot_idx, last[u2], last[ui]])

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


def _author_indoor_atrium_planter(
    stage: Any,
    parent_path: str,
    ow: float,
    oh: float,
    mats: dict[str, Any],
) -> None:
    """Modern architectural indoor planter with lush multi-stem leafy Ficus tree (NO outdoor snow!)."""
    _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
    UsdGeom.Xform.Define(stage, parent_path)

    # Recessed dark kickbase + sleek architectural terrazzo/concrete planter + 4-bar hollow wood rim + visible dark soil!
    uv_box_mesh(stage, f"{parent_path}/KickBase", (0.0, 0.0, 0.04), (ow - 0.14, oh - 0.14, 0.08), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/PlanterBox", (0.0, 0.0, 0.28), (ow - 0.04, oh - 0.04, 0.42), mats["terrazzo_planter"])
    rim_t = 0.09
    uv_box_mesh(stage, f"{parent_path}/WoodRimN", (0.0, (oh - rim_t) * 0.5, 0.525), (ow, rim_t, 0.06), mats["wood_slats"], tile_m=1.2)
    uv_box_mesh(stage, f"{parent_path}/WoodRimS", (0.0, -(oh - rim_t) * 0.5, 0.525), (ow, rim_t, 0.06), mats["wood_slats"], tile_m=1.2)
    uv_box_mesh(stage, f"{parent_path}/WoodRimE", ((ow - rim_t) * 0.5, 0.0, 0.525), (rim_t, oh - 2.0 * rim_t, 0.06), mats["wood_slats"], tile_m=1.2)
    uv_box_mesh(stage, f"{parent_path}/WoodRimW", (-(ow - rim_t) * 0.5, 0.0, 0.525), (rim_t, oh - 2.0 * rim_t, 0.06), mats["wood_slats"], tile_m=1.2)
    uv_box_mesh(stage, f"{parent_path}/SoilMulch", (0.0, 0.0, 0.505), (ow - 0.19, oh - 0.19, 0.04), mats["soil_mulch"])

    # Multi-stem indoor Ficus woody trunks
    stems = (
        ("MainTrunk", (0.0, 0.0, 1.18), 0.062, 0.032, 1.40),
        ("StemA", (0.14, 0.11, 1.02), 0.036, 0.020, 1.06),
        ("StemB", (-0.15, -0.09, 0.96), 0.034, 0.018, 0.94),
    )
    for sname, spos, rb, rt, sh in stems:
        _tapered_cylinder_mesh(stage, f"{parent_path}/{sname}", spos, rb, rt, sh, mats["indoor_bark"], segments=10)

    # Layered lush leafy green canopy clusters (varied light/mid/deep botanical greens)
    canopy_clusters = (
        (0.0, 0.0, 2.08, (0.46, 0.44, 0.34), "leaf_mid", 1),
        (0.32, 0.18, 1.82, (0.36, 0.34, 0.28), "leaf_bright", 2),
        (-0.30, 0.22, 1.88, (0.34, 0.32, 0.26), "leaf_deep", 3),
        (0.24, -0.26, 1.74, (0.35, 0.34, 0.26), "leaf_deep", 4),
        (-0.28, -0.24, 1.70, (0.34, 0.32, 0.25), "leaf_bright", 5),
        (0.04, 0.02, 2.38, (0.30, 0.28, 0.22), "leaf_bright", 6),
        # Lower lush monstera/fern foliage spilling over planter edge
        (0.32, -0.04, 0.72, (0.28, 0.26, 0.19), "leaf_deep", 7),
        (-0.28, 0.26, 0.70, (0.26, 0.25, 0.18), "leaf_mid", 8),
        (-0.06, -0.32, 0.68, (0.27, 0.24, 0.17), "leaf_bright", 9),
    )
    for ci, (fx, fy, fz, rads, mkey, sd) in enumerate(canopy_clusters):
        _foliage_cluster_mesh(stage, f"{parent_path}/LeafCluster_{ci}", (fx, fy, fz), rads, mats[mkey], seed=sd)


def _author_outdoor_winter_spruce(
    stage: Any,
    parent_path: str,
    base_xyz: tuple[float, float, float],
    scale: float,
    mats: dict[str, Any],
    seed: int = 1,
) -> None:
    """Winter snow-dusted spruce outside the panoramic curtain wall for realistic campus continuity."""
    _Gf, _Sdf, _Usd, UsdGeom, *_ = import_pxr()
    UsdGeom.Xform.Define(stage, parent_path)
    bx, by, bz = (float(base_xyz[0]), float(base_xyz[1]), float(base_xyz[2]))
    s = float(scale)

    _tapered_cylinder_mesh(stage, f"{parent_path}/Trunk", (bx, by, bz + 0.70 * s), 0.13 * s, 0.05 * s, 1.40 * s, mats["indoor_bark"], segments=10, seed=seed)
    tiers = (
        (0.95, 0.96, 0.18, 0.88),
        (1.52, 0.78, 0.14, 0.80),
        (2.04, 0.60, 0.10, 0.70),
        (2.50, 0.40, 0.05, 0.58),
    )
    for ti, (tz, rb, rt, th) in enumerate(tiers):
        yaw = (seed * 41 + ti * 31) % 360
        _tapered_cylinder_mesh(
            stage,
            f"{parent_path}/Bough_{ti}",
            (bx, by, bz + tz * s),
            rb * s,
            rt * s,
            th * s,
            mats["outdoor_pine"],
            segments=12,
            jagged=0.18,
            seed=seed * 9 + ti,
            yaw_deg=yaw,
        )
        _tapered_cylinder_mesh(
            stage,
            f"{parent_path}/Snow_{ti}",
            (bx, by, bz + (tz + 0.09) * s),
            rb * 0.82 * s,
            max(0.02, rt * 0.75 * s),
            th * 0.54 * s,
            mats["outdoor_snow"],
            segments=12,
            jagged=0.15,
            seed=seed * 9 + ti + 3,
            yaw_deg=yaw + 12.0,
        )


def _author_coffee_kiosk(
    stage: Any,
    parent_path: str,
    ow: float,
    oh: float,
    mats: dict[str, Any],
) -> None:
    """Rich architectural CAMPUS COFFEE kiosk (espresso machine, pastry display, pendant lamps, menu)."""
    # 1. Counter base, recessed kickplate, subtle warm LED toe-kick, and polished espresso granite countertop
    uv_box_mesh(stage, f"{parent_path}/CounterKick", (0.04, 0.0, 0.06), (ow - 0.14, oh - 0.10, 0.12), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/CounterToeGlow", (-ow * 0.44, 0.0, 0.09), (0.03, oh - 0.24, 0.035), mats["warm_pendant_glow"], no_shadow=True)
    uv_box_mesh(stage, f"{parent_path}/CounterBase", (0.0, 0.0, 0.61), (ow, oh, 0.98), mats["wood_slats"], tile_m=1.1)
    uv_box_mesh(stage, f"{parent_path}/CounterTop", (-0.02, 0.0, 1.14), (ow + 0.10, oh + 0.10, 0.08), mats["kiosk_counter"])

    # 2. Backbar wall, storage credenza, dual floating wood shelves, menu boards & coffee bean tins
    uv_box_mesh(stage, f"{parent_path}/BackWall", (ow * 0.38, 0.0, 1.48), (0.34, oh, 2.96), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/BackCredenza", (ow * 0.18, 0.0, 0.52), (0.44, oh - 0.20, 1.04), mats["kiosk_counter"])
    for si, sz in enumerate((1.58, 2.02)):
        uv_box_mesh(stage, f"{parent_path}/BackShelf_{si}", (ow * 0.16, 0.0, sz), (0.28, oh - 0.44, 0.04), mats["wood_slats"], tile_m=1.0)
    # Stocked coffee canisters & syrups along shelves
    for ci, (cy_pos, cz_pos, mkey) in enumerate((
        (-1.10, 1.72, "ceramic_white"),
        (-0.82, 1.72, "brass_accent"),
        (-0.55, 1.72, "pastry_gold"),
        (0.58, 1.72, "ceramic_white"),
        (0.86, 1.72, "brass_accent"),
        (1.12, 1.72, "kiosk_counter"),
        (-0.92, 2.16, "brass_accent"),
        (-0.62, 2.16, "ceramic_white"),
        (0.70, 2.16, "ceramic_white"),
        (1.00, 2.16, "pastry_gold"),
    )):
        _tapered_cylinder_mesh(stage, f"{parent_path}/Canister_{ci}", (ow * 0.14, cy_pos, cz_pos), 0.055, 0.055, 0.22, mats[mkey], segments=12)
    # Illuminated menu chalkboards flush on BackWall (front of BackWall is at x = ow * 0.38 - 0.17 = 0.59)
    for mi, my_pos in enumerate((-0.44, 0.44)):
        uv_box_mesh(stage, f"{parent_path}/MenuFrame_{mi}", (0.56, my_pos, 2.24), (0.04, 0.74, 0.58), mats["brass_accent"])
        uv_box_mesh(stage, f"{parent_path}/MenuBoard_{mi}", (0.532, my_pos, 2.24), (0.02, 0.66, 0.50), mats["menu_board"])
        # Crisp chalk menu header & line strips so the boards read clearly as café menus!
        uv_box_mesh(stage, f"{parent_path}/MenuHeader_{mi}", (0.518, my_pos, 2.40), (0.01, 0.52, 0.045), mats["pastry_gold"], no_shadow=True)
        for li in range(4):
            uv_box_mesh(stage, f"{parent_path}/MenuLine_{mi}_{li}", (0.518, my_pos, 2.30 - li * 0.085), (0.01, 0.50, 0.020), mats["ceramic_white"], no_shadow=True)

    # 3. Commercial 2-Group Brushed-Steel Espresso Machine + Coffee Grinder on CounterTop (z = 1.18+)
    ex, ey = -0.20, -0.58
    uv_box_mesh(stage, f"{parent_path}/EspressoBody", (ex, ey, 1.42), (0.48, 0.72, 0.46), mats["brushed_aluminum"], tile_m=0.8)
    uv_box_mesh(stage, f"{parent_path}/EspressoFace", (ex - 0.245, ey, 1.48), (0.03, 0.68, 0.18), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/EspressoDripTray", (ex - 0.26, ey, 1.21), (0.14, 0.66, 0.05), mats["brushed_aluminum"])
    for gi, gy_off in enumerate((-0.16, 0.16)):
        _tapered_cylinder_mesh(stage, f"{parent_path}/GroupHead_{gi}", (ex - 0.26, ey + gy_off, 1.35), 0.045, 0.048, 0.09, mats["dark_graphite"], segments=12)
        _tapered_cylinder_mesh(stage, f"{parent_path}/EspressoCup_{gi}", (ex - 0.26, ey + gy_off, 1.265), 0.032, 0.038, 0.065, mats["ceramic_white"], segments=12)
    # Stacked ceramic latte cups on top cup-warmer tray
    for ti, ty_off in enumerate((-0.20, -0.06, 0.08, 0.22)):
        _tapered_cylinder_mesh(stage, f"{parent_path}/WarmerCup_{ti}", (ex, ey + ty_off, 1.69), 0.034, 0.042, 0.085, mats["ceramic_white"], segments=12)
    # Espresso bean grinder right beside machine
    uv_box_mesh(stage, f"{parent_path}/GrinderBase", (-0.22, -1.16, 1.33), (0.24, 0.20, 0.30), mats["dark_graphite"])
    _tapered_cylinder_mesh(stage, f"{parent_path}/GrinderHopper", (-0.22, -1.16, 1.59), 0.04, 0.105, 0.22, mats["curtain_glass"], segments=14)

    # 4. Illuminated Glass Pastry Display Case on right side of counter (y = +0.58)
    px, py = -0.34, 0.62
    uv_box_mesh(stage, f"{parent_path}/PastryBase", (px, py, 1.23), (0.56, 0.96, 0.10), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/PastryShelf", (px, py, 1.42), (0.48, 0.88, 0.02), mats["brushed_aluminum"])
    uv_box_mesh(stage, f"{parent_path}/PastryGlass", (px, py, 1.44), (0.54, 0.94, 0.42), mats["curtain_glass"])
    uv_box_mesh(stage, f"{parent_path}/PastryTopTrim", (px, py, 1.66), (0.56, 0.96, 0.03), mats["dark_graphite"])
    for pi, (py_off, pz_off) in enumerate(((-0.28, 1.32), (0.0, 1.32), (0.28, 1.32), (-0.20, 1.48), (0.18, 1.48))):
        _foliage_cluster_mesh(stage, f"{parent_path}/Pastry_{pi}", (px, py + py_off, pz_off), (0.085, 0.095, 0.055), mats["pastry_gold"], u_seg=8, v_seg=6, bump=0.10, seed=pi + 1)

    # 5. POS Tablet Terminal & Takeaway Cup Stack at counter center (y = 0.0)
    uv_box_mesh(stage, f"{parent_path}/PosStand", (-0.42, 0.0, 1.26), (0.12, 0.14, 0.16), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/PosScreen", (-0.46, 0.0, 1.39), (0.03, 0.26, 0.18), mats["pos_screen"], no_shadow=True)
    _tapered_cylinder_mesh(stage, f"{parent_path}/CupStack", (-0.52, -0.22, 1.34), 0.042, 0.048, 0.30, mats["ceramic_white"], segments=12)

    # 6. Overhead Canopy with Warm Cedar Soffit, 3 Hanging Brass Pendant Lamps & Illuminated Sign
    uv_box_mesh(stage, f"{parent_path}/Canopy", (0.0, 0.0, 2.98), (ow + 0.18, oh + 0.18, 0.28), mats["dark_graphite"])
    uv_box_mesh(stage, f"{parent_path}/CanopySoffit", (-0.06, 0.0, 2.83), (ow, oh, 0.04), mats["wood_slats"], tile_m=1.0)
    # Vertical steel canopy columns on front corners
    for s_i, cy_col in enumerate((-oh * 0.47, oh * 0.47)):
        uv_box_mesh(stage, f"{parent_path}/CanopyPost_{s_i}", (-ow * 0.45, cy_col, 2.02), (0.08, 0.08, 1.72), mats["dark_graphite"])
    # 3 Warm architectural pendant lamps hanging over counter
    for l_i, ly_p in enumerate((-0.95, 0.0, 0.95)):
        _tapered_cylinder_mesh(stage, f"{parent_path}/PendantCord_{l_i}", (-0.36, ly_p, 2.58), 0.008, 0.008, 0.48, mats["dark_graphite"], segments=8)
        _tapered_cylinder_mesh(stage, f"{parent_path}/PendantShade_{l_i}", (-0.36, ly_p, 2.28), 0.13, 0.042, 0.18, mats["brass_accent"], segments=16)
        _tapered_cylinder_mesh(stage, f"{parent_path}/PendantBulb_{l_i}", (-0.36, ly_p, 2.21), 0.045, 0.045, 0.06, mats["warm_pendant_glow"], segments=12)

    textured_vertical_sign(stage, f"{parent_path}/KioskSign", (-ow * 0.5 - 0.10, 0.0, 2.98), oh * 0.88, 0.44, 180.0, mats["coffee_kiosk_sign"])


def build_campus_hall_stage(
    *,
    root: Path = ROOT,
    out_path: Path = DEFAULT_OUTPUT_USD,
    isaac_assets_root: str | None = None,
) -> Path:
    Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    site = json.loads((root / "sites" / "campus_hall" / "site.json").read_text(encoding="utf-8"))
    tex_info = ensure_textures(root, size=1024, force=False)
    pbr = tex_info["pbr"]
    signs = tex_info["signs"]
    mesh_dir = root / "assets" / "meshes"

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().documentation = "CleanBot S1 — Indoor Campus Hall Vacuum PBR Scene (32x24 m)."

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
        "campus_porcelain",
        "wet_puddle",
        "plaster_wall",
        "brushed_aluminum",
        "dark_graphite",
        "wood_slats",
        "safety_stripes",
        "dry_snow",
        "campus_brick",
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
    # Balance polished porcelain tile specular so overhead LED panels don't wash out indoor dry_trash vs wet_puddle
    porc_rgh = stage.GetPrimAtPath("/World/Materials/campus_porcelain/RoughnessTex")
    if porc_rgh and porc_rgh.IsValid():
        r_sh = UsdShade.Shader(porc_rgh)
        r_sh.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.70, 0.70, 0.70, 1.0))
        r_sh.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.24, 0.24, 0.24, 0.0))
    porc_surf = stage.GetPrimAtPath("/World/Materials/campus_porcelain/Surface")
    if porc_surf and porc_surf.IsValid():
        UsdShade.Shader(porc_surf).CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.32)
    mats["curtain_glass"] = define_pbr_material(stage, "/World/Materials/curtain_glass", diffuse_color=(0.74, 0.85, 0.94), roughness=0.05, opacity=0.24)
    mats["ceiling_diffuser"] = define_pbr_material(
        stage, "/World/Materials/ceiling_diffuser", diffuse_color=(0.98, 0.99, 1.0), roughness=0.20, emissive_color=(2.25, 2.30, 2.40)
    )
    mats["zone_line"] = define_pbr_material(stage, "/World/Materials/zone_line", diffuse_color=(0.14, 0.62, 0.50), roughness=0.45)
    mats["floor_inlay"] = define_pbr_material(stage, "/World/Materials/floor_inlay", diffuse_color=(0.24, 0.27, 0.31), roughness=0.32)
    mats["entrance_mat"] = define_pbr_material(stage, "/World/Materials/entrance_mat", diffuse_color=(0.045, 0.050, 0.060), roughness=0.95)
    mats["kiosk_counter"] = define_pbr_material(stage, "/World/Materials/kiosk_counter", diffuse_color=(0.14, 0.11, 0.09), roughness=0.24)
    mats["brass_accent"] = define_pbr_material(stage, "/World/Materials/brass_accent", diffuse_color=(0.78, 0.56, 0.24), metallic=0.88, roughness=0.26)
    mats["ceramic_white"] = define_pbr_material(stage, "/World/Materials/ceramic_white", diffuse_color=(0.94, 0.93, 0.90), roughness=0.18)
    mats["pastry_gold"] = define_pbr_material(stage, "/World/Materials/pastry_gold", diffuse_color=(0.76, 0.48, 0.18), roughness=0.68)
    mats["menu_board"] = define_pbr_material(stage, "/World/Materials/menu_board", diffuse_color=(0.025, 0.028, 0.034), roughness=0.72)
    mats["outdoor_win_glow"] = define_pbr_material(stage, "/World/Materials/outdoor_win_glow", diffuse_color=(0.94, 0.82, 0.60), roughness=0.55, emissive_color=(0.85, 0.68, 0.42))
    mats["concrete_trim"] = define_pbr_material(stage, "/World/Materials/concrete_trim", diffuse_color=(0.68, 0.69, 0.67), roughness=0.76)
    mats["pos_screen"] = define_pbr_material(stage, "/World/Materials/pos_screen", diffuse_color=(0.18, 0.55, 0.85), roughness=0.14, emissive_color=(0.28, 0.64, 0.96))
    mats["warm_pendant_glow"] = define_pbr_material(stage, "/World/Materials/warm_pendant_glow", diffuse_color=(1.0, 0.88, 0.64), roughness=0.18, emissive_color=(2.6, 1.85, 0.95))
    mats["terrazzo_planter"] = define_pbr_material(stage, "/World/Materials/terrazzo_planter", diffuse_color=(0.78, 0.77, 0.74), roughness=0.58)
    mats["soil_mulch"] = define_pbr_material(stage, "/World/Materials/soil_mulch", diffuse_color=(0.14, 0.10, 0.07), roughness=0.94)
    mats["indoor_bark"] = define_pbr_material(stage, "/World/Materials/indoor_bark", diffuse_color=(0.26, 0.17, 0.11), roughness=0.86)
    mats["leaf_bright"] = define_pbr_material(stage, "/World/Materials/leaf_bright", diffuse_color=(0.18, 0.46, 0.16), roughness=0.58)
    mats["leaf_mid"] = define_pbr_material(stage, "/World/Materials/leaf_mid", diffuse_color=(0.11, 0.34, 0.12), roughness=0.62)
    mats["leaf_deep"] = define_pbr_material(stage, "/World/Materials/leaf_deep", diffuse_color=(0.06, 0.24, 0.09), roughness=0.66)
    mats["outdoor_pine"] = define_pbr_material(stage, "/World/Materials/outdoor_pine", diffuse_color=(0.07, 0.20, 0.10), roughness=0.82)
    mats["outdoor_snow"] = mats["dry_snow"]
    mats["paper_flyer"] = define_pbr_material(stage, "/World/Materials/paper_flyer", diffuse_color=(0.94, 0.90, 0.76), roughness=0.78)
    mats["paper_accent"] = define_pbr_material(stage, "/World/Materials/paper_accent", diffuse_color=(0.86, 0.42, 0.18), roughness=0.68)
    mats["dock_campus_sign"] = define_pbr_material(
        stage,
        "/World/Materials/dock_campus_sign",
        albedo_path=signs["dock_campus_sign"],
        emissive_texture_path=signs["dock_campus_sign"],
        emissive_scale=0.35,
        roughness=0.38,
        wrap="clamp",
    )
    mats["coffee_kiosk_sign"] = define_pbr_material(
        stage,
        "/World/Materials/coffee_kiosk_sign",
        albedo_path=signs["coffee_kiosk_sign"],
        emissive_texture_path=signs["coffee_kiosk_sign"],
        emissive_scale=0.32,
        roughness=0.38,
        wrap="clamp",
    )

    # ------------------------------------------------------------------
    # 1. Indoor Campus Hall Shell: 32x24 m Porcelain Floor, Glazing, Ceiling
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Environment", "Xform")
    b = site["bounds_m"]
    w_m = float(b["width"])
    h_m = float(b["height"])
    ceil_z = float(b["ceiling_z"])
    cx = 0.5 * (float(b["x_min"]) + float(b["x_max"]))
    cy = 0.5 * (float(b["y_min"]) + float(b["y_max"]))

    # Exterior snowy winter campus courtyard visible THROUGH North & East panoramic curtain walls!
    uv_box_mesh(stage, "/World/Environment/OutdoorSnowCourtyard", (cx + 12.0, cy + 12.0, -0.15), (84.0, 70.0, 0.24), mats["outdoor_snow"], tile_m=4.0)
    uv_box_mesh(stage, "/World/Environment/OutdoorTerraceNorth", (cx + 2.2, float(b["y_max"]) + 1.8, -0.06), (w_m + 8.4, 3.4, 0.12), mats["floor_inlay"], tile_m=2.0)
    uv_box_mesh(stage, "/World/Environment/OutdoorTerraceEast", (float(b["x_max"]) + 1.8, cy + 1.8, -0.06), (3.4, h_m + 7.6, 0.12), mats["floor_inlay"], tile_m=2.0)
    # Distant brick winter campus courtyard wings WITH articulated cornice & warm glowing windows!
    uv_box_mesh(stage, "/World/Environment/OutdoorCampusWingN", (4.0, float(b["y_max"]) + 13.5, 4.2), (56.0, 2.2, 8.4), mats["campus_brick"], tile_m=2.6)
    uv_box_mesh(stage, "/World/Environment/OutdoorCampusWingNCornice", (4.0, float(b["y_max"]) + 12.32, 8.22), (56.4, 0.36, 0.36), mats["concrete_trim"])
    uv_box_mesh(stage, "/World/Environment/OutdoorCampusWingNSnow", (4.0, float(b["y_max"]) + 13.5, 8.48), (56.4, 2.4, 0.22), mats["outdoor_snow"], tile_m=3.0)
    for wi, wx_bg in enumerate((-15.0, -9.5, -4.0, 1.5, 7.0, 12.5, 18.0, 23.5)):
        for fi, wz_bg in enumerate((2.4, 5.8)):
            uv_box_mesh(stage, f"/World/Environment/OutdoorWinNFrame_{wi}_{fi}", (wx_bg, float(b["y_max"]) + 12.36, wz_bg), (2.4, 0.12, 2.3), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Environment/OutdoorWinNGlow_{wi}_{fi}", (wx_bg, float(b["y_max"]) + 12.28, wz_bg), (2.1, 0.04, 2.0), mats["outdoor_win_glow"], no_shadow=True)
    uv_box_mesh(stage, "/World/Environment/OutdoorCampusWingE", (float(b["x_max"]) + 14.0, 2.0, 4.0), (2.2, 42.0, 8.0), mats["campus_brick"], tile_m=2.6)
    uv_box_mesh(stage, "/World/Environment/OutdoorCampusWingECornice", (float(b["x_max"]) + 12.82, 2.0, 7.82), (0.36, 42.4, 0.36), mats["concrete_trim"])
    uv_box_mesh(stage, "/World/Environment/OutdoorCampusWingESnow", (float(b["x_max"]) + 14.0, 2.0, 8.08), (2.4, 42.4, 0.22), mats["outdoor_snow"], tile_m=3.0)
    for wi, wy_bg in enumerate((-10.5, -5.0, 0.5, 6.0, 11.5, 17.0)):
        for fi, wz_bg in enumerate((2.4, 5.6)):
            uv_box_mesh(stage, f"/World/Environment/OutdoorWinEFrame_{wi}_{fi}", (float(b["x_max"]) + 12.86, wy_bg, wz_bg), (0.12, 2.4, 2.2), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Environment/OutdoorWinEGlow_{wi}_{fi}", (float(b["x_max"]) + 12.78, wy_bg, wz_bg), (0.04, 2.1, 1.9), mats["outdoor_win_glow"], no_shadow=True)
    # Winter snow-flocked courtyard evergreens visible outside the glass
    outdoor_trees = (
        ("OutdoorSpruce_N1", (-11.0, 17.5, -0.08), 1.55),
        ("OutdoorSpruce_N2", (-2.0, 19.0, -0.08), 1.75),
        ("OutdoorSpruce_N3", (8.5, 17.2, -0.08), 1.48),
        ("OutdoorSpruce_NE", (19.8, 16.0, -0.08), 1.65),
        ("OutdoorSpruce_E1", (21.5, 6.2, -0.08), 1.50),
        ("OutdoorSpruce_E2", (20.8, -2.8, -0.08), 1.60),
        ("OutdoorSpruce_E3", (21.4, -9.8, -0.08), 1.38),
    )
    for t_i, (tname, tpos, tsc) in enumerate(outdoor_trees, start=1):
        _author_outdoor_winter_spruce(stage, f"/World/Environment/{tname}", tpos, tsc, mats, seed=t_i * 7)

    # Polished porcelain floor slab
    uv_box_mesh(stage, "/World/Environment/HallFloorSlab", (cx, cy, -0.15), (w_m + 0.6, h_m + 0.6, 0.30), mats["campus_porcelain"], tile_m=2.0, solid=True)

    # Architectural floor inlay strips & ribbed entrance walk-off mat (explains tracked-in meltwater puddle c_deb_02!)
    textured_ground_quad(stage, "/World/Environment/CorridorInlayStrip", (0.0, 4.25), (w_m - 1.2, 0.28), 0.002, mats["floor_inlay"], no_shadow=True)
    textured_ground_quad(stage, "/World/Environment/EntranceMatFrame", (-12.8, -1.6), (3.15, 4.35), 0.0025, mats["brushed_aluminum"], no_shadow=True)
    textured_ground_quad(stage, "/World/Environment/EntranceWalkOffMat", (-12.8, -1.6), (2.95, 4.15), 0.004, mats["entrance_mat"], no_shadow=True)
    for ri in range(7):
        rx_rib = -14.05 + ri * 0.42
        textured_ground_quad(stage, f"/World/Environment/EntranceMatRib_{ri}", (rx_rib, -1.6), (0.035, 4.05), 0.0055, mats["brushed_aluminum"], no_shadow=True)
    # Subtle warm cafe floor zone border right in front of coffee_kiosk
    textured_ground_quad(stage, "/World/Environment/CafeZoneApron", (10.75, -4.0), (1.35, 3.60), 0.002, mats["floor_inlay"], no_shadow=True)

    # Perimeter walls: South & West architectural plaster + cedar acoustic slats (hidden together in Panel 1 cutaway!)
    wall_t = 0.30
    uv_box_mesh(stage, "/World/Environment/WallSouth", (cx, float(b["y_min"]) - wall_t * 0.5, ceil_z * 0.5), (w_m + 0.6, wall_t, ceil_z), mats["plaster_wall"], tile_m=3.0, solid=True)
    uv_box_mesh(stage, "/World/Environment/BaseboardSouth", (cx, float(b["y_min"]) + 0.02, 0.12), (w_m, 0.05, 0.24), mats["dark_graphite"])
    uv_box_mesh(stage, "/World/Environment/WallSouthWoodPanel", (1.5, float(b["y_min"]) + 0.04, 2.60), (12.0, 0.08, 4.40), mats["wood_slats"], tile_m=1.6)

    uv_box_mesh(stage, "/World/Environment/WallWest", (float(b["x_min"]) - wall_t * 0.5, cy, ceil_z * 0.5), (wall_t, h_m + 0.6, ceil_z), mats["plaster_wall"], tile_m=3.0, solid=True)
    uv_box_mesh(stage, "/World/Environment/BaseboardWest", (float(b["x_min"]) + 0.02, cy, 0.12), (0.05, h_m, 0.24), mats["dark_graphite"])
    # Architectural glazed West vestibule entrance doors aligned with EntranceWalkOffMat
    uv_box_mesh(stage, "/World/Environment/WallWestDoorFrame", (float(b["x_min"]) + 0.05, -1.6, 1.55), (0.14, 3.8, 3.10), mats["dark_graphite"])
    uv_box_mesh(stage, "/World/Environment/WallWestDoorGlass", (float(b["x_min"]) + 0.08, -1.6, 1.55), (0.05, 3.5, 2.85), mats["curtain_glass"])

    # Panoramic glass curtain walls on North & East with granite sill curb, vertical mullions & horizontal transoms!
    uv_box_mesh(stage, "/World/Environment/CurtainSillNorth", (cx, float(b["y_max"]) + 0.08, 0.14), (w_m + 0.3, 0.32, 0.28), mats["dark_graphite"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurtainSillEast", (float(b["x_max"]) + 0.08, cy, 0.14), (0.32, h_m + 0.3, 0.28), mats["dark_graphite"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurtainGlassNorth", (cx, float(b["y_max"]) + 0.08, ceil_z * 0.5 + 0.12), (w_m, 0.06, ceil_z - 0.32), mats["curtain_glass"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurtainGlassEast", (float(b["x_max"]) + 0.08, cy, ceil_z * 0.5 + 0.12), (0.06, h_m, ceil_z - 0.32), mats["curtain_glass"], solid=True)
    for mx in range(-16, 17, 4):
        uv_box_mesh(stage, f"/World/Environment/MullionN_{mx + 20}", (float(mx), float(b["y_max"]) + 0.06, ceil_z * 0.5), (0.13, 0.18, ceil_z), mats["dark_graphite"])
    for my in range(-12, 13, 4):
        uv_box_mesh(stage, f"/World/Environment/MullionE_{my + 20}", (float(b["x_max"]) + 0.06, float(my), ceil_z * 0.5), (0.18, 0.13, ceil_z), mats["dark_graphite"])
    # Horizontal architectural curtain-wall transoms (gives authentic commercial glazing proportions!)
    for ti, tz in enumerate((2.40, 4.65, ceil_z - 0.10)):
        uv_box_mesh(stage, f"/World/Environment/TransomN_{ti}", (cx, float(b["y_max"]) + 0.06, tz), (w_m + 0.2, 0.16, 0.11), mats["dark_graphite"])
        uv_box_mesh(stage, f"/World/Environment/TransomE_{ti}", (float(b["x_max"]) + 0.06, cy, tz), (0.16, h_m + 0.2, 0.11), mats["dark_graphite"])

    # Slim indoor greenery planter troughs flush along North panoramic window sill (y=11.45, outside zone C1 max y=10.5!)
    for ti, tx_p in enumerate((-10.0, 2.0, 11.5)):
        t_path = f"/World/Environment/WindowPlanter_{ti}"
        UsdGeom.Xform.Define(stage, t_path)
        uv_box_mesh(stage, f"{t_path}/Trough", (tx_p, 11.48, 0.25), (3.4, 0.68, 0.50), mats["terrazzo_planter"])
        uv_box_mesh(stage, f"{t_path}/RimN", (tx_p, 11.79, 0.52), (3.46, 0.07, 0.05), mats["wood_slats"], tile_m=1.2)
        uv_box_mesh(stage, f"{t_path}/RimS", (tx_p, 11.17, 0.52), (3.46, 0.07, 0.05), mats["wood_slats"], tile_m=1.2)
        uv_box_mesh(stage, f"{t_path}/RimE", (tx_p + 1.69, 11.48, 0.52), (0.07, 0.56, 0.05), mats["wood_slats"], tile_m=1.2)
        uv_box_mesh(stage, f"{t_path}/RimW", (tx_p - 1.69, 11.48, 0.52), (0.07, 0.56, 0.05), mats["wood_slats"], tile_m=1.2)
        uv_box_mesh(stage, f"{t_path}/Soil", (tx_p, 11.48, 0.505), (3.24, 0.54, 0.04), mats["soil_mulch"])
        for fi, (fx_off, fz_h, rad_xy) in enumerate(((-1.25, 0.78, 0.38), (-0.55, 0.94, 0.34), (0.15, 0.82, 0.40), (0.80, 0.98, 0.33), (1.30, 0.76, 0.35))):
            mkey = ("leaf_mid", "leaf_bright", "leaf_deep")[(ti + fi) % 3]
            _foliage_cluster_mesh(stage, f"{t_path}/Plant_{fi}", (tx_p + fx_off, 11.48 + 0.05 * ((fi % 2) * 2 - 1), fz_h), (rad_xy, 0.27, 0.26 + 0.08 * (fi % 2)), mats[mkey], seed=ti * 13 + fi * 3)

    # Architectural Ceiling System (hidden in Panel 1 & 2 cutaway renders; visible in Panel 3 interior hero!)
    uv_box_mesh(stage, "/World/Environment/CeilingSlab", (cx, cy, ceil_z + 0.15), (w_m + 0.8, h_m + 0.8, 0.30), mats["plaster_wall"], tile_m=4.0)
    # Exposed dark-steel structural roof trusses aligning with the 4 atrium columns
    for bi, bx_tr in enumerate((-11.5, -3.5, 4.5, 12.5)):
        uv_box_mesh(stage, f"/World/Environment/RoofTrussY_{bi}", (bx_tr, cy, ceil_z - 0.18), (0.28, h_m + 0.2, 0.36), mats["dark_graphite"])
    for bi, by_tr in enumerate((-3.5, 2.5, 8.5)):
        uv_box_mesh(stage, f"/World/Environment/RoofTrussX_{bi}", (cx, by_tr, ceil_z - 0.14), (w_m + 0.2, 0.24, 0.28), mats["dark_graphite"])
    # Warm cedar acoustic ceiling baffles spanning between structural bays
    for bi, bx_baf in enumerate(range(-14, 15, 2)):
        if bx_baf in (-12, -4, 4, 12):
            continue
        uv_box_mesh(stage, f"/World/Environment/AcousticBaffle_{bi}", (float(bx_baf), cy, ceil_z - 0.26), (0.09, h_m - 1.0, 0.26), mats["wood_slats"], tile_m=2.0)

    fixture_coords = [(fx, fy) for fx in (-11.5, -4.0, 3.5, 11.0) for fy in (-8.0, -2.5, 2.5, 8.0)]
    for i, (fx, fy) in enumerate(fixture_coords):
        uv_box_mesh(stage, f"/World/Environment/LedPanel_{i}", (fx, fy, ceil_z - 0.04), (2.65, 0.65, 0.06), mats["ceiling_diffuser"], no_shadow=True)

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

        t = 0.05
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderN", (0.0, zh * 0.5), (zw, t), 0.0025, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderS", (0.0, -zh * 0.5), (zw, t), 0.0025, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderW", (-zw * 0.5, 0.0), (t, zh), 0.0025, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderE", (zw * 0.5, 0.0), (t, zh), 0.0025, mats["zone_line"], no_shadow=True)

    # ------------------------------------------------------------------
    # 3. Campus Dock Station (`/World/Dock/DOCK_CAMPUS`)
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
    textured_vertical_sign(stage, f"/World/Dock/{dock_id}/SignPanel", (0.48, 0.0, 1.98), 1.44, 0.42, 0.0, mats["dock_campus_sign"])
    # Subtle docking approach floor pad
    textured_ground_quad(stage, f"/World/Dock/{dock_id}/ApproachPad", (1.65, 0.0), (1.20, 1.50), 0.003, mats["floor_inlay"], no_shadow=True)

    # ------------------------------------------------------------------
    # 4. Static Obstacles (`/World/Obstacles/<obstacle_id>`, exact site.json XY)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Obstacles", "Scope")
    for obs in site["static_obstacles"]:
        oid = str(obs["id"])
        kind = str(obs["kind"])
        ox, oy = float(obs["x"]), float(obs["y"])
        ow, oh = float(obs["w"]), float(obs["h"])

        o_xf = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}")
        UsdGeom.XformCommonAPI(o_xf).SetTranslate(Gf.Vec3d(ox, oy, 0.0))
        op = o_xf.GetPrim()
        op.CreateAttribute("cleaner:obstacleId", Sdf.ValueTypeNames.String, custom=True).Set(oid)
        op.CreateAttribute("cleaner:kind", Sdf.ValueTypeNames.String, custom=True).Set(kind)
        op.CreateAttribute("cleaner:sizeXY", Sdf.ValueTypeNames.Double2, custom=True).Set(Gf.Vec2d(ow, oh))

        col_h = 1.2
        if kind == "column":
            # Sculpted architectural atrium column: dark plinth, aluminum collar, warm cedar inlays & structural capital
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Plinth", (0.0, 0.0, 0.21), (ow + 0.08, oh + 0.08, 0.42), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/PlinthTrim", (0.0, 0.0, 0.44), (ow + 0.05, oh + 0.05, 0.04), mats["brushed_aluminum"])
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Shaft", (0.0, 0.0, ceil_z * 0.5), (ow - 0.02, oh - 0.02, ceil_z - 0.40), mats["plaster_wall"], tile_m=2.0)
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/WoodAccentX", (0.0, 0.0, 2.80), (ow + 0.02, oh * 0.60, 4.40), mats["wood_slats"], tile_m=1.2)
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/WoodAccentY", (0.0, 0.0, 2.80), (ow * 0.60, oh + 0.02, 4.40), mats["wood_slats"], tile_m=1.2)
            # Corner brushed aluminum vertical channels
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    tag = f"{'P' if sx > 0 else 'N'}{'P' if sy > 0 else 'N'}"
                    uv_box_mesh(stage, f"/World/Obstacles/{oid}/Corner_{tag}", (sx * (ow * 0.48), sy * (oh * 0.48), ceil_z * 0.5), (0.07, 0.07, ceil_z - 0.60), mats["brushed_aluminum"])
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Capital", (0.0, 0.0, ceil_z - 0.18), (ow + 0.12, oh + 0.12, 0.36), mats["dark_graphite"])
            col_h = ceil_z
        elif kind == "bench":
            vis = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}/Visuals")
            UsdGeom.XformCommonAPI(vis).SetScale(Gf.Vec3f(ow / 2.25, oh / 0.72, 1.0))
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "bench.usdc").resolve().as_posix())
            col_h = 0.90
        elif kind == "kiosk":
            _author_coffee_kiosk(stage, f"/World/Obstacles/{oid}", ow, oh, mats)
            col_h = 3.15
        elif kind == "planter":
            _author_indoor_atrium_planter(stage, f"/World/Obstacles/{oid}/Visuals", ow, oh, mats)
            col_h = 2.5
        elif kind == "trash_bin":
            vis = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}/Visuals")
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "trash_bin.usdc").resolve().as_posix())
            col_h = 1.05
        else:
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/FallbackBox", (0.0, 0.0, 0.5), (ow, oh, 1.0), mats["dark_graphite"])

        col = uv_box_mesh(stage, f"/World/Obstacles/{oid}/Collider", (0.0, 0.0, col_h * 0.5), (ow, oh, col_h), None, solid=True)
        UsdGeom.Imageable(col).MakeInvisible()

    # ------------------------------------------------------------------
    # 5. Dynamic Campus Targets (`/World/Targets/<target_id>`, exact site.json XY)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Targets", "Scope")
    for idx, tgt in enumerate(site["default_targets"]):
        tid = str(tgt["id"])
        tkind = str(tgt["kind"])
        tx, ty = float(tgt["x"]), float(tgt["y"])
        rad = float(tgt.get("radius_m", 0.35))

        t_xf = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}")
        UsdGeom.XformCommonAPI(t_xf).SetTranslate(Gf.Vec3d(tx, ty, 0.0))
        tp = t_xf.GetPrim()
        tp.CreateAttribute("cleaner:targetId", Sdf.ValueTypeNames.String, custom=True).Set(tid)
        tp.CreateAttribute("cleaner:zoneId", Sdf.ValueTypeNames.String, custom=True).Set(str(tgt.get("zone_id", "")))
        tp.CreateAttribute("cleaner:kind", Sdf.ValueTypeNames.String, custom=True).Set(tkind)
        tp.CreateAttribute("cleaner:radiusM", Sdf.ValueTypeNames.Double, custom=True).Set(rad)
        tp.CreateAttribute("cleaner:cleared", Sdf.ValueTypeNames.Bool, custom=True).Set(False)

        if tkind == "dry_trash":
            m_xf = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/DebrisMesh")
            sc = max(0.85, rad / 0.26)
            m_api = UsdGeom.XformCommonAPI(m_xf)
            m_api.SetRotate(Gf.Vec3f(0.0, 0.0, float((idx * 61) % 360)))
            m_api.SetScale(Gf.Vec3f(sc, sc, 1.05))
            m_xf.GetPrim().GetReferences().AddReference((mesh_dir / "debris_cluster.usdc").resolve().as_posix())
            # Scattered contrasting paper flyer & wrapper pieces inside same target prim (hidden on clear_target!)
            uv_box_mesh(stage, f"/World/Targets/{tid}/FlyerA", (rad * 0.38, -rad * 0.22, 0.006), (0.18, 0.13, 0.004), mats["paper_flyer"])
            uv_box_mesh(stage, f"/World/Targets/{tid}/WrapperB", (-rad * 0.32, rad * 0.28, 0.012), (0.11, 0.07, 0.014), mats["paper_accent"])
        elif tkind == "wet_hazard":
            # Glossy dark blue-slate reflective meltwater puddle + thin wet specular fringe
            textured_disc_mesh(stage, f"/World/Targets/{tid}/PuddleMesh", (0.0, 0.0, 0.004), rad * 1.15, 0.009, mats["wet_puddle"], seed=idx + 23)
            textured_disc_mesh(stage, f"/World/Targets/{tid}/PuddleLobe", (rad * 0.42, -rad * 0.25, 0.0035), rad * 0.58, 0.007, mats["wet_puddle"], seed=idx + 57)
        elif tkind == "large_obstacle":
            pack = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/BackpackMesh")
            UsdGeom.XformCommonAPI(pack).SetRotate(Gf.Vec3f(0.0, 0.0, 25.0))
            pack.GetPrim().GetReferences().AddReference((mesh_dir / "backpack.usdc").resolve().as_posix())
            col = uv_box_mesh(stage, f"/World/Targets/{tid}/Collider", (0.0, 0.0, 0.24), (rad * 1.4, rad * 1.2, 0.48), None, solid=True)
            UsdGeom.Imageable(col).MakeInvisible()

    # ------------------------------------------------------------------
    # 6. 3-Module CleanBot S1 (indoor_vacuum active) & 101-Joint Pedestrian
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
    p0 = ped["waypoints"][0]
    p1 = ped["waypoints"][1]
    ped_yaw = math.degrees(math.atan2(float(p1[1]) - float(p0[1]), float(p1[0]) - float(p0[0])))
    add_pedestrian_actor(
        stage,
        prim_path=f"/World/Actors/{actor_id}",
        position=(float(p0[0]), float(p0[1]), 0.0),
        yaw_deg=ped_yaw,
        active=False,
        animation="idle",
        waypoints=ped["waypoints"],
    )

    # ------------------------------------------------------------------
    # 7. 3 USD Lighting Variants (`day`, `dusk`, `night`) on `/World`
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Lights", "Scope")

    skylight_coords = (
        (-8.5, -2.5),  # V1 Entrance Vestibule
        (1.0, -2.5),   # A1 Main Atrium & Columns
        (10.5, -3.5),  # K1 Coffee Point & Coworking
        (0.0, 7.5),    # C1 Lecture Hall Corridor
    )

    def _author_lighting_preset(preset: str) -> None:
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/AtriumDome")
        dome_api = UsdLux.LightAPI(dome.GetPrim())
        sun = UsdLux.DistantLight.Define(stage, "/World/Lights/AtriumSun")
        sun_api = UsdLux.LightAPI(sun.GetPrim())
        sun_xf = UsdGeom.XformCommonAPI(sun)

        if preset == "day":
            # Bright, airy modern atrium daylight: boosted DomeLight + soft overhead RectLight canopy + skylight wash
            dome.CreateIntensityAttr(650.0)
            dome.CreateExposureAttr(0.0)
            dome.CreateColorAttr(Gf.Vec3f(0.95, 0.98, 1.0))
            dome_api.CreateSpecularAttr(0.14)
            sun.CreateIntensityAttr(1400.0)
            sun.CreateExposureAttr(0.0)
            sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
            sun.CreateAngleAttr(3.5)
            sun_api.CreateSpecularAttr(0.20)
            sun_xf.SetRotate(Gf.Vec3f(-38.0, -26.0, 145.0))
            panel_int = 28000.0
            panel_spec = 0.28
            panel_col = Gf.Vec3f(0.98, 0.99, 1.0)
            sky_int = 42000.0
            sky_spec = 0.14
            sky_col = Gf.Vec3f(0.96, 0.98, 1.0)
            kiosk_int = 6500.0
            kiosk_col = Gf.Vec3f(1.0, 0.89, 0.70)
        elif preset == "dusk":
            dome.CreateIntensityAttr(180.0)
            dome.CreateExposureAttr(-0.05)
            dome.CreateColorAttr(Gf.Vec3f(0.98, 0.80, 0.58))
            dome_api.CreateSpecularAttr(0.08)
            sun.CreateIntensityAttr(340.0)
            sun.CreateExposureAttr(-0.10)
            sun.CreateColorAttr(Gf.Vec3f(1.0, 0.68, 0.42))
            sun.CreateAngleAttr(3.8)
            sun_api.CreateSpecularAttr(0.16)
            sun_xf.SetRotate(Gf.Vec3f(-18.0, -28.0, 130.0))
            panel_int = 14500.0
            panel_spec = 0.26
            panel_col = Gf.Vec3f(1.0, 0.91, 0.78)
            sky_int = 15500.0
            sky_spec = 0.12
            sky_col = Gf.Vec3f(1.0, 0.89, 0.74)
            kiosk_int = 7800.0
            kiosk_col = Gf.Vec3f(1.0, 0.86, 0.64)
        else:  # night
            dome.CreateIntensityAttr(35.0)
            dome.CreateExposureAttr(0.0)
            dome.CreateColorAttr(Gf.Vec3f(0.18, 0.25, 0.42))
            dome_api.CreateSpecularAttr(0.05)
            sun.CreateIntensityAttr(20.0)
            sun.CreateExposureAttr(0.0)
            sun.CreateColorAttr(Gf.Vec3f(0.45, 0.58, 0.85))
            sun.CreateAngleAttr(1.8)
            sun_api.CreateSpecularAttr(0.08)
            sun_xf.SetRotate(Gf.Vec3f(-55.0, 12.0, 45.0))
            panel_int = 6500.0
            panel_spec = 0.24
            panel_col = Gf.Vec3f(1.0, 0.85, 0.66)
            sky_int = 4500.0
            sky_spec = 0.08
            sky_col = Gf.Vec3f(0.80, 0.84, 0.94)
            kiosk_int = 6200.0
            kiosk_col = Gf.Vec3f(1.0, 0.84, 0.58)

        # Ceiling RectLights positioned at z = ceil_z - 0.42 m (cleanly below baffles/trusses for zero self-shadowing)
        for i, (fx, fy) in enumerate(fixture_coords):
            rl = UsdLux.RectLight.Define(stage, f"/World/Lights/CeilingLight_{i}")
            rl.CreateWidthAttr(2.65)
            rl.CreateHeightAttr(0.85)
            rl.CreateNormalizeAttr(True)
            rl.CreateIntensityAttr(panel_int)
            rl.CreateExposureAttr(0.0)
            rl.CreateColorAttr(panel_col)
            UsdLux.LightAPI(rl.GetPrim()).CreateSpecularAttr(panel_spec)
            UsdGeom.XformCommonAPI(rl).SetTranslate(Gf.Vec3d(fx, fy, ceil_z - 0.42))

        # Soft broad Atrium Skylight RectLight wash across V1, A1, K1, C1
        for i, (sx, sy) in enumerate(skylight_coords):
            sl = UsdLux.RectLight.Define(stage, f"/World/Lights/AtriumSkylight_{i}")
            sl.CreateWidthAttr(6.0)
            sl.CreateHeightAttr(4.5)
            sl.CreateNormalizeAttr(True)
            sl.CreateIntensityAttr(sky_int)
            sl.CreateExposureAttr(0.0)
            sl.CreateColorAttr(sky_col)
            UsdLux.LightAPI(sl.GetPrim()).CreateSpecularAttr(sky_spec)
            UsdGeom.XformCommonAPI(sl).SetTranslate(Gf.Vec3d(sx, sy, ceil_z - 0.48))

        # Warm architectural café fill light beneath the coffee kiosk canopy
        kl = UsdLux.RectLight.Define(stage, "/World/Lights/CoffeeKioskLight")
        kl.CreateWidthAttr(1.20)
        kl.CreateHeightAttr(2.80)
        kl.CreateNormalizeAttr(True)
        kl.CreateIntensityAttr(kiosk_int)
        kl.CreateExposureAttr(0.0)
        kl.CreateColorAttr(kiosk_col)
        UsdLux.LightAPI(kl.GetPrim()).CreateSpecularAttr(0.22)
        UsdGeom.XformCommonAPI(kl).SetTranslate(Gf.Vec3d(11.6, -4.0, 2.72))

    lset = world.GetVariantSets().AddVariantSet("lighting")
    for preset in ("day", "dusk", "night"):
        lset.AddVariant(preset)
        lset.SetVariantSelection(preset)
        with lset.GetVariantEditContext():
            _author_lighting_preset(preset)
    lset.SetVariantSelection("day")

    # ------------------------------------------------------------------
    # 8. Review Cameras
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Review", "Scope")
    _add_review_camera(stage, "Overview", (-14.5, -10.5, 5.2), (3.5, 1.0, 1.0), focal=16.0)
    _add_review_camera(stage, "Plan", (0.0, 0.0, 6.0), (0.0, 0.0, 0.0), ortho_span=34.0)
    _add_review_camera(stage, "Dock", (-9.5, -6.5, 1.9), (-13.8, -9.6, 0.65), focal=22.0)
    _add_review_camera(stage, "Atrium", (12.0, -9.8, 4.6), (-2.0, 2.0, 0.9), focal=18.0)

    export_stage_with_relative_paths(stage, out_path, root)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_USD)
    parser.add_argument("--isaac-assets-root", type=str, default=None)
    args = parser.parse_args()
    out = build_campus_hall_stage(root=ROOT, out_path=args.output, isaac_assets_root=args.isaac_assets_root)
    print(f"Built Campus Hall OpenUSD: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
