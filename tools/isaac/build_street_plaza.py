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

import numpy as np

ISAAC_DIR = Path(__file__).resolve().parent
ROOT = ISAAC_DIR.parents[1]
for _p in (str(ROOT), str(ISAAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_cleanbot import author_cleanbot_into_stage
from generate_textures import ensure_textures
from humanoid_actor import (
    CROWD_ACTOR_IDS,
    STREET_PLAZA_CROWD_PARK_POSES,
    add_pedestrian_actor,
    build_crowd_patrol_routes,
)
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

# Parked sidewalk position on clean flat cobblestone west of bench_s3 (outside P1 y_max=11.4,
# EntranceLanding x in [-4.0, 1.6], EntranceStep y>=12.67, bench_s3 x in [-6.3, -3.7], and DUMP_NORTH banks!)
PEDESTRIAN_PARK_POS: tuple[float, float, float] = (-7.2, 12.2, 0.0)
PEDESTRIAN_PARK_YAW_DEG: float = -90.0

# Seamless 3D Snow Heightfield grid constants (161 x 113 = 18,193 vertices, 160 x 112 = 17,920 quads)
SNOW_FIELD_NX: int = 161
SNOW_FIELD_NY: int = 113
SNOW_FIELD_STEP_M: float = 0.25
SNOW_FIELD_X_MIN: float = -20.0
SNOW_FIELD_Y_MIN: float = -14.0
SNOW_FIELD_CLEARED_Z: float = -0.025
SNOW_FIELD_UV_TILES_X: float = 12.0
SNOW_FIELD_UV_TILES_Y: float = 8.4
EJECTA_PARTICLE_COUNT: int = 72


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


def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = float(edge1) - float(edge0)
    if abs(denom) < 1e-8:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - float(edge0)) / denom, 0.0, 1.0).astype(np.float32)
    return t * t * (3.0 - 2.0 * t)


def _smooth_value_noise_2d(
    nx: int,
    ny: int,
    grid_x: int,
    grid_y: int,
    seed: int,
) -> np.ndarray:
    """Deterministic smooth 2D value noise in [0, 1] of shape (ny, nx) for natural wind-drifted snow."""
    rng = np.random.default_rng(seed)
    coarse = rng.random((grid_y + 1, grid_x + 1), dtype=np.float32)
    ux = np.linspace(0.0, float(grid_x), nx, dtype=np.float32)
    uy = np.linspace(0.0, float(grid_y), ny, dtype=np.float32)
    ix0 = np.minimum(np.floor(ux).astype(np.int32), grid_x - 1)
    iy0 = np.minimum(np.floor(uy).astype(np.int32), grid_y - 1)
    fx = ux - ix0
    fy = uy - iy0
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)

    v00 = coarse[np.ix_(iy0, ix0)]
    v10 = coarse[np.ix_(iy0, ix0 + 1)]
    v01 = coarse[np.ix_(iy0 + 1, ix0)]
    v11 = coarse[np.ix_(iy0 + 1, ix0 + 1)]
    row0 = v00 * (1.0 - fx[None, :]) + v10 * fx[None, :]
    row1 = v01 * (1.0 - fx[None, :]) + v11 * fx[None, :]
    return (row0 * (1.0 - fy[:, None]) + row1 * fy[:, None]).astype(np.float32)


def compute_heightfield_normals(height_grid: np.ndarray, step_m: float = SNOW_FIELD_STEP_M) -> np.ndarray:
    """Compute smooth unit vertex normals (ny, nx, 3) for a regular Z-up heightfield using central differences."""
    dH_dy, dH_dx = np.gradient(height_grid.astype(np.float32, copy=False), float(step_m))
    inv_len = 1.0 / np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy + 1.0)
    normals = np.empty((height_grid.shape[0], height_grid.shape[1], 3), dtype=np.float32)
    normals[:, :, 0] = -dH_dx * inv_len
    normals[:, :, 1] = -dH_dy * inv_len
    normals[:, :, 2] = inv_len
    return normals


def _author_icosphere_clump_mesh(
    stage: Any,
    prim_path: str,
    material: Any,
    *,
    subdivisions: int = 1,
    irregularity: float = 0.08,
    seed: int = 19,
) -> Any:
    """Author a smooth subdivided unit-radius snow clump icosphere prototype (NO CollisionAPI, no shadows)."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, Vt = import_pxr()

    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts: list[tuple[float, float, float]] = [
        (-1.0, phi, 0.0), (1.0, phi, 0.0), (-1.0, -phi, 0.0), (1.0, -phi, 0.0),
        (0.0, -1.0, phi), (0.0, 1.0, phi), (0.0, -1.0, -phi), (0.0, 1.0, -phi),
        (phi, 0.0, -1.0), (phi, 0.0, 1.0), (-phi, 0.0, -1.0), (-phi, 0.0, 1.0),
    ]
    verts = [
        (x / math.sqrt(x * x + y * y + z * z), y / math.sqrt(x * x + y * y + z * z), z / math.sqrt(x * x + y * y + z * z))
        for x, y, z in verts
    ]
    faces: list[tuple[int, int, int]] = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    for _ in range(max(0, int(subdivisions))):
        mid_cache: dict[tuple[int, int], int] = {}

        def _midpoint(i0: int, i1: int) -> int:
            key = (i0, i1) if i0 < i1 else (i1, i0)
            if key in mid_cache:
                return mid_cache[key]
            ax, ay, az = verts[i0]
            bx, by, bz = verts[i1]
            mx, my, mz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
            ln = math.sqrt(mx * mx + my * my + mz * mz) or 1.0
            idx = len(verts)
            verts.append((mx / ln, my / ln, mz / ln))
            mid_cache[key] = idx
            return idx

        new_faces: list[tuple[int, int, int]] = []
        for a, b, c in faces:
            ab = _midpoint(a, b)
            bc = _midpoint(b, c)
            ca = _midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    pts_np = np.asarray(verts, dtype=np.float32)
    # Mild organic clump lobing so airborne clumps read as sculpted snow rather than rigid balls
    if irregularity > 0.0:
        x, y, z = pts_np[:, 0], pts_np[:, 1], pts_np[:, 2]
        mod = 1.0 + float(irregularity) * (
            0.55 * np.sin(x * 4.2 + y * 3.1 + seed) + 0.45 * np.cos(z * 3.8 - x * 2.5 + seed * 0.7)
        )
        pts_np = pts_np * mod[:, None]
    norms_np = pts_np / np.maximum(1e-6, np.linalg.norm(pts_np, axis=1, keepdims=True))

    indices_np = np.asarray(faces, dtype=np.int32).reshape(-1)
    counts_np = np.full(len(faces), 3, dtype=np.int32)

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts_np))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(norms_np))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts_np))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices_np))
    mesh.CreateSubdivisionSchemeAttr("none")
    bmin = pts_np.min(axis=0)
    bmax = pts_np.max(axis=0)
    mesh.CreateExtentAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            Gf.Vec3f(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        ])
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return mesh


def _author_snow_heightfield_and_ejecta(
    stage: Any,
    site: dict[str, Any],
    snow_mat: Any,
    ejecta_mat: Any,
) -> tuple[Any, Any]:
    """Author seamless deformable 161x113 3D SnowHeightfield (`/World/SnowField/Surface`)
    and 72-instance ballistic snow PointInstancer (`/World/SnowField/EjectaParticles`).

    NO `CollisionAPI` is applied anywhere under `/World/SnowField` so the 4WD robot rolls cleanly
    on `PlazaGroundSlab` at z=0.0.
    """
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, Vt = import_pxr()

    nx = SNOW_FIELD_NX
    ny = SNOW_FIELD_NY
    step = SNOW_FIELD_STEP_M
    x_min = SNOW_FIELD_X_MIN
    y_min = SNOW_FIELD_Y_MIN
    x_max = x_min + (nx - 1) * step
    y_max = y_min + (ny - 1) * step
    cleared_z = SNOW_FIELD_CLEARED_Z

    xs = np.linspace(x_min, x_max, nx, dtype=np.float32)
    ys = np.linspace(y_min, y_max, ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)  # shape (ny, nx)

    # Multi-octave organic wind-drifted winter snow blanket (0.085..0.145 m on open plaza & zones)
    n_broad = _smooth_value_noise_2d(nx, ny, 8, 6, seed=2026)
    n_med = _smooth_value_noise_2d(nx, ny, 16, 12, seed=4091)
    n_fine = _smooth_value_noise_2d(nx, ny, 32, 22, seed=7133)
    wind_wave = (
        0.55 * (0.5 + 0.5 * np.sin(X * 0.23 + Y * 0.16 + 0.7))
        + 0.45 * (0.5 + 0.5 * np.cos(X * 0.34 - Y * 0.27 + 1.3))
    ).astype(np.float32)
    fbm = (0.42 * n_broad + 0.28 * n_med + 0.12 * n_fine + 0.18 * wind_wave).astype(np.float32)
    # Normalize robustly into [0.0, 1.0] -> base snow depth [0.085, 0.145] m
    f_lo, f_hi = float(np.percentile(fbm, 2)), float(np.percentile(fbm, 98))
    fbm_norm = np.clip((fbm - f_lo) / max(1e-5, f_hi - f_lo), 0.0, 1.0)
    h_snow = (0.085 + 0.060 * fbm_norm).astype(np.float32)

    # Blend gentle organic snowdrift swells into the heightfield around `dry_snow` targets
    # so they merge seamlessly into the snow blanket (zero detached-pancake seam).
    default_targets = list(site.get("default_targets", []))
    for tgt in default_targets:
        tkind = str(tgt.get("kind", ""))
        tx, ty = float(tgt["x"]), float(tgt["y"])
        rad = max(0.5, float(tgt.get("radius_m", 1.0)))
        depth_m = max(0.08, float(tgt.get("depth_cm", 11.0)) / 100.0)
        if tkind == "dry_snow":
            sigma = rad * 0.72
            r2 = (X - tx) ** 2 + (Y - ty) ** 2
            boost = max(0.02, min(0.055, (depth_m - 0.08) * 0.75))
            h_snow = h_snow + (boost * np.exp(-r2 / (2.0 * sigma * sigma))).astype(np.float32)

    # Build smooth keep_mask in [0.0, 1.0] (0.0 -> sunk to z=-0.025 m beneath dark cobblestone)
    keep = np.ones((ny, nx), dtype=np.float32)

    # (a) Outer curbs / building facade / north portico sidewalk & parked Pedestrian01 apron
    keep *= _smoothstep_np(0.20, 0.80, X - x_min)
    keep *= _smoothstep_np(0.20, 0.80, x_max - X)
    keep *= _smoothstep_np(0.20, 0.80, Y - y_min)
    # North sidewalk & EntranceLanding/EntranceStep (y > 11.65 tapers cleanly to 0 by y = 12.15,
    # keeping ALL of zone P1 up to y = 11.4 fully snow-covered while leaving facade, landing,
    # entrance steps, and parked Pedestrian01 on clean flat cobblestone z = 0.0!)
    keep *= _smoothstep_np(12.15, 11.65, Y)

    # Explicit clearing around EntranceLanding + EntranceStep & parked crowd pedestrians (z = 0.0)
    for _cid, (park_pos, _park_yaw) in STREET_PLAZA_CROWD_PARK_POSES.items():
        r_ped = np.hypot(X - float(park_pos[0]), Y - float(park_pos[1]))
        keep *= _smoothstep_np(0.75, 1.25, r_ped)

    # EntranceLanding x in [-4.0, 1.6], y in [12.5, 14.5]
    ent_dx = np.maximum(0.0, np.abs(X - (-1.2)) - 2.95)
    ent_dy = np.maximum(0.0, 12.55 - Y)
    keep *= _smoothstep_np(0.0, 0.55, np.hypot(ent_dx, ent_dy))

    # (b) Heated winter dock DOCK_WINTER (r <= 3.0 m) & approach corridor (r <= 1.8 m)
    dock = site["dock_station"]
    dock_x, dock_y = float(dock["x"]), float(dock["y"])
    app_x = float(dock.get("approach_x", dock_x + 2.4))
    app_y = float(dock.get("approach_y", dock_y))
    keep *= _smoothstep_np(3.00, 3.65, np.hypot(X - dock_x, Y - dock_y))
    keep *= _smoothstep_np(1.80, 2.45, np.hypot(X - app_x, Y - app_y))

    # (c) Static obstacles (planters, benches, lamps, trash bins) with soft snow shoulders
    for obs in site.get("static_obstacles", []):
        ox, oy = float(obs["x"]), float(obs["y"])
        ow, oh = float(obs["w"]), float(obs["h"])
        dx_box = np.maximum(0.0, np.abs(X - ox) - (ow * 0.5 + 0.08))
        dy_box = np.maximum(0.0, np.abs(Y - oy) - (oh * 0.5 + 0.08))
        d_box = np.hypot(dx_box, dy_box)
        keep *= _smoothstep_np(0.0, 0.55, d_box)

    # (d) Exposed glossy ice_patch & traffic_cone (large_obstacle) targets
    for tgt in default_targets:
        tkind = str(tgt.get("kind", ""))
        tx, ty = float(tgt["x"]), float(tgt["y"])
        rad_t = float(tgt.get("radius_m", 0.5))
        r_t = np.hypot(X - tx, Y - ty)
        if tkind == "ice_patch":
            keep *= _smoothstep_np(rad_t + 0.15, rad_t + 0.72, r_t)
        elif tkind == "large_obstacle":
            keep *= _smoothstep_np(rad_t + 0.25, rad_t + 0.78, r_t)

    H = (cleared_z + keep * (h_snow - cleared_z)).astype(np.float32)
    normals = compute_heightfield_normals(H, step_m=step)

    # Flatten vertices (row-major iy * nx + ix) -> 18,193 points
    pts_np = np.empty((ny * nx, 3), dtype=np.float32)
    pts_np[:, 0] = X.ravel()
    pts_np[:, 1] = Y.ravel()
    pts_np[:, 2] = H.ravel()

    # Planar UVs scaled to ~12.0 x 8.4 repeats for crisp dry_snow PBR detail
    uvs_np = np.empty((ny * nx, 2), dtype=np.float32)
    uvs_np[:, 0] = ((X - x_min) / (x_max - x_min) * SNOW_FIELD_UV_TILES_X).ravel()
    uvs_np[:, 1] = ((Y - y_min) / (y_max - y_min) * SNOW_FIELD_UV_TILES_Y).ravel()

    # 160 x 112 = 17,920 CCW Z-up quads
    iy_idx = np.arange(ny - 1, dtype=np.int32)[:, None]
    ix_idx = np.arange(nx - 1, dtype=np.int32)[None, :]
    v00 = iy_idx * nx + ix_idx
    v10 = v00 + 1
    v11 = v00 + nx + 1
    v01 = v00 + nx
    quad_indices = np.stack([v00, v10, v11, v01], axis=-1).reshape(-1)
    quad_counts = np.full((ny - 1) * (nx - 1), 4, dtype=np.int32)

    scope_prim = stage.DefinePrim("/World/SnowField", "Scope")
    mesh = UsdGeom.Mesh.Define(stage, "/World/SnowField/Surface")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts_np))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(quad_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quad_indices))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(float(x_min), float(y_min), float(np.min(H))),
            Gf.Vec3f(float(x_max), float(y_max), float(max(0.60, float(np.max(H))))),
        ])
    )
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(uvs_np))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(snow_mat)

    surf_prim = mesh.GetPrim()
    initial_snow_verts = int(np.count_nonzero(H > 0.02))
    surf_prim.CreateAttribute("cleaner:nx", Sdf.ValueTypeNames.Int, custom=True).Set(int(nx))
    surf_prim.CreateAttribute("cleaner:ny", Sdf.ValueTypeNames.Int, custom=True).Set(int(ny))
    surf_prim.CreateAttribute("cleaner:stepM", Sdf.ValueTypeNames.Double, custom=True).Set(float(step))
    surf_prim.CreateAttribute("cleaner:xMin", Sdf.ValueTypeNames.Double, custom=True).Set(float(x_min))
    surf_prim.CreateAttribute("cleaner:yMin", Sdf.ValueTypeNames.Double, custom=True).Set(float(y_min))
    surf_prim.CreateAttribute("cleaner:clearedZ", Sdf.ValueTypeNames.Double, custom=True).Set(float(cleared_z))
    surf_prim.CreateAttribute("cleaner:initialSnowVertices", Sdf.ValueTypeNames.Int, custom=True).Set(initial_snow_verts)
    scope_prim.CreateAttribute("cleaner:gridShape", Sdf.ValueTypeNames.Int2, custom=True).Set(Gf.Vec2i(nx, ny))

    # Ballistic Snow Ejecta PointInstancer (72 snow clumps, parked underground & invisible by default)
    instancer = UsdGeom.PointInstancer.Define(stage, "/World/SnowField/EjectaParticles")
    stage.DefinePrim("/World/SnowField/EjectaParticles/Prototypes", "Scope")
    proto_path = "/World/SnowField/EjectaParticles/Prototypes/SnowClump"
    _author_icosphere_clump_mesh(stage, proto_path, ejecta_mat, subdivisions=1, irregularity=0.08, seed=19)

    n_particles = EJECTA_PARTICLE_COUNT
    instancer.CreatePrototypesRel().SetTargets([Sdf.Path(proto_path)])
    instancer.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(n_particles, dtype=np.int32)))
    instancer.CreateIdsAttr(Vt.Int64Array(list(range(n_particles))))
    parked_pos = np.zeros((n_particles, 3), dtype=np.float32)
    parked_pos[:, 2] = -5.0
    instancer.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(parked_pos))
    init_scales = np.full((n_particles, 3), 0.036, dtype=np.float32)
    instancer.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(init_scales))
    instancer.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(1.0, 0.0, 0.0, 0.0)] * n_particles))
    instancer.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(-22.0, -16.0, -6.0), Gf.Vec3f(22.0, 16.0, 4.0)])
    )
    UsdGeom.Imageable(instancer).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    UsdGeom.PrimvarsAPI(instancer).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    instancer.GetPrim().CreateAttribute("cleaner:particleCount", Sdf.ValueTypeNames.Int, custom=True).Set(n_particles)
    instancer.GetPrim().CreateAttribute("cleaner:defaultHidden", Sdf.ValueTypeNames.Bool, custom=True).Set(True)

    return mesh, instancer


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
    # Crisp bright matte fresh white snow PBR calibration contrasting strongly with dark wet_cobblestone
    _tune_rtx_pbr(
        "/World/Materials/dry_snow",
        albedo_scale=(1.10, 1.12, 1.16),
        roughness_scale=0.35,
        roughness_bias=0.60,
        ior=1.18,
        clearcoat=0.0,
    )
    # Matte white snow clump material for airborne ballistic ejecta particles
    mats["snow_ejecta"] = define_pbr_material(
        stage,
        "/World/Materials/snow_ejecta",
        diffuse_color=(0.96, 0.98, 1.0),
        metallic=0.0,
        roughness=0.84,
        emissive_color=(0.08, 0.09, 0.11),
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
        if did == "DUMP_NORTH":
            # Leave campus entrance portico (x in [-4.0, 1.6]), bench_s3 (-5.0, 11.8), and parked
            # Pedestrian01 (-7.2, 12.2) completely clear on flat cobblestone; stage north banks on E/W flanks!
            textured_ground_quad(stage, f"/World/SnowDumps/{did}/SnowBed", (8.8, 0.15), (12.4, dh * 0.86), 0.012, mats["dry_snow"], tile_m=2.0)
            textured_ground_quad(stage, f"/World/SnowDumps/{did}/SnowBedWest", (-12.4, 0.15), (6.4, dh * 0.86), 0.012, mats["dry_snow"], tile_m=2.0)
            bank = UsdGeom.Xform.Define(stage, f"/World/SnowDumps/{did}/SnowBank")
            bank_api = UsdGeom.XformCommonAPI(bank)
            bank_api.SetTranslate(Gf.Vec3d(8.8, 0.15, 0.0))
            bank_api.SetScale(Gf.Vec3f(5.6, dh * 0.44, 1.45))
            bank.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            UsdShade.MaterialBindingAPI.Apply(bank.GetPrim()).Bind(
                mats["dry_snow"], bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            _sculpted_snow_pillow(
                stage,
                f"/World/SnowDumps/{did}/FlankBank_0",
                (-12.4, 0.15, 0.0),
                3.2,
                dh * 0.42,
                0.38,
                mats["dry_snow"],
                seed=80 + dump_idx * 10,
            )
            _sculpted_snow_pillow(
                stage,
                f"/World/SnowDumps/{did}/FlankBank_1",
                (13.6, 0.15, 0.0),
                2.4,
                dh * 0.42,
                0.44,
                mats["dry_snow"],
                seed=80 + dump_idx * 10 + 1,
            )
        else:
            textured_ground_quad(stage, f"/World/SnowDumps/{did}/SnowBed", (0.0, 0.0), (dw, dh), 0.012, mats["dry_snow"], tile_m=2.0)
            bank = UsdGeom.Xform.Define(stage, f"/World/SnowDumps/{did}/SnowBank")
            bank_api = UsdGeom.XformCommonAPI(bank)
            bank_api.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
            bank_api.SetScale(Gf.Vec3f(dw * 0.44, dh * 0.46, 1.55))
            bank.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            UsdShade.MaterialBindingAPI.Apply(bank.GetPrim()).Bind(
                mats["dry_snow"], bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            # Sculpted flanking snow piles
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
    # 5B. Seamless Deformable 3D Snow Heightfield (`/World/SnowField/Surface`)
    #     & Ballistic Snow Ejecta PointInstancer (`/World/SnowField/EjectaParticles`)
    # ------------------------------------------------------------------
    _author_snow_heightfield_and_ejecta(stage, site, mats["dry_snow"], mats["snow_ejecta"])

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

        if tkind == "dry_snow":
            # Organic wind-drifted snow swell rising seamlessly out of the 0.08..0.15 m SnowField
            # (embedded outer skirt at z=0.04 m, matching dry_snow PBR, zero detached pancake edge!)
            yaw_m = float((idx * 47) % 360)
            pk_h = max(0.16, (depth_cm / 100.0) * 1.15)
            _sculpted_snow_pillow(
                stage,
                f"/World/Targets/{tid}/DriftCrest",
                (0.0, 0.0, 0.035),
                rad * 1.18,
                rad * 0.96,
                pk_h,
                mats["dry_snow"],
                rings=7,
                segments=24,
                seed=idx * 5 + 3,
                yaw_deg=yaw_m,
            )
            ang1 = math.radians(yaw_m + 35.0)
            _sculpted_snow_pillow(
                stage,
                f"/World/Targets/{tid}/DriftTail",
                (math.cos(ang1) * rad * 0.48, math.sin(ang1) * rad * 0.48, 0.035),
                rad * 0.72,
                rad * 0.54,
                pk_h * 0.72,
                mats["dry_snow"],
                rings=5,
                segments=18,
                seed=idx * 7 + 11,
                yaw_deg=yaw_m + 20.0,
            )
        elif tkind == "wet_snow":
            # Distinct darker damp slush drift standing clearly proud above the white snowfield for CV
            m_xf = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/Mesh")
            m_api = UsdGeom.XformCommonAPI(m_xf)
            z_scale = max(0.95, (depth_cm / 100.0) / 0.13)
            yaw_m = float((idx * 47) % 360)
            m_api.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.055))
            m_api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_m))
            m_api.SetScale(Gf.Vec3f(rad, rad * 0.90, z_scale))
            m_xf.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            UsdShade.MaterialBindingAPI.Apply(m_xf.GetPrim()).Bind(
                mats["wet_snow"], bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            ang1 = math.radians(yaw_m + 35.0)
            ang2 = math.radians(yaw_m + 195.0)
            pk_h = max(0.16, (depth_cm / 100.0) * 1.25)
            _sculpted_snow_pillow(
                stage,
                f"/World/Targets/{tid}/DriftLobeA",
                (math.cos(ang1) * rad * 0.40, math.sin(ang1) * rad * 0.40, 0.05),
                rad * 0.65,
                rad * 0.52,
                pk_h * 0.90,
                mats["wet_snow"],
                rings=5,
                segments=18,
                seed=idx * 5 + 3,
                yaw_deg=yaw_m + 22.0,
            )
            _sculpted_snow_pillow(
                stage,
                f"/World/Targets/{tid}/DriftLobeB",
                (math.cos(ang2) * rad * 0.34, math.sin(ang2) * rad * 0.34, 0.05),
                rad * 0.56,
                rad * 0.46,
                pk_h * 0.78,
                mats["wet_snow"],
                rings=5,
                segments=18,
                seed=idx * 7 + 9,
                yaw_deg=yaw_m - 30.0,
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
        visible=True,
        collision_enabled=True,
    )
    ped_prim.CreateAttribute("cleaner:parkPosition", Sdf.ValueTypeNames.Double3, custom=True).Set(
        Gf.Vec3d(*PEDESTRIAN_PARK_POS)
    )
    ped_prim.CreateAttribute("cleaner:parkYawDeg", Sdf.ValueTypeNames.Double, custom=True).Set(
        float(PEDESTRIAN_PARK_YAW_DEG)
    )

    # Pre-author crowd standby slots Pedestrian02..Pedestrian05 on flat pavement z=0.0
    # (invisible + collision disabled until activated via `spawn_crowd` over TCP :8227)
    crowd_routes = {r["id"]: r for r in build_crowd_patrol_routes(site, count=len(CROWD_ACTOR_IDS), zone_id="E1")}
    shared_anims = f"/World/Actors/{actor_id}/Animations"
    for cid in CROWD_ACTOR_IDS:
        if cid == actor_id:
            continue
        park_pos, park_yaw = STREET_PLAZA_CROWD_PARK_POSES[cid]
        c_route = crowd_routes.get(cid, {})
        c_prim = add_pedestrian_actor(
            stage,
            prim_path=f"/World/Actors/{cid}",
            position=park_pos,
            yaw_deg=park_yaw,
            active=False,
            animation="idle",
            waypoints=c_route.get("waypoints"),
            shared_anims_scope=shared_anims,
            visible=False,
            collision_enabled=False,
        )
        c_prim.CreateAttribute("cleaner:parkPosition", Sdf.ValueTypeNames.Double3, custom=True).Set(
            Gf.Vec3d(*park_pos)
        )
        c_prim.CreateAttribute("cleaner:parkYawDeg", Sdf.ValueTypeNames.Double, custom=True).Set(
            float(park_yaw)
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
