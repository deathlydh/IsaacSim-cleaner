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


def _add_review_camera(stage: Any, name: str, eye: tuple[float, float, float], target: tuple[float, float, float], focal: float = 20.0, ortho_span: float | None = None) -> None:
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
    for key in ("campus_porcelain", "wet_puddle", "plaster_wall", "brushed_aluminum", "dark_graphite", "wood_slats", "safety_stripes"):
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
    mats["curtain_glass"] = define_pbr_material(stage, "/World/Materials/curtain_glass", diffuse_color=(0.68, 0.80, 0.90), roughness=0.06, opacity=0.28)
    mats["ceiling_diffuser"] = define_pbr_material(
        stage, "/World/Materials/ceiling_diffuser", diffuse_color=(0.96, 0.97, 0.99), roughness=0.25, emissive_color=(1.1, 1.12, 1.16)
    )
    mats["zone_line"] = define_pbr_material(stage, "/World/Materials/zone_line", diffuse_color=(0.08, 0.72, 0.56), roughness=0.48)
    mats["kiosk_counter"] = define_pbr_material(stage, "/World/Materials/kiosk_counter", diffuse_color=(0.16, 0.12, 0.10), roughness=0.36)
    mats["dock_campus_sign"] = define_pbr_material(
        stage, "/World/Materials/dock_campus_sign", albedo_path=signs["dock_campus_sign"], emissive_texture_path=signs["dock_campus_sign"], emissive_scale=0.35, roughness=0.38, wrap="clamp"
    )
    mats["coffee_kiosk_sign"] = define_pbr_material(
        stage, "/World/Materials/coffee_kiosk_sign", albedo_path=signs["coffee_kiosk_sign"], emissive_texture_path=signs["coffee_kiosk_sign"], emissive_scale=0.28, roughness=0.40, wrap="clamp"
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

    # Polished porcelain floor slab
    uv_box_mesh(stage, "/World/Environment/HallFloorSlab", (cx, cy, -0.15), (w_m + 0.6, h_m + 0.6, 0.30), mats["campus_porcelain"], tile_m=2.0, solid=True)

    # Perimeter walls (South & West architectural plaster; North & East panoramic glazed curtain walls!)
    wall_t = 0.30
    uv_box_mesh(stage, "/World/Environment/WallSouth", (cx, float(b["y_min"]) - wall_t * 0.5, ceil_z * 0.5), (w_m + 0.6, wall_t, ceil_z), mats["plaster_wall"], tile_m=3.0, solid=True)
    uv_box_mesh(stage, "/World/Environment/WallWest", (float(b["x_min"]) - wall_t * 0.5, cy, ceil_z * 0.5), (wall_t, h_m + 0.6, ceil_z), mats["plaster_wall"], tile_m=3.0, solid=True)

    # Panoramic glass curtain walls on North & East with dark aluminum mullions
    uv_box_mesh(stage, "/World/Environment/CurtainGlassNorth", (cx, float(b["y_max"]) + 0.08, ceil_z * 0.5), (w_m, 0.08, ceil_z - 0.6), mats["curtain_glass"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurtainGlassEast", (float(b["x_max"]) + 0.08, cy, ceil_z * 0.5), (0.08, h_m, ceil_z - 0.6), mats["curtain_glass"], solid=True)
    for mx in range(-14, 16, 4):
        uv_box_mesh(stage, f"/World/Environment/MullionN_{mx + 20}", (float(mx), float(b["y_max"]) + 0.06, ceil_z * 0.5), (0.14, 0.18, ceil_z), mats["dark_graphite"])
    for my in range(-10, 12, 4):
        uv_box_mesh(stage, f"/World/Environment/MullionE_{my + 20}", (float(b["x_max"]) + 0.06, float(my), ceil_z * 0.5), (0.18, 0.14, ceil_z), mats["dark_graphite"])

    # Architectural ceiling soffit & acoustic beams + recessed LED light troffers
    uv_box_mesh(stage, "/World/Environment/CeilingSlab", (cx, cy, ceil_z + 0.15), (w_m + 0.8, h_m + 0.8, 0.30), mats["plaster_wall"], tile_m=4.0)
    fixture_coords = [(fx, fy) for fx in (-11.0, -3.5, 4.0, 11.0) for fy in (-7.0, 0.0, 7.0)]
    for i, (fx, fy) in enumerate(fixture_coords):
        uv_box_mesh(stage, f"/World/Environment/LedPanel_{i}", (fx, fy, ceil_z - 0.04), (2.4, 0.55, 0.06), mats["ceiling_diffuser"], no_shadow=True)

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

        t = 0.06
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
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Plinth", (0.0, 0.0, 0.20), (ow + 0.06, oh + 0.06, 0.40), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Shaft", (0.0, 0.0, ceil_z * 0.5), (ow, oh, ceil_z), mats["brushed_aluminum"], tile_m=1.5)
            col_h = ceil_z
        elif kind == "bench":
            vis = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}/Visuals")
            UsdGeom.XformCommonAPI(vis).SetScale(Gf.Vec3f(ow / 2.25, oh / 0.72, 1.0))
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "bench.usdc").resolve().as_posix())
            col_h = 0.90
        elif kind == "kiosk":
            # Architectural coffee kiosk counter + backbar + canopy + illuminated sign
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/CounterBase", (0.0, 0.0, 0.55), (ow, oh, 1.10), mats["wood_slats"], tile_m=1.2)
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/CounterTop", (0.0, 0.0, 1.14), (ow + 0.08, oh + 0.08, 0.08), mats["kiosk_counter"])
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/BackWall", (ow * 0.35, 0.0, 1.45), (0.35, oh, 2.90), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/Canopy", (0.0, 0.0, 2.95), (ow + 0.15, oh + 0.15, 0.28), mats["dark_graphite"])
            textured_vertical_sign(stage, f"/World/Obstacles/{oid}/KioskSign", (-ow * 0.5 - 0.09, 0.0, 2.95), oh * 0.88, 0.42, 180.0, mats["coffee_kiosk_sign"])
            col_h = 3.10
        elif kind == "planter":
            vis = UsdGeom.Xform.Define(stage, f"/World/Obstacles/{oid}/Visuals")
            UsdGeom.XformCommonAPI(vis).SetScale(Gf.Vec3f(ow / 1.84, oh / 1.84, 0.85))
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "planter.usdc").resolve().as_posix())
            col_h = 2.1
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
            sc = max(0.7, rad / 0.30)
            m_api = UsdGeom.XformCommonAPI(m_xf)
            m_api.SetRotate(Gf.Vec3f(0.0, 0.0, float((idx * 61) % 360)))
            m_api.SetScale(Gf.Vec3f(sc, sc, 1.0))
            m_xf.GetPrim().GetReferences().AddReference((mesh_dir / "debris_cluster.usdc").resolve().as_posix())
        elif tkind == "wet_hazard":
            textured_disc_mesh(stage, f"/World/Targets/{tid}/PuddleMesh", (0.0, 0.0, 0.003), rad, 0.008, mats["wet_puddle"], seed=idx + 23)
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

    def _author_lighting_preset(preset: str) -> None:
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/AtriumDome")
        if preset == "day":
            dome.CreateIntensityAttr(420.0)
            dome.CreateColorAttr(Gf.Vec3f(0.95, 0.98, 1.0))
            panel_int = 14500.0
            panel_col = Gf.Vec3f(0.98, 0.99, 1.0)
        elif preset == "dusk":
            dome.CreateIntensityAttr(120.0)
            dome.CreateColorAttr(Gf.Vec3f(0.98, 0.78, 0.56))
            panel_int = 10500.0
            panel_col = Gf.Vec3f(1.0, 0.90, 0.76)
        else:  # night
            dome.CreateIntensityAttr(24.0)
            dome.CreateColorAttr(Gf.Vec3f(0.18, 0.24, 0.38))
            panel_int = 4200.0
            panel_col = Gf.Vec3f(1.0, 0.84, 0.62)

        for i, (fx, fy) in enumerate(fixture_coords):
            rl = UsdLux.RectLight.Define(stage, f"/World/Lights/CeilingLight_{i}")
            rl.CreateWidthAttr(2.35)
            rl.CreateHeightAttr(0.52)
            rl.CreateNormalizeAttr(True)
            rl.CreateIntensityAttr(panel_int)
            rl.CreateColorAttr(panel_col)
            UsdGeom.XformCommonAPI(rl).SetTranslate(Gf.Vec3d(fx, fy, ceil_z - 0.12))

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
