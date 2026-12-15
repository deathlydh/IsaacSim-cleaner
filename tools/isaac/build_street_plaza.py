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


def _add_review_camera(stage: Any, name: str, eye: tuple[float, float, float], target: tuple[float, float, float], focal: float = 20.0, ortho_span: float | None = None) -> None:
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
    for key in ("wet_cobblestone", "tactile_paving", "dry_snow", "wet_snow", "ice_patch", "campus_brick", "brushed_aluminum", "dark_graphite", "safety_stripes"):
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
    mats["granite_curb"] = define_pbr_material(stage, "/World/Materials/granite_curb", diffuse_color=(0.34, 0.36, 0.39), roughness=0.72)
    mats["window_glass"] = define_pbr_material(stage, "/World/Materials/window_glass", diffuse_color=(0.08, 0.13, 0.20), metallic=0.15, roughness=0.08)
    mats["zone_line"] = define_pbr_material(stage, "/World/Materials/zone_line", diffuse_color=(0.24, 0.68, 0.92), roughness=0.55)
    mats["dock_winter_sign"] = define_pbr_material(
        stage, "/World/Materials/dock_winter_sign", albedo_path=signs["dock_winter_sign"], emissive_texture_path=signs["dock_winter_sign"], emissive_scale=0.35, roughness=0.38, wrap="clamp"
    )
    mats["campus_building_sign"] = define_pbr_material(
        stage, "/World/Materials/campus_building_sign", albedo_path=signs["campus_building_sign"], roughness=0.42, wrap="clamp"
    )

    # ------------------------------------------------------------------
    # 1. Ground: 40x28 m Dark Wet Winter Cobblestone + Tactile Paving + Curbs
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Environment", "Xform")
    b = site["bounds_m"]
    w_m = float(b["width"])
    h_m = float(b["height"])
    cx = 0.5 * (float(b["x_min"]) + float(b["x_max"]))
    cy = 0.5 * (float(b["y_min"]) + float(b["y_max"]))

    # Thick solid slab below z=0 with PBR wet cobblestone top at z=0.0
    uv_box_mesh(stage, "/World/Environment/PlazaGroundSlab", (cx, cy, -0.15), (w_m + 2.0, h_m + 2.0, 0.30), mats["wet_cobblestone"], tile_m=2.2, solid=True)

    # Tactile yellow paving strips bordering the pedestrian alley (P1) and entrance (E1)
    textured_ground_quad(stage, "/World/Environment/TactileStripAlleySouth", (0.0, 4.2), (35.5, 0.45), 0.004, mats["tactile_paving"], tile_m=0.6, no_shadow=True)
    textured_ground_quad(stage, "/World/Environment/TactileStripAlleyNorth", (0.0, 11.6), (35.5, 0.45), 0.004, mats["tactile_paving"], tile_m=0.6, no_shadow=True)
    textured_ground_quad(stage, "/World/Environment/TactileStripEntrance", (-7.3, -2.5), (0.45, 11.2), 0.004, mats["tactile_paving"], tile_m=0.6, no_shadow=True)

    # Granite perimeter curbs framing the 40x28 m plaza
    uv_box_mesh(stage, "/World/Environment/CurbNorth", (cx, float(b["y_max"]) + 0.25, 0.12), (w_m + 1.0, 0.50, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurbSouth", (cx, float(b["y_min"]) - 0.25, 0.12), (w_m + 1.0, 0.50, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurbWest", (float(b["x_min"]) - 0.25, cy, 0.12), (0.50, h_m + 1.0, 0.24), mats["granite_curb"], solid=True)
    uv_box_mesh(stage, "/World/Environment/CurbEast", (float(b["x_max"]) + 0.25, cy, 0.12), (0.50, h_m + 1.0, 0.24), mats["granite_curb"], solid=True)

    # Campus Red-Brick Robotics Laboratory Facade along North Edge (y = +14.6 m, matching concept_render_proto.jpg!)
    uv_box_mesh(stage, "/World/Environment/CampusFacadeNorth", (0.0, float(b["y_max"]) + 2.0, 4.8), (w_m + 4.0, 3.0, 9.6), mats["campus_brick"], tile_m=2.6, solid=True)
    uv_box_mesh(stage, "/World/Environment/FacadeRoofSnowCap", (0.0, float(b["y_max"]) + 2.0, 9.68), (w_m + 4.2, 3.2, 0.18), mats["dry_snow"], tile_m=3.0)
    # Architectural window bays & Robotics Lab entrance portico
    for idx, wx in enumerate((-15.0, -10.5, -6.0, 3.5, 8.0, 12.5, 16.5)):
        for floor_i, wz in enumerate((2.4, 6.2)):
            uv_box_mesh(stage, f"/World/Environment/WindowFrame_{idx}_{floor_i}", (wx, float(b["y_max"]) + 0.48, wz), (2.4, 0.16, 2.6), mats["dark_graphite"])
            uv_box_mesh(stage, f"/World/Environment/WindowGlass_{idx}_{floor_i}", (wx, float(b["y_max"]) + 0.46, wz), (2.15, 0.08, 2.35), mats["window_glass"])
    # Entrance portico canopy & "ЛАБОРАТОРИЯ РОБОТОТЕХНИКИ" sign
    uv_box_mesh(stage, "/World/Environment/EntranceCanopy", (-1.2, float(b["y_max"]) - 0.3, 3.6), (5.2, 1.8, 0.36), mats["brushed_aluminum"])
    uv_box_mesh(stage, "/World/Environment/EntranceCanopySnow", (-1.2, float(b["y_max"]) - 0.3, 3.84), (5.1, 1.7, 0.12), mats["dry_snow"], tile_m=2.0)
    textured_vertical_sign(stage, "/World/Environment/CampusLabSign", (-1.2, float(b["y_max"]) - 1.22, 3.60), 4.8, 0.72, -90.0, mats["campus_building_sign"])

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

        # Thin corner alignment markers (no shadows, flush at z=0.003 m)
        t = 0.08
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderN", (0.0, zh * 0.5), (zw, t), 0.003, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderS", (0.0, -zh * 0.5), (zw, t), 0.003, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderW", (-zw * 0.5, 0.0), (t, zh), 0.003, mats["zone_line"], no_shadow=True)
        textured_ground_quad(stage, f"/World/Zones/{zid}/BorderE", (zw * 0.5, 0.0), (t, zh), 0.003, mats["zone_line"], no_shadow=True)

    # ------------------------------------------------------------------
    # 3. Snow Dump Zones (`/World/SnowDumps/DUMP_SOUTH`, `DUMP_NORTH`)
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/SnowDumps", "Scope")
    for dump in site.get("snow_dump_zones", []):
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
        bank_api.SetScale(Gf.Vec3f(dw * 0.44, dh * 0.46, 1.15))
        bank.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
        UsdShade.MaterialBindingAPI.Apply(bank.GetPrim()).Bind(mats["dry_snow"])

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
    for obs in site["static_obstacles"]:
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
            col_h = 4.4
            lamp_positions.append((oid, ox, oy - 0.82))
        elif kind == "tree_planter":
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "planter.usdc").resolve().as_posix())
            v_api.SetScale(Gf.Vec3f(ow / 1.84, oh / 1.84, 1.05))
            col_h = 2.6
        elif kind == "bench":
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "bench.usdc").resolve().as_posix())
            v_api.SetScale(Gf.Vec3f(ow / 2.25, oh / 0.72, 1.0))
            # Snow dusting pillow on winter bench seat
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/BenchSnowCap", (0.0, 0.0, 0.50), (ow * 0.90, oh * 0.52, 0.05), mats["dry_snow"], tile_m=1.2)
            col_h = 0.92
        elif kind == "trash_bin":
            vis.GetPrim().GetReferences().AddReference((mesh_dir / "trash_bin.usdc").resolve().as_posix())
            col_h = 1.05
        else:
            uv_box_mesh(stage, f"/World/Obstacles/{oid}/FallbackBox", (0.0, 0.0, 0.5), (ow, oh, 1.0), mats["granite_curb"])

        # Analytical solid LiDAR collider matching site.json footprint
        col = uv_box_mesh(stage, f"/World/Obstacles/{oid}/Collider", (0.0, 0.0, col_h * 0.5), (ow, oh, col_h), None, solid=True)
        UsdGeom.Imageable(col).MakeInvisible()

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
            z_scale = max(0.35, (depth_cm / 100.0) / 0.25)
            m_api.SetRotate(Gf.Vec3f(0.0, 0.0, float((idx * 47) % 360)))
            m_api.SetScale(Gf.Vec3f(rad, rad * 0.92, z_scale))
            m_xf.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            UsdShade.MaterialBindingAPI.Apply(m_xf.GetPrim()).Bind(mats[tkind])
        elif tkind == "ice_patch":
            textured_disc_mesh(
                stage,
                f"/World/Targets/{tid}/IceDisc",
                (0.0, 0.0, 0.004),
                rad,
                max(0.012, depth_cm / 100.0),
                mats["ice_patch"],
                seed=idx + 11,
            )
        elif tkind == "large_obstacle":
            cone = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/ConeMesh")
            cone.GetPrim().GetReferences().AddReference((mesh_dir / "traffic_cone.usdc").resolve().as_posix())
            # Snow drift tucked around base of traffic cone
            base_snow = UsdGeom.Xform.Define(stage, f"/World/Targets/{tid}/SnowBase")
            UsdGeom.XformCommonAPI(base_snow).SetScale(Gf.Vec3f(rad * 1.1, rad * 1.1, 0.35))
            base_snow.GetPrim().GetReferences().AddReference((mesh_dir / "snow_mound.usdc").resolve().as_posix())
            UsdShade.MaterialBindingAPI.Apply(base_snow.GetPrim()).Bind(mats["dry_snow"])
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
    # 8. 3 USD Lighting Variants (`day`, `dusk`, `night`) on `/World`
    # ------------------------------------------------------------------
    stage.DefinePrim("/World/Lights", "Scope")

    def _author_lighting_preset(preset: str) -> None:
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/SkyDome")
        sun = UsdLux.DistantLight.Define(stage, "/World/Lights/SunLight")
        sun_xf = UsdGeom.XformCommonAPI(sun)

        if preset == "day":
            dome.CreateIntensityAttr(850.0)
            dome.CreateColorAttr(Gf.Vec3f(0.82, 0.90, 1.0))
            sun.CreateIntensityAttr(3200.0)
            sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
            sun.CreateAngleAttr(1.2)
            sun_xf.SetRotate(Gf.Vec3f(-48.0, 22.0, -35.0))
            lamp_intensity = 0.0
        elif preset == "dusk":
            dome.CreateIntensityAttr(240.0)
            dome.CreateColorAttr(Gf.Vec3f(0.36, 0.44, 0.72))
            sun.CreateIntensityAttr(650.0)
            sun.CreateColorAttr(Gf.Vec3f(1.0, 0.56, 0.28))
            sun.CreateAngleAttr(2.4)
            sun_xf.SetRotate(Gf.Vec3f(-16.0, 34.0, -68.0))
            lamp_intensity = 16000.0
        else:  # night
            dome.CreateIntensityAttr(42.0)
            dome.CreateColorAttr(Gf.Vec3f(0.14, 0.22, 0.42))
            sun.CreateIntensityAttr(45.0)
            sun.CreateColorAttr(Gf.Vec3f(0.55, 0.68, 0.95))
            sun.CreateAngleAttr(1.0)
            sun_xf.SetRotate(Gf.Vec3f(-62.0, 10.0, 40.0))
            lamp_intensity = 42000.0

        for oid, lx, ly in lamp_positions:
            sl = UsdLux.SphereLight.Define(stage, f"/World/Lights/StreetLamp_{oid}")
            sl.CreateRadiusAttr(0.22)
            sl.CreateIntensityAttr(lamp_intensity)
            sl.CreateColorAttr(Gf.Vec3f(1.0, 0.84, 0.58))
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
