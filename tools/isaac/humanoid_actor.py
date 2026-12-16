"""Photorealistic 101-joint NVIDIA Isaac Sim 6.1 Pedestrian Actor & Waypoint Patrol Animator.

References the official NVIDIA Isaac Sim 6.1 character USD (`male_adult_construction_01_new.usd`)
with retargeted 101-joint `Idle` and `Walk` `UsdSkel.Animation` clips, `LidarCollider` spanning
the CleanBot S1 planar LiDAR height band, and a pure-Python `WaypointPatrolAnimator` driven
directly by `sites/<site_id>/site.json -> pedestrian_patrol`.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence
import zlib

ISAAC_DIR = Path(__file__).resolve().parent
if str(ISAAC_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_DIR))

from _pedestrian_anims_data import RETARGETED_ANIMS_ZLIB_B64, SKELETON_101_REST_ZLIB_B64
from usd_env import import_pxr
from usd_helpers import uv_box_mesh

DEFAULT_PEDESTRIAN_PRIM_PATH = "/World/Actors/Pedestrian01"
CROWD_ACTOR_IDS: tuple[str, ...] = (
    "Pedestrian01",
    "Pedestrian02",
    "Pedestrian03",
    "Pedestrian04",
    "Pedestrian05",
)
MAX_CROWD_SIZE: int = len(CROWD_ACTOR_IDS)
PEDESTRIAN_HEIGHT_M = 1.75
LIDAR_COLLIDER_Z_MIN = 0.16
LIDAR_COLLIDER_Z_MAX = 1.72

# Strictly flat-pavement (z = 0.0) parked sidewalk poses for street_plaza (zero overlap with
# P1 roadway, EntranceLanding/EntranceStep, bench_s3, curbs, or DUMP_NORTH snow banks).
STREET_PLAZA_CROWD_PARK_POSES: dict[str, tuple[tuple[float, float, float], float]] = {
    "Pedestrian01": ((-7.2, 12.2, 0.0), -90.0),
    "Pedestrian02": ((-8.2, 12.2, 0.0), -90.0),
    "Pedestrian03": ((2.25, 12.05, 0.0), -90.0),
    "Pedestrian04": ((-18.1, 11.9, 0.0), -90.0),
    "Pedestrian05": ((18.1, 11.9, 0.0), -90.0),
}

# Verified flat-cobblestone (z = 0.0) crowd loops inside street_plaza zone E1
# (x in [-18.0, -7.5], y in [-8.0, 3.0], zero static obstacles, far from curbs & stairs).
_STREET_PLAZA_E1_CROWD_ROUTES: tuple[list[list[float]], ...] = (
    [[-14.2, -5.8], [-10.2, -5.8], [-10.2, -4.2], [-14.2, -4.2]],
    [[-11.4, -4.4], [-15.2, -4.4], [-15.2, -2.4], [-11.4, -2.4]],
    [[-13.0, -2.1], [-9.2, -2.1], [-9.2, -0.4], [-13.0, -0.4]],
    [[-15.4, -0.8], [-10.4, -0.8], [-10.4, 1.1], [-15.4, 1.1]],
    [[-9.6, 1.6], [-14.8, 1.6], [-14.8, -0.1], [-9.6, -0.1]],
)

NVIDIA_ISAAC_PEOPLE_ROOT = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/People"
)
CHARACTER_USD_URL = (
    f"{NVIDIA_ISAAC_PEOPLE_ROOT}/Characters/male_adult_construction_01_new/"
    "male_adult_construction_01_new.usd"
)
IDLE_ANIM_USD_URL = f"{NVIDIA_ISAAC_PEOPLE_ROOT}/Animations/stand_idle_loop.skelanim.usd"
WALK_ANIM_USD_URL = f"{NVIDIA_ISAAC_PEOPLE_ROOT}/Animations/stand_walk_loop.skelanim.usd"

CHARACTER_SUBPATH = "Character"
SKELETON_REL_PATH = (
    "Character/male_adult_construction_01/ManRoot/male_adult_construction_01/"
    "male_adult_construction_01/male_adult_construction_01"
)
CHARACTER_FORWARD_YAW_OFFSET_DEG = 90.0
VALID_ANIMATIONS = ("idle", "walk")


@lru_cache(maxsize=1)
def load_retargeted_anims() -> dict[str, Any]:
    raw50 = json.loads(zlib.decompress(base64.b64decode(RETARGETED_ANIMS_ZLIB_B64)).decode("utf-8"))
    rest101 = json.loads(zlib.decompress(base64.b64decode(SKELETON_101_REST_ZLIB_B64)).decode("utf-8"))

    j50_idx = {name: idx for idx, name in enumerate(raw50["joints"])}
    joints101: list[str] = rest101["joints"]
    rest_t: list[list[float]] = rest101["t"]
    rest_r: list[list[float]] = rest101["r"]

    def _expand(clip50: dict[str, Any]) -> dict[str, Any]:
        bt50 = clip50["base_trans"]
        base_trans_101 = [
            bt50[j50_idx[name]] if name in j50_idx else rest_t[i]
            for i, name in enumerate(joints101)
        ]
        frames_101 = []
        for fr in clip50["frames"]:
            q50 = fr["q"]
            q101 = [
                q50[j50_idx[name]] if name in j50_idx else rest_r[i]
                for i, name in enumerate(joints101)
            ]
            frames_101.append({"t": fr["t"], "hip": fr["hip"], "q": q101})
        return {"base_trans": base_trans_101, "frames": frames_101}

    return {
        "joints": joints101,
        "idle": _expand(raw50["idle"]),
        "walk": _expand(raw50["walk"]),
    }


@dataclass(frozen=True)
class PedestrianPoseSample:
    t_s: float
    x: float
    y: float
    z: float
    yaw_deg: float
    speed_mps: float
    phase: str  # walk | hold
    clip: str   # Walk | Idle


class WaypointPatrolAnimator:
    """Deterministic closed-loop waypoint patrol animator driven by `site.json["pedestrian_patrol"]`."""

    def __init__(
        self,
        waypoints: Sequence[Sequence[float]],
        *,
        speed_mps: float = 1.0,
        hold_s: float = 2.5,
        loop: bool = True,
    ) -> None:
        if not waypoints or len(waypoints) < 2:
            waypoints = [[-4.0, 4.0], [4.0, 4.0]]
        self.waypoints: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in waypoints]
        self.speed_mps = max(0.2, float(speed_mps))
        self.hold_s = max(0.0, float(hold_s))
        self.loop = bool(loop)

        self._segments: list[dict[str, Any]] = []
        t_acc = 0.0
        n = len(self.waypoints)
        for i in range(n):
            p0 = self.waypoints[i]
            p1 = self.waypoints[(i + 1) % n]
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            yaw = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) if dist > 1e-6 else 0.0
            walk_dt = max(0.1, dist / self.speed_mps)
            self._segments.append(
                {
                    "kind": "walk",
                    "t0": t_acc,
                    "t1": t_acc + walk_dt,
                    "p0": p0,
                    "p1": p1,
                    "yaw": yaw,
                }
            )
            t_acc += walk_dt
            if self.hold_s > 0.0:
                self._segments.append(
                    {
                        "kind": "hold",
                        "t0": t_acc,
                        "t1": t_acc + self.hold_s,
                        "p0": p1,
                        "p1": p1,
                        "yaw": yaw,
                    }
                )
                t_acc += self.hold_s
        self.total_duration_s = max(0.1, t_acc)

    def sample_pose(self, t_s: float) -> PedestrianPoseSample:
        t = max(0.0, float(t_s))
        if self.loop:
            t = t % self.total_duration_s
        elif t >= self.total_duration_s:
            last = self._segments[-1]
            px, py = last["p1"]
            return PedestrianPoseSample(t, px, py, 0.0, last["yaw"], 0.0, "hold", "Idle")

        for seg in self._segments:
            if seg["t0"] <= t <= seg["t1"] + 1e-9:
                if seg["kind"] == "walk":
                    span = max(1e-6, seg["t1"] - seg["t0"])
                    u = max(0.0, min(1.0, (t - seg["t0"]) / span))
                    x = seg["p0"][0] + (seg["p1"][0] - seg["p0"][0]) * u
                    y = seg["p0"][1] + (seg["p1"][1] - seg["p0"][1]) * u
                    return PedestrianPoseSample(t, round(x, 4), round(y, 4), 0.0, round(seg["yaw"], 2), self.speed_mps, "walk", "Walk")
                px, py = seg["p0"]
                return PedestrianPoseSample(t, round(px, 4), round(py, 4), 0.0, round(seg["yaw"], 2), 0.0, "hold", "Idle")
        px, py = self.waypoints[0]
        return PedestrianPoseSample(t, px, py, 0.0, 0.0, 0.0, "hold", "Idle")


def _author_skel_animation(stage: Any, anim_path: str, joints: list[str], clip: dict[str, Any], source_url: str) -> Any:
    Gf, Sdf, Usd, _UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, UsdSkel, _UsdUtils, Vt = import_pxr()

    anim = UsdSkel.Animation.Define(stage, anim_path)
    anim.CreateJointsAttr().Set(Vt.TokenArray(joints))

    base_trans = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in clip["base_trans"]]
    unit_scales = Vt.Vec3hArray([Gf.Vec3h(1.0, 1.0, 1.0)] * len(joints))

    trans_attr = anim.CreateTranslationsAttr()
    rots_attr = anim.CreateRotationsAttr()
    anim.CreateScalesAttr().Set(unit_scales)

    for idx, frame in enumerate(clip["frames"]):
        t_code = Usd.TimeCode(float(frame["t"]))
        tr = list(base_trans)
        hip = frame["hip"]
        tr[1] = Gf.Vec3f(float(hip[0]), float(hip[1]), float(hip[2]))
        tr_arr = Vt.Vec3fArray(tr)
        rq_arr = Vt.QuatfArray(
            [Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))) for q in frame["q"]]
        )
        if idx == 0:
            trans_attr.Set(tr_arr)
            rots_attr.Set(rq_arr)
        trans_attr.Set(tr_arr, t_code)
        rots_attr.Set(rq_arr, t_code)

    anim.GetPrim().CreateAttribute("cleaner:sourceAnimationUrl", Sdf.ValueTypeNames.String, custom=True).Set(source_url)
    return anim


def _point_clear_of_obstacles(
    x: float,
    y: float,
    site_cfg: dict[str, Any],
    *,
    margin_m: float = 0.85,
) -> bool:
    bounds = site_cfg.get("bounds_m", {})
    x_min = float(bounds.get("x_min", -20.0)) + 1.0
    x_max = float(bounds.get("x_max", 20.0)) - 1.0
    y_min = float(bounds.get("y_min", -14.0)) + 1.0
    y_max = float(bounds.get("y_max", 14.0)) - 1.0
    if site_cfg.get("site_id") == "street_plaza":
        # Stay strictly south of north snow dumps, EntranceLanding & EntranceStep (y >= 12.0)
        y_max = min(y_max, 11.2)
    if not (x_min <= x <= x_max and y_min <= y <= y_max):
        return False
    dock = site_cfg.get("dock_station", {})
    if "x" in dock and "y" in dock:
        if math.hypot(x - float(dock["x"]), y - float(dock["y"])) < 3.1:
            return False
    for obs in site_cfg.get("static_obstacles", []):
        ox, oy = float(obs["x"]), float(obs["y"])
        hw = float(obs.get("w", 0.6)) * 0.5 + margin_m
        hh = float(obs.get("h", 0.6)) * 0.5 + margin_m
        if abs(x - ox) < hw and abs(y - oy) < hh:
            return False
    return True


def build_crowd_patrol_routes(
    site_cfg: dict[str, Any],
    *,
    count: int = 4,
    zone_id: str | None = "E1",
    speed_mps: float = 0.9,
    hold_s: float = 2.0,
    loop: bool = True,
) -> list[dict[str, Any]]:
    """Build 1..5 deterministic flat-pavement (z=0.0) pedestrian patrol routes for ``spawn_crowd``."""
    n = max(1, min(MAX_CROWD_SIZE, int(count)))
    eff_speed = max(0.3, min(2.0, float(speed_mps)))
    eff_hold = max(0.0, float(hold_s))
    site_id = str(site_cfg.get("site_id", "street_plaza"))

    # Curated verified routes for street_plaza E1 (guaranteed flat cobblestone z=0.0, zero clipping)
    if site_id == "street_plaza" and (zone_id is None or str(zone_id) == "E1"):
        specs: list[dict[str, Any]] = []
        for idx in range(n):
            actor_id = CROWD_ACTOR_IDS[idx]
            wps = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in _STREET_PLAZA_E1_CROWD_ROUTES[idx]]
            specs.append({
                "id": actor_id,
                "prim_path": f"/World/Actors/{actor_id}",
                "zone_id": "E1",
                "waypoints": wps,
                "speed_mps": round(eff_speed * (0.92 + 0.04 * idx), 3),
                "hold_s": eff_hold,
                "loop": bool(loop),
                "t_offset_s": round(idx * 1.15, 2),
            })
        return specs

    # General obstacle-checked flat-pavement route generator for any zone on street_plaza or campus_hall
    zones = list(site_cfg.get("zones", []))
    target_zone = None
    if zone_id is not None:
        for z in zones:
            if str(z.get("id")) == str(zone_id):
                target_zone = z
                break
    if target_zone is None and zones:
        target_zone = zones[0]

    if target_zone is not None and len(target_zone.get("rect_m", [])) == 4:
        x0, y0, x1, y1 = [float(v) for v in target_zone["rect_m"]]
        eff_zone = str(target_zone["id"])
    else:
        b = site_cfg.get("bounds_m", {})
        x0, x1 = float(b.get("x_min", -12.0)) + 2.5, float(b.get("x_max", 12.0)) - 2.5
        y0, y1 = float(b.get("y_min", -8.0)) + 2.5, float(b.get("y_max", 8.0)) - 2.5
        eff_zone = zone_id or "plaza"

    if site_id == "street_plaza":
        y1 = min(y1, 10.8)

    pad_x = min(1.2, max(0.4, (x1 - x0) * 0.14))
    pad_y = min(1.0, max(0.4, (y1 - y0) * 0.12))
    rx0, rx1 = x0 + pad_x, x1 - pad_x
    ry0, ry1 = y0 + pad_y, y1 - pad_y
    if rx1 <= rx0 + 1.0:
        rx0, rx1 = x0 + 0.4, x1 - 0.4
    if ry1 <= ry0 + 1.0:
        ry0, ry1 = y0 + 0.4, y1 - 0.4

    specs = []
    for idx in range(n):
        actor_id = CROWD_ACTOR_IDS[idx]
        frac_a = (idx + 0.5) / float(n + 0.5)
        frac_b = min(0.95, frac_a + 0.16)
        ya = ry0 + (ry1 - ry0) * frac_a
        yb = ry0 + (ry1 - ry0) * frac_b
        xa = rx0 + (rx1 - rx0) * (0.12 if idx % 2 == 0 else 0.88)
        xb = rx0 + (rx1 - rx0) * (0.86 if idx % 2 == 0 else 0.14)

        raw_pts = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
        safe_pts: list[list[float]] = []
        for px, py in raw_pts:
            cx, cy = px, py
            if not _point_clear_of_obstacles(cx, cy, site_cfg):
                for dy_try in (0.0, 0.9, -0.9, 1.8, -1.8):
                    for dx_try in (0.0, 0.9, -0.9, 1.8, -1.8):
                        if _point_clear_of_obstacles(px + dx_try, py + dy_try, site_cfg):
                            cx, cy = px + dx_try, py + dy_try
                            break
                    else:
                        continue
                    break
            safe_pts.append([round(cx, 3), round(cy, 3)])

        specs.append({
            "id": actor_id,
            "prim_path": f"/World/Actors/{actor_id}",
            "zone_id": eff_zone,
            "waypoints": safe_pts,
            "speed_mps": round(eff_speed * (0.92 + 0.04 * idx), 3),
            "hold_s": eff_hold,
            "loop": bool(loop),
            "t_offset_s": round(idx * 1.15, 2),
        })
    return specs


def add_pedestrian_actor(
    stage: Any,
    prim_path: str = DEFAULT_PEDESTRIAN_PRIM_PATH,
    *,
    position: tuple[float, float, float] = (-8.0, 8.0, 0.0),
    yaw_deg: float = 0.0,
    active: bool = False,
    animation: str = "idle",
    waypoints: Sequence[Sequence[float]] | None = None,
    shared_anims_scope: str | None = None,
    visible: bool = True,
    collision_enabled: bool = True,
) -> Any:
    """Author the 101-joint NVIDIA Isaac Sim 6.1 pedestrian into `stage` at `prim_path`."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, UsdPhysics, _UsdShade, UsdSkel, _UsdUtils, _Vt = import_pxr()

    if animation not in VALID_ANIMATIONS:
        raise ValueError(f"Unsupported animation {animation!r}; expected {VALID_ANIMATIONS}")

    root = UsdGeom.Xform.Define(stage, prim_path)
    xf = UsdGeom.XformCommonAPI(root)
    xf.SetTranslate(Gf.Vec3d(float(position[0]), float(position[1]), 0.0))
    xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))
    if not visible:
        UsdGeom.Imageable(root).MakeInvisible()

    # 1. Official NVIDIA 101-joint character reference
    char_xf = UsdGeom.Xform.Define(stage, f"{prim_path}/{CHARACTER_SUBPATH}")
    char_xf.GetPrim().GetReferences().AddReference(CHARACTER_USD_URL)
    c_api = UsdGeom.XformCommonAPI(char_xf)
    c_api.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
    c_api.SetRotate(Gf.Vec3f(0.0, 0.0, CHARACTER_FORWARD_YAW_OFFSET_DEG))

    # 2. Retargeted 101-joint Idle & Walk SkelAnimation clips (optionally shared across crowd actors)
    use_shared = False
    if shared_anims_scope:
        s_idle = f"{shared_anims_scope}/Idle"
        s_walk = f"{shared_anims_scope}/Walk"
        if stage.GetPrimAtPath(s_idle).IsValid() and stage.GetPrimAtPath(s_walk).IsValid():
            idle_path = s_idle
            walk_path = s_walk
            use_shared = True
    if not use_shared:
        anims_scope = f"{prim_path}/Animations"
        stage.DefinePrim(anims_scope, "Scope")
        anim_data = load_retargeted_anims()
        idle_path = f"{anims_scope}/Idle"
        walk_path = f"{anims_scope}/Walk"
        _author_skel_animation(stage, idle_path, anim_data["joints"], anim_data["idle"], IDLE_ANIM_USD_URL)
        _author_skel_animation(stage, walk_path, anim_data["joints"], anim_data["walk"], WALK_ANIM_USD_URL)

    # 3. Clean USD `animation` variant set (`idle` / `walk`) binding `skel:animationSource`
    prim = root.GetPrim()
    skel_path = f"{prim_path}/{SKELETON_REL_PATH}"
    anim_attr = prim.CreateAttribute("cleaner:animation", Sdf.ValueTypeNames.String, custom=True)
    vset = prim.GetVariantSets().AddVariantSet("animation")
    for mode, target in (("idle", idle_path), ("walk", walk_path)):
        vset.AddVariant(mode)
        vset.SetVariantSelection(mode)
        with vset.GetVariantEditContext():
            skel_over = stage.OverridePrim(skel_path)
            binding = UsdSkel.BindingAPI.Apply(skel_over)
            binding.CreateAnimationSourceRel().SetTargets([Sdf.Path(target)])
            anim_attr.Set(mode)
    vset.SetVariantSelection(animation)

    # 4. Invisible LiDAR-plane collider box spanning z = 0.16..1.72 m
    col_h = LIDAR_COLLIDER_Z_MAX - LIDAR_COLLIDER_Z_MIN
    col_z = 0.5 * (LIDAR_COLLIDER_Z_MIN + LIDAR_COLLIDER_Z_MAX)
    collider = uv_box_mesh(stage, f"{prim_path}/LidarCollider", (0.0, 0.0, col_z), (0.40, 0.48, col_h), None, solid=True)
    UsdGeom.Imageable(collider).MakeInvisible()
    col_api = UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    col_api.CreateCollisionEnabledAttr().Set(bool(collision_enabled))

    # 5. Metadata attributes
    prim.CreateAttribute("cleaner:actorType", Sdf.ValueTypeNames.String, custom=True).Set("humanoid_pedestrian")
    prim.CreateAttribute("cleaner:active", Sdf.ValueTypeNames.Bool, custom=True).Set(bool(active))
    prim.CreateAttribute("cleaner:heightM", Sdf.ValueTypeNames.Double, custom=True).Set(PEDESTRIAN_HEIGHT_M)
    prim.CreateAttribute("cleaner:characterAssetUrl", Sdf.ValueTypeNames.String, custom=True).Set(CHARACTER_USD_URL)
    prim.CreateAttribute("cleaner:idleAnimationUrl", Sdf.ValueTypeNames.String, custom=True).Set(IDLE_ANIM_USD_URL)
    prim.CreateAttribute("cleaner:walkAnimationUrl", Sdf.ValueTypeNames.String, custom=True).Set(WALK_ANIM_USD_URL)
    if waypoints is not None:
        prim.CreateAttribute("cleaner:waypointsJson", Sdf.ValueTypeNames.String, custom=True).Set(json.dumps(list(waypoints)))
    return prim


def set_pedestrian_visibility_and_collision(
    stage: Any,
    prim_path: str,
    *,
    visible: bool,
    collision_enabled: bool,
) -> None:
    """Toggle pedestrian visibility and LidarCollider PhysicsCollisionAPI on current edit target."""
    _Gf, _Sdf, _Usd, UsdGeom, _UsdLux, UsdPhysics, *_ = import_pxr()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return
    if visible:
        UsdGeom.Imageable(prim).MakeVisible()
    else:
        UsdGeom.Imageable(prim).MakeInvisible()
    col = stage.GetPrimAtPath(f"{prim_path}/LidarCollider")
    if col and col.IsValid():
        UsdPhysics.CollisionAPI.Apply(col).CreateCollisionEnabledAttr().Set(bool(collision_enabled))


def set_pedestrian_animation(stage: Any, mode: str, prim_path: str = DEFAULT_PEDESTRIAN_PRIM_PATH) -> None:
    _Gf, Sdf, _Usd, _UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, UsdSkel, _UsdUtils, _Vt = import_pxr()

    if mode not in VALID_ANIMATIONS:
        raise ValueError(f"Unsupported pedestrian animation {mode!r}")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise ValueError(f"Pedestrian prim not found: {prim_path}")
    if prim.GetVariantSets().HasVariantSet("animation"):
        prim.GetVariantSet("animation").SetVariantSelection(mode)
    else:
        skel = stage.GetPrimAtPath(f"{prim_path}/{SKELETON_REL_PATH}")
        if skel and skel.IsValid():
            target = f"{prim_path}/Animations/{'Idle' if mode == 'idle' else 'Walk'}"
            UsdSkel.BindingAPI.Apply(skel).CreateAnimationSourceRel().SetTargets([Sdf.Path(target)])
        attr = prim.GetAttribute("cleaner:animation")
        if attr:
            attr.Set(mode)
