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
PEDESTRIAN_HEIGHT_M = 1.75
LIDAR_COLLIDER_Z_MIN = 0.16
LIDAR_COLLIDER_Z_MAX = 1.72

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


def add_pedestrian_actor(
    stage: Any,
    prim_path: str = DEFAULT_PEDESTRIAN_PRIM_PATH,
    *,
    position: tuple[float, float, float] = (-8.0, 8.0, 0.0),
    yaw_deg: float = 0.0,
    active: bool = False,
    animation: str = "idle",
    waypoints: Sequence[Sequence[float]] | None = None,
) -> Any:
    """Author the 101-joint NVIDIA Isaac Sim 6.1 pedestrian into `stage` at `prim_path`."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, UsdSkel, _UsdUtils, _Vt = import_pxr()

    if animation not in VALID_ANIMATIONS:
        raise ValueError(f"Unsupported animation {animation!r}; expected {VALID_ANIMATIONS}")

    root = UsdGeom.Xform.Define(stage, prim_path)
    xf = UsdGeom.XformCommonAPI(root)
    xf.SetTranslate(Gf.Vec3d(*[float(v) for v in position]))
    xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))

    # 1. Official NVIDIA 101-joint character reference
    char_xf = UsdGeom.Xform.Define(stage, f"{prim_path}/{CHARACTER_SUBPATH}")
    char_xf.GetPrim().GetReferences().AddReference(CHARACTER_USD_URL)
    c_api = UsdGeom.XformCommonAPI(char_xf)
    c_api.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
    c_api.SetRotate(Gf.Vec3f(0.0, 0.0, CHARACTER_FORWARD_YAW_OFFSET_DEG))

    # 2. Retargeted 101-joint Idle & Walk SkelAnimation clips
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
