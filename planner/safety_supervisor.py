"""Safety supervisor enforcing pedestrian stop/wait/reroute, social crowd safety,
3-tier deep snow handling, optical de-icing, and E-STOP rules.
"""
from __future__ import annotations

import math
from typing import Any, Sequence


DEEP_SNOW_NORMAL_MAX_M: float = 0.30
DEEP_SNOW_BITE_MAX_M: float = 0.65
DEEP_SNOW_BITE_SPEED_MPS: float = 0.25
DEEP_SNOW_BITE_ADVANCE_M: float = 0.45
DEEP_SNOW_BITE_RETRACT_M: float = 0.35
DEEP_SNOW_AUGER_UNLOAD_PCT: float = 85.0
DEEP_SNOW_WALL_CRITICAL_MSG_RU: str = "Снежный завал > 0.8 м — требуется тяжёлая техника"


def _wrap_angle_deg(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def classify_deep_snow(
    depth_m: float,
    auger_load_pct: float = 0.0,
) -> dict[str, Any]:
    """3-tier deep snow policy for CleanBot S1.

    - ``0.00..0.30 m``: ``normal`` — standard snow clearing pass.
    - ``0.30..0.65 m``: ``deep_snow_bite`` — Bite & Retract (0.25 m/s, turbo auger,
      advance 0.45 m -> reverse 0.35 m; if auger load > 85%, short unload/reverse relief).
    - ``> 0.65 m``: ``deep_snow_wall`` — NEVER ram; A* detour + photo evidence + critical incident.
    """
    d = max(0.0, float(depth_m))
    load = max(0.0, min(100.0, float(auger_load_pct)))

    if d > DEEP_SNOW_BITE_MAX_M:
        return {
            "mode": "deep_snow_wall",
            "depth_m": round(d, 3),
            "allow_ram": False,
            "bypass_required": True,
            "max_speed_mps": 0.45,
            "recommended_mode": "idle",
            "advance_m": 0.0,
            "retract_m": 0.0,
            "auger_unload_required": False,
            "incident_kind": "deep_snow_wall",
            "reason": DEEP_SNOW_WALL_CRITICAL_MSG_RU,
        }

    if d > DEEP_SNOW_NORMAL_MAX_M:
        unload_needed = load > DEEP_SNOW_AUGER_UNLOAD_PCT
        return {
            "mode": "deep_snow_bite",
            "depth_m": round(d, 3),
            "allow_ram": True,
            "bypass_required": False,
            "max_speed_mps": DEEP_SNOW_BITE_SPEED_MPS,
            "recommended_mode": "turbo",
            "advance_m": DEEP_SNOW_BITE_ADVANCE_M,
            "retract_m": DEEP_SNOW_BITE_RETRACT_M,
            "auger_unload_required": unload_needed,
            "incident_kind": None,
            "reason": (
                f"Перегрузка шнека ({load:.1f}% > 85%) в глубоком снегу ({d:.2f} м) — кратковременный откат и разгрузка"
                if unload_needed
                else f"Глубокий сугроб ({d:.2f} м): режим «Надкусывание и откат» (0.25 м/с, турбо-шнек)"
            ),
        }

    return {
        "mode": "normal",
        "depth_m": round(d, 3),
        "allow_ram": True,
        "bypass_required": False,
        "max_speed_mps": None,
        "recommended_mode": "snow_blower",
        "advance_m": 0.0,
        "retract_m": 0.0,
        "auger_unload_required": False,
        "incident_kind": None,
        "reason": f"Штатный слой снега ({d:.2f} м <= 0.30 м)",
    }


class SafetySupervisor:
    """Evaluates immediate motion and attachment interlock safety permissions."""

    def __init__(
        self,
        stop_distance_m: float = 1.2,
        wait_limit_s: float = 8.0,
        occlusion_threshold_pct: float = 45.0,
    ) -> None:
        self.stop_distance_m = float(stop_distance_m)
        self.wait_limit_s = float(wait_limit_s)
        self.occlusion_threshold_pct = float(occlusion_threshold_pct)

    def evaluate(
        self,
        obstacle_distance_m: float | None,
        wait_elapsed_s: float,
        sensor_occlusion_pct: float,
        estop_active: bool,
    ) -> dict[str, Any]:
        """Evaluate current hazards and return safety action + motion/attachment permissions."""
        if estop_active:
            return {
                "action": "estop",
                "reason": "Активирован аппаратный E-STOP — движение и навесной модуль заблокированы",
                "allow_motion": False,
                "allow_attachment": False,
            }

        occ = float(sensor_occlusion_pct)
        if occ >= self.occlusion_threshold_pct:
            return {
                "action": "deice_sensors",
                "reason": (
                    f"Критическое налипание снега на датчики ({occ:.1f}% >= "
                    f"{self.occlusion_threshold_pct:.1f}%) — требуется обогрев или оттайка на базе"
                ),
                "allow_motion": False,
                "allow_attachment": False,
            }

        if obstacle_distance_m is not None and float(obstacle_distance_m) < self.stop_distance_m:
            dist = float(obstacle_distance_m)
            elapsed = max(0.0, float(wait_elapsed_s))
            if elapsed >= self.wait_limit_s:
                return {
                    "action": "reroute",
                    "reason": (
                        f"Препятствие на дистанции {dist:.2f} м сохраняется "
                        f"{elapsed:.1f} с (>= {self.wait_limit_s:.1f} с) — запуск A* объезда"
                    ),
                    "allow_motion": True,
                    "allow_attachment": False,
                }
            return {
                "action": "stop_wait",
                "reason": (
                    f"Пешеход/препятствие ближе {self.stop_distance_m:.2f} м "
                    f"({dist:.2f} м) — безопасная остановка ({elapsed:.1f}/{self.wait_limit_s:.1f} с)"
                ),
                "allow_motion": False,
                "allow_attachment": False,
            }

        return {
            "action": "proceed",
            "reason": "Путь свободен, датчики в норме",
            "allow_motion": True,
            "allow_attachment": True,
        }


class SocialSafetySupervisor(SafetySupervisor):
    """Social navigation & crowd safety supervisor extending SafetySupervisor.

    Rules:
      - Pedestrian at 1.4..4.0 m (incl. 2.5..4.0 m social zone):
        slow down to ``<= 0.45 m/s`` AND deflect ``chute_angle_deg`` automatically
        to the OPPOSITE side away from the nearest pedestrian (``chute_safety_override=True``).
      - Pedestrian < 1.4 m:
        immediate stop + hardware interlock disables auger AND ``EjectaParticles``.
      - >= 3 pedestrians blocking active zone for > 6.0 s:
        return ``action="zone_deferred"`` (``zone_deferred=True``) so MissionManager
        defers the zone, cleans a free zone first, and revisits later.
    """

    def __init__(
        self,
        stop_distance_m: float = 1.2,
        wait_limit_s: float = 8.0,
        occlusion_threshold_pct: float = 45.0,
        *,
        pedestrian_stop_distance_m: float = 1.4,
        pedestrian_slow_distance_m: float = 4.0,
        social_slow_speed_mps: float = 0.45,
        crowd_defer_count: int = 3,
        crowd_defer_wait_s: float = 6.0,
        chute_deflect_mag_deg: float = 65.0,
    ) -> None:
        super().__init__(
            stop_distance_m=stop_distance_m,
            wait_limit_s=wait_limit_s,
            occlusion_threshold_pct=occlusion_threshold_pct,
        )
        self.pedestrian_stop_distance_m = float(pedestrian_stop_distance_m)
        self.pedestrian_slow_distance_m = float(pedestrian_slow_distance_m)
        self.social_slow_speed_mps = float(social_slow_speed_mps)
        self.crowd_defer_count = max(1, int(crowd_defer_count))
        self.crowd_defer_wait_s = max(0.5, float(crowd_defer_wait_s))
        self.chute_deflect_mag_deg = max(30.0, min(75.0, float(chute_deflect_mag_deg)))

    def compute_safe_chute_angle(
        self,
        robot_pose: Sequence[float],
        pedestrians: Sequence[dict[str, Any]],
        nominal_chute_angle_deg: float,
        *,
        chute_range_deg: tuple[float, float] = (-75.0, 75.0),
    ) -> tuple[float, bool, dict[str, Any] | None]:
        """Deflect chute away from the nearest active pedestrian within ``pedestrian_slow_distance_m``."""
        rx, ry, yaw_deg = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
        lo, hi = float(chute_range_deg[0]), float(chute_range_deg[1])
        nearest: dict[str, Any] | None = None
        min_d = float("inf")

        for p in pedestrians:
            if not p.get("active", True):
                continue
            px, py = float(p["x"]), float(p["y"])
            d = math.hypot(px - rx, py - ry)
            if d < min_d:
                min_d = d
                nearest = {"id": str(p.get("id", "Pedestrian")), "x": px, "y": py, "distance_m": round(d, 3)}

        if nearest is None or min_d > self.pedestrian_slow_distance_m:
            return (round(max(lo, min(hi, float(nominal_chute_angle_deg))), 2), False, nearest)

        # Score both candidate deflection sides (-mag = RIGHT vs +mag = LEFT) against ALL nearby pedestrians
        # so a dense crowd on one side always forces the discharge chute cleanly to the opposite open side.
        nearby = []
        for p in pedestrians:
            if not p.get("active", True):
                continue
            px, py = float(p["x"]), float(p["y"])
            d = math.hypot(px - rx, py - ry)
            if d <= self.pedestrian_slow_distance_m + 1.5:
                rel = _wrap_angle_deg(math.degrees(math.atan2(py - ry, px - rx)) - yaw_deg)
                nearby.append((d, rel))

        cand_right = round(max(lo, min(hi, -self.chute_deflect_mag_deg)), 2)
        cand_left = round(max(lo, min(hi, self.chute_deflect_mag_deg)), 2)

        def _side_clearance_score(chute_deg: float) -> float:
            # Higher score = throw direction is farther angularly from nearby pedestrians (weighted by 1/d)
            score = 0.0
            for d, rel in nearby:
                ang_sep = abs(_wrap_angle_deg(rel - chute_deg))
                weight = 1.0 / max(0.5, d)
                score += weight * ang_sep
                # Heavy penalty if any pedestrian lies within ±45 deg of the snow jet
                if ang_sep < 45.0:
                    score -= weight * (45.0 - ang_sep) * 4.0
            return score

        score_right = _side_clearance_score(cand_right)
        score_left = _side_clearance_score(cand_left)
        if abs(score_right - score_left) > 1e-3:
            deflected = cand_right if score_right > score_left else cand_left
        else:
            bearing_world = math.degrees(math.atan2(nearest["y"] - ry, nearest["x"] - rx))
            rel_deg = _wrap_angle_deg(bearing_world - yaw_deg)
            deflected = cand_right if rel_deg >= 0.0 else cand_left
        return (deflected, True, nearest)

    def evaluate_social(
        self,
        *,
        robot_pose: Sequence[float],
        pedestrians: Sequence[dict[str, Any]],
        nominal_chute_angle_deg: float = 45.0,
        zone_rect: tuple[float, float, float, float] | None = None,
        crowd_block_elapsed_s: float = 0.0,
        obstacle_distance_m: float | None = None,
        wait_elapsed_s: float = 0.0,
        sensor_occlusion_pct: float = 0.0,
        estop_active: bool = False,
        chute_range_deg: tuple[float, float] = (-75.0, 75.0),
    ) -> dict[str, Any]:
        """Evaluate combined hardware + social crowd safety rules."""
        rx, ry = float(robot_pose[0]), float(robot_pose[1])
        active_peds = [p for p in pedestrians if p.get("active", True)]
        safe_chute, chute_override, nearest = self.compute_safe_chute_angle(
            robot_pose,
            active_peds,
            nominal_chute_angle_deg,
            chute_range_deg=chute_range_deg,
        )
        nearest_d: float | None = float(nearest["distance_m"]) if nearest is not None else None

        # Count active pedestrians occupying/blocking the active zone
        in_zone_count = 0
        for p in active_peds:
            px, py = float(p["x"]), float(p["y"])
            if zone_rect is not None:
                x0, y0, x1, y1 = zone_rect
                if (x0 - 0.8) <= px <= (x1 + 0.8) and (y0 - 0.8) <= py <= (y1 + 0.8):
                    in_zone_count += 1
            else:
                if math.hypot(px - rx, py - ry) <= 6.0:
                    in_zone_count += 1

        # 1. Hard hardware overrides first (E-STOP & lens fouling)
        if estop_active:
            base = self.evaluate(obstacle_distance_m, wait_elapsed_s, sensor_occlusion_pct, estop_active=True)
            base.update({
                "max_speed_mps": 0.0,
                "safe_chute_angle_deg": safe_chute,
                "chute_safety_override": False,
                "nearest_pedestrian_m": nearest_d,
                "crowd_in_zone": in_zone_count,
                "zone_deferred": False,
            })
            return base

        if float(sensor_occlusion_pct) >= self.occlusion_threshold_pct:
            base = self.evaluate(obstacle_distance_m, wait_elapsed_s, sensor_occlusion_pct, estop_active=False)
            base.update({
                "max_speed_mps": 0.0,
                "safe_chute_angle_deg": safe_chute,
                "chute_safety_override": chute_override,
                "nearest_pedestrian_m": nearest_d,
                "crowd_in_zone": in_zone_count,
                "zone_deferred": False,
            })
            return base

        # 2. Crowd zone deferral: >= 3 pedestrians blocking active zone for > 6.0 s
        if in_zone_count >= self.crowd_defer_count and float(crowd_block_elapsed_s) > self.crowd_defer_wait_s:
            return {
                "action": "zone_deferred",
                "reason": (
                    f"В активной зоне {in_zone_count} пешеходов (>={self.crowd_defer_count}) "
                    f"более {self.crowd_defer_wait_s:.1f} с ({crowd_block_elapsed_s:.1f} с) — "
                    "зона отложена (zone_deferred), переход к свободной зоне"
                ),
                "allow_motion": True,
                "allow_attachment": False,
                "max_speed_mps": self.social_slow_speed_mps,
                "safe_chute_angle_deg": safe_chute,
                "chute_safety_override": True,
                "nearest_pedestrian_m": nearest_d,
                "crowd_in_zone": in_zone_count,
                "zone_deferred": True,
            }

        # 3. Pedestrian immediate stop ring (< 1.4 m) -> stop + hardware interlock disables auger & Ejecta
        if nearest_d is not None and nearest_d < self.pedestrian_stop_distance_m:
            elapsed = max(0.0, float(wait_elapsed_s))
            if elapsed >= self.wait_limit_s and in_zone_count < self.crowd_defer_count:
                return {
                    "action": "reroute",
                    "reason": (
                        f"Пешеход на дистанции {nearest_d:.2f} м (<{self.pedestrian_stop_distance_m:.1f} м) "
                        f"сохраняется {elapsed:.1f} с — безопасный A* объезд с отключённым шнеком"
                    ),
                    "allow_motion": True,
                    "allow_attachment": False,
                    "max_speed_mps": self.social_slow_speed_mps,
                    "safe_chute_angle_deg": safe_chute,
                    "chute_safety_override": True,
                    "nearest_pedestrian_m": nearest_d,
                    "crowd_in_zone": in_zone_count,
                    "zone_deferred": False,
                }
            return {
                "action": "stop_wait",
                "reason": (
                    f"Пешеход ближе {self.pedestrian_stop_distance_m:.1f} м ({nearest_d:.2f} м) — "
                    "немедленный стоп и аппаратное отключение шнека и выброса снега"
                ),
                "allow_motion": False,
                "allow_attachment": False,
                "max_speed_mps": 0.0,
                "safe_chute_angle_deg": safe_chute,
                "chute_safety_override": True,
                "nearest_pedestrian_m": nearest_d,
                "crowd_in_zone": in_zone_count,
                "zone_deferred": False,
            }

        # 4. Social proximity zone (1.4..4.0 m, incl. 2.5..4.0 m): slow to 0.45 m/s + auto-deflect chute away!
        if nearest_d is not None and nearest_d <= self.pedestrian_slow_distance_m:
            return {
                "action": "slow_deflect",
                "reason": (
                    f"Пешеход в социальной зоне ({nearest_d:.2f} м <= {self.pedestrian_slow_distance_m:.1f} м): "
                    f"снижение скорости до {self.social_slow_speed_mps:.2f} м/с и автоотворот жёлоба ({safe_chute:+.0f}°)"
                ),
                "allow_motion": True,
                "allow_attachment": True,
                "max_speed_mps": self.social_slow_speed_mps,
                "safe_chute_angle_deg": safe_chute,
                "chute_safety_override": True,
                "nearest_pedestrian_m": nearest_d,
                "crowd_in_zone": in_zone_count,
                "zone_deferred": False,
            }

        # 5. Standard non-pedestrian obstacle / clear path fallback
        base = self.evaluate(obstacle_distance_m, wait_elapsed_s, sensor_occlusion_pct, estop_active=False)
        base.update({
            "max_speed_mps": None if base["allow_motion"] else 0.0,
            "safe_chute_angle_deg": safe_chute,
            "chute_safety_override": chute_override,
            "nearest_pedestrian_m": nearest_d,
            "crowd_in_zone": in_zone_count,
            "zone_deferred": False,
        })
        return base
