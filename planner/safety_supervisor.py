"""Safety supervisor enforcing pedestrian stop/wait/reroute, optical de-icing, and E-STOP rules."""
from __future__ import annotations

from typing import Any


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
