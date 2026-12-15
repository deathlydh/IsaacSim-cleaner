"""Fault & scenario injection controller for CleanBot S1 testing and 1-click demos."""
from __future__ import annotations

import threading
from typing import Any


SUPPORTED_FAULTS = frozenset({
    "pedestrian_crossing",
    "wet_snow_fouling",
    "low_battery",
    "hopper_full",
    "hidden_obstacle_and_ice",
    "night_lighting",
    "estop",
    "comms_drop",
    "db_write_error",
})


class FaultController:
    """Coordinates scheduled and immediate fault injections during mission execution."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: dict[str, dict[str, Any]] = {}
        self._triggered: set[str] = set()

    def arm(self, fault_name: str, params: dict[str, Any] | None = None) -> None:
        if fault_name not in SUPPORTED_FAULTS:
            raise ValueError(f"Unsupported fault: {fault_name!r}")
        with self._lock:
            self._active[fault_name] = dict(params or {})
            self._triggered.discard(fault_name)

    def disarm(self, fault_name: str) -> None:
        with self._lock:
            self._active.pop(fault_name, None)
            self._triggered.discard(fault_name)

    def clear_all(self) -> None:
        with self._lock:
            self._active.clear()
            self._triggered.clear()

    def is_armed(self, fault_name: str) -> bool:
        with self._lock:
            return fault_name in self._active

    def get_params(self, fault_name: str) -> dict[str, Any] | None:
        with self._lock:
            if fault_name not in self._active:
                return None
            return dict(self._active[fault_name])

    def consume_at_step(self, fault_name: str, step_index: int) -> dict[str, Any] | None:
        """Consume a one-shot fault when mission reaches its configured trigger_step."""
        with self._lock:
            if fault_name not in self._active or fault_name in self._triggered:
                return None
            params = self._active[fault_name]
            trigger_step = int(params.get("trigger_step", 2))
            if step_index >= trigger_step:
                self._triggered.add(fault_name)
                return dict(params)
            return None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "armed": {k: dict(v) for k, v in self._active.items()},
                "triggered": sorted(self._triggered),
            }
