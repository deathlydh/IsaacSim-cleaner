"""Mission Blackbox Recorder (NDJSON / .jsonl) for CleanBot S1.

Records ~5 Hz telemetry snapshots and immediate safety transition events
(`estop`, `watchdog`, `chute_safety_override`, `deep_snow_wall`, `crowd`) into
UTF-8 (without BOM) newline-delimited JSON files `<blackbox_dir>/mission_<id>.jsonl`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable


SAFETY_EVENT_KINDS: tuple[str, ...] = (
    "estop",
    "watchdog",
    "chute_safety_override",
    "deep_snow_wall",
    "crowd",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class MissionBlackbox:
    """Thread-safe NDJSON flight recorder for active CleanBot S1 missions."""

    def __init__(
        self,
        blackbox_dir: str | Path = "data/blackbox",
        *,
        sample_interval_s: float = 0.2,
        active_mission_getter: Callable[[], int | None] | None = None,
    ) -> None:
        self.blackbox_dir = Path(blackbox_dir)
        self.blackbox_dir.mkdir(parents=True, exist_ok=True)
        self.sample_interval_s = max(0.02, float(sample_interval_s))
        self._active_mission_getter = active_mission_getter

        self._lock = threading.RLock()
        self._last_telemetry_mono: dict[int, float] = {}
        self._frame_counts: dict[int, int] = {}
        self._safety_states: dict[int, dict[str, bool]] = {}

    def set_active_mission_getter(self, getter: Callable[[], int | None] | None) -> None:
        with self._lock:
            self._active_mission_getter = getter

    def get_file_path(self, mission_id: int) -> Path:
        return self.blackbox_dir / f"mission_{int(mission_id)}.jsonl"

    def _ensure_safety_state_unlocked(self, mission_id: int) -> dict[str, bool]:
        mid = int(mission_id)
        st = self._safety_states.get(mid)
        if st is None:
            st = {kind: False for kind in SAFETY_EVENT_KINDS}
            self._safety_states[mid] = st
        return st

    def _append_record_unlocked(self, mission_id: int, record: dict[str, Any]) -> None:
        mid = int(mission_id)
        path = self.get_file_path(mid)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
        if mid not in self._frame_counts:
            self._frame_counts[mid] = self._count_lines_on_disk(path)
        else:
            self._frame_counts[mid] += 1

    @staticmethod
    def _count_lines_on_disk(path: Path) -> int:
        if not path.is_file():
            return 0
        count = 0
        try:
            with path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    if raw.strip():
                        count += 1
        except OSError:
            return 0
        return count

    def get_frame_count(self, mission_id: int | None) -> int:
        if mission_id is None:
            return 0
        mid = int(mission_id)
        with self._lock:
            if mid in self._frame_counts:
                return int(self._frame_counts[mid])
            path = self.get_file_path(mid)
            if not path.is_file():
                return 0
            cnt = self._count_lines_on_disk(path)
            self._frame_counts[mid] = cnt
            return cnt

    def record_safety_event(
        self,
        mission_id: int,
        event_kind: str,
        *,
        severity: str = "warning",
        message: str = "",
        details: dict[str, Any] | None = None,
        ts: str | None = None,
    ) -> dict[str, Any]:
        """Write an immediate safety_event frame to mission_<id>.jsonl."""
        kind = str(event_kind).strip().lower()
        if kind not in SAFETY_EVENT_KINDS:
            raise ValueError(f"Unsupported safety event_kind {event_kind!r}. Valid: {SAFETY_EVENT_KINDS}")
        mid = int(mission_id)
        record: dict[str, Any] = {
            "type": "safety_event",
            "event_kind": kind,
            "ts": ts or _utc_now_iso(),
            "mission_id": mid,
            "severity": str(severity or "warning"),
            "message": str(message or ""),
            "details": dict(details or {}),
        }
        with self._lock:
            self._append_record_unlocked(mid, record)
        return record

    def inspect_telemetry_safety(
        self,
        mission_id: int,
        telemetry_payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Detect rising-edge safety transitions in a telemetry snapshot and record them immediately."""
        mid = int(mission_id)
        robot = telemetry_payload.get("robot") if isinstance(telemetry_payload.get("robot"), dict) else {}
        ts = str(telemetry_payload.get("ts") or _utc_now_iso())

        estop_now = bool(robot.get("estop_active", False))
        watchdog_tripped_now = not bool(robot.get("watchdog_ok", True))
        chute_ovr_now = bool(robot.get("chute_safety_override", False))
        deep_wall_now = str(robot.get("deep_snow_mode", "normal")) == "deep_snow_wall"
        crowd_count_now = int(robot.get("crowd_count", 0) or 0)
        crowd_now = crowd_count_now > 0

        checks: tuple[tuple[str, bool, str, str, dict[str, Any]], ...] = (
            (
                "estop",
                estop_now,
                "critical",
                "Активирован аварийный E-STOP: база и навесной модуль остановлены",
                {"estop_active": True, "pose": robot.get("pose")},
            ),
            (
                "watchdog",
                watchdog_tripped_now,
                "critical",
                f"Сработал аппаратный Watchdog 0.5 с ({float(robot.get('watchdog_age_ms', 0.0)):.0f} мс)",
                {
                    "watchdog_ok": False,
                    "watchdog_age_ms": round(float(robot.get("watchdog_age_ms", 0.0)), 1),
                    "pose": robot.get("pose"),
                },
            ),
            (
                "chute_safety_override",
                chute_ovr_now,
                "warning",
                "Сработала защита выброса желоба: отворот от пешеходов",
                {
                    "chute_safety_override": True,
                    "chute_angle_deg": float(robot.get("chute_angle_deg", 0.0)),
                    "crowd_count": crowd_count_now,
                },
            ),
            (
                "deep_snow_wall",
                deep_wall_now,
                "critical",
                "Обнаружен снежный завал > 0.8 м (deep_snow_wall) — требуется эскалация",
                {
                    "deep_snow_mode": "deep_snow_wall",
                    "auger_load_pct": round(float(robot.get("auger_load_pct", 0.0)), 1),
                    "hazards_count": len(robot.get("deep_snow_hazards") or []),
                },
            ),
            (
                "crowd",
                crowd_now,
                "warning",
                f"Обнаружена толпа пешеходов ({crowd_count_now} чел.) — активирован социальный режим",
                {
                    "crowd_count": crowd_count_now,
                    "pose": robot.get("pose"),
                },
            ),
        )

        emitted: list[dict[str, Any]] = []
        with self._lock:
            state = self._ensure_safety_state_unlocked(mid)
            for kind, active_now, severity, message, details in checks:
                prev = state[kind]
                state[kind] = active_now
                if active_now and not prev:
                    rec = {
                        "type": "safety_event",
                        "event_kind": kind,
                        "ts": ts,
                        "mission_id": mid,
                        "severity": severity,
                        "message": message,
                        "details": details,
                    }
                    self._append_record_unlocked(mid, rec)
                    emitted.append(rec)
        return emitted

    def record_telemetry(
        self,
        mission_id: int,
        telemetry_payload: dict[str, Any],
        *,
        force: bool = False,
        now_monotonic: float | None = None,
    ) -> dict[str, Any] | None:
        """Record a ~5 Hz telemetry snapshot (plus immediate safety transitions) for an active mission."""
        mid = int(mission_id)
        # Always inspect for immediate safety edge transitions even between 5 Hz telemetry frames
        self.inspect_telemetry_safety(mid, telemetry_payload)

        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            last_t = self._last_telemetry_mono.get(mid)
            if not force and last_t is not None and (now - last_t) < self.sample_interval_s:
                return None

            robot = telemetry_payload.get("robot") if isinstance(telemetry_payload.get("robot"), dict) else {}
            resources = telemetry_payload.get("resources") if isinstance(telemetry_payload.get("resources"), dict) else {}
            coverage = telemetry_payload.get("coverage") if isinstance(telemetry_payload.get("coverage"), dict) else {}

            pose_raw = robot.get("pose") if isinstance(robot.get("pose"), dict) else {}
            pose = {
                "x": round(float(pose_raw.get("x", 0.0)), 4),
                "y": round(float(pose_raw.get("y", 0.0)), 4),
                "yaw_deg": round(float(pose_raw.get("yaw_deg", 0.0)), 2),
            }
            modules = dict(robot.get("modules") or {}) if isinstance(robot.get("modules"), dict) else {}

            frame: dict[str, Any] = {
                "type": "telemetry",
                "ts": str(telemetry_payload.get("ts") or _utc_now_iso()),
                "mission_id": mid,
                "pose": pose,
                "vx": round(float(robot.get("vx", 0.0)), 4),
                "wz": round(float(robot.get("wz", 0.0)), 4),
                "cleaning_mode": str(robot.get("cleaning_mode", "idle")),
                "auger_load_pct": round(float(robot.get("auger_load_pct", 0.0)), 1),
                "wheel_slip_pct": round(float(robot.get("wheel_slip_pct", 0.0)), 1),
                "watchdog_ok": bool(robot.get("watchdog_ok", True)),
                "watchdog_age_ms": round(float(robot.get("watchdog_age_ms", 0.0)), 1),
                "active_camera": str(robot.get("active_camera", "front")),
                "deep_snow_mode": str(robot.get("deep_snow_mode", "normal")),
                "crowd_count": int(robot.get("crowd_count", 0) or 0),
                "chute_safety_override": bool(robot.get("chute_safety_override", False)),
                "estop_active": bool(robot.get("estop_active", False)),
                "battery_pct": round(float(resources.get("battery_pct", 100.0)), 2),
                "coverage_pct": round(float(coverage.get("coverage_pct", 0.0)), 2),
                "modules": modules,
            }
            self._append_record_unlocked(mid, frame)
            self._last_telemetry_mono[mid] = now
            return frame

    def on_system_event(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """DataService event listener hook capturing DB-level safety events without duplicating."""
        if not isinstance(event, dict):
            return None
        code = str(event.get("code") or "").strip().upper()
        if not code:
            return None

        raw_mid = event.get("mission_id")
        if raw_mid is None:
            getter = self._active_mission_getter
            if callable(getter):
                try:
                    raw_mid = getter()
                except Exception:
                    raw_mid = None
        if raw_mid is None:
            return None
        mid = int(raw_mid)

        # Reset latches on clear events so subsequent occurrences are recorded
        if code == "ESTOP_CLEARED":
            with self._lock:
                self._ensure_safety_state_unlocked(mid)["estop"] = False
            return None
        if code == "ISAAC_CROWD_CLEARED":
            with self._lock:
                self._ensure_safety_state_unlocked(mid)["crowd"] = False
            return None
        if code == "ISAAC_DEEP_SNOW_CLEARED":
            with self._lock:
                self._ensure_safety_state_unlocked(mid)["deep_snow_wall"] = False
            return None

        event_map: dict[str, tuple[str, str]] = {
            "OPERATOR_ESTOP": ("estop", "critical"),
            "WATCHDOG_TRIPPED": ("watchdog", "critical"),
            "WATCHDOG_STOP": ("watchdog", "critical"),
            "CHUTE_SAFETY_OVERRIDE": ("chute_safety_override", "warning"),
            "CHUTE_DIVERTED": ("chute_safety_override", "warning"),
            "DEEP_SNOW_WALL": ("deep_snow_wall", "critical"),
            "DEEP_SNOW_WALL_ESCALATED": ("deep_snow_wall", "critical"),
            "ISAAC_CROWD_SPAWNED": ("crowd", "warning"),
            "CROWD_DETECTED": ("crowd", "warning"),
            "ZONE_DEFERRED_CROWD": ("crowd", "warning"),
        }
        mapped = event_map.get(code)
        if mapped is None:
            return None

        kind, default_sev = mapped
        with self._lock:
            state = self._ensure_safety_state_unlocked(mid)
            if state[kind]:
                return None
            state[kind] = True
            rec = {
                "type": "safety_event",
                "event_kind": kind,
                "ts": str(event.get("created_at") or _utc_now_iso()),
                "mission_id": mid,
                "severity": str(event.get("severity") or default_sev),
                "message": str(event.get("message") or code),
                "details": {
                    "code": code,
                    "actor": event.get("actor"),
                    "zone_id": event.get("zone_id"),
                    **(event.get("payload") if isinstance(event.get("payload"), dict) else {}),
                },
            }
            self._append_record_unlocked(mid, rec)
            return rec

    def get_summary(self, mission_id: int, recent_limit: int = 25) -> dict[str, Any]:
        """Return exact Stage 6 JSON summary for GET /api/v1/missions/{mission_id}/blackbox."""
        mid = int(mission_id)
        path = self.get_file_path(mid)
        limit = max(0, int(recent_limit))
        safety_counts: dict[str, int] = {k: 0 for k in SAFETY_EVENT_KINDS}

        if not path.is_file():
            return {
                "ok": True,
                "mission_id": mid,
                "file_name": path.name,
                "exists": False,
                "total_frames": 0,
                "telemetry_frames": 0,
                "safety_events_count": 0,
                "safety_event_counts": safety_counts,
                "size_bytes": 0,
                "download_url": f"/api/v1/missions/{mid}/blackbox.jsonl",
                "recent_frames": [],
            }

        total_frames = 0
        telemetry_frames = 0
        safety_events_count = 0
        parsed_frames: list[dict[str, Any]] = []

        with self._lock:
            size_bytes = int(path.stat().st_size)
            with path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    total_frames += 1
                    rec_type = obj.get("type")
                    if rec_type == "telemetry":
                        telemetry_frames += 1
                    elif rec_type == "safety_event":
                        safety_events_count += 1
                        ek = str(obj.get("event_kind") or "")
                        if ek in safety_counts:
                            safety_counts[ek] += 1
                    parsed_frames.append(obj)
            self._frame_counts[mid] = total_frames

        recent = parsed_frames[-limit:] if limit > 0 else []
        return {
            "ok": True,
            "mission_id": mid,
            "file_name": path.name,
            "exists": True,
            "total_frames": total_frames,
            "telemetry_frames": telemetry_frames,
            "safety_events_count": safety_events_count,
            "safety_event_counts": safety_counts,
            "size_bytes": size_bytes,
            "download_url": f"/api/v1/missions/{mid}/blackbox.jsonl",
            "recent_frames": recent,
        }
