"""Single DataService layer backed by SQLite 3 (WAL mode) + file media storage.

Implements ALL 9 tables from docs/contracts/API_DB_AND_FSM_CONTRACT.md:
users, sites, zones, missions, coverage_cells, incidents, service_cycles, events, system_settings.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable
import uuid

from backend.models import (
    ACTION_TAKEN_RU,
    DEFAULT_SYSTEM_SETTINGS,
    INCIDENT_KIND_RU,
    OPERATOR_STATUS_RU,
    SERVICE_REASON_RU,
)
from mission.fsm import get_state_label_ru


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class DatabaseWriteError(RuntimeError):
    """Raised on real or simulated SQLite write failures for Outbox resilience."""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('operator', 'admin')),
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sites (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    environment TEXT NOT NULL,
    attachment_type TEXT NOT NULL,
    width_m REAL NOT NULL,
    height_m REAL NOT NULL,
    dock_x REAL NOT NULL,
    dock_y REAL NOT NULL,
    dock_yaw_deg REAL NOT NULL DEFAULT 0.0,
    uses_hopper INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS zones (
    id TEXT PRIMARY KEY,
    site_id TEXT NOT NULL REFERENCES sites(id),
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    default_mode TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 1,
    area_m2 REAL NOT NULL DEFAULT 0.0,
    polygon_json TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    order_index INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS missions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    site_id TEXT NOT NULL REFERENCES sites(id),
    attachment_type TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    adapter_mode TEXT NOT NULL DEFAULT 'mock',
    scenario_name TEXT NOT NULL DEFAULT 'custom',
    seed INTEGER NOT NULL DEFAULT 42,
    cleaning_mode TEXT NOT NULL DEFAULT 'snow_blower',
    started_by TEXT NOT NULL DEFAULT 'operator',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    total_cells INTEGER NOT NULL DEFAULT 0,
    cleaned_cells INTEGER NOT NULL DEFAULT 0,
    skipped_cells INTEGER NOT NULL DEFAULT 0,
    cleaned_area_m2 REAL NOT NULL DEFAULT 0.0,
    coverage_pct REAL NOT NULL DEFAULT 0.0,
    snow_cleared_m3 REAL NOT NULL DEFAULT 0.0,
    collected_items INTEGER NOT NULL DEFAULT 0,
    collected_kg REAL NOT NULL DEFAULT 0.0,
    service_cycles INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS coverage_cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id INTEGER NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    zone_id TEXT NOT NULL,
    cell_index INTEGER NOT NULL,
    gx INTEGER NOT NULL,
    gy INTEGER NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    passes INTEGER NOT NULL DEFAULT 0,
    cleaned_at TEXT
);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_event_id TEXT NOT NULL UNIQUE,
    mission_id INTEGER NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    site_id TEXT NOT NULL,
    zone_id TEXT,
    target_id TEXT,
    kind TEXT NOT NULL,
    action_taken TEXT NOT NULL,
    x REAL NOT NULL DEFAULT 0.0,
    y REAL NOT NULL DEFAULT 0.0,
    confidence REAL NOT NULL DEFAULT 0.0,
    before_score REAL NOT NULL DEFAULT 0.0,
    after_score REAL NOT NULL DEFAULT 0.0,
    before_image_url TEXT,
    after_image_url TEXT,
    annotated_image_url TEXT,
    operator_status TEXT NOT NULL DEFAULT 'pending',
    operator_note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS service_cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id INTEGER NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    trigger_reason TEXT NOT NULL,
    battery_before REAL NOT NULL DEFAULT 0.0,
    battery_after REAL NOT NULL DEFAULT 0.0,
    hopper_before REAL NOT NULL DEFAULT 0.0,
    hopper_after REAL NOT NULL DEFAULT 0.0,
    occlusion_before REAL NOT NULL DEFAULT 0.0,
    occlusion_after REAL NOT NULL DEFAULT 0.0,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_event_id TEXT NOT NULL UNIQUE,
    mission_id INTEGER,
    zone_id TEXT,
    category TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    code TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    actor TEXT NOT NULL DEFAULT 'system',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_zones_site ON zones(site_id, order_index);
CREATE INDEX IF NOT EXISTS idx_cells_mission ON coverage_cells(mission_id, cell_index);
CREATE INDEX IF NOT EXISTS idx_incidents_mission ON incidents(mission_id, created_at);
CREATE INDEX IF NOT EXISTS idx_service_mission ON service_cycles(mission_id, started_at);
CREATE INDEX IF NOT EXISTS idx_events_mission ON events(mission_id, id);
"""


class DataService:
    """Thread-safe SQLite 3 WAL persistence layer for CleanBot S1."""

    def __init__(
        self,
        db_path: str | Path = "data/cleaner.db",
        media_dir: str | Path = "data/media",
    ) -> None:
        self.db_path = Path(db_path)
        self.media_dir = Path(media_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._simulate_write_error = False
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def get_journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def list_tables(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [str(r["name"]) for r in rows]

    def set_write_failure_simulation(self, enabled: bool) -> None:
        with self._lock:
            self._simulate_write_error = bool(enabled)

    def _guard_write(self) -> None:
        if self._simulate_write_error:
            raise DatabaseWriteError("Simulated SQLite write failure active")

    def add_event_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if fn not in self._event_listeners:
                self._event_listeners.append(fn)

    def _notify_listeners(self, event: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._event_listeners)
        for fn in listeners:
            try:
                fn(event)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------
    def upsert_user(self, username: str, display_name: str, role: str = "operator", is_active: bool = False) -> dict[str, Any]:
        with self._lock:
            self._guard_write()
            existing = self._conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if existing is None:
                self._conn.execute(
                    "INSERT INTO users (username, display_name, role, is_active, created_at) VALUES (?, ?, ?, ?, ?)",
                    (username, display_name, role, 1 if is_active else 0, utc_now_iso()),
                )
                self._conn.commit()
                row = self._conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            else:
                row = existing
            return self._row_user(row)

    def get_active_user(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                row = self._conn.execute("SELECT * FROM users ORDER BY id ASC LIMIT 1").fetchone()
            if row is None:
                return {"id": 0, "username": "operator", "display_name": "Диспетчер", "role": "operator", "is_active": True}
            return self._row_user(row)

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
            return [self._row_user(r) for r in rows]

    @staticmethod
    def _row_user(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "role": str(row["role"]),
            "is_active": bool(row["is_active"]),
            "created_at": str(row["created_at"]),
        }

    # ------------------------------------------------------------------
    # Sites & Zones
    # ------------------------------------------------------------------
    def upsert_site(self, site: dict[str, Any], *, is_active: bool | None = None) -> dict[str, Any]:
        with self._lock:
            self._guard_write()
            sid = str(site["id"])
            existing = self._conn.execute("SELECT * FROM sites WHERE id = ?", (sid,)).fetchone()
            active_flag = (1 if is_active else 0) if is_active is not None else (int(existing["is_active"]) if existing else 0)
            self._conn.execute(
                """
                INSERT INTO sites (id, name, environment, attachment_type, width_m, height_m, dock_x, dock_y, dock_yaw_deg, uses_hopper, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    environment=excluded.environment,
                    attachment_type=excluded.attachment_type,
                    width_m=excluded.width_m,
                    height_m=excluded.height_m,
                    dock_x=excluded.dock_x,
                    dock_y=excluded.dock_y,
                    dock_yaw_deg=excluded.dock_yaw_deg,
                    uses_hopper=excluded.uses_hopper,
                    is_active=excluded.is_active
                """,
                (
                    sid,
                    str(site["name"]),
                    str(site["environment"]),
                    str(site["attachment_type"]),
                    float(site["width_m"]),
                    float(site["height_m"]),
                    float(site["dock_x"]),
                    float(site["dock_y"]),
                    float(site.get("dock_yaw_deg", 0.0)),
                    1 if site.get("uses_hopper") else 0,
                    active_flag,
                ),
            )
            self._conn.commit()
            return self.get_site(sid)  # type: ignore[return-value]

    def get_site(self, site_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sites WHERE id = ?", (site_id,)).fetchone()
            return self._row_site(row) if row else None

    def get_active_site(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sites WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                row = self._conn.execute("SELECT * FROM sites WHERE id = 'street_plaza' LIMIT 1").fetchone()
            if row is None:
                row = self._conn.execute("SELECT * FROM sites LIMIT 1").fetchone()
            return self._row_site(row) if row else None

    def set_active_site(self, site_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._guard_write()
            exists = self._conn.execute("SELECT id FROM sites WHERE id = ?", (site_id,)).fetchone()
            if exists is None:
                return None
            self._conn.execute("UPDATE sites SET is_active = 0")
            self._conn.execute("UPDATE sites SET is_active = 1 WHERE id = ?", (site_id,))
            self._conn.commit()
            return self.get_site(site_id)

    def list_sites(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sites ORDER BY is_active DESC, id ASC").fetchall()
            return [self._row_site(r) for r in rows]

    @staticmethod
    def _row_site(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "site_id": str(row["id"]),
            "name": str(row["name"]),
            "environment": str(row["environment"]),
            "attachment_type": str(row["attachment_type"]),
            "width_m": float(row["width_m"]),
            "height_m": float(row["height_m"]),
            "dock_x": float(row["dock_x"]),
            "dock_y": float(row["dock_y"]),
            "dock_yaw_deg": float(row["dock_yaw_deg"]),
            "uses_hopper": bool(row["uses_hopper"]),
            "is_active": bool(row["is_active"]),
        }

    def upsert_zone(self, zone: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._guard_write()
            poly_json = (
                zone["polygon_json"]
                if isinstance(zone.get("polygon_json"), str)
                else json.dumps(zone.get("polygon", []), ensure_ascii=False)
            )
            self._conn.execute(
                """
                INSERT INTO zones (id, site_id, code, name, default_mode, priority, area_m2, polygon_json, enabled, order_index)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    site_id=excluded.site_id,
                    code=excluded.code,
                    name=excluded.name,
                    default_mode=excluded.default_mode,
                    priority=excluded.priority,
                    area_m2=excluded.area_m2,
                    polygon_json=excluded.polygon_json,
                    enabled=excluded.enabled,
                    order_index=excluded.order_index
                """,
                (
                    str(zone["id"]),
                    str(zone["site_id"]),
                    str(zone.get("code", zone["id"])),
                    str(zone["name"]),
                    str(zone.get("default_mode", "snow_blower")),
                    int(zone.get("priority", 1)),
                    float(zone.get("area_m2", 0.0)),
                    poly_json,
                    1 if zone.get("enabled", True) else 0,
                    int(zone.get("order_index", 0)),
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM zones WHERE id = ?", (str(zone["id"]),)).fetchone()
            return self._row_zone(row)

    def list_zones(self, site_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if site_id:
                rows = self._conn.execute(
                    "SELECT * FROM zones WHERE site_id = ? ORDER BY order_index ASC, priority ASC, id ASC",
                    (site_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM zones ORDER BY site_id ASC, order_index ASC, priority ASC, id ASC"
                ).fetchall()
            return [self._row_zone(r) for r in rows]

    def update_zones_config(self, updates: list[dict[str, Any]], site_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self._guard_write()
            for item in updates:
                zid = str(item["id"])
                self._conn.execute(
                    """
                    UPDATE zones
                    SET enabled = ?, priority = ?, default_mode = ?, order_index = ?
                    WHERE id = ?
                    """,
                    (
                        1 if item.get("enabled", True) else 0,
                        int(item.get("priority", 1)),
                        str(item.get("default_mode", "snow_blower")),
                        int(item.get("order_index", 0)),
                        zid,
                    ),
                )
            self._conn.commit()
            return self.list_zones(site_id=site_id)

    @staticmethod
    def _row_zone(row: sqlite3.Row) -> dict[str, Any]:
        poly = json.loads(row["polygon_json"] or "[]")
        rect_m: list[float] = []
        if isinstance(poly, list) and len(poly) == 4 and isinstance(poly[0], list):
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            rect_m = [min(xs), min(ys), max(xs), max(ys)]
        return {
            "id": str(row["id"]),
            "site_id": str(row["site_id"]),
            "code": str(row["code"]),
            "name": str(row["name"]),
            "default_mode": str(row["default_mode"]),
            "priority": int(row["priority"]),
            "area_m2": round(float(row["area_m2"]), 2),
            "polygon": poly,
            "rect_m": rect_m,
            "enabled": bool(row["enabled"]),
            "order_index": int(row["order_index"]),
        }

    # ------------------------------------------------------------------
    # Missions
    # ------------------------------------------------------------------
    def create_mission(
        self,
        *,
        site_id: str,
        attachment_type: str,
        name: str,
        status: str = "created",
        adapter_mode: str = "mock",
        scenario_name: str = "custom",
        seed: int = 42,
        cleaning_mode: str = "snow_blower",
        started_by: str = "operator",
        created_at: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._guard_write()
            cur = self._conn.execute(
                """
                INSERT INTO missions (
                    site_id, attachment_type, name, status, adapter_mode, scenario_name,
                    seed, cleaning_mode, started_by, created_at, started_at, finished_at, summary_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    site_id,
                    attachment_type,
                    name,
                    status,
                    adapter_mode,
                    scenario_name,
                    int(seed),
                    cleaning_mode,
                    started_by,
                    created_at or utc_now_iso(),
                    started_at,
                    finished_at,
                    json.dumps(summary or {}, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            return self.get_mission(int(cur.lastrowid))  # type: ignore[return-value]

    def get_mission(self, mission_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM missions WHERE id = ?", (int(mission_id),)).fetchone()
            return self._row_mission(row) if row else None

    def list_missions(self, site_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if site_id:
                rows = self._conn.execute(
                    "SELECT * FROM missions WHERE site_id = ? ORDER BY id DESC LIMIT ?",
                    (site_id, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM missions ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [self._row_mission(r) for r in rows]

    def update_mission(self, mission_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "adapter_mode",
            "cleaning_mode",
            "started_at",
            "finished_at",
            "total_cells",
            "cleaned_cells",
            "skipped_cells",
            "cleaned_area_m2",
            "coverage_pct",
            "snow_cleared_m3",
            "collected_items",
            "collected_kg",
            "service_cycles",
            "summary_json",
        }
        updates: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "summary":
                updates["summary_json"] = json.dumps(v or {}, ensure_ascii=False)
            elif k in allowed:
                updates[k] = v
        if not updates:
            return self.get_mission(mission_id)
        with self._lock:
            self._guard_write()
            cols = ", ".join(f"{k} = ?" for k in updates)
            vals = list(updates.values()) + [int(mission_id)]
            self._conn.execute(f"UPDATE missions SET {cols} WHERE id = ?", vals)
            self._conn.commit()
            return self.get_mission(mission_id)

    @staticmethod
    def _row_mission(row: sqlite3.Row) -> dict[str, Any]:
        status = str(row["status"])
        try:
            summary = json.loads(row["summary_json"] or "{}")
        except Exception:
            summary = {}
        return {
            "id": int(row["id"]),
            "site_id": str(row["site_id"]),
            "attachment_type": str(row["attachment_type"]),
            "name": str(row["name"]),
            "status": status,
            "status_ru": get_state_label_ru(status),
            "adapter_mode": str(row["adapter_mode"]),
            "scenario_name": str(row["scenario_name"]),
            "seed": int(row["seed"]),
            "cleaning_mode": str(row["cleaning_mode"]),
            "started_by": str(row["started_by"]),
            "created_at": str(row["created_at"]),
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "total_cells": int(row["total_cells"]),
            "cleaned_cells": int(row["cleaned_cells"]),
            "skipped_cells": int(row["skipped_cells"]),
            "cleaned_area_m2": round(float(row["cleaned_area_m2"]), 2),
            "coverage_pct": round(float(row["coverage_pct"]), 2),
            "snow_cleared_m3": round(float(row["snow_cleared_m3"]), 3),
            "collected_items": int(row["collected_items"]),
            "collected_kg": round(float(row["collected_kg"]), 2),
            "service_cycles": int(row["service_cycles"]),
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Coverage Cells
    # ------------------------------------------------------------------
    def replace_coverage_cells(self, mission_id: int, cells: list[dict[str, Any]]) -> None:
        with self._lock:
            self._guard_write()
            self._conn.execute("DELETE FROM coverage_cells WHERE mission_id = ?", (int(mission_id),))
            self._conn.executemany(
                """
                INSERT INTO coverage_cells (mission_id, zone_id, cell_index, gx, gy, x, y, status, passes, cleaned_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        int(mission_id),
                        str(c["zone_id"]),
                        int(c["cell_index"]),
                        int(c["gx"]),
                        int(c["gy"]),
                        float(c["x"]),
                        float(c["y"]),
                        str(c.get("status", "pending")),
                        int(c.get("passes", 0)),
                        c.get("cleaned_at"),
                    )
                    for c in cells
                ],
            )
            self._conn.commit()

    def update_coverage_cell(self, mission_id: int, cell_index: int, status: str, passes: int = 1) -> None:
        with self._lock:
            self._guard_write()
            cleaned_at = utc_now_iso() if status in ("cleaned", "spot_turbo") else None
            self._conn.execute(
                """
                UPDATE coverage_cells
                SET status = ?, passes = ?, cleaned_at = COALESCE(?, cleaned_at)
                WHERE mission_id = ? AND cell_index = ?
                """,
                (status, int(passes), cleaned_at, int(mission_id), int(cell_index)),
            )
            self._conn.commit()

    def list_coverage_cells(self, mission_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM coverage_cells WHERE mission_id = ? ORDER BY cell_index ASC",
                (int(mission_id),),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "mission_id": int(r["mission_id"]),
                    "zone_id": str(r["zone_id"]),
                    "cell_index": int(r["cell_index"]),
                    "gx": int(r["gx"]),
                    "gy": int(r["gy"]),
                    "x": float(r["x"]),
                    "y": float(r["y"]),
                    "status": str(r["status"]),
                    "passes": int(r["passes"]),
                    "cleaned_at": r["cleaned_at"],
                }
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Incidents (idempotent by client_event_id)
    # ------------------------------------------------------------------
    def record_incident(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("client_event_id") or f"inc-{uuid.uuid4().hex}")
        with self._lock:
            self._guard_write()
            existing = self._conn.execute("SELECT * FROM incidents WHERE client_event_id = ?", (cid,)).fetchone()
            if existing is not None:
                return self._row_incident(existing)
            cur = self._conn.execute(
                """
                INSERT INTO incidents (
                    client_event_id, mission_id, site_id, zone_id, target_id,
                    kind, action_taken, x, y, confidence, before_score, after_score,
                    before_image_url, after_image_url, annotated_image_url,
                    operator_status, operator_note, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    int(payload["mission_id"]),
                    str(payload["site_id"]),
                    payload.get("zone_id"),
                    payload.get("target_id"),
                    str(payload["kind"]),
                    str(payload.get("action_taken", "alerted")),
                    float(payload.get("x", 0.0)),
                    float(payload.get("y", 0.0)),
                    float(payload.get("confidence", 0.85)),
                    float(payload.get("before_score", 0.0)),
                    float(payload.get("after_score", 0.0)),
                    payload.get("before_image_url"),
                    payload.get("after_image_url"),
                    payload.get("annotated_image_url"),
                    str(payload.get("operator_status", "pending")),
                    payload.get("operator_note"),
                    str(payload.get("created_at") or utc_now_iso()),
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM incidents WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_incident(row)

    def list_incidents(
        self,
        *,
        mission_id: int | None = None,
        site_id: str | None = None,
        kind: str | None = None,
        operator_status: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if mission_id is not None:
            clauses.append("mission_id = ?")
            args.append(int(mission_id))
        if site_id:
            clauses.append("site_id = ?")
            args.append(site_id)
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if operator_status:
            clauses.append("operator_status = ?")
            args.append(operator_status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM incidents {where} ORDER BY id DESC LIMIT ?",
                args,
            ).fetchall()
            return [self._row_incident(r) for r in rows]

    def review_incident(
        self,
        incident_id: int,
        *,
        operator_status: str,
        operator_note: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            self._guard_write()
            existing = self._conn.execute("SELECT * FROM incidents WHERE id = ?", (int(incident_id),)).fetchone()
            if existing is None:
                return None
            self._conn.execute(
                "UPDATE incidents SET operator_status = ?, operator_note = ? WHERE id = ?",
                (operator_status, operator_note, int(incident_id)),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM incidents WHERE id = ?", (int(incident_id),)).fetchone()
            return self._row_incident(row)

    @staticmethod
    def _row_incident(row: sqlite3.Row) -> dict[str, Any]:
        kind = str(row["kind"])
        act = str(row["action_taken"])
        op_st = str(row["operator_status"])
        return {
            "id": int(row["id"]),
            "client_event_id": str(row["client_event_id"]),
            "mission_id": int(row["mission_id"]),
            "site_id": str(row["site_id"]),
            "zone_id": row["zone_id"],
            "target_id": row["target_id"],
            "kind": kind,
            "kind_ru": INCIDENT_KIND_RU.get(kind, kind),
            "action_taken": act,
            "action_taken_ru": ACTION_TAKEN_RU.get(act, act),
            "x": round(float(row["x"]), 3),
            "y": round(float(row["y"]), 3),
            "confidence": round(float(row["confidence"]), 3),
            "before_score": round(float(row["before_score"]), 2),
            "after_score": round(float(row["after_score"]), 2),
            "before_image_url": row["before_image_url"],
            "after_image_url": row["after_image_url"],
            "annotated_image_url": row["annotated_image_url"],
            "operator_status": op_st,
            "operator_status_ru": OPERATOR_STATUS_RU.get(op_st, op_st),
            "operator_note": row["operator_note"],
            "created_at": str(row["created_at"]),
        }

    # ------------------------------------------------------------------
    # Service Cycles
    # ------------------------------------------------------------------
    def record_service_cycle(
        self,
        *,
        mission_id: int,
        trigger_reason: str,
        battery_before: float,
        battery_after: float,
        hopper_before: float = 0.0,
        hopper_after: float = 0.0,
        occlusion_before: float = 0.0,
        occlusion_after: float = 0.0,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._guard_write()
            now = utc_now_iso()
            cur = self._conn.execute(
                """
                INSERT INTO service_cycles (
                    mission_id, trigger_reason, battery_before, battery_after,
                    hopper_before, hopper_after, occlusion_before, occlusion_after,
                    started_at, finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(mission_id),
                    trigger_reason,
                    round(float(battery_before), 2),
                    round(float(battery_after), 2),
                    round(float(hopper_before), 2),
                    round(float(hopper_after), 2),
                    round(float(occlusion_before), 2),
                    round(float(occlusion_after), 2),
                    started_at or now,
                    finished_at or now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM service_cycles WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_service_cycle(row)

    def list_service_cycles(self, mission_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM service_cycles WHERE mission_id = ? ORDER BY id ASC",
                (int(mission_id),),
            ).fetchall()
            return [self._row_service_cycle(r) for r in rows]

    @staticmethod
    def _row_service_cycle(row: sqlite3.Row) -> dict[str, Any]:
        reason = str(row["trigger_reason"])
        return {
            "id": int(row["id"]),
            "mission_id": int(row["mission_id"]),
            "trigger_reason": reason,
            "trigger_reason_ru": SERVICE_REASON_RU.get(reason, reason),
            "battery_before": float(row["battery_before"]),
            "battery_after": float(row["battery_after"]),
            "hopper_before": float(row["hopper_before"]),
            "hopper_after": float(row["hopper_after"]),
            "occlusion_before": float(row["occlusion_before"]),
            "occlusion_after": float(row["occlusion_after"]),
            "started_at": str(row["started_at"]),
            "finished_at": row["finished_at"],
        }

    # ------------------------------------------------------------------
    # Events (idempotent by client_event_id + live WS push)
    # ------------------------------------------------------------------
    def record_event(
        self,
        *,
        category: str,
        severity: str = "info",
        code: str = "SYSTEM_EVENT",
        message: str = "",
        mission_id: int | None = None,
        zone_id: str | None = None,
        payload: dict[str, Any] | None = None,
        actor: str = "system",
        client_event_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        cid = client_event_id or f"evt-{uuid.uuid4().hex}"
        with self._lock:
            self._guard_write()
            existing = self._conn.execute("SELECT * FROM events WHERE client_event_id = ?", (cid,)).fetchone()
            if existing is not None:
                return self._row_event(existing)
            cur = self._conn.execute(
                """
                INSERT INTO events (
                    client_event_id, mission_id, zone_id, category, severity,
                    code, message, payload_json, actor, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    int(mission_id) if mission_id is not None else None,
                    zone_id,
                    category,
                    severity,
                    code,
                    message,
                    json.dumps(payload or {}, ensure_ascii=False),
                    actor,
                    created_at or utc_now_iso(),
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM events WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            evt = self._row_event(row)
        self._notify_listeners(evt)
        return evt

    def list_events(
        self,
        *,
        mission_id: int | None = None,
        category: str | None = None,
        severity: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if mission_id is not None:
            clauses.append("mission_id = ?")
            args.append(int(mission_id))
        if category:
            clauses.append("category = ?")
            args.append(category)
        if severity:
            clauses.append("severity = ?")
            args.append(severity)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM events {where} ORDER BY id DESC LIMIT ?",
                args,
            ).fetchall()
            return [self._row_event(r) for r in rows]

    @staticmethod
    def _row_event(row: sqlite3.Row) -> dict[str, Any]:
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except Exception:
            payload = {}
        return {
            "id": int(row["id"]),
            "client_event_id": str(row["client_event_id"]),
            "mission_id": int(row["mission_id"]) if row["mission_id"] is not None else None,
            "zone_id": row["zone_id"],
            "category": str(row["category"]),
            "severity": str(row["severity"]),
            "code": str(row["code"]),
            "message": str(row["message"]),
            "payload": payload,
            "actor": str(row["actor"]),
            "created_at": str(row["created_at"]),
        }

    # ------------------------------------------------------------------
    # System Settings
    # ------------------------------------------------------------------
    def get_settings(self) -> dict[str, Any]:
        settings = dict(DEFAULT_SYSTEM_SETTINGS)
        with self._lock:
            rows = self._conn.execute("SELECT key, value_json FROM system_settings").fetchall()
            for r in rows:
                try:
                    settings[str(r["key"])] = json.loads(r["value_json"])
                except Exception:
                    settings[str(r["key"])] = r["value_json"]
        return settings

    def update_settings(self, updates: dict[str, Any], *, actor: str = "operator") -> dict[str, Any]:
        with self._lock:
            self._guard_write()
            now = utc_now_iso()
            for k, v in updates.items():
                self._conn.execute(
                    """
                    INSERT INTO system_settings (key, value_json, updated_at, updated_by)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json=excluded.value_json,
                        updated_at=excluded.updated_at,
                        updated_by=excluded.updated_by
                    """,
                    (str(k), json.dumps(v, ensure_ascii=False), now, actor),
                )
            self._conn.commit()
        return self.get_settings()
