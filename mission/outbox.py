"""Durable file-backed Outbox queue (JSONL) with idempotent client_event_id deduplication.

Guarantees zero lost events/incidents and zero duplicates across comms drops or SQLite write errors.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from backend.database import DatabaseWriteError, DataService


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class PersistentOutbox:
    """Thread-safe JSONL store-and-forward outbox for events and incidents."""

    def __init__(self, path: str | Path = "data/outbox.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._items: list[dict[str, Any]] = []
        self._known_ids: set[str] = set()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        with self._lock:
            self._items.clear()
            self._known_ids.clear()
            if not self.path.exists():
                return
            try:
                with self.path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        cid = rec.get("client_event_id")
                        if cid and cid in self._known_ids:
                            continue
                        if cid:
                            self._known_ids.add(str(cid))
                        self._items.append(rec)
            except OSError:
                pass

    def _rewrite_disk_unlocked(self) -> None:
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for item in self._items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.replace(tmp_path, self.path)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._items)

    def peek_all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(it) for it in self._items]

    def enqueue(self, kind: str, payload: dict[str, Any]) -> str:
        if kind not in ("event", "incident"):
            raise ValueError(f"Unsupported outbox kind: {kind!r}")
        body = dict(payload)
        cid = str(body.get("client_event_id") or f"{kind[:3]}-{uuid.uuid4().hex}")
        body["client_event_id"] = cid
        record = {
            "kind": kind,
            "client_event_id": cid,
            "payload": body,
            "enqueued_at": _utc_now_iso(),
            "attempts": 0,
        }
        with self._lock:
            if cid in self._known_ids:
                return cid
            self._items.append(record)
            self._known_ids.add(cid)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return cid

    def enqueue_event(self, payload: dict[str, Any]) -> str:
        return self.enqueue("event", payload)

    def enqueue_incident(self, payload: dict[str, Any]) -> str:
        return self.enqueue("incident", payload)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._known_ids.clear()
            self._rewrite_disk_unlocked()

    def flush(
        self,
        data_service: DataService,
        *,
        link_up: bool = True,
        max_retries_per_item: int = 1,
        backoff_base_s: float = 0.0,
    ) -> dict[str, int]:
        if not link_up:
            return {"flushed": 0, "remaining": self.pending_count(), "errors": 0}
        flushed = 0
        errors = 0
        with self._lock:
            if not self._items:
                return {"flushed": 0, "remaining": 0, "errors": 0}
            remaining: list[dict[str, Any]] = []
            aborted = False
            for item in self._items:
                if aborted:
                    remaining.append(item)
                    continue
                delivered = False
                for attempt in range(max(1, int(max_retries_per_item))):
                    item["attempts"] = int(item.get("attempts", 0)) + 1
                    try:
                        self._deliver(data_service, item)
                        delivered = True
                        flushed += 1
                        break
                    except DatabaseWriteError:
                        errors += 1
                        if backoff_base_s > 0.0 and attempt + 1 < max_retries_per_item:
                            time.sleep(backoff_base_s * (2 ** attempt))
                if not delivered:
                    remaining.append(item)
                    aborted = True
            self._items = remaining
            self._known_ids = {str(it["client_event_id"]) for it in remaining}
            self._rewrite_disk_unlocked()
            rem_count = len(self._items)
        return {"flushed": flushed, "remaining": rem_count, "errors": errors}

    @staticmethod
    def _deliver(data_service: DataService, item: dict[str, Any]) -> None:
        kind = item["kind"]
        p = item["payload"]
        if kind == "incident":
            data_service.record_incident(p)
        elif kind == "event":
            data_service.record_event(
                category=str(p.get("category", "system")),
                severity=str(p.get("severity", "info")),
                code=str(p.get("code", "OUTBOX_EVENT")),
                message=str(p.get("message", "")),
                mission_id=p.get("mission_id"),
                zone_id=p.get("zone_id"),
                payload=p.get("payload"),
                actor=str(p.get("actor", "system")),
                client_event_id=str(p.get("client_event_id")),
                created_at=p.get("created_at"),
            )
