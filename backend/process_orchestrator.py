"""Safe local service orchestrator for CleanBot S1 (Isaac Sim 6.1, WSL2 ROS 2 Nav2, RViz2).

Manages start/stop/healthcheck/log ring-buffers for local companion tools from the SCADA Web UI
without ever spawning real OS processes during automated unit tests (`allow_real_spawn=False`
default + injectable `spawner`/`stopper`/`health_probes` + `CLEANBOT_DISABLE_REAL_SPAWN=1` guard).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable


VALID_SERVICES: tuple[str, ...] = ("isaac_sim", "wsl_nav2", "rviz2")

SERVICE_METADATA: dict[str, dict[str, Any]] = {
    "isaac_sim": {
        "name": "isaac_sim",
        "label": "NVIDIA Isaac Sim 6.1",
        "ports": [8227, 8765],
    },
    "wsl_nav2": {
        "name": "wsl_nav2",
        "label": "WSL2 ROS 2 Nav2",
        "ports": [19610, 19611],
    },
    "rviz2": {
        "name": "rviz2",
        "label": "RViz2 (ROS Domain 47)",
        "ports": [],
    },
}

DEFAULT_LOG_CAPACITY = 50


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _log_ts() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def windows_path_to_wsl(path: str | Path) -> str:
    """Convert a Windows path (e.g. D:\\IsaacSim-cleaner) to a WSL2 /mnt/<drive>/... path."""
    raw = str(path).strip()
    if not raw:
        return "/mnt/c"
    if raw.startswith("/"):
        return raw.rstrip("/") or "/"
    normalized = raw.replace("\\", "/")
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        drive = normalized[0].lower()
        rest = normalized[2:].lstrip("/")
        return f"/mnt/{drive}/{rest}".rstrip("/") if rest else f"/mnt/{drive}"
    return normalized


def build_service_command(service: str, repo_root: Path) -> list[str]:
    """Build the OS command list for a validated CleanBot S1 companion service."""
    if service == "isaac_sim":
        bat_path = repo_root / "start_cleaner_3d.bat"
        return ["cmd", "/c", str(bat_path)]
    if service == "wsl_nav2":
        wsl_repo = windows_path_to_wsl(repo_root)
        bash_cmd = f'cd "{wsl_repo}" && bash tools/ros/cleanbot_nav2.sh all'
        return ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", bash_cmd]
    if service == "rviz2":
        return ["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", "export ROS_DOMAIN_ID=47; rviz2"]
    raise ValueError(f"Unknown service: {service!r}. Valid services: {VALID_SERVICES}")


def _tcp_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=max(0.05, float(timeout_s))):
            return True
    except OSError:
        return False


def _udp_nav2_probe(host: str = "127.0.0.1", port: int = 19610, timeout_s: float = 0.2) -> bool:
    """Fast pure-Python UDP probe to WSL2 Nav2 relay (never invokes wsl.exe)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", 0))
        reply_port = int(sock.getsockname()[1])
        sock.settimeout(max(0.05, float(timeout_s)))
        payload = json.dumps(
            {
                "type": "probe",
                "seq": 1,
                "reply_port": reply_port,
                "ros_domain_bridge": 46,
                "ros_domain_nav2": 47,
                "timestamp_s": round(time.time(), 4),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        sock.sendto(payload, (host, int(port)))
        raw, _addr = sock.recvfrom(65535)
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        return isinstance(parsed, dict)
    except Exception:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _is_proc_alive(proc: Any) -> bool:
    if proc is None:
        return False
    poll_fn = getattr(proc, "poll", None)
    if callable(poll_fn):
        try:
            return poll_fn() is None
        except Exception:
            return False
    if hasattr(proc, "alive"):
        return bool(getattr(proc, "alive"))
    return True


def _get_proc_pid(proc: Any) -> int | None:
    if proc is None:
        return None
    if isinstance(proc, int):
        return proc if proc > 0 else None
    pid = getattr(proc, "pid", None)
    try:
        return int(pid) if pid is not None else None
    except (TypeError, ValueError):
        return None


def _get_proc_returncode(proc: Any) -> int | None:
    if proc is None:
        return None
    poll_fn = getattr(proc, "poll", None)
    if callable(poll_fn):
        try:
            rc = poll_fn()
            return int(rc) if rc is not None else None
        except Exception:
            return None
    rc = getattr(proc, "returncode", None)
    try:
        return int(rc) if rc is not None else None
    except (TypeError, ValueError):
        return None


def _invoke_spawner(spawner: Callable[..., Any], service: str, cmd: list[str], cwd: Path) -> Any:
    """Invoke a custom spawner flexibly regardless of whether it accepts 1, 2, or 3 arguments."""
    try:
        sig = inspect.signature(spawner)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 3:
            return spawner(service, cmd, cwd)
        if len(params) == 2:
            return spawner(service, cmd)
        if len(params) == 1:
            return spawner(service)
        return spawner()
    except (TypeError, ValueError):
        return spawner(service, cmd, cwd)


def _invoke_stopper(stopper: Callable[..., Any], service: str, proc: Any) -> Any:
    """Invoke a custom stopper flexibly regardless of whether it accepts 1 or 2 arguments."""
    try:
        sig = inspect.signature(stopper)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 2:
            return stopper(service, proc)
        if len(params) == 1:
            return stopper(proc)
        return stopper()
    except (TypeError, ValueError):
        return stopper(service, proc)


@dataclass
class _ServiceState:
    name: str
    proc: Any = None
    is_real_popen: bool = False
    started_at: str | None = None
    last_error: str | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=DEFAULT_LOG_CAPACITY))


class ProcessOrchestrator:
    """Thread-safe local process manager for Isaac Sim 6.1, WSL2 ROS 2 Nav2, and RViz2."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        spawner: Callable[..., Any] | None = None,
        stopper: Callable[..., Any] | None = None,
        health_probes: dict[str, Callable[[], Any]] | None = None,
        allow_real_spawn: bool = False,
        isaac_host: str = "127.0.0.1",
        isaac_kit_port: int = 8227,
        isaac_camera_port: int = 8765,
        nav2_probe: Callable[[], Any] | None = None,
        probe_timeout_s: float = 0.25,
        on_service_started: Callable[[str], None] | None = None,
        on_service_stopped: Callable[[str], None] | None = None,
        auto_attach_provider: Callable[[], dict[str, bool]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.repo_root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parent.parent
        )
        self._spawner = spawner
        self._stopper = stopper
        self._health_probes: dict[str, Callable[[], Any]] = dict(health_probes or {})
        self._allow_real_spawn_flag = bool(allow_real_spawn)
        self._isaac_host = str(isaac_host or "127.0.0.1")
        self._isaac_kit_port = int(isaac_kit_port)
        self._isaac_camera_port = int(isaac_camera_port)
        self._nav2_probe = nav2_probe
        self._probe_timeout_s = max(0.05, float(probe_timeout_s))
        self._on_service_started = on_service_started
        self._on_service_stopped = on_service_stopped
        self._auto_attach_provider = auto_attach_provider

        self._logs: deque[str] = deque(maxlen=DEFAULT_LOG_CAPACITY)
        self._states: dict[str, _ServiceState] = {
            name: _ServiceState(name=name) for name in VALID_SERVICES
        }

    @property
    def allow_real_spawn(self) -> bool:
        """True only when explicitly allowed AND CLEANBOT_DISABLE_REAL_SPAWN is not set."""
        if _env_truthy("CLEANBOT_DISABLE_REAL_SPAWN"):
            return False
        return self._allow_real_spawn_flag

    def set_callbacks(
        self,
        *,
        on_service_started: Callable[[str], None] | None = None,
        on_service_stopped: Callable[[str], None] | None = None,
        auto_attach_provider: Callable[[], dict[str, bool]] | None = None,
        nav2_probe: Callable[[], Any] | None = None,
        isaac_host: str | None = None,
        isaac_kit_port: int | None = None,
        isaac_camera_port: int | None = None,
    ) -> None:
        """Wire SystemManager hooks into an existing or injected ProcessOrchestrator."""
        with self._lock:
            if on_service_started is not None:
                self._on_service_started = on_service_started
            if on_service_stopped is not None:
                self._on_service_stopped = on_service_stopped
            if auto_attach_provider is not None:
                self._auto_attach_provider = auto_attach_provider
            if nav2_probe is not None and self._nav2_probe is None:
                self._nav2_probe = nav2_probe
            if isaac_host is not None:
                self._isaac_host = str(isaac_host)
            if isaac_kit_port is not None:
                self._isaac_kit_port = int(isaac_kit_port)
            if isaac_camera_port is not None:
                self._isaac_camera_port = int(isaac_camera_port)

    def has_custom_probe(self, service: str) -> bool:
        with self._lock:
            return service in self._health_probes

    def _validate_service(self, service: str) -> str:
        svc = str(service or "").strip().lower()
        if svc not in VALID_SERVICES:
            raise ValueError(f"Unsupported service {service!r}. Valid services: {VALID_SERVICES}")
        return svc

    def _append_log_unlocked(self, service: str, message: str) -> None:
        entry = f"[{_log_ts()}] [{service}] {message}"
        self._logs.append(entry)
        self._states[service].logs.append(entry)

    def _evaluate_health(self, service: str, proc_alive: bool) -> tuple[bool, str | None]:
        with self._lock:
            custom_probe = self._health_probes.get(service)
            nav2_probe = self._nav2_probe
            host = self._isaac_host
            kit_port = self._isaac_kit_port
            cam_port = self._isaac_camera_port
            timeout_s = self._probe_timeout_s

        if custom_probe is not None:
            try:
                res = custom_probe()
                if isinstance(res, dict):
                    healthy = bool(
                        res.get(
                            "healthy",
                            res.get("connected", res.get("reachable", res.get("ok", False))),
                        )
                    )
                    msg = res.get("message")
                    return healthy, str(msg) if msg else None
                return bool(res), None
            except Exception as exc:
                return False, f"Ошибка проверки состояния: {exc}"

        if service == "isaac_sim":
            kit_ok = _tcp_port_open(host, kit_port, timeout_s=timeout_s)
            cam_ok = _tcp_port_open(host, cam_port, timeout_s=min(0.15, timeout_s)) if kit_ok else False
            if kit_ok and cam_ok:
                return True, f"Isaac Sim 6.1 онлайн (Kit :{kit_port} + камера :{cam_port})"
            if kit_ok:
                return True, f"Isaac Sim 6.1 онлайн (Kit :{kit_port}, камера :{cam_port} запускается)"
            return False, None

        if service == "wsl_nav2":
            if nav2_probe is not None:
                try:
                    res = nav2_probe()
                    if isinstance(res, dict):
                        ok = bool(res.get("connected", res.get("reachable", res.get("ok", False))))
                    else:
                        ok = bool(res)
                    return ok, ("WSL2 ROS 2 Nav2 реле отвечает (UDP :19610/:19611)" if ok else None)
                except Exception:
                    return False, None
            ok = _udp_nav2_probe("127.0.0.1", 19610, timeout_s=timeout_s)
            return ok, ("WSL2 ROS 2 Nav2 реле отвечает (UDP :19610/:19611)" if ok else None)

        # rviz2 default healthcheck: managed process alive
        return bool(proc_alive), ("RViz2 (ROS_DOMAIN_ID=47) активен" if proc_alive else None)

    def probe_service_health(self, service: str) -> bool:
        """Return current healthcheck boolean for a service."""
        svc = self._validate_service(service)
        with self._lock:
            proc_alive = _is_proc_alive(self._states[svc].proc)
        healthy, _ = self._evaluate_health(svc, proc_alive)
        return bool(healthy)

    def get_service_status(self, service: str) -> dict[str, Any]:
        """Return full status snapshot for one managed/external service."""
        svc = self._validate_service(service)
        with self._lock:
            rec = self._states[svc]
            proc = rec.proc
            proc_alive = _is_proc_alive(proc)
            if proc is not None and not proc_alive:
                rc = _get_proc_returncode(proc)
                if rc not in (None, 0):
                    rec.last_error = f"Процесс завершился с кодом {rc}"
                    self._append_log_unlocked(svc, rec.last_error)
                else:
                    self._append_log_unlocked(svc, "Управляемый процесс завершился")
                rec.proc = None
                rec.is_real_popen = False
                rec.started_at = None

        healthy, probe_msg = self._evaluate_health(svc, proc_alive)

        with self._lock:
            rec = self._states[svc]
            meta = SERVICE_METADATA[svc]
            managed = bool(rec.proc is not None and proc_alive)
            pid = _get_proc_pid(rec.proc) if managed else None
            started_at = rec.started_at if managed else None

            if healthy:
                state = "running"
                running = True
                rec.last_error = None
                message = probe_msg or f"{meta['label']} работает"
            elif proc_alive:
                state = "starting"
                running = True
                ports_str = ", ".join(f":{p}" for p in meta["ports"])
                message = (
                    f"Запускается, ожидание готовности ({ports_str})..."
                    if ports_str
                    else f"{meta['label']} запускается..."
                )
            elif rec.last_error:
                state = "error"
                running = False
                message = rec.last_error
            else:
                state = "stopped"
                running = False
                message = "Остановлена"

            return {
                "name": meta["name"],
                "label": meta["label"],
                "state": state,
                "running": running,
                "healthy": bool(healthy),
                "pid": pid,
                "managed_by_orchestrator": managed,
                "ports": list(meta["ports"]),
                "message": message,
                "started_at": started_at,
                "logs": list(rec.logs),
            }

    def _get_auto_attach(self) -> dict[str, bool]:
        provider = self._auto_attach_provider
        if callable(provider):
            try:
                res = provider()
                if isinstance(res, dict):
                    return {
                        "isaac_active": bool(res.get("isaac_active", False)),
                        "nav2_active": bool(res.get("nav2_active", False)),
                    }
            except Exception:
                pass
        return {"isaac_active": False, "nav2_active": False}

    def get_services_status(self) -> dict[str, Any]:
        """Return exact Stage 6 JSON contract for GET /api/v1/system/services."""
        services = {svc: self.get_service_status(svc) for svc in VALID_SERVICES}
        with self._lock:
            logs = list(self._logs)
        return {
            "ok": True,
            "services": services,
            "logs": logs,
            "auto_attach": self._get_auto_attach(),
        }

    def start_service(self, service: str) -> dict[str, Any]:
        """Start a local service via injected spawner or safe OS subprocess (when allowed)."""
        svc = self._validate_service(service)
        current = self.get_service_status(svc)
        if current["managed_by_orchestrator"] or current["healthy"]:
            cb = self._on_service_started
            if callable(cb):
                try:
                    cb(svc)
                except Exception:
                    pass
            with self._lock:
                self._append_log_unlocked(svc, "Служба уже запущена — повторный запуск не требуется")
            refreshed = self.get_services_status()
            return {
                "ok": True,
                "already_running": True,
                "service": refreshed["services"][svc],
                "services": refreshed["services"],
                "logs": refreshed["logs"],
                "auto_attach": refreshed["auto_attach"],
                "message": f"{SERVICE_METADATA[svc]['label']} уже запущен",
            }

        cmd = build_service_command(svc, self.repo_root)

        with self._lock:
            spawner = self._spawner
            real_allowed = self.allow_real_spawn

        if spawner is None and not real_allowed:
            err_msg = (
                f"Реальный запуск ОС-процесса '{svc}' запрещён политикой безопасности "
                f"(allow_real_spawn=False / CLEANBOT_DISABLE_REAL_SPAWN=1)."
            )
            with self._lock:
                self._states[svc].last_error = err_msg
                self._append_log_unlocked(svc, f"ОТКАЗ: {err_msg}")
            refreshed = self.get_services_status()
            return {
                "ok": False,
                "already_running": False,
                "error": err_msg,
                "message": err_msg,
                "service": refreshed["services"][svc],
                "services": refreshed["services"],
                "logs": refreshed["logs"],
                "auto_attach": refreshed["auto_attach"],
            }

        is_real_popen = False
        try:
            if spawner is not None:
                proc = _invoke_spawner(spawner, svc, cmd, self.repo_root)
            else:
                if svc == "isaac_sim":
                    bat_path = self.repo_root / "start_cleaner_3d.bat"
                    if not bat_path.is_file():
                        raise FileNotFoundError(f"Не найден скрипт запуска: {bat_path}")
                creationflags = (
                    getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
                    if sys.platform.startswith("win")
                    else 0
                )
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    creationflags=creationflags,
                )
                is_real_popen = True
        except Exception as exc:
            err_msg = f"Не удалось запустить {SERVICE_METADATA[svc]['label']}: {exc}"
            with self._lock:
                self._states[svc].last_error = err_msg
                self._append_log_unlocked(svc, f"ОШИБКА: {err_msg}")
            refreshed = self.get_services_status()
            return {
                "ok": False,
                "already_running": False,
                "error": err_msg,
                "message": err_msg,
                "service": refreshed["services"][svc],
                "services": refreshed["services"],
                "logs": refreshed["logs"],
                "auto_attach": refreshed["auto_attach"],
            }

        pid = _get_proc_pid(proc)
        with self._lock:
            rec = self._states[svc]
            rec.proc = proc
            rec.is_real_popen = is_real_popen
            rec.started_at = _utc_now_iso()
            rec.last_error = None
            pid_txt = f" (PID {pid})" if pid is not None else ""
            self._append_log_unlocked(svc, f"Запуск {SERVICE_METADATA[svc]['label']}{pid_txt}")

        cb = self._on_service_started
        if callable(cb):
            try:
                cb(svc)
            except Exception:
                pass

        refreshed = self.get_services_status()
        svc_snap = refreshed["services"][svc]
        return {
            "ok": True,
            "already_running": False,
            "service": svc_snap,
            "services": refreshed["services"],
            "logs": refreshed["logs"],
            "auto_attach": refreshed["auto_attach"],
            "message": f"Команда запуска {SERVICE_METADATA[svc]['label']} отправлена",
        }

    def stop_service(self, service: str) -> dict[str, Any]:
        """Stop a service previously spawned by this orchestrator (safe no-op if already stopped)."""
        svc = self._validate_service(service)
        with self._lock:
            rec = self._states[svc]
            proc = rec.proc
            is_real_popen = rec.is_real_popen
            stopper = self._stopper
            rec.proc = None
            rec.is_real_popen = False
            rec.started_at = None
            rec.last_error = None

        stopped = False
        if proc is not None:
            pid = _get_proc_pid(proc)
            try:
                if stopper is not None:
                    _invoke_stopper(stopper, svc, proc)
                    stopped = True
                elif is_real_popen and sys.platform.startswith("win") and pid and pid != os.getpid():
                    subprocess.run(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        capture_output=True,
                        timeout=5.0,
                        check=False,
                    )
                    stopped = True
                else:
                    term_fn = getattr(proc, "terminate", None)
                    kill_fn = getattr(proc, "kill", None)
                    if callable(term_fn):
                        term_fn()
                        stopped = True
                    elif callable(kill_fn):
                        kill_fn()
                        stopped = True
                    else:
                        stopped = True
            except Exception as exc:
                with self._lock:
                    self._states[svc].last_error = f"Ошибка остановки: {exc}"
                    self._append_log_unlocked(svc, f"Ошибка остановки: {exc}")
            if stopped:
                with self._lock:
                    self._append_log_unlocked(svc, f"Остановлена служба {SERVICE_METADATA[svc]['label']}")
        else:
            with self._lock:
                self._append_log_unlocked(svc, "Служба не была запущена оркестратором — остановка пропущена")

        cb = self._on_service_stopped
        if callable(cb):
            try:
                cb(svc)
            except Exception:
                pass

        refreshed = self.get_services_status()
        return {
            "ok": True,
            "stopped": stopped,
            "service": refreshed["services"][svc],
            "services": refreshed["services"],
            "logs": refreshed["logs"],
            "auto_attach": refreshed["auto_attach"],
            "message": (
                f"{SERVICE_METADATA[svc]['label']} остановлен"
                if stopped
                else f"{SERVICE_METADATA[svc]['label']} не запущен оркестратором"
            ),
        }

    def shutdown(self, *, stop_managed: bool = False) -> None:
        """Safely finalize orchestrator on backend exit; stops managed processes only when requested."""
        if not stop_managed:
            return
        for svc in VALID_SERVICES:
            with self._lock:
                has_proc = self._states[svc].proc is not None
            if has_proc:
                try:
                    self.stop_service(svc)
                except Exception:
                    pass
