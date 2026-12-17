"""Pydantic API schemas, Russian labels, and default settings for CleanBot S1."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


DEFAULT_SYSTEM_SETTINGS: dict[str, Any] = {
    "default_site_id": "street_plaza",
    "default_attachment_type": "snow_plow_auger",
    "battery_return_pct": 20.0,
    "battery_resume_pct": 85.0,
    "hopper_return_pct": 95.0,
    "sensor_occlusion_pause_pct": 45.0,
    "obstacle_stop_distance_m": 1.2,
    "obstacle_wait_limit_s": 8.0,
    "lighting": "day",
    "chute_auto_aim": True,
    "fast_demo_mode": True,
}

INCIDENT_KIND_RU: dict[str, str] = {
    "dry_snow": "Сухой снег",
    "wet_snow": "Мокрый снег",
    "ice_patch": "Наледь / гололёд",
    "dry_trash": "Сухой мусор",
    "wet_hazard": "Лужа (опасно для пылесоса)",
    "large_obstacle": "Крупное препятствие",
    "sensor_snow_fouled": "Залепление датчиков мокрым снегом",
    "deep_snow_wall": "Снежный завал > 0.8 м",
    "deferred_crowd": "Зона отложена из-за толпы",
}

ACTION_TAKEN_RU: dict[str, str] = {
    "cleared_plow": "Расчищено отвалом",
    "cleared_blower": "Расчищено шнекоротором",
    "vacuumed": "Убрано пылесосом",
    "heater_cleared": "Очищено обогревом оптики",
    "flagged_ice": "Отмечен участок наледи",
    "bypassed": "Выполнен объезд A*",
    "alerted": "Отправлено оповещение диспетчеру",
    "deferred_crowd": "Зона отложена из-за толпы",
    "escalated_wall": "Эскалация оператору (завал > 0.8 м)",
    "deep_snow_bite": "Пошаговое надкусывание сугроба",
}

OPERATOR_STATUS_RU: dict[str, str] = {
    "pending": "Не проверено",
    "confirmed": "Подтверждено",
    "false_positive": "Ложное срабатывание",
    "resolved": "Устранено",
}

SERVICE_REASON_RU: dict[str, str] = {
    "low_battery": "Низкий заряд батареи (<=20%)",
    "sensor_fouled": "Оттайка залепленных датчиков",
    "hopper_full": "Автосброс бункера пылесоса (>=95%)",
    "manual": "Команда диспетчера",
    "mission_end": "Завершение смены",
}


class SystemModeRequest(BaseModel):
    mode: Literal["mock", "isaac", "real_cleanbot"]


class SystemSiteRequest(BaseModel):
    site_id: Literal["street_plaza", "campus_hall"]


class SystemAttachmentRequest(BaseModel):
    attachment_type: Literal["snow_plow_auger", "indoor_vacuum"]


class SystemLightingRequest(BaseModel):
    lighting: Literal["day", "dusk", "night"] | None = None
    preset: Literal["day", "dusk", "night"] | None = None

    def resolved(self) -> str:
        val = self.lighting or self.preset
        if val not in ("day", "dusk", "night"):
            raise ValueError("Expected lighting/preset in ('day', 'dusk', 'night')")
        return val


class IsaacPedestrianRequest(BaseModel):
    action: Literal["start", "stop"]
    speed_mps: float | None = None
    hold_s: float | None = None
    loop: bool = True


class IsaacSpawnTargetRequest(BaseModel):
    kind: Literal["dry_snow", "wet_snow", "ice_patch", "large_obstacle", "wet_hazard", "dry_trash"]
    x: float | None = None
    y: float | None = None
    radius_m: float | None = None
    target_id: str | None = None


class SystemNavEngineRequest(BaseModel):
    nav_engine: Literal["python_a_star", "ros2_nav2"]


class CameraActiveRequest(BaseModel):
    camera: Literal["front", "left", "right", "floor"]


class IsaacCrowdRequest(BaseModel):
    action: Literal["spawn", "clear"]
    count: int = 4
    zone_id: str | None = "E1"
    speed_mps: float | None = 0.9


class IsaacDeepSnowRequest(BaseModel):
    action: Literal["spawn", "clear"]
    kind: Literal["drift", "wall"] = "drift"
    x: float | None = None
    y: float | None = None
    depth_m: float | None = None
    radius_m: float | None = None


class ZoneConfigItem(BaseModel):
    id: str
    enabled: bool = True
    priority: int = 1
    default_mode: str = "snow_blower"
    order_index: int = 0


class ZonesConfigRequest(BaseModel):
    site_id: str | None = None
    zones: list[ZoneConfigItem] = Field(default_factory=list)


class CreateMissionRequest(BaseModel):
    name: str | None = None
    site_id: str | None = None
    attachment_type: str | None = None
    cleaning_mode: str | None = None
    zone_ids: list[str] | None = None
    scenario_name: str = "custom"
    seed: int = 42
    auto_start: bool = False


class TeleopRequest(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    duration_s: float = 0.4


class CleaningModeRequest(BaseModel):
    mode: Literal["idle", "snow_plow", "snow_blower", "vacuum_eco", "vacuum_turbo", "turbo"]
    chute_angle_deg: float | None = None


class SensorHeaterRequest(BaseModel):
    enabled: bool = True


class IncidentReviewRequest(BaseModel):
    operator_status: Literal["pending", "confirmed", "false_positive", "resolved"]
    operator_note: str | None = None


class DemoTriggerRequest(BaseModel):
    scenario_id: str | None = None
    scenario: str | None = None
    params: dict[str, Any] | None = None
    wait_for_completion: bool = False

    def resolved_scenario_id(self) -> str:
        val = self.scenario_id or self.scenario
        if not val:
            raise ValueError("scenario_id is required")
        return val
