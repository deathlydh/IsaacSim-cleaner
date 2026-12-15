# Контракт 3: 15-состояний FSM, БД SQLite WAL, REST API, WebSocket и 7 демо-сценариев

## 1. Конечный автомат миссии (`mission/fsm.py` — 15 состояний)
1. `created` — Создана
2. `awaiting_manual_start` — Ожидает запуска
3. `preparing` — Подготовка и проверка 3 модулей
4. `running` — Выполняется уборка
5. `spot_cleaning` — Усиленный проход (турбо-шнек / турбо-пылесос)
6. `sensor_deicing` — Обогрев и очистка датчиков от мокрого снега
7. `paused` — Приостановлена
8. `waiting_for_clear_path` — Ожидает освобождения пути (пешеход)
9. `returning_to_station` — Возвращается на станцию (зарядка / оттайка / сброс бункера)
10. `servicing` — Обслуживание на станции
11. `resuming_unfinished` — Возвращается к неубранному участку
12. `intervention_required` — Требуется вмешательство диспетчера
13. `cancelled` — Отменена
14. `completed_success` — Уборка завершена успешно
15. `completed_with_warnings` — Завершена с замечаниями (наледь / препятствия / лужа)
*(Дополнительно допускается терминальное `completed_with_error` — итого 16 состояний, все валидируются в `ALLOWED_TRANSITIONS`.)*

## 2. Единая БД SQLite 3 (WAL mode, `data/cleaner.db`)
Слой доступа — строго `backend/database.py::DataService`:
1. `users` (`id`, `username`, `display_name`, `role`, `is_active`, `created_at`)
2. `sites` (`id` PK: `street_plaza`|`campus_hall`, `name`, `environment`, `attachment_type`, `width_m`, `height_m`, `dock_x`, `dock_y`, `dock_yaw_deg`, `uses_hopper`, `is_active`)
3. `zones` (`id` PK, `site_id` FK, `code`, `name`, `default_mode`, `priority`, `area_m2`, `polygon_json`, `enabled`, `order_index`)
4. `missions` (`id`, `site_id`, `attachment_type`, `name`, `status`, `adapter_mode`, `scenario_name`, `seed`, `cleaning_mode`, `started_by`, `created_at`, `started_at`, `finished_at`, `total_cells`, `cleaned_cells`, `skipped_cells`, `cleaned_area_m2`, `coverage_pct`, `snow_cleared_m3`, `collected_items`, `collected_kg`, `service_cycles`, `summary_json`)
5. `coverage_cells` (`id`, `mission_id` FK, `zone_id`, `cell_index`, `gx`, `gy`, `x`, `y`, `status`: `pending`|`cleaned`|`skipped_obstacle`|`ice_flagged`|`spot_turbo`, `passes`, `cleaned_at`)
6. `incidents` (`id`, `client_event_id` UNIQUE, `mission_id` FK, `site_id`, `zone_id`, `target_id`, `kind`: `dry_snow`|`wet_snow`|`ice_patch`|`dry_trash`|`wet_hazard`|`large_obstacle`|`sensor_snow_fouled`, `action_taken`: `cleared_plow`|`cleared_blower`|`vacuumed`|`heater_cleared`|`flagged_ice`|`bypassed`|`alerted`, `x`, `y`, `confidence`, `before_score`, `after_score`, `before_image_url`, `after_image_url`, `annotated_image_url`, `operator_status`, `operator_note`, `created_at`)
7. `service_cycles` (`id`, `mission_id` FK, `trigger_reason`: `low_battery`|`sensor_fouled`|`hopper_full`|`manual`|`mission_end`, `battery_before`, `battery_after`, `hopper_before`, `hopper_after`, `occlusion_before`, `occlusion_after`, `started_at`, `finished_at`)
8. `events` (`id`, `client_event_id` UNIQUE, `mission_id`, `zone_id`, `category`, `severity`, `code`, `message`, `payload_json`, `actor`, `created_at`)
9. `system_settings` (`key` PK, `value_json`, `updated_at`, `updated_by`)

При первом старте `backend/seed.py` предзаполняет обе локации (**`street_plaza` активна по умолчанию!**), 8 зон и **2 исторические смены** (зимняя снегоуборка площади + уборка кампуса пылесосом с реальными CV-снимками «до/после»).

## 3. REST API (`/api/v1`)
- `GET /api/v1/system/status` — бэкенд, CV, Isaac Sim (`:8227`), `active_mode`, `active_site_id` (`street_plaza`|`campus_hall`), `active_attachment_type` (`snow_plow_auger`|`indoor_vacuum`), активный пользователь, `outbox_pending`.
- `POST /api/v1/system/mode` — `{"mode": "mock" | "isaac" | "real_cleanbot"}`
- `POST /api/v1/system/site` — `{"site_id": "street_plaza" | "campus_hall"}` (автоматически подбирает соответствующий сменный фиолетовый модуль!).
- `POST /api/v1/system/attachment` — `{"attachment_type": "snow_plow_auger" | "indoor_vacuum"}`
- `POST /api/v1/system/isaac/probe` / `POST /api/v1/system/lighting` (`day`|`dusk`|`night`)
- `GET /api/v1/map?site_id=...` — геометрия, 4 зоны, препятствия, `snow_dump_zones`, док-станция, сетка покрытия, активные сугробы/мусор, теплокарта.
- `GET /api/v1/zones?site_id=...` / `PUT /api/v1/zones/config`
- `GET /api/v1/missions` / `GET /api/v1/missions/{id}` / `POST /api/v1/missions`
- `POST /api/v1/missions/{id}/start | pause | resume | cancel | return-to-station | safe-stop`
- `POST /api/v1/robot/safe-stop` / `POST /api/v1/robot/clear-estop` / `POST /api/v1/robot/teleop`
- `POST /api/v1/robot/cleaning-mode` — `{"mode": "idle"|"snow_plow"|"snow_blower"|"vacuum_eco"|"vacuum_turbo"|"turbo", "chute_angle_deg": 45.0}`
- `POST /api/v1/robot/sensor-heater` — `{"enabled": true}`
- `GET /api/v1/incidents` / `PATCH /api/v1/incidents/{id}/review` / `GET /api/v1/events`
- `GET /api/v1/camera/stream?overlay=1&camera=front|floor` / `GET /api/v1/camera/latest.jpg` / `GET /api/v1/media/{subpath:path}`
- `GET /api/v1/reports/mission/{id}` / `/pdf` / `/csv`
- `GET /api/v1/settings` / `PUT /api/v1/settings`
- `GET /api/v1/demo/scenarios` / `POST /api/v1/demo/trigger` / `POST /api/v1/demo/reset`

### 7 демо-сценариев в 1 клик (с приоритетом на зиму и сменный модуль!)
| ID сценария | Локация / Модуль | Название в UI | Поведение |
| :--- | :--- | :--- | :--- |
| `winter_snow_clear` | `street_plaza` · Снег | **Штатная снегоуборка (Отвал + Шнек)** | Проход площади змейкой, переключение отвал/шнек с углом выброса на обочину, расчистка до брусчатки, возврат на базу |
| `wet_snow_sensor_fouling` | `street_plaza` · Снег | **Налипание мокрого снега на датчики** | Робот заходит в тяжёлый мокрый снег → CV фиксирует залепление оптики (`>=45%`) → `sensor_deicing` (обогрев оптики) или возврат на тёплую базу → продолжение |
| `low_battery_return` | Любая | **Низкий заряд (≤20%) → Станция → Доуборка** | Разряд батареи на холоде → `returning_to_station` → зарядка до 85% → `resuming_unfinished` ровно с неубранной клетки |
| `pedestrian_crossing` | Любая | **Пешеход на маршруте** | 101-суставный пешеход выходит перед роботом → безопасный стоп (`<1.2 м`), шнек/щётки мгновенно останавливаются по **interlock** → ожидание 8 с → объезд |
| `hidden_obstacle_and_ice` | `street_plaza` · Снег | **Конус в снегу + Наледь** | CV распознаёт крупное препятствие (`avoid_contact=true`) и участок гололёда (`ice_patch`) → объезд конуса, отметка льда на карте + фотоинцидент |
| `campus_vacuum_swap` | `campus_hall` · Пылесос | **Смена модуля → Пылесос в кампусе + Бункер 95%** | Переключение на локацию кампуса со сменным модулем пылесоса: объезд талой лужи (`wet_hazard`), заполнение бункера до 95% → автосброс на базе → доуборка |
| `night_snow_and_estop` | `street_plaza` · Снег | **Ночная уборка (фонари) + E-STOP + Teleop** | Переключение света (`day` → `dusk` → `night`), проверка E-STOP (мгновенная остановка базы и шнека), снятие блокировки и ручной Teleop |

## 4. WebSocket протоколы
- **`WS /ws/telemetry` (~10 Гц):**
```json
{
  "ts": "2026-12-15T10:30:00.123Z",
  "site_id": "street_plaza",
  "attachment_type": "snow_plow_auger",
  "lighting": "day",
  "mission_id": 3,
  "mission_state": "running",
  "mission_state_ru": "Выполняется уборка",
  "robot": {
    "pose": {"x": -4.2, "y": 1.5, "yaw_deg": 0.0},
    "vx": 0.42,
    "wz": 0.0,
    "cleaning_mode": "snow_blower",
    "auger_active": true,
    "plow_down": true,
    "chute_angle_deg": 45.0,
    "brushes_active": false,
    "led_color": "violet",
    "modules": {
      "drive_base_moving": true,
      "drive_base_ok": true,
      "perception_analyzing": true,
      "perception_ok": true,
      "perception_snow_fouled": false,
      "attachment_type": "snow_plow_auger",
      "attachment_coupled": true,
      "attachment_interlock_ok": true,
      "attachment_active": true
    },
    "docked": false,
    "servicing": false,
    "service_stage": null,
    "estop_active": false,
    "obstacle_detected": false,
    "obstacle_distance_m": null,
    "lidar_points": [],
    "active_path": []
  },
  "resources": {
    "battery_pct": 84.2,
    "voltage_v": 49.8,
    "remaining_min": 64.0,
    "charging": false,
    "snow_cleared_m3": 12.4,
    "snow_pushed_kg": 2480.0,
    "blade_snow_load_pct": 34.0,
    "sensor_occlusion_pct": 6.5,
    "sensor_heater_active": false,
    "hopper_fill_pct": 0.0,
    "hopper_collected_kg": 0.0,
    "uses_hopper": false
  },
  "coverage": {
    "cleaned_area_m2": 182.4,
    "total_area_m2": 520.0,
    "coverage_pct": 35.1,
    "cleaned_cells": 507,
    "total_cells": 1445,
    "current_zone_id": "S1",
    "cleared_targets": 5,
    "recent_cleaned_xy": [[-4.8, 1.5], [-4.2, 1.5]]
  },
  "cv": {
    "last_cleanliness_score": 92.0,
    "sensor_occlusion_pct": 6.5,
    "processing_ms": 21.5,
    "active_detections": 1
  }
}
```
- **`WS /ws/events`:** события миссии, срабатывания CV, налипания снега, возвратов на станцию и алертов.
