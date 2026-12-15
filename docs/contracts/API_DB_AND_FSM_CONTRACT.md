# Контракт 3: 15-состояний FSM, БД SQLite WAL, REST API, WebSocket и 7 демо-сценариев

## 1. Конечный автомат миссии (`mission/fsm.py` — 15 состояний)
Базируется на `D:\go2-inspection\mission\fsm.py` с адаптацией под сервисную станцию уборщика:
1. `created` — Создана
2. `awaiting_manual_start` — Ожидает запуска
3. `preparing` — Подготовка и проверка систем
4. `running` — Выполняется уборка
5. `spot_cleaning` — Точечный турбо-дожим пятна
6. `paused` — Приостановлена
7. `waiting_for_clear_path` — Ожидает освобождения пути (пешеход)
8. `returning_to_station` — Возвращается на сервисную станцию
9. `servicing` — Обслуживание на станции (сброс бункера / вода / зарядка)
10. `resuming_unfinished` — Возвращается к неубранному участку
11. `intervention_required` — Требуется вмешательство диспетчера
12. `cancelled` — Отменена
13. `completed_success` — Уборка завершена успешно
14. `completed_with_warnings` — Завершена с замечаниями (пропущены участки / препятствия)
15. `completed_with_error` — Завершена с ошибкой

## 2. Единая БД SQLite 3 (WAL mode, `data/cleaner.db`)
Слой доступа — строго `backend/database.py::DataService`. Основные таблицы:
1. `users` (`id`, `username`, `display_name`, `role`, `is_active`, `created_at`)
2. `sites` (`id` PK: `campus_hall`|`street_plaza`, `name`, `environment`, `width_m`, `height_m`, `dock_x`, `dock_y`, `dock_yaw_deg`, `water_enabled`, `is_active`)
3. `zones` (`id` PK, `site_id` FK, `code`, `name`, `default_mode`, `priority`, `area_m2`, `polygon_json`, `enabled`, `order_index`)
4. `missions` (`id`, `site_id`, `name`, `status`, `adapter_mode`, `scenario_name`, `seed`, `cleaning_mode`, `started_by`, `created_at`, `started_at`, `finished_at`, `total_cells`, `cleaned_cells`, `skipped_cells`, `cleaned_area_m2`, `coverage_pct`, `collected_items`, `collected_kg`, `service_cycles`, `summary_json`)
5. `coverage_cells` (`id`, `mission_id` FK, `zone_id`, `cell_index`, `gx`, `gy`, `x`, `y`, `status`: `pending`|`cleaned`|`skipped_obstacle`|`spot_turbo`, `passes`, `cleaned_at`)
6. `incidents` (`id`, `client_event_id` UNIQUE, `mission_id` FK, `site_id`, `zone_id`, `debris_id`, `kind`: `dry_trash`|`leaves`|`liquid_spill`|`large_obstacle`, `action_taken`: `collected`|`spot_cleaned`|`bypassed`|`alerted`, `x`, `y`, `confidence`, `before_score`, `after_score`, `before_image_url`, `after_image_url`, `annotated_image_url`, `operator_status`: `pending`|`confirmed`|`flagged`, `operator_note`, `created_at`)
7. `service_cycles` (`id`, `mission_id` FK, `trigger_reason`: `low_battery`|`hopper_full`|`low_clean_water`|`dirty_water_full`|`manual`|`mission_end`, `battery_before`, `battery_after`, `hopper_before`, `hopper_after`, `clean_water_before`, `clean_water_after`, `started_at`, `finished_at`)
8. `events` (`id`, `client_event_id` UNIQUE, `mission_id`, `zone_id`, `category`, `severity`, `code`, `message`, `payload_json`, `actor`, `created_at`)
9. `system_settings` (`key` PK, `value_json`, `updated_at`, `updated_by`)

При первом запуске `backend/seed.py` предзаполняет обе локации (`campus_hall`, `street_plaza`), 8 зон уборки и **2 завершённые исторические смены** (по 1 на каждую локацию с реальными CV-снимками «до/после»), чтобы графики, инциденты и отчёты сразу выглядели живыми.

## 3. REST API (`/api/v1`)

### Система и переключение локации
- `GET /api/v1/system/status` — состояние бэкенда, CV, Isaac Sim (`:8227`), активный режим (`mock`|`isaac`|`real_cleanbot`), активная локация (`campus_hall`|`street_plaza`), активный пользователь, `outbox_pending`.
- `POST /api/v1/system/mode` — `{"mode": "mock" | "isaac" | "real_cleanbot"}`
- `POST /api/v1/system/site` — `{"site_id": "campus_hall" | "street_plaza"}` (мгновенно переключает локацию в Mock и, если подключён, в Isaac Sim).
- `POST /api/v1/system/isaac/probe` — проверка TCP `127.0.0.1:8227`.
- `POST /api/v1/system/lighting` — `{"lighting": "day" | "dusk" | "night"}`.

### Карта, зоны и маршруты покрытия
- `GET /api/v1/map?site_id=...` — полная геометрия локации, 4 зоны, препятствия, док-станция, активная сетка покрытия (убранные/неубранные клетки), активные объекты мусора и теплокарта загрязнений.
- `GET /api/v1/zones?site_id=...` — список зон с режимами и последним процентом покрытия.
- `PUT /api/v1/zones/config` — обновление порядка зон, включения/выключения, режима уборки (`dry`|`wet`|`turbo`) и плотности генерации мусора.

### Миссии и управление роботом
- `GET /api/v1/missions` / `GET /api/v1/missions/{mission_id}`
- `POST /api/v1/missions` — `{"site_id": "campus_hall", "name": "...", "zone_ids": [...], "cleaning_mode": "wet", "scenario": "standard_clean", "seed": 42, "auto_start": true}`
- `POST /api/v1/missions/{mission_id}/start | pause | resume | cancel | return-to-station | safe-stop`
- `POST /api/v1/robot/safe-stop` / `POST /api/v1/robot/clear-estop`
- `POST /api/v1/robot/teleop` — `{"vx": 0.5, "vy": 0.0, "wz": 0.0, "duration_s": 0.35}`
- `POST /api/v1/robot/cleaning-mode` — `{"mode": "idle" | "dry" | "wet" | "turbo"}`

### Инциденты, камера, события и отчёты
- `GET /api/v1/incidents` (`mission_id`, `site_id`, `kind`, `action_taken`, `limit`)
- `PATCH /api/v1/incidents/{incident_id}/review` — `{"status": "confirmed" | "flagged", "note": "..."}`
- `GET /api/v1/events` (`mission_id`, `category`, `severity`, `limit`)
- `GET /api/v1/camera/stream?overlay=1&camera=front|floor` — MJPEG
- `GET /api/v1/camera/latest.jpg?overlay=1&camera=front|floor` — JPEG
- `GET /api/v1/media/{subpath:path}` — сохранённые кадры «до / после»
- `GET /api/v1/reports/mission/{mission_id}` / `/pdf` / `/csv` — акт уборки (кириллица `reportlab`, карта покрытия, статистика по зонам, расходам, циклам станции и миниатюрами «до/после»).
- `GET /api/v1/settings` / `PUT /api/v1/settings`

### 7 демо-сценариев в 1 клик (`/api/v1/demo/*`)
- `GET /api/v1/demo/scenarios`
- `POST /api/v1/demo/trigger` — `{"scenario": "<id>", "site_id": "campus_hall"|"street_plaza"}`
- `POST /api/v1/demo/reset`

| ID сценария | Название в UI | Поведение |
| :--- | :--- | :--- |
| `standard_clean` | Штатная автономная уборка | Полный проход выбранной локации (`Кампус` или `Улица`) змейкой, сбор мусора, возврат на базу по завершении |
| `hopper_full_service` | Переполнение бункера (≥95%) | Ускоренное заполнение бункера → `returning_to_station` → сброс мусора (`servicing`) → `resuming_unfinished` ровно с неубранной клетки |
| `low_battery_water` | Низкий заряд / окончание воды | Падение батареи до 18% (или воды до 8% в кампусе) → возврат на базу → зарядка до 85% + дозаправка → продолжение уборки |
| `pedestrian_crossing` | Пешеход на маршруте | Выход 101-суставного пешехода перед роботом → безопасный стоп (`<1.2 м`), ожидание 8 с → плавный объезд по LiDAR |
| `sudden_spill_turbo` | Внезапный разлив / куча листьев | Спавн разлива кофе (кампус) или кучи листьев (улица) → CV-детекция → переключение в `spot_cleaning` (`turbo`) → дожим + фото «до/после» |
| `large_obstacle_bypass` | Крупное препятствие (рюкзак / конус) | Спавн крупного объекта → CV классифицирует `avoid_suction=true` → запрет всасывания, A* объезд + алерт диспетчеру с фото |
| `lighting_and_estop` | Ночной режим + E-STOP | Переключение освещения (`day` → `dusk` → `night`), проверка аварийной остановки E-STOP, снятие блокировки и ручной Teleop |

## 4. WebSocket протоколы
- **`WS /ws/telemetry` (~10 Гц):**
```json
{
  "ts": "2026-12-15T10:30:00.123Z",
  "site_id": "campus_hall",
  "lighting": "day",
  "mission_id": 3,
  "mission_state": "running",
  "mission_state_ru": "Выполняется уборка",
  "robot": {
    "pose": {"x": -4.2, "y": 1.5, "yaw_deg": 0.0},
    "vx": 0.55,
    "wz": 0.0,
    "cleaning_mode": "wet",
    "brushes_active": true,
    "squeegee_down": true,
    "led_color": "cyan",
    "modules": {
      "drive_base_moving": true,
      "drive_base_ok": true,
      "perception_analyzing": true,
      "perception_ok": true,
      "attachment_coupled": true,
      "attachment_interlock_ok": true,
      "attachment_cleaning": true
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
    "hopper_fill_pct": 37.5,
    "hopper_collected_kg": 3.2,
    "clean_water_pct": 71.0,
    "dirty_water_pct": 26.5,
    "water_enabled": true
  },
  "coverage": {
    "cleaned_area_m2": 148.5,
    "total_area_m2": 360.0,
    "coverage_pct": 41.25,
    "cleaned_cells": 594,
    "total_cells": 1440,
    "current_zone_id": "A1",
    "collected_items": 14,
    "recent_cleaned_xy": [[-4.5, 1.5], [-4.0, 1.5]]
  },
  "cv": {
    "last_cleanliness_score": 94.2,
    "processing_ms": 21.5,
    "active_detections": 0
  }
}
```
- **`WS /ws/events`:** поток событий миссии, срабатываний CV, возвратов на базу и алертов.
