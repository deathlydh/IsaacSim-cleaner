# Контракт 3: 16-состояний FSM, БД SQLite WAL, REST API, WebSocket и 7 демо-сценариев

## 1. Конечный автомат миссии (`mission/fsm.py` — 16 состояний)
1. `created` — Создана
2. `awaiting_manual_start` — Ожидает запуска
3. `preparing` — Подготовка и проверка 3 модулей (Гусеничная база / RTK+LiDAR / Навеска)
4. `running` — Выполняется уборка
5. `spot_cleaning` — Усиленный проход (`turbo`)
6. `sensor_deicing` — Обогрев и очистка оптики от мокрого снега
7. `paused` — Приостановлена
8. `waiting_for_clear_path` — Ожидает освобождения пути (пешеход / радарная зона)
9. `returning_to_station` — Возвращается на беспроводную плиту / станцию
10. `servicing` — Обслуживание на базе (беспроводная зарядка / оттайка / сброс бункера)
11. `resuming_unfinished` — Возвращается к неубранному участку
12. `intervention_required` — Требуется вмешательство диспетчера
13. `cancelled` — Отменена
14. `completed_success` — Уборка завершена успешно
15. `completed_with_warnings` — Завершена с замечаниями (наледь / препятствия / лужа)
16. `completed_with_error` — Завершена с ошибкой

## 2. Единая БД SQLite 3 (WAL mode, `data/cleaner.db`)
Слой доступа — строго `backend/database.py::DataService`:
1. `users` (`id`, `username`, `display_name`, `role`, `is_active`, `created_at`)
2. `sites` (`id` PK: `street_plaza`|`campus_hall`, `name`, `environment`, `season`, `attachment_type`, `width_m`, `height_m`, `dock_x`, `dock_y`, `dock_yaw_deg`, `uses_hopper`, `is_active`)
3. `zones` (`id` PK, `site_id` FK, `code`, `name`, `default_mode`, `priority`, `area_m2`, `polygon_json`, `enabled`, `order_index`)
4. `missions` (`id`, `site_id`, `season`, `attachment_type`, `name`, `status`, `adapter_mode`, `scenario_name`, `seed`, `cleaning_mode`, `started_by`, `created_at`, `started_at`, `finished_at`, `total_cells`, `cleaned_cells`, `skipped_cells`, `cleaned_area_m2`, `coverage_pct`, `snow_cleared_m3`, `collected_items`, `collected_kg`, `service_cycles`, `summary_json`)
5. `coverage_cells` (`id`, `mission_id` FK, `zone_id`, `cell_index`, `gx`, `gy`, `x`, `y`, `status`: `pending`|`cleaned`|`skipped_obstacle`|`ice_flagged`|`spot_turbo`, `passes`, `cleaned_at`)
6. `incidents` (`id`, `client_event_id` UNIQUE, `mission_id` FK, `site_id`, `zone_id`, `target_id`, `kind`: `dry_snow`|`wet_snow`|`ice_patch`|`leaves`|`dry_trash`|`wet_hazard`|`large_obstacle`|`sensor_snow_fouled`, `action_taken`: `cleared_blower`|`cleared_plow`|`blown_leaves`|`vacuumed`|`heater_cleared`|`flagged_ice`|`bypassed`|`alerted`, `x`, `y`, `confidence`, `before_score`, `after_score`, `before_image_url`, `after_image_url`, `annotated_image_url`, `operator_status`, `operator_note`, `created_at`)
7. `service_cycles` (`id`, `mission_id` FK, `trigger_reason`: `low_battery`|`sensor_fouled`|`hopper_full`|`manual`|`mission_end`, `battery_before`, `battery_after`, `hopper_before`, `hopper_after`, `occlusion_before`, `occlusion_after`, `started_at`, `finished_at`)
8. `events` (`id`, `client_event_id` UNIQUE, `mission_id`, `zone_id`, `category`, `severity`, `code`, `message`, `payload_json`, `actor`, `created_at`)
9. `system_settings` (`key` PK, `value_json`, `updated_at`, `updated_by`)

`backend/seed.py` предзаполняет обе локации (**`street_plaza` + `winter` активна по умолчанию!**), 8 зон и **3 исторические смены** (зима: снег, осень: листодув, кампус: пылесос с реальными CV-снимками «до/после»).

## 3. REST API (`/api/v1`)
- `GET /api/v1/system/status` — бэкенд, CV, Isaac Sim (`:8227`), `active_mode`, `active_site_id`, `active_season` (`winter`|`autumn`|`indoor`), `active_attachment_type` (`snow_blower_plow`|`leaf_blower`|`indoor_vacuum`), активный пользователь, `outbox_pending`.
- `POST /api/v1/system/mode` — `{"mode": "mock" | "isaac" | "real_cleanbot"}`
- `POST /api/v1/system/site` — `{"site_id": "street_plaza" | "campus_hall", "season": "winter" | "autumn" | "indoor"}` (автоматически подключает соответствующий фиолетовый модуль!).
- `POST /api/v1/system/attachment` — `{"attachment_type": "snow_blower_plow" | "leaf_blower" | "indoor_vacuum"}`
- `POST /api/v1/system/isaac/probe` / `POST /api/v1/system/lighting` (`day`|`dusk`|`night`)
- `GET /api/v1/map?site_id=...&season=...` — геометрия, 4 зоны, препятствия, `snow_dump_zones`, беспроводная плита, сетка покрытия, активные сугробы/листья/мусор, теплокарта.
- `GET /api/v1/zones?site_id=...` / `PUT /api/v1/zones/config`
- `GET /api/v1/missions` / `GET /api/v1/missions/{id}` / `POST /api/v1/missions`
- `POST /api/v1/missions/{id}/start | pause | resume | cancel | return-to-station | safe-stop`
- `POST /api/v1/robot/safe-stop` / `POST /api/v1/robot/clear-estop` / `POST /api/v1/robot/teleop`
- `POST /api/v1/robot/cleaning-mode` — `{"mode": "...", "chute_angle_deg": 45.0, "throw_distance_m": 6.0}`
- `POST /api/v1/robot/sensor-heater` — `{"enabled": true}`
- `GET /api/v1/incidents` / `PATCH /api/v1/incidents/{id}/review` / `GET /api/v1/events`
- `GET /api/v1/camera/stream?overlay=1&camera=front|floor` / `GET /api/v1/camera/latest.jpg` / `GET /api/v1/media/{subpath:path}`
- `GET /api/v1/reports/mission/{id}` / `/pdf` / `/csv`
- `GET /api/v1/settings` / `PUT /api/v1/settings`
- `GET /api/v1/demo/scenarios` / `POST /api/v1/demo/trigger` / `POST /api/v1/demo/reset`

### 7 демо-сценариев в 1 клик (всесезонность Yarbo Core + приоритет Зима!)
| ID сценария | Пресет / Модуль | Название в UI | Поведение |
| :--- | :--- | :--- | :--- |
| `winter_snow_clear` | `street_plaza` · Зима · Снегоуборщик | **Зимняя снегоуборка (Шнек 12 м + Отвал)** | Гусеничный проход змейкой, умный поворот желоба к обочине, расчистка сугробов до брусчатки, парковка на беспроводную плиту |
| `wet_snow_sensor_fouling` | `street_plaza` · Зима · Снегоуборщик | **Налипание мокрого снега на датчики** | Тяжёлый мокрый снег залепляет оптику (`>=45%`) → CV фиксирует деградацию → `sensor_deicing` (обогрев оптики) или оттайка на тёплой плите → доуборка |
| `low_battery_wireless_pad` | Любой | **Низкий заряд (≤20%) → Беспроводная плита → Доуборка** | Разряд на холоде → автовозврат на беспроводную зарядную плиту → заряд до 85% → продолжение с первой неубранной клетки |
| `pedestrian_radar_interlock` | Любой | **Пешеход + Радар 2 м / Interlock шнека** | 101-суставный пешеход выходит перед роботом → безопасный стоп (`<1.2 м`), шнек/турбина/щётки мгновенно останавливаются по **interlock** → ожидание → объезд |
| `autumn_leaf_blower_swap` | `street_plaza` · Осень · Листодув | **Осень: смена модуля на Листодув (305 км/ч)** | Мгновенное переключение на осенний пресет + фиолетовый листодув → сгон ковров листвы в зоны сбора `DUMP_SOUTH`/`DUMP_NORTH` |
| `campus_vacuum_swap` | `campus_hall` · Кампус · Пылесос | **Кампус: смена на Пылесос + Лужа + Бункер 95%** | Переключение на крытый кампус (LiDAR SLAM без GPS) → объезд талой лужи (`wet_hazard`) и рюкзака → бункер 95% → сброс на базе → доуборка |
| `night_snow_and_estop` | `street_plaza` · Зима · Снегоуборщик | **Ночная уборка (LED-фары/фонари) + E-STOP + Teleop** | Свет `day` → `dusk` → `night`, проверка E-STOP (мгновенный стоп гусениц и шнека), снятие блокировки и ручной Teleop |

## 4. WebSocket протоколы
- **`WS /ws/telemetry` (~10 Гц):**
```json
{
  "ts": "2026-12-15T10:30:00.123Z",
  "site_id": "street_plaza",
  "season": "winter",
  "attachment_type": "snow_blower_plow",
  "lighting": "day",
  "mission_id": 3,
  "mission_state": "running",
  "mission_state_ru": "Выполняется уборка",
  "robot": {
    "pose": {"x": -4.2, "y": 1.5, "yaw_deg": 0.0},
    "vx": 0.40,
    "wz": 0.0,
    "cleaning_mode": "snow_blower",
    "auger_active": true,
    "plow_down": true,
    "chute_angle_deg": 45.0,
    "throw_distance_m": 7.5,
    "blower_active": false,
    "brushes_active": false,
    "led_color": "violet",
    "modules": {
      "drive_base_moving": true,
      "drive_base_ok": true,
      "rtk_fix_ok": true,
      "perception_analyzing": true,
      "perception_ok": true,
      "perception_snow_fouled": false,
      "attachment_type": "snow_blower_plow",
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
    "remaining_min": 88.0,
    "charging": false,
    "wireless_pad_locked": false,
    "snow_cleared_m3": 14.8,
    "snow_pushed_kg": 2960.0,
    "blade_snow_load_pct": 34.0,
    "leaves_cleared_m2": 0.0,
    "airflow_kmh": 0.0,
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
    "cleaned_cells": 324,
    "total_cells": 924,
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
- **`WS /ws/events`:** события миссии, CV, налипания снега, смены модулей, возвратов на плиту и алертов.
