# Контракт 1: CleanerHAL, симулятор ресурсов и границы владения Swarm

## 1. Общий интерфейс `adapters/base.py` (3-модульный Sim-to-Real)
Файл `adapters/base.py` уже зафиксирован в начальном коммите и отражает 3 независимых аппаратных модуля из `docs/concept_sketch.jpg` и `robots/cleanbot_s1.json`:
- `CleaningMode`: `idle` | `dry` | `wet` | `turbo`
- `RobotPose(x, y, yaw_deg)`
- `ResourceState(battery_pct, voltage_v, remaining_min, charging, hopper_fill_pct, hopper_collected_kg, clean_water_pct, dirty_water_pct, water_enabled)`
- `ModuleStatus(drive_base_moving, drive_base_ok, perception_analyzing, perception_ok, attachment_coupled, attachment_interlock_ok, attachment_cleaning)` — реализует аппаратный interlock:
  - **Чёрный (`DriveBase`)** едет (`|vx| > 0.03` или `|wz| > 0.05`);
  - **Фиолетовый (`CleaningAttachment`)** чистит только при `drive_base_moving=True`, `attachment_coupled=True`, `mode != idle` и `not estop_active`;
  - **Красный (`PerceptionDeck`)** ведёт анализ при движении/сканировании.
- `CleanerTelemetry(...)` — включает `site_id`, `resources`, `modules`, `cleaning_mode`, `brushes_active`, `squeegee_down`, `led_color`, `servicing`, `service_stage`, `lidar_points`, `active_path`, `cleaned_area_m2`, `coverage_pct`.
- `NavigationResult(status, final_pose, duration_s, rerouted, collected_debris_ids, error_code, error_message)`
- `ServiceActionResult(ok, battery_pct, hopper_fill_pct, clean_water_pct, dirty_water_pct, duration_s, message)`
- `CapturedFrame(image_rgb, width, height, timestamp_utc, source, camera_role, site_id, lighting, pose, zone_id)`

## 2. Реализации HAL
1. `adapters/resource_sim.py::ResourceSimulator`:
   - Моделирует расход батареи (выше в `wet`/`turbo`), наполнение бункера (при проходе по клеткам + сборе объектов мусора), расход чистой и наполнение грязной воды (только если `water_enabled=True` и режим `wet`/`turbo`).
   - Пороги возврата из `robots/cleanbot_s1.json`: `battery ≤ 20%`, `hopper ≥ 95%`, `clean_water ≤ 10%`, `dirty_water ≥ 95%`.
   - Поддерживает ускоренный коэффициент для 1-клик демо (`time_scale`), чтобы возврат/обслуживание на станции красиво проходили за 6–12 с.
2. `adapters/mock_cleaner.py::MockCleanerAdapter`:
   - Полностью автономный стенд для обеих локаций (`campus_hall`, `street_plaza`) без GPU и Isaac Sim.
   - Движется по точкам планировщика покрытия, моделирует 90-лучевой LiDAR, живого пешехода, сбор мусора с обновлением карты покрытия, сервисный цикл на станции, инъекцию всех 7 демо-сценариев и выдачу реальных RGB-кадров пола через `sim/debris_simulator.py`.
3. `adapters/sim_cleaner.py::SimCleanerAdapter`:
   - Подключение к живому Isaac Sim 6.1 через `TcpKitClient` (`127.0.0.1:8227`) и HTTP-поток камеры (`127.0.0.1:8765`), по образцу `D:\go2-inspection\adapters\sim_go2.py`.
   - Управляет колёсной платформой `CleanBot S1`, вращением щёток, опусканием скребка, LED-полосой, скрытием собранного 3D-мусора и появлением влажного следа на session layer.
   - Никогда не подключается к Isaac Sim в `__init__` — корректно возвращает `connected=False` офлайн.
4. `adapters/real_cleaner.py::RealCleanerAdapter`:
   - Sim-to-Real каркас (ROS 2 `/cmd_vel`, `/odom`, `/scan`, `/cleaner/deck_cmd`, `/cleaner/resources`, аппаратный watchdog и E-STOP), покрытый dry-run юнит-тестами.

## 3. Планировщик покрытия и безопасности (`planner/`)
- `planner/coverage_planner.py`:
  - Читает `sites/<site_id>/site.json` (границы локации, зоны уборки, статические препятствия, док-станцию).
  - Разбивает каждую включённую зону на сетку клеток `0.50 × 0.50 м`, исключая клетки препятствий + буфер радиуса робота (`0.48 м`).
  - Строит маршрут **змейкой (boustrophedon)** + проход вдоль периметра; хранит состояние каждой клетки (`pending` | `cleaned` | `skipped_obstacle` | `spot_turbo`) и индекс следующей неубранной клетки для точного возобновления после обслуживания на базе.
  - Вычисляет `cleaned_area_m2` и `coverage_pct`.
- `planner/obstacle_avoidance.py`:
  - A* маршрутизация на сетке проходимости (транзит между зонами, возврат на док-станцию, локальный объезд динамических/крупных препятствий).
- `planner/safety_supervisor.py`:
  - Стоп при сближении с пешеходом/препятствием `< 1.2 м`, ожидание до `8.0 с`, затем флаг `reroute_required`; аппаратный/программный E-STOP watchdog.

## 4. Строгие границы владения файлами (Swarm)
Чтобы ветки воркеров мёржились без конфликтов, каждый воркер редактирует **только свои** файлы:

| Воркер | Владение файлами и каталогами |
| :--- | :--- |
| **`assets-scene-robot`** | `tools/blender/`, `tools/isaac/`, `assets/`, `scenes/`, `tests/test_scenes_usd.py`, `reports/scene_preview/` *(читает `robots/cleanbot_s1.json` и `sites/*/site.json`, НЕ трогает `adapters/`, `backend/`, `frontend/`, `cv/`)* |
| **`cv-planner`** | `cv/`, `sim/`, `planner/`, `tests/test_cv_no_truth_leak.py`, `tests/test_cv_pipeline.py`, `tests/test_coverage_planner.py`, `reports/cv_eval/` |
| **`backend-mission`** | `backend/`, `mission/`, `adapters/resource_sim.py`, `adapters/mock_cleaner.py`, `adapters/sim_cleaner.py`, `adapters/real_cleaner.py`, `launcher.py`, `Cleaner_Mock_Start.bat`, `Cleaner_Full_3D_Start.bat`, `tests/test_backend_api.py`, `tests/test_mission_fsm.py`, `tests/test_demo_scenarios.py`, `tests/test_hal_and_resources.py` |
| **`frontend-scada`** | `frontend/` (React 18 + TS + Vite + Tailwind + Recharts + 60 FPS Canvas + сборка `frontend/dist/`) |
| **`qa-integrator`** | Слияние всех веток в `main`, финальный сквозной прогон `unittest`, Chrome DevTools QA `1440×900`, опциональный живой прогон в Isaac Sim 6.1 (единолично!), `README.md`, `docs/DEMO_RUNBOOK.md`, `reports/final_verification/` |

> **Запрещено менять без координатора:** `adapters/base.py`, `robots/cleanbot_s1.json`, `sites/*/site.json`, `docs/contracts/*.md`.
