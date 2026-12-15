# Контракт 1: CleanerHAL, 3-модульный Sim-to-Real, ресурсы и границы Swarm

## 1. Общий интерфейс `adapters/base.py` (3-модульный Sim-to-Real)
Файл `adapters/base.py` зафиксирован и реализует архитектуру `docs/concept_sketch.jpg` + сменные модули (`robots/cleanbot_s1.json`):
- `AttachmentType`: `snow_plow_auger` (приоритет №1, зима/улица) | `indoor_vacuum` (модуль №2, кампус/внутри)
- `CleaningMode`: `idle` | `snow_plow` | `snow_blower` | `vacuum_eco` | `vacuum_turbo` | `turbo`
- `RobotPose(x, y, yaw_deg)`
- `ResourceState`: `battery_pct`, `voltage_v`, `remaining_min`, `charging`, `snow_cleared_m3`, `snow_pushed_kg`, `blade_snow_load_pct`, `sensor_occlusion_pct`, `sensor_heater_active`, `hopper_fill_pct`, `hopper_collected_kg`, `uses_hopper`.
- `ModuleStatus` — аппаратный **interlock** трёх независимых модулей:
  - **Чёрный (`DriveBase`):** `drive_base_moving` (`|vx| > 0.03` или `|wz| > 0.05`), `drive_base_ok`.
  - **Красный (`PerceptionDeck`):** `perception_analyzing` (при движении/сканировании), `perception_ok`, `perception_snow_fouled` (`True` при залеплении оптики мокрым снегом `>= 45%`).
  - **Фиолетовый (`CleaningAttachment`):** `attachment_type`, `attachment_coupled`, `attachment_interlock_ok` (`True` строго при `drive_base_moving and attachment_coupled and mode != idle and not estop_active`), `attachment_active`.
- `CleanerTelemetry`, `NavigationResult`, `ServiceActionResult`, `CapturedFrame`.

## 2. Реализации HAL
1. `adapters/resource_sim.py::ResourceSimulator`:
   - Расход батареи (повышенный при толкании/отбрасывании тяжёлого мокрого снега и на холоде).
   - **Зимний режим (`snow_plow_auger`):** накопление `snow_cleared_m3`, `snow_pushed_kg`, нагрузка на отвал `blade_snow_load_pct` (сбрасывается при выгрузке у края/зоны отвала), плюс реалистичное **нарастание `sensor_occlusion_pct`** при проходе по мокрому снегу `wet_snow` и очистка через `activate_sensor_heater(True)` или оттайку на базе!
   - **Кампусный режим (`indoor_vacuum`):** наполнение бункера `hopper_fill_pct` / `hopper_collected_kg`, автовозврат при `hopper >= 95%`.
   - Возврат на станцию при `battery <= 20%`, `hopper >= 95%` (в кампусе) или критическом залеплении датчиков, не снятом обогревом.
2. `adapters/mock_cleaner.py::MockCleanerAdapter`:
   - Полностью автономный стенд для обеих локаций (`street_plaza` зима по умолчанию, `campus_hall` кампус) без GPU.
   - Управляет сменным модулем, LiDAR (90 лучей), пешеходом, расчисткой снега / сбором мусора, налипанием мокрого снега на камеру, сервисным циклом на базе, всеми 7 демо-сценариями и кадрами из `sim/debris_simulator.py`.
3. `adapters/sim_cleaner.py::SimCleanerAdapter`:
   - Подключение к живому Isaac Sim 6.1 (`:8227` + камера `:8765`), управление 4WD шасси, шнеком/отвалом/желобом или щётками, LED, расчисткой 3D-снега до брусчатки и сбором мусора.
4. `adapters/real_cleaner.py::RealCleanerAdapter`:
   - Sim-to-Real каркас на ROS 2 / CAN топиках из `robots/cleanbot_s1.json` (`/base/cmd_vel`, `/base/odom`, `/perception/scan`, `/perception/sensor_health`, `/attachment/snow/cmd`, `/attachment/vacuum/cmd`), покрытый dry-run тестами.

## 3. Планировщик покрытия и безопасности (`planner/`)
- `planner/coverage_planner.py`:
  - Читает `sites/<site_id>/site.json` (`zones`, `static_obstacles`, `dock_station`, `snow_dump_zones`).
  - Разбивает зоны на сетку (`0.75 м` для снега, `0.60 м` для пылесоса — по `robots/cleanbot_s1.json`), строит змейку + кромки, в зимнем режиме вычисляет оптимальный угол желоба выброса `chute_angle_deg` в сторону ближайшей обочины / `snow_dump_zones` (не кидая снег обратно на уже расчищенное!).
  - Хранит индекс неубранной клетки для точного возобновления после зарядки/оттайки/сброса бункера.
- `planner/obstacle_avoidance.py`: A* маршрутизация по сетке проходимости, возврат на базу, локальный объезд препятствий (`large_obstacle`, `wet_hazard` в кампусе).
- `planner/safety_supervisor.py`: стоп перед пешеходом `< 1.2 м`, ожидание `8.0 с`, перестроение, реакция на залепление датчиков `sensor_occlusion_pct >= 45%`, E-STOP watchdog.

## 4. Строгие границы владения файлами (Swarm)

| Воркер | Владение файлами и каталогами |
| :--- | :--- |
| **`assets-scene-robot`** | `tools/blender/`, `tools/isaac/`, `assets/`, `scenes/`, `tests/test_scenes_usd.py`, `reports/scene_preview/` |
| **`cv-planner`** | `cv/`, `sim/`, `planner/`, `tests/test_cv_no_truth_leak.py`, `tests/test_cv_pipeline.py`, `tests/test_coverage_planner.py`, `reports/cv_eval/` |
| **`backend-mission`** | `backend/`, `mission/`, `adapters/resource_sim.py`, `adapters/mock_cleaner.py`, `adapters/sim_cleaner.py`, `adapters/real_cleaner.py`, `launcher.py`, `Cleaner_Mock_Start.bat`, `Cleaner_Full_3D_Start.bat`, `tests/test_backend_api.py`, `tests/test_mission_fsm.py`, `tests/test_demo_scenarios.py`, `tests/test_hal_and_resources.py` |
| **`frontend-scada`** | `frontend/` (React 18 + TS + Vite + Tailwind + Recharts + 60 FPS Canvas + сборка `frontend/dist/`) |
| **`qa-integrator`** | Слияние всех веток в `main`, `unittest`, Chrome DevTools QA `1440×900`, опциональный живой прогон в Isaac Sim 6.1 (единолично!), `README.md`, `docs/DEMO_RUNBOOK.md`, `reports/final_verification/` |

> **Запрещено менять без координатора:** `adapters/base.py`, `robots/cleanbot_s1.json`, `sites/*/site.json`, `docs/contracts/*.md`.
