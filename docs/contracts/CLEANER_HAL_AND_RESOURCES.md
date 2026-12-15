# Контракт 1: CleanerHAL, 3-модульный гусеничный Sim-to-Real, ресурсы и границы Swarm

## 1. Общий интерфейс `adapters/base.py`
Файл `adapters/base.py` зафиксирован и реализует гусеничную 3-модульную архитектуру в стиле **Yarbo Core**:
- `AttachmentType`: `snow_blower_plow` (зима/улица, приоритет №1) | `leaf_blower` (осень/улица) | `indoor_vacuum` (кампус/внутри)
- `SeasonPreset`: `winter` | `autumn` | `indoor`
- `CleaningMode`: `idle` | `snow_blower` | `snow_plow` | `leaf_blow` | `vacuum_eco` | `vacuum_turbo` | `turbo`
- `RobotPose(x, y, yaw_deg)`
- `ResourceState`: `battery_pct`, `voltage_v`, `remaining_min`, `charging`, `wireless_pad_locked`, `snow_cleared_m3`, `snow_pushed_kg`, `blade_snow_load_pct`, `leaves_cleared_m2`, `airflow_kmh`, `sensor_occlusion_pct`, `sensor_heater_active`, `hopper_fill_pct`, `hopper_collected_kg`, `uses_hopper`.
- `ModuleStatus` — аппаратный **interlock** трёх модулей:
  - **Чёрная гусеничная база (`DriveBase`):** `drive_base_moving` (`|vx| > 0.03` или `|wz| > 0.05`), `drive_base_ok`.
  - **Красный аналитический блок (`PerceptionDeck`):** `rtk_fix_ok`, `perception_analyzing`, `perception_ok`, `perception_snow_fouled` (`sensor_occlusion_pct >= 45%`).
  - **Фиолетовый передний модуль (`CleaningAttachment`):** `attachment_type`, `attachment_coupled`, `attachment_interlock_ok` (`drive_base_moving and attachment_coupled and mode != idle and not estop_active`), `attachment_active`.
- `CleanerTelemetry` — дополнительно содержит `season`, `chute_angle_deg`, `throw_distance_m` (`2..12 м`), `auger_active`, `plow_down`, `blower_active`, `brushes_active`.

## 2. Реализации HAL
1. `adapters/resource_sim.py::ResourceSimulator`:
   - Расход батареи (повышенный при мокром снеге и максимальном потоке воздуха).
   - **Зима (`snow_blower_plow`):** накопление `snow_cleared_m3`, `snow_pushed_kg`, нагрузка на отвал `blade_snow_load_pct`, **нарастание `sensor_occlusion_pct`** на мокром снегу + очистка через `activate_sensor_heater(True)` или оттайку на беспроводной плите.
   - **Осень (`leaf_blower`):** расчёт `leaves_cleared_m2` и `airflow_kmh` (до `305 км/ч` в `turbo`).
   - **Кампус (`indoor_vacuum`):** наполнение бункера `hopper_fill_pct` / `hopper_collected_kg`, возврат при `>= 95%`.
   - Возврат на беспроводную плиту / базу при `battery <= 20%`, `hopper >= 95%` (кампус) или неустранённом залеплении датчиков.
2. `adapters/mock_cleaner.py::MockCleanerAdapter`:
   - Полностью автономный стенд для всех 3 пресетов (`street_plaza`+`winter` по умолчанию, `street_plaza`+`autumn`, `campus_hall`+`indoor`) без GPU.
3. `adapters/sim_cleaner.py::SimCleanerAdapter`:
   - Подключение к живому Isaac Sim 6.1 (`:8227` + камера `:8765`), управление гусеничной базой, шнеком/желобом/отвалом, раструбом листодува, щётками пылесоса, LED, расчисткой 3D-снега/листвы/мусора.
4. `adapters/real_cleaner.py::RealCleanerAdapter`:
   - Sim-to-Real каркас на ROS 2 / CAN топиках из `robots/cleanbot_s1.json` (`/base/cmd_vel`, `/base/odom`, `/perception/rtk_fix`, `/perception/scan`, `/attachment/snow/cmd`, `/attachment/blower/cmd`, `/attachment/vacuum/cmd`), покрытый dry-run тестами.

## 3. Планировщик покрытия и безопасности (`planner/`)
- `planner/coverage_planner.py`:
  - Читает `sites/<site_id>/site.json` (`zones`, `static_obstacles`, `dock_station`, `snow_dump_zones`).
  - Сетка покрытия по модулю (`0.75 м` снег, `0.85 м` листодув, `0.60 м` пылесос), змейка + кромки.
  - Для снега и листодува динамически рассчитывает угол (`chute_angle_deg` `-75°..+75°`) и дальность выброса (`throw_distance_m` `2..12 м`) в сторону ближайшего `snow_dump_zones` / обочины, не засыпая расчищенные дорожки!
  - Сохраняет индекс неубранной клетки для точного возобновления после обслуживания.
- `planner/obstacle_avoidance.py`: A* маршрутизация, возврат на беспроводную плиту, локальный объезд препятствий (`large_obstacle`, `wet_hazard` в кампусе).
- `planner/safety_supervisor.py`: радарная зона безопасности Yarbo (предупреждение `2.0 м` спереди / `10.0 м` сбоку, жёсткий стоп `< 1.2 м` перед пешеходом, ожидание `8.0 с`, перестроение), реакция на `sensor_occlusion_pct >= 45%`, E-STOP watchdog.

## 4. Строгие границы владения файлами (Swarm)

| Воркер | Владение файлами и каталогами |
| :--- | :--- |
| **`assets-scene-robot`** | `tools/blender/`, `tools/isaac/`, `assets/`, `scenes/`, `tests/test_scenes_usd.py`, `reports/scene_preview/` |
| **`cv-planner`** | `cv/`, `sim/`, `planner/`, `tests/test_cv_no_truth_leak.py`, `tests/test_cv_pipeline.py`, `tests/test_coverage_planner.py`, `reports/cv_eval/` |
| **`backend-mission`** | `backend/`, `mission/`, `adapters/resource_sim.py`, `adapters/mock_cleaner.py`, `adapters/sim_cleaner.py`, `adapters/real_cleaner.py`, `launcher.py`, `Cleaner_Mock_Start.bat`, `Cleaner_Full_3D_Start.bat`, `tests/test_backend_api.py`, `tests/test_mission_fsm.py`, `tests/test_demo_scenarios.py`, `tests/test_hal_and_resources.py` |
| **`frontend-scada`** | `frontend/` (React 18 + TS + Vite + Tailwind + Recharts + 60 FPS Canvas + сборка `frontend/dist/`) |
| **`qa-integrator`** | Слияние всех веток в `main`, `unittest`, Chrome DevTools QA `1440×900`, опциональный живой прогон в Isaac Sim 6.1 (единолично!), `README.md`, `docs/DEMO_RUNBOOK.md`, `reports/final_verification/` |

> **Запрещено менять без координатора:** `adapters/base.py`, `robots/cleanbot_s1.json`, `sites/*/site.json`, `docs/contracts/*.md`.
