# CleanBot S1 — Модульный автономный снегоуборщик и уборщик кампуса (NVIDIA Isaac Sim 6.1)

<table>
  <tr>
    <td width="50%" align="center">
      <b>Полевой прототип V1 (основной эталон)</b><br/>
      <img src="docs/concept_render_proto.jpg" alt="CleanBot S1 — полевой прототип V1" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>Целевой серийный образ V2</b><br/>
      <img src="docs/concept_render.jpg" alt="CleanBot S1 — целевой коммерческий образ V2" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>3D-сборка Blender 5.0 · Зима (Отвал + Шнекоротор)</b><br/>
      <img src="reports/scene_preview/cleanbot_snow_views.png" alt="CleanBot S1 — 3D снегоуборочный модуль" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>3D-сборка Blender 5.0 · Кампус (Пылесос + Бункер 35 л)</b><br/>
      <img src="reports/scene_preview/cleanbot_vacuum_views.png" alt="CleanBot S1 — 3D модуль пылесоса" width="100%" />
    </td>
  </tr>
</table>

**CleanBot S1** — Sim-to-Real цифровой двойник **полноразмерного 3-модульного автономного робота (`1.42 × 0.92 × 1.04 м`, колёса `d = 38 см`)** для **зимней уборки снега на улице (приоритет №1)** и **сухой уборки помещений кампуса сменным модулем пылесоса (модуль №2)**.

---

## 1. 3-модульная Sim-to-Real архитектура (с аппаратным Interlock)

Все габариты, узлы сцепки, правила безопасности и ROS 2 / CAN топики заданы в единой спецификации [`robots/cleanbot_s1.json`](robots/cleanbot_s1.json) и общем интерфейсе [`adapters/base.py`](adapters/base.py):

1. **Чёрный модуль (`DriveBase` — `/World/Robot/DriveBase`):**
   - 4WD CAD-ровер (**Clearpath Husky / Jackal** в Isaac Sim с высокодетализированным офлайн-шасси из Blender 5.0 `assets/meshes/drive_base_shell.usdc` на алюминиевом профиле 40×40, колёсами `d = 38 см` с зимними цепями и жёлто-красным грибком **E-STOP**).
   - Задача — **ехать** (`/base/cmd_vel`, `/base/odom`, `/base/battery_state`, `/base/estop`).
2. **Красный верхний модуль (`PerceptionDeck` — `/World/Robot/PerceptionDeck`):**
   - Защищённый сенсорно-вычислительный блок поверх шасси: 360° LiDAR (`90` лучей в телеметрии), фронтальная (`1280×720`, `-22°`) и напольная (`1280×720`, `-50°`) камеры с обогревом оптики, IMU, RTK-антенна, LED-статус и маяк.
   - Задача — **анализировать при движении** и отслеживать **налипание мокрого снега на оптику (`sensor_occlusion_pct`, порог `>= 45%`)** с автоматическим включением обогрева или возвратом на тёплую станцию.
3. **Фиолетовый сменный передний Г-образный модуль (`CleaningAttachment` — `/World/Robot/CleaningAttachment`):**
   - Устанавливается на переднюю быстросъёмную силовую сцепку; работает **строго по аппаратному interlock** (`drive_base_moving and attachment_coupled and mode != "idle" and not estop_active`):
   - **Конфигурация А (Приоритет №1 — Зима / Улица `street_plaza`, 40×28 м):** **`snow_plow_auger`** — металлический ковш-отвал (`0.92 м`) + зубчатый спиральный шнекоротор (`180/260 RPM`) + поворотный желоб выброса (`-75°..+75°`) на зоны отвала снега, **БЕЗ вакуума**.
   - **Конфигурация Б (Модуль №2 — Кампус / Внутри `campus_hall`, 32×24 м):** **`indoor_vacuum`** — боковые щётки (`0.76 м`) + сухой вакуум + вертикальный бункер `35 л` с автосбросом на станции (`>= 95%`) и защитой сухого фильтра от луж (`wet_hazard`).

### Слот под кастомные 3D-модели (`.glb`)
Сборщик [`tools/isaac/build_cleanbot.py`](tools/isaac/build_cleanbot.py) автоматически проверяет пути `custom_glb_overrides` из `robots/cleanbot_s1.json`:
- `assets/meshes/custom_drive_base.glb`
- `assets/meshes/custom_perception_deck.glb`
- `assets/meshes/custom_snow_module.glb`
- `assets/meshes/custom_vacuum_module.glb`

Если файл присутствует, он подставляется автоматически вместо базового `.usdc`-меша.

---

## 2. Быстрый старт (честный запуск в 1 клик)

Никаких ручных терминальных команд и `isaacsim_send.py` не требуется — оба режима запускаются **одним двойным кликом** из корня репозитория:

### Вариант А — Автономный Mock-стенд в 1 клик (0 GPU, готов сразу)
Двойной клик по **`Cleaner_Mock_Start.bat`** (чистый Mock-режим без запуска Isaac Sim):
- Проверяет Python-зависимости, поднимает FastAPI + WebSocket (`10 Гц`) на **`http://127.0.0.1:8000`**, предзаполняет БД SQLite WAL (`street_plaza` активна по умолчанию + 2 исторические смены с реальными CV-снимками «До / После») и сразу открывает SCADA-пульт в браузере.

### Вариант Б — Полный 3D-режим NVIDIA Isaac Sim 6.1 в 1 клик
Двойной клик по **`Cleaner_Full_3D_Start.bat`** — **один клик запускает и 3D Isaac Sim 6.1, и SCADA-пульт с автопереключением**:
1. Скрипт быстро проверяет TCP-мост `127.0.0.1:8227`. Если Isaac Sim 6.1 ещё не открыт, в отдельном окне автоматически запускается **`start_cleaner_3d.bat`** (поднимает NVIDIA Isaac Sim 6.1 с `python_server` на `:8226` и через `--exec tools/isaac/run_in_kit.py` автоматически загружает `scenes/street_plaza.usda`, подключает RTX-камеры и стартует `LiveCleanerController` на `:8227` + HTTP-камеру на `:8765`).
2. Без ожидания загрузки 3D-вьюпорта сразу стартует **`python launcher.py --auto-isaac`** и открывает отзывчивый SCADA-пульт на **`http://localhost:8000`** (никакого ожидания на чёрной консоли!).
3. Как только сцена в Isaac Sim 6.1 прогрузится и `:8227` ответит на `ping`, фоновый наблюдатель (`auto_isaac_watching`) **автоматически переключит SCADA из Mock в `Isaac Sim 3D`**, синхронизирует активную локацию/модуль и отправит событие **`ISAAC_AUTO_CONNECTED`** по WebSocket — **ноль дополнительных кликов**.
4. Если оператор вручную переключится обратно в `Mock-стенд` в верхнем баре SCADA, наблюдатель сохранит выбор и не будет переключать режим принудительно.

<details>
<summary><b>Для разработчиков:</b> раздельный запуск 3D-сцены, выбор <code>campus_hall</code>, кастомный путь Isaac Sim и отладка через <code>:8226</code></summary>

- **Отдельный запуск только Isaac Sim 6.1 (без SCADA):** двойной клик по `start_cleaner_3d.bat` (по умолчанию открывает `scenes/street_plaza.usda`) или из PowerShell `.\start_cleaner_3d.bat campus_hall` для стартового открытия интерьера кампуса.
- **Нестандартный путь установки Isaac Sim:** создайте рядом с `.bat`-файлами необязательный файл `cleaner.local.bat` со строкой `set "CLEANER_ISAAC_DIR=E:\path\to\isaacsim"` (по умолчанию `D:\isaacsim`).
- **Порты без коллизий:** `python_server` Kit закреплён на `127.0.0.1:8226`, `LiveCleanerController` — на `127.0.0.1:8227`, HTTP-камера — на `127.0.0.1:8765`. При необходимости ручной отправки скрипта в уже запущенный Kit используйте:
  ```powershell
  python D:\isaacsim\skills\isaac-sim-remote\scripts\isaacsim_send.py --port 8226 --file D:\IsaacSim-cleaner\tools\isaac\start_cleaner.py
  ```
- **Запуск бэкенда из PowerShell:** `python launcher.py --mode mock` (чистый Mock) или `python launcher.py --auto-isaac` (Mock с автоподхватом `:8227`).

</details>

Подробный сценарий демонстрации всех 7 демо-сценариев, ручного управления, отчётов и 3D-прогона см. в **[`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md)**.

---

## 3. Архитектура и состав репозитория

| Каталог / файл | Назначение |
| :--- | :--- |
| `adapters/` | Общий контракт `CleanerHAL` (`base.py`), `ResourceSimulator` (`resource_sim.py`), `MockCleanerAdapter`, `SimCleanerAdapter` (`:8227`/`:8765`), `RealCleanerAdapter` (ROS 2 / CAN dry-run). |
| `planner/` | Планировщик покрытия `CoveragePlanner` (змейка boustrophedon, сетка `0.75 м` / `0.60 м`, расчёт угла желоба выброса), A* маршрутизация `ObstacleAvoider`, `SafetySupervisor` (пешеход `< 1.2 м`, ожидание `8 с`, залепление оптики `>= 45%`, E-STOP). |
| `cv/` | Независимый **pixel-only OpenCV** пайплайн (`opencv_pixel_v1`, ~20 мс CPU, 6 классов + оценка залепления оптики `sensor_occlusion_pct`, 0% утечки эталона — проверено AST-тестом) + `compare_before_after`, `annotate_frame` и слот `OnnxYoloDebrisBackend`. |
| `sim/` | Детерминированный 1280×720 симулятор камер (`debris_simulator.py`) для обеих локаций (`street_plaza`, `campus_hall`), 3 режимов света (`day`, `dusk`, `night`), ракурсов `front`/`floor` и налипания мокрого снега на линзу. |
| `mission/` | 16-состояний FSM (`fsm.py`), `MissionManager` (`manager.py`), отказоустойчивый `PersistentOutbox`, `FaultController` и 7 демо-сценариев в 1 клик (`demo_scenarios.py`). |
| `backend/` | FastAPI (`main.py`), SQLite 3 WAL (`database.py` — 9 таблиц), автосидер (`seed.py`), WebSocket `/ws/telemetry` (10 Гц) и `/ws/events`, MJPEG/JPEG камера (`camera_stream.py`), кириллические PDF (ReportLab) и UTF-8 BOM CSV акты уборки (`reports.py`). |
| `frontend/` | SCADA-пульт диспетчера (React 18 + TypeScript + Vite + Tailwind + Recharts + 60 FPS Canvas, 6 экранов на русском, 3-модульный виджет + Interlock, панель «Демо в 1 клик», Before/After Lightbox). Готовая сборка — `frontend/dist/`. |
| `tools/blender/` & `tools/isaac/` | Генератор 3D-ассетов в Blender 5.0 (`build_cleanbot_assets.py`), генератор PBR-текстур (`generate_textures.py`), сборщики OpenUSD робота и двух PBR-сцен (`scenes/street_plaza.usda`, `scenes/campus_hall.usda`), 101-суставный пешеход (`humanoid_actor.py`), `live_scene_controller.py`, `start_cleaner.py` и `run_in_kit.py` (`--exec` бутстраппер для 1-клик запуска `start_cleaner_3d.bat` / `Cleaner_Full_3D_Start.bat`). |
| `sites/` & `robots/` | Зафиксированные конфигурации площадок (`street_plaza/site.json`, `campus_hall/site.json`) и робота (`cleanbot_s1.json`). |
| `tests/` | 8 тестовых модулей (`59` автотестов) от OpenUSD-валидации и AST-аудита CV до FSM, всех 7 демо-сценариев, REST/WS API, 1-клик лаунчера / автоподключения `:8227` и PDF/CSV отчётов. |

---

## 4. Автотесты и сборка фронтенда

### Полный прогон автотестов (PowerShell 5.1)
```powershell
python -m unittest discover -s tests -v
```
Ожидаемый результат: **59 тестов PASS (0 failures, 0 errors, 0 skips)**, включая:
- `test_scenes_usd.py` — проверка `.usdc` мешей Blender, `cleanbot_s1.usd`, `street_plaza.usda`, `campus_hall.usda`, всех 14 TCP-команд контроллера и 4-ракурсных рендеров;
- `test_cv_no_truth_leak.py` — AST-аудит полной изоляции пакета `cv/` от `omni`, `pxr`, `sim`, `backend`, `mission`;
- `test_cv_pipeline.py` — точность детекции всех 6 классов (`day`/`dusk`/`night`, `front`/`floor`) и налипания мокрого снега на линзу;
- `test_coverage_planner.py` — сетка покрытия, змейка, угол желоба выброса, A* обход и `SafetySupervisor`;
- `test_hal_and_resources.py` — строгий 3-модульный interlock, расход ресурсов зима/кампус, обогрев оптики, `SimCleanerAdapter` и `RealCleanerAdapter`;
- `test_mission_fsm.py` — все 16 состояний FSM, валидация переходов, `PersistentOutbox` и возобновление с точной неубранной клетки;
- `test_demo_scenarios.py` — сквозное выполнение всех 7 демо-сценариев;
- `test_backend_api.py` — REST API, WebSocket 10 Гц, камера, медиа-файлы, кириллические PDF и UTF-8 BOM CSV, 1-клик `.bat`-лаунчеры (`:8226` vs `:8227`), `run_in_kit.py` и автопереключение `mock -> isaac` (`ISAAC_AUTO_CONNECTED`).

### Пересборка SCADA-фронтенда (при необходимости)
```powershell
Push-Location frontend; npm.cmd ci; npx.cmd tsc --noEmit; npm.cmd run build; Pop-Location
```

---

## 5. Ключевая документация и отчёты
- **[docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md)** — пошаговый операторский гайд по демонстрации (Mock + 7 демо + NVIDIA Isaac Sim 6.1 Full 3D).
- **[reports/final_verification/FINAL_VERIFICATION_REPORT.md](reports/final_verification/FINAL_VERIFICATION_REPORT.md)** — финальный отчёт интеграции (тесты, реальное CV, 3D-проверка, 1440×900 UI QA).
- **[PLAN.md](PLAN.md)** — архитектурный план и критерии готовности.
- **[AGENTS.md](AGENTS.md)** — правила Isaac Sim 6.1 и 3D-пайплайна.
- **Контракты:** [CLEANER_HAL_AND_RESOURCES.md](docs/contracts/CLEANER_HAL_AND_RESOURCES.md) · [SCENE_ROBOT_AND_CV_CONTRACT.md](docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md) · [API_DB_AND_FSM_CONTRACT.md](docs/contracts/API_DB_AND_FSM_CONTRACT.md).
