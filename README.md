<div align="center">

# ❄️ CleanBot S1 — Модульный автономный снегоуборщик и уборщик кампуса

**Цифровой двойник Sim-to-Real в NVIDIA Isaac Sim 6.1 • 3-модульная платформа с аппаратным Interlock • 4 камеры + ONNX YOLO / OpenCV CV (0% truth-leak) • WSL2 ROS 2 Humble Nav2 & SLAM • Watchdog 0.5 с & Чёрный ящик 5 Гц • Единый запуск в 1 клик**

[![Isaac Sim 6.1](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-6.1%20RTX-76B900?style=flat-square&logo=nvidia&logoColor=white)](scenes/street_plaza.usda)
[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble%20Nav2%20%2B%20SLAM%20(46%2F47)-22314E?style=flat-square&logo=ros&logoColor=white)](tools/ros/cleanbot_nav2.launch.py)
[![Tests](https://img.shields.io/badge/Tests-128%2F128%20PASS%20(10%20Modules)-10B981?style=flat-square)](docs/VERIFICATION_MATRIX.md)
[![CV](https://img.shields.io/badge/CV-ONNX%20YOLO%20%2B%20OpenCV%20CPU%20%7C%200%25%20Truth%20Leak-06B6D4?style=flat-square)](tests/test_cv_no_truth_leak.py)
[![Safety](https://img.shields.io/badge/Safety-Watchdog%200.5s%20%7C%20Interlock%20%7C%20Blackbox%205Hz-EF4444?style=flat-square)](docs/DECISIONS.md)
[![Zero-CLI](https://img.shields.io/badge/Launch-CleanBot__Start.bat%20(1--Click)-F59E0B?style=flat-square)](CleanBot_Start.bat)

</div>

---

## 🎬 Шоурил-видео и живая работа CleanBot S1 в 3D (NVIDIA Isaac Sim 6.1)

> 🎥 **Полное презентационное шоурил-видео (56 с, H.264):** компактная превью-версия **[`docs/media/cleanbot_s1_demo_preview.mp4`](docs/media/cleanbot_s1_demo_preview.mp4)** (`1280×720 @ 30 FPS`, `< 7 МБ`, совместимо с браузерами/Telegram/iOS). Воспроизводимая сборка Full HD `1920×1080` версий (`EN` для LinkedIn и `RU` для заказчика) — через [`tools/media/build_showcase_video.py`](tools/media/build_showcase_video.py).

<table>
  <tr>
    <td width="50%" align="center">
      <b>❄️ Зимняя снегоуборка 3D (Приоритет №1 — <code>street_plaza</code>)</b><br/>
      <sub>Бесшовный 3D-снег <code>161×113</code>, змейка <code>E1</code> без щелей (100%), боковые отвалы и 72 баллистические <code>EjectaParticles</code></sub><br/><br/>
      <img src="docs/media/cleanbot_snow_clearing_3d.gif" alt="Зимняя снегоуборка CleanBot S1 в NVIDIA Isaac Sim 6.1" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>👥 Социальная безопасность в толпе + 3-уровневый глубокий снег</b><br/>
      <sub>До 5 пешеходов (101 сустав), автоотвод желоба от людей, сугроб <code>0.50 м</code> (Bite &amp; Retract) и завал <code>0.95 м</code> (A* объезд)</sub><br/><br/>
      <img src="docs/media/cleanbot_crowd_and_deep_snow_3d.gif" alt="Толпа пешеходов, автоотвод желоба и глубокий снег в 3D" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>📷 Живая фронтальная RTX-камера + Pixel-Only CV (0% утечки эталона)</b><br/>
      <sub>Поток <code>1280×720</code> с <code>:8765</code> на бесшовном снегу <code>161×113</code>, фиолетовый шнек, мокрая брусчатка и плавная детекция CV (<code>11–18 мс</code>)</sub><br/><br/>
      <img src="docs/media/cleanbot_front_cv_live.gif" alt="Живая фронтальная RTX-камера CleanBot S1 и CV-анализ" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>🏢 Сменный модуль пылесоса в кампусе (Модуль №2 — <code>campus_hall</code>)</b><br/>
      <sub>Финальный Yarbo 4WD с быстросъёмной фиолетовой навеской <code>indoor_vacuum</code> (0.76 м, 35 л), уборка мусора и объезд лужи <code>wet_hazard</code> / рюкзака</sub><br/><br/>
      <img src="docs/media/cleanbot_campus_vacuum_3d.gif" alt="Сменный модуль пылесоса CleanBot S1 в кампусе" width="100%" />
    </td>
  </tr>
</table>

---

## ⚡ Единый запуск в 1 клик (`CleanBot_Start.bat` → панель «Службы»)

Предсобранный SCADA-пульт (`frontend/dist`) уже включён в репозиторий — никаких ручных терминалов и `isaacsim_send.py` не требуется.

### Рекомендуемый способ — 1 клик (`CleanBot_Start.bat`)
1. Дважды кликните **`CleanBot_Start.bat`** в корне `D:\IsaacSim-cleaner`.
2. За 2–3 секунды запустится сервер FastAPI + SQLite WAL (`http://localhost:8000`) и автоматически откроется SCADA-пульт в браузере (в готовом автономном режиме `Mock` — без ожидания холодной компиляции шейдеров 3D!).
3. В верхней панели браузера нажмите кнопку **«Службы»** — откроется встроенный веб-оркестратор (`backend/process_orchestrator.py`), из которого в 1 клик запускаются и останавливаются тяжёлые локальные сервисы:
   - **`NVIDIA Isaac Sim 6.1`** (`isaac_sim`, порты `:8227` / `:8765`) — запускает 3D PBR-сцену `street_plaza.usda` в отдельном окне; как только `:8227` выходит онлайн, `SystemManager` **автоматически переключает** пульт из `Mock` в **`Isaac 3D`** (`ISAAC_AUTO_CONNECTED`) без второго клика.
   - **`WSL2 ROS 2 Nav2`** (`wsl_nav2`, домены `46/47`, UDP `:19610/:19611`) — поднимает стек ROS 2 Humble + `slam_toolbox` + Nav2; как только мост отвечает на probe, навигатор **автоматически переключается** с **`Резерв A*`** на **`ROS 2 Nav2 · Активен`** (`NAV2_AUTO_CONNECTED`).
   - **`RViz2 (Domain 47)`** (`rviz2`) — опциональная 3D-визуализация TF, карты SLAM, `/perception/scan` и `/plan` в WSL2.
   - Прямо в панели «Службы» отображается живой кольцевой буфер последних логов (`50` строк) и бейджи автоподхвата.

<p align="center">
  <img src="reports/live_isaac_qa/v6_02_services_panel_1440x900.png" alt="Панель Службы — запуск Isaac Sim 6.1, WSL2 ROS 2 Nav2 и RViz2 в 1 клик" width="90%" /><br/>
  <sub><b>Встроенный веб-оркестратор «Службы» (<code>1440×900</code>)</b> · Запуск и автоподхват <code>NVIDIA Isaac Sim 6.1</code>, <code>WSL2 ROS 2 Nav2</code> и <code>RViz2</code> в 1 клик</sub>
</p>

<details>
<summary><b>Альтернативные / legacy-сценарии запуска и опции разработчика</b></summary>

- **Чистый автономный Mock-стенд (0 GPU):** двойной клик по `Cleaner_Mock_Start.bat` или `python launcher.py --mode mock`.
- **Прямой старт Isaac Sim 6.1 + SCADA сразу:** двойной клик по `Cleaner_Full_3D_Start.bat` (или только 3D-окно: `.\start_cleaner_3d.bat` / `.\start_cleaner_3d.bat campus_hall`).
- **Прямой старт WSL2 ROS 2 Nav2 + SCADA:** двойной клик по `Cleaner_Nav2_WSL_Start.bat` (или в WSL2: `bash tools/ros/cleanbot_nav2.sh all`, в Windows: `python launcher.py --auto-isaac --nav-engine ros2_nav2 --restart-existing`).
- **Нестандартный путь Isaac Sim:** создайте в корне `cleaner.local.bat` со строкой `set "CLEANER_ISAAC_DIR=E:\path\to\isaacsim"` (по умолчанию `D:\isaacsim`).
- **Порты без коллизий:** Kit `python_server` на `:8226`, `LiveCleanerController` на `:8227`, 4-камерный HTTP на `:8765`, SCADA FastAPI на `:8000`, WSL2 Nav2 UDP на `:19610/:19611` (`ROS_DOMAIN_ID=46/47`).

</details>

Подробный пошаговый сценарий показа всех режимов и демо-сценариев см. в **[`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md)**.

---

## 🏗️ 3-модульная Sim-to-Real архитектура и аппаратный Interlock

**CleanBot S1** — полноразмерный кампусный робот **`1.42 × 0.92 × 1.04 м`** (клиренс `0.11 м`, колёса `d = 38 см` с цепями), описанный единой спецификацией [`robots/cleanbot_s1.json`](robots/cleanbot_s1.json), URDF [`robots/cleanbot_s1.urdf`](robots/cleanbot_s1.urdf) и протоколом [`adapters/base.py`](adapters/base.py):

```mermaid
flowchart LR
    subgraph SIM["NVIDIA Isaac Sim 6.1 (OpenUSD + RTX)"]
        BOT["CleanBot S1 (1.42×0.92×1.04 м)\nDriveBase 4WD • PerceptionDeck • CleaningAttachment"]
        STAGE["street_plaza (40×28 м, 161×113 снег, 72 Ejecta, 5 чел.)\ncampus_hall (32×24 м, пылесос, лужи, мусор)"]
    end

    subgraph BRIDGE["Мосты, 4 камеры и ROS 2 Nav2"]
        KIT["Kit Bridge :8227\nLiveCleanerController + Watchdog 0.5с"]
        CAM["4-Cam HTTP :8765\nfront | left | right | floor (0 CUDA 700)"]
        ROS["WSL2 ROS 2 Humble (опц.)\nNav2 + SLAM • Domains 46/47 • UDP :19610/:19611"]
    end

    subgraph CORE["Бэкенд + Изолированное CV + Безопасность (FastAPI)"]
        HAL["CleanerHAL (adapters/)\nSimCleaner / MockCleaner / RealCleaner"]
        CV["Pixel-Only CV (cv/)\nONNX YOLO (v8n/11n) + OpenCV CPU fallback\nAST 0% truth-leak"]
        FSM["MissionManager + SocialSafety + 3-Tier Snow\n16-состояний FSM • Outbox • 9 Демо"]
        OPS["ProcessOrchestrator («Службы»)\n+ MissionBlackbox (5 Гц NDJSON)"]
        DB[("SQLite 3 WAL\n9 таблиц + PDF/CSV")]
    end

    UI["SCADA Web Console (React 18 + TS)\nWS 10 Гц • 60 FPS Canvas • 6 экранов • «Службы»"]

    BOT <--> KIT
    STAGE <--> KIT
    BOT --> CAM
    KIT <--> HAL
    CAM --> HAL
    ROS <--> HAL
    HAL --> CV
    CV --> FSM
    HAL <--> FSM
    FSM <--> DB
    OPS <--> KIT
    OPS <--> ROS
    OPS <--> UI
    DB <--> UI
    FSM <--> UI
```

| Модуль CleanBot S1 | USD Prim & Облик | Задача и аппаратные сигналы | Интерлок / Безопасность |
| :--- | :--- | :--- | :--- |
| **1. `DriveBase` (Чёрный)** | `/World/Robot/DriveBase` — индустриальный корпус в стиле Yarbo Core, 4WD шасси `0.98×0.78×0.40 м`, колёса `d = 38 см` с цепями, жёлто-красный грибок **E-STOP** | **Ехать:** `cmd_vel` (`max_vx=1.85 м/с`), одометрия, тяговая АКБ `48 В / 1920 Вт·ч`, модель пробуксовки `wheel_slip_pct (0..45%)` | Высший приоритет E-STOP и Watchdog `0.5 с`; `drive_base_moving` (`\|vx\| > 0.03` или `\|wz\| > 0.05`) |
| **2. `PerceptionDeck` (Красный)** | `/World/Robot/PerceptionDeck` — сглаженный бордовый блок поверх шасси, панорамная маска камер, 2× RTK-GNSS, 360° LiDAR, маяк и LED-бар | **Анализировать при движении:** 90-луч. LiDAR (`0.25–20 м`), **4 обогреваемые камеры** (`front`/`left`/`right`/`floor`), IMU, детекция налипания снега | Контроль `sensor_occlusion_pct >= 45%` → автопереход в `sensor_deicing` (обогрев оптики или тёплый док) |
| **3. `CleaningAttachment` (Фиолетовый)** | `/World/Robot/CleaningAttachment` — сменная передняя Г-образная сцепка Quick-Hitch (`custom_*.glb` слоты поддержаны) | **Конфиг А (`snow_plow_auger`, `0.92 м`):** отвал + шнек `180/260 RPM` + желоб `-75°..+75°` (**без вакуума**).<br>**Конфиг Б (`indoor_vacuum`, `0.76 м`):** щётки + сухой вакуум + бункер `35 л` | **Строгий Motion Interlock:** активен **ТОЛЬКО** при `drive_base_moving && attachment_coupled && mode != idle && !estop && watchdog_ok` |

> **Слот под кастомные `.glb`:** `tools/isaac/build_cleanbot.py` автоматически подхватывает пользовательские 3D-модели из `assets/meshes/custom_{drive_base,perception_deck,snow_module,vacuum_module}.glb` (см. `custom_glb_overrides` в [`robots/cleanbot_s1.json`](robots/cleanbot_s1.json)).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="reports/scene_preview/cleanbot_snow_views.png" alt="CleanBot S1 — 3D сборка со снегоуборочным модулем" width="100%" /><br/>
      <sub><b>Blender 5.0 · 4 ракурса · <code>snow_plow_auger</code> (0.92 м)</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/scene_preview/cleanbot_vacuum_views.png" alt="CleanBot S1 — 3D сборка с модулем пылесоса" width="100%" /><br/>
      <sub><b>Blender 5.0 · 4 ракурса · <code>indoor_vacuum</code> (0.76 м, 35 л)</b></sub>
    </td>
  </tr>
</table>

---

## 📷 4 камеры и Pixel-Only CV (`ONNX YOLO` + `OpenCV CPU`, 0% truth-leak)

- **4 независимые камеры (`front`, `left`, `right`, `floor`):**
  - Единый набор `VALID_CAMERAS = ("front", "left", "right", "floor")` реализован в USD (`PerceptionDeck`), TCP-команде `:8227` (`set_active_camera`), 4-канальном HTTP-сервере `:8765` (`/frame.jpg`, `/latest.jpg`, `/stream.mjpg`, `/health`), `SimCleanerAdapter`, `MockCleanerAdapter`, REST API (`POST /api/v1/camera/active`, `GET /api/v1/camera/latest.jpg?camera=...`) и в переключателе SCADA UI (**`Фронт | Левая | Правая | Пол`**).
  - **Защита от CUDA error 700 в Isaac Sim 6.1:** вьюпорт никогда не ставится на паузу и ни один `RenderProduct` не уничтожается в рантайме (очистка строго по `StageEventType.CLOSING`).
- **Гибридный Pixel-Only CV-конвейер ([`cv/backends.py`](cv/backends.py), [`cv/pipeline.py`](cv/pipeline.py)):**
  - **`OnnxYoloDebrisBackend`**: поддерживает локальные веса **YOLOv8n / YOLO11n** (автопоиск по `CLEANBOT_CV_ONNX_MODEL` и `assets/models/*.onnx`), letterbox `640×640`, OpenCV/NumPy NMS, декодирование форматов `[1, 84, N]`, `[1, N, 6]` и кастомного `[1, 10, N]` с маппингом COCO-классов (`person`, препятствия, мусор).
  - **Честный fallback `OpenCVDebrisBackend` (`opencv_pixel_v1`)**: если `onnxruntime` или `.onnx`-веса не установлены, конвейер бесшумно и прозрачно работает на CPU OpenCV (**`19.87 мс`** среднее время на `1280×720`, **`42/42` (100%)** по 6 классам `dry_snow` / `wet_snow` / `ice_patch` / `dry_trash` / `wet_hazard` / `large_obstacle`, **`12/12` (0% FP)** на чистых кадрах, **`15/15` (100%)** по залеплению линзы `>= 45%`, см. [`reports/cv_eval/cv_eval_summary.md`](reports/cv_eval/cv_eval_summary.md)).
  - **AST-аудит изоляции ([`tests/test_cv_no_truth_leak.py`](tests/test_cv_no_truth_leak.py)):** **4/4 PASS** — в `cv/` физически запрещены любые импорты `omni`, `pxr`, `sim`, `backend`, `mission`; конвейер видит исключительно RGB-массив пикселей.

<p align="center">
  <img src="reports/live_isaac_qa/v6_01_four_cameras_grid.png" alt="Коллаж 4 живых RTX-камер CleanBot S1 в NVIDIA Isaac Sim 6.1" width="92%" /><br/>
  <sub><b>4 живые RTX-камеры 360° в NVIDIA Isaac Sim 6.1 (<code>:8765</code> HTTP)</b> · <code>Front (0°)</code> · <code>Left (+90°)</code> · <code>Right (-90°)</code> · <code>Floor (-42°)</code> · <code>0</code> CUDA error 700</sub>
</p>

---

## 🛡️ Безопасность: Watchdog `0.5 с`, Пробуксовка 4WD, Толпа, Глубокий снег и Чёрный ящик `5 Гц`

1. **Аппаратно-программный Safety Watchdog (`0.5 с` / `500 мс`):** во время активного стриминга команд (`Teleop` / `set_robot_velocity` / `nav2_closed_loop`) отсутствие свежего heartbeat свыше `500 мс` мгновенно обнуляет скорость (`vx = vy = wz = 0`), размыкает Interlock (`attachment_interlock_ok = False`), выставляет `watchdog_ok = False` и `watchdog_age_ms >= 500.0` (без ложных срабатываний на стоящей базе).
2. **Модель пробуксовки 4WD (`wheel_slip_pct`, `0.0..45.0%`):** `0%` на месте, `~2–7%` на сухом снегу/брусчатке (`~1–3%` в кампусе), `~14–24%` на мокром снегу `wet_snow`, `~20–34%` в `deep_snow_bite` и `~28–45%` на наледи `ice_patch` (выводится в SCADA UI и чёрный ящик).
3. **Социальная безопасность в толпе (`SocialSafetySupervisor`):** до `5` 101-суставных пешеходов; на дистанции `1.4..4.0 м` — снижение скорости `<= 0.45 м/с` и **автоотвод желоба выброса** на свободную сторону (`chute_safety_override=True`); `< 1.4 м` — стоп + отключение шнека и частиц; при блокировке `>= 3` людьми `> 6 с` — отложенная зона `zone_deferred`.
4. **Трёхуровневая стратегия глубокого снега + контроль `auger_load_pct`:** штатный слой (`<= 0.30/0.35 м`) → **«Надкусывание и откат» `deep_snow_bite`** (`0.50 м` сугроб, `0.25 м/с`, `turbo` шнек, шаг `+0.45 / -0.35 м`, разгрузка при `auger_load_pct > 85%`) → **Снежный завал `deep_snow_wall`** (`> 0.80 м` / `0.95 м` стена — запрет тарана, A* объезд, фотоинцидент и эскалация оператору).
5. **Бортовой чёрный ящик миссий (`backend/blackbox.py`):** записывает `data/blackbox/mission_<id>.jsonl` (NDJSON, UTF-8 без BOM) — телеметрия **`5 Гц`** (`0.2 с`) во время активной миссии + мгновенные события безопасности (`estop`, `watchdog`, `chute_safety_override`, `deep_snow_wall`, `crowd`). Просмотр сводки `GET /api/v1/missions/{id}/blackbox` и выгрузка `GET /api/v1/missions/{id}/blackbox.jsonl` прямо из экрана **«Активная уборка»**.

---

## 🧭 WSL2 ROS 2 Humble Nav2 & SLAM Toolbox (Домены `46/47`)

- **Полный URDF и конфиги:** [`robots/cleanbot_s1.urdf`](robots/cleanbot_s1.urdf), [`tools/ros/cleanbot_nav2.launch.py`](tools/ros/cleanbot_nav2.launch.py), [`tools/ros/cleanbot_nav2.yaml`](tools/ros/cleanbot_nav2.yaml) (`Navfn` A* + `DWBLocalPlanner`, `inflation_radius >= 1.45 м`), [`tools/ros/cleanbot_slam.yaml`](tools/ros/cleanbot_slam.yaml) (`async_slam_toolbox_node`, `0.05 м/пикс`), [`tools/ros/cleanbot_fastdds_udp.xml`](tools/ros/cleanbot_fastdds_udp.xml).
- **Строгая изоляция от `go2-inspection`:** `ROS_DOMAIN_ID=46` (relay/bridge) и `ROS_DOMAIN_ID=47` (Nav2/SLAM); домены `44/45` программно отклоняются.
- **Windows ↔ WSL2 UDP-мост (`:19610/:19611`):** `adapters/ros2_nav2_bridge.py` ↔ `tools/ros/wsl_cleanbot_relay.py` с автопоиском WSL2 NAT `eth0` IPv4.
- **Замкнутый контур `nav2_closed_loop` и резерв A*:** при включённом `nav2_closed_loop` (`CLEANBOT_NAV2_CLOSED_LOOP=1`) команды `/cmd_vel` из Nav2 напрямую управляют роботом в Isaac Sim (через Watchdog + Interlock); при любом обрыве WSL2 или устаревании `/cmd_vel` робот бесшовно продолжает работу на встроенном планировщике **Python A*** + Pure Pursuit. Подробная установка в Ubuntu-22.04 — в [`tools/ros/README_WSL_NAV2.md`](tools/ros/README_WSL_NAV2.md).

---

## 🖥️ SCADA-пульт оператора (6 экранов + 9 демо-сценариев + PDF/CSV)

React 18 + TypeScript + Vite + Tailwind + Recharts + 60 FPS архитектурный Canvas (`#08111b`), 10 Гц WebSocket (`/ws/telemetry`, `/ws/events`), 16-состояний FSM (`mission/fsm.py`), `PersistentOutbox` и SQLite 3 WAL (9 таблиц):

1. **Обзор** — 3-модульный виджет (`DriveBase` / `PerceptionDeck` / `Attachment`) с live-индикатором **Interlock**, синхронизированная **«Нагрузка шнека / отвала» (`auger_load_pct`)**, KPI смены, мини-карта и лента событий.
2. **Активная уборка** — переключатель **4 камер (`Фронт | Левая | Правая | Пол`)**, бейджи **`Watchdog 0.5 с`**, **`Пробуксовка 4WD`**, **`CV-движок` (`ONNX YOLO` / `OpenCV CPU`)**, карточка **«Чёрный ящик миссии»** с кнопкой **`Скачать blackbox.jsonl`**, управление отвалом/шнеком/желобом или пылесосом, обогрев оптики, Teleop WASD/QE и **E-STOP**.
3. **Карта 60 FPS** — архитектурная карта с зумом, полосами расчистки, сектором выброса желоба, 90-лучевым LiDAR, слоями толпы/глубокого снега и карточкой `MapInspectorCard` (До/После/CV).
4. **Зоны и модуль** — 1-клик смена навески (`snow_plow_auger` ↔ `indoor_vacuum`), настройка порядка и режимов зон.
5. **Инциденты** — графики Recharts, алерт по наледи, подтверждение диспетчером и **Before / After Lightbox**.
6. **Отчёты смен** — акты уборки с выгрузкой **кириллических PDF (ReportLab)** и **UTF-8 BOM CSV** для Excel.
- **Панель «Службы»** (TopBar) + **Выдвижная панель «Демо в 1 клик»** со всеми **9 сценариями** (`winter_snow_clear`, `wet_snow_sensor_fouling`, `low_battery_return`, `pedestrian_crossing`, `hidden_obstacle_and_ice`, `campus_vacuum_swap`, `night_snow_and_estop`, `crowd_campus_break`, `deep_snow_drift`).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="reports/live_isaac_qa/v7_01_overview_wide_map.png" alt="SCADA Обзор с увеличенной 60 FPS картой в процессе уборки E1" width="100%" /><br/>
      <sub><b>SCADA «Обзор» (<code>1440×900</code>)</b> · Увеличенная 60 FPS карта покрытия в процессе уборки <code>E1</code>, <code>INTERLOCK OK</code>, <code>ROS 2 Nav2 • WSL2</code></sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/live_isaac_qa/v7_02_active_op_live_rtx.png" alt="SCADA Активная уборка с живым RTX-видео, 4 камерами, CV, Watchdog и Чёрным ящиком" width="100%" /><br/>
      <sub><b>SCADA «Активная уборка» (<code>1440×900</code>)</b> · Живое RTX-видео, 4 камеры, синхронные карточки CV, <code>Watchdog 0.5 с</code>, <code>Пробуксовка 4WD</code> и Чёрный ящик 5 Гц</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="reports/live_isaac_qa/v5_00_clean_e1_no_slivers.png" alt="100% расчистка E1 без щелей в Isaac Sim 6.1" width="100%" /><br/>
      <sub><b>Isaac Sim 6.1 · Зона <code>E1</code> 100% без щелей</b> · Бесшовный снег <code>161×113</code>, боковые снежные валы и <code>EjectaParticles</code></sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/live_isaac_qa/v5_02_deep_snow_wall.png" alt="Умный A* объезд снежной стены 0.95 м без тарана" width="100%" /><br/>
      <sub><b>Isaac Sim 6.1 · Умный A* объезд снежной стены <code>0.95 м</code></b> · Без тарана (<code>deep_snow_wall</code>) с сохранением траектории</sub>
    </td>
  </tr>
</table>

---

## ✅ Сводная таблица верификации

| Направление проверки | Подтверждённый результат | Подробности / Артефакт |
| :--- | :--- | :--- |
| **Объединённый пакет автотестов (`unittest`)** | **128 / 128 PASS** (10 тестовых модулей, `0` реальных spawn процессов) | [`docs/VERIFICATION_MATRIX.md`](docs/VERIFICATION_MATRIX.md) |
| **Изоляция CV от эталона (AST-аудит)** | **4 / 4 PASS** (`0%` утечки эталона, 11 ключей Контракта 2, `OnnxYolo` + `opencv_pixel_v1`) | [`tests/test_cv_no_truth_leak.py`](tests/test_cv_no_truth_leak.py), [`reports/cv_eval/cv_eval_summary.md`](reports/cv_eval/cv_eval_summary.md) |
| **3D-робот, PBR-сцены и 161×113 снег** | **PASS** — `cleanbot_s1.usda`, `street_plaza.usda`, `campus_hall.usda`, `0` щелей `E1`, `0` CUDA error 700 | [`tests/test_scenes_usd.py`](tests/test_scenes_usd.py), [`reports/live_isaac_qa/live_qa_summary.json`](reports/live_isaac_qa/live_qa_summary.json) |
| **Safety Watchdog `0.5 с`, Interlock, Slip, Blackbox** | **PASS** — мгновенный стоп при таймауте `> 500 мс`, `wheel_slip_pct ∈ [0..45%]`, `5 Гц` NDJSON `.jsonl` | [`tests/test_hal_and_resources.py`](tests/test_hal_and_resources.py), `tests/test_process_orchestrator.py` |
| **WSL2 ROS 2 Humble Nav2 + SLAM (46/47)** | **PASS** — URDF, Nav2/SLAM YAML, UDP `:19610/:19611`, `nav2_closed_loop`, автооткат на A* | [`tests/test_ros_nav2.py`](tests/test_ros_nav2.py), [`tools/ros/README_WSL_NAV2.md`](tools/ros/README_WSL_NAV2.md) |
| **SCADA UI сборка и 1440×900 QA** | `tsc --noEmit` + `vite build` **0 ошибок**; Chrome CDP `1440×900` — **0 ошибок консоли, 0 битых `<img>`** | [`reports/final_verification/FINAL_VERIFICATION_REPORT.md`](reports/final_verification/FINAL_VERIFICATION_REPORT.md) |

---

## 📚 Инженерная документация

- 📋 **[Матрица верификации требований Engineering MVP (`docs/VERIFICATION_MATRIX.md`)](docs/VERIFICATION_MATRIX.md)** — полная таблица требований `REQ-01..REQ-12`, API, тестов и QA-артефактов.
- 🦾 **[Руководство по переносу Sim-to-Real (`docs/SIM_TO_REAL_TRANSFER_GUIDE.md`)](docs/SIM_TO_REAL_TRANSFER_GUIDE.md)** — аппаратный BOM, честный разбор 4WD vs гусеницы и физики снега, маппинг ROS 2 ↔ CAN 2.0B / Safety PLC и 6-этапный чек-лист ввода в эксплуатацию.
- 🧭 **[Журнал архитектурных решений (`docs/DECISIONS.md`)](docs/DECISIONS.md)** — ADR-001 — ADR-008 с альтернативами и компромиссами.
- 🎤 **[Операторский Demo Runbook (`docs/DEMO_RUNBOOK.md`)](docs/DEMO_RUNBOOK.md)** — пошаговый сценарий показа.
- 🧭 **[Настройка WSL2 ROS 2 Humble Nav2 (`tools/ros/README_WSL_NAV2.md`)](tools/ros/README_WSL_NAV2.md)** — установка и отладка ROS 2 Humble в Ubuntu-22.04.
- 📑 **Зафиксированные контракты подсистем:** [HAL и ресурсы](docs/contracts/CLEANER_HAL_AND_RESOURCES.md) · [3D-робот, сцены и CV](docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md) · [API, БД и FSM](docs/contracts/API_DB_AND_FSM_CONTRACT.md) · [План проекта](PLAN.md).

---

## 🗂️ Структура репозитория

| Каталог / файл | Назначение |
| :--- | :--- |
| `CleanBot_Start.bat` | **Единый запуск в 1 клик:** открывает SCADA (`http://localhost:8000`) со встроенной панелью **«Службы»** для управления Isaac Sim 6.1, WSL2 Nav2 и RViz2 |
| `Cleaner_Mock_Start.bat`, `Cleaner_Full_3D_Start.bat`, `Cleaner_Nav2_WSL_Start.bat`, `start_cleaner_3d.bat`, `launcher.py` | Альтернативные прямые точки запуска Mock / 3D / WSL2 Nav2 и CLI-лаунчер |
| `adapters/`, `robots/` | `CleanerHAL` (`base.py`), `MockCleanerAdapter`, `SimCleanerAdapter`, `RealCleanerAdapter` (`rclpy`), `Ros2Nav2Bridge` (`:19610/:19611`, `nav2_closed_loop`), `ResourceSimulator`, `cleanbot_s1.json`, `cleanbot_s1.urdf` |
| `backend/` | FastAPI REST + WebSocket (`10 Гц`), `process_orchestrator.py` («Службы»), `blackbox.py` (`5 Гц` NDJSON), `system_manager.py` (автоподхват `:8227` и Nav2), SQLite WAL (`9` таблиц), 4-камерный `camera_stream.py`, PDF/CSV-отчёты |
| `cv/`, `sim/` | Pixel-only `OnnxYoloDebrisBackend` + `OpenCVDebrisBackend` (`opencv_pixel_v1`), оценка залепления оптики, аннотатор, Before/After и синтетический генератор 1280×720 камер |
| `planner/`, `mission/` | `CoveragePlanner` (плотная змейка + желоб), A* `ObstacleAvoider`, `SocialSafetySupervisor` (толпа + 3-уровневый глубокий снег), 16-состояний FSM, `PersistentOutbox`, **9 демо-сценариев** |
| `frontend/` | SCADA-пульт (React 18 + TS + Vite + Tailwind + Recharts + 60 FPS Canvas, панель «Службы», 4 камеры, Watchdog/Slip/CV, Чёрный ящик, Lightbox; сборка в `frontend/dist/`) |
| `tools/blender/`, `tools/isaac/`, `scenes/`, `assets/` | Headless Blender 5.0 генератор мешей и превью, OpenUSD-сцены (`street_plaza.usda`, `campus_hall.usda`, `cleanbot_s1.usda`), 101-суставные пешеходы, `live_scene_controller.py` (`:8227`/`:8765`), `run_in_kit.py` |
| `tools/media/` | Живой захват 3D/4-кам/SCADA футажей (`capture_showcase_footage.py`), синтез саундтрека и foley (`generate_showcase_audio.py`) и монтаж шоурил-видео H.264 + AAC (`build_showcase_video.py`) |
| `tools/ros/` | WSL2 ROS 2 Humble стек (`cleanbot_nav2.launch.py`, `cleanbot_nav2.yaml`, `cleanbot_slam.yaml`, `cleanbot_fastdds_udp.xml`, `wsl_cleanbot_relay.py`, `cleanbot_nav2.sh`) |
| `tests/` | 10 тестовых модулей (**128** автотестов, 100% офлайн без запуска Kit/WSL) |

---

## 🛠️ Команды разработчика (Windows PowerShell 5.1)

```powershell
# Полный офлайн-прогон автотестов (без запуска Isaac Sim / WSL2)
python -m unittest discover -s tests -v

# Проверка типов и пересборка SCADA-фронтенда
Push-Location frontend; npx.cmd tsc --noEmit; npm.cmd run build; Pop-Location
```
