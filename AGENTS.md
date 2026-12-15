# AGENTS.md — Правила работы в репозитории `D:\IsaacSim-cleaner`

## 1. Контекст и донорский репозиторий
- Этот репозиторий (`D:\IsaacSim-cleaner`) — модульный Sim-to-Real цифровой двойник автономного робота **CleanBot S1**:
  - **Приоритет №1 (`street_plaza`, по умолчанию):** зимняя уборка снега на уличной площади кампуса с навесным **снегоуборочным модулем (отвал-лопата + шнекоротор с желобом выброса, БЕЗ вакуума)**, детекцией сухого/мокрого снега, наледи и **налипания мокрого снега на датчики** (+ обогрев/оттайка).
  - **Модуль №2 (`campus_hall`):** сменный навесной **модуль пылесоса** (щётки + сухой вакуум + бункер) для помещений кампуса (объезжает лужи `wet_hazard` и крупные предметы `large_obstacle`).
- Репозиторий **`D:\go2-inspection` — строго READ-ONLY донор!** Никогда не изменяй файлы в `D:\go2-inspection`. Читай его как проверенный образец архитектуры:
  - `D:\go2-inspection\adapters\` — HAL, TCP Kit client `:8227`, симулятор ресурсов.
  - `D:\go2-inspection\mission\` — FSM, Outbox, контроллер сбоев, демо-сценарии.
  - `D:\go2-inspection\tools\isaac\` — OpenUSD PBR, session-layer live updates (`live_scene_controller.py`), 101-суставный пешеход (`humanoid_actor.py`), HTTP-стрим камеры `:8765`, `list_assets.py`.
  - `D:\go2-inspection\backend\` — FastAPI, SQLite WAL, PDF/CSV с кириллицей, WebSocket 10 Гц.
  - `D:\go2-inspection\frontend\src\` — React 18 + TS + Vite + Tailwind + 60 FPS Canvas (`FactoryMapCanvas.tsx`), DemoDrawer, Teleop, Lightbox.
  - `D:\go2-inspection\tests\test_cv_no_truth_leak.py` — AST-аудит изоляции CV.

## 2. Железные правила NVIDIA Isaac Sim 6.1
- Установка: `D:\isaacsim` (6.1.0). Навыки: `D:\isaacsim\skills\` (особенно `isaac-sim-remote`).
- **НИКОГДА не запускай Kit / Isaac Sim из-под агента.** Пользователь запускает Isaac Sim вручную двойным кликом в Проводнике.
- Управление живым Kit идёт через `python_server` на `127.0.0.1:8226` / `:8227` (`isaacsim_send.py --file <script.py>`). Файлы писать в UTF-8 **без BOM**.
- **Перед `new_stage` / `open_stage`:** обязательно `timeline.stop()` и ~10 кадров ожидания.
- **Камеры и аннотаторы:** никогда не ставить рендер/вьюпорт на паузу и не закрывать render product при активных аннотаторах (иначе CUDA error 700). Закрывать на `StageEventType.CLOSING`.
- **Физика одного робота:** CPU быстрее GPU (`enableGPUDynamics=False`, broadphase `MBP`).
- **Правило для Swarm:** параллельные воркеры **НЕ обращаются к живому Isaac Sim (`:8226`/`:8227`)**. Они собирают и валидируют всё офлайн; к живому Kit подключается **только один** финальный интегратор после слияния веток.

## 3. Бесплатный 3D-пайплайн продакшн-уровня (0 ₽)
- **Обязательные референсы внешнего вида:** перед моделированием открой ОБА файла через `read_file`:
  - `docs/concept_render.jpg` — **главный визуальный эталон** (фотореалистичный 3-модульный робот: чёрная 4WD база с цепями + красный скошенный блок `ANALYTICS & PERCEPTION SYSTEM` с 2 LiDAR, RTK-GNSS и передней сенсорной маской + фиолетовый шнекороторный ковш `SNOW CLEARING MODULE` с зубчатым шнеком, 2 LED-фарами, полосой безопасности и поворотным желобом).
  - `docs/concept_sketch.jpg` — принципиальная схема модульности.
  1. **Чёрный нижний модуль (`DriveBase`)** — 4WD CAD-ровер (**Clearpath Husky / Jackal** из `get_assets_root_path()` в Isaac Sim + качественный офлайн-фолбэк в Blender 5.0 для локальной USD-валидации без сети). Задача — **ехать**.
  2. **Красный верхний модуль (`PerceptionDeck`)** — фрезерованный корпус вычислителя сверху шасси + CAD-сенсоры (360° LiDAR, 2 камеры с подогревом, IMU, LED). Задача — **анализировать, если база едет**.
  3. **Фиолетовый передний Г-образный модуль (`CleaningAttachment`)** — 2 сменных металлических навесных агрегата на передней сцепке (`snow_plow_auger_shell.usdc` — отвал + шнекоротор + желоб выброса; `indoor_vacuum_shell.usdc` — щётки + вакуум + бункер). Задача — **чистить, если база едет (interlock)**.
- **Слот под кастомные `.glb`:** сборщик `tools/isaac/build_cleanbot.py` обязан автоматически проверять пути из `robots/cleanbot_s1.json -> custom_glb_overrides` (`assets/meshes/custom_*.glb`) и подставлять их, если пользователь положил туда свои CAD/Tripo/Hunyuan3D модели.
- **Blender 5.0 (установлен локально!)**: `"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"` (также есть `Blender 4.2`).
  - Запускай в headless-режиме (`--background --python tools/blender/<script>.py`) для сборки навесных модулей, станции, пропсов и фолбэк-шасси в `.usdc`/`.glb`.
  - **ОБЯЗАТЕЛЬНЫЙ визуальный контроль:** скрипт обязан рендерить сборку робота (в обеих конфигурациях: со снегоотвалом/шнеком и с пылесосом) с 4 ракурсов (`front`, `side`, `iso_34`, `top`) в `reports/scene_preview/`, а агент обязан открыть эти PNG через `read_file` и итеративно довести геометрию, фаски и пропорции!
- **Текстуры и ассеты:** встроенный `image-generator` (снег, расчищенная мокрая брусчатка, наледь, керамогранит кампуса, вывески) + генерация `normal`/`roughness` на Python + бесплатный PolyHaven CC0 + 101-суставный пешеход NVIDIA (`humanoid_actor.py`).

## 4. Среда разработки (Windows + PowerShell 5.1)
- Оболочка: **Windows PowerShell 5.1** (без `&&`/`||`, используй `;` и проверку `$LASTEXITCODE`).
- Python: `3.12.8`. Node/npm для `frontend/`. Все файлы UTF-8 без BOM.

## 5. Контракты и границы владения (Swarm)
Перед работой обязательно прочитай: `PLAN.md`, `docs/concept_sketch.jpg`, `robots/cleanbot_s1.json`, `adapters/base.py` и все 3 контракта в `docs/contracts/`. Не меняй зафиксированные контракты без координатора.
