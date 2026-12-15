# AGENTS.md — Правила работы в репозитории `D:\IsaacSim-cleaner`

## 1. Контекст и донорский репозиторий
- Этот репозиторий (`D:\IsaacSim-cleaner`) — автономный комплекс робота-уборщика **CleanBot S1** для 2 переключаемых локаций: **крытый кампус (`campus_hall`)** и **уличная площадь (`street_plaza`)**.
- Репозиторий **`D:\go2-inspection` — строго READ-ONLY донор!** Никогда не изменяй файлы в `D:\go2-inspection`. Читай его как проверенный образец архитектуры и реализации:
  - `D:\go2-inspection\adapters\base.py`, `battery_sim.py`, `mock_go2.py`, `sim_go2.py` — HAL, TCP Kit client `:8227`, батарея, симуляция.
  - `D:\go2-inspection\mission\fsm.py`, `manager.py`, `outbox.py`, `faults.py`, `demo_scenarios.py` — FSM, Outbox, отказы, демо-сценарии.
  - `D:\go2-inspection\tools\isaac\live_scene_controller.py`, `humanoid_actor.py`, `build_factory_v2.py`, `instrument_models.py` — OpenUSD PBR, session-layer live updates, 101-суставный пешеход, HTTP-стрим камеры `:8765`.
  - `D:\go2-inspection\backend\database.py`, `main.py`, `reports.py`, `camera_stream.py`, `system_manager.py` — FastAPI, SQLite WAL, PDF/CSV с кириллицей, WebSocket 10 Гц.
  - `D:\go2-inspection\frontend\src\` — React 18 + TS + Vite + Tailwind + 60 FPS Canvas карта (`FactoryMapCanvas.tsx`), DemoDrawer, Teleop, Lightbox.
  - `D:\go2-inspection\tests\test_cv_no_truth_leak.py` — AST-аудит изоляции CV от эталона симуляции.

## 2. Железные правила NVIDIA Isaac Sim 6.1
- Установка: `D:\isaacsim` (6.1.0). Официальные навыки: `D:\isaacsim\skills\` (особенно `isaac-sim-remote`).
- **НИКОГДА не запускай Kit / Isaac Sim из-под агента.** Пользователь сам запускает `D:\isaacsim\isaac-sim.claude.bat` (или `.bat` запуска сцены) двойным кликом в Проводнике.
- Управление живым Kit идёт через `python_server` на `127.0.0.1:8226` / `:8227`:
  `python -I D:\isaacsim\skills\isaac-sim-remote\scripts\isaacsim_send.py --file <script.py> [--arg k=v]`
  - Код передавать только файлом (`--file`), файлы писать в UTF-8 **без BOM**.
- **Перед `new_stage` / `open_stage`:** обязательно `timeline.stop()` и ~10 кадров ожидания (иначе Isaac Sim 6.1 падает с access violation).
- **Камеры и аннотаторы:** никогда не ставить рендер/вьюпорт камеры на паузу и не закрывать render product, пока подключены аннотаторы (иначе CUDA error 700). Закрывать камеру на событии `StageEventType.CLOSING`.
- **Физика одного робота:** на CPU быстрее GPU (`enableGPUDynamics=False`, broadphase `MBP`).
- **Prim робота:** `/World/Robot` (визуальный корпус — отдельный дочерний prim `/World/Robot/BodyShell`).
- **Правило для Swarm:** параллельные воркеры **НЕ обращаются к живому Isaac Sim (`:8226`/`:8227`)**. Они генерируют USD/текстуры/меши офлайн (Python `pxr` / Blender 5.0 headless) и валидируют их скриптами и `unittest`. К живому Kit подключается **только один** финальный интегратор после слияния веток.

## 3. Бесплатный пайплайн 3D-моделей и PBR-материалов (0 ₽)
- **Blender 5.0 (установлен локально!)**: `"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"` (также есть `Blender 4.2`).
  - Используй Blender в headless-режиме для создания красивого промышленного корпуса `CleanBot S1`, док-станции обслуживания, скамеек, урн, кофе-автомата, фонарей и 3D-мусора с чистыми UV, фасками (bevel/subsurf) и экспортом напрямую в `.usdc`/`.usd` или `.glb`:
    `& "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python tools/blender/<script>.py`
- **PolyHaven CC0** (бесплатный публичный API `https://api.polyhaven.com` / уже скачанные ассеты в `D:\go2-inspection\assets\third_party\polyhaven`) — для бесплатных CC0 3D-пропсов и PBR-карт.
- **Встроенный `image-generator` (Nano Banana)** — для бесшовных текстур плитки/брусчатки/фасадов, навигационных табличек кампуса, пятен/разливов и концепта робота. Из albedo-текстур процедурно генерируются карты `normal` и `roughness` (Python/Pillow/NumPy/OpenCV).
- **101-суставный пешеход NVIDIA** — переиспользуем подход из `D:\go2-inspection\tools\isaac\humanoid_actor.py`.

## 4. Среда разработки (Windows + PowerShell 5.1)
- Оболочка: **Windows PowerShell 5.1** (не bash и не pwsh 7: без `&&`/`||`, используй `;` и проверку `$LASTEXITCODE`).
- Python: `3.12.8`. Node/npm: для сборки `frontend/` (`npx tsc --noEmit`, `npm run build`).
- Писать все файлы в UTF-8 без BOM.
- Пользователь предпочитает краткие, понятные объяснения на русском.

## 5. Контракты и границы владения (Swarm)
Перед редактированием обязательно прочитай:
1. `PLAN.md`
2. `robots/cleanbot_s1.json`
3. `adapters/base.py`
4. `docs/contracts/CLEANER_HAL_AND_RESOURCES.md`
5. `docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md`
6. `docs/contracts/API_DB_AND_FSM_CONTRACT.md`

Не нарушай границы файлов своего воркера из `docs/contracts/CLEANER_HAL_AND_RESOURCES.md` (раздел 5) и не меняй публичные контракты без согласования с координатором.
