# Архитектурный план: Автономный робот-уборщик CleanBot S1 (`D:\IsaacSim-cleaner`)

Независимый проект цифрового двойника автономного робота-уборщика для больших помещений кампусов и уличных площадей, построенный на проверенном инженерном фундаменте `D:\go2-inspection` (read-only донор).

---

## 1. Ключевые продуктовые и технические решения

| Параметр | Принятое решение |
| :--- | :--- |
| **Локации (2 переключаемых пресета)** | 1) **`campus_hall`** (`32 × 24 м`) — крытый атриум, коридор лекториев, коворкинг с кофе-поинтом, вестибюль (сухая + влажная уборка).<br>2) **`street_plaza`** (`40 × 28 м`) — пешеходная площадь кампуса, аллея, сквер со скамейками, входная группа (сухое подметание, 3 режима света: День / Сумерки / Ночь). |
| **Робот `CleanBot S1` (3-модульный Sim-to-Real)** | Компоновка по эскизу `docs/concept_sketch.jpg` (`1.18 × 0.68 × 0.82 м`):<br>1) **Чёрный (`DriveBase`)** — 4-колёсное тяговое шасси (`cmd_vel` → ехать).<br>2) **Красный (`PerceptionDeck`)** — верхняя сенсорно-вычислительная надстройка (LiDAR, 2 камеры, CV, LED; анализирует при движении).<br>3) **Фиолетовый (`CleaningAttachment`)** — передний Г-образный съёмный уборочный блок на сцепке (щётки/скребок внизу + башня бункера/воды спереди; interlock — чистит, только когда база едет). Готов маппинг ROS 2 / CAN топиков. |
| **Сервисная станция и ресурсы** | Полная автономная док-станция: **зарядка батареи + автосброс бункера мусора + долив чистой / слив грязной воды** (в кампусе). Автовозврат при истощении любого ресурса и точное продолжение уборки с первой неубранной клетки. |
| **Планировщик покрытия (CPP)** | Разбиение зон на сетку `0.5 × 0.5 м` (ширина захвата `0.62 м`), змейка (boustrophedon) + проход вдоль кромок + A* локальный объезд препятствий по LiDAR + точечный турбо-дожим найденных пятен. |
| **Компьютерное зрение (CV)** | Независимый **pixel-only OpenCV** на CPU (~20–35 мс, AST-тест 0% утечки эталона): классификация `dry_trash` / `leaves` / `liquid_spill` / `large_obstacle`, проверка чистоты «до / после», живой оверлей на видеопотоке + слот `DebrisDetectorBackend` под ONNX/YOLO. |
| **Бесплатный пайплайн 3D-ассетов (0 ₽)** | **Blender 5.0 (headless Python `bpy`)** для sleek промышленного корпуса робота, станции и пропсов (`.usdc`/`.glb`) + **ИИ-генерация текстур (Nano Banana)** + **PolyHaven CC0** + **NVIDIA 101-суставный пешеход** + **живой 3D-мусор, исчезающий под щётками, и влажный след**. |
| **Симуляция и запуск в 1 клик** | **NVIDIA Isaac Sim 6.1 (Full 3D)** (`:8227` + камера `:8765`) + **автономный Mock-стенд (1 клик без GPU)**. Чистый `CleanerHAL` готов к подключению ROS 2 Nav2 и реального железа. |
| **SCADA-пульт и 7 демо-сценариев** | React 18 + TS + Vite + Tailwind + Recharts + 60 FPS Canvas (6 экранов на русском: Обзор, Активная уборка + CV + Teleop, Интерактивная карта покрытия и теплокарта, Редактор зон/режимов, Инциденты «До/После», Отчёты PDF/CSV) + выдвижная панель **7 демо-сценариев в 1 клик**. |

---

## 2. Архитектура комплекса

```mermaid
flowchart LR
    subgraph SIM["NVIDIA Isaac Sim 6.1 (OpenUSD + RTX)"]
        BOT["CleanBot S1 (Diff-Drive)\nBodyShell (Blender 5.0) • 2 щётки • Скребок • LiDAR • 2 камеры • LED"]
        SCENES["2 локации: Campus Hall (32x24 м) / Street Plaza (40x28 м)\nПешеходы (101 сустав) • Живой 3D-мусор • Мокрый след"]
        DOCK["Сервисная база\nЗарядка + Сброс бункера + Вода"]
    end

    subgraph BRIDGE["Мост и автономный стенд"]
        KIT["Kit Bridge :8227\nLiveCleanerController"]
        CAM["Camera HTTP :8765\n1280x720 JPEG <15 мс"]
        MOCK["MockCleanerAdapter\n(1-клик стенд без GPU)"]
    end

    subgraph CORE["Бэкенд + CPP + CV (Python / FastAPI)"]
        HAL["CleanerHAL (adapters/base.py)\nSimCleaner / MockCleaner / RealCleaner"]
        CPP["Coverage Planner (planner/)\nЗмейка • Сетка м² • A* объезд • Безопасность"]
        CV["CV Pipeline (cv/, Pixel-Only)\nOpenCV: Мусор • Листья • Разлив • Препятствия • До/После"]
        FSM["MissionManager + ResourceSim (mission/)\n15-состояний FSM • Батарея/Бункер/Вода • Outbox"]
        DB[("SQLite 3 WAL (backend/)\nЗоны • Клетки • Инциденты • Сервис • PDF/CSV")]
    end

    UI["SCADA Пульт Диспетчера (frontend/)\nWS 10 Гц • Теплокарта 60 FPS • 7 Демо в 1 клик"]

    BOT <--> KIT
    SCENES <--> KIT
    DOCK <--> KIT
    BOT --> CAM
    KIT <--> HAL
    CAM --> HAL
    MOCK <--> HAL
    HAL --> CV
    CPP <--> FSM
    CV --> FSM
    HAL <--> FSM
    FSM <--> DB
    DB <--> UI
    FSM <--> UI
```

---

## 3. Структура репозитория

| Каталог / файл | Назначение |
| :--- | :--- |
| `PLAN.md`, `AGENTS.md`, `docs/contracts/` | План, правила Isaac Sim/Blender/Swarm, строгие контракты подсистем |
| `robots/cleanbot_s1.json` | Единый источник правды по габаритам, приводам, сенсорам и ёмкостям CleanBot S1 |
| `adapters/` | `CleanerHAL` (`base.py`), `resource_sim.py`, `mock_cleaner.py`, `sim_cleaner.py`, `real_cleaner.py` |
| `planner/` | Планировщик покрытия `coverage_planner.py`, карта проходимости + A* (`obstacle_avoidance.py`), супервизор безопасности (`safety_supervisor.py`) |
| `cv/` | Независимый pixel-only OpenCV-конвейер (`pipeline.py`, `debris_detector.py`, `cleanliness_eval.py`, `annotator.py`, интерфейс `backends.py` под ONNX/YOLO) |
| `sim/` | Генератор синтетических кадров пола и загрязнений `debris_simulator.py` (для Mock-стенда и CV-бенчмарков без утечки ground-truth) |
| `mission/` | 15-состояний FSM (`fsm.py`), `MissionManager` (`manager.py`), `PersistentOutbox` (`outbox.py`), контроллер сбоев (`faults.py`), 7 демо-сценариев (`demo_scenarios.py`) |
| `backend/` | FastAPI + WebSockets (`/ws/telemetry`, `/ws/events`), SQLite WAL (`database.py`), PDF/CSV отчёты (`reports.py`), `camera_stream.py`, `system_manager.py`, `seed.py` |
| `frontend/` | React 18 + TypeScript + Vite + Tailwind + Recharts SCADA-пульт (6 экранов + 60 FPS карта покрытия + DemoDrawer + Teleop) |
| `tools/blender/` | Headless Blender 5.0 скрипты генерации sleek 3D-корпуса `CleanBot S1`, док-станции и пропсов в `.usdc`/`.glb` |
| `tools/isaac/` | Генераторы OpenUSD-сцен (`build_cleanbot.py`, `build_campus_hall.py`, `build_street_plaza.py`), `live_scene_controller.py`, `start_cleaner.py`, `humanoid_actor.py`, валидаторы |
| `sites/campus_hall/`, `sites/street_plaza/` | Метаданные локаций `site.json`, зоны уборки, препятствия, док-станция, стартовые точки мусора |
| `assets/`, `scenes/` | Сгенерированные PBR-текстуры, 3D-меши Blender/CC0 и собранные сцены `campus_hall.usda`, `street_plaza.usda`, `cleanbot_s1.usd` |
| `tests/` | Автотесты `unittest` (HAL, CPP, CV + AST zero-leak, FSM, 7 демо-сценариев, API/DB, OpenUSD валидация сцен) |
| `launcher.py`, `Cleaner_Mock_Start.bat`, `Cleaner_Full_3D_Start.bat` | Запуск комплекса в 1 клик (Zero-CLI) |

---

## 4. Критерии готовности (Definition of Done)

1. **Автотесты:** 100% зелёный прогон `python -m unittest discover -s tests -v`, включая `test_cv_no_truth_leak.py`, проверку обеих локаций (`campus_hall` и `street_plaza`), планировщика покрытия, всех 7 демо-сценариев и PDF/CSV-отчётов.
2. **Фронтенд:** `npx tsc --noEmit` и `npm run build` с 0 ошибками; визуальный QA через Chrome DevTools (`1440×900`, 0 ошибок консоли, 0 JS-исключений, 0 битых `<img>`).
3. **OpenUSD и Blender 5.0 ассеты:** сгенерирован красивый промышленный корпус `CleanBot S1` + обе PBR-сцены (`campus_hall.usda`, `street_plaza.usda`), пройдена офлайн-валидация OpenUSD (0 пересечений, корректные коллайдеры, док-станции, зоны и примы мусора).
4. **Живой 3D-прогон в Isaac Sim 6.1:** после слияния веток интегратор подтверждает работу робота, вращение щёток, исчезновение мусора, живую камеру `:8765` и возврат на станцию в живом Isaac Sim 6.1.
