# Готовый промпт для запуска `/swarm` в новом чате

Открой папку **`D:\IsaacSim-cleaner`** в Antigravity, создай **новый чат** и отправь следующий текст целиком:

---

```text
/swarm Собери с нуля автономный комплекс робота-уборщика CleanBot S1 по PLAN.md и контрактам в docs/contracts/.

Обязательно перед спавном воркеров прочитай:
- PLAN.md
- AGENTS.md
- docs/concept_sketch.jpg (через read_file — обязательный референс 3-модульного робота!)
- robots/cleanbot_s1.json
- adapters/base.py
- docs/contracts/CLEANER_HAL_AND_RESOURCES.md
- docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md
- docs/contracts/API_DB_AND_FSM_CONTRACT.md
- sites/campus_hall/site.json и sites/street_plaza/site.json

Жёсткие правила для всех воркеров:
1. D:\go2-inspection — строго READ-ONLY донор (читать и адаптировать паттерны можно, менять там ничего нельзя).
2. Никто из параллельных воркеров НЕ запускает Isaac Sim и НЕ подключается к живому Kit (:8226/:8227). Все 3D-ассеты и USD-сцены собираются и валидируются офлайн (Blender 5.0 + Python pxr + unittest).
3. Платные 3D API (Meshy/Tripo) НЕ использовать. Для красивого 3-модульного промышленного робота CleanBot S1 (Чёрный DriveBase + Красный PerceptionDeck + Фиолетовый передний Г-образный CleaningAttachment), док-станции, мебели и мусора использовать Blender 5.0 (через подключённый Blender MCP ИЛИ headless "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python ...), ОБЯЗАТЕЛЬНО рендерить 4 ракурса в reports/scene_preview/ и проверять глазами через read_file!
4. Жёсткий Sim-to-Real interlock в HAL и миссии: CleaningAttachment чистит ТОЛЬКО если DriveBase едет и режим != idle (без E-STOP); PerceptionDeck анализирует при движении/сканировании. Отобразить статус всех 3 модулей в телеметрии и SCADA-пульте.
5. Не менять зафиксированные общие контракты (adapters/base.py, robots/cleanbot_s1.json, sites/*/site.json) без согласования с координатором.
6. Среда: Windows PowerShell 5.1 (без &&/||, файлы строго UTF-8 без BOM).

Нарежь 4 параллельных воркера с workspace="share" строго по матрице владения из docs/contracts/CLEANER_HAL_AND_RESOURCES.md (раздел 4):

1) assets-scene-robot:
   - Сначала открой docs/concept_sketch.jpg через read_file!
   - Скрипт Blender 5.0 (tools/blender/build_cleanbot_assets.py, либо интерактивно через Blender MCP если подключён) для генерации реалистичных промышленных 3D-мешей трёх модулей: drive_base_shell.usdc (4-колёсное чёрное шасси со сцепкой), perception_deck_shell.usdc (верхний сенсорно-вычислительный модуль с красными акцентами), cleaning_attachment_shell.usdc (передний Г-образный навесной модуль уборки с фиолетовыми акцентами, нижней декой и вертикальным бункером/баками), плюс service_dock.usdc, мебель и 3D-мусор.
   - ОБЯЗАТЕЛЬНО отрендерить сборку CleanBot S1 с 4 ракурсов (front, side, iso_34, top) в reports/scene_preview/cleanbot_views.png и проверить глазами через read_file, итеративно доводя форму и пропорции до уровня реального промышленного робота!
   - PBR-текстуры (керамогранит кампуса, брусчатка, тактильная плитка, указатели, пятна) через image-generator + генерация normal/roughness карт.
   - OpenUSD-сборка робота (tools/isaac/build_cleanbot.py -> scenes/cleanbot_s1.usd) с 3 раздельными примами (/World/Robot/DriveBase, /World/Robot/PerceptionDeck, /World/Robot/CleaningAttachment), PhysX 4WD колёсами, вращающимися боковыми щётками, скребком, LED-полосой, LiDAR и 2 камерами.
   - Генераторы двух PBR-сцен (tools/isaac/build_campus_hall.py -> scenes/campus_hall.usda и tools/isaac/build_street_plaza.py -> scenes/street_plaza.usda) с 101-суставным пешеходом (по образцу D:\go2-inspection\tools\isaac\humanoid_actor.py), док-станцией, живым 3D-мусором и 3 вариантами света (day/dusk/night).
   - tools/isaac/live_scene_controller.py (:8227 + камера :8765) и tools/isaac/start_cleaner.py.
   - Офлайн-валидатор и тесты tests/test_scenes_usd.py (проверка prim tree 3 модулей, коллизий, координат из site.json).

2) cv-planner:
   - planner/coverage_planner.py (сетка 0.5 м, змейка + периметр, учёт препятствий + буфер 0.48 м, сохранение индекса для возобновления, подсчёт м² и %).
   - planner/obstacle_avoidance.py (A* обход, возврат на док-станцию) и planner/safety_supervisor.py (стоп <1.2 м, ожидание 8 с, перестроение, E-STOP).
   - sim/debris_simulator.py (генерация реалистичных 1280x720 синтетических кадров пола кампуса и улицы с мусором/листьями/разливами/препятствиями и чистых кадров «после»).
   - cv/ (pixel-only OpenCV: pipeline.py, debris_detector.py, cleanliness_eval.py, annotator.py, backends.py с заготовкой ONNX/YOLO). Строго без импортов omni/pxr/sim/backend/mission!
   - Тесты tests/test_cv_no_truth_leak.py, tests/test_cv_pipeline.py (бенчмарк на всех 4 классах + до/после + скорость CPU), tests/test_coverage_planner.py.

3) backend-mission:
   - adapters/resource_sim.py, adapters/mock_cleaner.py (полноценный автономный стенд для обеих локаций с LiDAR, пешеходом, сбором мусора, сервисной базой и кадрами от sim/debris_simulator.py), adapters/sim_cleaner.py (TCP :8227 + HTTP :8765), adapters/real_cleaner.py (каркас ROS 2 + watchdog).
   - mission/fsm.py (15 состояний), mission/outbox.py, mission/faults.py, mission/demo_scenarios.py (все 7 сценариев), mission/manager.py (полный цикл уборки, spot_cleaning, возврат на базу при истощении любого ресурса, точное возобновление).
   - backend/database.py (SQLite 3 WAL, все 9 таблиц), backend/seed.py (авто-сидирование 2 локаций + 2 исторических смен с реальными CV-снимками до/после), backend/camera_stream.py, backend/reports.py (кириллический PDF reportlab с миниатюрами + UTF-8 BOM CSV), backend/system_manager.py, backend/main.py (все REST и WS /ws/telemetry 10 Гц + /ws/events).
   - Zero-CLI запуск: launcher.py, Cleaner_Mock_Start.bat, Cleaner_Full_3D_Start.bat.
   - Тесты tests/test_hal_and_resources.py, tests/test_mission_fsm.py, tests/test_demo_scenarios.py, tests/test_backend_api.py.

4) frontend-scada:
   - React 18 + TypeScript + Vite + Tailwind + Lucide + Recharts в frontend/ (можно переиспользовать чистую структуру и стили из D:\go2-inspection\frontend).
   - 6 экранов на русском строго по docs/contracts/API_DB_AND_FSM_CONTRACT.md: Обзор (с переключателем Кампус/Улица и виджетами Батарея/Бункер/Вода), Активная уборка (живая камера + CV оверлей + Teleop WASD/QE + E-STOP + статус щёток), Интерактивная карта 60 FPS Canvas (теплокарта загрязнений, закрашиваемый след убранных м², маркеры инцидентов с Lightbox До/После, LiDAR), Редактор зон и режимов (Сухая/Влажная/Турбо), Инциденты и аналитика (графики, верификация), Отчёты (PDF/CSV).
   - Выдвижная панель «Демо в 1 клик» со всеми 7 сценариями и переключением освещения (День/Сумерки/Ночь).
   - Проверка npx tsc --noEmit и npm run build в frontend/dist/.

После завершения 4 воркеров координатор последовательно мёржит их ветки в main, решает стыковочные мелочи и запускает 5-го воркера qa-integrator:
- Полный прогон python -m unittest discover -s tests -v (100% PASS).
- Запуск локального сервера в Mock-режиме и визуальный QA веб-пульта через Chrome DevTools (1440x900, 0 ошибок консоли, 0 битых картинок, проверка переключения Кампус/Улица и демо-сценариев).
- Обновление README.md, docs/DEMO_RUNBOOK.md и отчёта reports/final_verification/.
- Подготовка инструкции для пользователя, чтобы он двойным кликом открыл Isaac Sim 6.1 и мы провели финальную живую 3D-проверку обеих локаций.
```
