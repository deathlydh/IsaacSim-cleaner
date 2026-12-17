> **[ARCHIVED / Этап 0 — Исторический промпт начальной сборки]**
>
> Данный документ сохранён исключительно как исторический артефакт Этапа 0 (первичной постановки задачи до итераций Этапов 1–6) и **не отражает** финальную архитектуру Engineering MVP (4WD база, 4 камеры, ONNX YOLO + OpenCV CV, WSL2 ROS 2 Humble Nav2/SLAM, Watchdog 0.5 с, Чёрный ящик 5 Гц и единый веб-оркестратор `CleanBot_Start.bat`).
>
> **Актуальная документация комплекса CleanBot S1:**
> - [`README.md`](README.md) — актуальный обзор, 1-клик запуск через `CleanBot_Start.bat` и панель «Службы»;
> - [`docs/VERIFICATION_MATRIX.md`](docs/VERIFICATION_MATRIX.md) — полная матрица верификации требований Engineering MVP;
> - [`docs/DECISIONS.md`](docs/DECISIONS.md) — журнал архитектурных решений (ADR-001 — ADR-008);
> - [`docs/SIM_TO_REAL_TRANSFER_GUIDE.md`](docs/SIM_TO_REAL_TRANSFER_GUIDE.md) — руководство по переносу Sim-to-Real на физический робот.

---

# Готовый промпт для запуска `/swarm` в новом чате

Открой папку **`D:\IsaacSim-cleaner`** в Antigravity, создай **новый чат** и отправь следующий текст целиком:

---

```text
/swarm Собери с нуля всесезонный гусеничный 3-модульный Sim-to-Real комплекс автономного робота CleanBot S1 (в стиле Yarbo Core) по PLAN.md и контрактам в docs/contracts/.
Пресеты и сменные модули:
- Приоритет №1 (по умолчанию): Улица · Зима (street_plaza + winter) — фиолетовый снегоуборщик (шнекоротор с выбросом 2..12 м + отвал, БЕЗ вакуума), плоская беспроводная зарядная плита с подогревом.
- Модуль №2: Улица · Осень (street_plaza + autumn) — фиолетовый листодув (до 305 км/ч).
- Модуль №3: Кампус · Внутри (campus_hall + indoor) — фиолетовый пылесос с бункером 35 л и защитой фильтра от талых луж.

Обязательно перед спавном воркеров прочитай:
- PLAN.md
- AGENTS.md
- docs/concept_render_yarbo.jpg (через read_file — ГЛАВНЫЙ фотореалистичный визуальный эталон гусеничного 3-модульного робота в стиле Yarbo Core!)
- docs/concept_sketch.jpg (через read_file — принципиальная схема модульности)
- robots/cleanbot_s1.json
- adapters/base.py
- docs/contracts/CLEANER_HAL_AND_RESOURCES.md
- docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md
- docs/contracts/API_DB_AND_FSM_CONTRACT.md
- sites/street_plaza/site.json и sites/campus_hall/site.json

Жёсткие правила для всех воркеров:
1. D:\go2-inspection — строго READ-ONLY донор (читать и адаптировать паттерны можно, менять там ничего нельзя).
2. Никто из параллельных воркеров НЕ запускает Isaac Sim и НЕ подключается к живому Kit (:8226/:8227). Все 3D-ассеты и USD-сцены собираются и валидируются офлайн (Blender 5.0 headless + Python pxr + unittest).
3. Платные 3D API (Meshy/Tripo API) и Blender MCP НЕ использовать. Для продакшн-вида робота CleanBot S1 (строго по docs/concept_render_yarbo.jpg и robots/cleanbot_s1.json, полноразмерный масштаб 1.38 x 0.92 x 1.04 м):
   - Чёрная гусеничная база (DriveBase): резиновые гусеницы с грунтозацепами, катки, звёздочки, плотный матовый корпус со скосами, жёлто-красный аппаратный E-STOP, передний Quick-Hitch, задний фаркоп; в PhysX — 3 скрытых ведущих катка-колеса с каждой стороны (skid-steer differential).
   - Красный верхний модуль (PerceptionDeck): скошенный красный корпус с 2 белыми RTK-GNSS антеннами, 360 LiDAR, чёрной фронтальной маской стереокамер и радара с обогревом оптики, LED-полосой.
   - Фиолетовые 3 сменных передних модуля (CleaningAttachment): (1) snow_blower_plow_shell.usdc — металлический ковш 0.92 м со стальным зубчатым шнеком, отвалом, 2 LED-фарами и поворотным желобом выброса; (2) leaf_blower_shell.usdc — турбина-раструб листодува; (3) indoor_vacuum_shell.usdc — щётки + вакуум + бункер 35 л. Плюс автоподхват custom_*.glb.
   - ОБЯЗАТЕЛЬНО отрендерить все 3 сборки с 4 ракурсов (front, side, iso_34, top) в reports/scene_preview/ и проверить глазами через read_file, сверяя с docs/concept_render_yarbo.jpg!
4. Жёсткий Sim-to-Real interlock в HAL и миссии:
   - Чёрная гусеничная база отвечает только за движение;
   - Фиолетовый модуль (шнек/отвал, турбина листодува или щётки/пылесос) работает ТОЛЬКО когда drive_base_moving=True, attachment_coupled=True, mode != idle и нет E-STOP;
   - Красный модуль анализирует среду, контролирует RTK/LiDAR и налипание мокрого снега на оптику (sensor_occlusion_pct >= 45% -> обогрев оптики sensor_deicing или оттайка на тёплой беспроводной плите);
   - В кампусном режиме пылесоса лужи (wet_hazard) и крупные объекты (large_obstacle) строго объезжаются, не всасываются!
5. Не менять зафиксированные общие контракты (adapters/base.py, robots/cleanbot_s1.json, sites/*/site.json) без согласования с координатором.
6. Среда: Windows PowerShell 5.1 (без &&/||, файлы строго UTF-8 без BOM).

Нарежь 4 параллельных воркера с workspace="share" строго по матрице владения из docs/contracts/CLEANER_HAL_AND_RESOURCES.md (раздел 4):

1) assets-scene-robot:
   - Сначала открой docs/concept_render_yarbo.jpg и docs/concept_sketch.jpg через read_file!
   - Скрипт Blender 5.0 headless ("C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python tools/blender/build_cleanbot_assets.py) для генерации детализированных 3D-мешей: tracked_drive_base.usdc (гусеничная база Yarbo Core + E-STOP), perception_deck_shell.usdc (красный блок + 2 RTK + LiDAR + камеры), snow_blower_plow_shell.usdc, leaf_blower_shell.usdc, indoor_vacuum_shell.usdc, wireless_charging_pad.usdc (беспроводная зарядная плита с подогревом), indoor_dock.usdc, мебель, фонари, конус, рюкзак, сугробы и листья. Обязательный 4-ракурсный рендер всех 3 сборок и проверка глазами через read_file!
   - PBR-текстуры через image-generator + генерация normal/roughness карт (зимняя мокрая брусчатка, свежий/мокрый снег, наледь, осенняя листва, керамогранит кампуса).
   - tools/isaac/build_cleanbot.py -> scenes/cleanbot_s1.usd (3 раздельных прима /World/Robot/DriveBase с PhysX гусеничными катками, /World/Robot/PerceptionDeck, /World/Robot/CleaningAttachment с 3 сменными модулями + custom_*.glb).
   - Генераторы двух PBR-сцен: tools/isaac/build_street_plaza.py -> scenes/street_plaza.usda (USD-варианты winter/autumn + свет day/dusk/night, беспроводная плита с подогревом, зоны отвала, живые сугробы/листва, 101-суставный пешеход) и tools/isaac/build_campus_hall.py -> scenes/campus_hall.usda.
   - tools/isaac/live_scene_controller.py (:8227 + камера :8765, смена сезона и сменного модуля, расчистка снега/листвы/мусора) и tools/isaac/start_cleaner.py.
   - Тесты tests/test_scenes_usd.py (валидация гусеничной базы, 3 модулей, обеих сцен, координат из site.json).

2) cv-planner:
   - planner/coverage_planner.py (сетка 0.75 м снег / 0.85 м листодув / 0.60 м пылесос, змейка + кромки, динамический расчёт угла chute_angle_deg и дальности throw_distance_m 2..12 м к зонам сброса, сохранение индекса для возобновления, подсчёт м², м³ снега и %).
   - planner/obstacle_avoidance.py (A* обход препятствий и луж, возврат на беспроводную плиту) и planner/safety_supervisor.py (радар 2 м/10 м, стоп <1.2 м, ожидание 8 с, реакция на sensor_occlusion_pct >= 45%, E-STOP).
   - sim/debris_simulator.py (реалистичные 1280x720 кадры: зимняя брусчатка с сухим/мокрым снегом, наледью, конусом и налипшим мокрым снегом на оптике; осенняя брусчатка с листвой; кампус с мусором, лужей и рюкзаком; чистые кадры «после»).
   - cv/ (pixel-only OpenCV: pipeline.py, debris_detector.py, cleanliness_eval.py, annotator.py, backends.py с заготовкой ONNX/YOLO). Классифицирует dry_snow, wet_snow, ice_patch, leaves, dry_trash, wet_hazard, large_obstacle + оценивает sensor_occlusion_pct по пикселям! Строго без импортов omni/pxr/sim/backend/mission!
   - Тесты tests/test_cv_no_truth_leak.py, tests/test_cv_pipeline.py, tests/test_coverage_planner.py.

3) backend-mission:
   - adapters/resource_sim.py (батарея, снег м³/кг, поток воздуха листодува до 305 км/ч, налипание мокрого снега + обогрев, бункер пылесоса 35 л), adapters/mock_cleaner.py (автономный стенд со всеми 3 пресетами, street_plaza+winter по умолчанию, соблюдение 3-модульного interlock), adapters/sim_cleaner.py (:8227 + :8765), adapters/real_cleaner.py (ROS 2 / CAN каркас по robots/cleanbot_s1.json).
   - mission/fsm.py (16 состояний включая spot_cleaning и sensor_deicing), mission/outbox.py, mission/faults.py, mission/demo_scenarios.py (все 7 сценариев из контракта №3), mission/manager.py (полный цикл с interlock, автообогревом датчиков, возвратом на беспроводную плиту и точным возобновлением).
   - backend/database.py (SQLite 3 WAL, все 9 таблиц), backend/seed.py (2 локации + 3 исторические смены: зима, осень, кампус с реальными CV-снимками «до/после»), backend/camera_stream.py, backend/reports.py (кириллический PDF reportlab с миниатюрами + UTF-8 BOM CSV), backend/system_manager.py, backend/main.py (все REST и WS /ws/telemetry 10 Гц + /ws/events).
   - Zero-CLI запуск: launcher.py, Cleaner_Mock_Start.bat, Cleaner_Full_3D_Start.bat.
   - Тесты tests/test_hal_and_resources.py, tests/test_mission_fsm.py, tests/test_demo_scenarios.py, tests/test_backend_api.py.

4) frontend-scada:
   - React 18 + TypeScript + Vite + Tailwind + Lucide + Recharts в frontend/ (можно переиспользовать чистую архитектуру из D:\go2-inspection\frontend).
   - 6 экранов на русском строго по docs/contracts/API_DB_AND_FSM_CONTRACT.md:
     * Обзор (переключатель 3 пресетов «Зима: Снегоуборщик / Осень: Листодув / Кампус: Пылесос», живой виджет 3 модулей Чёрная гусеничная база / Красный RTK+LiDAR / Фиолетовая навеска + индикатор Interlock, датчики Батарея + Беспроводная плита / Снег м³ / Поток км/ч / Залепление датчиков % / Бункер %);
     * Активная уборка (живая камера + CV оверлей, управление шнеком/отвалом + углом и дальностью выброса 2..12 м ИЛИ листодувом ИЛИ пылесосом, кнопка обогрева датчиков, Teleop WASD/QE, E-STOP);
     * Интерактивная карта 60 FPS Canvas (заснеженная/осенняя площадь с расчищаемым следом до брусчатки, зоны отвала, беспроводная плита, маркеры наледи/препятствий/листвы/мусора с Lightbox До/После, LiDAR + сектор выброса снега);
     * Редактор зон и сменных модулей;
     * Инциденты и аналитика (графики, верификация, отметки гололёда);
     * Отчёты (акты уборки PDF/CSV).
   - Выдвижная панель «Демо в 1 клик» со всеми 7 сценариями (Зимняя снегоуборка, Налипание мокрого снега, Беспроводная зарядная плита, Пешеход + Interlock, Осень: Листодув 305 км/ч, Кампус: Пылесос + Лужа + Бункер 95%, Ночь + E-STOP) + свет День/Сумерки/Ночь.
   - Проверка npx tsc --noEmit и npm run build в frontend/dist/.

После завершения 4 воркеров координатор последовательно мёржит их ветки в main, решает стыковочные мелочи и запускает 5-го воркера qa-integrator:
- Полный прогон python -m unittest discover -s tests -v (100% PASS).
- Запуск локального сервера в Mock-режиме и визуальный QA веб-пульта через Chrome DevTools (1440x900, 0 ошибок консоли, 0 битых картинок, проверка всех 3 пресетов Зима/Осень/Кампус и демо-сценариев).
- Обновление README.md, docs/DEMO_RUNBOOK.md и отчёта reports/final_verification/.
- Подготовка инструкции для пользователя по запуску Isaac Sim 6.1 двойным кликом для финального живого 3D-прогона.
```
