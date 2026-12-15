# Готовый промпт для запуска `/swarm` в новом чате

Открой папку **`D:\IsaacSim-cleaner`** в Antigravity, создай **новый чат** и отправь следующий текст целиком:

---

```text
/swarm Собери с нуля 3-модульный Sim-to-Real комплекс автономного робота CleanBot S1 по PLAN.md и контрактам в docs/contracts/ (Приоритет №1 — зимняя уборка снега отвалом/шнекоротором на уличной площади street_plaza; Модуль №2 — сменный модуль пылесоса внутри кампуса campus_hall).

Обязательно перед спавном воркеров прочитай:
- PLAN.md
- AGENTS.md
- docs/concept_render_proto.jpg (через read_file — ОСНОВНОЙ эталон полевого прототипа V1: рама из алюминиевого профиля + E-STOP + красный бокс + фиолетовый шнекоротор!)
- docs/concept_render.jpg (через read_file — целевая коммерческая эстетика V2)
- docs/concept_sketch.jpg (через read_file — принципиальная схема модульности)
- robots/cleanbot_s1.json
- adapters/base.py
- docs/contracts/CLEANER_HAL_AND_RESOURCES.md
- docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md
- docs/contracts/API_DB_AND_FSM_CONTRACT.md
- sites/street_plaza/site.json (зимняя локация по умолчанию!) и sites/campus_hall/site.json

Жёсткие правила для всех воркеров:
1. D:\go2-inspection — строго READ-ONLY донор (читать и адаптировать паттерны можно, менять там ничего нельзя).
2. Никто из параллельных воркеров НЕ запускает Isaac Sim и НЕ подключается к живому Kit (:8226/:8227). Все 3D-ассеты и USD-сцены собираются и валидируются офлайн (Blender 5.0 + Python pxr + unittest).
3. Платные 3D API (Meshy/Tripo API) НЕ использовать. Для продакшн-вида робота CleanBot S1:
   - Чёрная база (DriveBase): приоритетная ссылка на заводской CAD-ровер Clearpath Husky/Jackal из Isaac Sim assets library + качественный 4WD фолбэк из Blender 5.0 для офлайн-сборки, плюс автоподхват кастомных .glb из robots/cleanbot_s1.json -> custom_glb_overrides.
   - Красный верхний модуль (PerceptionDeck): фрезерованный сенсорно-вычислительный бокс + 360 LiDAR (Ouster/Velodyne стиль), 2 камеры с обогреваемыми козырьками, LED-полоса.
   - Фиолетовый сменный передний Г-образный модуль (CleaningAttachment): ДВА сменных агрегата в Blender 5.0 ("C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python ...): (A) snow_plow_auger_shell.usdc — металлический отвал-лопата + спиральный шнек + поворотный желоб выброса снега (БЕЗ вакуума!); (B) indoor_vacuum_shell.usdc — щётки + всасывающая дека + бункер сухого мусора.
   - ОБЯЗАТЕЛЬНО отрендерить ОБЕ конфигурации робота с 4 ракурсов (front, side, iso_34, top) в reports/scene_preview/cleanbot_snow_views.png и cleanbot_vacuum_views.png и проверить глазами через read_file!
4. Жёсткий Sim-to-Real interlock в HAL и миссии:
   - Чёрный (DriveBase) отвечает только за движение;
   - Фиолетовый (CleaningAttachment) включает шнек/отвал или щётки/пылесос ТОЛЬКО когда drive_base_moving=True, attachment_coupled=True, mode != idle и нет E-STOP;
   - Красный (PerceptionDeck) анализирует среду и контролирует налипание мокрого снега на оптику (sensor_occlusion_pct >= 45% -> обогрев оптики sensor_deicing или возврат на тёплую базу).
   - В кампусном режиме пылесоса лужи (wet_hazard) и крупные объекты (large_obstacle) строго объезжаются, не всасываются!
5. Не менять зафиксированные общие контракты (adapters/base.py, robots/cleanbot_s1.json, sites/*/site.json) без согласования с координатором.
6. Среда: Windows PowerShell 5.1 (без &&/||, файлы строго UTF-8 без BOM).

Нарежь 4 параллельных воркера с workspace="share" строго по матрице владения из docs/contracts/CLEANER_HAL_AND_RESOURCES.md (раздел 4):

1) assets-scene-robot:
   - Сначала открой docs/concept_render_proto.jpg, docs/concept_render.jpg и docs/concept_sketch.jpg через read_file!
   - ВАЖНО по масштабу: на фото робот слишком маленький — в 3D и физике строим ПОЛНОРАЗМЕРНЫЙ кампусный снегоуборщик строго по robots/cleanbot_s1.json (1.42 м длина, 0.92 м ширина ковша, 1.04 м высота, колёса d=38 см с цепями!).
   - Эстетика V1->V2: за основу берём полевой прототип V1 (4WD база на алюминиевом конструкционном профиле 40x40, видимый жёлто-красный грибок E-STOP, батареи, передняя сцепка, красный верхний защитный бокс с LiDAR/камерами/антенной, фиолетовый шнекороторный ковш со стальным зубчатым шнеком, 2 LED-фарами и поворотным желобом), с аккуратными скошенными фасками в духе V2; плюс сменный фиолетовый модуль пылесоса в том же стиле.
   - Blender MCP НЕ нужен: используй headless Blender 5.0 ("C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python ...), ОБЯЗАТЕЛЬНО рендерь 4 ракурса обеих сборок в reports/scene_preview/ и проверяй глазами через read_file!
   - Скрипт Blender 5.0 headless (tools/blender/build_cleanbot_assets.py) для генерации детализированных промышленных 3D-мешей: drive_base_shell.usdc (4WD внедорожное шасси со сцепкой), perception_deck_shell.usdc (красный сенсорный блок с LiDAR/камерами), snow_plow_auger_shell.usdc (фиолетовый отвал + шнек + поворотный желоб выброса), indoor_vacuum_shell.usdc (фиолетовый пылесос с бункером), service_dock.usdc, мебель, фонари, дорожный конус, рюкзак и сугробы/мусор. Обязательный рендер 4 ракурсов обеих сборок + проверка глазами через read_file!
   - PBR-текстуры через image-generator + генерация normal/roughness карт: зимняя мокрая/тёмная брусчатка, свежий/мокрый снег, глянцевый лёд, керамогранит кампуса, вывески станций.
   - tools/isaac/build_cleanbot.py -> scenes/cleanbot_s1.usd (3 раздельных прима /World/Robot/DriveBase, /World/Robot/PerceptionDeck, /World/Robot/CleaningAttachment с поддержкой Clearpath Husky/Jackal CAD и custom_*.glb, PhysX 4WD колёсами, вращающимся шнеком, поворотным желобом, щётками, LED, LiDAR и 2 камерами).
   - Генераторы двух PBR-сцен: tools/isaac/build_street_plaza.py -> scenes/street_plaza.usda (ЗИМНЯЯ площадь со снегом/сугробами/наледью/зонами отвала, тёплой станцией, 101-суставным пешеходом, 3 вариантами света day/dusk/night) и tools/isaac/build_campus_hall.py -> scenes/campus_hall.usda (кампус с сухим мусором, талой лужей, рюкзаком, базой пылесоса).
   - tools/isaac/live_scene_controller.py (:8227 + камера :8765, переключение сменного модуля, расчистка 3D-снега до брусчатки + рост сугроба в зоне сброса) и tools/isaac/start_cleaner.py.
   - Тесты tests/test_scenes_usd.py (валидация 3 модулей, обеих сцен, координат из site.json).

2) cv-planner:
   - planner/coverage_planner.py (сетка 0.75 м для снега / 0.60 м для кампуса — по robots/cleanbot_s1.json, змейка + кромки, расчёт угла выброса желоба chute_angle_deg в сторону обочины/зоны отвала, сохранение индекса для возобновления, подсчёт м², м³ снега и %).
   - planner/obstacle_avoidance.py (A* обход препятствий и луж, возврат на базу) и planner/safety_supervisor.py (стоп <1.2 м перед пешеходом, ожидание 8 с, реакция на sensor_occlusion_pct >= 45%, E-STOP).
   - sim/debris_simulator.py (генерация реалистичных 1280x720 кадров: зимняя брусчатка с сухим/мокрым снегом, наледью, конусом и эффектом налипшего мокрого снега на линзе камеры; плюс кампус с сухим мусором, талой лужей и рюкзаком; чистые кадры «после»).
   - cv/ (pixel-only OpenCV: pipeline.py, debris_detector.py, cleanliness_eval.py, annotator.py, backends.py с заготовкой ONNX/YOLO). Классифицирует dry_snow, wet_snow, ice_patch, dry_trash, wet_hazard, large_obstacle + оценивает sensor_occlusion_pct по пикселям! Строго без импортов omni/pxr/sim/backend/mission!
   - Тесты tests/test_cv_no_truth_leak.py, tests/test_cv_pipeline.py, tests/test_coverage_planner.py.

3) backend-mission:
   - adapters/resource_sim.py (батарея, снег м³/кг, налипание мокрого снега на датчики + обогрев, бункер пылесоса в кампусе), adapters/mock_cleaner.py (автономный стенд, street_plaza зима по умолчанию, переключение на campus_hall + смена модуля, соблюдение 3-модульного interlock), adapters/sim_cleaner.py (:8227 + :8765), adapters/real_cleaner.py (ROS 2 / CAN каркас по robots/cleanbot_s1.json).
   - mission/fsm.py (все состояния включая spot_cleaning и sensor_deicing), mission/outbox.py, mission/faults.py, mission/demo_scenarios.py (все 7 сценариев из контракта №3), mission/manager.py (полный цикл с interlock, автообогревом датчиков, возвратом на базу и точным возобновлением).
   - backend/database.py (SQLite 3 WAL, все 9 таблиц), backend/seed.py (2 локации, street_plaza активна по умолчанию + 2 исторические смены с реальными CV-снимками «до/после»), backend/camera_stream.py, backend/reports.py (кириллический PDF reportlab с миниатюрами + UTF-8 BOM CSV), backend/system_manager.py, backend/main.py (все REST и WS /ws/telemetry 10 Гц + /ws/events).
   - Zero-CLI запуск: launcher.py, Cleaner_Mock_Start.bat, Cleaner_Full_3D_Start.bat.
   - Тесты tests/test_hal_and_resources.py, tests/test_mission_fsm.py, tests/test_demo_scenarios.py, tests/test_backend_api.py.

4) frontend-scada:
   - React 18 + TypeScript + Vite + Tailwind + Lucide + Recharts в frontend/ (можно переиспользовать чистую архитектуру из D:\go2-inspection\frontend).
   - 6 экранов на русском строго по docs/contracts/API_DB_AND_FSM_CONTRACT.md:
     * Обзор (переключатель «Улица · Зима (Снег) ↔ Кампус · Пылесос», живой виджет 3 модулей Чёрный/Красный/Фиолетовый + индикатор Interlock, датчики: Батарея / Убрано снега м³ / Залепление датчиков % / Бункер пылесоса %);
     * Активная уборка (живая камера + CV оверлей, управление отвалом/шнеком и углом желоба ИЛИ режимом пылесоса, кнопка обогрева датчиков, Teleop WASD/QE, E-STOP);
     * Интерактивная карта 60 FPS Canvas (заснеженная площадь с расчищаемым следом до брусчатки, зоны отвала снега, маркеры наледи/препятствий/мусора с Lightbox До/После, LiDAR);
     * Редактор зон и сменного модуля;
     * Инциденты и аналитика (графики, верификация, отметки гололёда);
     * Отчёты (акты уборки PDF/CSV).
   - Выдвижная панель «Демо в 1 клик» со всеми 7 сценариями (приоритет: зимняя снегоуборка, налипание мокрого снега на датчики, смена модуля на кампусный пылесос и т.д.) + свет День/Сумерки/Ночь.
   - Проверка npx tsc --noEmit и npm run build в frontend/dist/.

После завершения 4 воркеров координатор последовательно мёржит их ветки в main, решает стыковочные мелочи и запускает 5-го воркера qa-integrator:
- Полный прогон python -m unittest discover -s tests -v (100% PASS).
- Запуск локального сервера в Mock-режиме и визуальный QA веб-пульта через Chrome DevTools (1440x900, 0 ошибок консоли, 0 битых картинок, проверка зимней локации по умолчанию, переключения на кампус/пылесос и демо-сценариев).
- Обновление README.md, docs/DEMO_RUNBOOK.md и отчёта reports/final_verification/.
- Подготовка инструкции для пользователя по запуску Isaac Sim 6.1 двойным кликом для финального живого 3D-прогона.
```
