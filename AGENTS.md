# AGENTS.md — Правила работы в репозитории `D:\IsaacSim-cleaner`

## 1. Контекст и донорский репозиторий
- Этот репозиторий (`D:\IsaacSim-cleaner`) — модульный Sim-to-Real цифровой двойник **всесезонного гусеничного робота CleanBot S1 (в стиле Yarbo Core)** с 3 сменными передними модулями:
  1. **Приоритет №1 (`street_plaza` + `winter`, по умолчанию):** зимняя снегоуборка — фиолетовый **шнекоротор (выброс до 12 м) + отвал-бульдозер**, сухой/мокрый снег, наледь, **налипание мокрого снега на датчики** (+ обогрев), плоская **беспроводная зарядная плита с подогревом**.
  2. **Модуль №2 (`street_plaza` + `autumn`):** осенняя уборка двора — фиолетовый **листодув (до 305 км/ч)**, сдувающий опавшую листву в зоны сбора.
  3. **Модуль №3 (`campus_hall` + `indoor`):** уборка помещений кампуса — фиолетовый **пылесос с бункером 35 л** (объезжает лужи `wet_hazard` и крупные предметы `large_obstacle`).
- Репозиторий **`D:\go2-inspection` — строго READ-ONLY донор!** Никогда не изменяй файлы в `D:\go2-inspection`. Читай его как проверенный образец (`adapters/`, `mission/`, `tools/isaac/live_scene_controller.py`, `humanoid_actor.py`, `backend/`, `frontend/`, `tests/test_cv_no_truth_leak.py`).

## 2. Железные правила NVIDIA Isaac Sim 6.1
- Установка: `D:\isaacsim` (6.1.0). Навыки: `D:\isaacsim\skills\`.
- **НИКОГДА не запускай Kit / Isaac Sim из-под агента.** Пользователь запускает Isaac Sim вручную двойным кликом.
- Управление живым Kit: `python_server` на `127.0.0.1:8226` / `:8227` (`isaacsim_send.py --file <script.py>`), файлы строго UTF-8 без BOM.
- **Перед `new_stage` / `open_stage`:** обязательно `timeline.stop()` и ~10 кадров ожидания.
- **Камеры и аннотаторы:** никогда не ставить рендер на паузу и не закрывать render product при активных аннотаторах (иначе CUDA error 700). Закрывать на `StageEventType.CLOSING`.
- **Физика одного робота:** CPU быстрее GPU (`enableGPUDynamics=False`, broadphase `MBP`). Для **гусеничной базы** в PhysX используй 3 скрытых ведущих катка-колеса с каждой стороны (`RevoluteJoint` velocity drive с высоким трением) внутри визуальных резиновых гусениц — это даёт идеальную стабильность и разворот на месте без багов PhysX!
- **Правило для Swarm:** параллельные воркеры **НЕ обращаются к живому Isaac Sim (`:8226`/`:8227`)**. К живому Kit подключается **только один** финальный интегратор после слияния веток.

## 3. Бесплатный 3D-пайплайн продакшн-уровня (0 ₽, Blender MCP НЕ нужен)
- **Обязательные визуальные эталоны:** перед моделированием открой через `read_file`:
  - `docs/concept_render_yarbo.jpg` — **ГЛАВНЫЙ визуальный эталон** (гусеничная чёрная база в стиле Yarbo Core на резиновых гусеницах + красный верхний аналитический модуль с 2 RTK-антеннами, LiDAR и камерами + фиолетовый шнекороторный снегоуборщик со стальным зубчатым шнеком, 2 LED-фарами и поворотным желобом).
  - `docs/concept_sketch.jpg` — принципиальная схема 3-модульной архитектуры.
  - `docs/concept_render_proto.jpg` и `docs/concept_render.jpg` — дополнительные ориентиры по деталям (E-STOP, маркировка, фаски).
- **Полноразмерный масштаб** (строго по `robots/cleanbot_s1.json`): `1.38 × 0.92 × 1.04 м`, гусеницы длиной `0.86 м` и шириной `0.14 м`, ширина захвата снега `0.92 м`.
- **Слот под кастомные `.glb`:** `tools/isaac/build_cleanbot.py` автоматически проверяет `robots/cleanbot_s1.json -> custom_glb_overrides` (`assets/meshes/custom_*.glb`).
- **Blender 5.0 headless (MCP не требуется!):** `"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python tools/blender/<script>.py`
  - **ОБЯЗАТЕЛЬНЫЙ визуальный контроль:** скрипт рендерит робота во всех 3 конфигурациях (`snow_blower_plow`, `leaf_blower`, `indoor_vacuum`) с 4 ракурсов (`front`, `side`, `iso_34`, `top`) в `reports/scene_preview/`, а агент открывает эти PNG через `read_file` и доводит пропорции гусениц, фаски, шнек, раструб и E-STOP до уровня `docs/concept_render_yarbo.jpg`!
- **Текстуры и ассеты:** встроенный `image-generator` (зимняя мокрая брусчатка, снег, лёд, осенняя брусчатка с листвой, керамогранит кампуса) + `normal`/`roughness` на Python + PolyHaven CC0 + 101-суставный пешеход NVIDIA (`humanoid_actor.py`).

## 4. Среда разработки (Windows + PowerShell 5.1)
- Оболочка: **Windows PowerShell 5.1** (без `&&`/`||`, используй `;` и проверку `$LASTEXITCODE`).
- Python: `3.12.8`. Node/npm для `frontend/`. Все файлы UTF-8 без BOM.

## 5. Контракты и границы владения (Swarm)
Перед работой прочитай `PLAN.md`, `docs/concept_render_yarbo.jpg`, `robots/cleanbot_s1.json`, `adapters/base.py` и все 3 контракта в `docs/contracts/`. Не меняй зафиксированные контракты без координатора.
