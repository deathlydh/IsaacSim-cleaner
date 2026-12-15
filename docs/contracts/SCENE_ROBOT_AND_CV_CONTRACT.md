# Контракт 2: Гусеничный 3D-робот (Yarbo Core Style), 2 сцены (3 пресета), Live-мост и независимое CV

## 1. Гусеничный модульный робот `CleanBot S1` (`docs/concept_render_yarbo.jpg`)
- Габариты, гусеничный привод, сцепка Quick-Hitch, interlock и ROS 2/CAN топики берутся из `robots/cleanbot_s1.json` (**`1.38 × 0.92 × 1.04 м`**).
- **3 аппаратно-программных модуля + слот под кастомные `.glb`:**
  1. **`/World/Robot/DriveBase` (Чёрная гусеничная база Yarbo Core — «ехать»):**
     - `assets/meshes/tracked_drive_base.usdc`: две широкие чёрные резиновые гусеницы с агрессивным протектором (`0.86 × 0.14 × 0.28 м`), катки, ведущие звёздочки, плотный матовый чёрно-графитовый корпус со скосами, жёлто-красный аппаратный грибок E-STOP сбоку, передний силовой замок Quick-Hitch, задний буксировочный крюк.
     - PhysX: 3 скрытых ведущих катка-колеса с каждой стороны (`PhysicsRevoluteJoint` velocity drive, skid-steer differential) — идеальная проходимость и плавный разворот на месте без багов PhysX!
  2. **`/World/Robot/PerceptionDeck` (Красный верхний аналитический блок — «анализировать при движении»):**
     - `assets/meshes/perception_deck_shell.usdc`: скошенный матовый красный корпус поверх гусеничной базы, **2 белые RTK-GNSS антенны**, 360° LiDAR, чёрная фронтальная сенсорная маска (стереокамеры + радар с обогреваемыми козырьками), IMU, `LedStatusBar`, `SafetyBeacon`.
  3. **`/World/Robot/CleaningAttachment` (3 сменных фиолетовых передних модуля — «чистить при движении»):**
     - **Модуль №1 (Зима, по умолчанию): `snow_blower_plow_shell.usdc`** — фиолетовый металлический шнекороторный ковш шириной `0.92 м` с чёрно-жёлтой полосой безопасности, зубчатым стальным спиральным шнеком (`SnowAuger`), отвалом (`PlowBlade`), 2 LED-фарами и поворотным желобом выброса (`DischargeChute`, `-75°..+75°`).
     - **Модуль №2 (Осень): `leaf_blower_shell.usdc`** — фиолетовый корпус высокоскоростной воздуходувки с поворотным раструбом (`BlowerNozzle`, до 305 км/ч).
     - **Модуль №3 (Кампус): `indoor_vacuum_shell.usdc`** — фиолетовая низкая вакуумная дека с 2 вращающимися боковыми щётками (`LeftSideBrush`, `RightSideBrush`), соплом и вертикальным бункером 35 л.
     - Автоподхват `assets/meshes/custom_*.glb` из `robots/cleanbot_s1.json`.
- **Обязательный визуальный контроль Blender 5.0 (headless, без MCP):** `tools/blender/build_cleanbot_assets.py` рендерит все 3 сборки робота с 4 ракурсов (`front`, `side`, `iso_34`, `top`) в `reports/scene_preview/cleanbot_snow_views.png`, `cleanbot_leaf_views.png`, `cleanbot_vacuum_views.png` — агент проверяет PNG глазами через `read_file` и сверяет с `docs/concept_render_yarbo.jpg`!

## 2. Две PBR-сцены OpenUSD (3 сезонных пресета)
1. **`scenes/street_plaza.usda` (`40 × 28 м`, USD-варианты сезона `winter` [по умолчанию] и `autumn` + свет `day` / `dusk` / `night`):**
   - **Зима (`winter`):** тёмная брусчатка + живые 3D-сугробы и пласты снега (`/World/Targets/<id>`: сухой снег, тяжёлый мокрый снег, глянцевая наледь, конус в снегу), снежные валы в `DUMP_SOUTH`/`DUMP_NORTH`, **плоская беспроводная зарядная плита с подогревом** (`WirelessChargingPad`), фонари, скамейки, клумбы, 101-суставный пешеход.
   - **Осень (`autumn`):** сухая/влажная осенняя брусчатка + 3D-скопления жёлто-оранжевой листвы (`/World/AutumnTargets/<id>`), сдуваемые к зонам сбора.
2. **`scenes/campus_hall.usda` (`32 × 24 м`, `indoor`):**
   - Полированный керамогранит, колонны, панорамное остекление, кофе-поинт, скамейки, урны, станция зарядки и сброса бункера, 101-суставный пешеход, сухой мусор + талая лужа `wet_hazard` + рюкзак `large_obstacle`.

## 3. Живой контроллер Isaac Sim (`tools/isaac/live_scene_controller.py`, `:8227` и `:8765`)
Строго на **session layer** без остановки таймлайна и закрытия render product камеры:
- `set_robot_velocity(vx, wz)` / `drive_to_pose(x, y, yaw_deg)`
- `set_attachment(attachment_type)` (`snow_blower_plow` | `leaf_blower` | `indoor_vacuum`) и `set_season(season)` (`winter` | `autumn`)
- `set_cleaning_deck(mode, active, chute_angle_deg, throw_distance_m, led_color)`
- `clear_target(target_id)` — убирает 3D-сугроб/листья/мусор (обнажая чистую брусчатку/плитку!) и при зимней/осенней уборке наращивает вал в зоне сброса
- `spawn_target(target_id, kind, x, y, radius_m)`, `set_lighting(preset)`, `start_pedestrian_patrol()` / `stop_pedestrian_patrol()`
- HTTP-камера `:8765`: `GET /frame.jpg?camera=front|floor` → `1280×720` JPEG (<15 мс).

## 4. Таксономия объектов и независимое CV (`cv/`)

| Класс (`kind`) | Пресет | Реакция миссии |
| :--- | :--- | :--- |
| `dry_snow` | Улица · Зима | Шнекоротор/отвал (`snow_blower` / `snow_plow`), расчистка до брусчатки, выброс на обочину |
| `wet_snow` | Улица · Зима | Пониженная скорость + `turbo` шнек/отвал + мониторинг налипания снега на оптику |
| `ice_patch` | Улица · Зима | Снижение скорости, отметка участка гололёда на карте для реагентов |
| `leaves` | Улица · Осень | Направленный листодув (`leaf_blow` / `turbo`), сгон листвы к зоне сбора |
| `dry_trash` | Кампус · Пылесос | Сухое всасывание (`vacuum_eco` / `vacuum_turbo`), рост уровня бункера |
| `wet_hazard` | Кампус · Пылесос | **НЕ всасывать!** (защита сухого фильтра) → A* объезд + алерт |
| `large_obstacle` | Все пресеты | **НЕ наезжать / не всасывать!** (конус, рюкзак) → A* объезд + фотоинцидент |

- **Детекция залепления камеры мокрым снегом (`sensor_occlusion_pct`):** чисто по пикселям RGB-кадра; при `>= 45%` выставляет `sensor_fouled=True` и `recommended_action="activate_heater_or_dock"`.
- **Изоляция CV (`tests/test_cv_no_truth_leak.py`):** в `cv/` строго запрещены импорты `omni`, `pxr`, `sim`, `backend`, `mission`.
- Сигнатура `cv/pipeline.py::analyze_floor_frame(image_rgb, site_id="street_plaza", season="winter", camera_role="front", lighting="day", save_annotated_path=None)` + `compare_before_after(...)` + `cv/backends.py::DebrisDetectorBackend` (`OpenCVDebrisBackend` + `OnnxYoloDebrisBackend`).
