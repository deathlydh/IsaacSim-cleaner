# Контракт 2: 3D-робот (CAD + сменные модули), 2 сцены, Live-мост и независимое CV

## 1. Модульный робот `CleanBot S1` (Sim-to-Real, эталон V1 `docs/concept_render_proto.jpg` → ориентир V2 `docs/concept_render.jpg`)
- Габариты, сцепка, interlock и ROS 2/CAN топики берутся из `robots/cleanbot_s1.json` (**полноразмерный кампусный масштаб `1.42 × 0.92 × 1.04 м`**, колёса `d = 38 см`, ширина ковша `0.92 м` — крупнее, чем на концепт-фото!).
- **3 аппаратно-программных модуля + слот под кастомные `.glb`:**
  1. **`/World/Robot/DriveBase` (Чёрный модуль — «ехать»):**
     - Приоритетно подключает **заводской 4WD CAD-ровер** из библиотеки NVIDIA Isaac Sim (`Clearpath Husky` / `Jackal` по `preferred_isaac_cad_assets`), а для офлайн-сборки/валидации без сети использует детализированное 4WD-шасси из Blender 5.0 (`assets/meshes/drive_base_shell.usdc`) с протектором, подвеской, рамой и передней сцепкой. Если существует `assets/meshes/custom_drive_base.glb` — автоматически подхватывает его.
  2. **`/World/Robot/PerceptionDeck` (Красный верхний модуль — «анализировать, если база едет»):**
     - Фрезерованный сенсорно-вычислительный блок поверх шасси (тёмный алюминий + красные акценты), 360° LiDAR (Ouster/Velodyne стиль), `FrontCamera` (`1280×720`, pitch `-22°`) и `FloorCamera` (`1280×720`, pitch `-50°`) с обогреваемыми козырьками, IMU, `LedStatusBar`, `SafetyBeacon`.
  3. **`/World/Robot/CleaningAttachment` (Фиолетовый сменный передний Г-образный модуль — «чистить, если база едет»):**
     - **Конфигурация А (Приоритет №1 — Зима): `snow_plow_auger_shell.usdc`** — металлический ковш-отвал (`PlowBlade`), горизонтальный спиральный шнек (`SnowAuger`, вращается при активном interlock), поворотный желоб выброса снега (`DischargeChute`, поворачивается на `chute_angle_deg`), силовая Г-образная сцепная рама с фиолетовыми защитными кожухами.
     - **Конфигурация Б (Модуль №2 — Кампус): `indoor_vacuum_shell.usdc`** — передняя дека с 2 вращающимися боковыми щётками (`LeftSideBrush`, `RightSideBrush`), соплом всасывания и вертикальным бункером сухого мусора.
     - Автоподхват `assets/meshes/custom_snow_module.glb` и `assets/meshes/custom_vacuum_module.glb`, если пользователь положил их туда.
- **Обязательный визуальный контроль Blender 5.0:** `tools/blender/build_cleanbot_assets.py` рендерит обе конфигурации робота (со снегоотвалом и с пылесосом) с 4 ракурсов (`front`, `side`, `iso_34`, `top`) в `reports/scene_preview/cleanbot_snow_views.png` и `reports/scene_preview/cleanbot_vacuum_views.png`; агент обязан открыть оба PNG через `read_file` и довести пропорции/фаски до продакшн-уровня.

## 2. Две PBR-сцены OpenUSD
Обе сцены строятся строго по `sites/<site_id>/site.json`:
1. **`scenes/street_plaza.usda` (Приоритет №1 — Улица · Зима, `40 × 28 м`):**
   - Тёмная зимняя брусчатка + тактильная плитка (PBR), покрытые **живыми 3D-пластами и сугробами снега** (`/World/Targets/<target_id>` — сухой белый снег, серовато-мокрый снег, глянцевая наледь, дорожный конус в снегу), снежные отвалы по краям (`DUMP_SOUTH`, `DUMP_NORTH`), заснеженные клумбы, скамейки, фонари, тёплая док-станция зарядки/оттайки, 101-суставный пешеход в зимней локации, 3 USD-варианта света (`day`, `dusk`, `night`).
2. **`scenes/campus_hall.usda` (Модуль №2 — Кампус · Внутри, `32 × 24 м`):**
   - Полированный керамогранит (PBR), колонны, панорамное остекление, кофе-поинт, скамейки, урны, станция зарядки и сброса бункера пылесоса, 101-суставный пешеход, живые объекты сухого мусора + лужа талой воды `wet_hazard` + забытый рюкзак `large_obstacle`.

## 3. Живой контроллер Isaac Sim (`tools/isaac/live_scene_controller.py`, `:8227` и `:8765`)
Работает строго на **session layer** без остановки таймлайна и без закрытия render product камеры:
- `set_robot_velocity(vx, wz)` / `drive_to_pose(x, y, yaw_deg)`
- `set_attachment(attachment_type)` — переключение видимости сменного модуля (`snow_plow_auger` ↔ `indoor_vacuum`)
- `set_cleaning_deck(mode, active, chute_angle_deg, led_color)` — вращение шнека / поворот желоба / опускание отвала или вращение щёток пылесоса + цвет LED
- `clear_target(target_id)` — убирает 3D-сугроб/мусор (обнажая чистую брусчатку/плитку!) и при зимней уборке наращивает снежный вал в зоне сброса
- `spawn_target(target_id, kind, x, y, radius_m)` — мгновенный спавн сугроба, мокрого снега, препятствия или мусора
- `set_lighting(preset)` (`day` | `dusk` | `night`) и `start_pedestrian_patrol()` / `stop_pedestrian_patrol()`
- HTTP-камера `:8765`: `GET /frame.jpg?camera=front|floor` → `1280×720` JPEG (<15 мс).

## 4. Таксономия объектов и независимое CV (`cv/`)

### Классы детекции
| Класс (`kind`) | Локация | Реакция миссии |
| :--- | :--- | :--- |
| `dry_snow` | Улица · Зима | Штатная уборка отвалом/шнеком (`snow_plow` / `snow_blower`), расчистка до брусчатки |
| `wet_snow` | Улица · Зима | Пониженная скорость + `turbo` шнек + мониторинг налипания снега на оптику! |
| `ice_patch` | Улица · Зима | Снижение скорости, отметка участка гололёда на карте для реагентов |
| `dry_trash` | Кампус · Пылесос | Штатное всасывание (`vacuum_eco` / `vacuum_turbo`), рост уровня бункера |
| `wet_hazard` | Кампус · Пылесос | **НЕ всасывать!** (защита сухого фильтра пылесоса) → A* объезд + алерт оператору |
| `large_obstacle` | Обе локации | **НЕ наезжать / не всасывать!** (конус в снегу, рюкзак) → A* объезд + фотоинцидент |

### Детекция залепления камеры мокрым снегом (pixel-only!)
В `cv/pipeline.py` оценивается **доля засвеченных/размытых белых пятен вплотную к линзе** (`sensor_occlusion_pct` 0..100%) чисто по пикселям RGB-кадра (локальная дисперсия Лапласиана + яркие области без текстуры). При `sensor_occlusion_pct >= 45%` CV выставляет `sensor_fouled=True` и `recommended_action="activate_heater_or_dock"`!

### Изоляция CV (AST-инвариант)
В `cv/` **строго запрещены** импорты `omni`, `pxr`, `sim`, `backend`, `mission` — только пиксели RGB-кадра (`tests/test_cv_no_truth_leak.py`).

### Сигнатура `cv/pipeline.py`
```python
def analyze_floor_frame(
    image_rgb: np.ndarray,
    site_id: str = "street_plaza",
    camera_role: str = "front",
    lighting: str = "day",
    save_annotated_path: str | None = None,
) -> dict[str, Any]:
```
Возвращает: `ok`, `engine`, `processing_ms`, `cleanliness_score` (0..100), `is_clean`, `sensor_occlusion_pct`, `sensor_fouled`, `recommended_action` (`continue` | `snow_turbo` | `slow_ice` | `vacuum_turbo` | `bypass_obstacle` | `activate_heater_or_dock`), `detections` (`kind`, `label_ru`, `confidence`, `bbox`, `area_ratio`, `ground_offset_m`, `avoid_contact`), `frame_quality`, `annotated_path`. Плюс `compare_before_after(before_rgb, after_rgb, ...)` и интерфейс `cv/backends.py::DebrisDetectorBackend` (`OpenCVDebrisBackend` + заготовка `OnnxYoloDebrisBackend`).
