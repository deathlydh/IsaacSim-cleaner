# Контракт 2: 3D-сцены, робот CleanBot S1, Live-мост и независимое CV

## 1. Модульный робот `CleanBot S1` (Sim-to-Real, эскиз `docs/concept_sketch.jpg`)
- Габариты, сцепка, interlock-логика и ROS 2/CAN топики берутся строго из `robots/cleanbot_s1.json` (`1.18 × 0.68 × 0.82 м` в сборе).
- **3 аппаратно-программных модуля (1-в-1 под перенос на реальное железо):**
  1. **`/World/Robot/DriveBase` (Чёрный модуль — «ехать»):** 4-колёсное шасси (`FrontLeft/Right`, `RearLeft/Right` с `PhysicsRevoluteJoint` и velocity drive, матовый графит/чёрный металл, бампер, передний сцепной узел). Принимает только `cmd_vel`, отдаёт одометрию, батарею и E-STOP.
  2. **`/World/Robot/PerceptionDeck` (Красный модуль — «анализировать, если база едет»):** верхняя съёмная сенсорно-вычислительная надстройка поверх шасси (тёмный алюминий + фирменные красные промышленные акценты, 360° LiDAR на крыше, `FrontCamera` `1280×720`, `FloorCamera` `1280×720`, IMU, бокс вычислителя Jetson, `LedStatusBar` и `SafetyBeacon`).
  3. **`/World/Robot/CleaningAttachment` (Фиолетовый модуль — «чистить, если база едет»):** передний Г-образный навесной агрегат на сцепном кронштейне (индустриальный тёмно-серый корпус + фиолетовые защитные кожухи/акценты): внизу дека уборки (`LeftSideBrush`, `RightSideBrush`, роликовая щётка, `RearSqueegee`), спереди вертикальная башня мусорного бункера и полупрозрачных баков чистой/грязной воды.
- **Правило Interlock (Sim-to-Real):**
  - Щётки, всасывание и подача воды на `CleaningAttachment` физически включаются **только при выполнении 3 условий**: `attachment_coupled == True`, `drive_base_moving == True` (или активный `spot_cleaning`), `cleaning_mode != "idle"` и `not estop_active`.
  - Анализ сцены на `PerceptionDeck` активен при движении базы / обходе (`perception_analyzing`).
- **Сборка 3D-мешей в Blender 5.0 + обязательный визуальный контроль (0 ₽):**
  - Скрипт `tools/blender/build_cleanbot_assets.py` (или Blender MCP) моделирует три раздельных сменных меша:
    - `assets/meshes/drive_base_shell.usdc`
    - `assets/meshes/perception_deck_shell.usdc`
    - `assets/meshes/cleaning_attachment_shell.usdc`
    - плюс `service_dock.usdc`, `street_bench.usdc`, `trash_bin.usdc`, `coffee_kiosk.usdc`, `street_lamp.usdc`, `debris_cup.usdc`, `debris_bottle.usdc`, `debris_cone.usdc`, `debris_backpack.usdc`.
  - **Обязательная проверка глазами:** скрипт рендерит сборку робота с 4 ракурсов (`front`, `side`, `iso_34`, `top`) в `reports/scene_preview/cleanbot_views.png`, и агент проверяет PNG через `read_file`, добиваясь реалистичного индустриального вида (фаски, пропорции, читаемость 3 модулей по `docs/concept_sketch.jpg`).
- **PhysX-сборка `tools/isaac/build_cleanbot.py` → `scenes/cleanbot_s1.usd`:** объединяет все 3 модуля в `/World/Robot` (`ArticulationRootAPI`) с честными колёсами, вращающимися щётками, скребком, сенсорами и LED-полосой.

## 2. Две PBR-сцены OpenUSD
Обе сцены строятся строго по координатам из `sites/<site_id>/site.json` и сохраняются в:
- `scenes/campus_hall.usda` (+ `scenes/campus_hall_meta.json`) — **32 × 24 м**, 4 зоны (`A1`, `C1`, `K1`, `V1`), керамогранит (PBR из ИИ-текстуры + normal/roughness), колонны, панорамные окна, кофе-поинт, скамейки, урны, док-станция, 101-суставный пешеход `/World/Actors/Pedestrian01`, динамические примы мусора `/World/Debris/<debris_id>`.
- `scenes/street_plaza.usda` (+ `scenes/street_plaza_meta.json`) — **40 × 28 м**, 4 зоны (`S1`, `P1`, `G1`, `E1`), брусчатка + тактильная плитка (PBR), фонарные столбы, скамейки, кашпо/деревья, урны, всепогодная док-станция, 3 USD-варианта освещения (`day`, `dusk`, `night`), 101-суставный пешеход, динамические примы мусора `/World/Debris/<debris_id>`.

## 3. Живой контроллер Isaac Sim (`tools/isaac/live_scene_controller.py`, порт `:8227` и камера `:8765`)
Работает строго на **session layer** без остановки таймлайна и без пересоздания render product камеры:
- `set_robot_velocity(vx, wz)` / `drive_to_pose(x, y, yaw_deg)` — управление дифференциальным приводом.
- `set_cleaning_deck(mode, brushes_active, squeegee_down, led_color)` — анимация щёток, скребка и цвета LED.
- `collect_debris(debris_id)` — скрывает prim `/World/Debris/<debris_id>` (`visibility = invisible`) и при `mode in ('wet', 'turbo')` спавнит/обновляет полупрозрачный декаль влажного следа на полу.
- `spawn_debris(debris_id, kind, x, y, radius_m)` — мгновенное добавление разлива/мусора/препятствия (для демо-сценариев №5 и №6).
- `set_lighting(preset)` — переключение `day` | `dusk` | `night`.
- `start_pedestrian_patrol()` / `stop_pedestrian_patrol()` — циклическая ходьба 101-суставного пешехода.
- HTTP-сервер камеры `:8765`: `GET /frame.jpg?camera=front|floor` → JPEG `1280×720` (<15 мс).

## 4. Таксономия загрязнений и независимое CV (`cv/`)

### Классы объектов
| Класс (`kind`) | Где встречается | Реакция миссии |
| :--- | :--- | :--- |
| `dry_trash` | Кампус и улица (стаканчики, бумага, бутылки, крошки) | Обычный проход (`dry`), сбор в бункер |
| `leaves` | Улица (скопления опавших листьев, песок) | Усиленное подметание (`dry` / `turbo`), сбор в бункер |
| `liquid_spill` | Кампус (разлитый кофе, лужа воды) | Переключение в `wet` / `turbo`, дополнительный проход скребком + фото «до/после» |
| `large_obstacle` | Кампус и улица (забытый рюкзак, дорожный конус, коробка) | **НЕ всасывать!** Локальный объезд A* + инцидент диспетчеру с фото |

### Изоляция CV (AST-инвариант)
В каталоге `cv/` **строго запрещены** импорты `omni`, `pxr`, `sim`, `backend`, `mission`, чтение `site.json` с координатами мусора и любые ссылки на эталон. Проверяется автотестом `tests/test_cv_no_truth_leak.py`.

### Единая сигнатура `cv/pipeline.py`
```python
def analyze_floor_frame(
    image_rgb: np.ndarray,
    site_id: str = "campus_hall",
    camera_role: str = "front",
    lighting: str = "day",
    save_annotated_path: str | None = None,
) -> dict[str, Any]:
    """Return pixel-only debris detections, cleanliness score (0..100), and recommended action."""
```
Формат ответа:
```json
{
  "ok": true,
  "engine": "opencv_floor_cv",
  "processing_ms": 22.4,
  "cleanliness_score": 68.5,
  "is_clean": false,
  "recommended_action": "spot_turbo_wet",
  "detections": [
    {
      "kind": "liquid_spill",
      "label_ru": "Разлив жидкости",
      "confidence": 0.91,
      "bbox": [412, 390, 568, 492],
      "area_ratio": 0.042,
      "ground_offset_m": [1.15, -0.12],
      "avoid_suction": false
    }
  ],
  "frame_quality": {"blur_var": 310.5, "mean_luma": 134.2, "glare_ratio": 0.01},
  "annotated_path": "data/media/annotated/..."
}
```
Дополнительно `cv/pipeline.py` предоставляет `compare_before_after(before_rgb, after_rgb, ...)` → `{"before_score": 62.0, "after_score": 97.4, "cleaned_verified": true, "delta_score": 35.4}` и абстрактный класс `cv/backends.py::DebrisDetectorBackend` (реализация по умолчанию `OpenCVDebrisBackend` + заготовка `OnnxYoloDebrisBackend`).
