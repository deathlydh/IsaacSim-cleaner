# Контракт 2: 3D-сцены, робот CleanBot S1, Live-мост и независимое CV

## 1. Робот `CleanBot S1` (Blender 5.0 + OpenUSD + PhysX)
- Габариты и параметры берутся строго из `robots/cleanbot_s1.json` (`0.85 × 0.65 × 0.78 м`).
- **Сборка 3D-корпуса (бесплатно, 0 ₽):** скрипт `tools/blender/build_cleanbot_assets.py`, запускаемый через `"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python ...`, моделирует:
  - `assets/meshes/cleanbot_body_shell.usdc` (сглаженный промышленный корпус с фасками, нишами под щётки, решёткой радиатора, полупрозрачными индикаторами баков воды и съёмной крышкой бункера — выглядит как реальный промышленный робот-уборщик уровня Gaussian / Avidbots / LionsBot).
  - `assets/meshes/service_dock.usdc` (док-станция обслуживания с навесом, контактной площадкой зарядки, вакуумным портом сброса мусора и патрубками воды).
  - `assets/meshes/street_bench.usdc`, `assets/meshes/trash_bin.usdc`, `assets/meshes/coffee_kiosk.usdc`, `assets/meshes/street_lamp.usdc`, `assets/meshes/debris_cup.usdc`, `assets/meshes/debris_bottle.usdc`, `assets/meshes/debris_cone.usdc`, `assets/meshes/debris_backpack.usdc`.
- **PhysX-сборка `tools/isaac/build_cleanbot.py` → `scenes/cleanbot_s1.usd`:**
  - Root prim: `/World/Robot` (`ArticulationRootAPI`).
  - Визуальный корпус: `/World/Robot/BodyShell` (ссылка на `assets/meshes/cleanbot_body_shell.usdc`, легко подменяется на любой CAD/GLB).
  - Привод: 2 ведущих колеса (`LeftWheel`, `RightWheel` с `PhysicsRevoluteJoint` и velocity drive) + 2 опорных ролика.
  - Рабочие органы: `LeftSideBrush`, `RightSideBrush` (вращаются при активной уборке), `RearSqueegee` (опускается в `wet`/`turbo`), `LedStatusBar` (emissive-цвет по FSM: `green`/`cyan`/`blue`/`amber`/`red`), `SafetyBeacon`.
  - Сенсоры: 360° LiDAR на крыше, `FrontCamera` (`1280×720`, pitch `-24°`) и `FloorCamera` (`1280×720`, pitch `-48°`).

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
