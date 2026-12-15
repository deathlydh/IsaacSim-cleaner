# CleanBot S1 — Final Integration & Verification Report

**Repository:** `D:\IsaacSim-cleaner` (`main`)
**Integrators:** `qa-integrator` (initial integration) → `qa-polish` (final polish verification across merged `oneclick-launcher`, `map-redesign`, `scene-renders`)
**Verification Target:** 4WD 3-Module Modular Autonomous Robot **CleanBot S1** (`street_plaza` Winter Snow Priority #1 + `campus_hall` Indoor Vacuum Module #2)
**Status:** **PASS (100% Green — 60/60 Unit Tests, Real CV/Planner Integration, Blender 5.0 3D Robot & Scene Renders, 1-Click 3D Launcher, and 1440×900 Chrome CDP Visual QA)**

---

## 1. Cross-Module Integration & Polish Upgrades Verified

All initial feature branches (`assets-scene-robot`, `cv-planner`, `backend-mission`, `frontend-scada`) and all 3 polish branches (`oneclick-launcher`, `map-redesign`, `scene-renders`) are cleanly merged on `main` without modifying any frozen contract files:

1. **Test package discovery (`tests/__init__.py`):** Added empty `tests/__init__.py` so both `python -m unittest discover -s tests -v` and direct `tests.<module>` imports never collide with global site-packages `tests`.
2. **Mission Report Detail Schema Glue (`backend/reports.py` + `frontend/src/api/normalizers.ts`):** Added additive `"mission"` object to `build_mission_report()` and dual-format normalizer support so **«Отчёты смен»** KPIs and Cyrillic PDF / UTF-8 BOM CSV downloads return HTTP `200 OK` with exact metrics.
3. **Isaac Sim Probe Key Alignment (`backend/system_manager.py`):** Aligned `"connected"` + Russian `"message"` in `probe_isaac()` for TopBar toast feedback.
4. **True 1-Click 3D Isaac Sim 6.1 Launch & `:8227` Auto-Switch (`oneclick-launcher`):** Added `tools/isaac/run_in_kit.py` (`--exec` top-level `await` bootstrapper, `WARMUP_FRAMES = 60`), `start_cleaner_3d.bat` (pins Kit `python_server` to `:8226` with zero collision against `LiveCleanerController` `:8227` / HTTP camera `:8765`), single-click `Cleaner_Full_3D_Start.bat`, `launcher.py --auto-isaac`, and `SystemManager` background `:8227` watcher (`auto_isaac_watching`, `ISAAC_AUTO_CONNECTED` WS event, and manual Mock pin override).
5. **Architectural SCADA 2D Map Redesign (`map-redesign`):** Replaced noisy cell tiles with true `#08111b` dark CAD blueprints (`frontend/src/components/map/mapBlueprint.ts`), deterministic collision-free `LabelPlacer`, crisp vector snow/ice/trash/puddle/cone/backpack iconography, smooth emerald cleared pass bands, always-visible dashed boustrophedon snake + solid traveled trail + translucent violet winter discharge chute throw sector, and Go2-style right-hand CV inspection card (`MapInspectorCard.tsx`) with embedded `До / После / CV Разметка` photos & dispatcher review controls.
6. **Upgraded 3D OpenUSD Environments & Blender 5.0 Overviews (`scene-renders`):** Enriched both `scenes/street_plaza.usda` and `scenes/campus_hall.usda` (preserving 100% `site.json` coordinate/collider/variant parity and CPU PhysX) and generated two `2000×1250` 3-panel Cycles + AgX + OIDN overview sheets via `tools/blender/render_scene_previews.py`.

---

## 2. Real CV / Sim / Planner Runtime Integration Check

Confirmed `mission/_fallbacks.py` loads the **real** implementations from `cv/`, `sim/`, and `planner/` (zero fallback stubs active):

```text
PLANNER_REAL_LOADED = True planner.coverage_planner planner.obstacle_avoidance planner.safety_supervisor
SIM_REAL_LOADED     = True sim.debris_simulator
CV_REAL_LOADED      = True cv.pipeline cv.annotator
```

Verified live `/api/v1/system/status` response on merged `main`:
- `cv_real_loaded: true`, `sim_real_loaded: true`, `planner_real_loaded: true`
- `active_mode: "mock"`, `active_site_id: "street_plaza"`, `active_attachment_type: "snow_plow_auger"`, `auto_isaac_watching: false` (default Mock) / `true` (`--auto-isaac`)
- Live camera overlay HUD confirmed running real `opencv_pixel_v1` at `~17–22 ms` CPU per `1280×720` frame (see `reports/cv_eval/cv_eval_summary.md`: 42/42 single-class exact accuracy, 12/12 clean-frame specificity, 15/15 wet-snow occlusion accuracy, mean `19.87 ms` CPU).

---

## 3. Full Unit Test Suite (`python -m unittest discover -s tests -v`)

**Result on Merged `main`:** **60 / 60 PASS** (`Ran 60 tests in 29.798s — OK`, 0 failures, 0 errors, 0 skips).

| Test Module | Tests | Status | Key Coverage Verified |
| :--- | :---: | :---: | :--- |
| `test_backend_api.py` | 7 | PASS | Seeded defaults (`street_plaza` active, 2 shifts, real CV media files), site/attachment/lighting/mode switches, mission lifecycle, 7 demos, WebSockets `/ws/telemetry` & `/ws/events`, camera JPEG/MJPEG, Cyrillic PDF (`%PDF-`) & UTF-8 BOM CSV, **+ 3 tests for 1-click 3D launch (`run_in_kit.py`, `.bat` launchers & `:8226`/`:8227` non-collision, background `:8227` auto-switch watcher & `ISAAC_AUTO_CONNECTED` WS event)** |
| `test_coverage_planner.py` | 10 | PASS | Site config validation, grid sizing (`0.75 m` snow vs `0.60 m` vacuum), priority & boustrophedon order, static obstacle exclusion, discharge chute angle toward dump zones, resume index, A* static/dynamic obstacle avoidance & dock return, `SafetySupervisor` rules |
| `test_cv_no_truth_leak.py` | 4 | PASS | AST audit enforcing zero imports of `omni`, `pxr`, `sim`, `backend`, `mission`, zero external file reads, pure raw RGB array inference |
| `test_cv_pipeline.py` | 9 | PASS | All 6 debris/snow classes across `day`/`dusk`/`night`, `front`/`floor` cameras, clean frames (0 FP), wet-snow lens occlusion detection (`>=45%`), before/after evaluation, HUD annotator, ONNX/YOLO backend interface |
| `test_demo_scenarios.py` | 8 | PASS | Exact 7 scenario IDs + end-to-end execution of `winter_snow_clear`, `wet_snow_sensor_fouling`, `low_battery_return`, `pedestrian_crossing`, `hidden_obstacle_and_ice`, `campus_vacuum_swap`, `night_snow_and_estop` |
| `test_hal_and_resources.py` | 6 | PASS | Strict 3-module hardware interlock (snow & vacuum), winter vs indoor resource dynamics, wet-snow occlusion + optical heater recovery, `SimCleanerAdapter` TCP/HTTP mock & offline graceful probe, `RealCleanerAdapter` ROS 2/CAN dry-run |
| `test_mission_fsm.py` | 4 | PASS | All 16 FSM states & Russian labels, valid/invalid transition enforcement, `PersistentOutbox` durability & idempotency, exact-cell resume after dock servicing |
| `test_scenes_usd.py` | 12 | PASS | Blender `.usdc` mesh geometry & offline `pxr` load, `cleanbot_s1.usd` prims/physics/sensors/variants, custom `.glb` override & Isaac CAD precedence, `street_plaza.usda` & `campus_hall.usda` parity with `site.json`, all 14 TCP controller commands, dual-channel HTTP camera, `start_cleaner.py` Kit safety, PBR maps & 4-view previews, **+ high-res 3D scene overview render validation** |
| **Total** | **60** | **100% PASS** | **0 failures · 0 errors · 0 skips** |

---

## 4. 3D Blender 5.0 Cycles Visual Verification (Robot & Both Scenes)

### 4.1 CleanBot S1 3-Module 4-View Studio Renders (`tools/blender/build_cleanbot_assets.py`)
- **[`reports/scene_preview/cleanbot_snow_views.png`](../scene_preview/cleanbot_snow_views.png):** Full-scale `1.42 × 0.92 × 1.04 m` CleanBot S1 with 40×40 aluminum frame, 38 cm chained 4WD wheels, visible yellow-red side E-STOP mushroom switch, crimson `PerceptionDeck` (360° LiDAR, dual heated cameras, RTK antenna, beacon, LED bar), and violet `0.92 m` rotary snow auger scoop with serrated spiral blades, dual LED headlights, and articulated discharge chute.
- **[`reports/scene_preview/cleanbot_vacuum_views.png`](../scene_preview/cleanbot_vacuum_views.png):** Identical `DriveBase` + `PerceptionDeck` fitted on the front quick-hitch with the violet `0.76 m` `indoor_vacuum` deck, dual side brushes, front LED strips, and vertical `35 L` dry-debris hopper.

### 4.2 Full 3D OpenUSD Scene Overview Renders (`tools/blender/render_scene_previews.py`, `2000×1250` Cycles + AgX + OIDN)
Both actual `.usda` stages were imported directly into Blender 5.0 (`36/36` PBR textures resolved on `street_plaza`, `33/33` on `campus_hall`, `0` missing) and visually verified via `read_file`:
- **[`reports/scene_preview/street_plaza_overview.png`](../scene_preview/street_plaza_overview.png)** (`2000×1250`, 3.36 MB): 3-panel architectural overview of `scenes/street_plaza.usda` (`40×28 m`) — Hero 3/4 winter campus plaza with red-brick Robotics Lab facade, illuminated mullioned windows, glazed double-door portico (`«ЛАБОРАТОРИЯ РОБОТОТЕХНИКИ»`), distinct `dry_snow` (white) vs `wet_snow` (grey-blue slush) PBR contrast, snow-flocked spruces, `DUMP_SOUTH`/`DUMP_NORTH`, `DOCK_WINTER`, Top-down Plan, and full-scale CleanBot S1 close-up beside snow-dusted bench & ice patch.
- **[`reports/scene_preview/campus_hall_overview.png`](../scene_preview/campus_hall_overview.png)** (`2000×1250`, 2.97 MB): 3-panel architectural overview of `scenes/campus_hall.usda` (`32×24 m`) — Hero 3/4 cutaway porcelain atrium looking through mullioned North/East panoramic glazing onto snowy winter campus courtyard, fluted cedar/aluminum columns, steel ceiling trusses & cedar acoustic baffles (Panel 3), indoor Ficus planter (zero snow indoors), ribbed walk-off entrance mat beside glossy dark-blue meltwater `wet_hazard` puddle, stocked `CAMPUS COFFEE` kiosk (espresso machine, pastry cabinet, chalk menus, brass pendants), `DOCK_CAMPUS`, Top-down Plan, and CleanBot S1 indoor vacuum close-up.

---

## 5. Frontend Build & Live 1440×900 Chrome DevTools Visual QA

### Frontend TypeScript & Vite Build
- `npx tsc --noEmit`: **0 errors** (re-verified on merged `main`)
- `npm run build`: **0 errors** (`dist/index.html`, `index-*.js`, `index-*.css`, `vendor-core`, `vendor-charts`, `vendor-icons` built cleanly in `3.45s`).

### 5.1 Redesigned Architectural SCADA 2D Maps — `1440×900` Chrome CDP QA (Merged `main`)
Audited via headless Google Chrome CDP (`1440×900`, `deviceScaleFactor=1`) against a freshly booted isolated Mock server (`uvicorn backend.main:app`, `CLEANBOT_MODE=mock`) across **Idle + Active Cleaning** states for **both** `street_plaza` and `campus_hall`:

- **Console errors:** `0`
- **Uncaught JS exceptions:** `0`
- **Network failures:** `0`
- **HTTP `>= 400` responses:** `0`
- **Broken `<img>` elements (`!complete || naturalWidth === 0`):** `0` (all CV inspector photos loaded cleanly)
- **Horizontal overflow (`docOverflow`, `hdrOverflow`, `mainOverflow`):** `False` across all 4 captures (`viewport=[1440, 900]`, `canvas=[810, 671]`)

| # | Screenshot | Site & State | Visual QA Verification Checklist | Result |
| :-: | :--- | :--- | :--- | :---: |
| 1 | [`map_winter_idle.png`](map_winter_idle.png) | `street_plaza` · **Idle (`Ожидание`)** | Crisp `#08111b` architectural grid (`-20m..20m` rulers, 5 m scale bar, North arrow), Robotics Lab facade (`ФАСАД КОРПУСА КАМПУСА`), `ГЛАВНЫЙ ВХОД` swing doorway, hatched `DUMP_NORTH`/`DUMP_SOUTH`, glowing amber `ТЁПЛАЯ ДОК-СТАНЦИЯ`, crisp snow/wet-snow/ice/cone vector icons (`9–18 см`, `НАЛЕДЬ`, `ОБЪЕЗД`), dashed snake trajectory, zero overlapping labels, right-hand CV card (`#5 · snow_08 Дорожный конус в снегу`, `87%`, `Объезд по A*`) | PASS |
| 2 | [`map_winter_cleaning.png`](map_winter_cleaning.png) | `street_plaza` · **Active (`winter_snow_clear`)** | Live **`Выполняется уборка`**, green **`Interlock модуля: OK`**, `V: 0.35 м/с`, `CV 17 мс`, CleanBot S1 mid-stride in `S1` (`[-1.54, 1.54]`, `37.6%`) with emerald cleared pass bands across `E1`, solid glowing traveled trail, active animated violet chute throw sector (`Выброс 75°`), FOV cone & LiDAR fan, right-hand CV Before/After card (`#2 · snow_06 Тяжёлый мокрый сугроб в сквере`, `Мокрый снег 90%`, `63% → 100%`, `Δ +37%`) | PASS |
| 3 | [`map_campus_idle.png`](map_campus_idle.png) | `campus_hall` · **Idle (`Ожидание`)** | 1-click switch to `Кампус · Пылесос` (`Фиолет.: Пылесос 35 л`), `32×24 м` porcelain hall blueprint, North/East `ПАНОРАМНОЕ ОСТЕКЛЕНИЕ` with mullions, `ГЛАВНЫЙ ВХОД`, 4 cross-hatched structural columns, `КОФЕ-ПОИНТ` counter with coffee cup glyph, `ОБЪЕЗД · ЛУЖА` puddle & `ОБЪЕЗД` backpack frames, glowing emerald `ДОК ПЫЛЕСОСА`, zero overlapping labels, right-hand CV card (`#8 · c_deb_08 Забытый рюкзак`, `89%`) | PASS |
| 4 | [`map_campus_cleaning.png`](map_campus_cleaning.png) | `campus_hall` · **Active Vacuum Cleaning** | Live **`Выполняется уборка`**, `CV 22 мс`, CleanBot S1 actively vacuuming `A1 · ГЛАВНЫЙ АТРИУМ` (`[-1.20, -5.20]`, `37.0%`) after completing **`V1 · ВХОДНОЙ ВЕСТИБЮЛЬ 100%`** with crisp emerald vacuum pass bands & solid glowing trail cleanly bypassing `ОБЪЕЗД · ЛУЖА`, dashed snake ahead in `A1`/`K1`/`C1`, right-hand CV Before/After card (`#6 · c_deb_01 Песок и бумага у входа`, `Сухой мусор 93%`, `74% → 100%`, `Δ +26%`) | PASS |

### 5.2 Full Multi-Screen SCADA Coverage (Initial Integration Pass — All 12 Screens)
Previously verified at `1440×900` (`0` errors, `0` broken images, `0` overflow):

| # | Screenshot | Verification Checklist | Result |
| :-: | :--- | :--- | :---: |
| 1 | [`01_overview_winter.png`](01_overview_winter.png) | Default **Обзор** (`street_plaza`, `WS 10 Гц`, 3-module widget + `LOCKED` Interlock, KPIs, winter mini-map & live event log) | PASS |
| 2 | [`02_operation_camera.png`](02_operation_camera.png) | **Активная уборка**: live `Front` and `Floor` camera feeds with real `opencv_pixel_v1` CV HUD (`17.8 ms`), plow/auger controls, chute slider, optical heater, WASD/QE Teleop, E-STOP | PASS |
| 3 | [`03_map_winter_canvas.png`](03_map_winter_canvas.png) | Pre-redesign baseline **Карта 60 FPS** (superseded by redesigned [`map_winter_idle.png`](map_winter_idle.png) / [`map_winter_cleaning.png`](map_winter_cleaning.png) above) | PASS |
| 4 | [`04_zones_module.png`](04_zones_module.png) | **Зоны и модуль**: swappable violet module selector (`snow_plow_auger` `0.92 m` ↔ `indoor_vacuum` `0.76 m`), ROS 2 topics, 4 zones editor (`700 m²`) | PASS |
| 5 | [`05_incidents_analytics.png`](05_incidents_analytics.png) | **Инциденты**: ice-patch reagent banner, 2 Recharts charts (7 CV classes + shift coverage/snow volume), 8 seeded incidents with 8/8 valid JPEG thumbnails | PASS |
| 6 | [`06_incidents_lightbox.png`](06_incidents_lightbox.png) | **Before / After Lightbox**: side-by-side **`ДО УБОРКИ`** (`74%`, `Сухой мусор 93%`) vs **`ПОСЛЕ УБОРКИ`** (`100% ЧИСТО`, `22.6 ms`, `opencv_pixel_v1`) | PASS |
| 7 | [`07_reports_shifts.png`](07_reports_shifts.png) | **Отчёты смен**: 2 seeded shifts (`#1` winter snow `94.5% / 69.7 м³`, `#2` campus vacuum `96.4% / 11.40 кг`), all 4 PDF/CSV downloads verified HTTP `200 OK` | PASS |
| 8a | [`08a_overview_campus_vacuum.png`](08a_overview_campus_vacuum.png) | **1-Click Swap → `Кампус · Пылесос`**: TopBar, 3-module widget (`Пылесос + Бункер 35 л`), KPI (`Бункер пылесоса 35 л`), Sidebar, mini-map switch immediately | PASS |
| 8b | [`08_campus_vacuum_map.png`](08_campus_vacuum_map.png) | Pre-redesign baseline campus map (superseded by redesigned [`map_campus_idle.png`](map_campus_idle.png) / [`map_campus_cleaning.png`](map_campus_cleaning.png) above) | PASS |
| 9 | [`09_demo_drawer.png`](09_demo_drawer.png) | **«Демо в 1 клик» Drawer**: all 7 scenarios present, lighting toggles (`day`/`dusk`/`night`), reset stand | PASS |
| 10 | [`10_demo_live_wet_snow_fouling.png`](10_demo_live_wet_snow_fouling.png) | **Live Trigger `wet_snow_sensor_fouling`**: real wet-snow lens splatter, pixel-only CV detecting `Оптика (снег)`, `DriveBase`/`PerceptionDeck`/`Attachment` Interlock live | PASS |
| 11 | [`11_demo_live_winter_snow_map.png`](11_demo_live_winter_snow_map.png) | Pre-redesign live winter map (superseded by redesigned [`map_winter_cleaning.png`](map_winter_cleaning.png) above) | PASS |

---

## 6. NVIDIA Isaac Sim 6.1 True 1-Click 3D Launch Verification

In accordance with Isaac Sim 6.1 safety rules, Kit was **not** launched headlessly by the agent. All offline USD, Kit lifecycle safety, `--exec` bootstrapper, `.bat` port isolation, TCP `:8227` auto-switch watcher, and HTTP `:8765` camera tests pass **100%** (verified in `test_backend_api.py::TestOneClick3DLauncherAndAutoIsaac` and `test_scenes_usd.py`), and operator instructions are documented in [`README.md`](../../README.md) and [`docs/DEMO_RUNBOOK.md`](../../docs/DEMO_RUNBOOK.md):

1. **True 1-Click Launch (`Cleaner_Full_3D_Start.bat`):**
   - Checks Python and probes `127.0.0.1:8227` (`0.35 s`).
   - If `:8227` is offline, automatically spawns **`start_cleaner_3d.bat`** in a separate window:
     - Respects optional `cleaner.local.bat` / `CLEANER_ISAAC_DIR` (default `D:\isaacsim`), verifies space-free repo path and `scenes\%CLEANER_SITE%.usda` (`street_plaza` default, optional `campus_hall`).
     - Pins Kit `isaacsim.code_editor.python_server` explicitly to **`:8226`** (zero collision with `LiveCleanerController` on **`:8227`** and HTTP camera on **`:8765`**).
     - Runs `--exec tools/isaac/run_in_kit.py tools/isaac/start_cleaner.py site_id=%CLEANER_SITE%` (`WARMUP_FRAMES = 60`, `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`, awaits `_kit_task`, stops timeline + waits 10 frames before stage open, attaches `FrontCamera`/`FloorCamera` with `StageEventType.CLOSING` cleanup).
   - Immediately starts **`python launcher.py --auto-isaac`** so SCADA opens right away in responsive Mock mode (`/api/v1/system/status` reports `isaac_starting: true`, `auto_isaac_watching: true`).
2. **Zero-Click `:8227` Auto-Switch:**
   - As soon as `127.0.0.1:8227` answers `ping` (`ok: true`), `SystemManager`'s background watcher automatically switches `active_mode` from `mock` → `isaac`, connects `SimCleanerAdapter`, synchronizes active site/attachment/lighting, and broadcasts **`ISAAC_AUTO_CONNECTED`** on `/ws/events`.
   - Manual operator switch back to Mock sets `user_pinned_mock: true`, preventing unwanted override; clean shutdown verified in FastAPI lifespan (`sys_mgr.shutdown()`).
