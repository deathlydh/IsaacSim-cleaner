# CleanBot S1 — Pixel-Only CV Evaluation Summary

- **Engine:** `opencv_pixel_v1` (CPU OpenCV, zero ground-truth / simulator imports verified by AST test)
- **Single-class exact classification (6 classes × day/dusk/night × front/floor):** **42/42 (100.0%)**
- **Clean-frame specificity (both sites × day/dusk/night × front/floor):** **12/12 (100.0%, 0 false positives)**
- **Wet-snow optical occlusion detection (0–95% × day/dusk/night):** **15/15 (100.0%)**
- **CPU Latency (720×1280):** mean **19.87 ms**, p95 **27.79 ms**, max **41.35 ms** (target < 150 ms)

## Per-Class Accuracy & Latency

| Class | Exact / Total | Accuracy | Mean CPU ms |
| :--- | :---: | :---: | :---: |
| `dry_snow` | 6/6 | 100.0% | 17.02 ms |
| `wet_snow` | 6/6 | 100.0% | 16.76 ms |
| `ice_patch` | 6/6 | 100.0% | 16.47 ms |
| `large_obstacle` | 12/12 | 100.0% | 22.15 ms |
| `dry_trash` | 6/6 | 100.0% | 25.94 ms |
| `wet_hazard` | 6/6 | 100.0% | 29.17 ms |

## Before / After Verification

| Site | Target | Before Score | After Score | Improvement | Verified Clean |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `street_plaza` | `dry_snow` | 63.54 | 100.0 | +36.46 | True |
| `street_plaza` | `wet_snow` | 64.72 | 100.0 | +35.28 | True |
| `campus_hall` | `dry_trash` | 73.84 | 100.0 | +26.16 | True |

## Sample Annotated Frames (`reports/cv_eval/`)

| File | Site | Lighting | Detections | Score | Occlusion | Action |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `street_plaza_winter_snow_ice.jpg` | `street_plaza` | `day` | `['dry_snow', 'ice_patch']` | 19.64 | 0.0% | `slow_ice` |
| `street_plaza_wet_snow_cone_night.jpg` | `street_plaza` | `night` | `['wet_snow', 'large_obstacle']` | 32.97 | 0.0% | `bypass_obstacle` |
| `street_plaza_sensor_fouled_dusk.jpg` | `street_plaza` | `dusk` | `['wet_snow']` | 36.89 | 63.11% | `activate_heater_or_dock` |
| `street_plaza_cleared_after.jpg` | `street_plaza` | `day` | `[]` | 100.0 | 0.0% | `continue` |
| `campus_hall_trash_puddle.jpg` | `campus_hall` | `day` | `['wet_hazard', 'dry_trash']` | 50.52 | 0.0% | `bypass_obstacle` |
| `campus_hall_backpack_obstacle.jpg` | `campus_hall` | `day` | `['large_obstacle']` | 77.68 | 0.0% | `bypass_obstacle` |
