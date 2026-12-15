# CleanBot S1 — Модульный автономный снегоуборщик и уборщик кампуса (NVIDIA Isaac Sim 6.1)

<p align="center">
  <img src="docs/concept_render.jpg" alt="CleanBot S1 — 3-модульный концепт робота-снегоуборщика" width="82%" />
</p>

Sim-to-Real цифровой двойник **3-модульного автономного робота** (концепт [docs/concept_render.jpg](docs/concept_render.jpg) и схема [docs/concept_sketch.jpg](docs/concept_sketch.jpg)):
- **Чёрный модуль (`DriveBase`):** 4WD CAD-ровер (Clearpath Husky/Jackal + fallback Blender 5.0) — отвечает строго за движение (`/base/cmd_vel`, `/base/odom`, E-STOP).
- **Красный модуль (`PerceptionDeck`):** верхняя сенсорно-вычислительная надстройка (360° LiDAR, 2 камеры с обогревом оптики, IMU, CV, детекция налипания мокрого снега) — анализирует обстановку при движении.
- **Фиолетовый модуль (`CleaningAttachment`):** быстросъёмный передний Г-образный агрегат с аппаратным **interlock** (работает только когда база едет):
  1. **Приоритет №1 — Зима / Улица (`street_plaza`, 40×28 м):** **Снегоуборочный модуль** (отвал-лопата + шнекоротор с управляемым желобом выброса, БЕЗ вакуума; сухой/мокрый снег, наледь, налипание на датчики, тёплая станция зарядки и оттайки).
  2. **Модуль №2 — Кампус / Внутри (`campus_hall`, 32×24 м):** сменный **Модуль пылесоса** (боковые щётки + сухой вакуум + бункер с автосбросом на базе + защита от луж `wet_hazard`).

## Документация старта
- [PLAN.md](PLAN.md) — архитектурный план и критерии готовности.
- [AGENTS.md](AGENTS.md) — правила Isaac Sim 6.1, 3D-пайплайна (CAD + Blender 5.0 + `.glb` слот) и донора `D:\go2-inspection`.
- [SWARM_PROMPT.md](SWARM_PROMPT.md) — готовый промпт для запуска сборки командой `/swarm` в новом чате.
- Эскиз 3-модульного робота: [docs/concept_sketch.jpg](docs/concept_sketch.jpg).
- Контракты: [CLEANER_HAL_AND_RESOURCES.md](docs/contracts/CLEANER_HAL_AND_RESOURCES.md) · [SCENE_ROBOT_AND_CV_CONTRACT.md](docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md) · [API_DB_AND_FSM_CONTRACT.md](docs/contracts/API_DB_AND_FSM_CONTRACT.md).
