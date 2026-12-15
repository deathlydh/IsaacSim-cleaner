# CleanBot S1 — Модульный автономный снегоуборщик и уборщик кампуса (NVIDIA Isaac Sim 6.1)

<table>
  <tr>
    <td width="50%" align="center">
      <b>Полевой прототип V1 (основной эталон)</b><br/>
      <img src="docs/concept_render_proto.jpg" alt="CleanBot S1 — полевой прототип V1" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>Целевой серийный образ V2</b><br/>
      <img src="docs/concept_render.jpg" alt="CleanBot S1 — целевой коммерческий образ V2" width="100%" />
    </td>
  </tr>
</table>

Sim-to-Real цифровой двойник **полноразмерного 3-модульного автономного робота (`1.42 × 0.92 × 1.04 м`)** (эталон V1 [docs/concept_render_proto.jpg](docs/concept_render_proto.jpg), ориентир V2 [docs/concept_render.jpg](docs/concept_render.jpg), схема [docs/concept_sketch.jpg](docs/concept_sketch.jpg)):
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
