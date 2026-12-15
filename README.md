# CleanBot S1 — Всесезонный гусеничный модульный робот (Yarbo Core Style • NVIDIA Isaac Sim 6.1)

<p align="center">
  <img src="docs/concept_render_yarbo.jpg" alt="CleanBot S1 — Гусеничный 3-модульный робот-снегоуборщик в стиле Yarbo Core" width="84%" />
</p>

Sim-to-Real цифровой двойник **полноразмерного гусеничного 3-модульного автономного робота (`1.38 × 0.92 × 1.04 м`)** в стиле **Yarbo Core**:
- **Чёрная гусеничная база (`DriveBase`):** всепогодная платформа на резиновых гусеницах (уклон до 35°, `-30..+60 °C`, аппаратный E-STOP, передний Quick-Hitch, плоская **беспроводная зарядная плита с подогревом**) — задача **ехать**.
- **Красный верхний модуль (`PerceptionDeck`):** 2 RTK-GNSS антенны (улица без кабеля) + 360° LiDAR (улица и кампус) + стереокамеры с обогревом оптики и детекцией налипания мокрого снега + радар безопасности — задача **анализировать при движении**.
- **Фиолетовый передний модуль (`CleaningAttachment` — 3 сменных модуля с жёстким interlock):**
  1. **Зима · Улица (`street_plaza`, приоритет №1):** **Снегоуборщик** (шнекоротор до 12 м выброса + бульдозерный отвал, БЕЗ вакуума).
  2. **Осень · Улица (`street_plaza`, осень):** **Листодув** (до 305 км/ч, направленный сгон листвы).
  3. **Кампус · Внутри (`campus_hall`):** **Пылесос** (боковые щётки + вакуум + бункер 35 л + защита фильтра от луж).

## Документация старта
- [PLAN.md](PLAN.md) — архитектурный план и критерии готовности.
- [AGENTS.md](AGENTS.md) — правила Isaac Sim 6.1, Blender 5.0 (headless) и донора `D:\go2-inspection`.
- [SWARM_PROMPT.md](SWARM_PROMPT.md) — готовый промпт для запуска сборки командой `/swarm` в новом чате.
- Визуальные эталоны: [docs/concept_render_yarbo.jpg](docs/concept_render_yarbo.jpg) · [docs/concept_sketch.jpg](docs/concept_sketch.jpg) · [docs/concept_render_proto.jpg](docs/concept_render_proto.jpg) · [docs/concept_render.jpg](docs/concept_render.jpg).
- Контракты: [CLEANER_HAL_AND_RESOURCES.md](docs/contracts/CLEANER_HAL_AND_RESOURCES.md) · [SCENE_ROBOT_AND_CV_CONTRACT.md](docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md) · [API_DB_AND_FSM_CONTRACT.md](docs/contracts/API_DB_AND_FSM_CONTRACT.md).
