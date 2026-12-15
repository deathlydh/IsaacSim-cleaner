# CleanBot S1 — Автономный робот-уборщик (NVIDIA Isaac Sim 6.1)

Цифровой двойник автономного промышленного робота-уборщика **CleanBot S1** для больших помещений кампусов (`campus_hall`, 32×24 м) и уличных площадей (`street_plaza`, 40×28 м):
- **Робот:** PhysX `diff-drive` (`0.85 × 0.65 × 0.78 м`), промышленный 3D-корпус (Blender 5.0 + OpenUSD), 2 вращающиеся боковые щётки, роликовая щётка и поднимаемый скребок, 360° LiDAR, 2 RGB-камеры, маячок и LED-полоса состояния FSM.
- **Автономная станция:** зарядка батареи + автосброс мусорного бункера + долив чистой / слив грязной воды с точным возобновлением уборки с первой неубранной клетки.
- **Навигация и покрытие:** Coverage Path Planning (змейка + кромки + сетка `0.5 м` + A* объезд по LiDAR + супервизор безопасности перед пешеходами).
- **Независимое CV:** pixel-only OpenCV на CPU (`dry_trash`, `leaves`, `liquid_spill`, `large_obstacle`, контроль чистоты «до/после», AST-тест 0% утечки эталона) + слот под ONNX/YOLO.
- **SCADA веб-пульт:** React 18 + TypeScript + FastAPI + SQLite WAL + 60 FPS карта покрытия/загрязнений + 7 демо-сценариев в 1 клик + PDF/CSV-акты уборки.
- **Запуск в 1 клик:** живой 3D Isaac Sim 6.1 + автономный Mock-стенд без GPU.

## Документация старта
- [PLAN.md](PLAN.md) — архитектурный план и критерии готовности.
- [AGENTS.md](AGENTS.md) — правила Isaac Sim 6.1, Blender 5.0 (headless) и донорских модулей `D:\go2-inspection`.
- [SWARM_PROMPT.md](SWARM_PROMPT.md) — готовый промпт для запуска сборки проекта командой `/swarm` в новом чате.
- Контракты подсистем:
  - [CLEANER_HAL_AND_RESOURCES.md](docs/contracts/CLEANER_HAL_AND_RESOURCES.md)
  - [SCENE_ROBOT_AND_CV_CONTRACT.md](docs/contracts/SCENE_ROBOT_AND_CV_CONTRACT.md)
  - [API_DB_AND_FSM_CONTRACT.md](docs/contracts/API_DB_AND_FSM_CONTRACT.md)
