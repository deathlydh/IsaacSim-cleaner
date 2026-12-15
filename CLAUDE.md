# CLAUDE.md — `D:\IsaacSim-cleaner`

Полные инструкции, архитектура и правила для агентов и Swarm находятся в [AGENTS.md](AGENTS.md) и [PLAN.md](PLAN.md).

Критичные инварианты (никогда не нарушать):
1. `D:\go2-inspection` — только чтение (донор). Все изменения строго внутри `D:\IsaacSim-cleaner`.
2. Никогда не запускать Isaac Sim / Kit из-под агента — его запускает пользователь двойным кликом.
3. Перед сменой сцены в Isaac Sim 6.1: `timeline.stop()` + ~10 кадров ожидания; не закрывать render product камеры при активных аннотаторах.
4. Для красивого 3D-корпуса и пропсов использовать локальный `"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background --python ...` + PolyHaven CC0 + генерацию PBR-текстур (без платных API).
5. В `cv/` строго запрещены импорты `omni`, `pxr`, `sim`, `backend`, `mission` — только пиксели RGB-кадра (проверяется AST-тестом `tests/test_cv_no_truth_leak.py`).
6. Параллельные воркеры Swarm работают офлайн и не конкурируют за порт Isaac Sim `:8226`/`:8227`.
