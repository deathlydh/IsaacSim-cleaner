"""Run a CleanBot S1 Kit script (including top-level `await`) from Kit's `--exec` or Script Editor.

Kit's `--exec` and Script Editor execute files synchronously, whereas Isaac Sim 6.1 scene
entrypoints (such as `start_cleaner.py`) use `omni.kit.app.next_update_async()` and async
stage opening. This wrapper compiles the target with `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`,
injects `name=value` arguments into the script globals, waits `WARMUP_FRAMES` for the GUI
to finish booting, and runs the target on Kit's asyncio event loop.

Usage:
    isaac-sim.bat --enable isaacsim.code_editor.python_server ^
        --/exts/isaacsim.code_editor.python_server/port=8226 ^
        --exec "D:/IsaacSim-cleaner/tools/isaac/run_in_kit.py D:/IsaacSim-cleaner/tools/isaac/start_cleaner.py site_id=street_plaza"
"""
from __future__ import annotations

import ast
import asyncio
import sys
from typing import Any

try:
    import carb
    import omni.kit.app

    _IN_KIT = True
except ImportError:
    carb = None  # type: ignore[assignment]
    omni = None  # type: ignore[assignment]
    _IN_KIT = False

DEFAULT_TARGET = "D:/IsaacSim-cleaner/tools/isaac/start_cleaner.py"
WARMUP_FRAMES = 60  # let the Kit GUI finish initializing before opening the stage


def _parse_args(items: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Parse `name=value` pairs into a dict; Python literals are decoded, else plain strings."""
    args: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            continue
        name, raw = item.split("=", 1)
        key = name.strip()
        if not key:
            continue
        try:
            args[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            args[key] = raw
    return args


async def _run(target: str, args: dict[str, Any]) -> None:
    app = omni.kit.app.get_app()
    for _ in range(WARMUP_FRAMES):
        await app.next_update_async()
    with open(target, encoding="utf-8") as handle:
        source = handle.read()
    code = compile(source, target, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    # Same injection contract as isaacsim_send.py --arg: target scripts read globals/dir().
    scope: dict[str, Any] = {"__name__": "__main__", "__file__": target, **args}
    carb.log_warn(f"run_in_kit: running {target} with {args}")
    try:
        result = eval(code, scope)
        if asyncio.iscoroutine(result) or asyncio.isfuture(result):
            await result
        else:
            task = scope.get("_kit_task")
            if asyncio.iscoroutine(task) or asyncio.isfuture(task):
                await task
        carb.log_warn(f"run_in_kit: finished {target}")
    except Exception as error:  # surface in the Kit Console window instead of failing silently
        carb.log_error(f"run_in_kit: {target} failed: {error!r}")
        raise


def _schedule_from_argv(argv: list[str] | None = None) -> Any:
    items = list(sys.argv[1:] if argv is None else argv)
    target = items.pop(0) if items and items[0].endswith(".py") else DEFAULT_TARGET
    return asyncio.ensure_future(_run(target, _parse_args(items)))


if _IN_KIT and __name__ not in ("tools.isaac.run_in_kit", "run_in_kit"):
    _schedule_from_argv()
