"""Offline OpenUSD (`pxr`) bootstrap helper for CleanBot S1 tools and tests.

Allows running all scene builders, live controller offline tests, and USD validators
under standard system Python 3.12 without launching Isaac Sim, by automatically
discovering `omni.usd.libs-*` inside Isaac Sim 6.1's `extscache` (or using an
already-installed `pxr` inside Kit / Blender 5.0).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

DEFAULT_ISAAC_EXTSCACHE_CANDIDATES = (
    Path(os.environ.get("ISAAC_SIM_ROOT", r"D:\isaacsim")) / "extscache",
    Path(r"D:\isaacsim\extscache"),
    Path(r"C:\isaacsim\extscache"),
)

_BOOTSTRAPPED = False


def ensure_pxr_available() -> bool:
    """Ensure `pxr` is importable in the current Python interpreter.

    Returns True if `from pxr import Usd` succeeds after adding Isaac Sim's offline
    `omni.usd.libs-*` directory and DLL search path if necessary.
    """
    global _BOOTSTRAPPED
    try:
        from pxr import Usd  # noqa: F401
        _BOOTSTRAPPED = True
        return True
    except ImportError:
        pass

    for ext_root in DEFAULT_ISAAC_EXTSCACHE_CANDIDATES:
        if not ext_root.is_dir():
            continue
        matches = sorted(ext_root.glob("omni.usd.libs-*"), reverse=True)
        for usd_dir in matches:
            if str(usd_dir) not in sys.path:
                sys.path.insert(0, str(usd_dir))
            bin_dir = usd_dir / "bin"
            if bin_dir.is_dir():
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except OSError:
                        pass
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            try:
                from pxr import Usd  # noqa: F401
                _BOOTSTRAPPED = True
                return True
            except ImportError:
                continue
    return False


def import_pxr() -> tuple[Any, ...]:
    """Import and return core pxr modules `(Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel, UsdUtils, Vt)`."""
    if not ensure_pxr_available():
        raise ImportError(
            "OpenUSD `pxr` could not be imported. Ensure Isaac Sim `extscache/omni.usd.libs-*` "
            "or Blender/Kit Python with `pxr` is installed."
        )
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel, UsdUtils, Vt

    return Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel, UsdUtils, Vt
