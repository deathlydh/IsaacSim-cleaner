"""Zero-cheating AST & runtime isolation audit for the cv/ package.

Permanently enforces Contract 2 CV isolation invariant:
- NO .py file under cv/ may import omni, pxr, sim, backend, mission, adapters, tools,
  carb, isaacsim, or planner (neither static nor dynamic __import__/import_module).
- NO .py file under cv/ may reference TruthProvider, DebrisSceneSimulator, site.json,
  cleanbot_s1.json, default_targets, or evaluation.json.
- Runtime CV operates purely on raw RGB pixel arrays.
"""
from __future__ import annotations

import ast
from pathlib import Path
import unittest

import numpy as np

from cv.pipeline import analyze_floor_frame

REPO_ROOT = Path(__file__).resolve().parent.parent
CV_DIR = REPO_ROOT / "cv"

FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "omni",
        "pxr",
        "sim",
        "backend",
        "mission",
        "adapters",
        "tools",
        "carb",
        "isaacsim",
        "planner",
    }
)

FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "TruthProvider",
        "truth_provider",
        "DebrisSceneSimulator",
        "load_site_config",
        "CoveragePlanner",
    }
)

FORBIDDEN_STRING_SUBSTRINGS: tuple[str, ...] = (
    "site.json",
    "cleanbot_s1.json",
    "evaluation.json",
    "default_targets",
    "TruthProvider",
    "truth_provider",
    "DebrisSceneSimulator",
    "omni.",
    "pxr.",
)

FORBIDDEN_READ_CALLS: frozenset[str] = frozenset(
    {
        "open",
        "read_text",
        "read_bytes",
    }
)


def _iter_cv_py_files() -> list[Path]:
    return sorted(CV_DIR.rglob("*.py"))


class CvNoTruthLeakTest(unittest.TestCase):
    def test_cv_package_has_no_forbidden_imports(self) -> None:
        files = _iter_cv_py_files()
        self.assertGreaterEqual(len(files), 5, "Expected pixel-only CV modules under cv/")

        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(
                            root,
                            FORBIDDEN_IMPORT_ROOTS,
                            f"Forbidden import '{alias.name}' in {path.relative_to(REPO_ROOT)}:{node.lineno}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        root = node.module.split(".")[0]
                        self.assertNotIn(
                            root,
                            FORBIDDEN_IMPORT_ROOTS,
                            f"Forbidden from-import '{node.module}' in {path.relative_to(REPO_ROOT)}:{node.lineno}",
                        )
                elif isinstance(node, ast.Call):
                    func_name = ""
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                    if func_name in ("__import__", "import_module") and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            root = arg0.value.split(".")[0]
                            self.assertNotIn(
                                root,
                                FORBIDDEN_IMPORT_ROOTS,
                                f"Forbidden dynamic import '{arg0.value}' in {path.relative_to(REPO_ROOT)}:{node.lineno}",
                            )

    def test_cv_package_never_references_truth_or_site_configs(self) -> None:
        for path in _iter_cv_py_files():
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    self.assertNotIn(
                        node.id,
                        FORBIDDEN_IDENTIFIERS,
                        f"Forbidden identifier '{node.id}' in {path.relative_to(REPO_ROOT)}:{node.lineno}",
                    )
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr,
                        FORBIDDEN_IDENTIFIERS,
                        f"Forbidden attribute '{node.attr}' in {path.relative_to(REPO_ROOT)}:{node.lineno}",
                    )
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad in FORBIDDEN_STRING_SUBSTRINGS:
                        self.assertNotIn(
                            bad,
                            node.value,
                            f"Forbidden string literal '{bad}' in {path.relative_to(REPO_ROOT)}:{node.lineno}",
                        )

    def test_cv_package_does_not_read_external_files(self) -> None:
        for path in _iter_cv_py_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func_name = ""
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                    self.assertNotIn(
                        func_name,
                        FORBIDDEN_READ_CALLS,
                        f"CV module {path.relative_to(REPO_ROOT)}:{node.lineno} must not call '{func_name}()'",
                    )

    def test_pipeline_runs_purely_on_raw_rgb_array(self) -> None:
        raw_dark = np.full((720, 1280, 3), 55, dtype=np.uint8)
        res = analyze_floor_frame(raw_dark, site_id="street_plaza", lighting="day")
        expected_keys = {
            "ok",
            "engine",
            "processing_ms",
            "cleanliness_score",
            "is_clean",
            "sensor_occlusion_pct",
            "sensor_fouled",
            "recommended_action",
            "detections",
            "frame_quality",
            "annotated_path",
        }
        self.assertTrue(res["ok"])
        self.assertEqual(set(res.keys()), expected_keys)
        self.assertEqual(res["detections"], [])
        self.assertTrue(res["is_clean"])
        self.assertFalse(res["sensor_fouled"])


if __name__ == "__main__":
    unittest.main()
