"""Cleanliness scoring, recommended action logic, and before/after verification."""
from __future__ import annotations

from typing import Any

import numpy as np

from cv.debris_detector import OCCLUSION_FOULED_THRESHOLD_PCT


def compute_cleanliness_score(
    detections: list[dict[str, Any]],
    site_id: str = "street_plaza",
    sensor_occlusion_pct: float = 0.0,
) -> tuple[float, bool]:
    """Compute pixel-derived cleanliness_score (0..100) and is_clean boolean."""
    penalty = 0.0
    has_significant_cleanable = False

    for det in detections:
        kind = str(det.get("kind", ""))
        area = float(det.get("area_ratio", 0.0))
        if kind in ("dry_snow", "wet_snow"):
            # Snow drifts cover substantial pavement area
            weight = 440.0 if kind == "wet_snow" else 380.0
            penalty += min(65.0, 20.0 + area * weight)
            if area >= 0.005:
                has_significant_cleanable = True
        elif kind == "ice_patch":
            penalty += min(45.0, 18.0 + area * 300.0)
            if area >= 0.005:
                has_significant_cleanable = True
        elif kind == "dry_trash":
            penalty += min(55.0, 22.0 + area * 480.0)
            if area >= 0.002:
                has_significant_cleanable = True
        elif kind in ("wet_hazard", "large_obstacle"):
            penalty += min(40.0, 16.0 + area * 260.0)

    raw_score = max(0.0, min(100.0, 100.0 - penalty))

    occ = float(sensor_occlusion_pct)
    if occ >= OCCLUSION_FOULED_THRESHOLD_PCT:
        # Cannot reliably verify clean ground when lens is fouled with wet snow
        raw_score = min(raw_score, max(0.0, 100.0 - occ))
        return round(raw_score, 2), False

    is_clean = bool(raw_score >= 85.0 and not has_significant_cleanable)
    return round(raw_score, 2), is_clean


def determine_recommended_action(
    detections: list[dict[str, Any]],
    sensor_fouled: bool,
    site_id: str = "street_plaza",
) -> str:
    """Map pixel detections & sensor fouling status to Contract 2 recommended_action."""
    if sensor_fouled:
        return "activate_heater_or_dock"

    if any(bool(d.get("avoid_contact", False)) for d in detections):
        return "bypass_obstacle"

    kinds = [str(d.get("kind", "")) for d in detections]
    if "ice_patch" in kinds:
        return "slow_ice"

    if "wet_snow" in kinds:
        return "snow_turbo"

    if site_id == "street_plaza":
        dry_snow_area = sum(float(d.get("area_ratio", 0.0)) for d in detections if d.get("kind") == "dry_snow")
        if dry_snow_area >= 0.14:
            return "snow_turbo"
        return "continue"

    trash_dets = [d for d in detections if d.get("kind") == "dry_trash"]
    trash_area = sum(float(d.get("area_ratio", 0.0)) for d in trash_dets)
    if len(trash_dets) >= 2 or trash_area >= 0.04:
        return "vacuum_turbo"
    return "continue"


def compare_before_after(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    site_id: str = "street_plaza",
    lighting: str = "day",
    save_before_path: str | None = None,
    save_after_path: str | None = None,
) -> dict[str, Any]:
    """Compare before-cleaning and after-cleaning frames via pixel-only CV analysis."""
    from cv.pipeline import analyze_floor_frame

    before_result = analyze_floor_frame(
        before_rgb,
        site_id=site_id,
        lighting=lighting,
        save_annotated_path=save_before_path,
    )
    after_result = analyze_floor_frame(
        after_rgb,
        site_id=site_id,
        lighting=lighting,
        save_annotated_path=save_after_path,
    )

    before_score = float(before_result["cleanliness_score"])
    after_score = float(after_result["cleanliness_score"])
    improvement_pct = round(after_score - before_score, 2)
    verified_clean = bool(
        after_result["is_clean"]
        and not after_result["sensor_fouled"]
        and (after_score > before_score or before_score >= 85.0)
    )

    return {
        "before_score": round(before_score, 2),
        "after_score": round(after_score, 2),
        "improvement_pct": improvement_pct,
        "verified_clean": verified_clean,
        "before_result": before_result,
        "after_result": after_result,
        "before_path": before_result.get("annotated_path"),
        "after_path": after_result.get("annotated_path"),
    }
