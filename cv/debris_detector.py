"""Pixel-only OpenCV floor/snow debris detection and wet-snow lens occlusion analysis.

Strictly operates on raw RGB image arrays without any external ground-truth,
simulator, or scene-file dependencies.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

CLASS_LABELS_RU: dict[str, str] = {
    "dry_snow": "Сухой снег",
    "wet_snow": "Мокрый снег",
    "ice_patch": "Наледь / гололёд",
    "dry_trash": "Сухой мусор",
    "wet_hazard": "Лужа (не всасывать!)",
    "large_obstacle": "Крупное препятствие",
}

AVOID_CONTACT_CLASSES: frozenset[str] = frozenset({"wet_hazard", "large_obstacle"})
OCCLUSION_FOULED_THRESHOLD_PCT: float = 45.0

_WORK_WIDTH = 640
_WORK_HEIGHT = 360


def _ensure_rgb_u8(image_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _project_pixel_to_ground_offset(
    cx_px: float,
    bottom_y_px: float,
    img_w: int,
    img_h: int,
    camera_role: str,
) -> list[float]:
    """Pure pinhole geometry projection from image bottom-center pixel to [forward_m, lateral_m]."""
    if camera_role == "floor":
        cam_z = 0.56
        pitch = math.radians(50.0)
        hfov = math.radians(74.0)
    else:
        cam_z = 0.74
        pitch = math.radians(22.0)
        hfov = math.radians(78.0)

    fx = (img_w * 0.5) / math.tan(hfov * 0.5)
    rx = (cx_px - img_w * 0.5) / fx
    ry = (bottom_y_px - img_h * 0.5) / fx
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)

    world_fwd = cos_p - ry * sin_p
    world_down = sin_p + ry * cos_p
    if world_down <= 0.05:
        return [8.0, round(float(-rx * 6.0), 2)]

    t = cam_z / world_down
    fwd_m = max(0.2, min(15.0, t * world_fwd))
    lat_m = max(-8.0, min(8.0, -t * rx))
    return [round(float(fwd_m), 2), round(float(lat_m), 2)]


def assess_frame_quality(image_rgb: np.ndarray, lighting: str = "day") -> dict[str, Any]:
    """Compute basic pixel-level image brightness, contrast, sharpness, and exposure status."""
    rgb = _ensure_rgb_u8(image_rgb)
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (_WORK_WIDTH, _WORK_HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sharpness = float(np.var(lap))

    dark_limit = 22.0 if lighting == "night" else 32.0 if lighting == "dusk" else 42.0
    if brightness < dark_limit:
        exposure = "dark"
    elif brightness > 235.0 and contrast < 20.0:
        exposure = "overexposed"
    else:
        exposure = "ok"

    return {
        "width": int(w),
        "height": int(h),
        "brightness_mean": round(brightness, 2),
        "contrast_std": round(contrast, 2),
        "sharpness_laplacian": round(sharpness, 2),
        "exposure": exposure,
        "blurry": bool(sharpness < 18.0),
    }


def estimate_sensor_occlusion(
    image_rgb: np.ndarray,
    lighting: str = "day",
) -> tuple[float, bool, np.ndarray]:
    """Pixel-only wet-snow lens fouling detector.

    Detects defocused bright milky-white/pale-grey snow clumps adhered directly to the
    camera glass by combining:
      - Very low local high-frequency Laplacian variance & gradient energy (optical defocus),
      - High brightness + low saturation + cool/neutral white balance (rejects warm beige
        indoor floors and darker winter sky/cobblestone),
      - Contiguous component area threshold (rejects tiny specular glints).

    Returns (sensor_occlusion_pct, sensor_fouled, occlusion_mask_work_res).
    """
    rgb = _ensure_rgb_u8(image_rgb)
    small = cv2.resize(rgb, (_WORK_WIDTH, _WORK_HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    r_ch = small[:, :, 0].astype(np.int16)
    b_ch = small[:, :, 2].astype(np.int16)

    # Local high-frequency texture via 3x3 Laplacian variance & Sobel magnitude in a 15x15 window
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_mean = cv2.boxFilter(lap, cv2.CV_32F, (15, 15))
    lap_sq_mean = cv2.boxFilter(lap * lap, cv2.CV_32F, (15, 15))
    local_lap_var = np.maximum(0.0, lap_sq_mean - lap_mean * lap_mean)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.abs(gx) + np.abs(gy)
    local_grad = cv2.boxFilter(grad_mag, cv2.CV_32F, (15, 15))

    if lighting == "night":
        v_min, s_max = 142, 52
    elif lighting == "dusk":
        v_min, s_max = 160, 52
    else:
        v_min, s_max = 198, 44

    # Optical defocus kills high-frequency Laplacian variance & Sobel gradient energy,
    # whereas in-focus 3D ground snow mounds retain measurable shading gradient & edge texture.
    low_texture = (local_lap_var < 2.8) & (local_grad < 1.15)
    milky_snow = (v_ch >= v_min) & (s_ch <= s_max) & (b_ch >= r_ch - 3)
    cand = (low_texture & milky_snow).astype(np.uint8) * 255

    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    total_px = float(_WORK_WIDTH * _WORK_HEIGHT)
    min_blob_px = int(0.015 * total_px)

    valid_mask = np.zeros((_WORK_HEIGHT, _WORK_WIDTH), dtype=np.uint8)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_blob_px:
            continue
        # Defocused snow clumps cover broad regions or encroach from lens borders
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        touches_border = (
            x0 <= 6 or y0 <= 6 or (x0 + bw) >= (_WORK_WIDTH - 6) or (y0 + bh) >= (_WORK_HEIGHT - 6)
        )
        if touches_border or area >= int(0.04 * total_px):
            valid_mask[labels == lbl] = 255

    if np.any(valid_mask):
        # Recover exact 7 px border eroded by the 15x15 local-texture window
        valid_mask = cv2.dilate(valid_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    valid_px = int(np.count_nonzero(valid_mask))

    occlusion_pct = round(min(100.0, (100.0 * valid_px) / total_px), 2)
    sensor_fouled = bool(occlusion_pct >= OCCLUSION_FOULED_THRESHOLD_PCT)
    return occlusion_pct, sensor_fouled, valid_mask


def _make_detection(
    kind: str,
    confidence: float,
    bbox_work: tuple[int, int, int, int],
    area_px_work: float,
    orig_w: int,
    orig_h: int,
    camera_role: str,
) -> dict[str, Any]:
    sx = orig_w / float(_WORK_WIDTH)
    sy = orig_h / float(_WORK_HEIGHT)
    x1 = max(0, min(orig_w - 1, int(round(bbox_work[0] * sx))))
    y1 = max(0, min(orig_h - 1, int(round(bbox_work[1] * sy))))
    x2 = max(x1 + 1, min(orig_w, int(round(bbox_work[2] * sx))))
    y2 = max(y1 + 1, min(orig_h, int(round(bbox_work[3] * sy))))

    area_ratio = area_px_work / float(_WORK_WIDTH * _WORK_HEIGHT)
    cx_orig = 0.5 * (x1 + x2)
    offset_m = _project_pixel_to_ground_offset(cx_orig, float(y2), orig_w, orig_h, camera_role)
    return {
        "kind": kind,
        "label_ru": CLASS_LABELS_RU[kind],
        "confidence": round(float(max(0.5, min(0.99, confidence))), 3),
        "bbox": [x1, y1, x2, y2],
        "area_ratio": round(float(area_ratio), 5),
        "ground_offset_m": offset_m,
        "avoid_contact": bool(kind in AVOID_CONTACT_CLASSES),
    }


def _is_thin_floor_line(cnt: np.ndarray, bw: int, bh: int, area: float) -> bool:
    """Pure geometric filter rejecting painted zone border stripes and thin floor tile seams."""
    rect = cv2.minAreaRect(cnt)
    rw, rh = sorted((float(rect[1][0]), float(rect[1][1])))
    rot_ar = rh / max(1.0, rw)
    if rw < 13.0 and rot_ar >= 5.5:
        return True
    perim = float(cv2.arcLength(cnt, True))
    stroke_w = (2.0 * float(area)) / max(1.0, perim)
    extent = float(area) / max(1.0, float(bw * bh))
    if stroke_w < 20.0 and perim >= 220.0 and extent < 0.25:
        return True
    return False


def _detect_street_plaza(
    small_rgb: np.ndarray,
    orig_w: int,
    orig_h: int,
    camera_role: str,
    lighting: str,
    occlusion_mask: np.ndarray,
) -> list[dict[str, Any]]:
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    r_ch = small_rgb[:, :, 0].astype(np.int16)
    b_ch = small_rgb[:, :, 2].astype(np.int16)

    roi_y0 = int(0.03 * _WORK_HEIGHT) if camera_role == "floor" else int(0.145 * _WORK_HEIGHT)
    # Exclude fixed bottom self-chassis/scoop lip edge (bottom 11.5% of camera mount FOV)
    roi_y1 = int(0.885 * _WORK_HEIGHT)
    roi_mask = np.zeros((_WORK_HEIGHT, _WORK_WIDTH), dtype=np.uint8)
    roi_mask[roi_y0:roi_y1, :] = 255

    # Exclude lens-fouling snow blobs and their soft optical blur rim from ground target detection
    if np.any(occlusion_mask):
        occ_dil = cv2.dilate(occlusion_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
        roi_mask[occ_dil > 0] = 0

    if int(np.count_nonzero(roi_mask)) < 2500:
        return []

    claimed = np.zeros((_WORK_HEIGHT, _WORK_WIDTH), dtype=np.uint8)
    detections: list[dict[str, Any]] = []

    # 1. large_obstacle (high-visibility safety orange traffic cone / barrier)
    v_cone_min = 82 if lighting == "day" else 56 if lighting == "dusk" else 50
    orange_raw = (((h_ch <= 20) | (h_ch >= 166)) & (s_ch >= 105) & (v_ch >= v_cone_min) & (roi_mask > 0)).astype(np.uint8) * 255
    # Merge cone orange bands across wide horizontal white reflective collars
    cone_merged = cv2.morphologyEx(orange_raw, cv2.MORPH_CLOSE, np.ones((43, 9), np.uint8))
    cone_merged = cv2.morphologyEx(cone_merged, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(cone_merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 180.0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < 22 or bw < 12:
            continue
        orange_px = int(np.count_nonzero(orange_raw[y : y + bh, x : x + bw]))
        if orange_px < 95:
            continue
        # Expand slightly downward to cover weighted rubber base and clear small snow apron directly under cone
        by2 = min(roi_y1, y + bh + max(6, bh // 8))
        bx1 = max(0, x - 4)
        bx2 = min(_WORK_WIDTH, x + bw + 4)
        conf = 0.80 + min(0.18, (orange_px / max(1.0, float(bw * bh))) * 0.35)
        detections.append(
            _make_detection("large_obstacle", conf, (bx1, y, bx2, by2), float(area), orig_w, orig_h, camera_role)
        )
        # Claim cone + immediate base apron so reflective collars and base snow aren't double-reported
        pad_x = max(14, bw // 2)
        pad_y_bot = max(16, bh // 4)
        claimed[max(0, y - 6) : min(_WORK_HEIGHT, by2 + pad_y_bot), max(0, bx1 - pad_x) : min(_WORK_WIDTH, bx2 + pad_x)] = 255

    # 2. ice_patch (glossy bluish-cyan glazed ice sheet)
    v_ice_min = 95 if lighting == "day" else 70 if lighting == "dusk" else 62
    ice_raw = (
        (h_ch >= 88)
        & (h_ch <= 118)
        & (s_ch >= 52)
        & (v_ch >= v_ice_min)
        & ((b_ch - r_ch) >= 34)
        & (roi_mask > 0)
        & (claimed == 0)
    ).astype(np.uint8) * 255
    ice_mask = cv2.morphologyEx(ice_raw, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    ice_mask = cv2.morphologyEx(ice_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    ice_claimed = np.zeros((_WORK_HEIGHT, _WORK_WIDTH), dtype=np.uint8)
    contours, _ = cv2.findContours(ice_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 420.0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if _is_thin_floor_line(cnt, bw, bh, float(area)):
            continue
        cmask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(cmask, [cnt - [x, y]], -1, 255, -1)
        sub_s = s_ch[y : y + bh, x : x + bw][cmask > 0]
        sub_v = v_ch[y : y + bh, x : x + bw][cmask > 0]
        if sub_s.size == 0:
            continue
        s_med = float(np.median(sub_s))
        v_p90 = float(np.percentile(sub_v, 90))
        conf = 0.78 + min(0.18, (s_med / 140.0) * 0.14 + (0.05 if v_p90 > v_ice_min + 45 else 0.0))
        detections.append(
            _make_detection("ice_patch", conf, (x, y, x + bw, y + bh), float(area), orig_w, orig_h, camera_role)
        )
        cv2.drawContours(ice_claimed, [cnt], -1, 255, -1)

    if np.any(ice_claimed):
        # Claim specular highlight halo around glazed ice so sun-glint edges aren't misreported as wet_snow
        ice_halo = cv2.dilate(ice_claimed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        claimed = cv2.bitwise_or(claimed, ice_halo)

    # 3. dry_snow vs wet_snow (distinctly brighter than dark wet cobblestone)
    unclaimed_roi = (roi_mask > 0) & (claimed == 0)
    roi_v = v_ch[unclaimed_roi]
    if roi_v.size < 500:
        return detections

    v_p35 = float(np.percentile(roi_v, 35))
    if lighting == "day":
        v_pave = max(48.0, min(94.0, v_p35))
        snow_v_thresh = max(116.0, v_pave + 38.0)
        dry_v75_min, dry_v50_min, dry_s_max = 205.0, 188.0, 22.0
    elif lighting == "dusk":
        v_pave = max(34.0, min(74.0, v_p35))
        snow_v_thresh = max(102.0, v_pave + 38.0)
        dry_v75_min, dry_v50_min, dry_s_max = 175.0, 158.0, 26.0
    else:
        v_pave = max(24.0, min(64.0, v_p35))
        snow_v_thresh = max(88.0, v_pave + 36.0)
        dry_v75_min, dry_v50_min, dry_s_max = 165.0, 148.0, 26.0

    # Separate bright fresh dry snow core and lower-luminance slushy wet snow cleanly
    snow_raw = (unclaimed_roi & (v_ch >= snow_v_thresh) & (s_ch <= 72)).astype(np.uint8) * 255
    snow_mask = cv2.morphologyEx(snow_raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    snow_mask = cv2.morphologyEx(snow_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    has_occlusion = int(np.count_nonzero(occlusion_mask)) >= int(0.05 * _WORK_WIDTH * _WORK_HEIGHT)
    lap_sq = (
        cv2.Laplacian(cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F, ksize=3) ** 2
        if has_occlusion
        else None
    )

    contours, _ = cv2.findContours(snow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 420.0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if _is_thin_floor_line(cnt, bw, bh, float(area)):
            continue
        # Ignore distant off-plaza horizon berms strictly attached to the upper sky/curb border on FrontCamera
        if camera_role == "front" and y <= (roi_y0 + 3) and (y + bh) <= int(0.46 * _WORK_HEIGHT):
            continue
        cmask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(cmask, [cnt - [x, y]], -1, 255, -1)
        m = cmask > 0
        sub_v = v_ch[y : y + bh, x : x + bw][m]
        sub_s = s_ch[y : y + bh, x : x + bw][m]
        if sub_v.size == 0:
            continue
        # Reject defocused translucent lens-smudge halos when active lens fouling is present:
        # in-focus 3D snow blankets have smooth bright tops (low median) yet crisp 3D seam/edge
        # Laplacian energy (p90 >= 1000), whereas defocused lens-smudge rims stay globally soft.
        if lap_sq is not None:
            sub_lap = lap_sq[y : y + bh, x : x + bw][m]
            sharpness_med = float(np.median(sub_lap))
            sharpness_p90 = float(np.percentile(sub_lap, 90))
            if sharpness_med < 120.0 and sharpness_p90 < 1000.0:
                continue

        v50 = float(np.median(sub_v))
        v75 = float(np.percentile(sub_v, 75))
        s50 = float(np.median(sub_s))

        if v75 >= dry_v75_min and v50 >= dry_v50_min and s50 <= dry_s_max:
            kind = "dry_snow"
            conf = 0.84 + min(0.14, (v75 - dry_v75_min) / 140.0 + (dry_s_max - s50) / 160.0)
        else:
            kind = "wet_snow"
            slush_margin = max(0.0, (v50 - snow_v_thresh) / 60.0)
            conf = 0.78 + min(0.17, slush_margin * 0.12 + min(0.08, s50 / 120.0))

        detections.append(
            _make_detection(kind, conf, (x, y, x + bw, y + bh), float(area), orig_w, orig_h, camera_role)
        )

    detections.sort(key=lambda d: d["area_ratio"], reverse=True)
    return detections


def _detect_campus_hall(
    small_rgb: np.ndarray,
    orig_w: int,
    orig_h: int,
    camera_role: str,
    lighting: str,
    occlusion_mask: np.ndarray,
) -> list[dict[str, Any]]:
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2].astype(np.float32)
    r_ch = small_rgb[:, :, 0].astype(np.float32)
    b_ch = small_rgb[:, :, 2].astype(np.float32)

    roi_y0 = int(0.03 * _WORK_HEIGHT) if camera_role == "floor" else int(0.145 * _WORK_HEIGHT)
    # Exclude only the narrow bottom vacuum-housing lip on FrontCamera (FloorCamera is unobstructed)
    roi_y1 = _WORK_HEIGHT if camera_role == "floor" else int(0.955 * _WORK_HEIGHT)
    roi_mask = np.zeros((_WORK_HEIGHT, _WORK_WIDTH), dtype=np.uint8)
    roi_mask[roi_y0:roi_y1, :] = 255
    if np.any(occlusion_mask):
        occ_dil = cv2.dilate(occlusion_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
        roi_mask[occ_dil > 0] = 0

    roi_bool = roi_mask > 0
    if int(np.count_nonzero(roi_bool)) < 2500:
        return []

    # Self-calibrated clean porcelain tile background from ROI median (lighting-invariant)
    l_bg = float(np.median(lab[:, :, 0][roi_bool]))
    a_bg = float(np.median(lab[:, :, 1][roi_bool]))
    b_bg = float(np.median(lab[:, :, 2][roi_bool]))
    v_bg = max(40.0, float(np.median(v_ch[roi_bool])))

    dl = lab[:, :, 0] - l_bg
    da = lab[:, :, 1] - a_bg
    db = lab[:, :, 2] - b_bg
    delta_e = np.sqrt(dl * dl + 1.45 * da * da + 1.45 * db * db)
    chroma_diff = np.sqrt(da * da + db * db)

    # Solid foreground objects (morph open 5x5 completely eliminates thin 1-2 px porcelain grout lines!)
    de_thresh = 21.0 if lighting == "day" else 17.5 if lighting == "dusk" else 15.0
    solid_raw = (roi_bool & (delta_e >= de_thresh)).astype(np.uint8) * 255
    solid_clean = cv2.morphologyEx(solid_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Chromatic / granular debris mask (coffee crumbs, warm paper, colored bottles; ignores neutral grey grout!)
    chroma_thresh = 8.5 if lighting == "day" else 6.8 if lighting == "dusk" else 5.5
    chroma_raw = (roi_bool & (chroma_diff >= chroma_thresh) & (delta_e >= de_thresh * 0.72)).astype(np.uint8) * 255
    chroma_clean = cv2.morphologyEx(chroma_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    chroma_clean = cv2.morphologyEx(chroma_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    fg_mask = cv2.bitwise_or(solid_clean, chroma_clean)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_sq = lap * lap

    detections: list[dict[str, Any]] = []
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 240.0:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 10 or bh < 10:
            continue
        if _is_thin_floor_line(cnt, bw, bh, float(area)):
            continue

        cmask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(cmask, [cnt - [x, y]], -1, 255, -1)
        m = cmask > 0

        sub_v = v_ch[y : y + bh, x : x + bw][m]
        sub_r = r_ch[y : y + bh, x : x + bw][m]
        sub_g = small_rgb[:, :, 1].astype(np.float32)[y : y + bh, x : x + bw][m]
        sub_b = b_ch[y : y + bh, x : x + bw][m]
        sub_h = h_ch[y : y + bh, x : x + bw][m]
        sub_s = s_ch[y : y + bh, x : x + bw][m]
        if sub_v.size == 0:
            continue

        h_over_w = bh / max(1.0, float(bw))
        # Reject wide horizontal far-wall/window/column backdrop bands touching top of FrontCamera ROI
        if camera_role == "front" and y <= (roi_y0 + 3):
            if bw >= int(0.46 * _WORK_WIDTH) or (h_over_w < 0.62 and (y + bh) <= int(0.50 * _WORK_HEIGHT)):
                continue

        v_med = float(np.median(sub_v))
        v_p20 = float(np.percentile(sub_v, 20))
        v_ratio = v_med / v_bg
        v_p20_ratio = v_p20 / v_bg
        b_minus_r = float(np.median(sub_b - sub_r))
        h_med = float(np.median(sub_h))
        warm_frac = float(np.mean((sub_r - sub_b) > 8.0))
        # Vivid high-visibility safety orange (excludes muted brown coffee grounds / kraft paper)
        orange_frac = float(
            np.mean(
                ((sub_h <= 16) | (sub_h >= 168))
                & (sub_s >= 145)
                & (sub_v >= v_bg * 0.72)
                & (sub_r >= sub_g * 1.65)
            )
        )

        # Interior smoothness check (eroded mask avoids contour edge gradient)
        inner = cv2.erode(cmask, np.ones((5, 5), np.uint8)) > 0
        if int(np.count_nonzero(inner)) >= 40:
            interior_lap_energy = float(np.mean(lap_sq[y : y + bh, x : x + bw][inner]))
            inner_v = v_ch[y : y + bh, x : x + bw][inner]
            specular_frac = float(np.mean(inner_v > (v_med + 22.0)))
        else:
            interior_lap_energy = float(np.mean(lap_sq[y : y + bh, x : x + bw][m]))
            specular_frac = 0.0

        is_cool_puddle = (b_minus_r >= 7.0) or (
            v_ratio < 0.35 and b_minus_r >= 3.0 and 92.0 <= h_med <= 135.0
        )

        # 1. large_obstacle: high-vis safety cone OR bulky solid dark upright 3D object (backpack)
        if orange_frac >= 0.16 or (
            v_ratio < 0.58 and v_p20_ratio < 0.44 and h_over_w >= 0.62 and area >= 1100.0
        ):
            kind = "large_obstacle"
            conf = 0.85 + min(0.13, max(0.0, (0.48 - v_p20_ratio) * 0.35) + (0.08 if orange_frac >= 0.16 else 0.0))
        # 2. wet_hazard: dark cool bluish-slate reflective smooth flat meltwater puddle
        elif (
            v_ratio < 0.88
            and is_cool_puddle
            and warm_frac < 0.14
            and h_over_w <= 0.62
            and area >= 600.0
            and (interior_lap_energy < 160.0 or specular_frac >= 0.02)
        ):
            kind = "wet_hazard"
            conf = 0.82 + min(0.15, min(0.10, b_minus_r / 80.0) + (0.05 if specular_frac >= 0.02 else 0.0))
        # 3. dry_trash: crumpled paper, coffee grounds/crumbs, cup, bottle, leaflets
        else:
            kind = "dry_trash"
            de_med = float(np.median(delta_e[y : y + bh, x : x + bw][m]))
            conf = 0.76 + min(0.19, de_med / 180.0 + (0.04 if warm_frac > 0.25 else 0.0))

        detections.append(
            _make_detection(kind, conf, (x, y, x + bw, y + bh), float(area), orig_w, orig_h, camera_role)
        )

    detections.sort(key=lambda d: d["area_ratio"], reverse=True)
    return detections


def detect_debris_and_snow(
    image_rgb: np.ndarray,
    site_id: str = "street_plaza",
    camera_role: str = "front",
    lighting: str = "day",
    occlusion_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Run pixel-only OpenCV detection for all 6 snow/ice/debris/hazard/obstacle classes."""
    rgb = _ensure_rgb_u8(image_rgb)
    orig_h, orig_w = rgb.shape[:2]
    small = cv2.resize(rgb, (_WORK_WIDTH, _WORK_HEIGHT), interpolation=cv2.INTER_AREA)

    if occlusion_mask is None:
        occ_mask = np.zeros((_WORK_HEIGHT, _WORK_WIDTH), dtype=np.uint8)
    elif occlusion_mask.shape != (_WORK_HEIGHT, _WORK_WIDTH):
        occ_mask = cv2.resize(occlusion_mask, (_WORK_WIDTH, _WORK_HEIGHT), interpolation=cv2.INTER_NEAREST)
    else:
        occ_mask = occlusion_mask

    if site_id == "campus_hall":
        return _detect_campus_hall(small, orig_w, orig_h, camera_role, lighting, occ_mask)
    return _detect_street_plaza(small, orig_w, orig_h, camera_role, lighting, occ_mask)
