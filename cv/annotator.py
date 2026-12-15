"""Crisp Russian-capable CV frame annotator with bounding boxes, cleanliness meter, and HUD."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "dry_snow": (56, 189, 248),      # sky cyan
    "wet_snow": (245, 158, 11),      # amber
    "ice_patch": (96, 165, 250),     # ice blue
    "dry_trash": (52, 211, 153),     # emerald
    "wet_hazard": (239, 68, 68),     # crimson danger
    "large_obstacle": (249, 115, 22),  # safety orange-red
}

_ACTION_LABELS_RU: dict[str, str] = {
    "continue": "Штатная уборка",
    "snow_turbo": "ТУРБО-ШНЕК (тяжёлый снег)",
    "slow_ice": "СНИЗИТЬ СКОРОСТЬ (наледь)",
    "vacuum_turbo": "ТУРБО-ПЫЛЕСОС",
    "bypass_obstacle": "ОБЪЕЗД ПРЕПЯТСТВИЯ (A*)",
    "activate_heater_or_dock": "ОБОГРЕВ ОПТИКИ / ОТТАЙКА НА БАЗЕ",
}

_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                font = ImageFont.truetype(candidate, size=size)
                _FONT_CACHE[size] = font
                return font
            except OSError:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def annotate_frame(
    image_rgb: np.ndarray,
    analysis: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render bounding boxes, Cyrillic class tags, cleanliness meter, occlusion warning, and optional HUD."""
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    canvas = arr.copy()
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    h, w = canvas.shape[:2]

    # Semi-transparent top HUD panel
    top_h = 54
    hud_overlay = canvas.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, top_h), (15, 23, 42), -1)
    cv2.addWeighted(hud_overlay, 0.78, canvas, 0.22, 0.0, dst=canvas)

    # Cleanliness meter bar inside top HUD
    score = float(analysis.get("cleanliness_score", 0.0))
    occ_pct = float(analysis.get("sensor_occlusion_pct", 0.0))
    sensor_fouled = bool(analysis.get("sensor_fouled", False))
    action = str(analysis.get("recommended_action", "continue"))
    proc_ms = float(analysis.get("processing_ms", 0.0))
    detections = list(analysis.get("detections", []))

    bar_x0, bar_y0, bar_w, bar_h = 16, 30, 210, 14
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (51, 65, 85), -1)
    fill_w = int(round(bar_w * max(0.0, min(100.0, score)) / 100.0))
    bar_col = (34, 197, 94) if score >= 85.0 else (245, 158, 11) if score >= 50.0 else (239, 68, 68)
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + bar_h), bar_col, -1)
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (148, 163, 184), 1)

    # Draw bounding boxes using OpenCV for sharp lines
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        kind = str(det.get("kind", "dry_snow"))
        col = _CLASS_COLORS_RGB.get(kind, (56, 189, 248))
        thickness = 3 if det.get("avoid_contact") else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thickness, cv2.LINE_AA)

        # Corner ticks for industrial HUD feel
        tick = min(14, max(6, (x2 - x1) // 6))
        for cx, cy, dx, dy in (
            (x1, y1, tick, tick),
            (x2, y1, -tick, tick),
            (x1, y2, tick, -tick),
            (x2, y2, -tick, -tick),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx, cy), (255, 255, 255), 2)
            cv2.line(canvas, (cx, cy), (cx, cy + dy), (255, 255, 255), 2)

    # Prominent occlusion warning banner if wet snow fouls the camera optics
    if sensor_fouled:
        banner = canvas.copy()
        cv2.rectangle(banner, (16, top_h + 10), (w - 16, top_h + 58), (185, 28, 28), -1)
        cv2.addWeighted(banner, 0.86, canvas, 0.14, 0.0, dst=canvas)
        cv2.rectangle(canvas, (16, top_h + 10), (w - 16, top_h + 58), (252, 165, 165), 2)

    # Optional bottom telemetry bar
    if telemetry:
        bot_h = 38
        bot_overlay = canvas.copy()
        cv2.rectangle(bot_overlay, (0, h - bot_h), (w, h), (15, 23, 42), -1)
        cv2.addWeighted(bot_overlay, 0.78, canvas, 0.22, 0.0, dst=canvas)

    # Crisp Unicode/Cyrillic text pass via PIL
    pil_img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(pil_img)
    font_sm = _get_font(15)
    font_md = _get_font(17)
    font_lg = _get_font(20)

    status_tag = "ЧИСТО" if analysis.get("is_clean") else f"ОБЪЕКТОВ: {len(detections)}"
    draw.text((16, 7), f"ЧИСТОТА: {score:.0f}%  ({status_tag})", fill=(241, 245, 249), font=font_md)

    action_ru = _ACTION_LABELS_RU.get(action, action)
    action_col = (248, 113, 113) if action in ("bypass_obstacle", "activate_heater_or_dock") else (251, 191, 36) if action != "continue" else (74, 222, 128)
    draw.text((335, 8), f"ДЕЙСТВИЕ: {action_ru}", fill=action_col, font=font_md)
    draw.text(
        (335, 30),
        f"Оптика (снег): {occ_pct:.1f}%  |  CV: {proc_ms:.1f} мс  |  {analysis.get('engine', 'opencv')}",
        fill=(148, 163, 184),
        font=font_sm,
    )

    if sensor_fouled:
        draw.text(
            (32, top_h + 22),
            f"ВНИМАНИЕ: НАЛИПАНИЕ МОКРОГО СНЕГА НА ОПТИКУ ({occ_pct:.1f}%) — ВКЛЮЧИТЬ ОБОГРЕВ / ОТТАЙКА НА БАЗЕ",
            fill=(255, 255, 255),
            font=font_lg,
        )

    # Labels above each detection bbox
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1 = int(bbox[0]), int(bbox[1])
        kind = str(det.get("kind", "dry_snow"))
        col = _CLASS_COLORS_RGB.get(kind, (56, 189, 248))
        label_ru = str(det.get("label_ru", kind))
        conf = float(det.get("confidence", 0.0))
        avoid_tag = " [ОБЪЕЗД!]" if det.get("avoid_contact") else ""
        text = f"{label_ru} {int(round(conf * 100))}%{avoid_tag}"
        tb = draw.textbbox((0, 0), text, font=font_sm)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        ty = max(top_h + 4, y1 - th - 10)
        tx = max(4, min(w - tw - 12, x1))
        draw.rectangle([tx, ty, tx + tw + 10, ty + th + 6], fill=col)
        draw.text((tx + 5, ty + 2), text, fill=(15, 23, 42), font=font_sm)

    if telemetry:
        pose = telemetry.get("pose") or {}
        if isinstance(pose, dict):
            px, py, yaw = pose.get("x", 0.0), pose.get("y", 0.0), pose.get("yaw_deg", 0.0)
        else:
            px, py, yaw = getattr(pose, "x", 0.0), getattr(pose, "y", 0.0), getattr(pose, "yaw_deg", 0.0)
        batt = telemetry.get("battery_pct")
        if batt is None and isinstance(telemetry.get("resources"), dict):
            batt = telemetry["resources"].get("battery_pct")
        mode = telemetry.get("cleaning_mode", "idle")
        site = telemetry.get("site_id", "")
        hud_line = f"CleanBot S1  |  {site}  |  Поза: ({px:.1f}, {py:.1f}, {yaw:.0f}°)  |  Режим: {mode}"
        if batt is not None:
            hud_line += f"  |  АКБ: {float(batt):.1f}%"
        draw.text((16, h - 28), hud_line, fill=(226, 232, 240), font=font_sm)

    return np.asarray(pil_img, dtype=np.uint8)
