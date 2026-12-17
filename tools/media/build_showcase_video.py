"""Reproducible showcase video builder for CleanBot S1 (NVIDIA Isaac Sim 6.1 Digital Twin).

Produces:
  1. reports/showcase/cleanbot_s1_linkedin_en.mp4  (1920x1080 @ 30 FPS, H.264, EN titles)
  2. reports/showcase/cleanbot_s1_client_ru.mp4    (1920x1080 @ 30 FPS, H.264, RU titles)
  3. docs/media/cleanbot_s1_demo_preview.mp4       (1280x720  @ 30 FPS, H.264, compact preview < 12 MB)
  4. Optimized palettegen GIFs:
       - docs/media/cleanbot_front_cv_live.gif
       - docs/media/cleanbot_campus_vacuum_3d.gif

Strictly uses ffmpeg (via imageio-ffmpeg) with `-c:v libx264 -pix_fmt yuv420p -movflags +faststart`
(NO OpenCV mp4v) for full LinkedIn / Telegram / iOS / browser compatibility.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "reports" / "showcase" / "_raw"
OUT_DIR = ROOT / "reports" / "showcase"
QA_DIR = ROOT / "reports" / "live_isaac_qa"
PREVIEW_DIR = ROOT / "reports" / "scene_preview"
MEDIA_DIR = ROOT / "docs" / "media"
VERIFY_DIR = OUT_DIR / "_verify"

W, H = 1920, 1080
FPS = 30
XFADE_FRAMES = 14  # 0.47s smooth crossfade

# Dark Industrial Design Tokens (matching CleanBot S1 SCADA UI)
BG_DARK = (7, 11, 20)
CARD_BG = (11, 18, 34, 224)
CARD_BG_SOLID = (12, 20, 36)
BORDER_SUBTLE = (71, 85, 105, 150)
ACCENT_CYAN = (56, 189, 248)
ACCENT_VIOLET = (167, 139, 250)
ACCENT_EMERALD = (16, 185, 129)
ACCENT_AMBER = (245, 158, 11)
ACCENT_RED = (239, 68, 68)
TEXT_PRIMARY = (248, 250, 252)
TEXT_SECONDARY = (186, 200, 220)
TEXT_MUTED = (148, 163, 184)

# Windows fonts with full Latin + Cyrillic coverage
FONT_DIR = Path(r"C:\Windows\Fonts")


def _load_font(names: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    for n in names:
        p = FONT_DIR / n
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


class Fonts:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, weight: str, size: int) -> ImageFont.FreeTypeFont:
        key = (weight, size)
        if key not in self._cache:
            mapping = {
                "black": ("seguibl.ttf", "segoeuib.ttf", "arialbd.ttf"),
                "bold": ("segoeuib.ttf", "arialbd.ttf"),
                "semibold": ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"),
                "regular": ("segoeui.ttf", "arial.ttf"),
                "mono_bold": ("consolab.ttf", "segoeuib.ttf"),
                "mono": ("consola.ttf", "segoeui.ttf"),
            }
            self._cache[key] = _load_font(mapping.get(weight, ("segoeui.ttf",)), size)
        return self._cache[key]


FONTS = Fonts()


# ---------------------------------------------------------------------------
# Easing & image utility helpers
# ---------------------------------------------------------------------------
def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_cover(img: np.ndarray, target_w: int, target_h: int, zoom: float = 1.0, pan_x: float = 0.0, pan_y: float = 0.0) -> np.ndarray:
    """Scale image to fill (target_w, target_h) with exact aspect ratio, optional zoom & pan (-1..1)."""
    ih, iw = img.shape[:2]
    scale = max(target_w / iw, target_h / ih) * max(1.0, zoom)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    max_ox = max(0, nw - target_w)
    max_oy = max(0, nh - target_h)
    ox = int(round(max_ox * (0.5 + 0.5 * max(-1.0, min(1.0, pan_x)))))
    oy = int(round(max_oy * (0.5 + 0.5 * max(-1.0, min(1.0, pan_y)))))
    return resized[oy : oy + target_h, ox : ox + target_w].copy()


def resize_contain(img: np.ndarray, target_w: int, target_h: int, bg: tuple[int, int, int] = BG_DARK) -> np.ndarray:
    """Scale image to fit cleanly inside (target_w, target_h) preserving aspect ratio."""
    ih, iw = img.shape[:2]
    scale = min(target_w / iw, target_h / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.full((target_h, target_w, 3), bg, dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


class FrameSequence:
    """Lazy-cached frame sequence with smooth temporal interpolation."""

    def __init__(self, paths: list[Path]) -> None:
        if not paths:
            raise ValueError("Empty FrameSequence")
        self.paths = paths
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.paths)

    def _get(self, idx: int) -> np.ndarray:
        idx = max(0, min(len(self.paths) - 1, idx))
        if idx not in self._cache:
            # Keep memory bounded (~60 frames cached per sequence)
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
            self._cache[idx] = load_rgb(self.paths[idx])
        return self._cache[idx]

    def sample(self, norm_t: float, *, blend: bool = True) -> np.ndarray:
        t = max(0.0, min(1.0, norm_t))
        pos = t * (len(self.paths) - 1)
        i0 = int(math.floor(pos))
        i1 = min(len(self.paths) - 1, i0 + 1)
        frac = pos - i0
        f0 = self._get(i0)
        if not blend or i0 == i1 or frac < 0.04:
            return f0
        if frac > 0.96:
            return self._get(i1)
        f1 = self._get(i1)
        return cv2.addWeighted(f0, 1.0 - frac, f1, frac, 0.0)


# ---------------------------------------------------------------------------
# Dark Industrial HUD & Overlay Drawing (PIL RGBA composited cleanly)
# ---------------------------------------------------------------------------
_VIGNETTE_BOTTOM: np.ndarray | None = None
_GRID_BG_CACHE: np.ndarray | None = None


def get_bottom_vignette() -> np.ndarray:
    global _VIGNETTE_BOTTOM
    if _VIGNETTE_BOTTOM is None:
        alpha = np.zeros((H, W), dtype=np.float32)
        band = 300
        ramp = np.linspace(0.0, 0.82, band, dtype=np.float32) ** 1.35
        alpha[H - band :, :] = ramp[:, None]
        # Subtle top vignette too for top pills
        top_band = 110
        top_ramp = np.linspace(0.58, 0.0, top_band, dtype=np.float32) ** 1.2
        alpha[:top_band, :] = np.maximum(alpha[:top_band, :], top_ramp[:, None])
        _VIGNETTE_BOTTOM = alpha
    return _VIGNETTE_BOTTOM


def apply_vignette(rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
    v = get_bottom_vignette() * strength
    out = rgb.astype(np.float32)
    # Blend toward BG_DARK
    bg = np.array(BG_DARK, dtype=np.float32)[None, None, :]
    out = out * (1.0 - v[:, :, None]) + bg * v[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def get_industrial_bg() -> np.ndarray:
    """Crisp dark slate background with architectural subtle blueprint grid + ambient bloom."""
    global _GRID_BG_CACHE
    if _GRID_BG_CACHE is None:
        base = np.full((H, W, 3), BG_DARK, dtype=np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        # Subtle cyan bloom top-left, violet bloom bottom-right
        d1 = ((xx - W * 0.22) / (W * 0.55)) ** 2 + ((yy - H * 0.14) / (H * 0.55)) ** 2
        d2 = ((xx - W * 0.82) / (W * 0.55)) ** 2 + ((yy - H * 0.88) / (H * 0.55)) ** 2
        bloom1 = np.exp(-d1 * 2.2)[:, :, None] * np.array([12.0, 42.0, 62.0], dtype=np.float32)
        bloom2 = np.exp(-d2 * 2.2)[:, :, None] * np.array([34.0, 20.0, 58.0], dtype=np.float32)
        base = base + bloom1 + bloom2
        img = np.clip(base, 0, 255).astype(np.uint8)
        # Subtle 48px grid
        grid_col = (18, 28, 46)
        for x in range(0, W, 48):
            img[:, x : x + 1] = np.clip(img[:, x : x + 1].astype(np.int16) + 7, 0, 255).astype(np.uint8)
        for y in range(0, H, 48):
            img[y : y + 1, :] = np.clip(img[y : y + 1, :].astype(np.int16) + 7, 0, 255).astype(np.uint8)
        _GRID_BG_CACHE = img
    return _GRID_BG_CACHE.copy()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    *,
    font: ImageFont.FreeTypeFont,
    accent: tuple[int, int, int] = ACCENT_CYAN,
    bg: tuple[int, int, int, int] = (10, 17, 32, 224),
    text_color: tuple[int, int, int] = TEXT_PRIMARY,
    dot: bool = True,
    pad_x: int = 16,
    pad_y: int = 9,
    align_right: bool = False,
) -> tuple[int, int, int, int]:
    tw, th = _text_size(draw, text, font)
    dot_w = 16 if dot else 0
    w = tw + dot_w + pad_x * 2
    h = th + pad_y * 2 + 2
    x0 = (x - w) if align_right else x
    y0 = y
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=h // 2, fill=bg, outline=(*accent, 145), width=2)
    tx = x0 + pad_x
    if dot:
        r = 5
        cy = y0 + h // 2
        draw.ellipse([tx, cy - r, tx + 2 * r, cy + r], fill=(*accent, 255))
        tx += dot_w
    draw.text((tx, y0 + pad_y - 2), text, font=font, fill=(*text_color, 255))
    return (x0, y0, x0 + w, y0 + h)


def draw_lower_third(
    overlay: Image.Image,
    *,
    tag: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int] = ACCENT_CYAN,
    pills: list[tuple[str, tuple[int, int, int]]] | None = None,
    alpha_scale: float = 1.0,
    y_offset: int = 0,
) -> None:
    if alpha_scale <= 0.01:
        return
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    f_tag = FONTS.get("mono_bold", 17)
    f_title = FONTS.get("black", 42)
    f_sub = FONTS.get("semibold", 23)
    f_pill = FONTS.get("semibold", 18)

    # Measure widths dynamically so nothing ever clips!
    tag_w, tag_h = _text_size(d, tag, f_tag)
    title_w, title_h = _text_size(d, title, f_title)
    sub_w, sub_h = _text_size(d, subtitle, f_sub) if subtitle else (0, 0)

    pills_row_w = 0
    if pills:
        for txt, _col in pills:
            pw, _ = _text_size(d, txt, f_pill)
            pills_row_w += pw + 48 + 12

    card_w = min(W - 96, max(tag_w + 60, title_w + 68, sub_w + 68, pills_row_w + 52))
    has_pills = bool(pills)
    card_h = 30 + tag_h + 10 + title_h + (12 + sub_h if subtitle else 0) + (56 if has_pills else 0) + 22
    x0 = 48
    y0 = H - 46 - card_h + y_offset

    # Dark glass card + crisp left accent bar
    d.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=16,
        fill=(9, 15, 29, 222),
        outline=(*accent, 115),
        width=2,
    )
    d.rounded_rectangle([x0, y0 + 14, x0 + 6, y0 + card_h - 14], radius=3, fill=(*accent, 255))

    cy = y0 + 20
    # Tag with live indicator dot
    d.ellipse([x0 + 26, cy + 5, x0 + 36, cy + 15], fill=(*accent, 255))
    d.text((x0 + 46, cy), tag, font=f_tag, fill=(*accent, 255))
    cy += tag_h + 8

    # Main headline
    d.text((x0 + 26, cy), title, font=f_title, fill=(*TEXT_PRIMARY, 255))
    cy += title_h + 10

    if subtitle:
        d.text((x0 + 26, cy), subtitle, font=f_sub, fill=(*TEXT_SECONDARY, 255))
        cy += sub_h + 14

    if pills:
        px = x0 + 26
        for txt, col in pills:
            box = draw_pill(
                d,
                px,
                cy,
                txt,
                font=f_pill,
                accent=col,
                bg=(15, 24, 44, 235),
                pad_x=14,
                pad_y=7,
            )
            px = box[2] + 10

    if alpha_scale < 0.999:
        r, g, b, a = layer.split()
        a = a.point(lambda v: int(v * alpha_scale))
        layer = Image.merge("RGBA", (r, g, b, a))
    overlay.alpha_composite(layer)


def composite_rgba(rgb: np.ndarray, overlay: Image.Image) -> np.ndarray:
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def add_global_chrome(rgb: np.ndarray, *, chapter_label: str, top_right_pill: str | None, progress: float, accent: tuple[int, int, int] = ACCENT_CYAN) -> np.ndarray:
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f_ch = FONTS.get("mono_bold", 16)
    draw_pill(d, 36, 26, chapter_label, font=f_ch, accent=accent, bg=(9, 15, 29, 212), pad_x=14, pad_y=7)
    if top_right_pill:
        draw_pill(
            d,
            W - 36,
            26,
            top_right_pill,
            font=f_ch,
            accent=ACCENT_EMERALD,
            bg=(9, 15, 29, 212),
            pad_x=14,
            pad_y=7,
            align_right=True,
        )
    # Sleek 4px progress bar along bottom edge
    d.rectangle([0, H - 4, W, H], fill=(15, 23, 42, 200))
    pw = int(round(W * max(0.0, min(1.0, progress))))
    if pw > 0:
        d.rectangle([0, H - 4, pw, H], fill=(*accent, 255))
    return composite_rgba(rgb, ov)


# ---------------------------------------------------------------------------
# Bilingual Text Pack (EN for LinkedIn / RU for Client)
# ---------------------------------------------------------------------------
COPY: dict[str, dict[str, Any]] = {
    "en": {
        "brand_badge": "CLEANBOT S1 • ISAAC SIM 6.1",
        "s1_chapter": "01 / 07 · LIVE 3D PHYSICS",
        "s1_top_pill": "4WD • 0.92 m AUGER • 161×113 SNOW",
        "s1_tag": "LIVE RTX SIMULATION  •  NVIDIA ISAAC SIM 6.1",
        "s1_title": "CleanBot S1",
        "s1_sub": "Autonomous Modular Winter & Campus Robot  |  Sim-to-Real Digital Twin",
        "s2_chapter": "02 / 07 · MODULAR PLATFORM & 1-CLICK LAUNCH",
        "s2a_header": "3-MODULE QUICK-HITCH ARCHITECTURE WITH HARDWARE MOTION INTERLOCK",
        "s2a_snow_lbl": "WINTER CONFIG: SNOW PLOW + AUGER (0.92 m, NO VACUUM)",
        "s2a_vac_lbl": "CAMPUS CONFIG: INDOOR DRY VACUUM (0.76 m, 35 L HOPPER)",
        "s2a_m1_t": "1. DriveBase (Black)",
        "s2a_m1_s": "4WD 1.42×0.92×1.04 m · E-STOP · 48V",
        "s2a_m2_t": "2. PerceptionDeck (Red)",
        "s2a_m2_s": "360° LiDAR · 4 Heated RTX Cams · RTK",
        "s2a_m3_t": "3. Quick-Hitch (Violet)",
        "s2a_m3_s": "Snow Auger ↔ Vacuum · Motion Interlock",
        "s2b_tag": "ZERO-CLI ORCHESTRATOR  •  CLEANBOT_START.BAT",
        "s2b_title": '1-Click "Services" Control Panel',
        "s2b_sub": "Starts & auto-connects NVIDIA Isaac Sim 6.1 (:8227/:8765) and WSL2 ROS 2 Humble Nav2",
        "s3_chapter": "03 / 07 · E1 SNOW CLEARING + SCADA + LIVE CV",
        "s3_header": "SYNCHRONIZED AUTONOMOUS SNOW CLEARING (ZONE E1)  •  100% ZERO-SLIVER COVERAGE",
        "s3_left_hdr": "NVIDIA ISAAC SIM 6.1 · LIVE 3D RTX VIEWPORT (161×113 HEIGHTFIELD + 72 EJECTA)",
        "s3_rt_hdr": "LIVE SCADA CONSOLE · 60 FPS COVERAGE MAP & 3-MODULE INTERLOCK",
        "s3_rb_hdr": "FRONT RTX CAMERA · PIXEL-ONLY CV (DRY SNOW 97% · 0% TRUTH-LEAK)",
        "s3_kpi": [
            ("COVERAGE PLANNER", "Dense E1 Snake (0.74 m)"),
            ("SNOW PHYSICS", "161×113 Seamless + Banks"),
            ("CHUTE CONTROL", "Dynamic Side Deflection"),
            ("CV ISOLATION", "AST Verified · 0% Leak"),
        ],
        "s4_chapter": "04 / 07 · CROWD SAFETY & DEEP SNOW",
        "s4a_top_pill": "SOCIAL SAFETY SUPERVISOR · ACTIVE",
        "s4a_tag": "DYNAMIC PEDESTRIAN SAFETY  •  5× 101-JOINT ACTORS",
        "s4a_title": "Crowd Slowdown, Chute Deflection & Interlock Stop",
        "s4a_sub": "Automatically aims snow discharge AWAY from pedestrians and halts auger at < 1.4 m",
        "s4a_pills": [
            ("Speed <= 0.45 m/s", ACCENT_AMBER),
            ("Chute Auto-Deflect AWAY", ACCENT_VIOLET),
            ("Interlock Stop < 1.4 m", ACCENT_RED),
        ],
        "s4b_top_pill": "3-TIER DEEP SNOW STRATEGY",
        "s4b_tag": "HEAVY DRIFT HANDLING  •  > 0.80 m WALL DETECTION",
        "s4b_title": "Bite & Retract (0.50 m)  +  Smart A* Wall Detour (0.95 m)",
        "s4b_sub": "Controlled deep_snow_bite passes at 0.25 m/s; never rams walls > 0.80 m — reroutes via A*",
        "s4b_pills": [
            ("0.50 m -> deep_snow_bite", ACCENT_CYAN),
            ("0.95 m Wall -> A* Detour", ACCENT_EMERALD),
            ("Auger Load Guard <= 85%", ACCENT_AMBER),
        ],
        "s5_chapter": "05 / 07 · 4 RTX CAMERAS & SAFETY BLACKBOX",
        "s5a_header": "360° LIVE RTX PERCEPTION  •  4 SIMULTANEOUS CAMERAS (:8765 HTTP · ZERO CUDA 700)",
        "s5a_cams": [
            ("FRONT CAMERA · 0° (-18° PITCH) · 1280×720", ACCENT_CYAN),
            ("LEFT CAMERA · +90° (-15° PITCH) · 640×360", (56, 210, 235)),
            ("RIGHT CAMERA · -90° (-15° PITCH) · 640×360", ACCENT_AMBER),
            ("FLOOR CAMERA · 0° (-42° PITCH) · 640×360", ACCENT_VIOLET),
        ],
        "s5b_tag": "ACTIVE OPERATION SCADA  •  SAFETY & TELEMETRY",
        "s5b_title": "Safety Watchdog 0.5 s, 4WD Slip & 5 Hz Mission Blackbox",
        "s5b_sub": "4-camera switcher, synced live CV telemetry cards, and downloadable NDJSON flight recorder",
        "s5b_pills": [
            ("Watchdog 0.5 s · OK", ACCENT_EMERALD),
            ("4WD Wheel Slip 4.8%", ACCENT_CYAN),
            ("Synced CV · 21.6 ms", ACCENT_VIOLET),
            ("5 Hz NDJSON Blackbox", ACCENT_AMBER),
        ],
        "s6_chapter": "06 / 07 · SWAPPABLE CAMPUS VACUUM",
        "s6_top_pill": "MODULE #2 · CAMPUS HALL ATRIUM",
        "s6_tag": "QUICK-HITCH ATTACHMENT SWAP  •  CAMPUS_HALL",
        "s6_title": "Indoor Campus Dry Vacuum (0.76 m · 35 L Hopper)",
        "s6_sub": "Same DriveBase & PerceptionDeck — vacuums dry debris while avoiding wet puddles & obstacles",
        "s6_pills": [
            ("Dry Trash Cleared", ACCENT_EMERALD),
            ("Wet Hazard Avoided", ACCENT_CYAN),
            ("Backpack Obstacle Bypassed", ACCENT_AMBER),
        ],
        "s7_chapter": "07 / 07 · ARCHITECTURE SUMMARY",
        "s7_badge": "SIM-TO-REAL AUTONOMOUS ROBOTICS DIGITAL TWIN",
        "s7_title": "CleanBot S1",
        "s7_sub": "Modular Autonomous Snow-Clearing & Indoor Campus Cleaning Platform",
        "s7_cards": [
            ("NVIDIA Isaac Sim 6.1", "OpenUSD PBR · 161×113 Snow · 72 Ejecta", ACCENT_EMERALD),
            ("ROS 2 Humble Nav2 & SLAM", "WSL2 Domains 46/47 + Python A* Fallback", ACCENT_CYAN),
            ("4 RTX Cameras + Pixel-Only CV", "ONNX YOLO / OpenCV CPU · 0% Truth-Leak", ACCENT_VIOLET),
            ("Safety & Flight Recorder", "Watchdog 0.5 s · Interlock · 5 Hz Blackbox", ACCENT_AMBER),
            ("128 / 128 Automated Tests", "10 Offline Verification Modules · 100% PASS", ACCENT_EMERALD),
            ("Sim-to-Real Ready", "1-Click Services · Snow Auger ↔ Vacuum Swap", ACCENT_CYAN),
        ],
        "s7_footer": "Open-Source Repository  •  github.com/deathlydh/IsaacSim-cleaner",
    },
    "ru": {
        "brand_badge": "CLEANBOT S1 • ISAAC SIM 6.1",
        "s1_chapter": "01 / 07 · ЖИВАЯ 3D-ФИЗИКА",
        "s1_top_pill": "4WD • ШНЕК 0.92 м • СНЕГ 161×113",
        "s1_tag": "ЖИВАЯ RTX-СИМУЛЯЦИЯ  •  NVIDIA ISAAC SIM 6.1",
        "s1_title": "CleanBot S1",
        "s1_sub": "Автономный модульный робот для снега и кампуса  |  Цифровой двойник Sim-to-Real",
        "s2_chapter": "02 / 07 · 3 МОДУЛЯ И ЗАПУСК В 1 КЛИК",
        "s2a_header": "3-МОДУЛЬНАЯ ПЛАТФОРМА QUICK-HITCH С АППАРАТНЫМ MOTION INTERLOCK",
        "s2a_snow_lbl": "ЗИМНИЙ МОДУЛЬ: ОТВАЛ + ШНЕКОРОТОР (0.92 м, БЕЗ ВАКУУМА)",
        "s2a_vac_lbl": "КАМПУСНЫЙ МОДУЛЬ: СУХОЙ ПЫЛЕСОС (0.76 м, БУНКЕР 35 л)",
        "s2a_m1_t": "1. DriveBase (Чёрный)",
        "s2a_m1_s": "4WD 1.42×0.92×1.04 м · E-STOP · 48 В",
        "s2a_m2_t": "2. PerceptionDeck (Красный)",
        "s2a_m2_s": "LiDAR 360° · 4 RTX-камеры с обогревом · RTK",
        "s2a_m3_t": "3. Навесной модуль (Фиолет.)",
        "s2a_m3_s": "Шнекоротор ↔ Пылесос · Аппаратный Interlock",
        "s2b_tag": "ВЕБ-ОРКЕСТРАТОР БЕЗ КОНСОЛИ  •  CLEANBOT_START.BAT",
        "s2b_title": "Панель «Службы» — запуск стенда в 1 клик",
        "s2b_sub": "Запускает и автоматически подключает NVIDIA Isaac Sim 6.1 (:8227/:8765) и WSL2 ROS 2 Nav2",
        "s3_chapter": "03 / 07 · СНЕГОУБОРКА E1 + SCADA + CV",
        "s3_header": "СИНХРОННАЯ СНЕГОУБОРКА ЗОНЫ E1  •  100% ПОКРЫТИЕ БЕЗ ЩЕЛЕЙ И PIXEL-ONLY CV",
        "s3_left_hdr": "NVIDIA ISAAC SIM 6.1 · ЖИВОЙ 3D-ВЬЮПОРТ (СНЕГ 161×113 + 72 ЧАСТИЦЫ ВЫБРОСА)",
        "s3_rt_hdr": "SCADA-ПУЛЬТ · ЖИВАЯ 60 FPS КАРТА ПОКРЫТИЯ И INTERLOCK 3 МОДУЛЕЙ",
        "s3_rb_hdr": "ФРОНТАЛЬНАЯ RTX-КАМЕРА · PIXEL-ONLY CV (СУХОЙ СНЕГ 97% · 0% УТЕЧКИ ЭТАЛОНА)",
        "s3_kpi": [
            ("ПЛАНИРОВЩИК", "Плотная змейка E1 (0.74 м)"),
            ("ФИЗИКА СНЕГА", "Бесшовный 161×113 + отвалы"),
            ("ЖЕЛОБ ВЫБРОСА", "Динамический автоотвод"),
            ("ИЗОЛЯЦИЯ CV", "AST-аудит · 0% truth-leak"),
        ],
        "s4_chapter": "04 / 07 · ТОЛПА И ГЛУБОКИЙ СНЕГ",
        "s4a_top_pill": "СОЦИАЛЬНАЯ БЕЗОПАСНОСТЬ · АКТИВНА",
        "s4a_tag": "БЕЗОПАСНОСТЬ В ТОЛПЕ  •  5 ПЕШЕХОДОВ (101 СУСТАВ)",
        "s4a_title": "Замедление, отворот желоба ОТ людей и Interlock стоп",
        "s4a_sub": "Автоматический отвод выброса снега на свободную сторону и стоп шнека ближе 1.4 м",
        "s4a_pills": [
            ("Скорость <= 0.45 м/с", ACCENT_AMBER),
            ("Автоотвод желоба ОТ людей", ACCENT_VIOLET),
            ("Interlock стоп < 1.4 м", ACCENT_RED),
        ],
        "s4b_top_pill": "3-УРОВНЕВЫЙ ГЛУБОКИЙ СНЕГ",
        "s4b_tag": "ГЛУБОКИЕ СУГРОБЫ  •  ДЕТЕКЦИЯ СТЕНЫ > 0.80 м",
        "s4b_title": "Надкусывание 0.50 м (deep_snow_bite) + A* объезд стены 0.95 м",
        "s4b_sub": "Аккуратное надкусывание сугроба на 0.25 м/с и умный A* объезд завала 0.95 м без тарана",
        "s4b_pills": [
            ("0.50 м -> deep_snow_bite", ACCENT_CYAN),
            ("Стена 0.95 м -> A* объезд", ACCENT_EMERALD),
            ("Защита шнека <= 85%", ACCENT_AMBER),
        ],
        "s5_chapter": "05 / 07 · 4 RTX-КАМЕРЫ И ЧЁРНЫЙ ЯЩИК",
        "s5a_header": "КРУГОВОЕ RTX-ЗРЕНИЕ 360°  •  4 ЖИВЫЕ КАМЕРЫ ОДНОВРЕМЕННО (:8765 HTTP · 0 CUDA 700)",
        "s5a_cams": [
            ("ФРОНТ · 0° (-18° НАКЛОН) · 1280×720", ACCENT_CYAN),
            ("ЛЕВАЯ · +90° (-15° НАКЛОН) · 640×360", (56, 210, 235)),
            ("ПРАВАЯ · -90° (-15° НАКЛОН) · 640×360", ACCENT_AMBER),
            ("ПОЛ · 0° (-42° НАКЛОН) · 640×360", ACCENT_VIOLET),
        ],
        "s5b_tag": "АКТИВНАЯ УБОРКА SCADA  •  БЕЗОПАСНОСТЬ И ЧЁРНЫЙ ЯЩИК",
        "s5b_title": "Watchdog 0.5 с, пробуксовка 4WD и Чёрный ящик 5 Гц",
        "s5b_sub": "Переключатель 4 RTX-камер, синхронизированные карточки CV и выгрузка лога NDJSON",
        "s5b_pills": [
            ("Watchdog 0.5 с · OK", ACCENT_EMERALD),
            ("Пробуксовка 4WD 4.8%", ACCENT_CYAN),
            ("Синхронный CV · 21.6 мс", ACCENT_VIOLET),
            ("Чёрный ящик 5 Гц NDJSON", ACCENT_AMBER),
        ],
        "s6_chapter": "06 / 07 · ПЫЛЕСОС В КАМПУСЕ",
        "s6_top_pill": "МОДУЛЬ №2 · АТРИУМ КАМПУСА",
        "s6_tag": "БЫСТРОСЪЁМНАЯ НАВЕСКА  •  CAMPUS_HALL",
        "s6_title": "Сменный модуль пылесоса в кампусе (0.76 м · бункер 35 л)",
        "s6_sub": "Та же база DriveBase и PerceptionDeck — уборка сухого мусора с объездом лужи и рюкзака",
        "s6_pills": [
            ("Сухой мусор убран", ACCENT_EMERALD),
            ("Лужа wet_hazard объехана", ACCENT_CYAN),
            ("Рюкзак обойдён по A*", ACCENT_AMBER),
        ],
        "s7_chapter": "07 / 07 · ИТОГИ ПРОЕКТА",
        "s7_badge": "SIM-TO-REAL ЦИФРОВОЙ ДВОЙНИК АВТОНОМНОГО РОБОТА",
        "s7_title": "CleanBot S1",
        "s7_sub": "Модульная автономная платформа для зимней уборки снега и помещений кампуса",
        "s7_cards": [
            ("NVIDIA Isaac Sim 6.1", "OpenUSD PBR · Снег 161×113 · 72 Ejecta", ACCENT_EMERALD),
            ("ROS 2 Humble Nav2 & SLAM", "WSL2 Домены 46/47 + резерв Python A*", ACCENT_CYAN),
            ("4 RTX-камеры + Pixel-Only CV", "ONNX YOLO / OpenCV CPU · 0% утечки", ACCENT_VIOLET),
            ("Безопасность и телеметрия", "Watchdog 0.5 с · Interlock · Blackbox 5 Гц", ACCENT_AMBER),
            ("128 / 128 автотестов PASS", "10 модулей проверки · 0 регрессий", ACCENT_EMERALD),
            ("Готовность Sim-to-Real", "Запуск в 1 клик · Снег ↔ Пылесос", ACCENT_CYAN),
        ],
        "s7_footer": "Открытый репозиторий  •  github.com/deathlydh/IsaacSim-cleaner",
    },
}


# ---------------------------------------------------------------------------
# Media asset loader
# ---------------------------------------------------------------------------
class ShowcaseAssets:
    def __init__(self) -> None:
        self.hook = FrameSequence(sorted((RAW_ROOT / "01_hook").glob("frame_*.jpg")))
        self.e1_3d = FrameSequence(sorted((RAW_ROOT / "02_e1_3d").glob("frame_*.jpg")))
        e1_cv_all = sorted((RAW_ROOT / "02_e1_front_cv").glob("frame_*.jpg"))
        self.e1_cv = FrameSequence(e1_cv_all[12:] if len(e1_cv_all) > 25 else e1_cv_all)
        self.e1_ui = FrameSequence(sorted((RAW_ROOT / "02_e1_scada_overview").glob("frame_*.jpg")))
        self.crowd = FrameSequence(sorted((RAW_ROOT / "04_crowd").glob("frame_*.jpg")))
        ds_all = sorted((RAW_ROOT / "05_deep_snow").glob("frame_*.jpg"))
        self.deep_bite = FrameSequence(ds_all[25:66] if len(ds_all) > 66 else ds_all)
        self.deep_detour = FrameSequence(ds_all[111:130] if len(ds_all) > 130 else ds_all)
        self.deep_wall_still = load_rgb(QA_DIR / "v5_02_deep_snow_wall.png")
        camp_all = sorted((RAW_ROOT / "06_campus").glob("frame_*.jpg"))
        self.campus = FrameSequence(camp_all[:106] if len(camp_all) > 108 else camp_all)

        # 4 synchronized RTX cameras (frames 0..36: Floor transitions across cobblestone/snow boundary + ejecta in Left!)
        fc_dir = RAW_ROOT / "03_four_cams"
        self.cam_front = FrameSequence(sorted(fc_dir.glob("front_*.jpg"))[:38])
        self.cam_left = FrameSequence(sorted(fc_dir.glob("left_*.jpg"))[:38])
        self.cam_right = FrameSequence(sorted(fc_dir.glob("right_*.jpg"))[:38])
        self.cam_floor = FrameSequence(sorted(fc_dir.glob("floor_*.jpg"))[:38])

        # Static high-res studio & SCADA PNGs
        self.cad_snow = load_rgb(PREVIEW_DIR / "cleanbot_snow_views.png")
        self.cad_vac = load_rgb(PREVIEW_DIR / "cleanbot_vacuum_views.png")
        self.ui_services = load_rgb(QA_DIR / "v6_02_services_panel_1440x900.png")
        self.ui_active_op = load_rgb(QA_DIR / "v7_02_active_op_live_rtx.png")


# ---------------------------------------------------------------------------
# Segment Frame Generators (each returns an RGB uint8 (1080, 1920, 3) frame)
# ---------------------------------------------------------------------------
def render_seg1_hook(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    raw = assets.hook.sample(t, blend=False)
    # Subtle cinematic push-in 1.00 -> 1.055
    frame = resize_cover(raw, W, H, zoom=1.0 + 0.055 * ease_in_out_cubic(t), pan_x=0.05 * t, pan_y=-0.04 * t)
    frame = apply_vignette(frame, strength=0.92)

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    enter = ease_out_cubic(min(1.0, (t - 0.04) / 0.16)) if t > 0.04 else 0.0
    draw_lower_third(
        ov,
        tag=c["s1_tag"],
        title=c["s1_title"],
        subtitle=c["s1_sub"],
        accent=ACCENT_CYAN,
        alpha_scale=enter,
        y_offset=int(round((1.0 - enter) * 28)),
    )
    frame = composite_rgba(frame, ov)
    return add_global_chrome(frame, chapter_label=c["s1_chapter"], top_right_pill=c["s1_top_pill"], progress=g_prog, accent=ACCENT_CYAN)


def _draw_framed_scada_showcase(
    img_rgb: np.ndarray,
    *,
    tag: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    pills: list[tuple[str, tuple[int, int, int]]] | None = None,
    lt: float = 1.0,
) -> np.ndarray:
    """Clean, 100% unobstructed dark-industrial framing for full 1440x900 SCADA screenshots."""
    canvas = get_industrial_bg()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Dedicated clean frame for 1440x900 (1.60 aspect) -> 1248 x 780 centered horizontally at y=78..858!
    fw, fh = 1248, 780
    fx0 = (W - fw) // 2
    fy0 = 78
    # Very gentle breathing zoom inside the frame (1.00 -> 1.022) without cutting off edges
    fitted = resize_cover(img_rgb, fw, fh, zoom=1.0 + 0.022 * ease_in_out_cubic(lt))
    canvas[fy0 : fy0 + fh, fx0 : fx0 + fw] = fitted
    d.rounded_rectangle([fx0 - 2, fy0 - 2, fx0 + fw + 2, fy0 + fh + 2], radius=14, outline=(*accent, 185), width=3)

    # Full-width sleek engineering caption bar cleanly BELOW the screenshot (y=874..1056) — ZERO overlap!
    enter = ease_out_cubic(min(1.0, lt / 0.22))
    dy = int(round((1.0 - enter) * 18))
    bx0, by0, bw, bh = 48, 874 + dy, W - 96, 178
    d.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=16, fill=(10, 17, 32, int(238 * enter)), outline=(*accent, int(145 * enter)), width=2)
    d.rounded_rectangle([bx0, by0 + 14, bx0 + 6, by0 + bh - 14], radius=3, fill=(*accent, int(255 * enter)))

    f_tag = FONTS.get("mono_bold", 16)
    f_title = FONTS.get("black", 34)
    f_sub = FONTS.get("semibold", 20)
    f_pill = FONTS.get("semibold", 17)

    d.ellipse([bx0 + 24, by0 + 22, bx0 + 34, by0 + 32], fill=(*accent, int(255 * enter)))
    d.text((bx0 + 44, by0 + 17), tag, font=f_tag, fill=(*accent, int(255 * enter)))
    d.text((bx0 + 24, by0 + 46), title, font=f_title, fill=(*TEXT_PRIMARY, int(255 * enter)))
    d.text((bx0 + 24, by0 + 92), subtitle, font=f_sub, fill=(*TEXT_SECONDARY, int(255 * enter)))

    if pills:
        px = bx0 + 24
        py = by0 + 128
        for txt, col in pills:
            box = draw_pill(d, px, py, txt, font=f_pill, accent=col, bg=(15, 24, 44, int(240 * enter)), pad_x=14, pad_y=6)
            px = box[2] + 10

    return composite_rgba(canvas, ov)


def render_seg2_modular_and_services(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    split = 0.54  # First 54%: Uncropped Side-by-Side 4-View Blender CAD; Last 46%: Framed 1-Click Services UI

    def _cad_frame(lt: float) -> np.ndarray:
        canvas = get_industrial_bg()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        d.text((48, 82), c["s2a_header"], font=FONTS.get("bold", 26), fill=(*TEXT_PRIMARY, 255))

        # Side-by-side UNCROPPED 4-view studio renders (each 900 x 708 -> exact 5:4 fit!)
        px0, py0, gap = 48, 130, 24
        pw = (W - 2 * px0 - gap) // 2  # 900
        ph = 712
        snow_crop = assets.cad_snow[46:, :, :]
        vac_crop = assets.cad_vac[46:, :, :]
        im_snow = resize_contain(snow_crop, pw, ph, bg=(17, 22, 34))
        im_vac = resize_contain(vac_crop, pw, ph, bg=(17, 22, 34))

        # Highlight shifts smoothly from Snow (left) -> Vacuum (right) at lt=0.50
        vac_focus = lt >= 0.48
        left_acc = ACCENT_CYAN if not vac_focus else (71, 85, 105)
        right_acc = ACCENT_VIOLET if vac_focus else (71, 85, 105)

        lx0 = px0
        rx0 = px0 + pw + gap
        canvas[py0 : py0 + ph, lx0 : lx0 + pw] = im_snow
        canvas[py0 : py0 + ph, rx0 : rx0 + pw] = im_vac

        d.rounded_rectangle([lx0, py0, lx0 + pw, py0 + ph], radius=12, outline=(*left_acc, 235 if not vac_focus else 120), width=3 if not vac_focus else 2)
        d.rounded_rectangle([rx0, py0, rx0 + pw, py0 + ph], radius=12, outline=(*right_acc, 235 if vac_focus else 120), width=3 if vac_focus else 2)

        draw_pill(d, lx0 + 16, py0 + 14, c["s2a_snow_lbl"], font=FONTS.get("mono_bold", 15), accent=ACCENT_CYAN, bg=(9, 15, 29, 235), pad_x=14, pad_y=7)
        draw_pill(d, rx0 + 16, py0 + 14, c["s2a_vac_lbl"], font=FONTS.get("mono_bold", 15), accent=ACCENT_VIOLET, bg=(9, 15, 29, 235), pad_x=14, pad_y=7)

        # Bottom 3 Module Callout Cards (y=866..1034)
        cards = [
            (c["s2a_m1_t"], c["s2a_m1_s"], (148, 163, 184)),
            (c["s2a_m2_t"], c["s2a_m2_s"], ACCENT_RED),
            (c["s2a_m3_t"], c["s2a_m3_s"], ACCENT_VIOLET),
        ]
        c_gap = 20
        cw = (W - 96 - 2 * c_gap) // 3
        cy0, ch = 866, 166
        for i, (ct, cs, col) in enumerate(cards):
            cx0 = px0 + i * (cw + c_gap)
            stagger = ease_out_cubic(min(1.0, max(0.0, (lt - 0.05 * i) / 0.22)))
            dy = int(round((1.0 - stagger) * 18))
            d.rounded_rectangle(
                [cx0, cy0 + dy, cx0 + cw, cy0 + ch + dy],
                radius=14,
                fill=(12, 20, 38, int(238 * stagger)),
                outline=(*col, int(175 * stagger)),
                width=2,
            )
            d.rounded_rectangle([cx0 + 16, cy0 + 22 + dy, cx0 + 24, cy0 + ch - 22 + dy], radius=4, fill=(*col, int(255 * stagger)))
            d.text((cx0 + 40, cy0 + 28 + dy), ct, font=FONTS.get("bold", 26), fill=(*TEXT_PRIMARY, int(255 * stagger)))
            d.text((cx0 + 40, cy0 + 74 + dy), cs, font=FONTS.get("regular", 20), fill=(*TEXT_SECONDARY, int(255 * stagger)))

        return composite_rgba(canvas, ov)

    def _services_frame(lt: float) -> np.ndarray:
        return _draw_framed_scada_showcase(
            assets.ui_services,
            tag=c["s2b_tag"],
            title=c["s2b_title"],
            subtitle=c["s2b_sub"],
            accent=ACCENT_EMERALD,
            lt=lt,
        )

    xf_half = 0.045
    if t < split - xf_half:
        out = _cad_frame(t / split)
    elif t > split + xf_half:
        out = _services_frame((t - split) / (1.0 - split))
    else:
        a = ease_in_out_cubic((t - (split - xf_half)) / (2.0 * xf_half))
        out = cv2.addWeighted(_cad_frame(1.0), 1.0 - a, _services_frame(0.0), a, 0.0)

    return add_global_chrome(out, chapter_label=c["s2_chapter"], top_right_pill=c["brand_badge"], progress=g_prog, accent=ACCENT_VIOLET)


def render_seg3_split_e1(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    canvas = get_industrial_bg()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top header banner (below global chapter pills)
    d.text((36, 78), c["s3_header"], font=FONTS.get("bold", 25), fill=(*TEXT_PRIMARY, 255))

    # Layout geometry (exact 16:9 panels, zero distortion!)
    # Left 3D panel: x=36..1188 (w=1152), y=126..774 (h=648, exact 16:9!) + header strip 36px
    lx, ly, lw, lh = 36, 162, 1152, 648
    img_3d = cv2.resize(assets.e1_3d.sample(t, blend=False), (lw, lh), interpolation=cv2.INTER_LANCZOS4)
    canvas[ly : ly + lh, lx : lx + lw] = img_3d
    # Header bar for Left 3D panel
    d.rounded_rectangle([lx, ly - 38, lx + lw, ly + lh], radius=12, outline=(*ACCENT_CYAN, 175), width=2)
    d.rectangle([lx + 2, ly - 36, lx + lw - 2, ly], fill=(12, 22, 40, 240))
    d.ellipse([lx + 14, ly - 24, lx + 24, ly - 14], fill=(*ACCENT_EMERALD, 255))
    d.text((lx + 34, ly - 29), c["s3_left_hdr"], font=FONTS.get("mono_bold", 16), fill=(*TEXT_PRIMARY, 255))

    # Bottom-Left 4-tile live engineering KPI strip (y=830..1034, w=1152)
    kpi_y, kpi_h, gap = 832, 200, 16
    kw = (lw - 3 * gap) // 4
    kpi_accents = [ACCENT_CYAN, ACCENT_VIOLET, ACCENT_AMBER, ACCENT_EMERALD]
    for i, (klbl, kval) in enumerate(c["s3_kpi"]):
        kx = lx + i * (kw + gap)
        col = kpi_accents[i % len(kpi_accents)]
        d.rounded_rectangle([kx, kpi_y, kx + kw, kpi_y + kpi_h], radius=14, fill=(11, 19, 36, 232), outline=(*col, 130), width=2)
        d.rounded_rectangle([kx + 18, kpi_y + 18, kx + 64, kpi_y + 24], radius=3, fill=(*col, 255))
        d.text((kx + 18, kpi_y + 42), klbl, font=FONTS.get("mono_bold", 15), fill=(*TEXT_MUTED, 255))
        # Wrap kval neatly onto 2 lines if needed
        f_kv = FONTS.get("bold", 21)
        words = kval.split(" ")
        lines: list[str] = []
        cur = ""
        for wd in words:
            cand = (cur + " " + wd).strip()
            if _text_size(d, cand, f_kv)[0] <= kw - 34:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = wd
        if cur:
            lines.append(cur)
        for li, ln in enumerate(lines[:3]):
            d.text((kx + 18, kpi_y + 76 + li * 30), ln, font=f_kv, fill=(*TEXT_PRIMARY, 255))

    # Right Column (x=1208..1884, w=676)
    rx, rw = 1208, 676

    # Top-Right: Live Synchronized SCADA Overview (3 modules + KPI + 60 FPS Map!) (y=162..562, h=400)
    rty, rth = 162, 400
    ui_raw = assets.e1_ui.sample(t, blend=False)
    # Crop main dashboard body (x=222..1426, y=132..896) so sidebar isn't duplicated and map + KPIs fill cleanly
    ui_crop = ui_raw[132:896, 222:1426]
    ui_fit = resize_cover(ui_crop, rw, rth, zoom=1.0)
    canvas[rty : rty + rth, rx : rx + rw] = ui_fit
    d.rounded_rectangle([rx, rty - 38, rx + rw, rty + rth], radius=12, outline=(*ACCENT_EMERALD, 175), width=2)
    d.rectangle([rx + 2, rty - 36, rx + rw - 2, rty], fill=(12, 22, 40, 240))
    d.ellipse([rx + 14, rty - 24, rx + 24, rty - 14], fill=(*ACCENT_EMERALD, 255))
    d.text((rx + 34, rty - 29), c["s3_rt_hdr"], font=FONTS.get("mono_bold", 14), fill=(*TEXT_PRIMARY, 255))

    # Bottom-Right: Live Synchronized Front RTX Camera + Pixel-Only CV (y=624..1004, h=380, exact 16:9!)
    rby, rbh = 626, 380
    cv_raw = assets.e1_cv.sample(t, blend=False)
    cv_fit = cv2.resize(cv_raw, (rw, rbh), interpolation=cv2.INTER_LANCZOS4)
    canvas[rby : rby + rbh, rx : rx + rw] = cv_fit
    d.rounded_rectangle([rx, rby - 38, rx + rw, rby + rbh], radius=12, outline=(*ACCENT_VIOLET, 185), width=2)
    d.rectangle([rx + 2, rby - 36, rx + rw - 2, rby], fill=(12, 22, 40, 240))
    d.ellipse([rx + 14, rby - 24, rx + 24, rby - 14], fill=(*ACCENT_VIOLET, 255))
    d.text((rx + 34, rby - 29), c["s3_rb_hdr"], font=FONTS.get("mono_bold", 13), fill=(*TEXT_PRIMARY, 255))

    out = composite_rgba(canvas, ov)
    return add_global_chrome(out, chapter_label=c["s3_chapter"], top_right_pill=c["brand_badge"], progress=g_prog, accent=ACCENT_CYAN)


def render_seg4_crowd_and_deep(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    split = 0.50

    def _crowd_frame(lt: float) -> np.ndarray:
        raw = assets.crowd.sample(lt, blend=False)
        frame = resize_cover(raw, W, H, zoom=1.02 + 0.04 * ease_in_out_cubic(lt), pan_x=-0.03 * lt)
        frame = apply_vignette(frame, strength=0.92)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        enter = ease_out_cubic(min(1.0, lt / 0.18))
        draw_lower_third(
            ov,
            tag=c["s4a_tag"],
            title=c["s4a_title"],
            subtitle=c["s4a_sub"],
            accent=ACCENT_AMBER,
            pills=c["s4a_pills"],
            alpha_scale=enter,
            y_offset=int(round((1.0 - enter) * 24)),
        )
        return composite_rgba(frame, ov)

    def _deep_frame(lt: float) -> np.ndarray:
        # First 48%: live 0.50m drift bite + turbo ejecta; next 24%: live 0.95m wall curving detour; last 28%: full A* bypass reveal!
        if lt < 0.45:
            raw = assets.deep_bite.sample(lt / 0.45, blend=False)
            frame = resize_cover(raw, W, H, zoom=1.02 + 0.03 * (lt / 0.45))
        elif lt < 0.52:
            a = ease_in_out_cubic((lt - 0.45) / 0.07)
            f0 = resize_cover(assets.deep_bite.sample(1.0, blend=False), W, H, zoom=1.05)
            f1 = resize_cover(assets.deep_detour.sample(0.0, blend=False), W, H, zoom=1.02)
            frame = cv2.addWeighted(f0, 1.0 - a, f1, a, 0.0)
        elif lt < 0.72:
            raw = assets.deep_detour.sample((lt - 0.52) / 0.20, blend=False)
            frame = resize_cover(raw, W, H, zoom=1.02 + 0.02 * ((lt - 0.52) / 0.20))
        elif lt < 0.78:
            a = ease_in_out_cubic((lt - 0.72) / 0.06)
            f0 = resize_cover(assets.deep_detour.sample(1.0, blend=False), W, H, zoom=1.04)
            f1 = resize_cover(assets.deep_wall_still, W, H, zoom=1.04)
            frame = cv2.addWeighted(f0, 1.0 - a, f1, a, 0.0)
        else:
            st = (lt - 0.78) / 0.22
            frame = resize_cover(assets.deep_wall_still, W, H, zoom=1.04 - 0.03 * ease_out_cubic(st))
        frame = apply_vignette(frame, strength=0.92)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        enter = ease_out_cubic(min(1.0, lt / 0.18))
        draw_lower_third(
            ov,
            tag=c["s4b_tag"],
            title=c["s4b_title"],
            subtitle=c["s4b_sub"],
            accent=ACCENT_CYAN,
            pills=c["s4b_pills"],
            alpha_scale=enter,
            y_offset=int(round((1.0 - enter) * 24)),
        )
        return composite_rgba(frame, ov)

    xf_half = 0.038
    if t < split - xf_half:
        out = _crowd_frame(t / split)
        pill = c["s4a_top_pill"]
        acc = ACCENT_AMBER
    elif t > split + xf_half:
        out = _deep_frame((t - split) / (1.0 - split))
        pill = c["s4b_top_pill"]
        acc = ACCENT_CYAN
    else:
        a = ease_in_out_cubic((t - (split - xf_half)) / (2.0 * xf_half))
        out = cv2.addWeighted(_crowd_frame(1.0), 1.0 - a, _deep_frame(0.0), a, 0.0)
        pill = c["s4b_top_pill"] if a > 0.5 else c["s4a_top_pill"]
        acc = ACCENT_CYAN if a > 0.5 else ACCENT_AMBER

    return add_global_chrome(out, chapter_label=c["s4_chapter"], top_right_pill=pill, progress=g_prog, accent=acc)


def render_seg5_four_cams_and_active_op(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    split = 0.50

    def _quad_frame(lt: float) -> np.ndarray:
        canvas = get_industrial_bg()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        d.text((36, 78), c["s5a_header"], font=FONTS.get("bold", 25), fill=(*TEXT_PRIMARY, 255))

        # 2x2 grid of live moving RTX cameras (each 912 x 442)
        seqs = [assets.cam_front, assets.cam_left, assets.cam_right, assets.cam_floor]
        margin_x, top_y, gap = 36, 126, 20
        cw = (W - 2 * margin_x - gap) // 2  # 914
        ch = (H - top_y - 36 - gap) // 2    # 449
        for idx, seq in enumerate(seqs):
            col_i, row_i = idx % 2, idx // 2
            x0 = margin_x + col_i * (cw + gap)
            y0 = top_y + row_i * (ch + gap)
            lbl, acc = c["s5a_cams"][idx]
            img = resize_cover(seq.sample(lt, blend=False), cw, ch)
            canvas[y0 : y0 + ch, x0 : x0 + cw] = img
            d.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=10, outline=(*acc, 200), width=3)
            draw_pill(d, x0 + 16, y0 + 14, lbl, font=FONTS.get("mono_bold", 16), accent=acc, bg=(9, 15, 29, 224), pad_x=14, pad_y=7)

        return composite_rgba(canvas, ov)

    def _active_op_frame(lt: float) -> np.ndarray:
        return _draw_framed_scada_showcase(
            assets.ui_active_op,
            tag=c["s5b_tag"],
            title=c["s5b_title"],
            subtitle=c["s5b_sub"],
            accent=ACCENT_EMERALD,
            pills=c["s5b_pills"],
            lt=lt,
        )

    xf_half = 0.04
    if t < split - xf_half:
        out = _quad_frame(t / split)
    elif t > split + xf_half:
        out = _active_op_frame((t - split) / (1.0 - split))
    else:
        a = ease_in_out_cubic((t - (split - xf_half)) / (2.0 * xf_half))
        out = cv2.addWeighted(_quad_frame(1.0), 1.0 - a, _active_op_frame(0.0), a, 0.0)

    return add_global_chrome(out, chapter_label=c["s5_chapter"], top_right_pill=c["brand_badge"], progress=g_prog, accent=ACCENT_EMERALD)


def render_seg6_campus_vacuum(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    raw = assets.campus.sample(t, blend=False)
    frame = resize_cover(raw, W, H, zoom=1.01 + 0.045 * ease_in_out_cubic(t), pan_x=0.05 * t, pan_y=-0.02 * t)
    frame = apply_vignette(frame, strength=0.90)

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    enter = ease_out_cubic(min(1.0, t / 0.16))
    draw_lower_third(
        ov,
        tag=c["s6_tag"],
        title=c["s6_title"],
        subtitle=c["s6_sub"],
        accent=ACCENT_VIOLET,
        pills=c["s6_pills"],
        alpha_scale=enter,
        y_offset=int(round((1.0 - enter) * 24)),
    )
    out = composite_rgba(frame, ov)
    return add_global_chrome(out, chapter_label=c["s6_chapter"], top_right_pill=c["s6_top_pill"], progress=g_prog, accent=ACCENT_VIOLET)


def render_seg7_end_card(assets: ShowcaseAssets, c: dict[str, Any], f_idx: int, total: int, g_prog: float) -> np.ndarray:
    t = f_idx / max(1, total - 1)
    canvas = get_industrial_bg()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    head_a = ease_out_cubic(min(1.0, t / 0.18))
    # Centered hero badge
    f_badge = FONTS.get("mono_bold", 19)
    bw, bh = _text_size(d, c["s7_badge"], f_badge)
    bx = (W - (bw + 56)) // 2
    by = 104
    draw_pill(d, bx, by, c["s7_badge"], font=f_badge, accent=ACCENT_CYAN, bg=(12, 22, 42, int(230 * head_a)), pad_x=20, pad_y=9)

    # Big Title
    f_title = FONTS.get("black", 76)
    tw, th = _text_size(d, c["s7_title"], f_title)
    d.text(((W - tw) // 2, 166), c["s7_title"], font=f_title, fill=(*TEXT_PRIMARY, int(255 * head_a)))

    # Subtitle
    f_sub = FONTS.get("semibold", 28)
    sw, sh = _text_size(d, c["s7_sub"], f_sub)
    d.text(((W - sw) // 2, 266), c["s7_sub"], font=f_sub, fill=(*TEXT_SECONDARY, int(255 * head_a)))

    # 2 rows x 3 cols engineering summary cards
    cards = c["s7_cards"]
    margin_x, start_y, gx, gy = 110, 356, 28, 26
    cw = (W - 2 * margin_x - 2 * gx) // 3
    ch = 210
    for idx, (ct, cs, acc) in enumerate(cards):
        col_i, row_i = idx % 3, idx // 3
        x0 = margin_x + col_i * (cw + gx)
        y0 = start_y + row_i * (ch + gy)
        st = ease_out_cubic(min(1.0, max(0.0, (t - 0.08 - 0.05 * idx) / 0.20)))
        dy = int(round((1.0 - st) * 26))
        if st <= 0.01:
            continue
        d.rounded_rectangle(
            [x0, y0 + dy, x0 + cw, y0 + ch + dy],
            radius=18,
            fill=(11, 19, 36, int(235 * st)),
            outline=(*acc, int(175 * st)),
            width=2,
        )
        # Top accent stripe
        d.rounded_rectangle([x0 + 26, y0 + 24 + dy, x0 + 96, y0 + 30 + dy], radius=3, fill=(*acc, int(255 * st)))
        d.text((x0 + 26, y0 + 52 + dy), ct, font=FONTS.get("bold", 29), fill=(*TEXT_PRIMARY, int(255 * st)))
        # Wrap subtitle cleanly onto 2 lines if needed
        f_cs = FONTS.get("regular", 21)
        words = cs.split(" ")
        lines: list[str] = []
        cur = ""
        for wd in words:
            cand = (cur + " " + wd).strip()
            if _text_size(d, cand, f_cs)[0] <= cw - 52:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = wd
        if cur:
            lines.append(cur)
        for li, ln in enumerate(lines[:2]):
            d.text((x0 + 26, y0 + 104 + li * 32 + dy), ln, font=f_cs, fill=(*TEXT_SECONDARY, int(255 * st)))

    # Crisp GitHub CTA Footer Pill
    foot_a = ease_out_cubic(min(1.0, max(0.0, (t - 0.35) / 0.22)))
    if foot_a > 0.01:
        f_foot = FONTS.get("mono_bold", 24)
        fw, fh = _text_size(d, c["s7_footer"], f_foot)
        fx = (W - (fw + 72)) // 2
        fy = 868
        draw_pill(
            d,
            fx,
            fy,
            c["s7_footer"],
            font=f_foot,
            accent=ACCENT_EMERALD,
            bg=(12, 26, 44, int(242 * foot_a)),
            pad_x=26,
            pad_y=14,
        )

    out = composite_rgba(canvas, ov)
    return add_global_chrome(out, chapter_label=c["s7_chapter"], top_right_pill=c["brand_badge"], progress=g_prog, accent=ACCENT_EMERALD)


# ---------------------------------------------------------------------------
# Streaming H.264 ffmpeg encoder (ZERO mp4v!)
# ---------------------------------------------------------------------------
def build_video(lang: str, assets: ShowcaseAssets, out_mp4: Path, *, crf: int = 20) -> dict[str, Any]:
    c = COPY[lang]
    segments: list[tuple[str, float, Callable[..., np.ndarray]]] = [
        ("01_hook", 6.0, render_seg1_hook),
        ("02_modular_services", 7.2, render_seg2_modular_and_services),
        ("03_split_e1", 12.0, render_seg3_split_e1),
        ("04_crowd_deep", 11.2, render_seg4_crowd_and_deep),
        ("05_fourcam_activeop", 8.4, render_seg5_four_cams_and_active_op),
        ("06_campus_vacuum", 8.0, render_seg6_campus_vacuum),
        ("07_end_card", 6.0, render_seg7_end_card),
    ]

    seg_counts = [int(round(dur * FPS)) for _, dur, _ in segments]
    total_frames = sum(seg_counts) - XFADE_FRAMES * (len(segments) - 1)
    total_sec = total_frames / FPS
    print(f"\n[video:{lang}] Rendering {total_frames} frames ({total_sec:.2f} s @ {FPS} FPS, {W}x{H}) -> {out_mp4}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Pre-render only the tail XFADE_FRAMES of previous segment for seamless crossfade without huge RAM!
    prev_tail: list[np.ndarray] = []
    global_idx = 0

    try:
        for s_i, (s_name, _dur, fn) in enumerate(segments):
            n_f = seg_counts[s_i]
            print(f"  -> Segment {s_i + 1}/7 ({s_name}): {n_f} frames")
            is_last = s_i == len(segments) - 1
            new_tail: list[np.ndarray] = []
            for f_i in range(n_f):
                # Compute global progress
                eff_g = global_idx if not prev_tail else (global_idx)
                g_prog = min(1.0, max(0.0, eff_g / max(1, total_frames - 1)))
                frame = fn(assets, c, f_i, n_f, g_prog)

                if prev_tail and f_i < XFADE_FRAMES:
                    a = ease_in_out_cubic((f_i + 1) / (XFADE_FRAMES + 1))
                    blended = cv2.addWeighted(prev_tail[f_i], 1.0 - a, frame, a, 0.0)
                    proc.stdin.write(blended.tobytes())
                    global_idx += 1
                elif not is_last and f_i >= (n_f - XFADE_FRAMES):
                    new_tail.append(frame)
                else:
                    proc.stdin.write(frame.tobytes())
                    global_idx += 1
            prev_tail = new_tail

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr[-800:]}")
    finally:
        if proc.poll() is None:
            proc.kill()

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[video:{lang}] DONE: {out_mp4} ({size_mb:.2f} MB, {global_idx} frames = {global_idx / FPS:.2f} s)")
    return {"path": str(out_mp4), "size_mb": round(size_mb, 2), "frames": global_idx, "duration_s": round(global_idx / FPS, 2)}


def build_compact_720p_preview(src_mp4: Path, dst_mp4: Path, *, crf: int = 23) -> dict[str, Any]:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_mp4),
        "-vf",
        "scale=1280:720:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"720p encode failed: {res.stderr[-600:]}")
    size_mb = dst_mp4.stat().st_size / (1024 * 1024)
    print(f"[preview] Saved {dst_mp4} ({size_mb:.2f} MB)")
    return {"path": str(dst_mp4), "size_mb": round(size_mb, 2)}


def build_optimized_gif_ffmpeg(frame_paths: list[Path], out_gif: Path, *, width: int = 700, fps: int = 9, max_frames: int = 56) -> dict[str, Any]:
    """Build crisp, compact GIF using ffmpeg 2-pass palettegen/paletteuse (better quality & half the size of Pillow)."""
    if len(frame_paths) > max_frames:
        idx = np.linspace(0, len(frame_paths) - 1, max_frames).round().astype(int)
        chosen = [frame_paths[i] for i in idx]
    else:
        chosen = list(frame_paths)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    first = load_rgb(chosen[0])
    ih, iw = first.shape[:2]
    target_h = int(round(ih * (width / iw)))
    if target_h % 2 == 1:
        target_h += 1

    # Write temporary concat-free raw stream into ffmpeg -> palettegen + paletteuse via split filter!
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale={width}:{target_h}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=220:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{iw}x{ih}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        vf,
        "-loop",
        "0",
        str(out_gif),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for p in chosen:
        rgb = load_rgb(p)
        if rgb.shape[1] != iw or rgb.shape[0] != ih:
            rgb = cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_LANCZOS4)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg GIF failed: {err[-600:]}")
    size_mb = out_gif.stat().st_size / (1024 * 1024)
    print(f"[gif-ffmpeg] Saved {out_gif.name}: {len(chosen)} frames @ {fps} fps, {width}x{target_h}, {size_mb:.2f} MB")
    return {"path": str(out_gif), "frames": len(chosen), "size_mb": round(size_mb, 2)}


def extract_verification_frames(en_mp4: Path, ru_mp4: Path) -> None:
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    # 8 checkpoints across the 56s EN video (every single segment!)
    en_stamps = [
        ("en_01_hook.png", "00:00:02.5"),
        ("en_02_modular.png", "00:00:08.0"),
        ("en_03_services.png", "00:00:11.2"),
        ("en_04_split_e1.png", "00:00:19.0"),
        ("en_05_crowd.png", "00:00:27.5"),
        ("en_06_deep_snow.png", "00:00:31.8"),
        ("en_06b_deep_wall.png", "00:00:34.2"),
        ("en_07_four_cams.png", "00:00:36.5"),
        ("en_08_active_op.png", "00:00:41.5"),
        ("en_09_campus.png", "00:00:47.5"),
        ("en_10_end_card.png", "00:00:54.5"),
    ]
    for name, ts in en_stamps:
        subprocess.run(
            [ffmpeg, "-y", "-ss", ts, "-i", str(en_mp4), "-frames:v", "1", str(VERIFY_DIR / name)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # 3 RU checkpoints to verify Cyrillic typography
    ru_stamps = [
        ("ru_01_hook.png", "00:00:02.5"),
        ("ru_04_split_e1.png", "00:00:19.0"),
        ("ru_10_end_card.png", "00:00:54.5"),
    ]
    for name, ts in ru_stamps:
        subprocess.run(
            [ffmpeg, "-y", "-ss", ts, "-i", str(ru_mp4), "-frames:v", "1", str(VERIFY_DIR / name)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # 2 frames each from refreshed GIFs
    for gif_name, prefix in (
        ("cleanbot_front_cv_live.gif", "gif_front_cv"),
        ("cleanbot_campus_vacuum_3d.gif", "gif_campus"),
    ):
        im = Image.open(MEDIA_DIR / gif_name)
        n = getattr(im, "n_frames", 1)
        for tag, idx in (("a", n // 4), ("b", (3 * n) // 4)):
            im.seek(idx)
            im.convert("RGB").save(VERIFY_DIR / f"{prefix}_{tag}.png")

    print(f"[verify] Extracted verification frames to {VERIFY_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CleanBot S1 H.264 showcase videos & optimize README GIFs")
    parser.add_argument("--lang", choices=["all", "en", "ru"], default="all")
    parser.add_argument("--skip-gifs", action="store_true")
    parser.add_argument("--crf", type=int, default=20)
    args = parser.parse_args()

    assets = ShowcaseAssets()

    if not args.skip_gifs:
        cv_all = sorted((RAW_ROOT / "02_e1_front_cv").glob("frame_*.jpg"))
        cv_slice = cv_all[14:110] if len(cv_all) > 110 else cv_all[10:]
        build_optimized_gif_ffmpeg(cv_slice, MEDIA_DIR / "cleanbot_front_cv_live.gif", width=700, fps=9, max_frames=56)

        camp_all = sorted((RAW_ROOT / "06_campus").glob("frame_*.jpg"))
        camp_slice = camp_all[:106] if len(camp_all) > 106 else camp_all
        build_optimized_gif_ffmpeg(camp_slice, MEDIA_DIR / "cleanbot_campus_vacuum_3d.gif", width=700, fps=9, max_frames=54)

    en_mp4 = OUT_DIR / "cleanbot_s1_linkedin_en.mp4"
    ru_mp4 = OUT_DIR / "cleanbot_s1_client_ru.mp4"
    preview_mp4 = MEDIA_DIR / "cleanbot_s1_demo_preview.mp4"

    if args.lang in ("all", "en"):
        build_video("en", assets, en_mp4, crf=args.crf)
    if args.lang in ("all", "ru"):
        build_video("ru", assets, ru_mp4, crf=args.crf)

    # Compact 720p preview (< 12 MB) for GitHub README (matches Russian README)
    src_for_preview = ru_mp4 if ru_mp4.is_file() else en_mp4
    if src_for_preview.is_file():
        build_compact_720p_preview(src_for_preview, preview_mp4, crf=23)

    if en_mp4.is_file() and ru_mp4.is_file():
        extract_verification_frames(en_mp4, ru_mp4)


if __name__ == "__main__":
    main()
