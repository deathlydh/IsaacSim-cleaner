"""High-production commercial showcase video builder for CleanBot S1 (NVIDIA Isaac Sim 6.1).

Design philosophy (Apple Keynote / Figure AI / Rivian commercial aesthetic):
  - ZERO neon pill badges, ZERO colored status dots, ZERO rounded glowing UI cards, ZERO debug jargon.
  - Pure matte cinema obsidian (#090A0D), hairline 1px neutral framing, floating Swiss editorial typography,
    subtle filmic S-curve color grading, pixel-locked 3D studio attachment morph (Snow Blower -> Vacuum),
    and studio-mastered 48 kHz Stereo AAC score + time-synced robotics foley.

Produces:
  1. reports/showcase/cleanbot_s1_linkedin_en.mp4  (1920x1080 @ 30 FPS, H.264 + AAC 192k, EN)
  2. reports/showcase/cleanbot_s1_client_ru.mp4    (1920x1080 @ 30 FPS, H.264 + AAC 192k, RU)
  3. docs/media/cleanbot_s1_demo_preview.mp4       (1280x720  @ 30 FPS, H.264 + AAC 128k, < 10 MB)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "reports" / "showcase" / "_raw"
OUT_DIR = ROOT / "reports" / "showcase"
QA_DIR = ROOT / "reports" / "live_isaac_qa"
PREVIEW_DIR = ROOT / "reports" / "scene_preview"
MEDIA_DIR = ROOT / "docs" / "media"
VERIFY_DIR = OUT_DIR / "_verify"
AUDIO_WAV = RAW_ROOT / "showcase_audio.wav"

W, H = 1920, 1080
FPS = 30
XFADE = 10  # 0.33s crisp cinema transition

# Matte Cinema Editorial Palette (zero neon slop)
BG_OBSIDIAN = (9, 10, 13)
TEXT_WHITE = (252, 252, 254)
TEXT_SOFT = (218, 222, 230)
TEXT_MUTED = (146, 152, 165)
HAIRLINE = (255, 255, 255, 34)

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
                "bold": ("segoeuib.ttf", "arialbd.ttf"),
                "semibold": ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"),
                "regular": ("segoeui.ttf", "arial.ttf"),
                "light": ("segoeuil.ttf", "segoeui.ttf", "arial.ttf"),
            }
            self._cache[key] = _load_font(mapping.get(weight, ("segoeui.ttf",)), size)
        return self._cache[key]


FONTS = Fonts()


# ---------------------------------------------------------------------------
# Easing, Cinema Color Grade, and Image Helpers
# ---------------------------------------------------------------------------
def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def text_envelope(t: float, fade_in: float = 0.14, fade_out: float = 0.14) -> float:
    """Smooth fade-in and clean fade-out BEFORE cuts so titles never collide across transitions."""
    a_in = ease_out_cubic(min(1.0, t / max(1e-4, fade_in)))
    a_out = ease_out_cubic(min(1.0, (1.0 - t) / max(1e-4, fade_out)))
    return min(a_in, a_out)


_S_CURVE_LUT: np.ndarray | None = None


def cinema_grade(rgb: np.ndarray, *, sharpen: float = 0.18) -> np.ndarray:
    """Subtle filmic S-curve contrast & clean micro-sharpening so RTX renders pop like commercial film."""
    global _S_CURVE_LUT
    if _S_CURVE_LUT is None:
        x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        # Gentle film S-curve preserving snow highlights while deepening wet cobblestone blacks
        s = x - 0.042 * np.sin(2.0 * np.pi * x)
        s = np.clip(s * 1.02 - 0.008, 0.0, 1.0)
        _S_CURVE_LUT = np.round(s * 255.0).astype(np.uint8)
    graded = cv2.LUT(rgb, _S_CURVE_LUT)
    if sharpen > 0.01:
        blur = cv2.GaussianBlur(graded, (0, 0), 1.15)
        graded = cv2.addWeighted(graded, 1.0 + sharpen, blur, -sharpen, 0.0)
    return graded


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_cover(img: np.ndarray, target_w: int, target_h: int, zoom: float = 1.0, pan_x: float = 0.0, pan_y: float = 0.0) -> np.ndarray:
    ih, iw = img.shape[:2]
    scale = max(target_w / iw, target_h / ih) * max(1.0, zoom)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    max_ox = max(0, nw - target_w)
    max_oy = max(0, nh - target_h)
    ox = int(round(max_ox * (0.5 + 0.5 * max(-1.0, min(1.0, pan_x)))))
    oy = int(round(max_oy * (0.5 + 0.5 * max(-1.0, min(1.0, pan_y)))))
    return resized[oy : oy + target_h, ox : ox + target_w].copy()


class FrameSequence:
    def __init__(self, paths: list[Path], *, grade: bool = True) -> None:
        if not paths:
            raise ValueError("Empty FrameSequence")
        self.paths = paths
        self.grade = grade
        self._cache: dict[int, np.ndarray] = {}

    def sample(self, norm_t: float) -> np.ndarray:
        t = max(0.0, min(1.0, norm_t))
        idx = int(round(t * (len(self.paths) - 1)))
        idx = max(0, min(len(self.paths) - 1, idx))
        if idx not in self._cache:
            if len(self._cache) > 56:
                self._cache.pop(next(iter(self._cache)))
            im = load_rgb(self.paths[idx])
            if self.grade:
                im = cinema_grade(im, sharpen=0.18)
            self._cache[idx] = im
        return self._cache[idx]


# ---------------------------------------------------------------------------
# Pure Editorial Cinema Typography & Matte Framing (ZERO pills / dots / neon)
# ---------------------------------------------------------------------------
_FEATHER_GRAD: np.ndarray | None = None
_MATTE_BG: np.ndarray | None = None


def get_matte_bg() -> np.ndarray:
    """Clean, rich matte cinema obsidian with an ultra-subtle neutral center vignette (zero grid, zero neon)."""
    global _MATTE_BG
    if _MATTE_BG is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = ((xx - W * 0.5) / (W * 0.65)) ** 2 + ((yy - H * 0.45) / (H * 0.65)) ** 2
        glow = np.exp(-d * 1.45) * 14.0
        base = np.full((H, W, 3), BG_OBSIDIAN, dtype=np.float32) + glow[:, :, None]
        _MATTE_BG = np.clip(base, 0, 255).astype(np.uint8)
    return _MATTE_BG.copy()


def apply_cinema_feather(rgb: np.ndarray, *, bottom_strength: float = 0.78, top_strength: float = 0.32) -> np.ndarray:
    """Feathered cinema matte gradient behind floating white typography (no box edges)."""
    global _FEATHER_GRAD
    if _FEATHER_GRAD is None:
        _FEATHER_GRAD = np.linspace(0.0, 1.0, 310, dtype=np.float32) ** 1.55
    alpha = np.zeros((H, W), dtype=np.float32)
    alpha[H - 310 :, :] = _FEATHER_GRAD[:, None] * bottom_strength
    if top_strength > 0.01:
        top_r = (np.linspace(1.0, 0.0, 120, dtype=np.float32) ** 1.4) * top_strength
        alpha[:120, :] = np.maximum(alpha[:120, :], top_r[:, None])
    out = rgb.astype(np.float32) * (1.0 - alpha[:, :, None]) + np.array([7.0, 8.0, 11.0], dtype=np.float32) * alpha[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def draw_shadow_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    alpha: float = 1.0,
    shadow: bool = True,
) -> None:
    a = int(round(max(0.0, min(1.0, alpha)) * 255))
    if a <= 2:
        return
    if shadow:
        sa = int(round(a * 0.48))
        draw.text((pos[0], pos[1] + 2), text, font=font, fill=(0, 0, 0, sa))
    draw.text(pos, text, font=font, fill=(*color, a))


def draw_floating_caption(
    ov: Image.Image,
    *,
    title: str,
    subtitle: str,
    alpha: float,
    x: int = 84,
    y_bottom: int = 1008,
    y_shift: int = 0,
    title_size: int = 54,
    sub_size: int = 25,
    shadow: bool = True,
) -> None:
    """Clean Apple/Figure-style floating typography with ZERO box, ZERO borders, ZERO dots."""
    if alpha <= 0.01:
        return
    d = ImageDraw.Draw(ov)
    f_t = FONTS.get("semibold", title_size)
    f_s = FONTS.get("regular", sub_size)
    _, th = _text_size(d, title, f_t)
    _, sh = _text_size(d, subtitle, f_s) if subtitle else (0, 0)
    total_h = th + (14 + sh if subtitle else 0)
    y0 = y_bottom - total_h + y_shift

    draw_shadow_text(d, (x, y0), title, f_t, TEXT_WHITE, alpha=alpha, shadow=shadow)
    if subtitle:
        draw_shadow_text(d, (x, y0 + th + 14), subtitle, f_s, TEXT_SOFT, alpha=alpha * 0.90, shadow=shadow)


def composite_rgba(rgb: np.ndarray, overlay: Image.Image) -> np.ndarray:
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.uint8)


def add_minimal_chrome(
    rgb: np.ndarray,
    *,
    chapter_num: str,
    chapter_name: str,
    progress: float,
    brand_right: bool = True,
) -> np.ndarray:
    """Ultra-minimal Swiss editorial corner index + subtle 2px white progress hairline (ZERO ovals, ZERO dots)."""
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f_num = FONTS.get("semibold", 16)
    f_lbl = FONTS.get("regular", 15)

    x0, y0 = 64, 40
    draw_shadow_text(d, (x0, y0), chapter_num, f_num, TEXT_WHITE, alpha=0.82, shadow=True)
    nw, nh = _text_size(d, chapter_num, f_num)
    # Minimal hairline dash
    ly = y0 + nh // 2 + 2
    d.line([(x0 + nw + 12, ly), (x0 + nw + 30, ly)], fill=(255, 255, 255, 110), width=1)
    draw_shadow_text(d, (x0 + nw + 42, y0 + 1), chapter_name.upper(), f_lbl, TEXT_SOFT, alpha=0.72, shadow=True)

    if brand_right:
        b_txt = "CLEANBOT S1"
        bw, _ = _text_size(d, b_txt, f_num)
        draw_shadow_text(d, (W - 64 - bw, y0), b_txt, f_num, TEXT_WHITE, alpha=0.68, shadow=True)

    # Subtle 2px white cinema timeline progress hairline at very bottom
    d.rectangle([0, H - 2, W, H], fill=(255, 255, 255, 24))
    pw = int(round(W * max(0.0, min(1.0, progress))))
    if pw > 0:
        d.rectangle([0, H - 2, pw, H], fill=(255, 255, 255, 155))
    return composite_rgba(rgb, ov)


def paste_floating_screen(canvas: np.ndarray, img_rgb: np.ndarray, x0: int, y0: int, fw: int, fh: int, zoom: float = 1.0) -> Image.Image:
    """Place a crisp UI/3D screen onto matte obsidian with soft ambient shadow + 1px neutral hairline."""
    fitted = resize_cover(img_rgb, fw, fh, zoom=zoom)
    # Soft dark drop shadow behind screen
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(ov)
    sd.rounded_rectangle([x0 - 8, y0 + 10, x0 + fw + 8, y0 + fh + 22], radius=16, fill=(0, 0, 0, 145))
    ov = ov.filter(ImageFilter.GaussianBlur(radius=18))

    # Composite shadow first onto canvas
    base = composite_rgba(canvas, ov).copy()
    base[y0 : y0 + fh, x0 : x0 + fw] = fitted
    canvas[:] = base

    border_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border_ov)
    bd.rectangle([x0, y0, x0 + fw - 1, y0 + fh - 1], outline=(255, 255, 255, 42), width=1)
    return border_ov


# ---------------------------------------------------------------------------
# Human, Product-Focused Copy (ZERO technical jargon!)
# ---------------------------------------------------------------------------
COPY: dict[str, dict[str, Any]] = {
    "en": {
        "c1": ("01", "Autonomous Winter Robotics"),
        "s1_t": "CleanBot S1",
        "s1_s": "Autonomous snow-clearing and campus cleaning robot",
        "c2": ("02", "Modular Platform"),
        "s2a_t": "One platform. Every season.",
        "s2a_snow": "Winter  —  Snow blower attachment",
        "s2a_vac": "All season  —  Indoor dry vacuum",
        "c2b": ("02", "Instant Launch"),
        "s2b_t": "One-click launch",
        "s2b_s": "Operator console, 3D digital twin, and autonomous navigation ready out of the box",
        "c3": ("03", "Autonomous Clearing"),
        "s3_t": "Complete, zero-gap clearing",
        "s3_s": "Plans its own route, detects snow with onboard vision, and clears down to pavement",
        "s3_l": "3D SIMULATION",
        "s3_rt": "LIVE OPERATOR MAP",
        "s3_rb": "ONBOARD CAMERA",
        "c4a": ("04", "Pedestrian Safety"),
        "s4a_t": "Safe around people",
        "s4a_s": "Slows down, redirects snow discharge away, and yields to crossing pedestrians",
        "c4b": ("04", "Deep Snow"),
        "s4b_t": "Built for deep drifts",
        "s4b_s": "Works through heavy snow step by step and routes smoothly around deep walls",
        "c5a": ("05", "360° Vision"),
        "s5a_t": "360° onboard vision",
        "s5a_s": "Four live cameras monitor every angle around the robot in real time",
        "s5a_cams": ["FRONT", "LEFT", "RIGHT", "FLOOR"],
        "c5b": ("05", "Safety & Control"),
        "s5b_t": "Always under control",
        "s5b_s": "Instant fail-safe stop, traction monitoring, and automatic recording of every shift",
        "c6": ("06", "Indoor Campus"),
        "s6_t": "Seamless indoor cleaning",
        "s6_s": "Swappable vacuum module collects debris while avoiding wet floors and obstacles",
        "c7": ("07", "CleanBot S1"),
        "s7_t": "CleanBot S1",
        "s7_sub": "Autonomous cleaning, all year round",
        "s7_stack": "NVIDIA Isaac Sim 6.1    ·    Autonomous ROS 2 Navigation    ·    360° Onboard Vision",
        "s7_url": "github.com/deathlydh/IsaacSim-cleaner",
    },
    "ru": {
        "c1": ("01", "Автономная снегоуборка"),
        "s1_t": "CleanBot S1",
        "s1_s": "Автономный робот для уборки снега и территории кампуса",
        "c2": ("02", "Модульная платформа"),
        "s2a_t": "Одна платформа — круглый год",
        "s2a_snow": "Зима  —  снегоотвал со шнеком",
        "s2a_vac": "Круглый год  —  пылесос для помещений",
        "c2b": ("02", "Быстрый старт"),
        "s2b_t": "Запуск в один клик",
        "s2b_s": "Пульт оператора, 3D-сцена и автономная навигация без сложной настройки",
        "c3": ("03", "Автономная уборка"),
        "s3_t": "Чистая уборка без пропусков",
        "s3_s": "Робот сам строит маршрут, видит снег бортовой камерой и расчищает площадь до брусчатки",
        "s3_l": "3D-СИМУЛЯЦИЯ",
        "s3_rt": "КАРТА ОПЕРАТОРА",
        "s3_rb": "БОРТОВАЯ КАМЕРА",
        "c4a": ("04", "Безопасность"),
        "s4a_t": "Безопасен рядом с людьми",
        "s4a_s": "Замедляется, отворачивает выброс снега в сторону и уступает дорогу прохожим",
        "c4b": ("04", "Глубокий снег"),
        "s4b_t": "Справляется с глубокими сугробами",
        "s4b_s": "Разбирает плотные наносы по частям и сам объезжает непроходимые завалы",
        "c5a": ("05", "Обзор 360°"),
        "s5a_t": "Круговой обзор 360°",
        "s5a_s": "Четыре живые бортовые камеры контролируют пространство вокруг робота в реальном времени",
        "s5a_cams": ["ФРОНТ", "СЛЕВА", "СПРАВА", "ПОЛ"],
        "c5b": ("05", "Контроль и защита"),
        "s5b_t": "Полный контроль и защита",
        "s5b_s": "Мгновенная остановка при потере связи, контроль сцепления и запись каждой смены",
        "c6": ("06", "Внутри помещений"),
        "s6_t": "Уборка внутри зданий",
        "s6_s": "Сменный модуль пылесоса собирает мусор и аккуратно объезжает лужи и препятствия",
        "c7": ("07", "CleanBot S1"),
        "s7_t": "CleanBot S1",
        "s7_sub": "Автономная уборка круглый год",
        "s7_stack": "NVIDIA Isaac Sim 6.1    ·    Автономная навигация ROS 2    ·    Круговое зрение 360°",
        "s7_url": "github.com/deathlydh/IsaacSim-cleaner",
    },
}


# ---------------------------------------------------------------------------
# Media Asset Loader
# ---------------------------------------------------------------------------
class ShowcaseAssets:
    def __init__(self) -> None:
        self.hook = FrameSequence(sorted((RAW_ROOT / "01_hook").glob("frame_*.jpg")), grade=True)
        self.e1_3d = FrameSequence(sorted((RAW_ROOT / "02_e1_3d").glob("frame_*.jpg")), grade=True)
        e1_cv_all = sorted((RAW_ROOT / "02_e1_front_cv").glob("frame_*.jpg"))
        self.e1_cv = FrameSequence(e1_cv_all[12:] if len(e1_cv_all) > 25 else e1_cv_all, grade=False)
        self.e1_ui = FrameSequence(sorted((RAW_ROOT / "02_e1_scada_overview").glob("frame_*.jpg")), grade=False)
        # Clean v2 forward-only crowd & dead-center deep snow footage!
        self.crowd = FrameSequence(sorted((RAW_ROOT / "04_crowd").glob("frame_*.jpg")), grade=True)
        self.deep_snow = FrameSequence(sorted((RAW_ROOT / "05_deep_snow").glob("frame_*.jpg")), grade=True)
        camp_all = sorted((RAW_ROOT / "06_campus").glob("frame_*.jpg"))
        self.campus = FrameSequence(camp_all[:105] if len(camp_all) > 106 else camp_all, grade=True)

        fc_dir = RAW_ROOT / "03_four_cams"
        self.cam_front = FrameSequence(sorted(fc_dir.glob("front_*.jpg"))[:38], grade=True)
        self.cam_left = FrameSequence(sorted(fc_dir.glob("left_*.jpg"))[:38], grade=True)
        self.cam_right = FrameSequence(sorted(fc_dir.glob("right_*.jpg"))[:38], grade=True)
        self.cam_floor = FrameSequence(sorted(fc_dir.glob("floor_*.jpg"))[:38], grade=True)

        # Pixel-aligned studio hero 3/4 renders (top-left quadrant, zero Blender text!)
        # Pad 44px matching studio wall top + 36px studio floor bottom so tall snow chute has generous headroom!
        snow_sheet = load_rgb(PREVIEW_DIR / "cleanbot_snow_views.png")
        vac_sheet = load_rgb(PREVIEW_DIR / "cleanbot_vacuum_views.png")

        def _pad_studio(raw: np.ndarray) -> np.ndarray:
            crop = raw[80:640, 4:796]
            top_pad = np.repeat(crop[:1, :, :], 48, axis=0)
            bot_pad = np.repeat(crop[-1:, :, :], 44, axis=0)
            return cinema_grade(np.vstack([top_pad, crop, bot_pad]), sharpen=0.14)

        self.hero_snow = _pad_studio(snow_sheet)
        self.hero_vac = _pad_studio(vac_sheet)

        self.ui_services = load_rgb(QA_DIR / "v6_02_services_panel_1440x900.png")
        self.ui_active_op = load_rgb(QA_DIR / "v7_02_active_op_live_rtx.png")


# ---------------------------------------------------------------------------
# Segment Generators (10 clean beats, exact 56.00s synced to audio)
# ---------------------------------------------------------------------------
def render_s1_hook(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    frame = resize_cover(a.hook.sample(t), W, H, zoom=1.0 + 0.05 * ease_in_out_cubic(t), pan_x=0.04 * t, pan_y=-0.03 * t)
    frame = apply_cinema_feather(frame, bottom_strength=0.76, top_strength=0.28)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ea = text_envelope(t, fade_in=0.16, fade_out=0.16)
    draw_floating_caption(ov, title=c["s1_t"], subtitle=c["s1_s"], alpha=ea, y_shift=int(round((1.0 - ease_out_cubic(min(1.0, t / 0.16))) * 16)), title_size=64, sub_size=26)
    out = composite_rgba(frame, ov)
    return add_minimal_chrome(out, chapter_num=c["c1"][0], chapter_name=c["c1"][1], progress=gp)


def render_s2a_morph(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    """Apple/Figure-style pixel-locked studio attachment morph: Snow Blower -> Indoor Vacuum!"""
    t = fi / max(1, n - 1)
    z = 1.01 + 0.045 * ease_in_out_cubic(t)
    im_snow = resize_cover(a.hero_snow, W, H, zoom=z, pan_y=0.06)
    im_vac = resize_cover(a.hero_vac, W, H, zoom=z, pan_y=0.06)

    # Smooth silky morph centered at t=0.47 (syncs cleanly to 7.65s mechanical quick-hitch click!)
    m_start, m_end = 0.40, 0.56
    if t <= m_start:
        frame = im_snow
        mode_lbl = c["s2a_snow"]
        lbl_a = text_envelope(t / m_end, fade_in=0.22, fade_out=0.18)
    elif t >= m_end:
        frame = im_vac
        mode_lbl = c["s2a_vac"]
        lbl_a = text_envelope((t - m_start) / (1.0 - m_start), fade_in=0.22, fade_out=0.22)
    else:
        mt = ease_in_out_cubic((t - m_start) / (m_end - m_start))
        # Soft vertical optical sheen wipe right across the front attachment while chassis stays locked!
        frame = cv2.addWeighted(im_snow, 1.0 - mt, im_vac, mt, 0.0)
        mode_lbl = c["s2a_vac"] if mt > 0.5 else c["s2a_snow"]
        lbl_a = abs(mt - 0.5) * 2.0

    # Deepen edges slightly so white editorial typography floats with cinema contrast on studio grey
    frame = apply_cinema_feather(frame, bottom_strength=0.82, top_strength=0.48)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ea = text_envelope(t, fade_in=0.14, fade_out=0.16)
    draw_floating_caption(
        ov,
        title=c["s2a_t"],
        subtitle=mode_lbl,
        alpha=min(ea, max(0.0, lbl_a)) if m_start < t < m_end else ea,
        y_shift=int(round((1.0 - ease_out_cubic(min(1.0, t / 0.16))) * 14)),
        title_size=54,
        sub_size=26,
    )
    out = composite_rgba(frame, ov)
    return add_minimal_chrome(out, chapter_num=c["c2"][0], chapter_name=c["c2"][1], progress=gp)


def render_s2b_services(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    canvas = get_matte_bg()
    fw, fh = 1232, 770  # exact 16:10 (1440x900)
    fx0, fy0 = (W - fw) // 2, 92
    ov = paste_floating_screen(canvas, a.ui_services, fx0, fy0, fw, fh, zoom=1.0 + 0.018 * ease_in_out_cubic(t))
    ea = text_envelope(t, fade_in=0.18, fade_out=0.18)
    draw_floating_caption(ov, title=c["s2b_t"], subtitle=c["s2b_s"], alpha=ea, x=fx0, y_bottom=1016, title_size=46, sub_size=23, shadow=False)
    out = composite_rgba(canvas, ov)
    return add_minimal_chrome(out, chapter_num=c["c2b"][0], chapter_name=c["c2b"][1], progress=gp)


def render_s3_split_e1(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    canvas = get_matte_bg()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Clean architectural 3-panel grid on matte obsidian (y=118..784, x=64..1856)
    gap = 18
    lx, ly, lw, lh = 64, 118, 1184, 666  # exact 16:9
    rx, rw = lx + lw + gap, 590
    rty, rth = ly, 316
    rby, rbh = ly + rth + 34, 316

    canvas[ly : ly + lh, lx : lx + lw] = cv2.resize(a.e1_3d.sample(t), (lw, lh), interpolation=cv2.INTER_LANCZOS4)

    ui_raw = a.e1_ui.sample(t)
    ui_crop = ui_raw[132:896, 222:1426]
    canvas[rty : rty + rth, rx : rx + rw] = resize_cover(ui_crop, rw, rth)

    canvas[rby : rby + rbh, rx : rx + rw] = resize_cover(a.e1_cv.sample(t), rw, rbh)

    # Subtle 1px neutral hairlines + quiet plain uppercase labels cleanly ABOVE each panel (zero overlap!)
    f_sub = FONTS.get("semibold", 13)
    for px, py, pw, ph, lbl in (
        (lx, ly, lw, lh, c["s3_l"]),
        (rx, rty, rw, rth, c["s3_rt"]),
        (rx, rby, rw, rbh, c["s3_rb"]),
    ):
        d.rectangle([px, py, px + pw - 1, py + ph - 1], outline=HAIRLINE, width=1)
        d.text((px, py - 21), lbl, font=f_sub, fill=(*TEXT_MUTED, 220))

    # Generous editorial whitespace below (y=810..1020)
    ea = text_envelope(t, fade_in=0.08, fade_out=0.08)
    draw_floating_caption(ov, title=c["s3_t"], subtitle=c["s3_s"], alpha=ea, x=64, y_bottom=996, title_size=50, sub_size=24, shadow=False)
    out = composite_rgba(canvas, ov)
    return add_minimal_chrome(out, chapter_num=c["c3"][0], chapter_name=c["c3"][1], progress=gp)


def render_s4a_crowd(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    frame = resize_cover(a.crowd.sample(t), W, H, zoom=1.01 + 0.04 * ease_in_out_cubic(t), pan_x=-0.02 * t)
    frame = apply_cinema_feather(frame, bottom_strength=0.78, top_strength=0.30)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ea = text_envelope(t, fade_in=0.14, fade_out=0.14)
    draw_floating_caption(ov, title=c["s4a_t"], subtitle=c["s4a_s"], alpha=ea, y_shift=int(round((1.0 - ease_out_cubic(min(1.0, t / 0.14))) * 14)))
    out = composite_rgba(frame, ov)
    return add_minimal_chrome(out, chapter_num=c["c4a"][0], chapter_name=c["c4a"][1], progress=gp)


def render_s4b_deep(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    frame = resize_cover(a.deep_snow.sample(t), W, H, zoom=1.01 + 0.045 * ease_in_out_cubic(t), pan_x=0.03 * t)
    frame = apply_cinema_feather(frame, bottom_strength=0.78, top_strength=0.30)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ea = text_envelope(t, fade_in=0.14, fade_out=0.14)
    draw_floating_caption(ov, title=c["s4b_t"], subtitle=c["s4b_s"], alpha=ea, y_shift=int(round((1.0 - ease_out_cubic(min(1.0, t / 0.14))) * 14)))
    out = composite_rgba(frame, ov)
    return add_minimal_chrome(out, chapter_num=c["c4b"][0], chapter_name=c["c4b"][1], progress=gp)


def render_s5a_fourcams(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    canvas = get_matte_bg()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    seqs = [a.cam_front, a.cam_left, a.cam_right, a.cam_floor]
    mx, top_y, gap = 64, 96, 12
    cw = (W - 2 * mx - gap) // 2  # 890
    ch = 374
    f_cam = FONTS.get("semibold", 14)

    for idx, seq in enumerate(seqs):
        ci, ri = idx % 2, idx // 2
        x0 = mx + ci * (cw + gap)
        y0 = top_y + ri * (ch + gap)
        canvas[y0 : y0 + ch, x0 : x0 + cw] = resize_cover(seq.sample(t), cw, ch)
        d.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], outline=HAIRLINE, width=1)
        lbl = c["s5a_cams"][idx]
        tw, th = _text_size(d, lbl, f_cam)
        d.rectangle([x0 + 1, y0 + 1, x0 + tw + 22, y0 + th + 13], fill=(9, 10, 13, 185))
        d.text((x0 + 11, y0 + 6), lbl, font=f_cam, fill=(*TEXT_WHITE, 235))

    ea = text_envelope(t, fade_in=0.14, fade_out=0.14)
    draw_floating_caption(ov, title=c["s5a_t"], subtitle=c["s5a_s"], alpha=ea, x=64, y_bottom=1016, title_size=48, sub_size=23, shadow=False)
    out = composite_rgba(canvas, ov)
    return add_minimal_chrome(out, chapter_num=c["c5a"][0], chapter_name=c["c5a"][1], progress=gp)


def render_s5b_control(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    canvas = get_matte_bg()
    fw, fh = 1232, 770
    fx0, fy0 = (W - fw) // 2, 92
    ov = paste_floating_screen(canvas, a.ui_active_op, fx0, fy0, fw, fh, zoom=1.0 + 0.018 * ease_in_out_cubic(t))
    ea = text_envelope(t, fade_in=0.15, fade_out=0.15)
    draw_floating_caption(ov, title=c["s5b_t"], subtitle=c["s5b_s"], alpha=ea, x=fx0, y_bottom=1016, title_size=46, sub_size=23, shadow=False)
    out = composite_rgba(canvas, ov)
    return add_minimal_chrome(out, chapter_num=c["c5b"][0], chapter_name=c["c5b"][1], progress=gp)


def render_s6_campus(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    t = fi / max(1, n - 1)
    frame = resize_cover(a.campus.sample(t), W, H, zoom=1.01 + 0.045 * ease_in_out_cubic(t), pan_x=0.04 * t)
    frame = apply_cinema_feather(frame, bottom_strength=0.80, top_strength=0.30)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ea = text_envelope(t, fade_in=0.12, fade_out=0.14)
    draw_floating_caption(ov, title=c["s6_t"], subtitle=c["s6_s"], alpha=ea, y_shift=int(round((1.0 - ease_out_cubic(min(1.0, t / 0.14))) * 14)))
    out = composite_rgba(frame, ov)
    return add_minimal_chrome(out, chapter_num=c["c6"][0], chapter_name=c["c6"][1], progress=gp)


def render_s7_endcard(a: ShowcaseAssets, c: dict[str, Any], fi: int, n: int, gp: float) -> np.ndarray:
    """Luxury minimalist cinema end card — generous negative space, crisp hierarchy, zero boxes."""
    t = fi / max(1, n - 1)
    canvas = get_matte_bg()
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    a_main = ease_out_cubic(min(1.0, t / 0.22))
    a_line = ease_out_cubic(min(1.0, max(0.0, (t - 0.14) / 0.22)))
    a_meta = ease_out_cubic(min(1.0, max(0.0, (t - 0.24) / 0.24)))
    # Graceful dip to pure black in last 0.7s matching audio fade-out
    a_fade = ease_out_cubic(min(1.0, (1.0 - t) / 0.14))

    f_title = FONTS.get("semibold", 92)
    f_sub = FONTS.get("light", 34)
    f_stack = FONTS.get("regular", 21)
    f_url = FONTS.get("semibold", 22)

    dy = int(round((1.0 - a_main) * 18))
    tw, th = _text_size(d, c["s7_t"], f_title)
    draw_shadow_text(d, ((W - tw) // 2, 344 + dy), c["s7_t"], f_title, TEXT_WHITE, alpha=a_main * a_fade, shadow=False)

    sw, sh = _text_size(d, c["s7_sub"], f_sub)
    draw_shadow_text(d, ((W - sw) // 2, 466 + dy), c["s7_sub"], f_sub, TEXT_SOFT, alpha=a_main * 0.90 * a_fade, shadow=False)

    # Single understated expanding white hairline divider
    hw = int(round(160 * a_line))
    if hw > 2:
        d.line([(W // 2 - hw, 548), (W // 2 + hw, 548)], fill=(255, 255, 255, int(68 * a_line * a_fade)), width=1)

    kw, _ = _text_size(d, c["s7_stack"], f_stack)
    draw_shadow_text(d, ((W - kw) // 2, 588), c["s7_stack"], f_stack, TEXT_MUTED, alpha=a_meta * a_fade, shadow=False)

    uw, _ = _text_size(d, c["s7_url"], f_url)
    draw_shadow_text(d, ((W - uw) // 2, 654), c["s7_url"], f_url, TEXT_WHITE, alpha=a_meta * 0.92 * a_fade, shadow=False)

    out = composite_rgba(canvas, ov)
    return add_minimal_chrome(out, chapter_num=c["c7"][0], chapter_name=c["c7"][1], progress=gp, brand_right=False)


# ---------------------------------------------------------------------------
# Streaming H.264 + AAC 48 kHz ffmpeg encoder
# ---------------------------------------------------------------------------
def build_video(lang: str, assets: ShowcaseAssets, out_mp4: Path, audio_wav: Path, *, crf: int = 19) -> dict[str, Any]:
    c = COPY[lang]
    # Durations crafted so after 9 x 10-frame crossfades (90 frames = 3.00s) total = EXACTLY 1680 frames = 56.00 s!
    segments: list[tuple[str, int, Callable[..., np.ndarray]]] = [
        ("01_hook", 184, render_s1_hook),
        ("02a_morph", 127, render_s2a_morph),
        ("02b_services", 94, render_s2b_services),
        ("03_split_e1", 358, render_s3_split_e1),
        ("04a_crowd", 172, render_s4a_crowd),
        ("04b_deep", 172, render_s4b_deep),
        ("05a_fourcams", 130, render_s5a_fourcams),
        ("05b_control", 130, render_s5b_control),
        ("06_campus", 235, render_s6_campus),
        ("07_endcard", 168, render_s7_endcard),
    ]

    total_frames = sum(nf for _, nf, _ in segments) - XFADE * (len(segments) - 1)
    print(f"\n[video:{lang}] Rendering {total_frames} frames ({total_frames / FPS:.2f} s @ {FPS} FPS, {W}x{H}) + Stereo AAC -> {out_mp4}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(audio_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-ac", "2",
        "-shortest",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    prev_tail: list[np.ndarray] = []
    global_idx = 0

    try:
        for s_i, (s_name, n_f, fn) in enumerate(segments):
            print(f"  -> Shot {s_i + 1:02d}/{len(segments)} ({s_name}): {n_f} frames")
            is_last = s_i == len(segments) - 1
            new_tail: list[np.ndarray] = []
            for f_i in range(n_f):
                g_prog = min(1.0, max(0.0, global_idx / max(1, total_frames - 1)))
                frame = fn(assets, c, f_i, n_f, g_prog)
                if prev_tail and f_i < XFADE:
                    a = ease_in_out_cubic((f_i + 1) / (XFADE + 1))
                    blended = cv2.addWeighted(prev_tail[f_i], 1.0 - a, frame, a, 0.0)
                    proc.stdin.write(blended.tobytes())
                    global_idx += 1
                elif not is_last and f_i >= (n_f - XFADE):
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
        "-i", str(src_mp4),
        "-vf", "scale=1280:720:flags=lanczos",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-ar", "48000",
        "-ac", "2",
        "-movflags", "+faststart",
        str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"720p preview encode failed: {res.stderr[-600:]}")
    size_mb = dst_mp4.stat().st_size / (1024 * 1024)
    print(f"[preview] Saved {dst_mp4} ({size_mb:.2f} MB)")
    return {"path": str(dst_mp4), "size_mb": round(size_mb, 2)}


def extract_verification_frames(en_mp4: Path, ru_mp4: Path) -> None:
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    stamps = [
        ("v2_01_hook.png", "00:00:02.5"),
        ("v2_02a_morph_snow.png", "00:00:06.8"),
        ("v2_02b_morph_vac.png", "00:00:08.6"),
        ("v2_02c_services.png", "00:00:11.0"),
        ("v2_03_split_e1.png", "00:00:18.5"),
        ("v2_04a_crowd.png", "00:00:26.8"),
        ("v2_04b_deep.png", "00:00:32.5"),
        ("v2_05a_fourcams.png", "00:00:36.8"),
        ("v2_05b_control.png", "00:00:40.8"),
        ("v2_06_campus.png", "00:00:46.5"),
        ("v2_07_endcard.png", "00:00:53.0"),
    ]
    for name, ts in stamps:
        subprocess.run(
            [ffmpeg, "-y", "-ss", ts, "-i", str(ru_mp4), "-frames:v", "1", str(VERIFY_DIR / name)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    for name, ts in (("v2_en_01_hook.png", "00:00:02.5"), ("v2_en_03_split.png", "00:00:18.5"), ("v2_en_07_endcard.png", "00:00:53.0")):
        subprocess.run(
            [ffmpeg, "-y", "-ss", ts, "-i", str(en_mp4), "-frames:v", "1", str(VERIFY_DIR / name)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    print(f"[verify] Extracted v2 verification frames to {VERIFY_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CleanBot S1 commercial cinema H.264+AAC showcase reels")
    parser.add_argument("--lang", choices=["all", "en", "ru"], default="all")
    parser.add_argument("--crf", type=int, default=19)
    parser.add_argument("--regen-audio", action="store_true")
    args = parser.parse_args()

    if args.regen_audio or not AUDIO_WAV.is_file():
        from generate_showcase_audio import generate_showcase_wav
        generate_showcase_wav(AUDIO_WAV, duration_s=56.0)

    assets = ShowcaseAssets()
    en_mp4 = OUT_DIR / "cleanbot_s1_linkedin_en.mp4"
    ru_mp4 = OUT_DIR / "cleanbot_s1_client_ru.mp4"
    preview_mp4 = MEDIA_DIR / "cleanbot_s1_demo_preview.mp4"

    if args.lang in ("all", "en"):
        build_video("en", assets, en_mp4, AUDIO_WAV, crf=args.crf)
    if args.lang in ("all", "ru"):
        build_video("ru", assets, ru_mp4, AUDIO_WAV, crf=args.crf)

    src_prev = ru_mp4 if ru_mp4.is_file() else en_mp4
    if src_prev.is_file():
        build_compact_720p_preview(src_prev, preview_mp4, crf=23)

    if en_mp4.is_file() and ru_mp4.is_file():
        extract_verification_frames(en_mp4, ru_mp4)


if __name__ == "__main__":
    main()
