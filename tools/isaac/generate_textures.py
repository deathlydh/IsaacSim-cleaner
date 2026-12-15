"""Procedural 1K seamless PBR texture and Cyrillic/Latin signage generator for CleanBot S1.

Generates deterministic tileable albedo, tangent-space normal, roughness, and metallic
maps under `assets/textures/` for both `street_plaza` (winter snow/cobblestone/ice) and
`campus_hall` (porcelain tiles/meltwater/interior), plus high-DPI industrial signage
and robot module decals.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = ROOT / "assets" / "textures"

PBR_MATERIAL_SPECS: dict[str, dict[str, str]] = {
    "wet_cobblestone": {
        "albedo": "wet_cobblestone_albedo.png",
        "normal": "wet_cobblestone_normal.png",
        "roughness": "wet_cobblestone_roughness.png",
    },
    "tactile_paving": {
        "albedo": "tactile_paving_albedo.png",
        "normal": "tactile_paving_normal.png",
        "roughness": "tactile_paving_roughness.png",
    },
    "dry_snow": {
        "albedo": "dry_snow_albedo.png",
        "normal": "dry_snow_normal.png",
        "roughness": "dry_snow_roughness.png",
    },
    "wet_snow": {
        "albedo": "wet_snow_albedo.png",
        "normal": "wet_snow_normal.png",
        "roughness": "wet_snow_roughness.png",
    },
    "ice_patch": {
        "albedo": "ice_patch_albedo.png",
        "normal": "ice_patch_normal.png",
        "roughness": "ice_patch_roughness.png",
    },
    "campus_porcelain": {
        "albedo": "campus_porcelain_albedo.png",
        "normal": "campus_porcelain_normal.png",
        "roughness": "campus_porcelain_roughness.png",
    },
    "wet_puddle": {
        "albedo": "wet_puddle_albedo.png",
        "normal": "wet_puddle_normal.png",
        "roughness": "wet_puddle_roughness.png",
    },
    "campus_brick": {
        "albedo": "campus_brick_albedo.png",
        "normal": "campus_brick_normal.png",
        "roughness": "campus_brick_roughness.png",
    },
    "plaster_wall": {
        "albedo": "plaster_wall_albedo.png",
        "normal": "plaster_wall_normal.png",
        "roughness": "plaster_wall_roughness.png",
    },
    "brushed_aluminum": {
        "albedo": "brushed_aluminum_albedo.png",
        "normal": "brushed_aluminum_normal.png",
        "roughness": "brushed_aluminum_roughness.png",
        "metallic": "brushed_aluminum_metallic.png",
    },
    "dark_graphite": {
        "albedo": "dark_graphite_albedo.png",
        "normal": "dark_graphite_normal.png",
        "roughness": "dark_graphite_roughness.png",
        "metallic": "dark_graphite_metallic.png",
    },
    "safety_stripes": {
        "albedo": "safety_stripes_albedo.png",
        "normal": "safety_stripes_normal.png",
        "roughness": "safety_stripes_roughness.png",
    },
    "wood_slats": {
        "albedo": "wood_slats_albedo.png",
        "normal": "wood_slats_normal.png",
        "roughness": "wood_slats_roughness.png",
    },
}

SIGN_FILES: dict[str, str] = {
    "dock_winter_sign": "dock_winter_sign.png",
    "dock_campus_sign": "dock_campus_sign.png",
    "campus_building_sign": "campus_building_sign.png",
    "coffee_kiosk_sign": "coffee_kiosk_sign.png",
    "robot_label_base": "robot_label_base.png",
    "robot_label_sensors": "robot_label_sensors.png",
    "robot_label_snow": "robot_label_snow.png",
    "robot_label_vacuum": "robot_label_vacuum.png",
}


def _tileable_fbm(size: int, seed: int, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Periodic multi-octave value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    weight_sum = 0.0
    for grid, weight in octaves:
        base = rng.random((grid, grid), dtype=np.float32)
        coords = np.linspace(0.0, float(grid), size, endpoint=False, dtype=np.float32)
        i0 = np.floor(coords).astype(np.int32) % grid
        i1 = (i0 + 1) % grid
        f = coords - np.floor(coords)
        f = f * f * (3.0 - 2.0 * f)
        v00 = base[np.ix_(i0, i0)]
        v10 = base[np.ix_(i1, i0)]
        v01 = base[np.ix_(i0, i1)]
        v11 = base[np.ix_(i1, i1)]
        fy = f[:, None]
        fx = f[None, :]
        interp = (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy
        acc += interp * weight
        weight_sum += weight
    return np.clip(acc / max(1e-6, weight_sum), 0.0, 1.0)


def _height_to_normal(height: np.ndarray, strength: float = 2.4) -> np.ndarray:
    """Convert periodic heightmap [0, 1] to OpenGL tangent-space RGB normal map."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path, format="PNG", optimize=True)


def _save_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L").save(path, format="PNG", optimize=True)


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    )
    candidates += ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _generate_pbr_maps(tex_dir: Path, size: int = 1024) -> None:
    n = int(size)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / float(n)

    # 1. Dark wet winter cobblestone pavers (running-bond granite blocks with wet mortar seams)
    rows, cols = 12, 6
    row_id = np.floor(yy * rows).astype(np.int32)
    u_shift = (xx * cols + 0.5 * (row_id % 2)) % cols
    col_id = np.floor(u_shift).astype(np.int32)
    fx = u_shift - np.floor(u_shift)
    fy = (yy * rows) - np.floor(yy * rows)

    # Per-block deterministic variation
    block_hash = ((row_id * 73856093) ^ (col_id * 19349663)) & 0xFFFF
    block_tone = (block_hash % 256).astype(np.float32) / 255.0
    block_warm = ((block_hash >> 8) % 256).astype(np.float32) / 255.0

    # Grout gap + beveled stone pillow height
    dx_edge = np.minimum(fx, 1.0 - fx)
    dy_edge = np.minimum(fy, 1.0 - fy)
    bevel_x = np.clip((dx_edge - 0.032) / 0.055, 0.0, 1.0)
    bevel_y = np.clip((dy_edge - 0.052) / 0.085, 0.0, 1.0)
    stone_mask = bevel_x * bevel_y

    macro_noise = _tileable_fbm(n, 11, ((4, 0.45), (12, 0.30), (36, 0.15), (96, 0.10)))
    grain = _tileable_fbm(n, 12, ((64, 0.50), (192, 0.50)))
    wet_patches = _tileable_fbm(n, 13, ((3, 0.55), (8, 0.45)))
    wet_mask = np.clip((wet_patches - 0.44) / 0.30, 0.0, 1.0)

    # Dark basalt/granite stone color (high contrast against bright white snow!)
    stone_v = 0.16 + 0.11 * block_tone + 0.07 * (macro_noise - 0.5) + 0.04 * (grain - 0.5)
    stone_v *= (1.0 - 0.24 * wet_mask)
    grout_v = 0.08 + 0.03 * grain
    v = stone_mask * stone_v + (1.0 - stone_mask) * grout_v
    cobble_alb = np.stack(
        [
            v * (0.94 + 0.06 * block_warm),
            v * (0.98 + 0.02 * block_warm),
            v * (1.06 - 0.04 * block_warm),
        ],
        axis=-1,
    ) * 255.0
    cobble_h = np.clip(stone_mask * (0.55 + 0.28 * grain + 0.12 * block_tone) + 0.10 * macro_noise, 0.0, 1.0)
    cobble_r = np.clip(0.68 - 0.38 * wet_mask * stone_mask + 0.16 * (1.0 - stone_mask) + 0.08 * (grain - 0.5), 0.18, 0.94)
    _save_rgb(tex_dir / "wet_cobblestone_albedo.png", cobble_alb)
    _save_rgb(tex_dir / "wet_cobblestone_normal.png", _height_to_normal(cobble_h, 4.8))
    _save_gray(tex_dir / "wet_cobblestone_roughness.png", cobble_r)

    # 2. Tactile paving (safety yellow-ochre raised blister tiles for campus edges)
    dots_u = (xx * 16.0) % 1.0 - 0.5
    dots_v = (yy * 16.0) % 1.0 - 0.5
    dot_r = np.sqrt(dots_u * dots_u + dots_v * dots_v)
    blister = np.clip((0.28 - dot_r) / 0.09, 0.0, 1.0)
    tile_seam = np.clip(1.0 - np.minimum(np.minimum(xx % 0.5, 0.5 - (xx % 0.5)), np.minimum(yy % 0.5, 0.5 - (yy % 0.5))) / 0.008, 0.0, 1.0)
    t_noise = _tileable_fbm(n, 21, ((16, 0.5), (64, 0.5)))
    t_base = np.array([205.0, 168.0, 56.0], dtype=np.float32)
    tactile_alb = t_base[None, None, :] * (0.86 + 0.14 * blister[:, :, None] + 0.10 * (t_noise[:, :, None] - 0.5)) * (1.0 - 0.45 * tile_seam[:, :, None])
    tactile_h = np.clip(0.35 + 0.55 * blister + 0.08 * t_noise - 0.30 * tile_seam, 0.0, 1.0)
    tactile_r = np.clip(0.76 - 0.08 * blister + 0.10 * tile_seam, 0.55, 0.94)
    _save_rgb(tex_dir / "tactile_paving_albedo.png", tactile_alb)
    _save_rgb(tex_dir / "tactile_paving_normal.png", _height_to_normal(tactile_h, 3.8))
    _save_gray(tex_dir / "tactile_paving_roughness.png", tactile_r)

    # 3. Fresh dry winter snow (crisp bright white with cool blue shadow tint & wind-carved sparkle)
    snow_macro = _tileable_fbm(n, 31, ((4, 0.45), (10, 0.30), (28, 0.15), (80, 0.10)))
    snow_fine = _tileable_fbm(n, 32, ((96, 0.50), (256, 0.50)))
    wind_ripple = 0.5 + 0.5 * np.sin((xx * 3.0 + yy * 1.0 + 0.25 * snow_macro) * math.tau)
    rng_sp = np.random.default_rng(33)
    sparkle = (rng_sp.random((n, n), dtype=np.float32) > 0.992).astype(np.float32)
    snow_h = np.clip(0.55 * snow_macro + 0.22 * wind_ripple + 0.23 * snow_fine, 0.0, 1.0)
    sv = 0.89 + 0.08 * (snow_h - 0.5) + 0.04 * sparkle
    dry_snow_alb = np.stack([sv * 0.96, sv * 0.985, np.minimum(1.0, sv * 1.02)], axis=-1) * 255.0
    dry_snow_r = np.clip(0.84 + 0.08 * (snow_fine - 0.5) - 0.52 * sparkle, 0.25, 0.95)
    _save_rgb(tex_dir / "dry_snow_albedo.png", dry_snow_alb)
    _save_rgb(tex_dir / "dry_snow_normal.png", _height_to_normal(snow_h, 2.2))
    _save_gray(tex_dir / "dry_snow_roughness.png", dry_snow_r)

    # 4. Heavy wet slushy snow (darker greyish-blue-taupe, compacted clumps, lower roughness wet sheen)
    slush_macro = _tileable_fbm(n, 41, ((5, 0.40), (16, 0.32), (48, 0.18), (128, 0.10)))
    slush_clump = _tileable_fbm(n, 42, ((12, 0.55), (40, 0.45)))
    wet_pools = np.clip((slush_macro - 0.52) / 0.25, 0.0, 1.0)
    ws_v = 0.60 + 0.15 * slush_clump - 0.14 * wet_pools
    wet_snow_alb = np.stack([ws_v * 0.91, ws_v * 0.95, ws_v * 1.02], axis=-1) * 255.0
    wet_snow_h = np.clip(0.65 * slush_clump + 0.35 * slush_macro, 0.0, 1.0)
    wet_snow_r = np.clip(0.56 - 0.32 * wet_pools + 0.12 * (slush_clump - 0.5), 0.16, 0.78)
    _save_rgb(tex_dir / "wet_snow_albedo.png", wet_snow_alb)
    _save_rgb(tex_dir / "wet_snow_normal.png", _height_to_normal(wet_snow_h, 3.0))
    _save_gray(tex_dir / "wet_snow_roughness.png", wet_snow_r)

    # 5. Glossy ice patch (translucent cyan-blue sheen, crisp spiderweb fractures, mirror-like roughness)
    ice_base = _tileable_fbm(n, 51, ((4, 0.50), (14, 0.30), (48, 0.20)))
    crack_field = np.abs(_tileable_fbm(n, 52, ((8, 0.55), (24, 0.45))) - 0.5)
    cracks = np.clip(1.0 - crack_field / 0.022, 0.0, 1.0)
    frost_edge = np.clip((ice_base - 0.62) / 0.30, 0.0, 1.0)
    ice_alb = np.stack(
        [
            0.54 + 0.22 * cracks + 0.18 * frost_edge,
            0.76 + 0.14 * cracks + 0.14 * frost_edge,
            0.88 + 0.08 * cracks + 0.08 * frost_edge,
        ],
        axis=-1,
    ) * 255.0
    ice_h = np.clip(0.50 + 0.14 * ice_base - 0.35 * cracks, 0.0, 1.0)
    ice_r = np.clip(0.09 + 0.22 * cracks + 0.25 * frost_edge + 0.05 * ice_base, 0.06, 0.45)
    _save_rgb(tex_dir / "ice_patch_albedo.png", ice_alb)
    _save_rgb(tex_dir / "ice_patch_normal.png", _height_to_normal(ice_h, 1.8))
    _save_gray(tex_dir / "ice_patch_roughness.png", ice_r)

    # 6. Campus porcelain tiles (bright polished light-grey/warm-cream 4x4 grid with subtle marble veining)
    t_grid = 4
    tu = (xx * t_grid) % 1.0
    tv = (yy * t_grid) % 1.0
    grout_x = np.clip(1.0 - np.minimum(tu, 1.0 - tu) / 0.011, 0.0, 1.0)
    grout_y = np.clip(1.0 - np.minimum(tv, 1.0 - tv) / 0.011, 0.0, 1.0)
    grout = np.maximum(grout_x, grout_y)
    vein_n = _tileable_fbm(n, 61, ((4, 0.45), (12, 0.30), (36, 0.15), (96, 0.10)))
    veins = np.exp(-((np.sin((xx * 2.0 + yy * 1.0 + 1.8 * vein_n) * math.tau)) ** 2) * 24.0)
    pv = 0.80 + 0.05 * (vein_n - 0.5) - 0.07 * veins
    pv = pv * (1.0 - grout) + 0.46 * grout
    porcelain_alb = np.stack([pv * 1.01, pv * 1.00, pv * 0.97], axis=-1) * 255.0
    porcelain_h = np.clip(0.75 * (1.0 - grout) + 0.15 * grout + 0.06 * vein_n, 0.0, 1.0)
    porcelain_r = np.clip(0.22 + 0.58 * grout + 0.06 * (vein_n - 0.5), 0.16, 0.88)
    _save_rgb(tex_dir / "campus_porcelain_albedo.png", porcelain_alb)
    _save_rgb(tex_dir / "campus_porcelain_normal.png", _height_to_normal(porcelain_h, 1.6))
    _save_gray(tex_dir / "campus_porcelain_roughness.png", porcelain_r)

    # 7. Wet meltwater puddle (dark reflective blue-grey sheen for indoor wet_hazard)
    rip = _tileable_fbm(n, 71, ((6, 0.50), (18, 0.35), (48, 0.15)))
    pud_alb = np.stack([0.10 + 0.04 * rip, 0.18 + 0.06 * rip, 0.25 + 0.07 * rip], axis=-1) * 255.0
    pud_r = np.clip(0.05 + 0.06 * rip, 0.03, 0.14)
    _save_rgb(tex_dir / "wet_puddle_albedo.png", pud_alb)
    _save_rgb(tex_dir / "wet_puddle_normal.png", _height_to_normal(rip, 0.7))
    _save_gray(tex_dir / "wet_puddle_roughness.png", pud_r)

    # 8. Campus brick wall (red-terracotta architectural brick facade matching concept_render_proto.jpg)
    b_rows, b_cols = 16, 8
    br_id = np.floor(yy * b_rows).astype(np.int32)
    bu = (xx * b_cols + 0.5 * (br_id % 2)) % b_cols
    bc_id = np.floor(bu).astype(np.int32)
    bfx = bu - np.floor(bu)
    bfy = (yy * b_rows) - np.floor(yy * b_rows)
    b_mask = (np.minimum(bfx, 1.0 - bfx) > 0.035) & (np.minimum(bfy, 1.0 - bfy) > 0.075)
    b_mask_f = b_mask.astype(np.float32)
    b_hash = ((br_id.astype(np.int64) * 73856093) ^ (bc_id.astype(np.int64) * 40503)) & 0xFFFF
    b_var = (b_hash % 256).astype(np.float32) / 255.0
    b_tex = _tileable_fbm(n, 81, ((16, 0.45), (64, 0.35), (192, 0.20)))
    brick_r = (0.50 + 0.16 * b_var + 0.08 * (b_tex - 0.5)) * b_mask_f + 0.58 * (1.0 - b_mask_f)
    brick_g = (0.24 + 0.09 * b_var + 0.05 * (b_tex - 0.5)) * b_mask_f + 0.56 * (1.0 - b_mask_f)
    brick_b = (0.17 + 0.06 * b_var + 0.04 * (b_tex - 0.5)) * b_mask_f + 0.53 * (1.0 - b_mask_f)
    brick_alb = np.stack([brick_r, brick_g, brick_b], axis=-1) * 255.0
    brick_h = np.clip(b_mask_f * (0.65 + 0.25 * b_tex) + (1.0 - b_mask_f) * 0.22, 0.0, 1.0)
    brick_rough = np.clip(0.84 - 0.08 * b_mask_f + 0.08 * (b_tex - 0.5), 0.68, 0.96)
    _save_rgb(tex_dir / "campus_brick_albedo.png", brick_alb)
    _save_rgb(tex_dir / "campus_brick_normal.png", _height_to_normal(brick_h, 3.8))
    _save_gray(tex_dir / "campus_brick_roughness.png", brick_rough)

    # 9. Architectural plaster wall (clean warm off-white campus interior)
    pl_n = _tileable_fbm(n, 91, ((8, 0.4), (32, 0.35), (128, 0.25)))
    pl_v = 0.85 + 0.05 * (pl_n - 0.5)
    pl_alb = np.stack([pl_v * 1.01, pl_v * 1.00, pl_v * 0.97], axis=-1) * 255.0
    _save_rgb(tex_dir / "plaster_wall_albedo.png", pl_alb)
    _save_rgb(tex_dir / "plaster_wall_normal.png", _height_to_normal(pl_n, 0.9))
    _save_gray(tex_dir / "plaster_wall_roughness.png", np.clip(0.76 + 0.08 * (pl_n - 0.5), 0.62, 0.88))

    # 10. Brushed anodized aluminum (40x40 frame + trim)
    rng_a = np.random.default_rng(101)
    streaks = rng_a.normal(0.0, 1.0, size=(n, 1)).astype(np.float32)
    streaks = 0.5 * streaks + 0.25 * np.roll(streaks, 1, axis=0) + 0.25 * np.roll(streaks, -1, axis=0)
    al_fine = _tileable_fbm(n, 102, ((24, 0.5), (128, 0.5)))
    al_h = np.clip(0.5 + 0.14 * streaks + 0.10 * (al_fine - 0.5), 0.0, 1.0)
    al_v = 0.72 + 0.09 * (al_h - 0.5)
    _save_rgb(tex_dir / "brushed_aluminum_albedo.png", np.stack([al_v * 0.98, al_v * 1.00, al_v * 1.03], axis=-1) * 255.0)
    _save_rgb(tex_dir / "brushed_aluminum_normal.png", _height_to_normal(al_h, 1.6))
    _save_gray(tex_dir / "brushed_aluminum_roughness.png", np.clip(0.28 + 0.10 * (1.0 - al_h), 0.18, 0.45))
    _save_gray(tex_dir / "brushed_aluminum_metallic.png", np.full((n, n), 0.90, dtype=np.float32))

    # 11. Dark graphite chassis powder-coat
    dg_n = _tileable_fbm(n, 111, ((24, 0.4), (96, 0.4), (256, 0.2)))
    dg_base = np.array([34.0, 38.0, 44.0], dtype=np.float32)
    _save_rgb(tex_dir / "dark_graphite_albedo.png", dg_base[None, None, :] * (0.92 + 0.16 * (dg_n[:, :, None] - 0.5)))
    _save_rgb(tex_dir / "dark_graphite_normal.png", _height_to_normal(dg_n, 1.3))
    _save_gray(tex_dir / "dark_graphite_roughness.png", np.clip(0.42 + 0.08 * (dg_n - 0.5), 0.30, 0.56))
    _save_gray(tex_dir / "dark_graphite_metallic.png", np.full((n, n), 0.55, dtype=np.float32))

    # 12. 45-deg industrial safety stripes
    diag = (xx + yy) * 4.0
    stripe = ((diag - np.floor(diag)) < 0.5).astype(np.float32)
    scuff = _tileable_fbm(n, 121, ((16, 0.5), (64, 0.5)))
    y_col = np.array([236.0, 178.0, 18.0], dtype=np.float32)
    k_col = np.array([22.0, 24.0, 28.0], dtype=np.float32)
    haz = (stripe[:, :, None] * y_col + (1.0 - stripe[:, :, None]) * k_col) * (0.94 + 0.12 * (scuff[:, :, None] - 0.5))
    _save_rgb(tex_dir / "safety_stripes_albedo.png", haz)
    _save_rgb(tex_dir / "safety_stripes_normal.png", _height_to_normal(0.5 + 0.15 * stripe + 0.2 * (scuff - 0.5), 1.6))
    _save_gray(tex_dir / "safety_stripes_roughness.png", np.clip(0.48 + 0.12 * scuff, 0.36, 0.72))

    # 13. Warm cedar wood slats (campus benches)
    grain_w = _tileable_fbm(n, 131, ((4, 0.35), (32, 0.40), (128, 0.25)))
    rings = 0.5 + 0.5 * np.sin((yy * 18.0 + 2.4 * grain_w) * math.tau)
    w_r = 0.46 + 0.14 * rings
    w_g = 0.28 + 0.10 * rings
    w_b = 0.14 + 0.06 * rings
    _save_rgb(tex_dir / "wood_slats_albedo.png", np.stack([w_r, w_g, w_b], axis=-1) * 255.0)
    _save_rgb(tex_dir / "wood_slats_normal.png", _height_to_normal(0.6 * rings + 0.4 * grain_w, 2.0))
    _save_gray(tex_dir / "wood_slats_roughness.png", np.clip(0.66 + 0.14 * (1.0 - rings), 0.48, 0.86))


def _draw_industrial_sign(
    path: Path,
    title: str,
    subtitle: str,
    *,
    size: tuple[int, int] = (1024, 384),
    bg: tuple[int, int, int] = (20, 26, 36),
    accent: tuple[int, int, int] = (56, 189, 248),
    text_color: tuple[int, int, int] = (242, 246, 252),
    badge: str | None = None,
) -> None:
    w, h = size
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Top & bottom metallic accent rails + subtle hazard ticks
    draw.rectangle([0, 0, w, 24], fill=accent)
    draw.rectangle([0, h - 24, w, h], fill=accent)
    draw.rectangle([16, 36, w - 16, h - 36], outline=(90, 105, 125), width=4)

    # Diagonal corner stripes
    for k in range(4):
        x0 = 28 + k * 28
        draw.polygon([(x0, 44), (x0 + 14, 44), (x0 + 4, 86), (x0 - 10, 86)], fill=accent)

    f_title = _load_font(max(28, h // 6), bold=True)
    f_sub = _load_font(max(20, h // 11), bold=False)

    # Center title and subtitle
    tb = draw.textbbox((0, 0), title, font=f_title)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text(((w - tw) // 2, h // 2 - th - 6), title, fill=text_color, font=f_title)

    sb = draw.textbbox((0, 0), subtitle, font=f_sub)
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]
    draw.text(((w - sw) // 2, h // 2 + 16), subtitle, fill=accent, font=f_sub)

    if badge:
        fb = _load_font(max(18, h // 13), bold=True)
        bb = draw.textbbox((0, 0), badge, font=fb)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        bx0 = w - bw - 60
        by0 = 48
        draw.rounded_rectangle([bx0 - 16, by0 - 6, bx0 + bw + 16, by0 + bh + 10], radius=8, fill=accent)
        draw.text((bx0, by0), badge, fill=(14, 18, 24), font=fb)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)


def _generate_signage(tex_dir: Path) -> None:
    _draw_industrial_sign(
        tex_dir / "dock_winter_sign.png",
        "СТАНЦИЯ ЗАРЯДКИ И ОТТАЙКИ",
        "DOCK_WINTER  •  48V 40A  •  ИК-ОБОГРЕВ ДАТЧИКОВ И ШНЕКА",
        bg=(18, 28, 42),
        accent=(56, 189, 248),
        badge="CLEANBOT S1 • ЗИМА",
    )
    _draw_industrial_sign(
        tex_dir / "dock_campus_sign.png",
        "СТАНЦИЯ ЗАРЯДКИ И СБРОСА",
        "DOCK_CAMPUS  •  48V 40A  •  АВТОСБРОС БУНКЕРА 35L",
        bg=(24, 20, 40),
        accent=(167, 139, 250),
        badge="CLEANBOT S1 • КАМПУС",
    )
    _draw_industrial_sign(
        tex_dir / "campus_building_sign.png",
        "ЛАБОРАТОРИЯ РОБОТОТЕХНИКИ",
        "КАМПУС • ПОЛИГОН АВТОНОМНЫХ СИСТЕМ CLEANBOT S1",
        size=(1024, 256),
        bg=(235, 238, 244),
        accent=(212, 46, 36),
        text_color=(24, 28, 36),
    )
    _draw_industrial_sign(
        tex_dir / "coffee_kiosk_sign.png",
        "CAMPUS COFFEE",
        "КОФЕ-ПОИНТ  •  АТРИУМ КОРПУСА",
        size=(1024, 256),
        bg=(44, 28, 20),
        accent=(245, 166, 35),
        text_color=(252, 245, 232),
    )

    # Robot industrial sticker decals matching docs/concept_render_proto.jpg
    _draw_industrial_sign(
        tex_dir / "robot_label_base.png",
        "БАЗА (ПРИВОД)",
        "4WD CHASSIS • 48V • E-STOP",
        size=(512, 160),
        bg=(242, 244, 248),
        accent=(28, 32, 38),
        text_color=(18, 20, 24),
    )
    _draw_industrial_sign(
        tex_dir / "robot_label_sensors.png",
        "АНАЛИЗАТОР / SENSORS",
        "LIDAR 360° • HEATED OPTICS • НЕ ТРОГАТЬ!",
        size=(512, 160),
        bg=(246, 246, 248),
        accent=(214, 38, 28),
        text_color=(20, 22, 26),
    )
    _draw_industrial_sign(
        tex_dir / "robot_label_snow.png",
        "СНЕГООЧИСТИТЕЛЬ",
        "ROTARY AUGER + PLOW • 0.92 M",
        size=(512, 160),
        bg=(245, 243, 252),
        accent=(98, 56, 178),
        text_color=(24, 18, 42),
    )
    _draw_industrial_sign(
        tex_dir / "robot_label_vacuum.png",
        "ПЫЛЕСОС КАМПУС",
        "DRY VACUUM + DUAL BRUSH • 35L",
        size=(512, 160),
        bg=(245, 243, 252),
        accent=(98, 56, 178),
        text_color=(24, 18, 42),
    )


def ensure_textures(root: Path = ROOT, size: int = 1024, force: bool = False) -> dict[str, Any]:
    """Ensure all PBR maps and signage PNGs exist under `assets/textures/`."""
    tex_dir = root / "assets" / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    pbr_paths: dict[str, dict[str, Path]] = {
        name: {slot: tex_dir / fname for slot, fname in slots.items()}
        for name, slots in PBR_MATERIAL_SPECS.items()
    }
    sign_paths: dict[str, Path] = {name: tex_dir / fname for name, fname in SIGN_FILES.items()}

    missing_pbr = any(not p.is_file() for slots in pbr_paths.values() for p in slots.values())
    missing_signs = any(not p.is_file() for p in sign_paths.values())

    if force or missing_pbr:
        _generate_pbr_maps(tex_dir, size=size)
    if force or missing_signs:
        _generate_signage(tex_dir)

    return {"pbr": pbr_paths, "signs": sign_paths, "tex_dir": tex_dir}


def main() -> None:
    res = ensure_textures(ROOT, size=1024, force=True)
    pbr_count = sum(len(v) for v in res["pbr"].values())
    sign_count = len(res["signs"])
    print(f"Generated {pbr_count} PBR maps and {sign_count} signage/decal PNGs in {res['tex_dir']}")


if __name__ == "__main__":
    main()
