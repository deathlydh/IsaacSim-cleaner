"""Photorealistic deterministic 720x1280 RGB camera frame simulator for CleanBot S1.

Renders both operating environments across day/dusk/night lighting and front/floor cameras:
  - street_plaza (outdoor winter): wet dark cobblestone paver grid, dry_snow drifts,
    wet_snow slush, glossy bluish-cyan ice_patch, orange-white traffic cone large_obstacle,
    cleared cobblestone 'after' frames, winter pedestrian silhouette, and physically
    accurate defocused wet-snow clumps adhered to the camera lens (sensor_occlusion_pct).
  - campus_hall (indoor vacuum): polished light porcelain floor tiles, dry_trash clusters
    (crumpled paper, coffee grounds, cup, bottle), reflective dark wet_hazard meltwater
    puddles, dark campus backpack large_obstacle, and clean 'after' frames.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import cv2
import numpy as np

FRAME_HEIGHT = 720
FRAME_WIDTH = 1280

_LIGHTING_SCALE: dict[str, tuple[float, float, float]] = {
    "day": (1.00, 1.00, 1.00),
    "dusk": (0.70, 0.74, 0.86),
    "night": (0.56, 0.60, 0.68),
}


def _stable_seed(*parts: Any) -> int:
    payload = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


class DebrisSceneSimulator:
    """Deterministic photorealistic camera renderer for CleanBot S1 (720x1280x3 uint8 RGB)."""

    def __init__(self, site_id: str = "street_plaza", seed: int = 42) -> None:
        self.site_id = str(site_id)
        self.seed = int(seed)
        self._bg_cache: dict[tuple[str, str, str], np.ndarray] = {}
        self._occlusion_field_cache: dict[int, np.ndarray] = {}

    def _camera_geom(self, camera_role: str) -> dict[str, float]:
        if camera_role == "floor":
            return {
                "cam_z": 0.56,
                "pitch_rad": math.radians(50.0),
                "hfov_rad": math.radians(74.0),
                "horizon_y": 24.0,
            }
        return {
            "cam_z": 0.74,
            "pitch_rad": math.radians(22.0),
            "hfov_rad": math.radians(78.0),
            "horizon_y": 168.0,
        }

    def _build_ground_coords(
        self,
        camera_role: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Compute per-pixel (forward_m, lateral_m, valid_mask) on the z=0 ground plane."""
        geom = self._camera_geom(camera_role)
        w, h = FRAME_WIDTH, FRAME_HEIGHT
        fx = (w * 0.5) / math.tan(geom["hfov_rad"] * 0.5)
        fy = fx
        cx = w * 0.5
        cy = h * 0.5
        pitch = geom["pitch_rad"]
        cam_z = geom["cam_z"]

        u = np.arange(w, dtype=np.float32)[None, :]
        v = np.arange(h, dtype=np.float32)[:, None]

        # Camera ray in camera coords (x right, y down, z forward)
        rx = (u - cx) / fx
        ry = (v - cy) / fy
        rz = np.ones_like(ry)

        # Rotate downward by camera pitch around X axis to world-aligned horizontal frame:
        # world_fwd = rz * cos(pitch) - ry * sin(pitch)
        # world_down = rz * sin(pitch) + ry * cos(pitch)
        cos_p = math.cos(pitch)
        sin_p = math.sin(pitch)
        world_fwd = rz * cos_p - ry * sin_p
        world_down = rz * sin_p + ry * cos_p

        valid_v = (world_down > 0.045) & (world_fwd > 0.05)
        safe_down = np.where(valid_v, world_down, 1.0)
        t = cam_z / safe_down
        fwd_v = np.where(valid_v, t * world_fwd, 0.0)
        valid_v = valid_v & (fwd_v > 0.15) & (fwd_v < 28.0)

        fwd_m = np.broadcast_to(fwd_v, (h, w)).copy()
        valid = np.broadcast_to(valid_v, (h, w)).copy()
        lat_m = np.where(valid, -t * rx, 0.0).astype(np.float32)  # +left, -right (ROS convention)

        horizon_row = int(np.argmax(valid[:, w // 2])) if np.any(valid[:, w // 2]) else int(geom["horizon_y"])
        return fwd_m, lat_m, valid, horizon_row

    def _render_street_plaza_bg(self, camera_role: str, lighting: str) -> np.ndarray:
        rng = np.random.default_rng(_stable_seed(self.seed, "bg", "street_plaza", camera_role, lighting))
        fwd_m, lat_m, valid, horizon_y = self._build_ground_coords(camera_role)
        h, w = FRAME_HEIGHT, FRAME_WIDTH
        img = np.zeros((h, w, 3), dtype=np.float32)

        # 1. Winter sky & campus plaza backdrop above horizon
        y_lin = np.linspace(0.0, 1.0, max(1, horizon_y + 12), dtype=np.float32)[:, None]
        if lighting == "day":
            sky_top = np.array([115.0, 132.0, 152.0], dtype=np.float32)
            sky_bot = np.array([154.0, 166.0, 178.0], dtype=np.float32)
        elif lighting == "dusk":
            sky_top = np.array([28.0, 38.0, 62.0], dtype=np.float32)
            sky_bot = np.array([66.0, 64.0, 86.0], dtype=np.float32)
        else:
            sky_top = np.array([10.0, 14.0, 24.0], dtype=np.float32)
            sky_bot = np.array([22.0, 28.0, 42.0], dtype=np.float32)

        sky = sky_top * (1.0 - y_lin[..., None]) + sky_bot * y_lin[..., None]
        img[: sky.shape[0], :, :] = sky

        if camera_role == "front" and horizon_y > 40:
            # Distant campus facade silhouette & warm windows
            bldg_top = max(24, horizon_y - 95)
            bldg_color = (
                np.array([62.0, 66.0, 74.0], dtype=np.float32)
                if lighting == "day"
                else np.array([34.0, 38.0, 48.0], dtype=np.float32)
                if lighting == "dusk"
                else np.array([18.0, 22.0, 30.0], dtype=np.float32)
            )
            img[bldg_top:horizon_y, 70:440] = bldg_color
            img[bldg_top + 18 : horizon_y, 520:960] = bldg_color * 0.92
            img[bldg_top + 8 : horizon_y, 1020:1240] = bldg_color * 1.06

            # Warm lit campus windows in dusk/night, subtle dark glass in day
            win_col = (
                np.array([96.0, 110.0, 124.0], dtype=np.float32)
                if lighting == "day"
                else np.array([196.0, 164.0, 104.0], dtype=np.float32)
                if lighting == "dusk"
                else np.array([180.0, 148.0, 88.0], dtype=np.float32)
            )
            for bx0, bx1, top_y in ((95, 420, bldg_top + 16), (545, 935, bldg_top + 32), (1040, 1220, bldg_top + 22)):
                for wy in range(top_y, horizon_y - 16, 22):
                    for wx in range(bx0, bx1 - 24, 34):
                        if lighting == "day" or rng.random() > 0.35:
                            img[wy : wy + 12, wx : wx + 20] = win_col * (0.88 + 0.24 * float(rng.random()))

            # Distant snowy curb berm along horizon
            curb_y0 = max(0, horizon_y - 8)
            curb_y1 = min(h, horizon_y + 12)
            curb_col = (
                np.array([164.0, 170.0, 178.0], dtype=np.float32)
                if lighting == "day"
                else np.array([92.0, 102.0, 118.0], dtype=np.float32)
                if lighting == "dusk"
                else np.array([52.0, 58.0, 70.0], dtype=np.float32)
            )
            img[curb_y0:curb_y1, :] = curb_col

            # Streetlamp glow poles in dusk/night
            if lighting in ("dusk", "night"):
                yy, xx = np.ogrid[:h, :w]
                for lx in (240, 640, 1040):
                    ly = max(24, horizon_y - 78)
                    dist2 = (xx - lx) ** 2 + (yy - ly) ** 2
                    glow = np.exp(-dist2 / (2.0 * 32.0 * 32.0)).astype(np.float32)
                    img += glow[..., None] * np.array([125.0, 102.0, 64.0], dtype=np.float32)

        # 2. Perspective dark wet cobblestone paving stones
        brick_l = 0.24
        brick_w = 0.14
        row_idx = np.floor(fwd_m / brick_w).astype(np.int32)
        stagger = (row_idx & 1).astype(np.float32) * (brick_l * 0.5)
        col_idx = np.floor((lat_m + stagger) / brick_l).astype(np.int32)

        local_u = ((lat_m + stagger) / brick_l) - col_idx
        local_v = (fwd_m / brick_w) - row_idx

        # Grout lines between bricks
        grout = (local_u < 0.08) | (local_u > 0.92) | (local_v < 0.10) | (local_v > 0.90)

        # Deterministic per-brick slate color variation
        brick_hash = ((row_idx * 73856093) ^ (col_idx * 19349663)) & 0xFF
        brick_shade = (brick_hash.astype(np.float32) / 255.0 - 0.5) * 16.0

        # Fine stone surface micro-grain
        stone_noise = rng.normal(0.0, 4.5, size=(h, w)).astype(np.float32)

        if lighting == "day":
            base_rgb = np.array([68.0, 72.0, 79.0], dtype=np.float32)
            grout_rgb = np.array([36.0, 39.0, 45.0], dtype=np.float32)
        elif lighting == "dusk":
            base_rgb = np.array([46.0, 51.0, 63.0], dtype=np.float32)
            grout_rgb = np.array([22.0, 25.0, 34.0], dtype=np.float32)
        else:
            base_rgb = np.array([30.0, 34.0, 42.0], dtype=np.float32)
            grout_rgb = np.array([14.0, 16.0, 22.0], dtype=np.float32)

        ground = np.empty((h, w, 3), dtype=np.float32)
        for ch in range(3):
            c = np.where(grout, grout_rgb[ch], base_rgb[ch] + brick_shade) + stone_noise
            ground[:, :, ch] = c

        # Subtle wet pavement sheen along center-forward view
        wet_sheen = np.exp(-((lat_m / 2.6) ** 2)) * np.exp(-(((fwd_m - 3.0) / 3.5) ** 2))
        sheen_strength = 9.0 if lighting == "day" else 8.0 if lighting == "dusk" else 6.0
        ground += wet_sheen[..., None] * np.array([sheen_strength * 0.85, sheen_strength * 0.95, sheen_strength * 1.1], dtype=np.float32)

        # Robot LED work headlight cone at dusk/night
        if lighting == "night":
            beam = np.exp(-((lat_m / (0.65 + 0.36 * fwd_m)) ** 2)) * np.exp(-(((fwd_m - 2.3) / 3.2) ** 2))
            ground += beam[..., None] * np.array([26.0, 28.0, 30.0], dtype=np.float32)
        elif lighting == "dusk":
            beam = np.exp(-((lat_m / (0.8 + 0.38 * fwd_m)) ** 2)) * np.exp(-(((fwd_m - 2.4) / 3.5) ** 2))
            ground += beam[..., None] * np.array([10.0, 11.0, 12.0], dtype=np.float32)

        # Gentle distance darkening / atmospheric perspective
        dist_fade = np.clip(1.0 - (fwd_m / 24.0) * 0.25, 0.72, 1.0)
        ground *= dist_fade[..., None]

        img = np.where(valid[..., None], ground, img)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_campus_hall_bg(self, camera_role: str, lighting: str) -> np.ndarray:
        rng = np.random.default_rng(_stable_seed(self.seed, "bg", "campus_hall", camera_role, lighting))
        fwd_m, lat_m, valid, horizon_y = self._build_ground_coords(camera_role)
        h, w = FRAME_HEIGHT, FRAME_WIDTH
        img = np.zeros((h, w, 3), dtype=np.float32)

        scale = np.array(_LIGHTING_SCALE.get(lighting, (1.0, 1.0, 1.0)), dtype=np.float32)

        # 1. Indoor campus atrium wall, glazing & baseboard above horizon
        if camera_role == "front" and horizon_y > 20:
            wall_col = np.array([176.0, 178.0, 182.0], dtype=np.float32) * scale
            glass_col = (
                np.array([168.0, 190.0, 208.0], dtype=np.float32)
                if lighting == "day"
                else np.array([76.0, 88.0, 114.0], dtype=np.float32)
                if lighting == "dusk"
                else np.array([34.0, 42.0, 58.0], dtype=np.float32)
            )
            img[:horizon_y, :] = wall_col
            # Panoramic campus windows
            for gx0 in (90, 390, 690, 990):
                img[18 : max(24, horizon_y - 26), gx0 : gx0 + 230] = glass_col
                # Mullion frame
                img[18 : max(24, horizon_y - 26), gx0 : gx0 + 8] = wall_col * 0.55
                img[18 : max(24, horizon_y - 26), gx0 + 222 : gx0 + 230] = wall_col * 0.55
            # Dark aluminum baseboard along wall-floor junction
            bb_y0 = max(0, horizon_y - 12)
            img[bb_y0 : min(h, horizon_y + 4), :] = np.array([84.0, 88.0, 96.0], dtype=np.float32) * scale

        # 2. Perspective polished light beige/grey porcelain floor tiles (0.60 x 0.60 m, realistic 4 mm grout)
        tile_m = 0.60
        ti = np.floor(fwd_m / tile_m).astype(np.int32)
        tj = np.floor(lat_m / tile_m).astype(np.int32)
        lu = (lat_m / tile_m) - tj
        lv = (fwd_m / tile_m) - ti

        grout = (lu < 0.0065) | (lu > 0.9935) | (lv < 0.0065) | (lv > 0.9935)
        tile_hash = ((ti * 83492791) ^ (tj * 297121507)) & 0xFF
        tile_var = (tile_hash.astype(np.float32) / 255.0 - 0.5) * 6.0
        fine_grain = rng.normal(0.0, 1.8, size=(h, w)).astype(np.float32)

        tile_base = np.array([204.0, 199.0, 191.0], dtype=np.float32) * scale
        grout_base = np.array([178.0, 174.0, 168.0], dtype=np.float32) * scale

        ground = np.empty((h, w, 3), dtype=np.float32)
        for ch in range(3):
            ground[:, :, ch] = np.where(grout, grout_base[ch], tile_base[ch] + tile_var) + fine_grain

        # Subtle overhead atrium light reflections on polished tiles
        for cx_ref in (-1.6, 0.0, 1.6):
            band = np.exp(-(((lat_m - cx_ref) / 0.75) ** 2)) * np.exp(-(((fwd_m - 3.6) / 4.0) ** 2))
            ground += band[..., None] * (np.array([12.0, 12.0, 13.0], dtype=np.float32) * scale)

        # Gentle ambient occlusion toward far wall
        dist_fade = np.clip(1.0 - (fwd_m / 26.0) * 0.14, 0.84, 1.0)
        ground *= dist_fade[..., None]

        img = np.where(valid[..., None], ground, img)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _get_background(self, site_id: str, camera_role: str, lighting: str) -> np.ndarray:
        key = (site_id, camera_role, lighting)
        cached = self._bg_cache.get(key)
        if cached is not None:
            return cached.copy()
        if site_id == "campus_hall":
            bg = self._render_campus_hall_bg(camera_role, lighting)
        else:
            bg = self._render_street_plaza_bg(camera_role, lighting)
        self._bg_cache[key] = bg
        return bg.copy()

    def _project_world_to_image(
        self,
        forward_m: float,
        lateral_m: float,
        camera_role: str,
    ) -> tuple[int, int, float] | None:
        """Project a ground point (forward_m, lateral_m) to (u, v, px_per_meter)."""
        geom = self._camera_geom(camera_role)
        min_fwd = 0.18 if camera_role == "floor" else 0.35
        if forward_m < min_fwd or forward_m > 12.0:
            return None
        w, h = FRAME_WIDTH, FRAME_HEIGHT
        fx = (w * 0.5) / math.tan(geom["hfov_rad"] * 0.5)
        cx, cy = w * 0.5, h * 0.5
        pitch = geom["pitch_rad"]
        cam_z = geom["cam_z"]

        cos_p = math.cos(pitch)
        sin_p = math.sin(pitch)
        # Inverse of ground projection: world point (fwd, lat, -cam_z)
        cam_x = -lateral_m
        cam_y = cam_z * cos_p - forward_m * sin_p
        cam_z_depth = forward_m * cos_p + cam_z * sin_p
        if cam_z_depth <= 0.2:
            return None

        u = cx + fx * (cam_x / cam_z_depth)
        v = cy + fx * (cam_y / cam_z_depth)
        if u < -120 or u > w + 120 or v < geom["horizon_y"] - 10 or v > h + 90:
            return None
        px_per_m = fx / cam_z_depth
        return (int(round(u)), int(round(v)), float(px_per_m))

    def _resolve_target_placements(
        self,
        targets: list[dict[str, Any]],
        camera_role: str,
        robot_pose: tuple[float, float, float] | None,
    ) -> list[tuple[dict[str, Any], int, int, float]]:
        """Map target descriptors to screen positions (u, v, scale_px_per_m)."""
        placements: list[tuple[dict[str, Any], int, int, float]] = []
        n = len(targets)

        for idx, t in enumerate(targets):
            if "u" in t and "v" in t:
                u = int(round(float(t["u"]) * FRAME_WIDTH if float(t["u"]) <= 1.0 else float(t["u"])))
                v = int(round(float(t["v"]) * FRAME_HEIGHT if float(t["v"]) <= 1.0 else float(t["v"])))
                scale = float(t.get("scale_px", 210.0))
                placements.append((t, u, v, scale))
                continue

            if robot_pose is not None and "x" in t and "y" in t:
                rx, ry, yaw_deg = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
                dx = float(t["x"]) - rx
                dy = float(t["y"]) - ry
                rad = math.radians(yaw_deg)
                cam_mount_x = 0.90 if camera_role == "floor" else 0.48
                fwd = dx * math.cos(rad) + dy * math.sin(rad) - cam_mount_x
                lat = -dx * math.sin(rad) + dy * math.cos(rad)
                proj = self._project_world_to_image(fwd, lat, camera_role)
                if proj is not None:
                    u, v, px_per_m = proj
                    if 40 <= u <= FRAME_WIDTH - 40 and 40 <= v <= FRAME_HEIGHT - 20:
                        placements.append((t, u, v, px_per_m))
                continue

            # Deterministic centered foreground layout when robot_pose is not provided
            if camera_role == "floor":
                if n == 1:
                    fwd, lat = 0.52, 0.0
                else:
                    col = idx % 3
                    row = idx // 3
                    lat_offsets = (0.0, -0.26, 0.26) if n == 3 else (-0.24, 0.24, 0.0)
                    lat = lat_offsets[col] if n != 2 else (-0.24 if idx == 0 else 0.24)
                    fwd = 0.46 + row * 0.20 + (0.08 if col == 0 and n == 3 else 0.0)
            else:
                if n == 1:
                    fwd, lat = 2.65, 0.0
                else:
                    # Spread neatly across foreground without overlapping
                    col = idx % 3
                    row = idx // 3
                    lat_offsets = (0.0, -0.82, 0.82) if n == 3 else (-0.65, 0.65, 0.0)
                    lat = lat_offsets[col] if n != 2 else (-0.62 if idx == 0 else 0.62)
                    fwd = 2.25 + row * 1.05 + (0.28 if col == 0 and n == 3 else 0.0)

            proj = self._project_world_to_image(fwd, lat, camera_role)
            if proj is not None:
                placements.append((t, proj[0], proj[1], proj[2]))

        # Painter's algorithm: draw farther (higher in image / smaller v) objects first
        placements.sort(key=lambda item: item[2])
        return placements

    def _make_organic_mask(
        self,
        rx: int,
        ry: int,
        rng: np.random.Generator,
        lobes: int = 5,
        wobble: float = 0.18,
    ) -> np.ndarray:
        pad = 24
        mw = max(16, 2 * rx + 2 * pad)
        mh = max(16, 2 * ry + 2 * pad)
        cy, cx = mh * 0.5, mw * 0.5
        yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
        dx = (xx - cx) / max(1.0, float(rx))
        dy = (yy - cy) / max(1.0, float(ry))
        r = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)

        mod = np.ones_like(theta)
        for k in range(2, 2 + lobes):
            amp = float(rng.uniform(0.03, wobble / max(1.0, k * 0.55)))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            mod += amp * np.cos(k * theta + phase)

        dist = r / np.maximum(0.45, mod)
        alpha = np.clip((1.05 - dist) / 0.22, 0.0, 1.0)
        return alpha

    def _blend_patch(
        self,
        img: np.ndarray,
        patch_rgb: np.ndarray,
        alpha: np.ndarray,
        cx: int,
        cy: int,
    ) -> None:
        ph, pw = alpha.shape
        x0 = cx - pw // 2
        y0 = cy - ph // 2
        x1 = x0 + pw
        y1 = y0 + ph

        ix0 = max(0, x0)
        iy0 = max(0, y0)
        ix1 = min(FRAME_WIDTH, x1)
        iy1 = min(FRAME_HEIGHT, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return

        px0 = ix0 - x0
        py0 = iy0 - y0
        px1 = px0 + (ix1 - ix0)
        py1 = py0 + (iy1 - iy0)

        a = alpha[py0:py1, px0:px1, None]
        dst = img[iy0:iy1, ix0:ix1].astype(np.float32)
        src = patch_rgb[py0:py1, px0:px1].astype(np.float32)
        out = dst * (1.0 - a) + src * a
        img[iy0:iy1, ix0:ix1] = np.clip(out, 0, 255).astype(np.uint8)

    def _draw_dry_snow(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        radius_m: float,
        px_per_m: float,
        lighting: str,
        rng: np.random.Generator,
    ) -> None:
        rx = int(np.clip(radius_m * px_per_m * 0.58, 70, 240))
        ry = int(np.clip(rx * 0.48, 36, 125))
        alpha = self._make_organic_mask(rx, ry, rng, lobes=5, wobble=0.18)
        mh, mw = alpha.shape

        # 3D mound shading (bright upper crest, subtle cool shade along lower edge)
        yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
        ny = (yy - mh * 0.45) / max(1.0, float(ry))
        nx = (xx - mw * 0.5) / max(1.0, float(rx))
        dome = np.clip(1.0 - 0.12 * ny - 0.08 * (nx * nx + ny * ny), 0.78, 1.06)

        # In-focus crisp sparkling fresh snow crystal micro-texture
        grain = rng.normal(0.0, 11.5, size=(mh, mw)).astype(np.float32)
        sparkle = (rng.random((mh, mw)) > 0.965).astype(np.float32) * 18.0

        if lighting == "day":
            base = np.array([242.0, 244.0, 249.0], dtype=np.float32)
        elif lighting == "dusk":
            base = np.array([204.0, 210.0, 222.0], dtype=np.float32)
        else:
            base = np.array([196.0, 200.0, 210.0], dtype=np.float32)

        patch = np.empty((mh, mw, 3), dtype=np.float32)
        for ch in range(3):
            patch[:, :, ch] = base[ch] * dome + grain + sparkle
        patch = np.clip(patch, 0, 255)
        self._blend_patch(img, patch, alpha * 0.97, cx, cy)

    def _draw_wet_snow(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        radius_m: float,
        px_per_m: float,
        lighting: str,
        rng: np.random.Generator,
    ) -> None:
        rx = int(np.clip(radius_m * px_per_m * 0.56, 68, 230))
        ry = int(np.clip(rx * 0.46, 36, 120))
        alpha = self._make_organic_mask(rx, ry, rng, lobes=6, wobble=0.22)
        mh, mw = alpha.shape

        # Dark wet rim around heavy slush
        rim_alpha = cv2.dilate(alpha, np.ones((11, 11), np.uint8)) * 0.35
        dark_rim = np.full((mh, mw, 3), 24.0 if lighting != "day" else 38.0, dtype=np.float32)
        self._blend_patch(img, dark_rim, rim_alpha, cx, cy + 4)

        # Coarse lumpy slushy texture (low-freq clumps + dark slush speckles)
        coarse_h, coarse_w = max(4, mh // 8), max(4, mw // 8)
        clumps = cv2.resize(
            rng.normal(0.0, 18.0, size=(coarse_h, coarse_w)).astype(np.float32),
            (mw, mh),
            interpolation=cv2.INTER_CUBIC,
        )
        speckles = (rng.random((mh, mw)) < 0.08).astype(np.float32) * (-32.0)
        fine = rng.normal(0.0, 7.5, size=(mh, mw)).astype(np.float32)

        if lighting == "day":
            base = np.array([144.0, 154.0, 170.0], dtype=np.float32)
        elif lighting == "dusk":
            base = np.array([112.0, 122.0, 140.0], dtype=np.float32)
        else:
            base = np.array([104.0, 114.0, 130.0], dtype=np.float32)

        patch = np.empty((mh, mw, 3), dtype=np.float32)
        for ch in range(3):
            patch[:, :, ch] = base[ch] + clumps + speckles + fine
        patch = np.clip(patch, 0, 255)
        self._blend_patch(img, patch, alpha * 0.94, cx, cy)

    def _draw_ice_patch(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        radius_m: float,
        px_per_m: float,
        lighting: str,
        rng: np.random.Generator,
    ) -> None:
        rx = int(np.clip(radius_m * px_per_m * 0.54, 64, 210))
        ry = int(np.clip(rx * 0.42, 30, 100))
        alpha = self._make_organic_mask(rx, ry, rng, lobes=5, wobble=0.20)
        mh, mw = alpha.shape

        yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
        # Diagonal glossy specular highlight streaks on glazed cyan-blue ice
        diag1 = np.exp(-((((xx - mw * 0.42) * 0.5 + (yy - mh * 0.48) * 1.1) / max(8.0, ry * 0.28)) ** 2))
        diag2 = np.exp(-((((xx - mw * 0.65) * 0.45 + (yy - mh * 0.56) * 1.0) / max(6.0, ry * 0.22)) ** 2))
        glint = np.clip(diag1 * 0.85 + diag2 * 0.65, 0.0, 1.0)

        if lighting == "day":
            base = np.array([86.0, 168.0, 218.0], dtype=np.float32)
            spec = np.array([198.0, 236.0, 252.0], dtype=np.float32)
        elif lighting == "dusk":
            base = np.array([64.0, 138.0, 192.0], dtype=np.float32)
            spec = np.array([164.0, 212.0, 240.0], dtype=np.float32)
        else:
            base = np.array([58.0, 128.0, 180.0], dtype=np.float32)
            spec = np.array([154.0, 204.0, 234.0], dtype=np.float32)

        patch = base[None, None, :] * (1.0 - glint[..., None] * 0.65) + spec[None, None, :] * (glint[..., None] * 0.65)
        patch += rng.normal(0.0, 2.5, size=(mh, mw, 3)).astype(np.float32)

        # Subtle white crystalline hairline cracks
        patch_u8 = np.clip(patch, 0, 255).astype(np.uint8)
        for _ in range(3):
            p1 = (int(rng.integers(mw // 4, 3 * mw // 4)), int(rng.integers(mh // 3, 2 * mh // 3)))
            p2 = (p1[0] + int(rng.integers(-rx // 2, rx // 2)), p1[1] + int(rng.integers(-ry // 3, ry // 3)))
            cv2.line(patch_u8, p1, p2, (205, 238, 252), 1, cv2.LINE_AA)

        self._blend_patch(img, patch_u8.astype(np.float32), alpha * 0.84, cx, cy)

    def _draw_traffic_cone(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        px_per_m: float,
        lighting: str,
        rng: np.random.Generator,
    ) -> None:
        # Optional small snow apron beneath cone
        self._draw_dry_snow(img, cx, cy + 12, 0.32, px_per_m * 0.55, lighting, rng)

        cone_h = int(np.clip(0.68 * px_per_m, 78, 210))
        cone_w = int(np.clip(cone_h * 0.56, 44, 125))
        scale = np.array(_LIGHTING_SCALE.get(lighting, (1.0, 1.0, 1.0)), dtype=np.float32)
        # Headlights illuminate cone strongly at night
        cone_boost = 1.28 if lighting == "night" else 1.12 if lighting == "dusk" else 1.0

        # Cast shadow
        shadow_pts = np.array(
            [[cx - cone_w // 2, cy], [cx + cone_w // 2, cy], [cx + cone_w, cy + cone_h // 5], [cx, cy + cone_h // 5]],
            dtype=np.int32,
        )
        overlay = img.copy()
        cv2.fillPoly(overlay, [shadow_pts], (18, 20, 26))
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0.0, dst=img)

        # Dark weighted rubber square base
        base_pts = np.array(
            [
                [cx - int(cone_w * 0.62), cy - 4],
                [cx + int(cone_w * 0.62), cy - 4],
                [cx + int(cone_w * 0.72), cy + int(cone_h * 0.10)],
                [cx - int(cone_w * 0.72), cy + int(cone_h * 0.10)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [base_pts], (32, 34, 38))

        # Safety orange tapered cone body
        top_w = max(8, int(cone_w * 0.18))
        bot_w = int(cone_w * 0.48)
        top_y = cy - cone_h
        body_pts = np.array(
            [
                [cx - top_w // 2, top_y],
                [cx + top_w // 2, top_y],
                [cx + bot_w, cy],
                [cx - bot_w, cy],
            ],
            dtype=np.int32,
        )
        orange = np.clip(np.array([248.0, 92.0, 18.0], dtype=np.float32) * scale * cone_boost, 0, 255)
        cv2.fillPoly(img, [body_pts], tuple(int(c) for c in orange))

        # 3D right-side shading on cone
        shade_pts = np.array(
            [
                [cx + 1, top_y],
                [cx + top_w // 2, top_y],
                [cx + bot_w, cy],
                [cx + 2, cy],
            ],
            dtype=np.int32,
        )
        dark_orange = np.clip(orange * 0.78, 0, 255)
        cv2.fillPoly(img, [shade_pts], tuple(int(c) for c in dark_orange))

        # Two bright retroreflective white stripes
        stripe_col = (242, 245, 248) if lighting != "dusk" else (228, 232, 240)
        for frac0, frac1 in ((0.24, 0.38), (0.50, 0.63)):
            sy0 = int(top_y + cone_h * frac0)
            sy1 = int(top_y + cone_h * frac1)
            hw0 = int((top_w * 0.5) + (bot_w - top_w * 0.5) * frac0)
            hw1 = int((top_w * 0.5) + (bot_w - top_w * 0.5) * frac1)
            s_pts = np.array(
                [[cx - hw0, sy0], [cx + hw0, sy0], [cx + hw1, sy1], [cx - hw1, sy1]],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [s_pts], stripe_col)

    def _draw_backpack(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        px_per_m: float,
        lighting: str,
    ) -> None:
        bp_h = int(np.clip(0.52 * px_per_m, 72, 175))
        bp_w = int(np.clip(bp_h * 0.78, 56, 145))
        scale = np.array(_LIGHTING_SCALE.get(lighting, (1.0, 1.0, 1.0)), dtype=np.float32)

        # Soft floor contact shadow
        overlay = img.copy()
        cv2.ellipse(overlay, (cx + 6, cy + 4), (int(bp_w * 0.62), int(bp_h * 0.16)), 0, 0, 360, (42, 44, 48), -1)
        cv2.addWeighted(overlay, 0.42, img, 0.58, 0.0, dst=img)

        # Curved shoulder straps resting beside backpack
        strap_col = tuple(int(c) for c in np.clip(np.array([28.0, 32.0, 44.0]) * scale, 12, 255))
        cv2.ellipse(img, (cx - int(bp_w * 0.48), cy - int(bp_h * 0.14)), (int(bp_w * 0.24), int(bp_h * 0.12)), 20, 0, 240, strap_col, max(4, bp_w // 14), cv2.LINE_AA)
        cv2.ellipse(img, (cx + int(bp_w * 0.48), cy - int(bp_h * 0.14)), (int(bp_w * 0.24), int(bp_h * 0.12)), -20, -60, 180, strap_col, max(4, bp_w // 14), cv2.LINE_AA)

        # Main navy-charcoal 3D fabric body (rounded arch top + rectangular base)
        body_col = tuple(int(c) for c in np.clip(np.array([34.0, 44.0, 68.0]) * scale, 16, 255))
        pocket_col = tuple(int(c) for c in np.clip(np.array([46.0, 58.0, 86.0]) * scale, 20, 255))
        top_y = cy - bp_h
        cv2.rectangle(img, (cx - bp_w // 2, top_y + bp_h // 3), (cx + bp_w // 2, cy), body_col, -1)
        cv2.ellipse(img, (cx, top_y + bp_h // 3), (bp_w // 2, bp_h // 3), 0, 180, 360, body_col, -1)

        # Top haul handle
        cv2.ellipse(img, (cx, top_y + 2), (bp_w // 6, bp_h // 10), 0, 180, 360, strap_col, max(3, bp_w // 18), cv2.LINE_AA)

        # Front zippered pouch + bright metallic zipper + orange reflective tag
        px0, py0 = cx - int(bp_w * 0.36), cy - int(bp_h * 0.50)
        px1, py1 = cx + int(bp_w * 0.36), cy - int(bp_h * 0.08)
        cv2.rectangle(img, (px0, py0), (px1, py1), pocket_col, -1)
        cv2.rectangle(img, (px0, py0), (px1, py1), (20, 24, 34), 2)
        zip_col = tuple(int(c) for c in np.clip(np.array([198.0, 204.0, 212.0]) * scale, 90, 255))
        cv2.line(img, (px0 + 4, py0 + 10), (px1 - 4, py0 + 10), zip_col, 2, cv2.LINE_AA)

        # Red-orange woven brand/safety reflector patch
        tag_col = tuple(int(c) for c in np.clip(np.array([224.0, 82.0, 44.0]) * scale, 80, 255))
        cv2.rectangle(img, (cx - bp_w // 8, top_y + int(bp_h * 0.24)), (cx + bp_w // 8, top_y + int(bp_h * 0.36)), tag_col, -1)

    def _draw_wet_hazard(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        radius_m: float,
        px_per_m: float,
        lighting: str,
        rng: np.random.Generator,
    ) -> None:
        rx = int(np.clip(radius_m * px_per_m * 0.85, 68, 210))
        ry = int(np.clip(rx * 0.38, 26, 86))
        alpha = self._make_organic_mask(rx, ry, rng, lobes=6, wobble=0.22)
        mh, mw = alpha.shape
        scale = np.array(_LIGHTING_SCALE.get(lighting, (1.0, 1.0, 1.0)), dtype=np.float32)

        # Smooth glossy dark slate-blue meltwater puddle
        base = np.array([96.0, 114.0, 134.0], dtype=np.float32) * scale

        # Smooth overhead ceiling-light reflection pools inside puddle
        yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
        refl1 = np.exp(-(((xx - mw * 0.38) / max(10.0, rx * 0.30)) ** 2) - (((yy - mh * 0.44) / max(5.0, ry * 0.22)) ** 2))
        refl2 = np.exp(-(((xx - mw * 0.64) / max(8.0, rx * 0.22)) ** 2) - (((yy - mh * 0.54) / max(4.0, ry * 0.18)) ** 2))
        refl = np.clip(refl1 * 0.82 + refl2 * 0.68, 0.0, 1.0)
        spec_col = np.array([218.0, 226.0, 236.0], dtype=np.float32) * scale

        patch = base[None, None, :] * (1.0 - refl[..., None] * 0.72) + spec_col[None, None, :] * (refl[..., None] * 0.72)
        # Subtle dark wet meniscus border
        edge = (alpha > 0.12) & (alpha < 0.75)
        patch[edge] *= 0.84

        self._blend_patch(img, patch, alpha * 0.82, cx, cy)

    def _draw_dry_trash(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        radius_m: float,
        px_per_m: float,
        lighting: str,
        rng: np.random.Generator,
        label: str = "",
    ) -> None:
        spread = int(np.clip(radius_m * px_per_m * 0.75, 48, 145))
        scale = np.array(_LIGHTING_SCALE.get(lighting, (1.0, 1.0, 1.0)), dtype=np.float32)

        def _sc(r: float, g: float, b: float) -> tuple[int, int, int]:
            c = np.clip(np.array([r, g, b], dtype=np.float32) * scale, 0, 255)
            return (int(c[0]), int(c[1]), int(c[2]))

        # 1. Scattered coffee grounds / dry sand & crumbs (high-frequency warm brown granules)
        n_crumbs = int(rng.integers(55, 95))
        for _ in range(n_crumbs):
            px = int(cx + rng.normal(0.0, spread * 0.42))
            py = int(cy + rng.normal(0.0, spread * 0.22))
            rad = int(rng.integers(2, 6))
            col = _sc(float(rng.uniform(72, 128)), float(rng.uniform(48, 86)), float(rng.uniform(28, 52)))
            cv2.circle(img, (px, py), rad, col, -1)

        # 2. Crumpled paper wads / leaflets with dark crease lines
        n_papers = int(rng.integers(3, 6))
        for i in range(n_papers):
            px = int(cx + rng.uniform(-spread * 0.62, spread * 0.62))
            py = int(cy + rng.uniform(-spread * 0.26, spread * 0.26))
            pr = int(rng.uniform(14, 28))
            angles = np.linspace(0, 2 * math.pi, 7, endpoint=False) + float(rng.uniform(0, 1.0))
            pts = np.array(
                [
                    [
                        int(px + pr * float(rng.uniform(0.65, 1.15)) * math.cos(a)),
                        int(py + pr * 0.65 * float(rng.uniform(0.65, 1.15)) * math.sin(a)),
                    ]
                    for a in angles
                ],
                dtype=np.int32,
            )
            paper_col = _sc(235, 224, 196) if (i % 2 == 0) else _sc(238, 196, 118)
            cv2.fillPoly(img, [pts], paper_col)
            cv2.polylines(img, [pts], True, _sc(110, 96, 78), 1, cv2.LINE_AA)
            cv2.line(img, tuple(pts[0]), tuple(pts[3]), _sc(132, 118, 96), 1, cv2.LINE_AA)

        # 3. Tipped disposable kraft coffee cup or crushed plastic bottle
        cup_x = int(cx + rng.uniform(-spread * 0.25, spread * 0.28))
        cup_y = int(cy + rng.uniform(-spread * 0.12, spread * 0.12))
        if "бутыл" in label.lower() or rng.random() < 0.35:
            # Crushed bottle with green/blue cap & label
            cv2.ellipse(img, (cup_x, cup_y), (28, 12), 14, 0, 360, _sc(142, 196, 178), -1)
            cv2.ellipse(img, (cup_x, cup_y), (12, 10), 14, 0, 360, _sc(52, 152, 116), -1)
            cv2.circle(img, (cup_x + 28, cup_y + 7), 6, _sc(42, 126, 98), -1)
        else:
            # Kraft paper coffee cup on its side with dark brown sleeve
            cup_pts = np.array(
                [
                    [cup_x - 24, cup_y - 12],
                    [cup_x + 20, cup_y - 9],
                    [cup_x + 20, cup_y + 11],
                    [cup_x - 24, cup_y + 14],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [cup_pts], _sc(184, 134, 82))
            cv2.rectangle(img, (cup_x - 10, cup_y - 11), (cup_x + 8, cup_y + 12), _sc(92, 58, 34), -1)
            cv2.ellipse(img, (cup_x - 24, cup_y + 1), (5, 13), 0, 0, 360, _sc(232, 232, 228), -1)

    def _draw_pedestrian(
        self,
        img: np.ndarray,
        site_id: str,
        lighting: str,
    ) -> None:
        scale = np.array(_LIGHTING_SCALE.get(lighting, (1.0, 1.0, 1.0)), dtype=np.float32)

        def _sc(r: float, g: float, b: float) -> tuple[int, int, int]:
            c = np.clip(np.array([r, g, b], dtype=np.float32) * scale, 0, 255)
            return (int(c[0]), int(c[1]), int(c[2]))

        cx, foot_y = int(FRAME_WIDTH * 0.52), int(FRAME_HEIGHT * 0.62)
        # Contact shadow
        overlay = img.copy()
        cv2.ellipse(overlay, (cx, foot_y + 6), (56, 14), 0, 0, 360, (16, 18, 22), -1)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0.0, dst=img)

        # Legs & boots
        leg_col = _sc(38, 44, 56)
        cv2.rectangle(img, (cx - 26, foot_y - 115), (cx - 6, foot_y), leg_col, -1)
        cv2.rectangle(img, (cx + 6, foot_y - 115), (cx + 26, foot_y), leg_col, -1)
        cv2.ellipse(img, (cx - 16, foot_y), (16, 8), 0, 0, 360, _sc(24, 24, 28), -1)
        cv2.ellipse(img, (cx + 16, foot_y), (16, 8), 0, 0, 360, _sc(24, 24, 28), -1)

        # Winter parka or indoor jacket
        coat_col = _sc(48, 86, 98) if site_id == "street_plaza" else _sc(72, 92, 118)
        cv2.rectangle(img, (cx - 42, foot_y - 235), (cx + 42, foot_y - 108), coat_col, -1)
        # Arms
        cv2.rectangle(img, (cx - 58, foot_y - 225), (cx - 40, foot_y - 135), coat_col, -1)
        cv2.rectangle(img, (cx + 40, foot_y - 225), (cx + 58, foot_y - 135), coat_col, -1)
        # Head + winter beanie
        cv2.circle(img, (cx, foot_y - 262), 24, _sc(204, 174, 152), -1)
        if site_id == "street_plaza":
            cv2.ellipse(img, (cx, foot_y - 270), (25, 16), 0, 180, 360, _sc(64, 72, 86), -1)

    def _get_occlusion_field(self, variant_seed: int) -> np.ndarray:
        cached = self._occlusion_field_cache.get(variant_seed)
        if cached is not None:
            return cached

        rng = np.random.default_rng(variant_seed)
        # Build smooth low-res field emphasizing lens edges/corners + organic wet-snow splatters
        sh, sw = 90, 160
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        nx = (xx / (sw - 1)) * 2.0 - 1.0
        ny = (yy / (sh - 1)) * 2.0 - 1.0

        # Radial edge priority (wet snow splatters stick first to visor edges and corners)
        edge_bias = np.sqrt((nx * 0.92) ** 2 + (ny * 1.05) ** 2)
        field = edge_bias * 0.58

        # Add 8 smooth organic snow clump lobes
        for _ in range(8):
            lx = float(rng.uniform(-0.95, 0.95))
            ly = float(rng.uniform(-0.95, 0.95))
            # Bias lobes slightly toward top/sides
            if abs(lx) < 0.35 and abs(ly) < 0.35:
                ly = -0.55 if ly < 0 else 0.55
            sx = float(rng.uniform(0.28, 0.56))
            sy = float(rng.uniform(0.28, 0.56))
            amp = float(rng.uniform(0.32, 0.65))
            field += amp * np.exp(-(((nx - lx) / sx) ** 2 + ((ny - ly) / sy) ** 2))

        noise = cv2.GaussianBlur(rng.normal(0.0, 0.14, size=(sh, sw)).astype(np.float32), (11, 11), 3.0)
        field += noise
        full = cv2.resize(field, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_CUBIC)
        full = cv2.GaussianBlur(full, (31, 31), 10.0)
        self._occlusion_field_cache[variant_seed] = full
        return full

    def _apply_sensor_occlusion(
        self,
        img: np.ndarray,
        sensor_occlusion_pct: float,
        lighting: str,
        seed_key: int,
    ) -> np.ndarray:
        pct = float(np.clip(sensor_occlusion_pct, 0.0, 100.0))
        if pct <= 0.5:
            return img

        field = self._get_occlusion_field(seed_key)
        frac = pct / 100.0
        # Calibrate quantile so the high-opacity defocused snow cover matches pct accurately
        quantile = float(np.clip(1.0 - frac * 1.04, 0.0, 0.995))
        thresh = float(np.quantile(field, quantile))

        # Smooth defocused optical edge transition
        raw_mask = np.clip((field - thresh) / 0.09 + 0.55, 0.0, 1.0).astype(np.float32)
        if pct >= 98.0:
            raw_mask = np.ones_like(raw_mask)
        alpha = cv2.GaussianBlur(raw_mask, (41, 41), 14.0)
        alpha = np.clip(alpha * 0.96, 0.0, 0.97)

        # Heavily defocused scene beneath the translucent halo
        blurred_scene = cv2.GaussianBlur(img, (51, 51), 18.0).astype(np.float32)

        # Bright milky-white wet snow stuck directly to the lens (backlit by headlights at night!)
        if lighting == "day":
            snow_col = np.array([236.0, 241.0, 247.0], dtype=np.float32)
        elif lighting == "dusk":
            snow_col = np.array([198.0, 208.0, 222.0], dtype=np.float32)
        else:
            snow_col = np.array([182.0, 192.0, 206.0], dtype=np.float32)

        # Very gentle broad low-frequency shading (zero sharp high-frequency texture!)
        yy, xx = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
        broad_shade = 1.0 + 0.03 * np.sin(xx / 240.0) * np.cos(yy / 180.0)
        snow_layer = snow_col[None, None, :] * broad_shade[..., None]

        # Blend: original -> defocused halo -> opaque milky-white defocused snow clump
        halo_alpha = np.clip(alpha * 1.35, 0.0, 1.0)[..., None]
        snow_alpha = np.clip((alpha - 0.12) / 0.85, 0.0, 1.0)[..., None]

        base = img.astype(np.float32) * (1.0 - halo_alpha) + blurred_scene * halo_alpha
        out = base * (1.0 - snow_alpha) + snow_layer * snow_alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    def render_frame(
        self,
        site_id: str | None = None,
        camera_role: str = "front",
        lighting: str = "day",
        targets: list[dict[str, Any]] | None = None,
        cleaned: bool = False,
        sensor_occlusion_pct: float = 0.0,
        robot_pose: tuple[float, float, float] | None = None,
        pedestrian_visible: bool = False,
    ) -> np.ndarray:
        """Render a deterministic 720x1280x3 uint8 RGB camera frame."""
        active_site = str(site_id or self.site_id)
        active_cam = "floor" if str(camera_role) == "floor" else "front"
        active_light = str(lighting) if str(lighting) in ("day", "dusk", "night") else "day"

        img = self._get_background(active_site, active_cam, active_light)

        # Subtle freshly-cleared broom/plow tracks on cleaned frames
        if cleaned:
            overlay = img.copy()
            track_col = (56, 60, 68) if active_site == "street_plaza" else (196, 192, 184)
            if active_light == "night":
                track_col = tuple(int(c * 0.55) for c in track_col)
            elif active_light == "dusk":
                track_col = tuple(int(c * 0.72) for c in track_col)
            for offset_x in (-180, -60, 60, 180):
                p0 = (FRAME_WIDTH // 2 + offset_x // 3, int(FRAME_HEIGHT * 0.32))
                p1 = (FRAME_WIDTH // 2 + offset_x * 2, FRAME_HEIGHT - 1)
                cv2.line(overlay, p0, p1, track_col, 14, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.14, img, 0.86, 0.0, dst=img)

        if not cleaned and targets:
            placements = self._resolve_target_placements(targets, active_cam, robot_pose)
            for idx, (target, cx, cy, px_per_m) in enumerate(placements):
                kind = str(target.get("kind", "dry_snow"))
                radius_m = float(target.get("radius_m", 1.0 if active_site == "street_plaza" else 0.4))
                label = str(target.get("label", ""))
                t_rng = np.random.default_rng(
                    _stable_seed(self.seed, active_site, kind, idx, target.get("id", idx))
                )

                if kind == "dry_snow":
                    self._draw_dry_snow(img, cx, cy, radius_m, px_per_m, active_light, t_rng)
                elif kind == "wet_snow":
                    self._draw_wet_snow(img, cx, cy, radius_m, px_per_m, active_light, t_rng)
                elif kind == "ice_patch":
                    self._draw_ice_patch(img, cx, cy, radius_m, px_per_m, active_light, t_rng)
                elif kind == "dry_trash":
                    self._draw_dry_trash(img, cx, cy, radius_m, px_per_m, active_light, t_rng, label=label)
                elif kind == "wet_hazard":
                    self._draw_wet_hazard(img, cx, cy, radius_m, px_per_m, active_light, t_rng)
                elif kind == "large_obstacle":
                    if active_site == "campus_hall":
                        self._draw_backpack(img, cx, cy, px_per_m, active_light)
                    else:
                        self._draw_traffic_cone(img, cx, cy, px_per_m, active_light, t_rng)

        if pedestrian_visible and active_cam == "front":
            self._draw_pedestrian(img, active_site, active_light)

        if float(sensor_occlusion_pct) > 0.0:
            occ_seed = _stable_seed(self.seed, "occlusion_field", active_site)
            img = self._apply_sensor_occlusion(img, float(sensor_occlusion_pct), active_light, occ_seed)

        return img
