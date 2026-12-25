"""Zone 4: Bottom-Right Minimap Stage-1 extractor (full 10 Hz across all 4 map subsystems).

Extracts every 10 fps frame:
  1. Infrastructure raw obs : 22 turrets (no permanent Stage-1 latching), T1-T3 plates (1..5),
                              6 inhibitors (alive vs destroyed clock-gauge)
  2. Champion tracking      : iterative occlusion-peeling + visibility-masked partial NCC
                              (ignoring spectator white camera box) + top-K hypotheses & clusters
  3. Ward candidates        : calibrated icon NCC (stealth / teal stealth / control / farsight)
                              + fog-of-war brightness lift vs 12th-pct dark-fog baseline
  4. Minion waves           : 1D lane-polyline wave clustering isolating the front-most / clash wave
  5. Jungle camps           : 12 camps + 2 scuttles + 2 epic pits
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layout import (
    FOUNTAIN_COORDS,
    HEXGATE_COORDS,
    INHIBITOR_COORDS,
    JUNGLE_CAMP_COORDS,
    LANE_POLYLINES,
    TOWER_COORDS,
    detect_minimap_rect,
)
from .ocr_digits import PROFILES_DIR, DigitReader

CANON_MAP_SZ = 270
SR_UNITS = 15000.0
CHAMP_ICON_SZ = 16       # Inner inscribed square for fast full-map / local unmasked NCC
CHAMP_DISK_SZ = 21       # Circular portrait template for visibility-masked occlusion-peeling
LOCAL_SEARCH_RAD = 30
WARD_TYPE_NAMES = ("stealth", "control", "farsight")


def _build_lane_masks(size: int = CANON_MAP_SZ, thickness: int = 22) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    for lane, pts in LANE_POLYLINES.items():
        m = np.zeros((size, size), dtype=np.uint8)
        arr = np.array([[int(round(x * size)), int(round(y * size))] for x, y in pts], dtype=np.int32)
        cv2.polylines(m, [arr], isClosed=False, color=255, thickness=thickness)
        masks[lane] = m > 0
    return masks


def _polyline_progress(nx: float, ny: float, pts: list[tuple[float, float]]) -> float:
    """Project (nx, ny) onto lane polyline and return normalized progress 0.0 (Blue) -> 1.0 (Red)."""
    seg_lens = [math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:])]
    total = sum(seg_lens) + 1e-6
    best_dist = 1e9
    best_prog = 0.0
    cum = 0.0
    for (x0, y0), (x1, y1), sl in zip(pts[:-1], pts[1:], seg_lens):
        dx, dy = x1 - x0, y1 - y0
        t = max(0.0, min(1.0, ((nx - x0) * dx + (ny - y0) * dy) / (sl * sl + 1e-9)))
        d = math.hypot(nx - (x0 + t * dx), ny - (y0 + t * dy))
        if d < best_dist:
            best_dist = d
            best_prog = (cum + t * sl) / total
        cum += sl
    return round(best_prog, 4)


def _ncc_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    af = af - af.mean()
    bf = bf - bf.mean()
    den = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if den < 1e-5:
        return 0.0
    return float(np.dot(af, bf) / den)


def _to_team_excess(bgr: np.ndarray, side: str, teal: bool = False) -> np.ndarray:
    """Compute background-invariant team-excess signal (handles beige lane vs dark river vs jungle!)."""
    f = bgr.astype(np.float32)
    if teal:
        # Mint/teal stealth ward: high G+B minus R
        return 0.55 * f[:, :, 1] + 0.45 * f[:, :, 0] - f[:, :, 2]
    if side == "blue":
        return f[:, :, 0] - 0.85 * f[:, :, 2]
    return f[:, :, 2] - 0.85 * f[:, :, 0]


def _masked_ncc_bgr(patch: np.ndarray, tmpl: np.ndarray, mask: np.ndarray) -> float:
    """Visibility-masked normalized cross-correlation over BGR pixels where mask is True."""
    if patch.shape != tmpl.shape:
        return -1.0
    vals_p = patch[mask].astype(np.float32).ravel()
    if vals_p.size < 36:
        return -1.0
    vals_t = tmpl[mask].astype(np.float32).ravel()
    vp = vals_p - vals_p.mean()
    vt = vals_t - vals_t.mean()
    den = float(np.linalg.norm(vp) * np.linalg.norm(vt))
    if den < 1e-4:
        return -1.0
    return float(np.dot(vp, vt) / den)


def _plate_team_channel(bgr: np.ndarray, side: str) -> np.ndarray:
    """Extract dominant team color channel (cyan=0.6*B+0.4*G for blue, R for red) as float32."""
    if side == "blue":
        return 0.6 * bgr[:, :, 0].astype(np.float32) + 0.4 * bgr[:, :, 1].astype(np.float32)
    return bgr[:, :, 2].astype(np.float32)


def _norm01_plate(arr: np.ndarray) -> np.ndarray:
    """Percentile contrast-normalize a 7x7 plate digit patch into [0, 1] for L1 stroke-notch scoring."""
    lo = float(np.percentile(arr, 15))
    hi = float(np.percentile(arr, 95))
    return np.clip((arr - lo) / max(32.0, hi - lo), 0.0, 1.0)


def _cluster_lane_dots(dots: list[tuple[float, int]], side: str, max_gap: float = 0.08) -> tuple[float | None, int]:
    """Group (progress, count) minion dots into 1D waves along lane and return front wave (prog, size)."""
    if not dots:
        return None, 0
    dots_s = sorted(dots, key=lambda x: x[0])
    waves: list[list[tuple[float, int]]] = [[dots_s[0]]]
    for d in dots_s[1:]:
        if d[0] - waves[-1][-1][0] <= max_gap:
            waves[-1].append(d)
        else:
            waves.append([d])
    # Filter out lone stray pixels near base when another real wave exists
    real_waves = [w for w in waves if sum(c for _, c in w) >= 2] or waves
    # Front-most wave: highest progress for Blue (pushing toward Red), lowest for Red (pushing toward Blue)
    chosen = real_waves[-1] if side == "blue" else real_waves[0]
    front_p = max(p for p, _ in chosen) if side == "blue" else min(p for p, _ in chosen)
    sz = int(sum(c for _, c in chosen))
    return round(float(front_p), 4), sz


class MinimapZoneExtractor:
    """Full 10 Hz Stage-1 minimap extractor with occlusion-peeling, fog-lift wards, and wave clustering."""

    def __init__(
        self,
        reader: DigitReader,
        dd_dir: Path,
        roster_champ_ids: list[str],
        profile_dir: Path | None = None,
    ) -> None:
        self.reader = reader
        self.dd_dir = dd_dir
        self.roster_champ_ids = roster_champ_ids
        self.profile_dir = profile_dir or PROFILES_DIR

        # Load terrain median & calibrated minimap anchors (fog_dark_v, towers, plates, inhibs, wards)
        med_path = self.profile_dir / "minimap_terrain_median.png"
        self.terrain_med: np.ndarray | None = (
            cv2.resize(cv2.imread(str(med_path)), (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
            if med_path.exists()
            else None
        )
        self.anchors: dict[str, np.ndarray] = {}
        self.fog_dark_v: np.ndarray | None = None
        self.fog_dark_bgr: np.ndarray | None = None
        fd_p = self.profile_dir / "minimap_fog_dark.png"
        if fd_p.exists():
            im_fd = cv2.imread(str(fd_p))
            if im_fd is not None:
                self.fog_dark_bgr = cv2.resize(im_fd, (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
                self.fog_dark_v = cv2.cvtColor(self.fog_dark_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.uint8)
        anc_p = self.profile_dir / "minimap_anchors.npz"
        if anc_p.exists():
            with np.load(str(anc_p)) as data:
                for k in data.files:
                    self.anchors[k] = data[k].copy()
            if self.fog_dark_v is None and "fog_dark_v" in self.anchors:
                fd = self.anchors["fog_dark_v"]
                if fd.shape != (CANON_MAP_SZ, CANON_MAP_SZ):
                    fd = cv2.resize(fd, (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
                self.fog_dark_v = fd.astype(np.uint8)

        # Precompute flattened zero-mean unit vectors for fast tower/inhib/plate matching
        self._tower_tmpls: dict[str, np.ndarray] = {
            k: self.anchors[k]
            for k in ("tower_blue_alive", "tower_red_alive", "tower_nexus_blue", "tower_nexus_red")
            if k in self.anchors
        }
        self._inhib_tmpls: dict[str, np.ndarray] = {
            k: self.anchors[k]
            for k in ("inhib_blue_alive", "inhib_red_alive", "inhib_dead")
            if k in self.anchors
        }
        # Multi-prototype 7x7 digit-only plate templates per (side, plate_value)
        # Each entry is (raw_team_ch_float32, norm01_float32) covering both compact 5px & tall 6px fonts.
        self._plate_protos: dict[str, dict[int, list[tuple[np.ndarray, np.ndarray]]]] = {"blue": {}, "red": {}}
        for side in ("blue", "red"):
            for pv in range(1, 6):
                pr_key = f"plate_protos_{side}_{pv}"
                protos: list[np.ndarray] = []
                if pr_key in self.anchors and self.anchors[pr_key].ndim == 3:
                    arr = self.anchors[pr_key]
                    for idx_p in range(arr.shape[0]):
                        protos.append(arr[idx_p].astype(np.float32))
                elif f"plate_{side}_{pv}" in self.anchors:
                    ch_fb = _plate_team_channel(self.anchors[f"plate_{side}_{pv}"], side)
                    protos.append(ch_fb[2:9, 2:9].copy())
                if protos:
                    self._plate_protos[side][pv] = [(p, _norm01_plate(p)) for p in protos]

        # Ward templates per side: (type_idx, template_gray_excess, template_bgr, key, is_teal)
        # Matching on background-invariant team-excess channel fixes beige-lane vs dark-river mismatch!
        self._ward_tmpls: dict[str, list[tuple[int, np.ndarray, np.ndarray, str, bool]]] = {"blue": [], "red": []}
        for side, specs in (
            (
                "blue",
                [
                    (0, "ward_blue_stealth", False),
                    (0, "ward_blue_stealth_teal", True),
                    (1, "ward_blue_control", False),
                    (2, "ward_blue_farsight", False),
                ],
            ),
            (
                "red",
                [
                    (0, "ward_red_stealth", False),
                    (1, "ward_red_control", False),
                    (2, "ward_red_farsight", False),
                ],
            ),
        ):
            for tidx, key, is_t in specs:
                if key in self.anchors:
                    bgr_t = self.anchors[key]
                    exc_t = _to_team_excess(bgr_t, side, teal=is_t)
                    self._ward_tmpls[side].append((tidx, exc_t, bgr_t, key, is_t))

        # Precompute champion templates: 16x16 inscribed square (fast peak proposal) + 21x21 circular disk (peeling)
        self.champ_tmpls_16: list[np.ndarray | None] = []
        self.champ_tmpls_21: list[np.ndarray | None] = []
        for cid in roster_champ_ids:
            p = dd_dir / "icons" / f"{cid}.png"
            im = cv2.imread(str(p)) if p.exists() else None
            if im is None:
                self.champ_tmpls_16.append(None)
                self.champ_tmpls_21.append(None)
            else:
                h, w = im.shape[:2]
                crop16 = im[int(h * 0.17):int(h * 0.83), int(w * 0.17):int(w * 0.83)]
                self.champ_tmpls_16.append(cv2.resize(crop16, (CHAMP_ICON_SZ, CHAMP_ICON_SZ), interpolation=cv2.INTER_AREA))
                crop21 = im[int(h * 0.08):int(h * 0.92), int(w * 0.08):int(w * 0.92)]
                self.champ_tmpls_21.append(cv2.resize(crop21, (CHAMP_DISK_SZ, CHAMP_DISK_SZ), interpolation=cv2.INTER_AREA))

        # Precompute per-champion static-background NCC maps (max of terrain_med & fog_dark_bgr)
        # Used by _is_foreground_champ() to reject empty-jungle static-terrain false-positive magnets!
        self._bg_ncc_max: list[np.ndarray | None] = []
        for tmpl16 in self.champ_tmpls_16:
            if tmpl16 is None or (self.terrain_med is None and self.fog_dark_bgr is None):
                self._bg_ncc_max.append(None)
                continue
            maps = []
            if self.terrain_med is not None:
                m_t = cv2.matchTemplate(self.terrain_med, tmpl16, cv2.TM_CCOEFF_NORMED)
                maps.append(np.nan_to_num(m_t, nan=-1.0, posinf=-1.0, neginf=-1.0))
            if self.fog_dark_bgr is not None:
                m_f = cv2.matchTemplate(self.fog_dark_bgr, tmpl16, cv2.TM_CCOEFF_NORMED)
                maps.append(np.nan_to_num(m_f, nan=-1.0, posinf=-1.0, neginf=-1.0))
            self._bg_ncc_max.append(np.maximum(maps[0], maps[1]) if len(maps) == 2 else maps[0])

        # Circular inner-disk mask (r <= 8.5) & team-ring annulus mask (9.0 <= r <= 12.5) for 21x21 patches
        r_half = CHAMP_DISK_SZ // 2
        yy, xx = np.ogrid[-r_half:r_half + 1, -r_half:r_half + 1]
        d2 = xx * xx + yy * yy
        self._disk_mask = d2 <= (8.5 * 8.5)
        self._disk_total = float(self._disk_mask.sum())
        self._ring_rad = 13
        ry, rx = np.ogrid[-self._ring_rad:self._ring_rad + 1, -self._ring_rad:self._ring_rad + 1]
        rd2 = rx * rx + ry * ry
        self._ring_mask = (rd2 >= 81) & (rd2 <= 169)  # 9..13 px
        r_ang = (np.degrees(np.arctan2(ry, rx)) + 360.0) % 360.0
        self._ring_octants: list[np.ndarray] = [
            self._ring_mask & (r_ang >= k * 45.0) & (r_ang < (k + 1) * 45.0)
            for k in range(8)
        ]
        # Outer recall-halo annulus (r=14..17px) to detect active Recall glow around a locked champion
        self._halo_rad = 17
        hy, hx = np.ogrid[-self._halo_rad:self._halo_rad + 1, -self._halo_rad:self._halo_rad + 1]
        hd2 = hx * hx + hy * hy
        self._halo_mask = (hd2 >= 196) & (hd2 <= 289)

        # Morphological kernels for camera-box white-line detection (14px long horizontal & vertical lines)
        self._cam_h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (14, 1))
        self._cam_v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 14))

        # Precompute static geometry masks on 270x270 map
        self.lane_masks = _build_lane_masks(CANON_MAP_SZ, thickness=22)
        self._tower_px: dict[str, tuple[int, int]] = {
            tid: (int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ)))
            for tid, (_, _, _, nx, ny) in TOWER_COORDS.items()
        }
        self._inhib_px: dict[str, tuple[int, int]] = {
            iid: (int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ)))
            for iid, (_, _, nx, ny) in INHIBITOR_COORDS.items()
        }
        self._camp_px: dict[str, tuple[int, int]] = {
            cid: (int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ)))
            for cid, (nx, ny) in JUNGLE_CAMP_COORDS.items()
        }

        self.tower_excl_mask = np.zeros((CANON_MAP_SZ, CANON_MAP_SZ), dtype=np.uint8)
        for tx, ty in self._tower_px.values():
            cv2.circle(self.tower_excl_mask, (tx, ty), 11, 1, -1)
        for ix, iy in self._inhib_px.values():
            cv2.circle(self.tower_excl_mask, (ix, iy), 9, 1, -1)

        # Static exclusion mask for wards (towers, inhibs, camps, base fountains, map edges)
        self.ward_static_excl = np.zeros((CANON_MAP_SZ, CANON_MAP_SZ), dtype=np.uint8)
        for tx, ty in self._tower_px.values():
            cv2.circle(self.ward_static_excl, (tx, ty), 10, 1, -1)
        for ix, iy in self._inhib_px.values():
            cv2.circle(self.ward_static_excl, (ix, iy), 9, 1, -1)
        for jx, jy in self._camp_px.values():
            cv2.circle(self.ward_static_excl, (jx, jy), 6, 1, -1)
        for side, (fnx, fny) in FOUNTAIN_COORDS.items():
            fx, fy = int(round(fnx * CANON_MAP_SZ)), int(round(fny * CANON_MAP_SZ))
            cv2.circle(self.ward_static_excl, (fx, fy), 32, 1, -1)
        for hx_n, hy_n in HEXGATE_COORDS:
            hx_p, hy_p = int(round(hx_n * CANON_MAP_SZ)), int(round(hy_n * CANON_MAP_SZ))
            cv2.circle(self.ward_static_excl, (hx_p, hy_p), 7, 1, -1)
        # Thin border rim
        self.ward_static_excl[:4, :] = 1
        self.ward_static_excl[-4:, :] = 1
        self.ward_static_excl[:, :4] = 1
        self.ward_static_excl[:, -4:] = 1

        # Precompute HSV team masks helper state (only short-horizon tracking hint; NO permanent latching!)
        self._last_pos: dict[int, tuple[int, int, float]] = {}
        self._plate_cache: dict[str, tuple[np.ndarray, list[float] | None]] = {}

    def _detect_camera_box_mask(self, mm_hsv: np.ndarray) -> np.ndarray:
        """Detect thin bright-white horizontal/vertical spectator camera viewport borders."""
        white = ((mm_hsv[:, :, 1] <= 38) & (mm_hsv[:, :, 2] >= 225)).astype(np.uint8) * 255
        hl = cv2.morphologyEx(white, cv2.MORPH_OPEN, self._cam_h_kern)
        vl = cv2.morphologyEx(white, cv2.MORPH_OPEN, self._cam_v_kern)
        lines = cv2.bitwise_or(hl, vl)
        if lines.any():
            lines = cv2.dilate(lines, np.ones((3, 3), dtype=np.uint8), iterations=1)
        return lines > 0

    def _ring_team_stats(
        self,
        mm_hsv: np.ndarray,
        cx: int,
        cy: int,
        side: str,
        free_mask: np.ndarray | None = None,
    ) -> tuple[float, int]:
        """Return (team_ring_frac, octant_hits_out_of_8) over unoccluded ring pixels."""
        r = self._ring_rad
        x0, y0 = cx - r, cy - r
        x1, y1 = cx + r + 1, cy + r + 1
        mx0, my0 = max(0, x0), max(0, y0)
        mx1, my1 = min(CANON_MAP_SZ, x1), min(CANON_MAP_SZ, y1)
        if mx1 <= mx0 or my1 <= my0:
            return 0.0, 0
        sub = mm_hsv[my0:my1, mx0:mx1]
        h, s, v = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        if side == "blue":
            hit = (h >= 85) & (h <= 125) & (s >= 85) & (v >= 80)
        else:
            hit = ((h <= 12) | (h >= 165)) & (s >= 90) & (v >= 78)
        sy0, sx0 = my0 - y0, mx0 - x0
        sy1, sx1 = my1 - y0, mx1 - x0
        fm = free_mask[my0:my1, mx0:mx1] if free_mask is not None else None
        rm = self._ring_mask[sy0:sy1, sx0:sx1]
        if fm is not None:
            rm = rm & fm
        if not rm.any():
            return 0.0, 0
        tot = float(hit[rm].mean())
        oct_hits = 0
        for om in self._ring_octants:
            om_s = om[sy0:sy1, sx0:sx1]
            if fm is not None:
                om_s = om_s & fm
            if int(om_s.sum()) >= 3 and float(hit[om_s].mean()) >= 0.25:
                oct_hits += 1
        return tot, oct_hits

    def _ring_team_score(
        self,
        mm_hsv: np.ndarray,
        cx: int,
        cy: int,
        side: str,
        free_mask: np.ndarray | None = None,
    ) -> float:
        """Fraction of blue or red team-border ring pixels around (cx, cy) over unoccluded pixels."""
        return self._ring_team_stats(mm_hsv, cx, cy, side, free_mask)[0]

    def _has_recall_halo(self, mm_hsv: np.ndarray, cx: int, cy: int, side: str) -> bool:
        """Detect bright outer recall halo (r=14..17px) around a locked champion."""
        r = self._halo_rad
        x0, y0 = cx - r, cy - r
        x1, y1 = cx + r + 1, cy + r + 1
        mx0, my0 = max(0, x0), max(0, y0)
        mx1, my1 = min(CANON_MAP_SZ, x1), min(CANON_MAP_SZ, y1)
        if mx1 <= mx0 or my1 <= my0:
            return False
        sub = mm_hsv[my0:my1, mx0:mx1]
        hm = self._halo_mask[my0 - y0:my1 - y0, mx0 - x0:mx1 - x0]
        if not hm.any():
            return False
        h, s, v = sub[:, :, 0][hm], sub[:, :, 1][hm], sub[:, :, 2][hm]
        if side == "blue":
            hit = (h >= 85) & (h <= 125) & (s >= 100) & (v >= 110)
        else:
            hit = ((h <= 12) | (h >= 165)) & (s >= 100) & (v >= 110)
        return float(hit.mean()) >= 0.30

    def _detect_overlap_clusters(self, mm_hsv: np.ndarray, cam_mask: np.ndarray) -> list[tuple[int, int, int]]:
        """Detect large team-colored ring blobs indicative of overlapping champion bubbles."""
        h, s, v = mm_hsv[:, :, 0], mm_hsv[:, :, 1], mm_hsv[:, :, 2]
        out: list[tuple[int, int, int]] = []
        not_cam_ex = (~cam_mask) & (self.tower_excl_mask == 0)
        for side_i, mask in (
            (0, (h >= 88) & (h <= 124) & (s >= 110) & (v >= 95) & not_cam_ex),
            (1, ((h <= 10) | (h >= 168)) & (s >= 120) & (v >= 95) & not_cam_ex),
        ):
            m = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            num, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, num):
                area = int(stats[i, cv2.CC_STAT_AREA])
                # Single champion ring is ~100-180 px; overlapping bubbles form larger blobs (> 200 px)
                if 200 <= area <= 2600:
                    cx, cy = int(round(cents[i][0])), int(round(cents[i][1]))
                    out.append((side_i, cx, cy))
        return out

    def _is_foreground_champ(
        self,
        mm_bgr: np.ndarray,
        p_idx: int,
        cx: int,
        cy: int,
        ncc: float,
        is_enlarged: bool = False,
    ) -> bool:
        """Reject empty-terrain static-background false-positive magnets."""
        half = CHAMP_ICON_SZ // 2
        x0 = max(0, min(CANON_MAP_SZ - CHAMP_ICON_SZ, int(cx) - half))
        y0 = max(0, min(CANON_MAP_SZ - CHAMP_ICON_SZ, int(cy) - half))
        x1, y1 = x0 + CHAMP_ICON_SZ, y0 + CHAMP_ICON_SZ
        p = mm_bgr[y0:y1, x0:x1]
        diffs: list[float] = []
        if self.terrain_med is not None:
            diffs.append(float(cv2.absdiff(p, self.terrain_med[y0:y1, x0:x1]).mean()))
        if self.fog_dark_bgr is not None:
            diffs.append(float(cv2.absdiff(p, self.fog_dark_bgr[y0:y1, x0:x1]).mean()))
        if diffs:
            fg_diff = min(diffs)
            if fg_diff < (22.0 if is_enlarged else 26.0):
                return False
            bg_map = self._bg_ncc_max[p_idx] if p_idx < len(self._bg_ncc_max) else None
            if bg_map is not None and y0 < bg_map.shape[0] and x0 < bg_map.shape[1]:
                bg_ncc = float(bg_map[y0, x0])
                if bg_ncc >= 0.45 and (ncc - bg_ncc) < 0.12 and fg_diff < 38.0:
                    return False
        return True

    def _track_champions_stage1(
        self,
        mm_bgr: np.ndarray,
        mm_hsv: np.ndarray,
        cam_mask: np.ndarray,
        t_sec: float,
        is_enlarged: bool = False,
    ) -> tuple[list[dict[str, Any]], list[list[tuple[int, int, float, float, int]]], list[tuple[int, int, int]], list[tuple[int, int]]]:
        """Iterative occlusion-peeling + top-K candidate extraction for all 10 roster champions."""
        half = CHAMP_ICON_SZ // 2
        rh = CHAMP_DISK_SZ // 2
        not_cam = ~cam_mask

        # Collect initial top-4 peak proposals per champion using fast unmasked 16x16 matchTemplate
        proposals: list[list[tuple[float, int, int, float]]] = [[] for _ in range(10)]
        for p_idx, tmpl in enumerate(self.champ_tmpls_16):
            if tmpl is None:
                continue
            side = "blue" if p_idx < 5 else "red"
            used_local = False
            if p_idx in self._last_pos:
                lx, ly, lt = self._last_pos[p_idx]
                if 0.0 <= t_sec - lt <= 1.0:
                    rx0 = max(0, lx - LOCAL_SEARCH_RAD - half)
                    ry0 = max(0, ly - LOCAL_SEARCH_RAD - half)
                    rx1 = min(CANON_MAP_SZ, lx + LOCAL_SEARCH_RAD + half + 1)
                    ry1 = min(CANON_MAP_SZ, ly + LOCAL_SEARCH_RAD + half + 1)
                    if rx1 - rx0 >= CHAMP_ICON_SZ + 2 and ry1 - ry0 >= CHAMP_ICON_SZ + 2:
                        res = cv2.matchTemplate(mm_bgr[ry0:ry1, rx0:rx1], tmpl, cv2.TM_CCOEFF_NORMED)
                        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                        rcopy = res.copy()
                        loc_p: list[tuple[float, int, int, float]] = []
                        for _ in range(3):
                            _, mx, _, mloc = cv2.minMaxLoc(rcopy)
                            if mx < 0.36:
                                break
                            cx, cy = rx0 + mloc[0] + half, ry0 + mloc[1] + half
                            ring_s = self._ring_team_score(mm_hsv, cx, cy, side, not_cam)
                            if ring_s >= 0.08 and self._is_foreground_champ(mm_bgr, p_idx, cx, cy, float(mx), is_enlarged):
                                comb = float(mx) + 0.35 * ring_s
                                loc_p.append((comb, cx, cy, float(mx)))
                            x0s, y0s = max(0, mloc[0] - 10), max(0, mloc[1] - 10)
                            x1s, y1s = min(rcopy.shape[1], mloc[0] + 11), min(rcopy.shape[0], mloc[1] + 11)
                            rcopy[y0s:y1s, x0s:x1s] = -1.0
                        if loc_p:
                            loc_p.sort(reverse=True)
                            if loc_p[0][3] >= 0.72:
                                proposals[p_idx] = loc_p
                                used_local = True

            if not used_local:
                res = cv2.matchTemplate(mm_bgr, tmpl, cv2.TM_CCOEFF_NORMED)
                res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                rcopy = res.copy()
                glob_p: list[tuple[float, int, int, float]] = []
                for _ in range(5):
                    _, mx, _, mloc = cv2.minMaxLoc(rcopy)
                    if mx < 0.32:
                        break
                    cx, cy = mloc[0] + half, mloc[1] + half
                    ring_s = self._ring_team_score(mm_hsv, cx, cy, side, not_cam)
                    if ring_s >= 0.07 and self._is_foreground_champ(mm_bgr, p_idx, cx, cy, float(mx), is_enlarged):
                        comb = float(mx) + 0.35 * ring_s
                        glob_p.append((comb, cx, cy, float(mx)))
                    x0s, y0s = max(0, mloc[0] - 12), max(0, mloc[1] - 12)
                    x1s, y1s = min(rcopy.shape[1], mloc[0] + 13), min(rcopy.shape[0], mloc[1] + 13)
                    rcopy[y0s:y1s, x0s:x1s] = -1.0
                glob_p.sort(reverse=True)
                proposals[p_idx] = glob_p[:4]

        # Pass A: Lock high-confidence unoccluded champions first (top of Z-order)
        locked: dict[int, tuple[int, int, float, float, int]] = {}  # p_idx -> (cx, cy, score, vis_frac, kind)
        lock_cands: list[tuple[float, int, int, int, float]] = []
        for p_idx in range(10):
            if not proposals[p_idx]:
                continue
            comb, cx, cy, ncc = proposals[p_idx][0]
            side = "blue" if p_idx < 5 else "red"
            ring_s, oct_hits = self._ring_team_stats(mm_hsv, cx, cy, side, not_cam)
            if ncc >= 0.58 and ring_s >= 0.20 and oct_hits >= 4:
                lock_cands.append((comb, p_idx, cx, cy, ncc))
        lock_cands.sort(reverse=True)
        for comb, p_idx, cx, cy, ncc in lock_cands:
            side = "blue" if p_idx < 5 else "red"
            if any(
                math.hypot(cx - ox, cy - oy) < (9.0 if ("blue" if op < 5 else "red") == side else 8.0)
                for op, (ox, oy, _, _, _) in locked.items()
            ):
                continue
            locked[p_idx] = (cx, cy, ncc, 1.0, 0)

        # Pass B: Dual exclusion masks — face disk (r=9) for masked NCC & ring disk (r=13, or r=17 on Recall halo!)
        # Prevents empty terrain tangent to a locked champion or recalling halo from stealing its ring.
        clusters = self._detect_overlap_clusters(mm_hsv, cam_mask)
        free_face = not_cam.copy()
        free_ring = not_cam.copy()
        for op, (cx, cy, _, _, _) in locked.items():
            op_side = "blue" if op < 5 else "red"
            cv2.circle(free_face.view(np.uint8), (cx, cy), 9, 0, -1)
            r_clr = 17 if self._has_recall_halo(mm_hsv, cx, cy, op_side) else 13
            cv2.circle(free_ring.view(np.uint8), (cx, cy), r_clr, 0, -1)

        cands_out: list[list[tuple[int, int, float, float, int]]] = [[] for _ in range(10)]
        for p_idx in range(10):
            side = "blue" if p_idx < 5 else "red"
            if p_idx in locked:
                cx, cy, sc, vf, kd = locked[p_idx]
                cands_out[p_idx].append((cx, cy, round(sc, 3), round(vf, 2), kd))
            for comb, cx, cy, ncc in proposals[p_idx]:
                if p_idx in locked and math.hypot(cx - locked[p_idx][0], cy - locked[p_idx][1]) <= 3.0:
                    continue
                if ncc < 0.54:
                    continue
                if self.tower_excl_mask[cy, cx] != 0 or math.hypot(cx - 28, cy - 240) <= 14.0 or math.hypot(cx - 242, cy - 30) <= 14.0:
                    if ncc < 0.65:
                        continue
                if any(
                    math.hypot(cx - ox, cy - oy) < (9.0 if ("blue" if op < 5 else "red") == side else 8.0)
                    for op, (ox, oy, _, _, _) in locked.items()
                ):
                    continue
                ring_s, oct_hits = self._ring_team_stats(mm_hsv, cx, cy, side, free_ring)
                if ring_s < 0.20 or oct_hits < 3:
                    continue
                if not self._is_foreground_champ(mm_bgr, p_idx, cx, cy, ncc, is_enlarged):
                    continue
                if len(cands_out[p_idx]) < 4:
                    cands_out[p_idx].append((cx, cy, round(ncc, 3), 1.0, 2))

        # Precompute boolean team-color maps once per frame (reused in Pass B instead of repeated HSV thresholding!)
        mh, ms, mv = mm_hsv[:, :, 0], mm_hsv[:, :, 1], mm_hsv[:, :, 2]
        team_px_map = (
            ((mh >= 85) & (mh <= 125) & (ms >= 85) & (mv >= 80) & free_ring),
            (((mh <= 12) | (mh >= 165)) & (ms >= 90) & (mv >= 78) & free_ring),
        )
        # Per-frame memo cache for (side_i, cx, cy) -> (ring_arc, oct_hits)
        ring_cache: dict[tuple[int, int, int], tuple[float, int]] = {}
        r_rad = self._ring_rad

        def _fast_ring_stats(side_i_f: int, ecx: int, ecy: int) -> tuple[float, int]:
            key = (side_i_f, ecx, ecy)
            got = ring_cache.get(key)
            if got is not None:
                return got
            x0, y0 = ecx - r_rad, ecy - r_rad
            x1, y1 = ecx + r_rad + 1, ecy + r_rad + 1
            mx0, my0 = max(0, x0), max(0, y0)
            mx1, my1 = min(CANON_MAP_SZ, x1), min(CANON_MAP_SZ, y1)
            if mx1 <= mx0 or my1 <= my0:
                ring_cache[key] = (0.0, 0)
                return 0.0, 0
            sy0, sx0 = my0 - y0, mx0 - x0
            sy1, sx1 = my1 - y0, mx1 - x0
            hit = team_px_map[side_i_f][my0:my1, mx0:mx1]
            fm = free_ring[my0:my1, mx0:mx1]
            rm = self._ring_mask[sy0:sy1, sx0:sx1] & fm
            r_cnt = int(rm.sum())
            if r_cnt == 0:
                ring_cache[key] = (0.0, 0)
                return 0.0, 0
            tot = float(hit[rm].sum()) / float(r_cnt)
            if tot < 0.16:
                ring_cache[key] = (tot, 0)
                return tot, 0
            oct_h = 0
            for om in self._ring_octants:
                om_s = om[sy0:sy1, sx0:sx1] & fm
                on = int(om_s.sum())
                if on >= 3 and (float(hit[om_s].sum()) / float(on)) >= 0.25:
                    oct_h += 1
            res_st = (tot, oct_h)
            ring_cache[key] = res_st
            return res_st

        # Run Pass B peeling when locked champs exist, recent sighting exists, or same-side clusters exist
        unlocked = [
            i for i in range(10)
            if i not in locked and self.champ_tmpls_21[i] is not None and (
                bool(locked)
                or (i in self._last_pos and 0.0 <= t_sec - self._last_pos[i][2] <= 3.0)
                or any(cs == (0 if i < 5 else 1) for cs, _, _ in clusters)
            )
        ]
        # Precompute neighbor anchor grids per side once per frame
        side_neighbor_pts: list[list[tuple[int, int]]] = [[], []]
        for s_i in (0, 1):
            tmap_s = team_px_map[s_i]
            pts_s: list[tuple[int, int]] = []
            for _op, (lx, ly, _, _, _) in locked.items():
                if int(tmap_s[max(0, ly - 18):min(CANON_MAP_SZ, ly + 19), max(0, lx - 18):min(CANON_MAP_SZ, lx + 19)].sum()) >= 12:
                    for dy in range(-12, 13, 4):
                        for dx in range(-12, 13, 4):
                            d2 = dx * dx + dy * dy
                            if 36 <= d2 <= 196:
                                pts_s.append((lx + dx, ly + dy))
            for _cs, ccx, ccy in [c for c in clusters if c[0] == s_i][:2]:
                for dy in range(-12, 13, 4):
                    for dx in range(-12, 13, 4):
                        if dx * dx + dy * dy <= 144:
                            pts_s.append((ccx + dx, ccy + dy))
            side_neighbor_pts[s_i] = pts_s

        for _iter in range(min(4, len(unlocked))):
            if not unlocked:
                break
            best_peel: tuple[float, int, int, int, float, float] | None = None
            for p_idx in unlocked:
                tmpl21 = self.champ_tmpls_21[p_idx]
                if tmpl21 is None:
                    continue
                side = "blue" if p_idx < 5 else "red"
                side_i = 0 if p_idx < 5 else 1
                search_pts: list[tuple[int, int]] = list(side_neighbor_pts[side_i])
                # Top-3 proposals
                for _, cx, cy, _ in proposals[p_idx][:3]:
                    search_pts.append((cx, cy))
                # Local 4px-stride grid around last seen position if recent
                if p_idx in self._last_pos and (0.0 <= t_sec - self._last_pos[p_idx][2] <= 2.5):
                    lx, ly, _ = self._last_pos[p_idx]
                    for dy in range(-8, 9, 4):
                        for dx in range(-8, 9, 4):
                            search_pts.append((lx + dx, ly + dy))

                if not search_pts:
                    continue
                seen_pt: set[tuple[int, int]] = set()
                p_best: tuple[float, int, int, float, float] | None = None

                def _eval_peel(ecx: int, ecy: int) -> tuple[float, int, int, float, float] | None:
                    ring_arc, oct_hits = _fast_ring_stats(side_i, ecx, ecy)
                    if ring_arc < 0.16 or oct_hits < 2:
                        return None
                    f_patch = free_face[ecy - rh:ecy + rh + 1, ecx - rh:ecx + rh + 1]
                    vis_m = self._disk_mask & f_patch
                    vis_frac = float(vis_m.sum()) / self._disk_total
                    if vis_frac < 0.35:
                        return None
                    # An unoccluded Pass-B hit (vf >= 0.85) must clear a stricter bar so random edge halos don't leak!
                    if vis_frac >= 0.85 and oct_hits < 4:
                        return None
                    on_struct = (
                        self.tower_excl_mask[ecy, ecx] != 0
                        or math.hypot(ecx - 28, ecy - 240) <= 14.0
                        or math.hypot(ecx - 242, ecy - 30) <= 14.0
                    )
                    if on_struct and ring_arc < 0.28:
                        return None
                    pncc = _masked_ncc_bgr(mm_bgr[ecy - rh:ecy + rh + 1, ecx - rh:ecx + rh + 1], tmpl21, vis_m)
                    min_pncc = 0.72 if on_struct else (0.68 if vis_frac >= 0.85 else 0.58)
                    if pncc < min_pncc:
                        return None
                    if not self._is_foreground_champ(mm_bgr, p_idx, ecx, ecy, pncc, is_enlarged):
                        return None
                    return (pncc + 0.30 * ring_arc, ecx, ecy, pncc, vis_frac)

                for cx, cy in search_pts:
                    cx = max(rh, min(CANON_MAP_SZ - rh - 1, int(cx)))
                    cy = max(rh, min(CANON_MAP_SZ - rh - 1, int(cy)))
                    if (cx, cy) in seen_pt:
                        continue
                    seen_pt.add((cx, cy))
                    ev = _eval_peel(cx, cy)
                    if ev is not None and (p_best is None or ev[0] > p_best[0]):
                        p_best = ev

                # ±1px refinement around best coarse hit
                if p_best is not None:
                    _, bcx, bcy, _, _ = p_best
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            cx = max(rh, min(CANON_MAP_SZ - rh - 1, bcx + dx))
                            cy = max(rh, min(CANON_MAP_SZ - rh - 1, bcy + dy))
                            if (cx, cy) in seen_pt:
                                continue
                            seen_pt.add((cx, cy))
                            ev = _eval_peel(cx, cy)
                            if ev is not None and ev[0] > p_best[0]:
                                p_best = ev

                if p_best is not None:
                    comb, cx, cy, pncc, vf = p_best
                    if best_peel is None or comb > best_peel[0]:
                        best_peel = (comb, p_idx, cx, cy, pncc, vf)

            if best_peel is None:
                break
            _, p_idx, cx, cy, pncc, vf = best_peel
            locked[p_idx] = (cx, cy, pncc, vf, 1)
            cv2.circle(free_face.view(np.uint8), (cx, cy), 9, 0, -1)
            cv2.circle(free_ring.view(np.uint8), (cx, cy), 13, 0, -1)
            cv2.circle(team_px_map[0].view(np.uint8), (cx, cy), 13, 0, -1)
            cv2.circle(team_px_map[1].view(np.uint8), (cx, cy), 13, 0, -1)
            ring_cache.clear()
            unlocked.remove(p_idx)
            # Prepend peeled match as top hypothesis
            cands_out[p_idx].insert(0, (cx, cy, round(pncc, 3), round(vf, 2), 1))
            if len(cands_out[p_idx]) > 4:
                cands_out[p_idx] = cands_out[p_idx][:4]

        # Provisional Stage-1 positions (Stage-2 Viterbi overwrites & recomputes distances!)
        results: list[dict[str, Any]] = []
        locked_pts: list[tuple[int, int]] = []
        for p_idx in range(10):
            if p_idx in locked:
                cx, cy, sc, vf, kd = locked[p_idx]
                self._last_pos[p_idx] = (cx, cy, t_sec)
                locked_pts.append((cx, cy))
                nx, ny = round(cx / CANON_MAP_SZ, 4), round(cy / CANON_MAP_SZ, 4)
                results.append({
                    "p_idx": p_idx,
                    "x_norm": nx,
                    "y_norm": ny,
                    "sr_x": round(nx * SR_UNITS, 1),
                    "sr_y": round((1.0 - ny) * SR_UNITS, 1),
                    "visible": True,
                    "measured": True,
                    "conf": round(sc, 3),
                    "state": "visible" if (kd == 0 and vf >= 0.85) else "partial",
                })
            else:
                results.append({
                    "p_idx": p_idx,
                    "x_norm": None,
                    "y_norm": None,
                    "sr_x": None,
                    "sr_y": None,
                    "visible": False,
                    "measured": False,
                    "conf": 0.0,
                    "state": "hidden",
                })
        return results, cands_out, clusters, locked_pts

    def _extract_infrastructure_raw(
        self,
        mm_bgr: np.ndarray,
        mm_hsv: np.ndarray,
        cam_mask: np.ndarray,
        locked_pts: list[tuple[int, int]],
    ) -> tuple[dict[str, tuple[float, bool]], dict[str, list[float]], dict[str, tuple[float, float, bool]], list[tuple[int, int, int]]]:
        """Extract raw non-latched 10 Hz observations for 22 towers, T1-T3 plates (5-class soft scores), and 6 inhibitors."""
        tw_obs: dict[str, tuple[float, bool]] = {}
        pl_obs: dict[str, list[float]] = {}
        inh_obs: dict[str, tuple[float, float, bool]] = {}
        alive_vis_pts: list[tuple[int, int, int]] = []

        for tid, (side, _lane, tier, nx, ny) in TOWER_COORDS.items():
            cx, cy = self._tower_px[tid]
            occ = any(math.hypot(cx - lx, cy - ly) < 13.0 for lx, ly in locked_pts)
            x0, y0 = max(0, cx - 7), max(0, cy - 7)
            x1, y1 = min(CANON_MAP_SZ, cx + 8), min(CANON_MAP_SZ, cy + 8)
            sub_hsv = mm_hsv[y0:y1, x0:x1]
            not_cam_p = ~cam_mask[y0:y1, x0:x1]
            h, s, v = sub_hsv[:, :, 0], sub_hsv[:, :, 1], sub_hsv[:, :, 2]
            if side == "blue":
                cf = float((((h >= 85) & (h <= 125) & (s >= 65) & (v >= 70)) & not_cam_p).sum()) / max(1, int(not_cam_p.sum()))
            else:
                cf = float(((((h <= 12) | (h >= 165)) & (s >= 75) & (v >= 65)) & not_cam_p).sum()) / max(1, int(not_cam_p.sum()))
            tpl_key = f"tower_nexus_{side}" if tier == 4 else f"tower_{side}_alive"
            tpl = self._tower_tmpls.get(tpl_key)
            ncc = _ncc_flat(mm_bgr[y0:y1, x0:x1], tpl) if (tpl is not None and (y1 - y0, x1 - x0) == tpl.shape[:2]) else cf
            alive_score = round(float(0.55 * max(0.0, ncc) + 0.45 * min(1.0, cf / 0.35)), 3)
            tw_obs[tid] = (alive_score, occ)
            if alive_score >= 0.40:
                alive_vis_pts.append((cx, cy, 20))

            # Plates 1..5 on T1/T2/T3: camera-box guard + 7x7 digit-only multi-prototype NCC+L1 5-class soft scores
            cam_hit = bool(
                cam_mask[max(0, cy - 6):min(CANON_MAP_SZ, cy + 7), max(0, cx - 6):min(CANON_MAP_SZ, cx + 7)].any()
            )
            if tier in (1, 2, 3) and alive_score >= 0.30 and not occ and not cam_hit:
                px0, py0, px1, py1 = cx - 6, cy - 6, cx + 7, cy + 7
                if px0 >= 0 and py0 >= 0 and px1 <= CANON_MAP_SZ and py1 <= CANON_MAP_SZ:
                    p13_bgr = mm_bgr[py0:py1, px0:px1]
                    cached = self._plate_cache.get(tid)
                    if cached is not None and cached[0].shape == p13_bgr.shape and float(cv2.absdiff(p13_bgr, cached[0]).mean()) <= 2.0:
                        if cached[1] is not None:
                            pl_obs[tid] = cached[1]
                    else:
                        ch13 = _plate_team_channel(p13_bgr, side)
                        inner_box = ch13[4:10, 3:10]
                        scores_vec: list[float] | None = None
                        if float(inner_box.max() - inner_box.min()) >= 35.0:
                            # TOWER_COORDS are border-aligned (rim=r2, trench=r3, digit=r4..r9, c3..c9).
                            # Search ch13[3:11, 2:11] (8x9) with 6x7 rim-free protos (±1px jitter, zero rim!).
                            ch_win = ch13[3:11, 2:11]
                            s_list: list[float] = []
                            side_protos = self._plate_protos.get(side, {})
                            for pv in range(1, 6):
                                best_pv = 0.0
                                for pt_f, pt_n in side_protos.get(pv, ()):
                                    ph_p, pw_p = pt_f.shape[:2]
                                    res = cv2.matchTemplate(ch_win, pt_f, cv2.TM_CCOEFF_NORMED)
                                    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                                    _, mx_ncc, _, mloc = cv2.minMaxLoc(res)
                                    w_p = ch_win[mloc[1]:mloc[1] + ph_p, mloc[0]:mloc[0] + pw_p]
                                    l1_sim = 1.0 - float(np.abs(_norm01_plate(w_p) - pt_n).mean())
                                    sc = 0.62 * max(0.0, float(mx_ncc)) + 0.38 * l1_sim
                                    if sc > best_pv:
                                        best_pv = sc
                                s_list.append(round(best_pv, 3))
                            scores_vec = s_list
                        self._plate_cache[tid] = (p13_bgr.copy(), scores_vec)
                        if scores_vec is not None:
                            pl_obs[tid] = scores_vec

        for iid, (side, _lane, nx, ny) in INHIBITOR_COORDS.items():
            cx, cy = self._inhib_px[iid]
            occ = any(math.hypot(cx - lx, cy - ly) < 13.0 for lx, ly in locked_pts)
            x0, y0, x1, y1 = max(0, cx - 7), max(0, cy - 7), min(CANON_MAP_SZ, cx + 8), min(CANON_MAP_SZ, cy + 8)
            sub_hsv = mm_hsv[y0:y1, x0:x1]
            sub_bgr = mm_bgr[y0:y1, x0:x1]
            h, s, v = sub_hsv[:, :, 0], sub_hsv[:, :, 1], sub_hsv[:, :, 2]
            if side == "blue":
                cf = float(((h >= 85) & (h <= 125) & (s >= 65) & (v >= 70)).mean())
            else:
                cf = float((((h <= 12) | (h >= 165)) & (s >= 75) & (v >= 65)).mean())
            wh_f = float(((s <= 55) & (v >= 165)).mean())
            dark_f = float((v <= 60).mean())
            a_tpl = self._inhib_tmpls.get(f"inhib_{side}_alive")
            d_tpl = self._inhib_tmpls.get("inhib_dead")
            a_ncc = _ncc_flat(sub_bgr, a_tpl) if (a_tpl is not None and sub_bgr.shape == a_tpl.shape) else cf
            d_ncc = _ncc_flat(sub_bgr, d_tpl) if (d_tpl is not None and sub_bgr.shape == d_tpl.shape) else 0.0
            alive_score = round(float(0.55 * max(0.0, a_ncc) + 0.45 * min(1.0, cf / 0.35)), 3)
            dead_score = round(float(0.50 * max(0.0, d_ncc) + 0.35 * min(1.0, wh_f / 0.16) + 0.15 * min(1.0, dark_f / 0.35)), 3)
            inh_obs[iid] = (alive_score, dead_score, occ)
            if alive_score >= 0.42 and alive_score > dead_score:
                alive_vis_pts.append((cx, cy, 18))

        return tw_obs, pl_obs, inh_obs, alive_vis_pts

    def _extract_ward_candidates(
        self,
        mm_bgr: np.ndarray,
        mm_hsv: np.ndarray,
        cam_mask: np.ndarray,
        locked_pts: list[tuple[int, int]],
        alive_vis_pts: list[tuple[int, int, int]],
        minion_pts: list[tuple[int, int]],
    ) -> list[tuple[int, int, int, int, float, float, int]]:
        """Detect stealth / control / farsight ward candidates + fog-of-war brightness lift."""
        if not self._ward_tmpls["blue"] and not self._ward_tmpls["red"]:
            return []

        excl = self.ward_static_excl.copy()
        if cam_mask.any():
            excl[cam_mask] = 1
        for lx, ly in locked_pts:
            cv2.circle(excl, (lx, ly), 13, 1, -1)

        # Known allied/unit vision mask to identify isolated wards clearing fog of war
        # Also exclude lane minion dot clusters directly so minion chains never trigger farsight/control!
        minion_excl = np.zeros((CANON_MAP_SZ, CANON_MAP_SZ), dtype=np.uint8)
        known_vis = np.zeros((CANON_MAP_SZ, CANON_MAP_SZ), dtype=np.uint8)
        for vx, vy, vr in alive_vis_pts:
            cv2.circle(known_vis, (vx, vy), vr, 1, -1)
        for lx, ly in locked_pts:
            cv2.circle(known_vis, (lx, ly), 24, 1, -1)
        for mx, my in minion_pts:
            cv2.circle(known_vis, (mx, my), 18, 1, -1)
            cv2.circle(minion_excl, (mx, my), 6, 1, -1)

        fog_lift = (
            np.clip(mm_hsv[:, :, 2].astype(np.int16) - self.fog_dark_v.astype(np.int16), 0, 255).astype(np.float32)
            if self.fog_dark_v is not None
            else None
        )

        h, s, v = mm_hsv[:, :, 0], mm_hsv[:, :, 1], mm_hsv[:, :, 2]
        not_excl = excl == 0
        # Precompute background-invariant team-excess channels once per frame (<0.15ms!)
        exc_blue = _to_team_excess(mm_bgr, "blue", teal=False)
        exc_teal = _to_team_excess(mm_bgr, "blue", teal=True)
        exc_red = _to_team_excess(mm_bgr, "red", teal=False)
        side_masks = (
            (0, "blue", (((h >= 70) & (h <= 130) & (s >= 55) & (v >= 65)) & not_excl)),
            (1, "red", ((((h <= 14) | (h >= 164)) & (s >= 75) & (v >= 65)) & not_excl)),
        )

        raw_hits: list[tuple[float, int, int, int, int, float, int]] = []
        for side_i, side, mask in side_masks:
            tmpls = self._ward_tmpls[side]
            if not tmpls:
                continue
            num, _, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8) * 255, connectivity=8)
            for i in range(1, num):
                area = int(stats[i, cv2.CC_STAT_AREA])
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                # Ward icons on 270x270 map are compact (~10..180 px, <= 17x17 bounding box)
                if area < 10 or area > 180 or bw > 18 or bh > 18:
                    continue
                cx0, cy0 = int(round(cents[i][0])), int(round(cents[i][1]))
                if cx0 < 7 or cy0 < 7 or cx0 >= CANON_MAP_SZ - 7 or cy0 >= CANON_MAP_SZ - 7:
                    continue

                best_sc, best_ti, best_cx, best_cy = -1.0, -1, cx0, cy0
                for ti, tpl_exc, tpl_bgr, _tkey, is_t in tmpls:
                    th, tw = tpl_exc.shape[:2]
                    hx, hy = tw // 2, th // 2
                    rx0, ry0 = max(0, cx0 - hx - 3), max(0, cy0 - hy - 3)
                    rx1, ry1 = min(CANON_MAP_SZ, cx0 + (tw - hx) + 3), min(CANON_MAP_SZ, cy0 + (th - hy) + 3)
                    if rx1 - rx0 < tw or ry1 - ry0 < th:
                        continue
                    src_exc = exc_teal if is_t else (exc_blue if side_i == 0 else exc_red)
                    res_e = cv2.matchTemplate(src_exc[ry0:ry1, rx0:rx1], tpl_exc, cv2.TM_CCOEFF_NORMED)
                    res_e = np.nan_to_num(res_e, nan=-1.0, posinf=-1.0, neginf=-1.0)
                    _, mx_e, _, mloc = cv2.minMaxLoc(res_e)
                    # Blend 0.58 excess + 0.42 BGR so dark ward outlines reject flat red/blue minion circles!
                    px_b, py_b = rx0 + mloc[0], ry0 + mloc[1]
                    bgr_sc = _ncc_flat(mm_bgr[py_b:py_b + th, px_b:px_b + tw], tpl_bgr)
                    sc = 0.58 * float(mx_e) + 0.42 * max(0.0, bgr_sc)
                    if sc > best_sc:
                        best_sc = sc
                        best_ti = ti
                        best_cx = px_b + hx
                        best_cy = py_b + hy

                # Thresholds & guards: minion-dot exclusion for ALL 3 ward types + terrain diff check
                if best_ti < 0:
                    continue
                if minion_excl[best_cy, best_cx] != 0:
                    continue
                min_sc = 0.78 if best_ti == 2 else (0.68 if best_ti == 1 else 0.64)
                if best_sc < min_sc:
                    continue
                if self.terrain_med is not None:
                    ty0, ty1 = max(0, best_cy - 5), min(CANON_MAP_SZ, best_cy + 6)
                    tx0, tx1 = max(0, best_cx - 5), min(CANON_MAP_SZ, best_cx + 6)
                    tdiff = float(cv2.absdiff(mm_bgr[ty0:ty1, tx0:tx1], self.terrain_med[ty0:ty1, tx0:tx1]).mean())
                    if tdiff < 20.0:
                        continue
                isolated = 1 if known_vis[best_cy, best_cx] == 0 else 0
                fl_mean = 0.0
                if fog_lift is not None:
                    fy0, fy1 = max(0, best_cy - 9), min(CANON_MAP_SZ, best_cy + 10)
                    fx0, fx1 = max(0, best_cx - 9), min(CANON_MAP_SZ, best_cx + 10)
                    fl_mean = float(fog_lift[fy0:fy1, fx0:fx1].mean())
                raw_hits.append((best_sc, best_cx, best_cy, side_i, best_ti, round(fl_mean, 1), isolated))

        # Spatial NMS (min 7px between same-side ward hits)
        raw_hits.sort(reverse=True)
        out: list[tuple[int, int, int, int, float, float, int]] = []
        for sc, cx, cy, side_i, ti, fl_m, iso in raw_hits:
            if any(o[2] == side_i and math.hypot(cx - o[0], cy - o[1]) < 7.0 for o in out):
                continue
            out.append((cx, cy, side_i, ti, round(sc, 3), fl_m, iso))
        return out

    def _extract_jungle_camps(self, mm_hsv: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        up_count = 0
        for cid, (cx, cy) in self._camp_px.items():
            x0, y0 = max(0, cx - 7), max(0, cy - 7)
            x1, y1 = min(CANON_MAP_SZ, cx + 8), min(CANON_MAP_SZ, cy + 8)
            sub = mm_hsv[y0:y1, x0:x1]
            h, s, v = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
            orange_gold = float(((h >= 6) & (h <= 36) & (s >= 65) & (v >= 72)).mean())
            purple_epic = float(((h >= 125) & (h <= 165) & (s >= 70) & (v >= 85)).mean())
            hourglass = float(((s <= 48) & (v >= 150)).mean())
            if cid == "baron_pit" and purple_epic >= 0.08:
                state = "up"
            elif cid == "dragon_pit" and (orange_gold >= 0.07 or float(((s >= 80) & (v >= 110)).mean()) >= 0.16):
                state = "up"
            elif orange_gold >= 0.08:
                state = "up"
            elif hourglass >= 0.09:
                state = "respawning"
            else:
                state = "cleared"
            out[f"camp_{cid}"] = state
            if state == "up":
                up_count += 1
        out["map_camps_up_count"] = up_count
        return out

    def _extract_minion_waves(
        self,
        mm_hsv: np.ndarray,
        cam_mask: np.ndarray,
        locked_pts: list[tuple[int, int]],
        ward_pts: list[tuple[int, int]] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[int, int]]]:
        """Segment blue & red lane minion dots & cluster 1D waves to isolate front-most / clash wave."""
        excl = self.tower_excl_mask.copy()
        if cam_mask.any():
            excl[cam_mask] = 1
        for lx, ly in locked_pts:
            cv2.circle(excl, (lx, ly), 14, 1, -1)
        if ward_pts:
            for wx, wy in ward_pts:
                cv2.circle(excl, (wx, wy), 8, 1, -1)

        h, s, v = mm_hsv[:, :, 0], mm_hsv[:, :, 1], mm_hsv[:, :, 2]
        not_excl = excl == 0
        blue_dots = (h >= 84) & (h <= 122) & (s >= 95) & (v >= 110) & not_excl
        red_dots = ((h <= 10) | (h >= 168)) & (s >= 120) & (v >= 110) & not_excl

        out: dict[str, Any] = {}
        minion_pts: list[tuple[int, int]] = []
        for lane, lmask in self.lane_masks.items():
            pts = LANE_POLYLINES[lane]
            bf_val: float | None = None
            rf_val: float | None = None
            for side, dot_mask in (("blue", blue_dots), ("red", red_dots)):
                m = (dot_mask & lmask).astype(np.uint8) * 255
                num, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
                lane_dots: list[tuple[float, int]] = []
                total_cnt = 0
                for i in range(1, num):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    if area < 4 or area > 260:
                        continue
                    est = max(1, int(round(area / 18.0)))
                    total_cnt += est
                    cx_c, cy_c = float(cents[i][0]), float(cents[i][1])
                    minion_pts.append((int(round(cx_c)), int(round(cy_c))))
                    lane_dots.append((_polyline_progress(cx_c / CANON_MAP_SZ, cy_c / CANON_MAP_SZ, pts), est))
                front_p, wave_sz = _cluster_lane_dots(lane_dots, side, max_gap=0.08)
                out[f"wave_{lane}_{side}_front"] = front_p
                out[f"wave_{lane}_{side}_size"] = wave_sz
                # Keep legacy columns synced with wave front / total count
                out[f"minions_{lane}_{side}_count"] = total_cnt
                out[f"minions_{lane}_{side}_front"] = front_p
                if side == "blue":
                    bf_val = front_p
                else:
                    rf_val = front_p
            if bf_val is not None and rf_val is not None and abs(bf_val - rf_val) <= 0.09:
                out[f"wave_{lane}_clash_pos"] = round((bf_val + rf_val) / 2.0, 4)
            else:
                out[f"wave_{lane}_clash_pos"] = None
        return out, minion_pts

    def extract(self, frame: np.ndarray, t_sec: float) -> dict[str, Any]:
        mm_mode, rect = detect_minimap_rect(frame)
        out: dict[str, Any] = {"minimap_mode": mm_mode}
        if mm_mode == "hidden":
            return out

        x0, y0, x1, y1 = rect
        mm_bgr = cv2.resize(frame[y0:y1, x0:x1], (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
        mm_hsv = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2HSV)
        cam_mask = self._detect_camera_box_mask(mm_hsv)

        # 1. Champions (iterative occlusion-peeling + top-K hypotheses + overlap clusters)
        champs, champ_cands, clusters, locked_pts = self._track_champions_stage1(
            mm_bgr, mm_hsv, cam_mask, t_sec, is_enlarged=(mm_mode == "enlarged")
        )
        for ch in champs:
            p = f"p{ch['p_idx']}"
            out[f"{p}_map_x"] = ch["x_norm"]
            out[f"{p}_map_y"] = ch["y_norm"]
            out[f"{p}_sr_x"] = ch["sr_x"]
            out[f"{p}_sr_y"] = ch["sr_y"]
            out[f"{p}_map_vis"] = ch["visible"]
            out[f"{p}_map_meas"] = ch["measured"]
            out[f"{p}_map_conf"] = ch["conf"]
            out[f"{p}_map_state"] = ch["state"]

        # Pairwise champion distances (provisional; Stage-2 recomputes from reconciled tracks)
        for i in range(10):
            xi, yi = champs[i]["sr_x"], champs[i]["sr_y"]
            nearest_enemy = None
            for j in range(10):
                if i == j:
                    continue
                xj, yj = champs[j]["sr_x"], champs[j]["sr_y"]
                d = round(math.hypot(xi - xj, yi - yj), 1) if (xi is not None and xj is not None) else None
                if i < j:
                    out[f"dist_p{i}_p{j}"] = d
                if d is not None and ((i < 5) != (j < 5)):
                    if nearest_enemy is None or d < nearest_enemy:
                        nearest_enemy = d
            out[f"p{i}_nearest_enemy_dist"] = nearest_enemy

        # 2. Infrastructure raw (10 Hz, NO permanent latching!)
        tw_obs, pl_obs, inh_obs, alive_vis_pts = self._extract_infrastructure_raw(mm_bgr, mm_hsv, cam_mask, locked_pts)
        # Provisional alive/plate fields (Stage-2 overwrites with reconciled top-HUD + monotonic state)
        for tid, (asc, _occ) in tw_obs.items():
            out[f"tower_{tid}_alive"] = asc >= 0.35
        for iid, (asc, dsc, _occ) in inh_obs.items():
            out[f"inhib_{iid}_alive"] = not (dsc > asc and dsc >= 0.40)

        # 3. Minion waves (10 Hz) — computed before wards so minion vision circles exclude ward false-fog
        wave_out, minion_pts = self._extract_minion_waves(mm_hsv, cam_mask, locked_pts)
        out.update(wave_out)

        # 4. Ward candidates + fog-of-war brightness lift (skip on caster-enlarged minimap; Stage-2 bridges cleanly)
        if mm_mode == "enlarged":
            ward_obs = []
        else:
            ward_obs = self._extract_ward_candidates(mm_bgr, mm_hsv, cam_mask, locked_pts, alive_vis_pts, minion_pts)

        # 5. Jungle camps (10 Hz)
        out.update(self._extract_jungle_camps(mm_hsv))

        # Internal Stage-2 observation packets (stripped automatically before Parquet write!)
        out["_mm_champ_cands"] = champ_cands
        out["_mm_clusters"] = clusters
        out["_mm_tw_obs"] = tw_obs
        out["_mm_pl_obs"] = pl_obs
        out["_mm_inh_obs"] = inh_obs
        out["_mm_ward_obs"] = ward_obs
        return out
