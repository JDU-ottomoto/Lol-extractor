"""Zone 4: Bottom-Right Minimap extractor (10 fps champion tracking + distances, towers, plates, jungle, minions)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layout import (
    JUNGLE_CAMP_COORDS,
    LANE_POLYLINES,
    TOWER_COORDS,
    detect_minimap_rect,
)
from .ocr_digits import PROFILES_DIR, DigitReader

CANON_MAP_SZ = 270
SR_UNITS = 15000.0
CHAMP_ICON_SZ = 16  # Inner inscribed square inside circular 22px minimap portrait (35x faster unmasked NCC!)
LOCAL_SEARCH_RAD = 28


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
    seg_lens = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        seg_lens.append(math.hypot(x1 - x0, y1 - y0))
    total = sum(seg_lens) + 1e-6
    best_dist = 1e9
    best_prog = 0.0
    cum = 0.0
    for (x0, y0), (x1, y1), sl in zip(pts[:-1], pts[1:], seg_lens):
        dx, dy = x1 - x0, y1 - y0
        t = ((nx - x0) * dx + (ny - y0) * dy) / (sl * sl + 1e-9)
        t = max(0.0, min(1.0, t))
        px, py = x0 + t * dx, y0 + t * dy
        d = math.hypot(nx - px, ny - py)
        if d < best_dist:
            best_dist = d
            best_prog = (cum + t * sl) / total
        cum += sl
    return round(best_prog, 4)


class MinimapZoneExtractor:
    """Extracts 10 fps minimap champion positions, pairwise distances, towers, plates, jungle, and minions."""

    def __init__(
        self,
        reader: DigitReader,
        dd_dir: Path,
        roster_champ_ids: list[str],
        profile_dir: Path | None = None,
    ) -> None:
        self.reader = reader
        self.dd_dir = dd_dir
        self.roster_champ_ids = roster_champ_ids  # 10 champs: 0..4 Blue, 5..9 Red
        self.profile_dir = profile_dir or PROFILES_DIR

        # Load clean terrain median reference (for foreground camp/tower diffing)
        med_path = self.profile_dir / "minimap_terrain_median.png"
        self.terrain_med: np.ndarray | None = (
            cv2.resize(cv2.imread(str(med_path)), (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
            if med_path.exists()
            else None
        )

        # Build inner inscribed square templates (16x16) for ONLY the 10 draft champions!
        # Unmasked OpenCV matchTemplate on 16x16 runs ~35x faster than masked matchTemplate on CPU (~0.4ms per champ!).
        self.champ_tmpls: list[np.ndarray | None] = []
        for cid in roster_champ_ids:
            p = dd_dir / "icons" / f"{cid}.png"
            im = cv2.imread(str(p)) if p.exists() else None
            if im is None:
                self.champ_tmpls.append(None)
            else:
                # Inner inscribed square of the circular portrait (crop 17% margin from each side of DDragon square!)
                h, w = im.shape[:2]
                crop = im[int(h * 0.17):int(h * 0.83), int(w * 0.17):int(w * 0.83)]
                self.champ_tmpls.append(cv2.resize(crop, (CHAMP_ICON_SZ, CHAMP_ICON_SZ), interpolation=cv2.INTER_AREA))

        # Precompute lane masks & tower exclusion mask (for clean minion segmentation!)
        self.lane_masks = _build_lane_masks(CANON_MAP_SZ, thickness=22)
        self.tower_exclusion_mask = np.zeros((CANON_MAP_SZ, CANON_MAP_SZ), dtype=bool)
        for _tid, (_, _, _, nx, ny) in TOWER_COORDS.items():
            tx, ty = int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ))
            cv2.circle(self.tower_exclusion_mask.view(np.uint8), (tx, ty), 12, 1, -1)

        # Tracking state (for 10 fps local-window kinematic tracking & debounced tower/plate state!)
        self._last_pos: dict[int, tuple[int, int, float]] = {}  # p_idx -> (cx, cy, last_t_sec)
        self._miss_streak: dict[int, int] = {i: 0 for i in range(10)}
        self._plate_state: dict[str, int] = {tid: 5 for tid, (_, _, tier, _, _) in TOWER_COORDS.items() if tier in (1, 2, 3)}
        self._plate_pending: dict[str, tuple[int, int]] = {}  # tid -> (candidate_val, streak)
        self._tower_alive: dict[str, bool] = {tid: True for tid in TOWER_COORDS}
        self._tower_dead_streak: dict[str, int] = {tid: 0 for tid in TOWER_COORDS}
        self._static_frame_counter = 0
        self._cached_static: dict[str, Any] = {}

    def _ring_team_score(self, mm_hsv: np.ndarray, cx: int, cy: int, side: str) -> float:
        """Measure fraction of blue or red team-border ring pixels around candidate champion center."""
        r_in, r_out = 9, 14
        x0, y0 = max(0, cx - r_out), max(0, cy - r_out)
        x1, y1 = min(CANON_MAP_SZ, cx + r_out + 1), min(CANON_MAP_SZ, cy + r_out + 1)
        sub = mm_hsv[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        ring = (d2 >= r_in * r_in) & (d2 <= r_out * r_out)
        if not ring.any():
            return 0.0
        h, s, v = sub[:, :, 0][ring], sub[:, :, 1][ring], sub[:, :, 2][ring]
        if side == "blue":
            # Cyan/Blue team ring on minimap
            hit = (h >= 85) & (h <= 125) & (s >= 90) & (v >= 85)
        else:
            # Red/Crimson team ring on minimap
            hit = ((h <= 12) | (h >= 165)) & (s >= 95) & (v >= 80)
        return float(hit.mean())

    def track_champions(self, mm_bgr: np.ndarray, mm_hsv: np.ndarray, t_sec: float) -> list[dict[str, Any]]:
        """Track all 10 known champions on the 270x270 minimap using local-window + full-map fallback."""
        half = CHAMP_ICON_SZ // 2
        candidates: list[tuple[float, int, int, int, float]] = []  # (combined, p_idx, cx, cy, ncc)

        for p_idx, tmpl in enumerate(self.champ_tmpls):
            if tmpl is None:
                continue
            side = "blue" if p_idx < 5 else "red"
            best_cx, best_cy, best_ncc, best_comb = -1, -1, 0.0, -1.0

            # Try fast local window around t - 0.1s position first!
            used_local = False
            if p_idx in self._last_pos:
                lx, ly, lt = self._last_pos[p_idx]
                if 0.0 <= t_sec - lt <= 1.2:
                    rx0 = max(0, lx - LOCAL_SEARCH_RAD - half)
                    ry0 = max(0, ly - LOCAL_SEARCH_RAD - half)
                    rx1 = min(CANON_MAP_SZ, lx + LOCAL_SEARCH_RAD + half + 1)
                    ry1 = min(CANON_MAP_SZ, ly + LOCAL_SEARCH_RAD + half + 1)
                    if rx1 - rx0 >= CHAMP_ICON_SZ + 2 and ry1 - ry0 >= CHAMP_ICON_SZ + 2:
                        res = cv2.matchTemplate(mm_bgr[ry0:ry1, rx0:rx1], tmpl, cv2.TM_CCOEFF_NORMED)
                        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                        _, mx, _, mloc = cv2.minMaxLoc(res)
                        cx, cy = rx0 + mloc[0] + half, ry0 + mloc[1] + half
                        ring_s = self._ring_team_score(mm_hsv, cx, cy, side)
                        comb = mx + 0.35 * ring_s
                        if mx >= 0.44 and ring_s >= 0.10:
                            best_cx, best_cy, best_ncc, best_comb = cx, cy, float(mx), float(comb)
                            used_local = True

            # Full-map search fallback (throttle to every 3rd frame if champion has been absent/dead >1s to save CPU!)
            if not used_local:
                ms = self._miss_streak.get(p_idx, 0)
                if ms > 10 and (ms % 3 != 0):
                    self._miss_streak[p_idx] = ms + 1
                    continue
                res = cv2.matchTemplate(mm_bgr, tmpl, cv2.TM_CCOEFF_NORMED)
                res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
                # Inspect top-4 spatial peaks so team ring color picks the true portrait over terrain noise!
                res_copy = res.copy()
                for _ in range(4):
                    _, mx, _, mloc = cv2.minMaxLoc(res_copy)
                    if mx < 0.34:
                        break
                    cx, cy = mloc[0] + half, mloc[1] + half
                    ring_s = self._ring_team_score(mm_hsv, cx, cy, side)
                    comb = float(mx) + 0.40 * ring_s
                    if comb > best_comb and ring_s >= 0.08:
                        best_cx, best_cy, best_ncc, best_comb = cx, cy, float(mx), comb
                    # Suppress 15px neighborhood for next peak
                    x0s, y0s = max(0, mloc[0] - 12), max(0, mloc[1] - 12)
                    x1s, y1s = min(res_copy.shape[1], mloc[0] + 13), min(res_copy.shape[0], mloc[1] + 13)
                    res_copy[y0s:y1s, x0s:x1s] = -1.0

            if best_cx >= 0 and best_ncc >= 0.38:
                candidates.append((best_comb, p_idx, best_cx, best_cy, best_ncc))

        # Greedy 1-to-1 assignment (higher score wins; allow close champions within 6px only for opposite teams)
        candidates.sort(reverse=True)
        assigned: dict[int, tuple[int, int, float]] = {}
        claimed_same_team: list[tuple[str, int, int]] = []
        for comb, p_idx, cx, cy, ncc in candidates:
            side = "blue" if p_idx < 5 else "red"
            if any(s == side and math.hypot(cx - ox, cy - oy) < 8.0 for s, ox, oy in claimed_same_team):
                continue
            assigned[p_idx] = (cx, cy, ncc)
            claimed_same_team.append((side, cx, cy))
            self._last_pos[p_idx] = (cx, cy, t_sec)

        results: list[dict[str, Any]] = []
        for p_idx in range(10):
            if p_idx in assigned:
                self._miss_streak[p_idx] = 0
                cx, cy, ncc = assigned[p_idx]
                nx = round(cx / CANON_MAP_SZ, 4)
                ny = round(cy / CANON_MAP_SZ, 4)
                results.append({
                    "p_idx": p_idx,
                    "x_norm": nx,
                    "y_norm": ny,
                    "sr_x": round(nx * SR_UNITS, 1),
                    "sr_y": round((1.0 - ny) * SR_UNITS, 1),
                    "visible": True,
                    "measured": True,
                    "conf": round(ncc, 3),
                })
            else:
                self._miss_streak[p_idx] = self._miss_streak.get(p_idx, 0) + 1
                if p_idx in self._last_pos and (t_sec - self._last_pos[p_idx][2]) <= 1.5:
                    # Short carry-forward across brief minimap stacking/occlusion (explicitly flagged measured=False!)
                    lx, ly, _ = self._last_pos[p_idx]
                    nx = round(lx / CANON_MAP_SZ, 4)
                    ny = round(ly / CANON_MAP_SZ, 4)
                    results.append({
                        "p_idx": p_idx,
                        "x_norm": nx,
                        "y_norm": ny,
                        "sr_x": round(nx * SR_UNITS, 1),
                        "sr_y": round((1.0 - ny) * SR_UNITS, 1),
                        "visible": False,
                        "measured": False,
                        "conf": 0.0,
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
                    })
        return results

    def _extract_towers_and_plates(self, mm_bgr: np.ndarray, mm_hsv: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        blue_alive = 0
        red_alive = 0
        blue_plates_total = 0
        red_plates_total = 0

        for tid, (side, _lane, tier, nx, ny) in TOWER_COORDS.items():
            cx, cy = int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ))
            x0, y0 = max(0, cx - 9), max(0, cy - 9)
            x1, y1 = min(CANON_MAP_SZ, cx + 10), min(CANON_MAP_SZ, cy + 10)
            sub_hsv = mm_hsv[y0:y1, x0:x1]
            h, s, v = sub_hsv[:, :, 0], sub_hsv[:, :, 1], sub_hsv[:, :, 2]
            if side == "blue":
                color_frac = float(((h >= 85) & (h <= 125) & (s >= 65) & (v >= 70)).mean())
            else:
                color_frac = float((((h <= 12) | (h >= 165)) & (s >= 75) & (v >= 65)).mean())
            obs_alive = color_frac >= 0.12
            if self._tower_alive[tid]:
                if obs_alive:
                    self._tower_dead_streak[tid] = 0
                else:
                    # Require 6 consecutive 2Hz checks (3.0s) before declaring a tower destroyed (prevents champ occlusion!)
                    self._tower_dead_streak[tid] += 1
                    if self._tower_dead_streak[tid] >= 6:
                        self._tower_alive[tid] = False
            alive = self._tower_alive[tid]
            out[f"tower_{tid}_alive"] = alive
            if alive:
                if side == "blue":
                    blue_alive += 1
                else:
                    red_alive += 1

            # Turret plates (digits 1..5 inside shield icon on living T1/T2/T3 towers, debounced across 3 checks!)
            if tier in (1, 2, 3):
                if not alive:
                    self._plate_state[tid] = 0
                    out[f"plate_{tid}"] = 0
                else:
                    px0, py0 = max(0, cx - 7), max(0, cy - 7)
                    px1, py1 = min(CANON_MAP_SZ, cx + 8), min(CANON_MAP_SZ, cy + 8)
                    patch = mm_bgr[py0:py1, px0:px1]
                    txt, conf = self.reader.read_text(patch, bank="plate_micro", allowed="12345", mode="plate", min_h=4, min_score=0.38)
                    if len(txt) == 1 and txt.isdigit() and conf >= 0.42:
                        val = int(txt)
                        if val < self._plate_state[tid]:
                            cand, stk = self._plate_pending.get(tid, (val, 0))
                            if cand == val:
                                stk += 1
                            else:
                                cand, stk = val, 1
                            self._plate_pending[tid] = (cand, stk)
                            if stk >= 3:
                                self._plate_state[tid] = val
                                self._plate_pending.pop(tid, None)
                        elif val == self._plate_state[tid]:
                            self._plate_pending.pop(tid, None)
                    out[f"plate_{tid}"] = self._plate_state[tid]
                if side == "blue":
                    blue_plates_total += out[f"plate_{tid}"]
                else:
                    red_plates_total += out[f"plate_{tid}"]

        out["map_blue_towers_alive"] = blue_alive
        out["map_red_towers_alive"] = red_alive
        out["map_blue_plates_total"] = blue_plates_total
        out["map_red_plates_total"] = red_plates_total
        return out

    def _extract_jungle_camps(self, mm_hsv: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        up_count = 0
        for cid, (nx, ny) in JUNGLE_CAMP_COORDS.items():
            cx, cy = int(round(nx * CANON_MAP_SZ)), int(round(ny * CANON_MAP_SZ))
            x0, y0 = max(0, cx - 7), max(0, cy - 7)
            x1, y1 = min(CANON_MAP_SZ, cx + 8), min(CANON_MAP_SZ, cy + 8)
            sub = mm_hsv[y0:y1, x0:x1]
            h, s, v = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
            # Camp UP: warm orange/gold/amber icon (or purple Baron/Grubs in baron_pit, bright colored dragon in dragon_pit!)
            orange_gold = float(((h >= 6) & (h <= 36) & (s >= 65) & (v >= 72)).mean())
            purple_epic = float(((h >= 125) & (h <= 165) & (s >= 70) & (v >= 85)).mean())
            # Respawn hourglass: crisp bright silver/white vertical bar (low sat, high val)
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

    def _extract_minions(self, mm_hsv: np.ndarray, champs: list[dict[str, Any]]) -> dict[str, Any]:
        """Segment blue & red lane minion dots along Top, Mid, Bot corridors."""
        # Exclude champion circles & fixed tower icons so only minion dots remain!
        excl = self.tower_exclusion_mask.copy()
        for ch in champs:
            if ch["x_norm"] is not None:
                cx = int(round(ch["x_norm"] * CANON_MAP_SZ))
                cy = int(round(ch["y_norm"] * CANON_MAP_SZ))
                cv2.circle(excl.view(np.uint8), (cx, cy), 15, 1, -1)

        h, s, v = mm_hsv[:, :, 0], mm_hsv[:, :, 1], mm_hsv[:, :, 2]
        blue_dots = (h >= 84) & (h <= 122) & (s >= 95) & (v >= 110) & (~excl)
        red_dots = ((h <= 10) | (h >= 168)) & (s >= 120) & (v >= 110) & (~excl)

        out: dict[str, Any] = {}
        for lane, lmask in self.lane_masks.items():
            pts = LANE_POLYLINES[lane]
            for side, dot_mask in (("blue", blue_dots), ("red", red_dots)):
                m = (dot_mask & lmask).astype(np.uint8) * 255
                num, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
                progs: list[float] = []
                est_count = 0
                for i in range(1, num):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    if area < 4 or area > 260:
                        continue
                    # Each single minion circle on 270x270 map is ~14-22 px^2; merged clumps divide cleanly!
                    est_count += max(1, int(round(area / 18.0)))
                    cx_c, cy_c = float(cents[i][0]) / CANON_MAP_SZ, float(cents[i][1]) / CANON_MAP_SZ
                    progs.append(_polyline_progress(cx_c, cy_c, pts))
                out[f"minions_{lane}_{side}_count"] = est_count
                if progs:
                    # Front-most pushed position (max for blue pushing toward red, min for red pushing toward blue)
                    front = max(progs) if side == "blue" else min(progs)
                    out[f"minions_{lane}_{side}_front"] = front
                else:
                    out[f"minions_{lane}_{side}_front"] = None
        return out

    def extract(self, frame: np.ndarray, t_sec: float) -> dict[str, Any]:
        mm_mode, rect = detect_minimap_rect(frame)
        out: dict[str, Any] = {"minimap_mode": mm_mode}
        if mm_mode == "hidden":
            return out

        x0, y0, x1, y1 = rect
        mm_bgr = cv2.resize(frame[y0:y1, x0:x1], (CANON_MAP_SZ, CANON_MAP_SZ), interpolation=cv2.INTER_AREA)
        mm_hsv = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2HSV)

        # 1. Champion positions (every 10fps frame!)
        champs = self.track_champions(mm_bgr, mm_hsv, t_sec)
        for ch in champs:
            p = f"p{ch['p_idx']}"
            out[f"{p}_map_x"] = ch["x_norm"]
            out[f"{p}_map_y"] = ch["y_norm"]
            out[f"{p}_sr_x"] = ch["sr_x"]
            out[f"{p}_sr_y"] = ch["sr_y"]
            out[f"{p}_map_vis"] = ch["visible"]
            out[f"{p}_map_meas"] = ch["measured"]
            out[f"{p}_map_conf"] = ch["conf"]

        # 2. Pairwise champion distances (all 45 pairs in SR units + nearest enemy distance per player!)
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

        # 3. Towers, plates, jungle camps, minions (recompute every 5th 10fps frame = 2 Hz — ultra-fast & crisp!)
        if self._static_frame_counter % 5 == 0 or not self._cached_static:
            st: dict[str, Any] = {}
            st.update(self._extract_towers_and_plates(mm_bgr, mm_hsv))
            st.update(self._extract_jungle_camps(mm_hsv))
            st.update(self._extract_minions(mm_hsv, champs))
            self._cached_static = st
        self._static_frame_counter += 1
        out.update(self._cached_static)

        return out
