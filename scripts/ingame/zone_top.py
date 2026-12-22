"""Zone 1: Top-Left Objective Timers & Top-Center Scoreboard extractor (10 fps with dirty-ROI gating)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .layout import (
    BARON_PROG_BAR_ROIS,
    BARON_SEARCH_ROIS,
    BLUE_DRAGON_SLOTS,
    RED_DRAGON_SLOTS,
    TOP_GOLD_ANCHOR_ROIS,
    TOP_LEFT_STRIP,
    TOP_ROIS,
    TOP_TOWER_ANCHOR_ROIS,
)
from .ocr_digits import DigitReader


def _ncc_unit(vec: np.ndarray, patch_bgr: np.ndarray) -> float:
    g = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    g = g - g.mean()
    denom = float(np.linalg.norm(g))
    if denom < 1e-6:
        return 0.0
    return float((g / denom) @ vec)


def _detect_pill_side(b_pill: np.ndarray, r_pill: np.ndarray) -> str:
    bhsv = cv2.cvtColor(b_pill, cv2.COLOR_BGR2HSV)
    rhsv = cv2.cvtColor(r_pill, cv2.COLOR_BGR2HSV)
    b_on = float(((bhsv[:, :, 0] >= 95) & (bhsv[:, :, 0] <= 125) & (bhsv[:, :, 1] > 120) & (bhsv[:, :, 2] > 110)).mean()) > 0.22
    r_on = float((((rhsv[:, :, 0] <= 12) | (rhsv[:, :, 0] >= 168)) & (rhsv[:, :, 1] > 120) & (rhsv[:, :, 2] > 110)).mean()) > 0.22
    if b_on and not r_on:
        return "blue"
    if r_on and not b_on:
        return "red"
    return "none"


def _is_gold_consistent(
    bg: float | None,
    rg: float | None,
    pval: float | None,
    pside: str,
    prev_bg: float | None,
    prev_rg: float | None,
) -> tuple[bool, bool]:
    if bg is None or rg is None or not (2.0 <= bg <= 150.0) or not (2.0 <= rg <= 150.0):
        return False, False
    diff = bg - rg
    if pside == "blue":
        pill_ok = pval is not None and pval > 0 and abs(diff - pval) <= 0.15
    elif pside == "red":
        pill_ok = pval is not None and pval < 0 and abs(diff - pval) <= 0.15
    else:
        pill_ok = abs(diff) <= 0.55
    bg_ok = prev_bg is None or (-0.05 <= (bg - prev_bg) <= 2.5)
    rg_ok = prev_rg is None or (-0.05 <= (rg - prev_rg) <= 2.5)
    return pill_ok, (bg_ok and rg_ok)


def _roi_sig(crop: np.ndarray) -> np.ndarray:
    return cv2.resize(crop, (16, 10), interpolation=cv2.INTER_AREA).astype(np.int16)


def _classify_dragon_element(crop: np.ndarray) -> str | None:
    """Classify elemental dragon icon by HSV color signature (returns None if empty dark slot)."""
    inner = crop[3:-3, 3:-3]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    # Real dragon icon has bright crisp pixels (V > 110) with clear contrast against dark scoreboard bar!
    fg = (hsv[:, :, 2] > 110) & ((hsv[:, :, 1] > 45) | (hsv[:, :, 2] > 165))
    if float(fg.mean()) < 0.14:
        return None
    h_vals = hsv[:, :, 0][fg]
    s_vals = hsv[:, :, 1][fg]
    v_vals = hsv[:, :, 2][fg]
    med_s = float(np.median(s_vals))
    med_h = float(np.median(h_vals))
    med_v = float(np.median(v_vals))

    # Cloud dragon: crisp silver/white/very low saturation
    if med_s < 42 and med_v > 145:
        return "cloud"
    # Infernal: fiery red / red-orange (H <= 14 or H >= 165, requires strong saturation so dim red terrain doesn't false-trigger!)
    if (med_h <= 14 or med_h >= 165) and med_s >= 95:
        return "infernal"
    # Mountain: warm amber/brown/orange (14 < H <= 28)
    if 14 < med_h <= 28 and med_s >= 75:
        return "mountain"
    # Chemtech: vibrant yellow-green / lime (28 < H <= 65)
    if 28 < med_h <= 65 and med_s >= 80:
        return "chemtech"
    # Ocean: green-teal / seafoam (65 < H <= 92)
    if 65 < med_h <= 92 and med_s >= 70:
        return "ocean"
    # Hextech: crisp electric cyan-blue (92 < H <= 125)
    if 92 < med_h <= 125 and med_s >= 60:
        return "hextech"
    return None


def _classify_left_objective_kind(icon_crop: np.ndarray, clock_sec: int | None) -> str:
    """Classify top-left purple objective icon: voidgrubs / herald / baron."""
    hsv = cv2.cvtColor(icon_crop, cv2.COLOR_BGR2HSV)
    fg = hsv[:, :, 2] > 70
    if float(fg.mean()) < 0.06:
        return "none"
    # In League of Legends (Season 2026):
    # Voidgrubs appear early (0:00..~14:00), Rift Herald ~14:00..20:00 (or 25:00), Baron after 20:00/25:00.
    # Also visually: Baron icon is bright violet/purple with 3 eyes; Voidgrubs is darker/rounder purple;
    # Rift Herald has distinct crab shell / brighter magenta-purple tint.
    med_h = float(np.median(hsv[:, :, 0][fg]))
    if 28 <= med_h <= 75:
        # Green/lime top-left icon (e.g., Chemtech/Ocean dragon shifted left when Baron/Grubs finished!)
        return "dragon_only"
    if clock_sec is not None:
        if clock_sec < 13 * 60 + 45:
            return "voidgrubs"
        if clock_sec < 19 * 60 + 50:
            return "herald"
        return "baron"
    return "baron"


def match_baron_powerplay_side(
    frame: np.ndarray,
    tmpl_gray: np.ndarray,
    side: str,
) -> tuple[float, float, float, tuple[int, int]]:
    """Match 26x26 Baron head icon inside slide-in corridor & measure lavender progress bar."""
    x0, y0, x1, y1 = BARON_SEARCH_ROIS[side]
    roi = frame[y0:y1, x0:x1]
    roi_g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    th, tw = tmpl_gray.shape[:2]
    res = cv2.matchTemplate(roi_g, tmpl_gray, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    lx, ly = int(loc[0]), int(loc[1])
    patch = roi[ly:ly + th, lx:lx + tw]
    phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    purp = float(((phsv[:, :, 0] >= 122) & (phsv[:, :, 0] <= 154) & (phsv[:, :, 1] > 55) & (phsv[:, :, 2] > 45)).mean())
    bx0, by0, bx1, by1 = BARON_PROG_BAR_ROIS[side]
    bhsv = cv2.cvtColor(frame[by0:by1, bx0:bx1], cv2.COLOR_BGR2HSV)
    bar_p = float(((bhsv[:, :, 0] >= 122) & (bhsv[:, :, 0] <= 154) & (bhsv[:, :, 1] > 65) & (bhsv[:, :, 2] > 120)).mean())
    return float(mx), purp, bar_p, (x0 + lx, y0 + ly)


class TopZoneExtractor:
    """Extracts Top-Left objectives & Top-Center scoreboard with per-ROI dirty gating."""

    def __init__(self, reader: DigitReader) -> None:
        self.reader = reader
        self._sigs: dict[str, np.ndarray] = {}
        self._cache: dict[str, Any] = {}
        self._gold_anchors: dict[str, np.ndarray] = {}
        self._tower_anchors: dict[str, np.ndarray] = {}
        self._baron_tmpl_gray: np.ndarray | None = None
        self._load_gold_anchors()
        self._load_tower_anchors()
        self._load_baron_anchors()

    def _load_baron_anchors(self) -> None:
        ap = self.reader.profile_dir / "top_baron_anchors.npz"
        if not ap.exists():
            return
        arrs = np.load(str(ap))
        if "baron_icon_gray" in arrs:
            self._baron_tmpl_gray = arrs["baron_icon_gray"].astype(np.uint8)

    def detect_baron_powerplay(self, frame: np.ndarray) -> dict[str, Any]:
        """Detect Blue/Red Baron Powerplay bubble directly from the top-HUD side card."""
        if self._baron_tmpl_gray is None:
            return {
                "baron_active_side": None,
                "baron_ncc": None,
                "baron_bar_purple_frac": None,
                "baron_blue_ncc": None,
                "baron_red_ncc": None,
                "baron_blue_purp": None,
                "baron_red_purp": None,
                "baron_blue_bar_p": 0.0,
                "baron_red_bar_p": 0.0,
                "baron_pos": None,
            }
        b_ncc, b_purp, b_bar, b_pos = match_baron_powerplay_side(frame, self._baron_tmpl_gray, "blue")
        r_ncc, r_purp, r_bar, r_pos = match_baron_powerplay_side(frame, self._baron_tmpl_gray, "red")
        b_hit = b_ncc >= 0.75 and b_purp >= 0.60
        r_hit = r_ncc >= 0.75 and r_purp >= 0.60
        if b_hit and r_hit:
            active = "blue" if b_ncc >= r_ncc else "red"
        elif b_hit:
            active = "blue"
        elif r_hit:
            active = "red"
        else:
            active = None
        if active == "blue":
            best_ncc, best_bar, best_pos = b_ncc, b_bar, b_pos
        elif active == "red":
            best_ncc, best_bar, best_pos = r_ncc, r_bar, r_pos
        else:
            if b_ncc >= r_ncc:
                best_ncc, best_bar, best_pos = b_ncc, b_bar, b_pos
            else:
                best_ncc, best_bar, best_pos = r_ncc, r_bar, r_pos
        return {
            "baron_active_side": active,
            "baron_ncc": round(best_ncc, 4),
            "baron_bar_purple_frac": round(best_bar, 4),
            "baron_blue_ncc": round(b_ncc, 4),
            "baron_red_ncc": round(r_ncc, 4),
            "baron_blue_purp": round(b_purp, 4),
            "baron_red_purp": round(r_purp, 4),
            "baron_blue_bar_p": round(b_bar, 4),
            "baron_red_bar_p": round(r_bar, 4),
            "baron_pos": best_pos,
        }

    def _load_tower_anchors(self) -> None:
        ap = self.reader.profile_dir / "top_tower_anchors.npz"
        if not ap.exists():
            return
        arrs = np.load(str(ap))
        for k in ("blue_tower_icon", "red_tower_icon"):
            if k in arrs:
                v = arrs[k].astype(np.float32).ravel()
                v = v - v.mean()
                norm = float(np.linalg.norm(v))
                if norm > 1e-6:
                    self._tower_anchors[k] = v / norm

    def is_tower_bar_visible(self, frame: np.ndarray) -> tuple[bool, float]:
        # Do NOT depend on blue_coin/red_coin because coins shift horizontally when tower count becomes 2 digits (10/11)!
        if "blue_tower_icon" not in self._tower_anchors or "red_tower_icon" not in self._tower_anchors:
            return self.is_gold_bar_visible(frame)
        b_ncc = _ncc_unit(self._tower_anchors["blue_tower_icon"], self._crop(frame, TOP_TOWER_ANCHOR_ROIS["blue_tower_icon"]))
        r_ncc = _ncc_unit(self._tower_anchors["red_tower_icon"], self._crop(frame, TOP_TOWER_ANCHOR_ROIS["red_tower_icon"]))
        scores = [b_ncc, r_ncc]
        if "center_logo" in self._gold_anchors:
            c_ncc = _ncc_unit(self._gold_anchors["center_logo"], self._crop(frame, TOP_GOLD_ANCHOR_ROIS["center_logo"]))
            scores.append(c_ncc)
        tw_score = min(scores)
        return tw_score >= 0.72, tw_score

    def is_kills_bar_visible(self, frame: np.ndarray) -> tuple[bool, float]:
        # Uses coin-shift-free anchors: center_logo + blue/red turret icons.
        scores: list[float] = []
        if "center_logo" in self._gold_anchors:
            scores.append(_ncc_unit(self._gold_anchors["center_logo"], self._crop(frame, TOP_GOLD_ANCHOR_ROIS["center_logo"])))
        if "blue_tower_icon" in self._tower_anchors and "red_tower_icon" in self._tower_anchors:
            scores.append(_ncc_unit(self._tower_anchors["blue_tower_icon"], self._crop(frame, TOP_TOWER_ANCHOR_ROIS["blue_tower_icon"])))
            scores.append(_ncc_unit(self._tower_anchors["red_tower_icon"], self._crop(frame, TOP_TOWER_ANCHOR_ROIS["red_tower_icon"])))
        if not scores:
            return True, 1.0
        score = min(scores)
        return score >= 0.72, score

    def _load_gold_anchors(self) -> None:
        ap = self.reader.profile_dir / "top_gold_anchors.npz"
        if not ap.exists():
            return
        arrs = np.load(str(ap))
        for k in ("blue_coin", "red_coin", "center_logo"):
            if k in arrs:
                v = arrs[k].astype(np.float32).ravel()
                v = v - v.mean()
                norm = float(np.linalg.norm(v))
                if norm > 1e-6:
                    self._gold_anchors[k] = v / norm

    def is_gold_bar_visible(self, frame: np.ndarray) -> tuple[bool, float]:
        if "blue_coin" not in self._gold_anchors or "red_coin" not in self._gold_anchors:
            return True, 1.0
        b_ncc = _ncc_unit(self._gold_anchors["blue_coin"], self._crop(frame, TOP_GOLD_ANCHOR_ROIS["blue_coin"]))
        r_ncc = _ncc_unit(self._gold_anchors["red_coin"], self._crop(frame, TOP_GOLD_ANCHOR_ROIS["red_coin"]))
        score = min(b_ncc, r_ncc)
        return score >= 0.72, score

    def _dirty(self, key: str, crop: np.ndarray, thresh: float = 3.2) -> bool:
        sig = _roi_sig(crop)
        prev = self._sigs.get(key)
        if prev is None or float(np.abs(sig - prev).mean()) > thresh:
            self._sigs[key] = sig
            return True
        return False

    def _crop(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = box
        return frame[y0:y1, x0:x1]

    def _parse_top_left_objectives(self, frame: np.ndarray, clock_sec: int | None) -> dict[str, Any]:
        """Parse dynamic 1 or 2 top-left objective boxes (Voidgrubs/Herald/Baron + Dragon)."""
        strip = self._crop(frame, TOP_LEFT_STRIP)
        if not self._dirty("top_left", strip, thresh=2.8) and "top_left" in self._cache:
            return self._cache["top_left"]

        # Find vertical dark-bordered objective cards along x in [0..230]
        # Each card has a bright colored 36x36 icon square (sat > 55, val > 60) optionally followed by a white MM:SS timer.
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        # Detect dark box spans along x: inside box, rows y=10..44 have dark background (<55) or bright white/colored icon.
        col_colored = ((hsv[8:46, :, 1] > 45) & (hsv[8:46, :, 2] > 60)).mean(axis=0)
        # Find contiguous colored icon blocks (each icon is ~30-42px wide!)
        in_blk = False
        icon_spans: list[tuple[int, int]] = []
        s_x = 0
        for x, val in enumerate(col_colored):
            if val > 0.25 and not in_blk:
                s_x = x
                in_blk = True
            elif val <= 0.25 and in_blk:
                if x - s_x >= 18:
                    icon_spans.append((s_x, x))
                in_blk = False
        if in_blk and len(col_colored) - s_x >= 18:
            icon_spans.append((s_x, len(col_colored)))

        # Build entries: (icon_crop, timer_sec_or_None)
        parsed_badges: list[tuple[np.ndarray, int | None]] = []
        for idx, (ix0, ix1) in enumerate(icon_spans[:2]):
            icon_crop = strip[6:48, ix0:ix1]
            # Timer sits immediately to the right of the icon up to the next icon (or +66px).
            tx0 = ix1 + 2
            tx1 = icon_spans[idx + 1][0] - 4 if idx + 1 < len(icon_spans) else min(strip.shape[1], ix1 + 68)
            timer_sec: int | None = None
            if tx1 - tx0 >= 32:
                t_crop = strip[6:46, tx0:tx1]
                # Check if bright white timer digits exist
                t_white = ((cv2.cvtColor(t_crop, cv2.COLOR_BGR2HSV)[:, :, 2] > 165) & (cv2.cvtColor(t_crop, cv2.COLOR_BGR2HSV)[:, :, 1] < 65)).mean()
                if float(t_white) > 0.04:
                    t_val, t_conf = self.reader.parse_clock_sec(t_crop, bank="top_bold", mode="white", thresh=155)
                    if t_val is not None and t_conf >= 0.45:
                        timer_sec = t_val
            parsed_badges.append((icon_crop, timer_sec))

        top_obj_type = "none"
        top_obj_up = False
        top_obj_timer: int | None = None
        dragon_type: str | None = None
        dragon_up = False
        dragon_timer: int | None = None

        if len(parsed_badges) >= 2:
            # Badge 0 = Baron / Herald / Voidgrubs; Badge 1 = Dragon
            top_obj_type = _classify_left_objective_kind(parsed_badges[0][0], clock_sec)
            top_obj_timer = parsed_badges[0][1]
            top_obj_up = top_obj_timer is None
            dragon_type = _classify_dragon_element(parsed_badges[1][0])
            dragon_timer = parsed_badges[1][1]
            dragon_up = dragon_timer is None
        elif len(parsed_badges) == 1:
            # Only 1 objective badge visible (e.g. Voidgrubs done & Herald not spawned yet -> only Dragon, or Dragon soul taken -> only Baron!)
            ic, tmr = parsed_badges[0]
            kind = _classify_left_objective_kind(ic, clock_sec)
            if kind == "dragon_only" or _classify_dragon_element(ic) in ("ocean", "infernal", "mountain", "chemtech", "hextech", "cloud"):
                dragon_type = _classify_dragon_element(ic)
                dragon_timer = tmr
                dragon_up = tmr is None
            else:
                top_obj_type = kind
                top_obj_timer = tmr
                top_obj_up = tmr is None

        out = {
            "top_obj_type": top_obj_type,
            "top_obj_up": top_obj_up,
            "top_obj_timer_sec": top_obj_timer,
            "dragon_next_type": dragon_type,
            "dragon_up": dragon_up,
            "dragon_timer_sec": dragon_timer,
        }
        self._cache["top_left"] = out
        return out

    def extract(self, frame: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}

        # 1. Game Clock (with temporal sanity guard against rare 0/6/8 single-frame glitches)
        c_crop = self._crop(frame, TOP_ROIS["game_clock"])
        if self._dirty("game_clock", c_crop, thresh=2.5) or "game_clock_sec" not in self._cache:
            clk, _ = self.reader.parse_clock_sec(c_crop, bank="top_bold", mode="white", thresh=165)
            prev_clk = self._cache.get("game_clock_sec")
            if clk is not None:
                if prev_clk is None or (-2 <= clk - prev_clk <= 45):
                    self._cache["game_clock_sec"] = clk
                    self._cache["_clk_rejects"] = 0
                else:
                    # Accept large jump only if seen 4 times in a row (e.g. post-replay resume!)
                    rej = self._cache.get("_clk_rejects", 0) + 1
                    self._cache["_clk_rejects"] = rej
                    if rej >= 4:
                        self._cache["game_clock_sec"] = clk
                        self._cache["_clk_rejects"] = 0
        out["game_clock_sec"] = self._cache.get("game_clock_sec")

        # 2. Integer counters: grubs (monotonic non-decreasing with small-jump guard!)
        for field in ("blue_grubs", "red_grubs"):
            crop = self._crop(frame, TOP_ROIS[field])
            if self._dirty(field, crop, thresh=3.0) or field not in self._cache:
                val, _ = self.reader.parse_int(crop, bank="top_bold", mode="white", thresh=165, min_h=8)
                prev_v = self._cache.get(field)
                max_cap = 6 if "grubs" in field else 99
                if val is not None and 0 <= val <= max_cap:
                    if prev_v is None or (0 <= val - prev_v <= 3):
                        self._cache[field] = val
                        self._cache[f"_rej_{field}"] = 0
                    else:
                        rej = self._cache.get(f"_rej_{field}", 0) + 1
                        self._cache[f"_rej_{field}"] = rej
                        if rej >= 5:
                            self._cache[field] = val
                            self._cache[f"_rej_{field}"] = 0
            out[field] = self._cache.get(field)

        # 2b. Top-HUD Team Towers (0..11) with turret-icon + coin anchor guard + 24px gold_top bank
        tw_vis, _tw_score = self.is_tower_bar_visible(frame)
        if not tw_vis:
            self._sigs.pop("towers_bundle", None)
            out["blue_towers"] = self._cache.get("blue_towers")
            out["red_towers"] = self._cache.get("red_towers")
            out["towers_occluded"] = True
            out["towers_second_attempt"] = False
            out["towers_check_ok"] = True
            out["_towers_needs_recheck"] = False
            out["_towers_changed"] = False
        else:
            bt_crop = self._crop(frame, TOP_ROIS["blue_towers"])
            rt_crop = self._crop(frame, TOP_ROIS["red_towers"])
            tw_bundle = np.hstack([bt_crop, rt_crop])
            need_tw = (
                self._dirty("towers_bundle", tw_bundle, thresh=2.2)
                or self._cache.get("_last_towers_flagged", False)
                or "blue_towers" not in self._cache
                or "red_towers" not in self._cache
            )
            changed_now = False
            if need_tw:
                prev_bt = self._cache.get("blue_towers")
                prev_rt = self._cache.get("red_towers")

                def _resolve_one_tower(crop: np.ndarray, prev_v: int | None) -> tuple[int | None, bool, bool]:
                    r = self.reader.parse_top_tower_count(crop, thresh=165)
                    val_ok = r.val is not None and 0 <= r.val <= 11
                    mono_ok = val_ok and (prev_v is None or 0 <= r.val - prev_v <= 2)
                    qual_ok = val_ok and r.conf >= 0.78 and r.min_margin >= 0.08
                    if mono_ok and qual_ok:
                        return r.val, False, False

                    votes: dict[int, int] = {}
                    cands: list[int] = list(r.candidates)
                    for th in (150, 165, 180, 195):
                        rr = self.reader.parse_top_tower_count(crop, thresh=th)
                        if rr.val is not None and 0 <= rr.val <= 11:
                            votes[rr.val] = votes.get(rr.val, 0) + 1
                        for c in rr.candidates:
                            if 0 <= c <= 11 and c not in cands:
                                cands.append(c)

                    valid_votes = [
                        (cnt, v) for v, cnt in votes.items()
                        if cnt >= 2 and (prev_v is None or 0 <= v - prev_v <= 2)
                    ]
                    if valid_votes:
                        valid_votes.sort(key=lambda x: (-x[0], (x[1] - prev_v) if prev_v is not None else x[1]))
                        rv = valid_votes[0][1]
                        flag = (prev_v is None and not qual_ok) or (prev_v is not None and rv - prev_v >= 2)
                        return rv, True, flag

                    valid_cands = [
                        c for c in cands
                        if 0 <= c <= 11 and (prev_v is None or 0 <= c - prev_v <= 2)
                    ]
                    if valid_cands:
                        valid_cands.sort(key=lambda c: (c - prev_v) if prev_v is not None else c)
                        rv = valid_cands[0]
                        flag = (prev_v is None) or (rv - prev_v >= 2)
                        return rv, True, flag

                    # Unresolved -> hold prev on wild jump/drop (never poison cache!)
                    chosen = r.val
                    if prev_v is not None and (chosen is None or chosen < prev_v or chosen - prev_v > 3):
                        chosen = prev_v
                    return chosen, False, True

                c_bt, sec_b, flag_b = _resolve_one_tower(bt_crop, prev_bt)
                c_rt, sec_r, flag_r = _resolve_one_tower(rt_crop, prev_rt)
                changed_now = (
                    (prev_bt is not None and c_bt is not None and c_bt != prev_bt)
                    or (prev_rt is not None and c_rt is not None and c_rt != prev_rt)
                )
                self._cache["blue_towers"] = c_bt
                self._cache["red_towers"] = c_rt
                self._cache["_last_towers_flagged"] = bool(flag_b or flag_r)
                self._cache["_last_towers_second_attempt"] = bool(sec_b or sec_r)

            out["blue_towers"] = self._cache.get("blue_towers")
            out["red_towers"] = self._cache.get("red_towers")
            out["towers_occluded"] = False
            out["towers_second_attempt"] = bool(self._cache.get("_last_towers_second_attempt", False))
            out["towers_check_ok"] = not bool(self._cache.get("_last_towers_flagged", False))
            out["_towers_needs_recheck"] = bool(self._cache.get("_last_towers_flagged", False))
            out["_towers_changed"] = changed_now

        # 2c. Top-HUD Team Kills (0..99) with center_logo + turret-icon anchor guard + 31px gold_top bank
        kl_vis, _kl_score = self.is_kills_bar_visible(frame)
        if not kl_vis:
            self._sigs.pop("kills_bundle", None)
            out["blue_kills"] = self._cache.get("blue_kills")
            out["red_kills"] = self._cache.get("red_kills")
            out["kills_occluded"] = True
            out["kills_second_attempt"] = False
            out["kills_check_ok"] = True
            out["_kills_needs_recheck"] = False
            out["_kills_changed"] = False
        else:
            bk_crop = self._crop(frame, TOP_ROIS["blue_kills"])
            rk_crop = self._crop(frame, TOP_ROIS["red_kills"])
            kl_bundle = np.hstack([bk_crop, rk_crop])
            need_kl = (
                self._dirty("kills_bundle", kl_bundle, thresh=2.2)
                or self._cache.get("_last_kills_flagged", False)
                or "blue_kills" not in self._cache
                or "red_kills" not in self._cache
            )
            kl_changed_now = False
            if need_kl:
                prev_bk = self._cache.get("blue_kills")
                prev_rk = self._cache.get("red_kills")

                def _resolve_one_kill(crop: np.ndarray, prev_v: int | None) -> tuple[int | None, bool, bool]:
                    r = self.reader.parse_top_kill_count(crop, thresh=165)
                    val_ok = r.val is not None and 0 <= r.val <= 99
                    mono_ok = val_ok and (prev_v is None or 0 <= r.val - prev_v <= 3)
                    qual_ok = val_ok and r.conf >= 0.78 and r.min_margin >= 0.08
                    if mono_ok and qual_ok:
                        return r.val, False, False

                    votes: dict[int, int] = {}
                    cands: list[int] = list(r.candidates)
                    for th in (150, 165, 180, 195):
                        rr = self.reader.parse_top_kill_count(crop, thresh=th)
                        if rr.val is not None and 0 <= rr.val <= 99:
                            votes[rr.val] = votes.get(rr.val, 0) + 1
                        for c in rr.candidates:
                            if 0 <= c <= 99 and c not in cands:
                                cands.append(c)

                    valid_votes = [
                        (cnt, v) for v, cnt in votes.items()
                        if cnt >= 2 and (prev_v is None or 0 <= v - prev_v <= 3)
                    ]
                    if valid_votes:
                        valid_votes.sort(key=lambda x: (-x[0], (x[1] - prev_v) if prev_v is not None else x[1]))
                        rv = valid_votes[0][1]
                        flag = (prev_v is None and not qual_ok) or (prev_v is not None and rv - prev_v >= 3)
                        return rv, True, flag

                    valid_cands = [
                        c for c in cands
                        if 0 <= c <= 99 and (prev_v is None or 0 <= c - prev_v <= 3)
                    ]
                    if valid_cands:
                        valid_cands.sort(key=lambda c: (c - prev_v) if prev_v is not None else c)
                        rv = valid_cands[0]
                        flag = (prev_v is None) or (rv - prev_v >= 3)
                        return rv, True, flag

                    # Unresolved -> hold prev on wild jump (>5) or drop (<prev_v) so cache is never poisoned
                    chosen = r.val
                    if prev_v is not None and (chosen is None or chosen < prev_v or chosen - prev_v > 5):
                        chosen = prev_v
                    return chosen, False, True

                c_bk, sec_bk, flag_bk = _resolve_one_kill(bk_crop, prev_bk)
                c_rk, sec_rk, flag_rk = _resolve_one_kill(rk_crop, prev_rk)
                kl_changed_now = (
                    (prev_bk is not None and c_bk is not None and c_bk != prev_bk)
                    or (prev_rk is not None and c_rk is not None and c_rk != prev_rk)
                )
                self._cache["blue_kills"] = c_bk
                self._cache["red_kills"] = c_rk
                self._cache["_last_kills_flagged"] = bool(flag_bk or flag_rk)
                self._cache["_last_kills_second_attempt"] = bool(sec_bk or sec_rk)

            out["blue_kills"] = self._cache.get("blue_kills")
            out["red_kills"] = self._cache.get("red_kills")
            out["kills_occluded"] = False
            out["kills_second_attempt"] = bool(self._cache.get("_last_kills_second_attempt", False))
            out["kills_check_ok"] = not bool(self._cache.get("_last_kills_flagged", False))
            out["_kills_needs_recheck"] = bool(self._cache.get("_last_kills_flagged", False))
            out["_kills_changed"] = kl_changed_now

        # 2d. Top-HUD Baron Powerplay bubble (Blue left / Red right; no dirty-gating lag for earliest onset!)
        if not kl_vis:
            out["baron_active_side"] = self._cache.get("baron_active_side")
            out["baron_ncc"] = None
            out["baron_bar_purple_frac"] = None
            out["baron_occluded"] = True
            out["baron_second_attempt"] = False
            out["baron_check_ok"] = True
            out["_baron_changed"] = False
            out["_baron_blue_bar_p"] = 0.0
            out["_baron_red_bar_p"] = 0.0
        elif self._baron_tmpl_gray is None:
            out["baron_active_side"] = None
            out["baron_ncc"] = None
            out["baron_bar_purple_frac"] = None
            out["baron_occluded"] = False
            out["baron_second_attempt"] = False
            out["baron_check_ok"] = True
            out["_baron_changed"] = False
            out["_baron_blue_bar_p"] = 0.0
            out["_baron_red_bar_p"] = 0.0
        else:
            bp = self.detect_baron_powerplay(frame)
            active = bp["baron_active_side"]
            prev_active = self._cache.get("baron_active_side")
            changed_b = active != prev_active
            self._cache["baron_active_side"] = active
            out["baron_active_side"] = active
            out["baron_ncc"] = bp["baron_ncc"]
            out["baron_bar_purple_frac"] = bp["baron_bar_purple_frac"]
            out["baron_occluded"] = False
            out["baron_second_attempt"] = False
            out["baron_check_ok"] = True
            out["_baron_changed"] = changed_b
            out["_baron_blue_bar_p"] = bp["baron_blue_bar_p"]
            out["_baron_red_bar_p"] = bp["baron_red_bar_p"]

        # 3. Team Gold (K) & Global Gold Diff with coin-anchor overlay guard + pill cross-check + candidate retry
        visible, _anchor_ncc = self.is_gold_bar_visible(frame)
        if not visible:
            # Broadcast banner or transition hides top gold bar -> force fresh read on return & carry forward last valid
            self._sigs.pop("gold_bundle", None)
            bg = self._cache.get("blue_gold")
            rg = self._cache.get("red_gold")
            pill_diff = self._cache.get("pill_diff")
            out["blue_gold_k"] = bg
            out["red_gold_k"] = rg
            out["gold_diff_k"] = round(bg - rg, 2) if (bg is not None and rg is not None) else None
            out["gold_diff_pill_k"] = pill_diff
            out["gold_occluded"] = True
            out["gold_second_attempt"] = False
            out["gold_check_ok"] = True
            out["_gold_needs_recheck"] = False
            out["_gold_pill_side"] = "occluded"
        else:
            bg_crop = self._crop(frame, TOP_ROIS["blue_gold"])
            rg_crop = self._crop(frame, TOP_ROIS["red_gold"])
            b_pill = self._crop(frame, TOP_ROIS["blue_gold_diff"])
            r_pill = self._crop(frame, TOP_ROIS["red_gold_diff"])
            pill_side = _detect_pill_side(b_pill, r_pill)

            bundle = np.hstack([bg_crop, rg_crop])
            need_read = (
                self._dirty("gold_bundle", bundle, thresh=2.2)
                or pill_side != self._cache.get("_last_pill_side")
                or self._cache.get("_last_gold_flagged", False)
                or "blue_gold" not in self._cache
                or "red_gold" not in self._cache
            )
            if need_read:
                prev_bg = self._cache.get("blue_gold")
                prev_rg = self._cache.get("red_gold")
                bg_r = self.reader.parse_team_gold_k(bg_crop, thresh=165)
                rg_r = self.reader.parse_team_gold_k(rg_crop, thresh=165)
                active_pill_crop = b_pill if pill_side == "blue" else (r_pill if pill_side == "red" else None)
                pill_r = self.reader.parse_gold_pill_k(active_pill_crop, thresh=145) if active_pill_crop is not None else None
                sign = 1.0 if pill_side == "blue" else (-1.0 if pill_side == "red" else 0.0)
                pill_val = round(sign * pill_r.val, 2) if (pill_r is not None and pill_r.val is not None) else None

                pill_ok, mono_ok = _is_gold_consistent(bg_r.val, rg_r.val, pill_val, pill_side, prev_bg, prev_rg)
                quality_ok = (
                    bg_r.exact_format
                    and rg_r.exact_format
                    and bg_r.conf >= 0.76
                    and rg_r.conf >= 0.76
                    and bg_r.min_margin >= 0.04
                    and rg_r.min_margin >= 0.04
                    and (pill_side == "none" or (pill_r is not None and pill_r.exact_format and pill_r.conf >= 0.70))
                )

                chosen_bg = bg_r.val
                chosen_rg = rg_r.val
                chosen_pill = pill_val
                second_attempt = False
                needs_recheck = False

                if not (pill_ok and mono_ok and quality_ok):
                    # In-frame multi-threshold + top-2 digit candidate retry
                    bg_cands: list[float] = list(bg_r.candidates)
                    rg_cands: list[float] = list(rg_r.candidates)
                    pill_cands: list[float | None] = ([pill_val] if pill_val is not None else [])
                    if pill_r is not None:
                        for c in pill_r.candidates:
                            sc = round(sign * c, 2)
                            if sc not in pill_cands:
                                pill_cands.append(sc)
                    for th in (150, 180):
                        br2 = self.reader.parse_team_gold_k(bg_crop, thresh=th)
                        rr2 = self.reader.parse_team_gold_k(rg_crop, thresh=th)
                        for c in br2.candidates:
                            if c not in bg_cands:
                                bg_cands.append(c)
                        for c in rr2.candidates:
                            if c not in rg_cands:
                                rg_cands.append(c)
                    if active_pill_crop is not None:
                        for pth in (130, 165):
                            pr2 = self.reader.parse_gold_pill_k(active_pill_crop, thresh=pth)
                            for c in pr2.candidates:
                                sc = round(sign * c, 2)
                                if sc not in pill_cands:
                                    pill_cands.append(sc)
                    if pill_side == "none":
                        pill_cands = [None]
                    elif not pill_cands:
                        pill_cands = [None]

                    best_triple: tuple[float, float, float | None] | None = None
                    best_cost = 1e9
                    for cb in bg_cands:
                        for cr in rg_cands:
                            for cp in pill_cands:
                                p_ok, m_ok = _is_gold_consistent(cb, cr, cp, pill_side, prev_bg, prev_rg)
                                if p_ok and m_ok:
                                    p_err = abs((cb - cr) - cp) if cp is not None else 0.0
                                    d_err = (
                                        (max(0.0, cb - prev_bg) + max(0.0, cr - prev_rg))
                                        if (prev_bg is not None and prev_rg is not None)
                                        else 0.0
                                    )
                                    cost = p_err * 10.0 + d_err * 0.5
                                    if cost < best_cost:
                                        best_cost = cost
                                        best_triple = (cb, cr, cp)

                    if best_triple is not None:
                        chosen_bg, chosen_rg, chosen_pill = best_triple
                        second_attempt = True
                        # Still let Stage 2 double-check if first frame had conflict or primary read was very noisy
                        needs_recheck = (prev_bg is None and not (pill_ok and quality_ok)) or (
                            not (bg_r.conf >= 0.65 and rg_r.conf >= 0.65)
                        )
                    else:
                        needs_recheck = True
                        # Never let wild jumps (>4.0K) or big drops (<-0.5K) poison the Stage-1 cache
                        if prev_bg is not None and (chosen_bg is None or chosen_bg - prev_bg > 4.0 or chosen_bg - prev_bg < -0.5):
                            chosen_bg = prev_bg
                        if prev_rg is not None and (chosen_rg is None or chosen_rg - prev_rg > 4.0 or chosen_rg - prev_rg < -0.5):
                            chosen_rg = prev_rg

                self._cache["blue_gold"] = chosen_bg
                self._cache["red_gold"] = chosen_rg
                self._cache["pill_diff"] = chosen_pill
                self._cache["_last_pill_side"] = pill_side
                self._cache["_last_gold_flagged"] = needs_recheck
                self._cache["_last_gold_second_attempt"] = second_attempt

            bg = self._cache.get("blue_gold")
            rg = self._cache.get("red_gold")
            pill_diff = self._cache.get("pill_diff")
            flagged = bool(self._cache.get("_last_gold_flagged", False))
            out["blue_gold_k"] = bg
            out["red_gold_k"] = rg
            out["gold_diff_k"] = round(bg - rg, 2) if (bg is not None and rg is not None) else pill_diff
            out["gold_diff_pill_k"] = pill_diff
            out["gold_occluded"] = False
            out["gold_second_attempt"] = bool(self._cache.get("_last_gold_second_attempt", False))
            out["gold_check_ok"] = not flagged
            out["_gold_needs_recheck"] = flagged
            out["_gold_pill_side"] = pill_side

        # 4. Dragons taken & types (blue & red, up to 4 each)
        for side, slots in (("blue", BLUE_DRAGON_SLOTS), ("red", RED_DRAGON_SLOTS)):
            key = f"{side}_dragons"
            strip = np.hstack([self._crop(frame, b) for b in slots])
            if self._dirty(key, strip, thresh=3.5) or key not in self._cache:
                elems = []
                for b in slots:
                    el = _classify_dragon_element(self._crop(frame, b))
                    if el is not None:
                        elems.append(el)
                self._cache[key] = elems
            out[key] = list(self._cache.get(key, []))
            out[f"{side}_dragon_count"] = len(out[key])

        # 5. Top-left objectives (Baron/Herald/Grubs + Dragon timers/up)
        out.update(self._parse_top_left_objectives(frame, out["game_clock_sec"]))
        return out
