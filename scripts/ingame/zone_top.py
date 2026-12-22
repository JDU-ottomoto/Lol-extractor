"""Zone 1: Top-Left Objective Timers & Top-Center Scoreboard extractor (10 fps with dirty-ROI gating)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .layout import BLUE_DRAGON_SLOTS, RED_DRAGON_SLOTS, TOP_LEFT_STRIP, TOP_ROIS
from .ocr_digits import DigitReader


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


class TopZoneExtractor:
    """Extracts Top-Left objectives & Top-Center scoreboard with per-ROI dirty gating."""

    def __init__(self, reader: DigitReader) -> None:
        self.reader = reader
        self._sigs: dict[str, np.ndarray] = {}
        self._cache: dict[str, Any] = {}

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

        # 2. Integer counters: kills, towers, grubs (monotonic non-decreasing with small-jump guard!)
        for field in ("blue_kills", "red_kills", "blue_towers", "red_towers", "blue_grubs", "red_grubs"):
            crop = self._crop(frame, TOP_ROIS[field])
            if self._dirty(field, crop, thresh=3.0) or field not in self._cache:
                val, _ = self.reader.parse_int(crop, bank="top_bold", mode="white", thresh=165, min_h=8)
                prev_v = self._cache.get(field)
                max_cap = 11 if "towers" in field else (6 if "grubs" in field else 99)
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

        # 3. Team Gold (K) & Global Gold Diff (sanity guard: team gold cannot jump >3.5K in 0.1s!)
        for field in ("blue_gold", "red_gold"):
            crop = self._crop(frame, TOP_ROIS[field])
            if self._dirty(field, crop, thresh=2.8) or field not in self._cache:
                val, _ = self.reader.parse_gold_k(crop, bank="top_bold", mode="white", thresh=165)
                prev_g = self._cache.get(field)
                if val is not None and 2.0 <= val <= 150.0:
                    if prev_g is None or (-0.4 <= val - prev_g <= 3.5):
                        self._cache[field] = val
                        self._cache[f"_rej_{field}"] = 0
                    else:
                        rej = self._cache.get(f"_rej_{field}", 0) + 1
                        self._cache[f"_rej_{field}"] = rej
                        if rej >= 5:
                            self._cache[field] = val
                            self._cache[f"_rej_{field}"] = 0
        bg = self._cache.get("blue_gold")
        rg = self._cache.get("red_gold")
        out["blue_gold_k"] = bg
        out["red_gold_k"] = rg

        # Check blue/red gold diff pills directly (+1.1K etc.) and cross-check with bg - rg
        b_pill = self._crop(frame, TOP_ROIS["blue_gold_diff"])
        r_pill = self._crop(frame, TOP_ROIS["red_gold_diff"])
        pill_diff: float | None = None
        if self._dirty("gold_diff_pills", np.hstack([b_pill, r_pill]), thresh=3.5) or "pill_diff" not in self._cache:
            bhsv = cv2.cvtColor(b_pill, cv2.COLOR_BGR2HSV)
            rhsv = cv2.cvtColor(r_pill, cv2.COLOR_BGR2HSV)
            b_on = float(((bhsv[:, :, 0] >= 95) & (bhsv[:, :, 0] <= 125) & (bhsv[:, :, 1] > 120) & (bhsv[:, :, 2] > 110)).mean()) > 0.25
            r_on = float((((rhsv[:, :, 0] <= 12) | (rhsv[:, :, 0] >= 168)) & (rhsv[:, :, 1] > 120) & (rhsv[:, :, 2] > 110)).mean()) > 0.25
            if b_on:
                v, _ = self.reader.parse_gold_k(b_pill, bank="hud_small", mode="white", thresh=160)
                pill_diff = round(v, 2) if v is not None else None
            elif r_on:
                v, _ = self.reader.parse_gold_k(r_pill, bank="hud_small", mode="white", thresh=160)
                pill_diff = round(-v, 2) if v is not None else None
            else:
                pill_diff = None
            self._cache["pill_diff"] = pill_diff
        pill_diff = self._cache.get("pill_diff")
        if bg is not None and rg is not None:
            out["gold_diff_k"] = round(bg - rg, 2)
        else:
            out["gold_diff_k"] = pill_diff
        out["gold_diff_pill_k"] = pill_diff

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
