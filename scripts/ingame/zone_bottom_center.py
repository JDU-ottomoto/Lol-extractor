"""Zone 3: Bottom-Center 10 Champions extractor (60 fps bars + 10 fps full scoreboard/teamfight HUD)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layout import (
    BOT_CENTER_CROP,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    get_std_lane_gold_diff_box,
    get_std_player_boxes,
    get_tf_player_boxes,
)
from .ocr_digits import DigitReader
from .zone_bottom_left import load_summoner_templates, match_summoner_icon


# Precompute relative bar slices inside BOT_CENTER_CROP (x0=455, y0=785) for ultra-fast 60fps extraction!
_CX0, _CY0 = BOT_CENTER_CROP[0], BOT_CENTER_CROP[1]


def _rel(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (box[0] - _CX0, box[1] - _CY0, box[2] - _CX0, box[3] - _CY0)


STD_BAR_BOXES = [
    (
        _rel(get_std_player_boxes(side, slot).xp_bar),
        _rel(get_std_player_boxes(side, slot).hp_bar),
        _rel(get_std_player_boxes(side, slot).mana_bar),
        _rel(get_std_player_boxes(side, slot).portrait),
    )
    for side in ("blue", "red")
    for slot in range(5)
]

TF_BAR_BOXES = [
    (
        _rel(get_tf_player_boxes(side, slot).xp_bar),
        _rel(get_tf_player_boxes(side, slot).hp_bar),
        _rel(get_tf_player_boxes(side, slot).mana_bar),
        _rel(get_tf_player_boxes(side, slot).portrait),
    )
    for side in ("blue", "red")
    for slot in range(5)
]


def _bar_fill_pct(bgr: np.ndarray, kind: str) -> float:
    """Fast vectorized fill ratio [0..1] for HP / Mana-Energy / XP bars (L-to-R and R-to-L invariant!)."""
    if bgr.size == 0:
        return 0.0
    # Convert only the tiny bar slice (e.g. 6x69 pixels!) to HSV
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if kind == "hp":
        # Green HP bar (healthy) OR yellow-orange/red low HP bar (when low HP in some themes, still saturated & bright!)
        on = (h >= 34) & (h <= 92) & (s >= 85) & (v >= 75)
    elif kind == "xp":
        # Purple XP bar
        on = (h >= 128) & (h <= 168) & (s >= 75) & (v >= 65)
    else:
        # Mana (blue), Energy (yellow), Fury/Rage (red/orange), White shield/secondary resource
        blue = (h >= 88) & (h <= 132) & (s >= 75) & (v >= 65)
        yellow = (h >= 16) & (h <= 38) & (s >= 85) & (v >= 85)
        red = ((h <= 14) | (h >= 166)) & (s >= 95) & (v >= 75)
        on = blue | yellow | red
    # Count columns where at least 35% of bar height is filled (invariant to blue L->R vs red R->L!)
    col_on = on.mean(axis=0) >= 0.30
    return round(float(col_on.mean()), 4)


def extract_bars_60fps(bot_crop: np.ndarray, hud_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 10x (hp_pct, mana_pct, xp_pct) as float32 arrays in ~0.15ms per frame!"""
    hp = np.full(10, np.nan, dtype=np.float32)
    mana = np.full(10, np.nan, dtype=np.float32)
    xp = np.full(10, np.nan, dtype=np.float32)

    if hud_mode == HUD_MODE_STANDARD:
        boxes = STD_BAR_BOXES
    elif hud_mode == HUD_MODE_TEAMFIGHT:
        boxes = TF_BAR_BOXES
    else:
        return hp, mana, xp

    for idx, (xp_b, hp_b, mp_b, _port_b) in enumerate(boxes):
        x0, y0, x1, y1 = hp_b
        hp[idx] = _bar_fill_pct(bot_crop[y0:y1, x0:x1], "hp")
        x0, y0, x1, y1 = mp_b
        mana[idx] = _bar_fill_pct(bot_crop[y0:y1, x0:x1], "mana")
        x0, y0, x1, y1 = xp_b
        xp[idx] = _bar_fill_pct(bot_crop[y0:y1, x0:x1], "xp")

    return hp, mana, xp


class BottomCenterZoneExtractor:
    """Extracts 10 fps full Zone 3 telemetry (levels, ults, summoners, quests, CS, KDA, lane gold diff, vision)."""

    def __init__(self, reader: DigitReader, dd_dir: Path) -> None:
        self.reader = reader
        self.summ_ids, self.summ_bgrs, self.summ_grays = load_summoner_templates(dd_dir, size=22)
        self._sigs: dict[str, np.ndarray] = {}
        self._cache: dict[str, Any] = {}
        # Lock each player's summoner spell names once confidently detected (summoners rarely change except Unsealed Spellbook!)
        self._locked_summs: dict[tuple[int, int], tuple[str, float]] = {}

    def _dirty(self, key: str, crop: np.ndarray, thresh: float = 3.2) -> bool:
        sig = cv2.resize(crop, (12, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        prev = self._sigs.get(key)
        if prev is None or float(np.abs(sig - prev).mean()) > thresh:
            self._sigs[key] = sig
            return True
        return False

    def _crop(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = box
        return frame[y0:y1, x0:x1]

    def _parse_ult_circle(self, crop: np.ndarray, level: int | None) -> tuple[bool, float]:
        """Determine whether a circular Ult icon is ready (bright colored icon) vs unlearned/on-CD (dark/empty)."""
        if level is not None and level < 6:
            return False, 0.0
        h, w = crop.shape[:2]
        cy, cx = h // 2, w // 2
        r = max(4, min(cx, cy) - 3)
        yy, xx = np.ogrid[:h, :w]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        vals = hsv[:, :, 2][disk]
        sats = hsv[:, :, 1][disk]
        mean_v = float(vals.mean()) if vals.size else 0.0
        mean_s = float(sats.mean()) if sats.size else 0.0
        # Empty / unlearned circle is near-black (mean_v < 28); on-CD icon is dark desaturated gray (mean_v < 80, mean_s < 45);
        # Ready Ult icon is bright & colorful (mean_v >= 85 or mean_s >= 55 with bright pixels)!
        bright_frac = float((vals > 105).mean()) if vals.size else 0.0
        ready = (mean_v >= 78.0 and (mean_s >= 42.0 or bright_frac >= 0.35))
        # Rough radial/brightness readiness proxy (1.0 when ready, 0.0 when black, intermediate during CD sweep)
        cd_progress = 1.0 if ready else round(min(0.95, max(0.0, (mean_v - 20.0) / 70.0)), 2)
        return ready, cd_progress

    def _parse_summoner(
        self,
        crop: np.ndarray,
        padded_crop: np.ndarray,
        p_idx: int,
        s_idx: int,
        cd_text_crop: np.ndarray | None = None,
    ) -> tuple[str | None, bool, float | None]:
        """Identify summoner spell, ready/on-CD status, and remaining CD seconds if visible."""
        key = (p_idx, s_idx)
        hsv = cv2.cvtColor(crop[2:-2, 2:-2], cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        mean_s = float(hsv[:, :, 1].mean())
        # When bright & saturated, update/lock the summoner spell identity!
        if mean_v >= 90.0 and mean_s >= 45.0:
            sname, sconf = match_summoner_icon(padded_crop, self.summ_ids, self.summ_bgrs, self.summ_grays, size=22)
            if sname and (key not in self._locked_summs or sconf > self._locked_summs[key][1]):
                self._locked_summs[key] = (sname, sconf)
        elif key not in self._locked_summs:
            sname, sconf = match_summoner_icon(padded_crop, self.summ_ids, self.summ_bgrs, self.summ_grays, size=22)
            if sname and sconf >= 0.44:
                self._locked_summs[key] = (sname, sconf)

        locked_name = self._locked_summs[key][0] if key in self._locked_summs else None
        # Cooldown detection: icon darkens & desaturates noticeably when on CD, often with numeric CD text beside/on it!
        ready = mean_v >= 82.0 and mean_s >= 42.0
        cd_sec: float | None = 0.0 if ready else None
        if not ready:
            src = cd_text_crop if cd_text_crop is not None else crop
            cd_val, cd_conf = self.reader.parse_int(src, bank="stat_tiny", mode="white_strict", thresh=180, min_h=5)
            if cd_val is not None and cd_conf >= 0.52 and 1 <= cd_val <= 360:
                cd_sec = float(cd_val)
        return locked_name, ready, cd_sec

    def _parse_quest_slot(self, crop: np.ndarray) -> tuple[bool, int | None]:
        """Check Season 2026 role-quest / trinket / pet stack slot on inner edge of item bar."""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Check if gold/completed border or stack digit appears in bottom-right of slot
        stacks, conf = self.reader.parse_int(crop[10:, 8:], bank="stat_tiny", mode="white_strict", thresh=175, min_h=5)
        if stacks is not None and (conf < 0.52 or stacks > 200):
            stacks = None
        # Gold highlight around completed quest/trinket border
        gold_border = float(((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 120)).mean()) > 0.12
        return gold_border, stacks

    def extract(self, frame: np.ndarray, hud_mode: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if hud_mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            return out

        for p_idx in range(10):
            side = "blue" if p_idx < 5 else "red"
            slot = p_idx if p_idx < 5 else p_idx - 5
            pfx = f"p{p_idx}"

            if hud_mode == HUD_MODE_STANDARD:
                b = get_std_player_boxes(side, slot)
                # Level
                lv_crop = self._crop(frame, b.level)
                k_lv = f"{pfx}_lvl"
                if self._dirty(k_lv, lv_crop, thresh=3.5) or k_lv not in self._cache:
                    lv, _ = self.reader.parse_int(lv_crop, bank="hud_small", mode="white_strict", thresh=165, min_h=6)
                    if lv is not None and 1 <= lv <= 18:
                        self._cache[k_lv] = lv
                lvl = self._cache.get(k_lv)
                out[f"{pfx}_level"] = lvl

                # Ult circle
                ult_crop = self._crop(frame, b.ult_circle)
                ult_ready, ult_prog = self._parse_ult_circle(ult_crop, lvl)
                out[f"{pfx}_ult_ready"] = ult_ready
                out[f"{pfx}_ult_progress"] = ult_prog

                # Summoner spells 1 & 2 (note: in standard mode CD number like '107' sometimes overlaps left/right edge!)
                for si, sbox in ((1, b.summ1), (2, b.summ2)):
                    scrop = self._crop(frame, sbox)
                    pad_box = (sbox[0] - 2, sbox[1] - 2, sbox[2] + 2, sbox[3] + 2)
                    # Slightly wider horizontal box for CD digits like '107' next to summoner icon
                    cd_box = (sbox[0], sbox[1], sbox[2] + 18, sbox[3]) if side == "blue" else (sbox[0] - 18, sbox[1], sbox[2], sbox[3])
                    sname, sready, scd = self._parse_summoner(
                        scrop, self._crop(frame, pad_box), p_idx, si, cd_text_crop=self._crop(frame, cd_box)
                    )
                    out[f"{pfx}_summ{si}_id"] = sname
                    out[f"{pfx}_summ{si}_ready"] = sready
                    out[f"{pfx}_summ{si}_cd_sec"] = scd

                # Role quest / stacks
                q_done, q_stacks = self._parse_quest_slot(self._crop(frame, b.quest_slot))
                out[f"{pfx}_quest_done"] = q_done
                out[f"{pfx}_quest_stacks"] = q_stacks

                # CS
                cs_crop = self._crop(frame, b.cs)
                k_cs = f"{pfx}_cs"
                if self._dirty(k_cs, cs_crop, thresh=3.0) or k_cs not in self._cache:
                    cs, _ = self.reader.parse_int(cs_crop, bank="hud_small", mode="bright", thresh=120, min_h=6)
                    if cs is not None and 0 <= cs <= 999:
                        self._cache[k_cs] = cs
                out[f"{pfx}_cs"] = self._cache.get(k_cs)

                # K/D/A
                kda_crop = self._crop(frame, b.kda)
                k_kda = f"{pfx}_kda"
                if self._dirty(k_kda, kda_crop, thresh=3.0) or k_kda not in self._cache:
                    kda, _ = self.reader.parse_kda(kda_crop, bank="hud_small", mode="white", thresh=175)
                    if kda is not None:
                        self._cache[k_kda] = kda
                kda = self._cache.get(k_kda)
                out[f"{pfx}_kills"] = kda[0] if kda else None
                out[f"{pfx}_deaths"] = kda[1] if kda else None
                out[f"{pfx}_assists"] = kda[2] if kda else None

                # Vision score
                vis_crop = self._crop(frame, b.vision)
                k_vis = f"{pfx}_vis"
                if self._dirty(k_vis, vis_crop, thresh=3.0) or k_vis not in self._cache:
                    vis, _ = self.reader.parse_int(vis_crop, bank="hud_small", mode="white", thresh=145, min_h=6)
                    if vis is not None and 0 <= vis <= 300:
                        self._cache[k_vis] = vis
                out[f"{pfx}_vision"] = self._cache.get(k_vis)

            else:
                # Teamfight HUD strip (10 horizontal cards)
                tb = get_tf_player_boxes(side, slot)
                lv_crop = self._crop(frame, tb.level)
                k_lv = f"{pfx}_lvl"
                if self._dirty(f"tf_{k_lv}", lv_crop, thresh=3.5) or k_lv not in self._cache:
                    lv, _ = self.reader.parse_int(lv_crop, bank="hud_small", mode="white_strict", thresh=165, min_h=6)
                    if lv is not None and 1 <= lv <= 18:
                        self._cache[k_lv] = lv
                lvl = self._cache.get(k_lv)
                out[f"{pfx}_level"] = lvl

                ult_ready, ult_prog = self._parse_ult_circle(self._crop(frame, tb.ult_circle), lvl)
                out[f"{pfx}_ult_ready"] = ult_ready
                out[f"{pfx}_ult_progress"] = ult_prog

                for si, sbox in ((1, tb.summ1), (2, tb.summ2)):
                    pad_box = (sbox[0] - 2, sbox[1] - 2, sbox[2] + 2, sbox[3] + 2)
                    sname, sready, scd = self._parse_summoner(self._crop(frame, sbox), self._crop(frame, pad_box), p_idx, si)
                    out[f"{pfx}_summ{si}_id"] = sname
                    out[f"{pfx}_summ{si}_ready"] = sready
                    out[f"{pfx}_summ{si}_cd_sec"] = scd

                # Carry forward standard-mode slow counters during brief teamfight HUD views
                out[f"{pfx}_cs"] = self._cache.get(f"{pfx}_cs")
                kda = self._cache.get(f"{pfx}_kda")
                out[f"{pfx}_kills"] = kda[0] if kda else None
                out[f"{pfx}_deaths"] = kda[1] if kda else None
                out[f"{pfx}_assists"] = kda[2] if kda else None
                out[f"{pfx}_vision"] = self._cache.get(f"{pfx}_vision")

        # Per-lane gold diffs (Standard mode)
        roles = ("top", "jng", "mid", "bot", "sup")
        for slot, rname in enumerate(roles):
            k_gd = f"lane_gd_{rname}"
            if hud_mode == HUD_MODE_STANDARD:
                gcrop = self._crop(frame, get_std_lane_gold_diff_box(slot))
                if self._dirty(k_gd, gcrop, thresh=3.0) or k_gd not in self._cache:
                    val, _ = self.reader.parse_lane_gold_diff(gcrop, bank="hud_small", mode="white", thresh=145)
                    if val is not None:
                        self._cache[k_gd] = val
            out[k_gd] = self._cache.get(k_gd)

        return out
