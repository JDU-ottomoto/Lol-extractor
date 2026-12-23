"""Zone 3: Bottom-Center 10 Champions extractor (resource-aware bars + full items/trinkets/runes/quest HUD)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .gear_matcher import GearMatcher
from .layout import (
    BOT_CENTER_CROP,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    get_std_lane_gold_diff_box,
    get_std_player_boxes,
    get_tf_player_boxes,
    is_z3_std_visible,
)
from .ocr_digits import DigitReader
from .zone_bottom_left import load_champ_resource_types, load_summoner_templates, match_summoner_icon

# Precompute relative bar slices inside BOT_CENTER_CROP (x0=455, y0=785) for ultra-fast extraction!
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


def _resource_bar_fill(bgr: np.ndarray, res_type: str = "mana") -> tuple[float, str]:
    """Vectorized Zone 3 resource fill [0..1] + dominant color (immune to V=54..72 dark-navy empty track)."""
    if res_type in ("none", "other"):
        return 0.0, "none"
    if bgr.size == 0:
        return 0.0, "none"
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if res_type == "mana":
        # Raised V >= 100 eliminates empty dark-navy track (H=103..109, S=173..209, V=54..72)!
        on = (h >= 88) & (h <= 132) & (s >= 85) & (v >= 100)
        pct = round(float((on.mean(axis=0) >= 0.30).mean()), 4)
        return pct, "blue"

    if res_type == "energy":
        on = (h >= 18) & (h <= 38) & (s >= 95) & (v >= 105)
        pct = round(float((on.mean(axis=0) >= 0.30).mean()), 4)
        return pct, "yellow"

    white = (s <= 65) & (v >= 165)
    if res_type == "flow":
        pct = round(float((white.mean(axis=0) >= 0.30).mean()), 4)
        return pct, ("white" if pct > 0.02 else "none")

    # rage / fury / heat / ferocity / blood well / etc.
    yellow = (h >= 18) & (h <= 38) & (s >= 95) & (v >= 105)
    red = ((h <= 18) | (h >= 164)) & (s >= 100) & (v >= 110)
    on = white | yellow | red
    pct = round(float((on.mean(axis=0) >= 0.30).mean()), 4)
    if pct <= 0.02:
        return 0.0, "none"
    total_on = int(on.sum())
    if total_on <= 0:
        return pct, "white"
    red_frac = float(red.sum()) / total_on
    yel_frac = float(yellow.sum()) / total_on
    if red_frac >= 0.25:
        return pct, "red"
    if yel_frac >= 0.25:
        return pct, "yellow"
    return pct, "white"


def _bar_fill_pct(bgr: np.ndarray, kind: str, res_type: str = "mana") -> float:
    """Fast vectorized fill ratio [0..1] for HP / Resource / XP bars (L-to-R and R-to-L invariant!)."""
    if bgr.size == 0:
        return 0.0
    if kind == "mana":
        pct, _ = _resource_bar_fill(bgr, res_type=res_type)
        return pct
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if kind == "hp":
        on = (h >= 34) & (h <= 92) & (s >= 85) & (v >= 75)
    else:
        # Purple XP bar
        on = (h >= 128) & (h <= 168) & (s >= 75) & (v >= 65)
    col_on = on.mean(axis=0) >= 0.30
    return round(float(col_on.mean()), 4)


def extract_bars_60fps(
    bot_crop: np.ndarray,
    hud_mode: str,
    res_types: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str | None]]:
    """Extract 10x (hp_pct, res_pct, xp_pct, res_color) in ~0.2ms per frame."""
    hp = np.full(10, np.nan, dtype=np.float32)
    mana = np.full(10, np.nan, dtype=np.float32)
    xp = np.full(10, np.nan, dtype=np.float32)
    res_colors: list[str | None] = [None] * 10

    if hud_mode == HUD_MODE_STANDARD:
        if not is_z3_std_visible(bot_crop):
            return hp, mana, xp, res_colors
        boxes = STD_BAR_BOXES
    elif hud_mode == HUD_MODE_TEAMFIGHT:
        boxes = TF_BAR_BOXES
    else:
        return hp, mana, xp, res_colors

    rtypes = res_types if (res_types is not None and len(res_types) == 10) else ["mana"] * 10
    for idx, (xp_b, hp_b, mp_b, _port_b) in enumerate(boxes):
        x0, y0, x1, y1 = hp_b
        hp[idx] = _bar_fill_pct(bot_crop[y0:y1, x0:x1], "hp")
        x0, y0, x1, y1 = mp_b
        mp_pct, mp_col = _resource_bar_fill(bot_crop[y0:y1, x0:x1], res_type=rtypes[idx])
        mana[idx] = mp_pct
        res_colors[idx] = mp_col
        x0, y0, x1, y1 = xp_b
        xp[idx] = _bar_fill_pct(bot_crop[y0:y1, x0:x1], "xp")

    return hp, mana, xp, res_colors


class BottomCenterZoneExtractor:
    """Extracts 10 fps full Zone 3 telemetry (levels 1-20, ults, summoners, items, trinkets, runes, quest, CS, KDA, vision, lane GD)."""

    def __init__(
        self,
        reader: DigitReader,
        dd_dir: Path,
        roster_champ_ids: list[str] | None = None,
    ) -> None:
        self.reader = reader
        self.dd_dir = dd_dir
        self.roster_champ_ids = list(roster_champ_ids or [])
        self.allow_fiddle = "Fiddlesticks" in self.roster_champ_ids
        self.res_types_map = load_champ_resource_types(dd_dir, self.roster_champ_ids)
        self.summ_ids, self.summ_bgrs, self.summ_grays = load_summoner_templates(dd_dir, size=22)
        self.gear = GearMatcher(dd_dir)

        self._sigs: dict[str, np.ndarray] = {}
        self._cache: dict[str, Any] = {}
        self._roi_img: dict[str, tuple[Any, np.ndarray]] = {}
        self._roi_val: dict[str, Any] = {}
        self._prev_gear_sig: dict[str, Any] = {}

    def _dirty(self, key: str, crop: np.ndarray, thresh: float = 3.2) -> bool:
        sig = cv2.resize(crop, (12, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        prev = self._sigs.get(key)
        if prev is None or float(np.abs(sig - prev).mean()) > thresh:
            self._sigs[key] = sig
            return True
        return False

    def _roi_lookup(self, key: str, crop: np.ndarray, mean_thresh: float = 1.0, tag: Any = None) -> tuple[bool, Any]:
        prev = self._roi_img.get(key)
        if prev is not None and prev[0] == tag and prev[1].shape == crop.shape:
            if crop.size == 0 or float(cv2.absdiff(crop, prev[1]).mean()) <= mean_thresh:
                return True, self._roi_val.get(key)
        return False, None

    def _roi_store(self, key: str, crop: np.ndarray, val: Any, tag: Any = None) -> None:
        self._roi_img[key] = (tag, crop.copy())
        self._roi_val[key] = val

    @staticmethod
    def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = box
        return frame[y0:y1, x0:x1]

    def _parse_ult_circle(self, crop: np.ndarray, level: int | None) -> tuple[bool, float]:
        """Determine whether a circular Ult icon is ready (bright colored icon) vs unlearned/on-CD."""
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
        bright_frac = float((vals > 105).mean()) if vals.size else 0.0
        ready = (mean_v >= 78.0 and (mean_s >= 42.0 or bright_frac >= 0.35))
        cd_progress = 1.0 if ready else round(min(0.95, max(0.0, (mean_v - 20.0) / 70.0)), 2)
        return ready, cd_progress

    def _parse_summoner_raw(
        self,
        crop: np.ndarray,
        padded_crop: np.ndarray,
        cd_text_crop: np.ndarray | None = None,
    ) -> tuple[str | None, float, bool, float | None]:
        """Raw per-frame summoner spell match (Stage-2 reconciler performs global cross-chunk locking)."""
        inner = crop[2:-2, 2:-2] if (crop.shape[0] > 6 and crop.shape[1] > 6) else crop
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        mean_s = float(hsv[:, :, 1].mean())
        ready = mean_v >= 82.0 and mean_s >= 42.0

        sname, sconf = match_summoner_icon(padded_crop, self.summ_ids, self.summ_bgrs, self.summ_grays, size=22)
        cd_sec: float | None = 0.0 if ready else None
        if not ready:
            src = cd_text_crop if cd_text_crop is not None else crop
            cd_val, cd_conf = self.reader.parse_int(src, bank="stat_tiny", mode="white_strict", thresh=180, min_h=5)
            if cd_val is not None and cd_conf >= 0.52 and 1 <= cd_val <= 360:
                cd_sec = float(cd_val)
        return sname, sconf, ready, cd_sec

    def _parse_quest_stacks(self, crop: np.ndarray) -> int | None:
        stacks, conf = self.reader.parse_int(crop[10:, 8:], bank="stat_tiny", mode="white_strict", thresh=175, min_h=5)
        if stacks is not None and (conf < 0.52 or stacks > 200):
            return None
        return stacks

    def extract(self, frame: np.ndarray, hud_mode: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if hud_mode not in (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT):
            return out

        gear_changed = False
        needs_s2 = False

        if hud_mode == HUD_MODE_STANDARD:
            bc_x0, bc_y0, bc_x1, bc_y1 = BOT_CENTER_CROP
            if not is_z3_std_visible(frame[bc_y0:bc_y1, bc_x0:bc_x1]):
                return {
                    "z3_occluded": True,
                    "_z3_gear_changed": False,
                    "_z3_needs_stage2": False,
                }
            out["z3_occluded"] = False
        else:
            out["z3_occluded"] = True

        for p_idx in range(10):
            side = "blue" if p_idx < 5 else "red"
            slot = p_idx if p_idx < 5 else p_idx - 5
            pfx = f"p{p_idx}"

            if hud_mode == HUD_MODE_STANDARD:
                b = get_std_player_boxes(side, slot)
                # Level (1..20 for Season 2026 Top Lane Quest!)
                lv_crop = self._crop(frame, b.level)
                k_lv = f"{pfx}_lvl"
                if self._dirty(k_lv, lv_crop, thresh=3.5) or k_lv not in self._cache:
                    lv, _ = self.reader.parse_int(lv_crop, bank="hud_small", mode="white_strict", thresh=165, min_h=6)
                    if lv is not None and 1 <= lv <= 20:
                        self._cache[k_lv] = lv
                lvl = self._cache.get(k_lv)
                out[f"{pfx}_level"] = lvl

                # Ult circle
                ult_crop = self._crop(frame, b.ult_circle)
                ult_ready, ult_prog = self._parse_ult_circle(ult_crop, lvl)
                out[f"{pfx}_ult_ready"] = ult_ready
                out[f"{pfx}_ult_progress"] = ult_prog

                # Summoner spells 1 & 2 (raw per-frame match -> global Stage-2 consensus locking!)
                for si, sbox in ((1, b.summ1), (2, b.summ2)):
                    scrop = self._crop(frame, sbox)
                    pad_box = (sbox[0] - 2, sbox[1] - 2, sbox[2] + 2, sbox[3] + 2)
                    cd_box = (sbox[0], sbox[1], min(sbox[2] + 5, 709), sbox[3]) if side == "blue" else (sbox[0] - 18, sbox[1], sbox[2], sbox[3])
                    k_sm = f"{pfx}_summ{si}"
                    hit_sm, val_sm = self._roi_lookup(k_sm, scrop, mean_thresh=1.2)
                    if hit_sm:
                        sname, sconf, sready, scd = val_sm
                    else:
                        sname, sconf, sready, scd = self._parse_summoner_raw(
                            scrop, self._crop(frame, pad_box), cd_text_crop=self._crop(frame, cd_box)
                        )
                        self._roi_store(k_sm, scrop, (sname, sconf, sready, scd))
                    out[f"{pfx}_summ{si}_id"] = sname
                    out[f"{pfx}_summ{si}_ready"] = sready
                    out[f"{pfx}_summ{si}_cd_sec"] = scd
                    out[f"_{pfx}_summ{si}_raw"] = sname
                    out[f"_{pfx}_summ{si}_conf"] = sconf

                # Trinket
                tr_crop = self._crop(frame, b.trinket)
                hit_tr, val_tr = self._roi_lookup(f"{pfx}_tr", tr_crop, mean_thresh=1.0)
                if hit_tr:
                    tr_id, tr_cf = val_tr
                else:
                    tr_id, tr_cf = self.gear.match_trinket(tr_crop, allow_fiddle=self.allow_fiddle)
                    self._roi_store(f"{pfx}_tr", tr_crop, (tr_id, tr_cf))
                out[f"{pfx}_trinket"] = tr_id
                out[f"_{pfx}_trinket_conf"] = tr_cf
                if tr_id is not None and tr_cf < 0.55:
                    needs_s2 = True

                # 6 Items (inner -> outer)
                cur_items: list[str | None] = []
                for k_it, ibox in enumerate(b.items):
                    icrop = self._crop(frame, ibox)
                    hit_it, val_it = self._roi_lookup(f"{pfx}_it{k_it}", icrop, mean_thresh=1.0)
                    if hit_it:
                        iid, icf, is_empty = val_it
                    else:
                        is_empty = self.gear.is_slot_empty(icrop)
                        if is_empty:
                            iid, icf = None, 0.0
                        else:
                            iid, icf = self.gear.match_item(icrop)
                        self._roi_store(f"{pfx}_it{k_it}", icrop, (iid, icf, is_empty))
                    out[f"{pfx}_item{k_it}"] = iid
                    out[f"_{pfx}_item{k_it}_conf"] = icf
                    cur_items.append(iid)
                    if not is_empty and (iid is None or icf < 0.48):
                        needs_s2 = True

                # Keystone Rune
                ks_crop = self._crop(frame, b.rune_keystone)
                hit_ks, val_ks = self._roi_lookup(f"{pfx}_ks", ks_crop, mean_thresh=1.0)
                if hit_ks:
                    ks_id, ks_cf = val_ks
                else:
                    ks_id, ks_cf = self.gear.match_keystone(ks_crop)
                    self._roi_store(f"{pfx}_ks", ks_crop, (ks_id, ks_cf))
                out[f"{pfx}_rune_keystone"] = ks_id
                out[f"_{pfx}_rk_conf"] = ks_cf
                if ks_id is None or ks_cf < 0.55:
                    needs_s2 = True

                # Role Quest completion border & Secondary Rune Tree / Quest Bonus Item
                q_crop = self._crop(frame, b.quest_slot)
                sec_crop = self._crop(frame, b.rune_secondary)
                hit_q, val_q = self._roi_lookup(f"{pfx}_qs", q_crop, mean_thresh=1.0)
                if hit_q:
                    q_done, q_stacks, rs_id, rs_cf, qi_id, qi_cf = val_q
                else:
                    q_done = self.gear.is_quest_border_gold(q_crop)
                    q_stacks = self._parse_quest_stacks(q_crop)
                    if q_done:
                        rs_id, rs_cf = None, 0.0
                        qi_id, qi_cf = self.gear.match_quest_item(sec_crop)
                    else:
                        rs_id, rs_cf = self.gear.match_secondary_tree(sec_crop)
                        qi_id, qi_cf = None, 0.0
                    self._roi_store(f"{pfx}_qs", q_crop, (q_done, q_stacks, rs_id, rs_cf, qi_id, qi_cf))
                out[f"{pfx}_quest_done"] = q_done
                out[f"{pfx}_quest_stacks"] = q_stacks
                out[f"{pfx}_rune_secondary"] = rs_id
                out[f"_{pfx}_rs_conf"] = rs_cf
                out[f"{pfx}_quest_item"] = qi_id
                out[f"_{pfx}_qi_conf"] = qi_cf
                if q_done and (qi_id is None or qi_cf < 0.45):
                    needs_s2 = True

                # Track changes for compact Stage-2 gear-strip buffering
                g_sig = (tr_id, tuple(cur_items), q_done, qi_id)
                if self._prev_gear_sig.get(pfx) != g_sig:
                    self._prev_gear_sig[pfx] = g_sig
                    gear_changed = True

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
                    if lv is not None and 1 <= lv <= 20:
                        self._cache[k_lv] = lv
                lvl = self._cache.get(k_lv)
                out[f"{pfx}_level"] = lvl

                ult_ready, ult_prog = self._parse_ult_circle(self._crop(frame, tb.ult_circle), lvl)
                out[f"{pfx}_ult_ready"] = ult_ready
                out[f"{pfx}_ult_progress"] = ult_prog

                for si, sbox in ((1, tb.summ1), (2, tb.summ2)):
                    pad_box = (sbox[0] - 2, sbox[1] - 2, sbox[2] + 2, sbox[3] + 2)
                    sname, sconf, sready, scd = self._parse_summoner_raw(self._crop(frame, sbox), self._crop(frame, pad_box))
                    out[f"{pfx}_summ{si}_id"] = sname
                    out[f"{pfx}_summ{si}_ready"] = sready
                    out[f"{pfx}_summ{si}_cd_sec"] = scd
                    out[f"_{pfx}_summ{si}_raw"] = sname
                    out[f"_{pfx}_summ{si}_conf"] = sconf

                # Carry forward slow counters during brief teamfight views;
                # Stage-2 reconciler carries forward gear/items/runes/quest cleanly.
                out[f"{pfx}_cs"] = self._cache.get(f"{pfx}_cs")
                kda = self._cache.get(f"{pfx}_kda")
                out[f"{pfx}_kills"] = kda[0] if kda else None
                out[f"{pfx}_deaths"] = kda[1] if kda else None
                out[f"{pfx}_assists"] = kda[2] if kda else None
                out[f"{pfx}_vision"] = self._cache.get(f"{pfx}_vision")
                out[f"{pfx}_trinket"] = None
                for k_it in range(6):
                    out[f"{pfx}_item{k_it}"] = None
                out[f"{pfx}_rune_keystone"] = None
                out[f"{pfx}_rune_secondary"] = None
                out[f"{pfx}_quest_done"] = None
                out[f"{pfx}_quest_item"] = None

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

        out["_z3_gear_changed"] = gear_changed
        out["_z3_needs_stage2"] = needs_s2
        return out
