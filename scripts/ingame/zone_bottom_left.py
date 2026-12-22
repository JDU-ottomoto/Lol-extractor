"""Zone 2: Bottom-Left Selected Champion Panel extractor (10 fps with dirty-ROI gating)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layout import BOT_LEFT_PANEL, BOT_LEFT_ROIS, BOT_LEFT_SPELL_RANKS, BOT_LEFT_SPELLS
from .ocr_digits import DigitReader

STANDARD_SUMMONERS = (
    "SummonerFlash",
    "SummonerTeleport",
    "SummonerSmite",
    "SummonerDot",       # Ignite
    "SummonerExhaust",
    "SummonerHaste",     # Ghost
    "SummonerHeal",
    "SummonerBarrier",
    "SummonerBoost",     # Cleanse
)

SUMMONER_SHORT_NAMES = {
    "SummonerFlash": "Flash",
    "SummonerTeleport": "Teleport",
    "SummonerSmite": "Smite",
    "SummonerDot": "Ignite",
    "SummonerExhaust": "Exhaust",
    "SummonerHaste": "Ghost",
    "SummonerHeal": "Heal",
    "SummonerBarrier": "Barrier",
    "SummonerBoost": "Cleanse",
}


def load_summoner_templates(dd_dir: Path, size: int = 22) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    """Load standard LoL summoner spell icon templates (BGR + Gray for Primal Smite color invariance)."""
    ids: list[str] = []
    bgrs: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    sdir = dd_dir / "summoners"
    for sid in STANDARD_SUMMONERS:
        p = sdir / f"{sid}.png"
        if not p.exists():
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[2:-2, 2:-2]
        ids.append(sid)
        bgrs.append(im)
        grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    return ids, bgrs, grays


def match_summoner_icon(
    crop: np.ndarray,
    summ_ids: list[str],
    summ_bgrs: list[np.ndarray],
    summ_grays: list[np.ndarray],
    size: int = 22,
) -> tuple[str | None, float]:
    """Shift-tolerant template match against standard summoner spells (supports Primal Smite hue shift)."""
    if not summ_ids or crop.size == 0:
        return None, 0.0
    # Ensure crop is at least slightly larger than inner template (size - 4) for shift alignment
    tw = size - 4
    ch, cw = crop.shape[:2]
    if ch < tw + 2 or cw < tw + 2:
        crop = cv2.resize(crop, (max(cw, tw + 4), max(ch, tw + 4)), interpolation=cv2.INTER_AREA)
    gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    best_id: str | None = None
    best_s = -1.0
    for sid, tb, tg in zip(summ_ids, summ_bgrs, summ_grays):
        if crop.shape[0] < tb.shape[0] or crop.shape[1] < tb.shape[1]:
            continue
        sb = float(cv2.matchTemplate(crop, tb, cv2.TM_CCOEFF_NORMED).max())
        # Primal Smite changes hue (green/blue/red) while keeping identical lightning silhouette -> boost gray match!
        if sid == "SummonerSmite":
            sg = float(cv2.matchTemplate(gray_c, tg, cv2.TM_CCOEFF_NORMED).max())
            s = max(sb, sg * 0.92)
        else:
            s = sb
        if s > best_s:
            best_s = s
            best_id = sid
    if best_id is None or best_s < 0.42:
        return None, round(max(0.0, best_s), 3)
    return SUMMONER_SHORT_NAMES.get(best_id, best_id), round(best_s, 3)


def _measure_bar_fill(crop: np.ndarray, kind: str) -> tuple[float, str]:
    """Measure horizontal fill percentage [0, 1] of HP, resource, or XP bar."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if kind == "hp":
        # Bright green HP bar (or white text over green bar)
        col_on = ((h >= 38) & (h <= 90) & (s > 90) & (v > 80)).mean(axis=0) > 0.25
        # Include white text columns sitting inside the green bar
        col_white = ((s < 55) & (v > 170)).mean(axis=0) > 0.15
        on = col_on | col_white
        if not on.any():
            return 0.0, "hp"
        # Fill extends from left edge to rightmost green pixel!
        green_cols = np.where(col_on)[0]
        if len(green_cols) == 0:
            return 0.0, "hp"
        return round(float((green_cols[-1] + 1) / crop.shape[1]), 4), "hp"

    if kind == "xp":
        purple_cols = np.where(((h >= 130) & (h <= 165) & (s > 85) & (v > 70)).mean(axis=0) > 0.25)[0]
        if len(purple_cols) == 0:
            return 0.0, "xp"
        return round(float((purple_cols[-1] + 1) / crop.shape[1]), 4), "xp"

    # Resource bar: classify mana (blue), energy (yellow), fury/rage (red/orange), or none
    blue_m = (h >= 92) & (h <= 130) & (s > 85) & (v > 70)
    yellow_m = (h >= 18) & (h <= 38) & (s > 90) & (v > 90)
    red_m = ((h <= 14) | (h >= 166)) & (s > 100) & (v > 80)
    counts = [("mana", blue_m), ("energy", yellow_m), ("fury", red_m)]
    rtype, best_m = max(counts, key=lambda kv: int(kv[1].sum()))
    if int(best_m.sum()) < 10:
        return 0.0, "none"
    cols = np.where(best_m.mean(axis=0) > 0.22)[0]
    if len(cols) == 0:
        return 0.0, rtype
    return round(float((cols[-1] + 1) / crop.shape[1]), 4), rtype


class BottomLeftZoneExtractor:
    """Extracts Zone 2 (bottom-left selected champion) at 10 fps with dirty-ROI gating."""

    def __init__(self, reader: DigitReader, dd_dir: Path, roster_champ_ids: list[str]) -> None:
        self.reader = reader
        self.dd_dir = dd_dir
        self.roster_champ_ids = roster_champ_ids

        # Precompute portrait templates for ONLY the 10 draft champions (instant ~100% matching!)
        self.champ_ids: list[str] = []
        vecs = []
        for cid in roster_champ_ids:
            p = dd_dir / "icons" / f"{cid}.png"
            if not p.exists():
                continue
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.resize(im, (40, 40), interpolation=cv2.INTER_AREA)
            # Avoid bottom-right corner where the level badge sits!
            v = im[3:30, 3:36].astype(np.float32).ravel()
            v -= v.mean()
            v /= float(np.linalg.norm(v)) + 1e-6
            self.champ_ids.append(cid)
            vecs.append(v)
        self.champ_mat = np.stack(vecs, axis=0) if vecs else np.zeros((0, 1), dtype=np.float32)

        # Summoner spell templates
        self.summ_ids, self.summ_bgrs, self.summ_grays = load_summoner_templates(dd_dir, size=28)

        # Precompute reference mean saturation/brightness of each draft champion's Q/W/E/R/Passive icons
        self.spell_ref_sat: dict[tuple[str, str], float] = {}
        full_p = dd_dir / "championFull.json"
        if full_p.exists():
            full_data = json.loads(full_p.read_text(encoding="utf-8"))["data"]
            for cid in roster_champ_ids:
                cinfo = full_data.get(cid) or {}
                p_fn = ((cinfo.get("passive") or {}).get("image") or {}).get("full")
                if p_fn and (dd_dir / "passives" / p_fn).exists():
                    im = cv2.imread(str(dd_dir / "passives" / p_fn))
                    if im is not None:
                        self.spell_ref_sat[(cid, "passive")] = float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
                for sk, sp in zip(("q", "w", "e", "r"), cinfo.get("spells", [])):
                    fn = (sp.get("image") or {}).get("full")
                    if fn and (dd_dir / "spells" / fn).exists():
                        im = cv2.imread(str(dd_dir / "spells" / fn))
                        if im is not None:
                            self.spell_ref_sat[(cid, sk)] = float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1].mean())

        self._prev_panel_sig: np.ndarray | None = None
        self._last_out: dict[str, Any] | None = None

    def _crop(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = box
        return frame[y0:y1, x0:x1]

    def _match_selected_champ(self, portrait: np.ndarray) -> tuple[str | None, float]:
        if len(self.champ_ids) == 0 or portrait.size == 0:
            return None, 0.0
        im = cv2.resize(portrait, (40, 40), interpolation=cv2.INTER_AREA)
        v = im[3:30, 3:36].astype(np.float32).ravel()
        v -= v.mean()
        denom = float(np.linalg.norm(v))
        if denom < 1e-4:
            return None, 0.0
        v /= denom
        sims = self.champ_mat @ v
        bi = int(np.argmax(sims))
        score = float(sims[bi])
        if score < 0.38:
            return None, round(score, 3)
        return self.champ_ids[bi], round(score, 3)

    def _parse_spell_cd(self, crop: np.ndarray, cid: str | None, skey: str) -> tuple[bool, float | None]:
        """Detect whether a 30x30 spell/summoner icon is on CD and read remaining CD seconds."""
        inner = crop[3:-3, 3:-3]
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        mean_s = float(hsv[:, :, 1].mean())
        # Check for crisp bright white CD digits across the center of the icon!
        cd_val, cd_conf = self.reader.parse_float(crop[4:-2, 1:-1], bank="stat_tiny", mode="white_strict", thresh=185, min_h=5)
        # Filter out false 1-digit reads on bright ready icons (e.g. Smite '1' charge badge at top-right!)
        # Real CD overlay darkens the icon noticeably (mean_v < 115 or mean_s < 0.6 * ref_sat) AND/OR shows radial sweep!
        ref_sat = self.spell_ref_sat.get((cid, skey), 110.0) if cid else 110.0
        is_dim = mean_v < 95.0 or (ref_sat > 55.0 and mean_s < ref_sat * 0.52 and mean_v < 125.0)
        # Check radial white sweep line (vertical white pixels in upper half)
        white_top = ((hsv[:12, :, 2] > 200) & (hsv[:12, :, 1] < 45)).sum()
        has_cd_text = (cd_val is not None and cd_conf >= 0.58 and cd_val <= 360.0)
        if is_dim and has_cd_text:
            return True, round(cd_val, 1)
        if is_dim and white_top >= 4:
            return True, round(cd_val, 1) if has_cd_text else None
        if is_dim and mean_v < 68.0:
            return True, round(cd_val, 1) if has_cd_text else None
        return False, 0.0

    def extract(self, frame: np.ndarray) -> dict[str, Any]:
        panel = self._crop(frame, BOT_LEFT_PANEL)
        # Check if selected champion panel is actually visible (dark green-black background box)
        if float((cv2.cvtColor(panel[45:115, 65:265], cv2.COLOR_BGR2GRAY) < 70).mean()) < 0.45:
            return {"selected_champ": None}

        sig = cv2.resize(panel, (36, 20), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._prev_panel_sig is not None and self._last_out is not None:
            if float(np.abs(sig - self._prev_panel_sig).mean()) < 1.8:
                return dict(self._last_out)
        self._prev_panel_sig = sig

        cid, cconf = self._match_selected_champ(self._crop(frame, BOT_LEFT_ROIS["portrait"]))
        if cid is None:
            return {"selected_champ": None}

        lvl, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["level"]), bank="stat_tiny", mode="white_strict", thresh=165, min_h=5)
        if lvl is not None and not (1 <= lvl <= 18):
            lvl = None

        hp_crop = self._crop(frame, BOT_LEFT_ROIS["hp_bar"])
        hp_pct, _ = _measure_bar_fill(hp_crop, "hp")
        hp_frac, _ = self.reader.parse_fraction(hp_crop, bank="hud_small", bar_kind="hp")
        # Cross-check parsed HP fraction against visual green bar ratio (reject garbled reads like 14/1544 when bar is 100%!)
        if hp_frac and (hp_frac[1] > 12000 or abs((hp_frac[0] / max(hp_frac[1], 1)) - hp_pct) > 0.22):
            hp_frac = None

        res_crop = self._crop(frame, BOT_LEFT_ROIS["resource_bar"])
        res_pct, res_type = _measure_bar_fill(res_crop, "resource")
        res_frac, _ = self.reader.parse_fraction(res_crop, bank="hud_small", bar_kind="resource")
        if res_frac and (res_frac[1] > 8000 or (res_type != "none" and abs((res_frac[0] / max(res_frac[1], 1)) - res_pct) > 0.22)):
            res_frac = None

        xp_pct, _ = _measure_bar_fill(self._crop(frame, BOT_LEFT_ROIS["xp_bar"]), "xp")

        ad, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["ad"]), bank="stat_tiny", mode="bright", thresh=115, min_h=6)
        ap, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["ap"]), bank="stat_tiny", mode="bright", thresh=115, min_h=6)
        armor, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["armor"]), bank="stat_tiny", mode="bright", thresh=115, min_h=6)
        mr, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["mr"]), bank="stat_tiny", mode="bright", thresh=115, min_h=6)
        # Attack speed is always formatted X.XX (e.g. 0.76, 1.00, 1.45); reading 3 digits & dividing by 100 is rock-solid!
        as_raw, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["attack_speed"]), bank="stat_tiny", mode="bright", thresh=115, min_h=5)
        atk_spd = round(as_raw / 100.0, 2) if (as_raw is not None and 40 <= as_raw <= 350) else None
        mv_spd, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_ROIS["move_speed"]), bank="stat_tiny", mode="bright", thresh=115, min_h=6)

        out: dict[str, Any] = {
            "selected_champ": cid,
            "selected_champ_conf": cconf,
            "selected_level": lvl,
            "selected_hp_cur": hp_frac[0] if hp_frac else None,
            "selected_hp_max": hp_frac[1] if hp_frac else None,
            "selected_hp_pct": hp_pct,
            "selected_res_type": res_type,
            "selected_res_cur": res_frac[0] if res_frac else None,
            "selected_res_max": res_frac[1] if res_frac else None,
            "selected_res_pct": res_pct,
            "selected_xp_pct": xp_pct,
            "selected_ad": ad,
            "selected_ap": ap,
            "selected_armor": armor,
            "selected_mr": mr,
            "selected_as": atk_spd,
            "selected_ms": mv_spd,
        }

        # Spell ranks & CDs (Passive, Q, W, E, R)
        for sk in ("passive", "q", "w", "e", "r"):
            on_cd, cd_sec = self._parse_spell_cd(self._crop(frame, BOT_LEFT_SPELLS[sk]), cid, sk)
            out[f"selected_{sk}_on_cd"] = on_cd
            out[f"selected_{sk}_cd_sec"] = cd_sec
            if sk in BOT_LEFT_SPELL_RANKS:
                rk, _ = self.reader.parse_int(self._crop(frame, BOT_LEFT_SPELL_RANKS[sk]), bank="stat_tiny", mode="white_strict", thresh=165, min_h=6)
                out[f"selected_{sk}_rank"] = rk if (rk is not None and 0 <= rk <= 5) else None

        # Summoner spells & CDs
        for sk in ("summ1", "summ2"):
            x0, y0, x1, y1 = BOT_LEFT_SPELLS[sk]
            scrop = self._crop(frame, (x0 - 2, y0 - 2, x1 + 2, y1 + 2))
            sname, _ = match_summoner_icon(scrop, self.summ_ids, self.summ_bgrs, self.summ_grays, size=28)
            on_cd, cd_sec = self._parse_spell_cd(self._crop(frame, BOT_LEFT_SPELLS[sk]), None, sk)
            out[f"selected_{sk}_id"] = sname
            out[f"selected_{sk}_on_cd"] = on_cd
            out[f"selected_{sk}_cd_sec"] = cd_sec

        self._last_out = out
        return out
