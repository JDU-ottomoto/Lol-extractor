"""Zone 2: Bottom-Left Selected Champion Panel extractor (reworked Worlds 2026 1080p, no dirty-ROI lag)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layout import (
    BOT_LEFT_ROIS,
    BOT_LEFT_SPELLS,
    BOT_LEFT_SPELL_CD_TEXT,
    BOT_LEFT_SPELL_RANKS,
    BOT_LEFT_SPELL_STACKS,
    BOT_LEFT_SPELL_STACK_OVERHANG_Y,
    BOT_LEFT_STAT_ICON_ANCHORS,
)
from .ocr_digits import PROFILES_DIR, DigitReader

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

FOCUS_STAT_ICON_NCC_MIN = 0.72
FOCUS_SLOT_KEYS = ("passive", "q", "w", "e", "r", "summ1", "summ2")
FOCUS_RANK_KEYS = ("q", "w", "e", "r")
FOCUS_SUMM_KEYS = ("summ1", "summ2")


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


def match_summoner_icon_masked(
    crop: np.ndarray,
    summ_ids: list[str],
    summ_bgrs: list[np.ndarray],
    summ_grays: list[np.ndarray],
    size: int = 28,
) -> tuple[str | None, float]:
    """Fast C++ shift-tolerant summoner match masking out the top-right charge badge corner (e.g. Smite '1'/'2')."""
    if not summ_ids or crop.size == 0:
        return None, 0.0
    tw = size - 4
    ch, cw = crop.shape[:2]
    if ch < tw + 2 or cw < tw + 2:
        crop = cv2.resize(crop, (max(cw, tw + 4), max(ch, tw + 4)), interpolation=cv2.INTER_AREA)
    gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    best_id: str | None = None
    best_s = -1.0
    m_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for sid, tb, tg in zip(summ_ids, summ_bgrs, summ_grays):
        mh, mw = tb.shape[:2]
        if crop.shape[0] < mh or crop.shape[1] < mw:
            continue
        masks = m_cache.get((mh, mw))
        if masks is None:
            m_bgr = np.ones((mh, mw, 3), dtype=np.uint8)
            m_bgr[:min(9, mh // 2), max(0, mw - 10):, :] = 0
            masks = (m_bgr, m_bgr[:, :, 0].copy())
            m_cache[(mh, mw)] = masks
        m_bgr, m_gray = masks
        res_b = cv2.matchTemplate(crop, tb, cv2.TM_CCOEFF_NORMED, mask=m_bgr)
        sb = float(np.clip(np.where(np.isfinite(res_b), res_b, -1.0).max(), -1.0, 1.0)) if res_b.size else -1.0
        if sid == "SummonerSmite":
            res_g = cv2.matchTemplate(gray_c, tg, cv2.TM_CCOEFF_NORMED, mask=m_gray)
            sg = float(np.clip(np.where(np.isfinite(res_g), res_g, -1.0).max(), -1.0, 1.0)) if res_g.size else -1.0
            s = max(sb, sg * 0.94)
        else:
            s = sb
        if s > best_s:
            best_s = s
            best_id = sid
    if best_id is None or best_s < 0.42:
        return None, round(max(0.0, best_s), 3)
    return SUMMONER_SHORT_NAMES.get(best_id, best_id), round(best_s, 3)


def measure_focus_hp_fill(crop: np.ndarray) -> tuple[float, bool]:
    """Measure green HP bar fill ratio [0, 1] and whether a white shield segment is visible."""
    if crop.size == 0:
        return 0.0, False
    # Trim 2px outer border so vertical box edges don't skew fill
    inner = crop[:, 2:-2] if crop.shape[1] > 6 else crop
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Bright green HP fill (ignore red recent-damage tail!)
    col_green = ((h >= 38) & (h <= 88) & (s > 85) & (v > 80)).mean(axis=0) > 0.25
    # Shield overlay: bright desaturated white/gray pixels filling significant vertical bar height
    col_shield = ((s < 40) & (v > 180)).mean(axis=0) > 0.55
    has_shield = bool(col_shield.sum() >= 3)
    green_cols = np.where(col_green)[0]
    if len(green_cols) == 0:
        return 0.0, has_shield
    return round(float((green_cols[-1] + 1) / inner.shape[1]), 4), has_shield


def normalize_partype(raw_partype: str) -> str:
    """Map Data Dragon champion partype string to canonical resource family."""
    pt = str(raw_partype or "").strip().lower()
    if pt == "mana":
        return "mana"
    if pt == "energy":
        return "energy"
    if pt in ("rage", "fury", "heat", "ferocity", "blood well", "crimson rush", "courage", "grit"):
        return "rage"
    if pt in ("flow", "shield"):
        return "flow"
    if pt in ("", "none"):
        return "none"
    return "other"


def load_champ_resource_types(dd_dir: Path, roster_champ_ids: list[str]) -> dict[str, str]:
    """Load canonical resource type per champion ID from Data Dragon championFull.json (fallback champion.json)."""
    out: dict[str, str] = {}
    data: dict[str, Any] = {}
    for fn in ("championFull.json", "champion.json"):
        p = dd_dir / fn
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8")).get("data", {})
                if data:
                    break
            except Exception:
                continue
    for cid in roster_champ_ids:
        cinfo = data.get(cid) or {}
        out[cid] = normalize_partype(str(cinfo.get("partype") or ""))
    return out


def measure_focus_resource_fill(crop: np.ndarray, res_type: str) -> tuple[float, str]:
    """Measure Zone 2 Focus HUD resource fill ratio [0, 1] and dominant fill color name."""
    if res_type in ("none", "other"):
        return 0.0, "none"
    if crop.size == 0 or res_type not in ("mana", "energy", "rage", "flow"):
        return 0.0, "none"
    inner = crop[:, 2:-2] if crop.shape[1] > 6 else crop
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if res_type == "mana":
        mask = (h >= 94) & (h <= 128) & (s > 85) & (v > 95)
        cols = np.where(mask.mean(axis=0) > 0.22)[0]
        if len(cols) == 0:
            return 0.0, "blue"
        return round(float((cols[-1] + 1) / inner.shape[1]), 4), "blue"
    if res_type == "energy":
        mask = (h >= 18) & (h <= 38) & (s > 95) & (v > 110)
        cols = np.where(mask.mean(axis=0) > 0.22)[0]
        if len(cols) == 0:
            return 0.0, "yellow"
        return round(float((cols[-1] + 1) / inner.shape[1]), 4), "yellow"

    # For rage/flow, white fill can collide with centered white 'cur / max' digits!
    # Sample top/bottom border bands where numeric text does not sit.
    ih = inner.shape[0]
    if ih >= 10:
        row_mask = np.zeros(ih, dtype=bool)
        row_mask[1:4] = True
        row_mask[max(4, ih - 4):ih - 1] = True
    else:
        row_mask = np.ones(ih, dtype=bool)
    hb, sb, vb = h[row_mask, :], s[row_mask, :], v[row_mask, :]
    white = (sb <= 65) & (vb >= 165)
    if res_type == "flow":
        cols = np.where(white.mean(axis=0) >= 0.45)[0]
        if len(cols) == 0:
            return 0.0, "none"
        pct = round(float((cols[-1] + 1) / inner.shape[1]), 4)
        return pct, ("white" if pct > 0.02 else "none")

    # rage / fury / heat / ferocity / etc.
    yellow = (hb >= 18) & (hb <= 38) & (sb >= 95) & (vb >= 110)
    red = ((hb <= 18) | (hb >= 164)) & (sb >= 100) & (vb >= 110)
    on = white | yellow | red
    cols = np.where(on.mean(axis=0) >= 0.45)[0]
    if len(cols) == 0:
        return 0.0, "none"
    last_col = int(cols[-1])
    pct = round(float((last_col + 1) / inner.shape[1]), 4)
    if pct <= 0.02:
        return 0.0, "none"
    # Dominant color inside filled border strip
    total_on = int(on[:, :last_col + 1].sum())
    if total_on <= 0:
        return pct, "white"
    red_frac = float(red[:, :last_col + 1].sum()) / total_on
    yel_frac = float(yellow[:, :last_col + 1].sum()) / total_on
    if red_frac >= 0.25:
        rcol = "red"
    elif yel_frac >= 0.25:
        rcol = "yellow"
    else:
        rcol = "white"
    return pct, rcol


def measure_focus_xp_fill(crop: np.ndarray) -> float:
    """Measure purple XP bar fill ratio [0, 1] across BOT_LEFT_ROIS['xp_bar']."""
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    cols = np.where(((h >= 128) & (h <= 166) & (s > 80) & (v > 75)).mean(axis=0) > 0.25)[0]
    if len(cols) == 0:
        return 0.0
    return round(float((cols[-1] + 1) / crop.shape[1]), 4)


def extract_focus_stat_icon_strip(frame: np.ndarray) -> np.ndarray:
    """Extract combined 31x55 BGR stat-icon anchor strip from full 1920x1080 frame."""
    (lx0, ly0, lx1, ly1), (rx0, ry0, rx1, ry1) = BOT_LEFT_STAT_ICON_ANCHORS
    return np.hstack([frame[ly0:ly1, lx0:lx1], frame[ry0:ry1, rx0:rx1]])


def _select_best_frac_candidate(
    cur: int | None,
    mx: int | None,
    cur_cands: tuple[int, ...],
    mx_cands: tuple[int, ...],
    bar_pct: float,
    lo_max: int,
    hi_max: int,
    allow_shield: bool = False,
) -> tuple[int | None, int | None, bool]:
    """Validate primary (cur, mx) against visual bar fill; fall back to candidates if needed."""
    def _ok(c: int, m: int) -> bool:
        if not (lo_max <= m <= hi_max and 0 <= c <= m):
            return False
        if c == 0:
            return bar_pct <= 0.06
        ratio = c / float(m)
        if abs(ratio - bar_pct) <= 0.18:
            return True
        if allow_shield and ratio >= bar_pct - 0.18:
            return True
        return False

    if cur is not None and mx is not None and _ok(cur, mx):
        return cur, mx, True
    best_pair: tuple[int, int] | None = None
    best_err = 999.0
    for c in cur_cands:
        for m in mx_cands:
            if _ok(c, m):
                err = abs((c / float(m)) - bar_pct) if m > 0 else 1.0
                if err < best_err:
                    best_err = err
                    best_pair = (c, m)
    if best_pair is not None:
        return best_pair[0], best_pair[1], True
    return None, None, False


class BottomLeftZoneExtractor:
    """Extracts Zone 2 (bottom-left selected champion) at full 10fps with zero dirty-ROI lag."""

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

        # 1) Static 31x55 stat-icon anchor template (rejects hidden HUD & team-stat popups!)
        self.stat_icons_gray: np.ndarray | None = None
        self.stat_icons_bgr: np.ndarray | None = None
        anc_p = self.profile_dir / "focus_anchors.npz"
        if anc_p.exists():
            with np.load(str(anc_p)) as arrs:
                if "stat_icons_gray" in arrs.files:
                    self.stat_icons_gray = arrs["stat_icons_gray"].copy()
                if "stat_icons_bgr" in arrs.files:
                    self.stat_icons_bgr = arrs["stat_icons_bgr"].copy()

        # 2) Masked 44x44 portrait templates for the 10 draft champions (excludes border & level badge!)
        pmask = np.ones((44, 44), dtype=bool)
        pmask[:3, :] = False
        pmask[-3:, :] = False
        pmask[:, :3] = False
        pmask[:, -3:] = False
        pmask[28:, 26:] = False
        self._portrait_mask = pmask

        self.champ_ids: list[str] = []
        vecs = []
        for cid in roster_champ_ids:
            p = dd_dir / "icons" / f"{cid}.png"
            if not p.exists():
                continue
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.resize(im, (44, 44), interpolation=cv2.INTER_AREA)
            v = im[pmask].astype(np.float32).ravel()
            v -= v.mean()
            v /= float(np.linalg.norm(v)) + 1e-6
            self.champ_ids.append(cid)
            vecs.append(v)
        self.champ_mat = np.stack(vecs, axis=0) if vecs else np.zeros((0, 1), dtype=np.float32)

        # 3) Summoner spell templates (standard + Unleashed Teleport check if present)
        self.summ_ids, self.summ_bgrs, self.summ_grays = load_summoner_templates(dd_dir, size=28)

        # 4) Data Dragon champion partype (mana / energy / rage / flow / none / other) & lower-center spell reference HSV
        self.champ_partype: dict[str, str] = load_champ_resource_types(dd_dir, roster_champ_ids)
        self.spell_ref_stats: dict[tuple[str, str], tuple[float, float]] = {}
        full_p = dd_dir / "championFull.json"
        if full_p.exists():
            full_data = json.loads(full_p.read_text(encoding="utf-8"))["data"]
            for cid in roster_champ_ids:
                cinfo = full_data.get(cid) or {}

                p_fn = ((cinfo.get("passive") or {}).get("image") or {}).get("full")
                if p_fn and (dd_dir / "passives" / p_fn).exists():
                    im = cv2.imread(str(dd_dir / "passives" / p_fn))
                    if im is not None:
                        im30 = cv2.resize(im, (30, 30), interpolation=cv2.INTER_AREA)
                        ihsv = cv2.cvtColor(im30[8:25, 4:24], cv2.COLOR_BGR2HSV)
                        self.spell_ref_stats[(cid, "passive")] = (float(ihsv[:, :, 2].mean()), float(ihsv[:, :, 1].mean()))
                for sk, sp in zip(("q", "w", "e", "r"), cinfo.get("spells", [])):
                    fn = (sp.get("image") or {}).get("full")
                    if fn and (dd_dir / "spells" / fn).exists():
                        im = cv2.imread(str(dd_dir / "spells" / fn))
                        if im is not None:
                            im30 = cv2.resize(im, (30, 30), interpolation=cv2.INTER_AREA)
                            ihsv = cv2.cvtColor(im30[8:25, 4:24], cv2.COLOR_BGR2HSV)
                            self.spell_ref_stats[(cid, sk)] = (float(ihsv[:, :, 2].mean()), float(ihsv[:, :, 1].mean()))

        # Per-ROI pixel-similarity cache (zero-lag invalidation on real changes; skips redundant OCR/matchTemplate)
        self._roi_img: dict[str, tuple[Any, np.ndarray]] = {}
        self._roi_val: dict[str, Any] = {}

    def _roi_lookup(self, key: str, crop: np.ndarray, mean_thresh: float = 0.6, tag: Any = None) -> tuple[bool, Any]:
        """Return (hit, cached_val) if crop matches previous frame within mean_thresh and tag is identical."""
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

    def is_focus_panel_visible(self, frame: np.ndarray) -> tuple[bool, float]:
        """Check static 31x55 stat-icon anchor NCC (scores ~0.99 on live panel vs <0.05 on popups/hidden)."""
        if self.stat_icons_gray is None:
            # Fallback if uncalibrated
            p = frame[865:920, 171:265]
            return float((cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) < 60).mean()) >= 0.45, 0.0
        strip = extract_focus_stat_icon_strip(frame)
        sg = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        if sg.shape != self.stat_icons_gray.shape:
            return False, 0.0
        ncc = float(cv2.matchTemplate(sg, self.stat_icons_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
        if not np.isfinite(ncc):
            return False, 0.0
        return ncc >= FOCUS_STAT_ICON_NCC_MIN, round(ncc, 4)

    def _match_selected_champ(self, frame: np.ndarray) -> tuple[str | None, float, float]:
        """Shift-tolerant masked cosine portrait match across the 10 draft champions."""
        if len(self.champ_ids) == 0:
            return None, 0.0, 0.0
        px0, py0, px1, py1 = BOT_LEFT_ROIS["portrait"]
        H, W = frame.shape[:2]
        best_cid: str | None = None
        best_s = -1.0
        best_mg = 0.0
        pmask = self._portrait_mask
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x0, y0, x1, y1 = px0 + dx, py0 + dy, px1 + dx, py1 + dy
                if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                    continue
                im = cv2.resize(frame[y0:y1, x0:x1], (44, 44), interpolation=cv2.INTER_AREA)
                v = im[pmask].astype(np.float32).ravel()
                v -= v.mean()
                denom = float(np.linalg.norm(v))
                if denom < 1e-4:
                    continue
                v /= denom
                sims = self.champ_mat @ v
                order = np.argsort(sims)[::-1]
                s1 = float(sims[order[0]])
                s2 = float(sims[order[1]]) if len(order) > 1 else -1.0
                if s1 > best_s:
                    best_s = s1
                    best_mg = s1 - s2
                    best_cid = self.champ_ids[int(order[0])]
        if best_cid is None or best_s < 0.45 or best_mg < 0.08:
            return None, round(max(0.0, best_s), 3), round(max(0.0, best_mg), 3)
        return best_cid, round(best_s, 3), round(best_mg, 3)

    def _parse_spell_stacks(self, frame: np.ndarray, skey: str) -> int | None:
        """Read top-right corner stack/charge badge ONLY when pure-black overhang y=931..934 contains white pixels."""
        sx0, _, sx1, _ = BOT_LEFT_SPELLS[skey]
        oh_y0, _ = BOT_LEFT_SPELL_STACK_OVERHANG_Y
        # Strictly inspect the 3 pure-black rows (931..934) above the icon border so white helmet/weapon art
        # inside y=934..935 (e.g. JarvanIV R) never false-triggers a stack badge!
        oh = frame[oh_y0:oh_y0 + 3, sx0:sx1]
        if oh.size == 0:
            return None
        oh_hsv = cv2.cvtColor(oh, cv2.COLOR_BGR2HSV)
        oh_cnt = int(((oh_hsv[:, :, 2] >= 150) & (oh_hsv[:, :, 1] <= 65)).sum())
        if oh_cnt < 8:
            return None
        st_crop = self._crop(frame, BOT_LEFT_SPELL_STACKS[skey])
        rd = self.reader.parse_focus_stack(st_crop)
        if rd.val is not None and rd.conf >= 0.55 and rd.val >= 1:
            return rd.val
        return None

    def _parse_spell_cd(
        self,
        frame: np.ndarray,
        cid: str | None,
        skey: str,
        rank: int | None = None,
    ) -> tuple[bool, float | None, float]:
        """Detect cooldown on lower-center interior [940:958, x0+3:x1-3] and read CD from y=940..955."""
        if skey in FOCUS_RANK_KEYS and rank == 0:
            return False, 0.0, 1.0
        sx0, _, sx1, _ = BOT_LEFT_SPELLS[skey]
        inner = frame[940:958, sx0 + 3:sx1 - 3]
        if inner.size == 0:
            return False, 0.0, 0.0
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        mean_s = float(hsv[:, :, 1].mean())
        has_ref = cid is not None and (cid, skey) in self.spell_ref_stats
        ref_v, ref_s = self.spell_ref_stats.get((cid, skey), (145.0, 110.0)) if has_ref else (145.0, 110.0)
        v_ratio = mean_v / max(ref_v, 35.0)
        s_ratio = mean_s / max(ref_s, 25.0)

        cd_val, cd_conf, _ = self.reader.parse_focus_cd(self._crop(frame, BOT_LEFT_SPELL_CD_TEXT[skey]))
        has_cd_text = (cd_val is not None and cd_conf >= 0.58)
        # Radial white sweep check in upper-center of icon interior
        white_sweep = int(((hsv[:10, :, 2] > 200) & (hsv[:10, :, 1] < 45)).sum()) >= 5
        # Relative dimming gate: NEVER trigger on naturally dark ready icons (Corki/Olaf passive, Gnar/Vi W!)
        if has_ref:
            is_dim = (v_ratio < 0.65) or (ref_s > 55.0 and s_ratio < 0.50 and v_ratio < 0.78)
        else:
            is_dim = mean_v < 95.0

        if is_dim and has_cd_text:
            return True, round(cd_val, 1), cd_conf
        if is_dim and (white_sweep or (v_ratio < 0.45 if has_ref else mean_v < 65.0)):
            return True, (round(cd_val, 1) if has_cd_text else None), cd_conf
        return False, 0.0, 1.0

    def extract(self, frame: np.ndarray) -> dict[str, Any]:
        visible, stat_ncc = self.is_focus_panel_visible(frame)
        if not visible:
            return {
                "focus_visible": False,
                "focus_occluded": True,
                "selected_champ": None,
                "_focus_stat_ncc": stat_ncc,
                "_focus_needs_stage2": False,
            }

        # Portrait (shift-tolerant crop around BOT_LEFT_ROIS['portrait'])
        H, W = frame.shape[:2]
        px0, py0, px1, py1 = BOT_LEFT_ROIS["portrait"]
        p_win = frame[max(0, py0 - 1):min(H, py1 + 1), max(0, px0 - 1):min(W, px1 + 1)]
        hit, cached_p = self._roi_lookup("portrait", p_win, mean_thresh=1.2)
        if hit:
            cid, cconf, cmg = cached_p
        else:
            cid, cconf, cmg = self._match_selected_champ(frame)
            self._roi_store("portrait", p_win, (cid, cconf, cmg))
        if cid is None:
            return {
                "focus_visible": True,
                "focus_occluded": False,
                "selected_champ": None,
                "selected_champ_conf": cconf,
                "_focus_stat_ncc": stat_ncc,
                "_focus_needs_stage2": True,
            }

        needs_s2 = False

        # Level (1..20 for Worlds 2026 top-lane quest!)
        lv_crop = self._crop(frame, BOT_LEFT_ROIS["level"])
        hit, cached_lv = self._roi_lookup("level", lv_crop, mean_thresh=0.6)
        if hit:
            lvl, lv_s2 = cached_lv
        else:
            lv_rd = self.reader.parse_focus_level(lv_crop)
            lvl = lv_rd.val
            lv_s2 = (lvl is None or lv_rd.conf < 0.65)
            self._roi_store("level", lv_crop, (lvl, lv_s2))
        if lv_s2:
            needs_s2 = True

        # HP Bar
        hp_crop = self._crop(frame, BOT_LEFT_ROIS["hp_bar"])
        hit, cached_hp = self._roi_lookup("hp_bar", hp_crop, mean_thresh=0.6)
        if hit:
            hp_cur, hp_max, hp_pct, hp_bar_pct, hp_s2 = cached_hp
        else:
            hp_bar_pct, has_shield = measure_focus_hp_fill(hp_crop)
            hp_rd = self.reader.parse_focus_fraction(hp_crop, lo_max=200, hi_max=12000, is_hp=True)
            hp_cur, hp_max, hp_ok = _select_best_frac_candidate(
                hp_rd.cur, hp_rd.mx, hp_rd.cur_cands, hp_rd.mx_cands,
                hp_bar_pct, 200, 12000, allow_shield=has_shield,
            )
            hp_s2 = (not hp_ok or hp_rd.conf < 0.65 or hp_rd.min_margin < 0.06)
            hp_pct = round(float(hp_cur) / float(hp_max), 4) if (hp_cur is not None and hp_max) else hp_bar_pct
            self._roi_store("hp_bar", hp_crop, (hp_cur, hp_max, hp_pct, hp_bar_pct, hp_s2))
        if hp_s2:
            needs_s2 = True

        # Resource Bar (Data Dragon partype: mana / energy / rage / flow / none / other)
        res_type = self.champ_partype.get(cid, "other")
        res_cur: int | None = None
        res_max: int | None = None
        res_pct: float | None = None
        res_bar_pct: float | None = None
        res_color: str = "none"
        if res_type == "none":
            res_pct = 0.0
            res_bar_pct = 0.0
            res_color = "none"
        elif res_type in ("mana", "energy", "rage", "flow"):
            res_crop = self._crop(frame, BOT_LEFT_ROIS["resource_bar"])
            hit, cached_res = self._roi_lookup("resource_bar", res_crop, mean_thresh=0.6, tag=res_type)
            if hit:
                res_cur, res_max, res_pct, res_bar_pct, res_color, res_s2 = cached_res
            else:
                res_bar_pct, res_color = measure_focus_resource_fill(res_crop, res_type)
                lo_m, hi_m = (50, 300) if res_type in ("energy", "rage", "flow") else (50, 8000)
                res_rd = self.reader.parse_focus_fraction(res_crop, lo_max=lo_m, hi_max=hi_m, is_hp=False)
                res_cur, res_max, res_ok = _select_best_frac_candidate(
                    res_rd.cur, res_rd.mx, res_rd.cur_cands, res_rd.mx_cands,
                    res_bar_pct, lo_m, hi_m, allow_shield=False,
                )
                res_s2 = (not res_ok or res_rd.conf < 0.65 or res_rd.min_margin < 0.06)
                res_pct = round(float(res_cur) / float(res_max), 4) if (res_cur is not None and res_max) else res_bar_pct
                self._roi_store("resource_bar", res_crop, (res_cur, res_max, res_pct, res_bar_pct, res_color, res_s2), tag=res_type)
            if res_s2:
                needs_s2 = True

        # XP Bar
        xp_pct = measure_focus_xp_fill(self._crop(frame, BOT_LEFT_ROIS["xp_bar"]))

        # 6 Stats (AD, AP, Armor, MR, AS, MS)
        stat_vals: dict[str, Any] = {}
        for skey, lo_v, hi_v in (
            ("ad", 0, 1500),
            ("ap", 0, 2000),
            ("armor", 0, 1200),
            ("mr", 0, 800),
            ("move_speed", 0, 1500),
        ):
            scrop = self._crop(frame, BOT_LEFT_ROIS[skey])
            hit, cached_s = self._roi_lookup(f"stat_{skey}", scrop, mean_thresh=0.6)
            if hit:
                sv, s_s2 = cached_s
            else:
                srd = self.reader.parse_focus_stat_int(scrop, lo=lo_v, hi=hi_v)
                sv = srd.val
                s_s2 = (sv is None or srd.conf < 0.65 or srd.min_margin < 0.08)
                self._roi_store(f"stat_{skey}", scrop, (sv, s_s2))
            stat_vals[skey] = sv
            if s_s2:
                needs_s2 = True

        as_crop = self._crop(frame, BOT_LEFT_ROIS["attack_speed"])
        hit, cached_as = self._roi_lookup("stat_as", as_crop, mean_thresh=0.6)
        if hit:
            as_val, as_s2 = cached_as
        else:
            as_val, as_cf, as_mg = self.reader.parse_focus_as(as_crop)
            as_s2 = (as_val is None or as_cf < 0.65 or as_mg < 0.08)
            self._roi_store("stat_as", as_crop, (as_val, as_s2))
        if as_s2:
            needs_s2 = True

        out: dict[str, Any] = {
            "focus_visible": True,
            "focus_occluded": False,
            "selected_champ": cid,
            "selected_champ_conf": cconf,
            "selected_level": lvl,
            "selected_hp_cur": hp_cur,
            "selected_hp_max": hp_max,
            "selected_hp_pct": hp_pct,
            "selected_res_type": res_type,
            "selected_res_color": res_color,
            "selected_res_cur": res_cur,
            "selected_res_max": res_max,
            "selected_res_pct": res_pct,
            "selected_xp_pct": xp_pct,
            "selected_ad": stat_vals["ad"],
            "selected_ap": stat_vals["ap"],
            "selected_armor": stat_vals["armor"],
            "selected_mr": stat_vals["mr"],
            "selected_as": as_val,
            "selected_ms": stat_vals["move_speed"],
            "_focus_stat_ncc": stat_ncc,
            "_focus_hp_bar_pct": hp_bar_pct,
            "_focus_res_bar_pct": res_bar_pct,
            "_focus_champ_mg": cmg,
        }

        # Spell ranks (Q, W, E, R), corner stacks/charges & cooldowns (Passive, Q, W, E, R)
        ranks: dict[str, int | None] = {}
        for sk in FOCUS_RANK_KEYS:
            rcrop = self._crop(frame, BOT_LEFT_SPELL_RANKS[sk])
            hit, cached_rk = self._roi_lookup(f"rank_{sk}", rcrop, mean_thresh=0.6)
            if hit:
                rk_val, rk_s2 = cached_rk
            else:
                rk_rd = self.reader.parse_focus_rank(rcrop, max_rank=(3 if sk == "r" else 5))
                rk_val = rk_rd.val
                rk_s2 = (rk_val is None or rk_rd.conf < 0.65)
                self._roi_store(f"rank_{sk}", rcrop, (rk_val, rk_s2))
            ranks[sk] = rk_val
            out[f"selected_{sk}_rank"] = rk_val
            if rk_s2:
                needs_s2 = True

        for sk in ("passive", "q", "w", "e", "r"):
            sx0, _, sx1, _ = BOT_LEFT_SPELLS[sk]
            oh_y0, _ = BOT_LEFT_SPELL_STACK_OVERHANG_Y
            sc_box = frame[oh_y0:958, sx0:sx1]
            rk_tag = (cid, ranks.get(sk))
            hit, cached_sp = self._roi_lookup(f"spell_{sk}", sc_box, mean_thresh=0.6, tag=rk_tag)
            if hit:
                stacks, on_cd, cd_sec = cached_sp
            else:
                stacks = self._parse_spell_stacks(frame, sk)
                on_cd, cd_sec, _ = self._parse_spell_cd(frame, cid, sk, rank=ranks.get(sk))
                self._roi_store(f"spell_{sk}", sc_box, (stacks, on_cd, cd_sec), tag=rk_tag)
            out[f"selected_{sk}_on_cd"] = on_cd
            out[f"selected_{sk}_cd_sec"] = cd_sec
            out[f"selected_{sk}_stacks"] = stacks

        # Summoner spells, charges & CDs
        for sk in FOCUS_SUMM_KEYS:
            x0, y0, x1, y1 = BOT_LEFT_SPELLS[sk]
            scrop = self._crop(frame, (max(0, x0 - 1), max(0, y0 - 1), min(frame.shape[1], x1 + 1), min(frame.shape[0], y1 + 1)))
            hit, cached_sm = self._roi_lookup(f"summ_id_{sk}", scrop, mean_thresh=1.2)
            if hit:
                sname, sconf = cached_sm
            else:
                sname, sconf = match_summoner_icon_masked(scrop, self.summ_ids, self.summ_bgrs, self.summ_grays, size=28)
                self._roi_store(f"summ_id_{sk}", scrop, (sname, sconf))
            oh_y0, _ = BOT_LEFT_SPELL_STACK_OVERHANG_Y
            sc_box = frame[oh_y0:958, x0:x1]
            hit_c, cached_sc = self._roi_lookup(f"summ_cd_{sk}", sc_box, mean_thresh=0.6)
            if hit_c:
                stacks, on_cd, cd_sec = cached_sc
            else:
                stacks = self._parse_spell_stacks(frame, sk)
                on_cd, cd_sec, _ = self._parse_spell_cd(frame, None, sk, rank=None)
                self._roi_store(f"summ_cd_{sk}", sc_box, (stacks, on_cd, cd_sec))
            out[f"selected_{sk}_id"] = sname
            out[f"selected_{sk}_on_cd"] = on_cd
            out[f"selected_{sk}_cd_sec"] = cd_sec
            out[f"selected_{sk}_stacks"] = stacks
            out[f"_focus_{sk}_conf"] = sconf

        out["_focus_needs_stage2"] = needs_s2
        return out
