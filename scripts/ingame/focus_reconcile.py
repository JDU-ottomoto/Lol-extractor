"""Stage-2 verification, Windows OCR cross-check, and temporal reconciliation for Zone 2 (Bottom-Left Focus Panel)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from analyze_draft import run_windows_ocr_batch

from .layout import BOT_LEFT_PANEL, BOT_LEFT_ROIS, BOT_LEFT_SPELL_RANKS, HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT
from .ocr_digits import DigitReader, extract_fg_mask
from .zone_bottom_left import (
    FOCUS_RANK_KEYS,
    FOCUS_SLOT_KEYS,
    FOCUS_SUMM_KEYS,
    _select_best_frac_candidate,
    load_champ_resource_types,
    measure_focus_hp_fill,
    measure_focus_resource_fill,
)

LIVE_MODES = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
STAT_KEYS = ("ad", "ap", "armor", "mr", "as", "ms")
STAT_BOUNDS: dict[str, tuple[float, float]] = {
    "ad": (30, 1500),
    "ap": (0, 2000),
    "armor": (15, 1200),
    "mr": (15, 800),
    "as": (0.30, 3.50),
    "ms": (100, 1500),
}

ALL_SELECTED_COLS: tuple[str, ...] = (
    "selected_champ",
    "selected_champ_conf",
    "selected_level",
    "selected_hp_cur",
    "selected_hp_max",
    "selected_hp_pct",
    "selected_res_type",
    "selected_res_color",
    "selected_res_cur",
    "selected_res_max",
    "selected_res_pct",
    "selected_xp_pct",
    "selected_ad",
    "selected_ap",
    "selected_armor",
    "selected_mr",
    "selected_as",
    "selected_ms",
    "selected_passive_on_cd",
    "selected_passive_cd_sec",
    "selected_passive_stacks",
    "selected_q_rank",
    "selected_q_on_cd",
    "selected_q_cd_sec",
    "selected_q_stacks",
    "selected_w_rank",
    "selected_w_on_cd",
    "selected_w_cd_sec",
    "selected_w_stacks",
    "selected_e_rank",
    "selected_e_on_cd",
    "selected_e_cd_sec",
    "selected_e_stacks",
    "selected_r_rank",
    "selected_r_on_cd",
    "selected_r_cd_sec",
    "selected_r_stacks",
    "selected_summ1_id",
    "selected_summ1_on_cd",
    "selected_summ1_cd_sec",
    "selected_summ1_stacks",
    "selected_summ2_id",
    "selected_summ2_on_cd",
    "selected_summ2_cd_sec",
    "selected_summ2_stacks",
)


def extract_focus_panel_bgr(frame: np.ndarray) -> np.ndarray:
    """Crop the compact 274x112 Bottom-Left Champion Focus strip."""
    x0, y0, x1, y1 = BOT_LEFT_PANEL
    return frame[y0:y1, x0:x1].copy()


def encode_focus_panel_png(bgr: np.ndarray) -> bytes:
    """Encode 274x112 focus strip to compact PNG bytes."""
    ok, buf = cv2.imencode(".png", bgr)
    return bytes(buf) if ok else b""


def _decode_png(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _crop_panel(strip: np.ndarray, box: tuple[int, int, int, int], dx: int = 0, dy: int = 0) -> np.ndarray:
    px0, py0, _, _ = BOT_LEFT_PANEL
    x0, y0, x1, y1 = box
    h, w = strip.shape[:2]
    ax0 = max(0, x0 - px0 + dx)
    ay0 = max(0, y0 - py0 + dy)
    ax1 = min(w, x1 - px0 + dx)
    ay1 = min(h, y1 - py0 + dy)
    if ax1 <= ax0 or ay1 <= ay0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    return strip[ay0:ay1, ax0:ax1]


def _clear_selected_fields(row: dict[str, Any], is_live_mode: bool) -> None:
    for col in ALL_SELECTED_COLS:
        row[col] = None
    row["focus_visible"] = False
    row["focus_occluded"] = bool(is_live_mode)
    row["focus_second_attempt"] = False
    row["focus_check_ok"] = True


def _load_champ_partypes(dd_dir: Path, roster_champ_ids: list[str]) -> dict[str, str]:
    return load_champ_resource_types(dd_dir, roster_champ_ids)


def _repair_isolated_in_segment(
    rows: list[dict[str, Any]],
    seg: list[int],
    key: str,
    max_run: int = 2,
) -> int:
    """Repair 1..max_run frame isolated glitches or None gaps where left == right inside one continuous segment."""
    fixes = 0
    n = len(seg)
    i = 0
    while i < n:
        val = rows[seg[i]].get(key)
        # Check if left neighbor exists and matches a right neighbor within max_run
        if i > 0:
            left_v = rows[seg[i - 1]].get(key)
            if left_v is not None and val != left_v:
                # Look ahead 1..max_run frames for return to exact left_v
                for span in range(1, max_run + 1):
                    r_idx = i + span
                    if r_idx < n:
                        right_v = rows[seg[r_idx]].get(key)
                        if right_v == left_v:
                            # Confirm every frame in [i..r_idx-1] differs from left_v
                            if all(rows[seg[k]].get(key) != left_v for k in range(i, r_idx)):
                                for k in range(i, r_idx):
                                    rows[seg[k]][key] = left_v
                                    fixes += 1
                                i = r_idx
                                break
        i += 1
    return fixes


def _enforce_monotonic_per_champ(
    rows: list[dict[str, Any]],
    vis_indices: list[int],
    key: str,
    lo: int,
    hi: int,
) -> int:
    """Enforce monotonic non-decreasing integer series per champion across the game via LIS/median-guided clamp."""
    by_champ: dict[str, list[int]] = defaultdict(list)
    for idx in vis_indices:
        cid = rows[idx].get("selected_champ")
        if cid:
            by_champ[str(cid)].append(idx)

    fixes = 0
    for cid, idxs in by_champ.items():
        idxs.sort(key=lambda i: float(rows[i].get("t_sec", 0.0)))
        vals = [rows[i].get(key) for i in idxs]
        # Build consensus plateaus: any value appearing >= 3 times (or >= 2 if short) supports a real milestone
        non_null = [(pos, int(v)) for pos, v in enumerate(vals) if v is not None and lo <= int(v) <= hi]
        if not non_null:
            continue
        # Step 1: Reject isolated outlier spikes/drops using median of 5-frame local window in index order
        counts = Counter(v for _, v in non_null)
        # Compute running trusted floor using values supported by >= 2 occurrences (or all if very few rows)
        trusted_min_support = 2 if len(non_null) >= 6 else 1
        # Collect contiguous runs of same value
        runs: list[tuple[int, int, int]] = []  # (start_pos, end_pos, val)
        for pos, v in non_null:
            if runs and runs[-1][2] == v and pos - runs[-1][1] <= 3:
                runs[-1] = (runs[-1][0], pos, v)
            else:
                runs.append((pos, pos, v))

        # Keep monotonic non-decreasing sequence of supported values using simple DP (weighted by count)
        # Prefer values with higher support length; break ties toward keeping non-decreasing steps!
        supported_runs = [(s, e, v, max(1, e - s + 1)) for s, e, v in runs if counts[v] >= trusted_min_support or len(runs) <= 2]
        if not supported_runs:
            supported_runs = [(s, e, v, max(1, e - s + 1)) for s, e, v in runs]

        # Build monotonic envelope over supported_runs via weighted longest non-decreasing subsequence
        m = len(supported_runs)
        dp = [0] * m
        prev = [-1] * m
        for i in range(m):
            _, _, vi, wi = supported_runs[i]
            dp[i] = wi
            for j in range(i):
                _, _, vj, _ = supported_runs[j]
                if vj <= vi and dp[j] + wi > dp[i]:
                    dp[i] = dp[j] + wi
                    prev[i] = j
        best_end = max(range(m), key=lambda i: dp[i])
        backbone: list[tuple[int, int, int]] = []
        cur_p = best_end
        while cur_p >= 0:
            s, e, v, _ = supported_runs[cur_p]
            backbone.append((s, e, v))
            cur_p = prev[cur_p]
        backbone.reverse()

        # Assign every frame strictly violating monotonic bounds to nearest valid backbone value
        # (never interpolate forward across ambiguous level-up transitions if value is already valid between prev and next backbone!)
        b_idx = 0
        for pos, r_i in enumerate(idxs):
            while b_idx + 1 < len(backbone) and pos > backbone[b_idx][1] and pos >= backbone[b_idx + 1][0]:
                b_idx += 1
            cur_lo = backbone[b_idx][2]
            cur_hi = backbone[b_idx + 1][2] if (b_idx + 1 < len(backbone) and pos > backbone[b_idx][1]) else cur_lo
            v = rows[r_i].get(key)
            if v is None:
                # Only fill when strictly constrained (cur_lo == cur_hi)!
                if cur_lo == cur_hi:
                    rows[r_i][key] = cur_lo
                    fixes += 1
            else:
                iv = int(v)
                if iv < cur_lo:
                    rows[r_i][key] = cur_lo
                    fixes += 1
                elif iv > cur_hi:
                    rows[r_i][key] = cur_hi
                    fixes += 1
    return fixes


def _stage2_verify_frames(
    rows: list[dict[str, Any]],
    segs: list[list[int]],
    focus_crop_cache: dict[float, bytes],
    reader: DigitReader,
    partypes: dict[str, str],
) -> tuple[int, int]:
    """Re-run shifted multi-threshold OpenCV + batched Windows OCR on flagged cached frames."""
    # Identify candidate rows needing Stage-2 verification
    cand_indices: set[int] = set()
    for seg in segs:
        for k, idx in enumerate(seg):
            r = rows[idx]
            need = bool(r.get("_focus_needs_stage2", False))
            if not need:
                if r.get("selected_level") is None:
                    need = True
                elif r.get("selected_hp_cur") is None or r.get("selected_hp_max") is None:
                    need = True
                elif r.get("selected_res_type") in ("mana", "energy", "rage", "flow") and (r.get("selected_res_cur") is None or r.get("selected_res_max") is None):
                    need = True
                elif any(r.get(f"selected_{sk}") is None for sk in STAT_KEYS):
                    need = True
                elif any(r.get(f"selected_{rk}_rank") is None for rk in FOCUS_RANK_KEYS):
                    need = True
                elif 0 < k < len(seg) - 1:
                    rp, rn = rows[seg[k - 1]], rows[seg[k + 1]]
                    if rp.get("selected_level") == rn.get("selected_level") and r.get("selected_level") != rp.get("selected_level"):
                        need = True
                    elif any(rp.get(f"selected_{sk}") == rn.get(f"selected_{sk}") and r.get(f"selected_{sk}") != rp.get(f"selected_{sk}") for sk in STAT_KEYS):
                        need = True
            if need:
                cand_indices.add(idx)

    # Match to cached strips by exact rounded timestamp
    t_to_bytes = {round(float(k), 3): v for k, v in focus_crop_cache.items()}
    verified = 0
    resolved = 0

    ocr_items: list[tuple[str, np.ndarray]] = []
    ocr_meta: dict[str, tuple[int, str, Any]] = {}  # key -> (row_idx, field_name, old_val)

    for idx in sorted(cand_indices):
        r = rows[idx]
        t_key = round(float(r.get("t_sec", -1.0)), 3)
        raw_png = t_to_bytes.get(t_key)
        if not raw_png:
            continue
        strip = _decode_png(raw_png)
        if strip is None or strip.size == 0:
            continue

        r["focus_second_attempt"] = True
        verified += 1
        improved_here = False
        cid = r.get("selected_champ")
        res_type = partypes.get(str(cid), r.get("selected_res_type", "other")) if cid else "other"

        # 1) Shift-aligned retry for missing level
        if r.get("selected_level") is None:
            best_lv = None
            best_cf = 0.0
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                lrd = reader.parse_focus_level(_crop_panel(strip, BOT_LEFT_ROIS["level"], dx, dy))
                if lrd.val is not None and lrd.conf > best_cf:
                    best_lv, best_cf = lrd.val, lrd.conf
            if best_lv is not None and best_cf >= 0.60:
                r["selected_level"] = best_lv
                improved_here = True
            else:
                lc = _crop_panel(strip, BOT_LEFT_ROIS["level"])
                if lc.size:
                    up = cv2.resize(lc, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
                    m = extract_fg_mask(up, mode="white_strict", thresh=165)
                    up_clean = cv2.copyMakeBorder(m, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
                    key = f"{idx}_level"
                    ocr_items.append((key, up_clean))
                    ocr_meta[key] = (idx, "selected_level", None)

        # 2) Shift-aligned retry for missing HP fraction
        if r.get("selected_hp_cur") is None or r.get("selected_hp_max") is None:
            hp_crop0 = _crop_panel(strip, BOT_LEFT_ROIS["hp_bar"])
            hp_bar_pct, has_shield = measure_focus_hp_fill(hp_crop0)
            for dx, dy in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                hrd = reader.parse_focus_fraction(_crop_panel(strip, BOT_LEFT_ROIS["hp_bar"], dx, dy), lo_max=200, hi_max=12000, is_hp=True)
                hc, hm, hok = _select_best_frac_candidate(hrd.cur, hrd.mx, hrd.cur_cands, hrd.mx_cands, hp_bar_pct, 200, 12000, allow_shield=has_shield)
                if hok and hc is not None and hm is not None:
                    r["selected_hp_cur"] = hc
                    r["selected_hp_max"] = hm
                    r["selected_hp_pct"] = round(float(hc) / float(hm), 4)
                    improved_here = True
                    break

        # 3) Shift-aligned retry for missing Resource fraction (mana/energy/rage/flow)
        if res_type in ("mana", "energy", "rage", "flow") and (r.get("selected_res_cur") is None or r.get("selected_res_max") is None):
            rc0 = _crop_panel(strip, BOT_LEFT_ROIS["resource_bar"])
            res_bar_pct, res_bar_col = measure_focus_resource_fill(rc0, res_type)
            r["selected_res_color"] = res_bar_col
            lo_m, hi_m = (50, 300) if res_type in ("energy", "rage", "flow") else (50, 8000)
            for dx, dy in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                rrd = reader.parse_focus_fraction(_crop_panel(strip, BOT_LEFT_ROIS["resource_bar"], dx, dy), lo_max=lo_m, hi_max=hi_m, is_hp=False)
                rc, rm, rok = _select_best_frac_candidate(rrd.cur, rrd.mx, rrd.cur_cands, rrd.mx_cands, res_bar_pct, lo_m, hi_m, allow_shield=False)
                if rok and rc is not None and rm is not None:
                    r["selected_res_cur"] = rc
                    r["selected_res_max"] = rm
                    r["selected_res_pct"] = round(float(rc) / float(rm), 4)
                    improved_here = True
                    break

        # 4) Queue missing 6 stats for batched Windows OCR & shift-aligned OpenCV retry
        stat_roi_map = {
            "ad": "ad", "ap": "ap", "armor": "armor",
            "mr": "mr", "as": "attack_speed", "ms": "move_speed",
        }
        for sk in STAT_KEYS:
            col = f"selected_{sk}"
            if r.get(col) is not None:
                continue
            roi_name = stat_roi_map[sk]
            sc_crop = _crop_panel(strip, BOT_LEFT_ROIS[roi_name])
            if sc_crop.size == 0:
                continue
            if sk == "as":
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    v, cf, _ = reader.parse_focus_as(_crop_panel(strip, BOT_LEFT_ROIS[roi_name], dx, dy))
                    if v is not None and cf >= 0.60:
                        r[col] = v
                        improved_here = True
                        break
            else:
                lo_s, hi_s = STAT_BOUNDS[sk]
                for th in (110, 150, 170):
                    srd = reader.parse_focus_stat_int(sc_crop, lo=int(lo_s), hi=int(hi_s), thresh=th)
                    if srd.val is not None and srd.conf >= 0.62:
                        r[col] = srd.val
                        improved_here = True
                        break
            if r.get(col) is None:
                up = cv2.resize(sc_crop, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
                g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                clean = np.where(g >= 120, g, 0).astype(np.uint8)
                clean = cv2.copyMakeBorder(clean, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
                key = f"{idx}_{sk}"
                ocr_items.append((key, clean))
                ocr_meta[key] = (idx, col, None)

        # 5) Shift-aligned retry for missing Q/W/E/R rank
        for rk in FOCUS_RANK_KEYS:
            col = f"selected_{rk}_rank"
            if r.get(col) is None:
                mx_rk = 3 if rk == "r" else 5
                for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                    rrd = reader.parse_focus_rank(_crop_panel(strip, BOT_LEFT_SPELL_RANKS[rk], dx, dy), max_rank=mx_rk)
                    if rrd.val is not None and rrd.conf >= 0.60:
                        r[col] = rrd.val
                        improved_here = True
                        break

        if improved_here:
            resolved += 1

    # Run batched Windows OCR cross-check (capped for speed)
    MAX_OCR = 144
    if ocr_items:
        ocr_items = ocr_items[:MAX_OCR]
        ocr_res: dict[str, str] = {}
        for i in range(0, len(ocr_items), 36):
            try:
                ocr_res.update(run_windows_ocr_batch(ocr_items[i:i + 36]))
            except Exception:
                break
        resolved_rows: set[int] = set()
        for key, raw_txt in ocr_res.items():
            if key not in ocr_meta:
                continue
            r_idx, col, _ = ocr_meta[key]
            txt = re.sub(r"\s+", "", raw_txt).replace(",", ".").replace("O", "0").replace("o", "0")
            if col == "selected_level":
                if re.fullmatch(r"\d{1,2}", txt):
                    lv = int(txt)
                    if 1 <= lv <= 20:
                        rows[r_idx][col] = lv
                        resolved_rows.add(r_idx)
            elif col == "selected_as":
                m = re.fullmatch(r"(\d)\.(\d{2})", txt)
                if m:
                    av = round(float(f"{m.group(1)}.{m.group(2)}"), 2)
                    if 0.30 <= av <= 3.50:
                        rows[r_idx][col] = av
                        resolved_rows.add(r_idx)
            else:
                sk = col.replace("selected_", "")
                lo_s, hi_s = STAT_BOUNDS.get(sk, (0, 2000))
                if re.fullmatch(r"\d{1,4}", txt):
                    iv = int(txt)
                    if lo_s <= iv <= hi_s:
                        rows[r_idx][col] = iv
                        resolved_rows.add(r_idx)
        resolved += len(resolved_rows)

    return verified, resolved


def reconcile_and_verify_focus(
    rows: list[dict[str, Any]],
    focus_crop_cache: dict[float, bytes],
    reader: DigitReader,
    dd_dir: Path,
    roster_champ_ids: list[str],
) -> dict[str, Any]:
    """Full Stage-2 verification and segment/per-champion reconciliation for Zone 2."""
    partypes = _load_champ_partypes(dd_dir, roster_champ_ids)

    # Pass 0: Strict null enforcement on non-live / hidden / popup rows (ZERO carry-forward!)
    for r in rows:
        is_live = r.get("hud_mode") in LIVE_MODES
        vis = bool(r.get("focus_visible", False)) and is_live
        if not vis or r.get("selected_champ") is None:
            _clear_selected_fields(r, is_live_mode=is_live)
        else:
            r["focus_visible"] = True
            r["focus_occluded"] = False
            r["focus_second_attempt"] = bool(r.get("focus_second_attempt", False))
            # Enforce Data Dragon partype contract strictly
            cid = str(r["selected_champ"])
            pt = partypes.get(cid, r.get("selected_res_type", "other"))
            r["selected_res_type"] = pt
            if pt == "other":
                r["selected_res_cur"] = None
                r["selected_res_max"] = None
                r["selected_res_pct"] = None
                r["selected_res_color"] = "none"
            elif pt == "none":
                r["selected_res_cur"] = None
                r["selected_res_max"] = None
                r["selected_res_pct"] = 0.0
                r["selected_res_color"] = "none"

    # Pass 1: Suppress isolated 1-frame portrait flickers (A, B, A within 0.25s with low conf on B)
    for i in range(1, len(rows) - 1):
        rc = rows[i]
        rp, rn = rows[i - 1], rows[i + 1]
        if not (rp.get("focus_visible") and rc.get("focus_visible") and rn.get("focus_visible")):
            continue
        if rp.get("selected_champ") == rn.get("selected_champ") and rc.get("selected_champ") != rp.get("selected_champ"):
            dt = float(rn.get("t_sec", 0.0)) - float(rp.get("t_sec", 0.0))
            if dt <= 0.28 and float(rc.get("selected_champ_conf") or 0.0) < 0.72:
                rc["selected_champ"] = rp["selected_champ"]
                pt = partypes.get(str(rp["selected_champ"]), "other")
                rc["selected_res_type"] = pt
                if pt == "other":
                    rc["selected_res_cur"] = None
                    rc["selected_res_max"] = None
                    rc["selected_res_pct"] = None
                    rc["selected_res_color"] = "none"
                elif pt == "none":
                    rc["selected_res_cur"] = None
                    rc["selected_res_max"] = None
                    rc["selected_res_pct"] = 0.0
                    rc["selected_res_color"] = "none"

    # Build continuous same-champion visible focus segments (dt <= 0.35s)
    vis_indices = [i for i, r in enumerate(rows) if r.get("focus_visible") and r.get("selected_champ") is not None]
    segs: list[list[int]] = []
    for idx in vis_indices:
        if not segs:
            segs.append([idx])
            continue
        prev_idx = segs[-1][-1]
        dt = float(rows[idx].get("t_sec", 0.0)) - float(rows[prev_idx].get("t_sec", 0.0))
        same_champ = rows[idx].get("selected_champ") == rows[prev_idx].get("selected_champ")
        if dt <= 0.35 and same_champ:
            segs[-1].append(idx)
        else:
            segs.append([idx])

    # Pass 2: Stage-2 second attempt (shifted OpenCV + batched Windows OCR on cached PNGs)
    s2_verified, s2_resolved = _stage2_verify_frames(rows, segs, focus_crop_cache, reader, partypes)

    # Pass 3A: Per-champion summoner spell consensus (backfills on-CD frames obscured by 3-digit timers!)
    summ_backfilled = 0
    champ_rows: dict[str, list[int]] = defaultdict(list)
    for idx in vis_indices:
        champ_rows[str(rows[idx]["selected_champ"])].append(idx)

    for cid, idxs in champ_rows.items():
        for sk in FOCUS_SUMM_KEYS:
            id_col = f"selected_{sk}_id"
            cd_col = f"selected_{sk}_on_cd"
            cf_col = f"_focus_{sk}_conf"
            votes: Counter[str] = Counter()
            for idx in idxs:
                sid = rows[idx].get(id_col)
                if sid is None:
                    continue
                on_cd = bool(rows[idx].get(cd_col, False))
                cf = float(rows[idx].get(cf_col) or 0.0)
                if not on_cd and cf >= 0.48:
                    votes[str(sid)] += 2
                elif cf >= 0.62:
                    votes[str(sid)] += 1
            if not votes:
                # Fallback: take most frequent non-null match
                for idx in idxs:
                    sid = rows[idx].get(id_col)
                    if sid is not None:
                        votes[str(sid)] += 1
            if not votes:
                continue
            best_sid, _ = votes.most_common(1)[0]
            for idx in idxs:
                cur_sid = rows[idx].get(id_col)
                on_cd = bool(rows[idx].get(cd_col, False))
                cf = float(rows[idx].get(cf_col) or 0.0)
                if cur_sid is None or (cur_sid != best_sid and (on_cd or cf < 0.68)):
                    rows[idx][id_col] = best_sid
                    summ_backfilled += 1

    # Pass 3B: Segment-level isolated spike, rolling-median truncation repair & cur<=max clamp (NO carry-forward across gaps!)
    seg_fixes = 0
    for seg in segs:
        if len(seg) >= 3:
            # 6 stats (isolated glitches up to 4 frames + rolling median for truncated multi-frame drops like 160->10)
            for sk in STAT_KEYS:
                col = f"selected_{sk}"
                seg_fixes += _repair_isolated_in_segment(rows, seg, col, max_run=4)
                if len(seg) >= 5 and sk in ("ad", "armor", "mr", "ms"):
                    vals_seg = [rows[idx].get(col) for idx in seg]
                    for k, idx in enumerate(seg):
                        v = vals_seg[k]
                        nbrs = [float(vals_seg[j]) for j in range(max(0, k - 5), min(len(seg), k + 6)) if j != k and vals_seg[j] is not None]
                        if len(nbrs) >= 3:
                            med = float(np.median(nbrs))
                            if v is None or float(v) < 0.45 * med or (sk != "ms" and float(v) > 2.2 * med):
                                rows[idx][col] = int(round(med))
                                seg_fixes += 1
            # Level & ranks
            seg_fixes += _repair_isolated_in_segment(rows, seg, "selected_level", max_run=2)
            for rk in FOCUS_RANK_KEYS:
                seg_fixes += _repair_isolated_in_segment(rows, seg, f"selected_{rk}_rank", max_run=2)
            # HP max & Resource max plateaus
            seg_fixes += _repair_isolated_in_segment(rows, seg, "selected_hp_max", max_run=2)
            seg_fixes += _repair_isolated_in_segment(rows, seg, "selected_res_max", max_run=2)
            # Fill 1-frame missing hp_cur/res_cur ONLY when immediate neighbors share the exact same value
            seg_fixes += _repair_isolated_in_segment(rows, seg, "selected_hp_cur", max_run=1)
            seg_fixes += _repair_isolated_in_segment(rows, seg, "selected_res_cur", max_run=1)
            # Repair isolated 1-2 frame stack glitches (e.g. 46 -> 4 -> 46, 3 -> 31 -> 3)
            for sk in FOCUS_SLOT_KEYS:
                seg_fixes += _repair_isolated_in_segment(rows, seg, f"selected_{sk}_stacks", max_run=2)
            # Guard impossible decimal CDs > 1.0 (in LoL only 0.1..0.9 show decimals!) and isolated upward spikes
            for sk in FOCUS_SLOT_KEYS:
                cd_col = f"selected_{sk}_cd_sec"
                on_col = f"selected_{sk}_on_cd"
                for idx in seg:
                    r = rows[idx]
                    vc = r.get(cd_col)
                    if vc is not None and float(vc) > 1.0 and abs(float(vc) - round(float(vc))) > 1e-6:
                        r[cd_col] = float(int(round(float(vc) * 10)))
                        seg_fixes += 1
                for k in range(1, len(seg) - 1):
                    rp, rc, rn = rows[seg[k - 1]], rows[seg[k]], rows[seg[k + 1]]
                    if not (rp.get(on_col) and rc.get(on_col) and rn.get(on_col)):
                        continue
                    vp, vc, vn = rp.get(cd_col), rc.get(cd_col), rn.get(cd_col)
                    if vp is not None and vc is not None and vn is not None:
                        if vc > vp + 1.5 and vn <= vp + 0.5:
                            rc[cd_col] = round(0.5 * (float(vp) + float(vn)), 1)
                            seg_fixes += 1
        # Enforce cur <= max clamp & recompute pct for ALL segments (including len 1-2!)
        for idx in seg:
            r = rows[idx]
            hc, hm = r.get("selected_hp_cur"), r.get("selected_hp_max")
            if hc is not None and hm is not None and hm > 0:
                if hc > hm:
                    hc = hm
                    r["selected_hp_cur"] = hc
                r["selected_hp_pct"] = round(float(hc) / float(hm), 4)
            if r.get("selected_res_type") in ("mana", "energy", "rage", "flow"):
                rc, rm = r.get("selected_res_cur"), r.get("selected_res_max")
                if rc is not None and rm is not None and rm > 0:
                    if rc > rm:
                        rc = rm
                        r["selected_res_cur"] = rc
                    r["selected_res_pct"] = round(float(rc) / float(rm), 4)
            # Sanity-clamp Smite charge badges to {1, 2}
            for sk in FOCUS_SUMM_KEYS:
                if r.get(f"selected_{sk}_id") == "Smite":
                    st_v = r.get(f"selected_{sk}_stacks")
                    if st_v is not None and st_v not in (1, 2):
                        r[f"selected_{sk}_stacks"] = None
                        seg_fixes += 1

    # Pass 3C: Per-champion monotonic non-decreasing enforcement for Level (1..20) & Spell Ranks (0..5, R 0..3)
    mono_fixes = _enforce_monotonic_per_champ(rows, vis_indices, "selected_level", 1, 20)
    for rk in FOCUS_RANK_KEYS:
        mono_fixes += _enforce_monotonic_per_champ(rows, vis_indices, f"selected_{rk}_rank", 0, 3 if rk == "r" else 5)

    # Re-enforce unlearned spell rule: rank == 0 -> on_cd = False, cd_sec = 0.0
    for idx in vis_indices:
        r = rows[idx]
        for rk in FOCUS_RANK_KEYS:
            if r.get(f"selected_{rk}_rank") == 0:
                r[f"selected_{rk}_on_cd"] = False
                r[f"selected_{rk}_cd_sec"] = 0.0

    # Pass 4: Final focus_check_ok & focus_qa summary
    ok_vis = 0
    hp_mismatch = 0
    res_mismatch = 0
    for idx in vis_indices:
        r = rows[idx]
        ok = True
        lv = r.get("selected_level")
        if lv is None or not (1 <= int(lv) <= 20):
            ok = False
        hc, hm, hpct = r.get("selected_hp_cur"), r.get("selected_hp_max"), r.get("selected_hp_pct")
        if hpct is None or not (0.0 <= float(hpct) <= 1.0):
            ok = False
        if hc is not None and hm is not None:
            if not (0 <= int(hc) <= int(hm) and 200 <= int(hm) <= 12000):
                ok = False
                hp_mismatch += 1
        elif hc is None or hm is None:
            ok = False
        rt = r.get("selected_res_type")
        if rt == "other":
            if r.get("selected_res_cur") is not None or r.get("selected_res_max") is not None or r.get("selected_res_pct") is not None:
                ok = False
                res_mismatch += 1
        elif rt == "none":
            if r.get("selected_res_cur") is not None or r.get("selected_res_max") is not None:
                ok = False
                res_mismatch += 1
        elif rt in ("mana", "energy", "rage", "flow"):
            rc, rm, rpct = r.get("selected_res_cur"), r.get("selected_res_max"), r.get("selected_res_pct")
            lo_m, hi_m = (50, 300) if rt in ("energy", "rage", "flow") else (50, 8000)
            if rpct is None or not (0.0 <= float(rpct) <= 1.0):
                ok = False
            if rc is not None and rm is not None:
                if not (0 <= int(rc) <= int(rm) and lo_m <= int(rm) <= hi_m):
                    ok = False
                    res_mismatch += 1
            else:
                ok = False
        xp = r.get("selected_xp_pct")
        if xp is None or not (0.0 <= float(xp) <= 1.0):
            ok = False
        for sk in STAT_KEYS:
            v = r.get(f"selected_{sk}")
            lo_s, hi_s = STAT_BOUNDS[sk]
            if v is None or not (lo_s <= float(v) <= hi_s):
                ok = False
        if r.get("selected_summ1_id") is None or r.get("selected_summ2_id") is None:
            ok = False
        r["focus_check_ok"] = ok
        if ok:
            ok_vis += 1

    # Count remaining monotonic violations per champion
    def _count_mono_viols(key: str) -> int:
        v_cnt = 0
        for cid, idxs in champ_rows.items():
            prev_v = None
            for idx in idxs:
                val = rows[idx].get(key)
                if val is None:
                    continue
                if prev_v is not None and int(val) < int(prev_v):
                    v_cnt += 1
                prev_v = int(val)
        return v_cnt

    lvl_viols = _count_mono_viols("selected_level")
    rank_viols = sum(_count_mono_viols(f"selected_{rk}_rank") for rk in FOCUS_RANK_KEYS)

    n_vis = len(vis_indices)
    n_live = sum(1 for r in rows if r.get("hud_mode") in LIVE_MODES)
    n_occ = sum(1 for r in rows if r.get("focus_occluded", False))
    unique_champs = sorted(champ_rows.keys())

    def _cov(col: str) -> float:
        if n_vis == 0:
            return 0.0
        return round(100.0 * sum(1 for i in vis_indices if rows[i].get(col) is not None) / n_vis, 2)

    return {
        "total_rows": len(rows),
        "live_rows": n_live,
        "focus_visible_frames": n_vis,
        "occluded_or_hidden_frames": n_occ,
        "focus_segments": len(segs),
        "unique_champions": unique_champs,
        "unique_champions_count": len(unique_champs),
        "focus_check_ok_pct": round(100.0 * ok_vis / n_vis, 2) if n_vis else 100.0,
        "second_attempt_frames": s2_verified,
        "stage2_resolved_frames": s2_resolved,
        "summoner_consensus_backfilled": summ_backfilled,
        "segment_fixes": seg_fixes,
        "monotonic_fixes": mono_fixes,
        "level_monotonic_violations_remaining": lvl_viols,
        "rank_monotonic_violations_remaining": rank_viols,
        "hp_bar_mismatch_frames": hp_mismatch,
        "res_bar_mismatch_frames": res_mismatch,
        "coverage_pct": {
            "level": _cov("selected_level"),
            "hp_cur": _cov("selected_hp_cur"),
            "hp_max": _cov("selected_hp_max"),
            "res_cur": _cov("selected_res_cur"),
            "res_max": _cov("selected_res_max"),
            "xp_pct": _cov("selected_xp_pct"),
            "ad": _cov("selected_ad"),
            "ap": _cov("selected_ap"),
            "armor": _cov("selected_armor"),
            "mr": _cov("selected_mr"),
            "as": _cov("selected_as"),
            "ms": _cov("selected_ms"),
            "q_rank": _cov("selected_q_rank"),
            "w_rank": _cov("selected_w_rank"),
            "e_rank": _cov("selected_e_rank"),
            "r_rank": _cov("selected_r_rank"),
            "summ1_id": _cov("selected_summ1_id"),
            "summ2_id": _cov("selected_summ2_id"),
        },
    }
