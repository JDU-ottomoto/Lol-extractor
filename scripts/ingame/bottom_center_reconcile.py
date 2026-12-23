"""Stage-2 verification, global locking, and temporal reconciliation for Zone 3 (Bottom-Center 10 Players)."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .gear_matcher import GearMatcher
from .layout import (
    BOT_CENTER_BLUE_GEAR,
    BOT_CENTER_RED_GEAR,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    get_std_player_boxes,
)
from .zone_bottom_left import load_champ_resource_types

LIVE_MODES = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)


def extract_z3_gear_strip_bgr(frame: np.ndarray) -> np.ndarray:
    """Compact 488x260 BGR strip combining Blue & Red gear/rune/quest/summoner panels."""
    bx0, by0, bx1, by1 = BOT_CENTER_BLUE_GEAR
    rx0, ry0, rx1, ry1 = BOT_CENTER_RED_GEAR
    return np.hstack([frame[by0:by1, bx0:bx1], frame[ry0:ry1, rx0:rx1]])


def encode_z3_gear_strip_png(bgr: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".png", bgr)
    return bytes(buf) if ok else None


def _decode_png(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _crop_gear_strip(strip: np.ndarray, box: tuple[int, int, int, int], side: str) -> np.ndarray:
    x0, y0, x1, y1 = box
    if side == "blue":
        ox, oy = BOT_CENTER_BLUE_GEAR[0], BOT_CENTER_BLUE_GEAR[1]
        x_off = 0
    else:
        ox, oy = BOT_CENTER_RED_GEAR[0], BOT_CENTER_RED_GEAR[1]
        x_off = BOT_CENTER_BLUE_GEAR[2] - BOT_CENTER_BLUE_GEAR[0]
    ax0 = max(0, x0 - ox + x_off)
    ay0 = max(0, y0 - oy)
    ax1 = min(strip.shape[1], x1 - ox + x_off)
    ay1 = min(strip.shape[0], y1 - oy)
    if ax1 <= ax0 or ay1 <= ay0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    return strip[ay0:ay1, ax0:ax1]


def _clear_new_z3_cols(row: dict[str, Any], is_live: bool) -> None:
    for i in range(10):
        row[f"p{i}_res_type"] = None
        row[f"p{i}_res_color"] = None
        row[f"p{i}_trinket"] = None
        for k in range(6):
            row[f"p{i}_item{k}"] = None
        row[f"p{i}_rune_keystone"] = None
        row[f"p{i}_rune_secondary"] = None
        row[f"p{i}_quest_done"] = None
        row[f"p{i}_quest_stacks"] = None
        row[f"p{i}_quest_item"] = None
    row["z3_occluded"] = None
    row["z3_second_attempt"] = None
    row["z3_check_ok"] = None


def _suppress_short_flickers(vals: list[Any], max_len: int = 5) -> int:
    """Repair short transient flickers [A, X..., A] of length <= max_len."""
    fixes = 0
    n = len(vals)
    i = 1
    while i < n - 1:
        left_v = vals[i - 1]
        if vals[i] != left_v:
            for span in range(1, max_len + 1):
                r_idx = i + span
                if r_idx < n and vals[r_idx] == left_v:
                    for k in range(i, r_idx):
                        vals[k] = left_v
                        fixes += 1
                    i = r_idx
                    break
        i += 1
    return fixes


def _suppress_isolated_phantoms(vals: list[Any], max_len: int = 3) -> int:
    """Drop isolated non-None runs of length <= max_len surrounded by None."""
    fixes = 0
    n = len(vals)
    i = 0
    while i < n:
        if vals[i] is not None:
            j = i
            while j < n and vals[j] is not None:
                j += 1
            if (j - i) <= max_len:
                left_none = (i == 0 or vals[i - 1] is None)
                right_none = (j == n or vals[j] is None)
                if left_none and right_none:
                    for k in range(i, j):
                        vals[k] = None
                        fixes += 1
            i = j
        else:
            i += 1
    return fixes


def _enforce_monotonic_levels(rows: list[dict[str, Any]], live_idxs: list[int], p_idx: int) -> int:
    """Enforce monotonic non-decreasing player level in [1..20] via weighted LNDS."""
    key = f"p{p_idx}_level"
    non_null = []
    for pos, r_i in enumerate(live_idxs):
        v = rows[r_i].get(key)
        if v is not None:
            iv = int(v)
            if 1 <= iv <= 20:
                non_null.append((pos, iv))
    if not non_null:
        return 0
    counts = Counter(v for _, v in non_null)
    min_sup = 3 if len(non_null) >= 20 else (2 if len(non_null) >= 6 else 1)
    runs: list[tuple[int, int, int]] = []
    for pos, v in non_null:
        if runs and runs[-1][2] == v and pos - runs[-1][1] <= 5:
            runs[-1] = (runs[-1][0], pos, v)
        else:
            runs.append((pos, pos, v))
    sup_runs = [(s, e, v, max(1, e - s + 1)) for s, e, v in runs if counts[v] >= min_sup]
    if not sup_runs:
        sup_runs = [(s, e, v, max(1, e - s + 1)) for s, e, v in runs]

    m = len(sup_runs)
    dp = [0] * m
    prev = [-1] * m
    for i in range(m):
        _, _, vi, wi = sup_runs[i]
        dp[i] = wi
        for j in range(i):
            _, _, vj, _ = sup_runs[j]
            if vj <= vi and dp[j] + wi > dp[i]:
                dp[i] = dp[j] + wi
                prev[i] = j
    best_end = max(range(m), key=lambda i: dp[i])
    backbone: list[tuple[int, int, int]] = []
    cur_p = best_end
    while cur_p >= 0:
        s, e, v, _ = sup_runs[cur_p]
        backbone.append((s, e, v))
        cur_p = prev[cur_p]
    backbone.reverse()

    fixes = 0
    b_idx = 0
    prev_emitted = 1
    for pos, r_i in enumerate(live_idxs):
        while b_idx + 1 < len(backbone) and pos > backbone[b_idx][1] and pos >= backbone[b_idx + 1][0]:
            b_idx += 1
        cur_lo = max(prev_emitted, backbone[b_idx][2])
        cur_hi = max(cur_lo, backbone[b_idx + 1][2] if (b_idx + 1 < len(backbone) and pos > backbone[b_idx][1]) else cur_lo)
        v = rows[r_i].get(key)
        if v is None:
            if cur_lo == cur_hi:
                rows[r_i][key] = cur_lo
                prev_emitted = cur_lo
                fixes += 1
        else:
            iv = int(v)
            if iv < cur_lo:
                rows[r_i][key] = cur_lo
                prev_emitted = cur_lo
                fixes += 1
            elif iv > cur_hi:
                rows[r_i][key] = cur_hi
                prev_emitted = cur_hi
                fixes += 1
            else:
                prev_emitted = iv
    return fixes


def reconcile_and_verify_bottom_center(
    rows: list[dict[str, Any]],
    dd_dir: Path,
    roster_champ_ids: list[str],
    gear_crop_cache: dict[float, bytes] | None = None,
) -> dict[str, Any]:
    """Global Stage-2 reconciliation for Zone 3: summoners, runes, quest, items, trinkets, bars, levels."""
    res_map = load_champ_resource_types(dd_dir, roster_champ_ids)
    roster_res = [res_map.get(cid, "mana") for cid in roster_champ_ids]
    if len(roster_res) < 10:
        roster_res.extend(["mana"] * (10 - len(roster_res)))
    allow_fiddle = "Fiddlesticks" in roster_champ_ids
    gm = GearMatcher(dd_dir)

    live_idxs: list[int] = []
    std_idxs: list[int] = []
    std_obs_idxs: list[int] = []
    tf_idxs: list[int] = []
    occ_std_count = 0

    # Pass 0: Strict null enforcement on ALL non-live rows; deterministic res_type on live rows
    for idx, r in enumerate(rows):
        mode = r.get("hud_mode")
        if mode not in LIVE_MODES:
            _clear_new_z3_cols(r, is_live=False)
            continue
        live_idxs.append(idx)
        is_occ = bool(r.get("z3_occluded", False)) or (mode == HUD_MODE_TEAMFIGHT)
        r["z3_occluded"] = is_occ
        if mode == HUD_MODE_STANDARD:
            std_idxs.append(idx)
            if not is_occ:
                std_obs_idxs.append(idx)
            else:
                occ_std_count += 1
        else:
            tf_idxs.append(idx)
        r["z3_second_attempt"] = False
        r["z3_check_ok"] = True
        for p_idx in range(10):
            rt = roster_res[p_idx]
            r[f"p{p_idx}_res_type"] = rt
            if rt == "none":
                r[f"p{p_idx}_mana_pct"] = 0.0
                r[f"p{p_idx}_res_color"] = "none"
            elif rt == "other":
                r[f"p{p_idx}_res_color"] = "none"
            elif r.get(f"p{p_idx}_res_color") is None and not is_occ:
                r[f"p{p_idx}_res_color"] = "blue" if rt == "mana" else ("yellow" if rt == "energy" else "none")

    if not live_idxs:
        return {
            "z3_check_ok_pct": 100.0,
            "live_frames": 0,
            "standard_frames": 0,
            "teamfight_frames": 0,
        }

    # Pass 1: Clean 1-2 frame isolated res_color flickers across live frames
    for p_idx in range(10):
        col = f"p{p_idx}_res_color"
        vals = [rows[i].get(col) for i in live_idxs]
        _suppress_short_flickers(vals, max_len=2)
        for k, i in enumerate(live_idxs):
            rows[i][col] = vals[k]

    # Pass 2: Stage-2 shift-tolerant re-verification on cached gear strips
    s2_verified = 0
    s2_resolved = 0
    if gear_crop_cache:
        t_to_bytes = {round(float(k), 3): v for k, v in gear_crop_cache.items()}
        for idx in std_obs_idxs:
            r = rows[idx]
            tk = round(float(r.get("t_sec", -1.0)), 3)
            raw_b = t_to_bytes.get(tk)
            if not raw_b:
                continue
            need_recheck = bool(r.get("_z3_needs_stage2", False))
            if not need_recheck:
                continue
            strip = _decode_png(raw_b)
            if strip is None or strip.size == 0:
                continue
            r["z3_second_attempt"] = True
            s2_verified += 1
            improved = False
            for p_idx in range(10):
                side = "blue" if p_idx < 5 else "red"
                slot = p_idx if p_idx < 5 else p_idx - 5
                b = get_std_player_boxes(side, slot)
                # Re-verify trinket if low confidence
                tr_cf = float(r.get(f"_p{p_idx}_trinket_conf") or 0.0)
                if r.get(f"p{p_idx}_trinket") is None or tr_cf < 0.55:
                    tid, tcf = gm.match_trinket(_crop_gear_strip(strip, b.trinket, side), min_score=0.34, shift=True, allow_fiddle=allow_fiddle)
                    if tid is not None and tcf > tr_cf:
                        r[f"p{p_idx}_trinket"] = tid
                        r[f"_p{p_idx}_trinket_conf"] = tcf
                        improved = True
                # Re-verify low-conf non-empty items
                for k_it, ibox in enumerate(b.items):
                    icrop = _crop_gear_strip(strip, ibox, side)
                    if gm.is_slot_empty(icrop):
                        continue
                    icf = float(r.get(f"_p{p_idx}_item{k_it}_conf") or 0.0)
                    if r.get(f"p{p_idx}_item{k_it}") is None or icf < 0.48:
                        iid, ncf = gm.match_item(icrop, min_score=0.38, shift=True)
                        if iid is not None and ncf > icf:
                            r[f"p{p_idx}_item{k_it}"] = iid
                            r[f"_p{p_idx}_item{k_it}_conf"] = ncf
                            improved = True
                # Re-verify missing/low-conf keystone
                ks_cf = float(r.get(f"_p{p_idx}_rk_conf") or 0.0)
                if r.get(f"p{p_idx}_rune_keystone") is None or ks_cf < 0.55:
                    kid, ncf = gm.match_keystone(_crop_gear_strip(strip, b.rune_keystone, side), min_score=0.38)
                    if kid is not None and ncf > ks_cf:
                        r[f"p{p_idx}_rune_keystone"] = kid
                        r[f"_p{p_idx}_rk_conf"] = ncf
                        improved = True
                # Re-verify missing/low-conf quest item
                if r.get(f"p{p_idx}_quest_done"):
                    qi_cf = float(r.get(f"_p{p_idx}_qi_conf") or 0.0)
                    if r.get(f"p{p_idx}_quest_item") is None or qi_cf < 0.45:
                        qid, ncf = gm.match_quest_item(_crop_gear_strip(strip, b.rune_secondary, side), min_score=0.34, shift=False)
                        if qid is not None and ncf > qi_cf:
                            r[f"p{p_idx}_quest_item"] = qid
                            r[f"_p{p_idx}_qi_conf"] = ncf
                            improved = True
            if improved:
                s2_resolved += 1

    # Pass 3: Global cross-chunk Summoner Spell locking (permits sustained >=150 frame Unsealed Spellbook swaps)
    summ_flips_fixed = 0
    locked_summoners: dict[str, list[str | None]] = {}
    for p_idx in range(10):
        locked_summoners[f"p{p_idx}"] = []
        for si in (1, 2):
            id_col = f"p{p_idx}_summ{si}_id"
            raw_col = f"_p{p_idx}_summ{si}_raw"
            cf_col = f"_p{p_idx}_summ{si}_conf"
            rd_col = f"p{p_idx}_summ{si}_ready"
            cd_col = f"p{p_idx}_summ{si}_cd_sec"

            weights: dict[str, float] = defaultdict(float)
            for idx in live_idxs:
                r = rows[idx]
                sid = r.get(raw_col) if raw_col in r else r.get(id_col)
                if not sid:
                    continue
                cf = float(r.get(cf_col) or 0.55)
                if r.get(rd_col, False) and cf >= 0.48:
                    weights[str(sid)] += cf * 2.0
                elif cf >= 0.62:
                    weights[str(sid)] += cf * 0.5
            if not weights:
                for idx in live_idxs:
                    sid = rows[idx].get(raw_col) or rows[idx].get(id_col)
                    if sid:
                        weights[str(sid)] += 1.0
            primary = max(weights.items(), key=lambda kv: kv[1])[0] if weights else None
            locked_summoners[f"p{p_idx}"].append(primary)

            # Detect any genuine sustained Unsealed Spellbook swap (>= 150 contiguous ready frames with mean conf >= 0.65)
            swap_override: dict[int, str] = {}
            if primary is not None:
                run_id: str | None = None
                run_idxs: list[int] = []
                run_cfs: list[float] = []
                for idx in live_idxs:
                    r = rows[idx]
                    sid = r.get(raw_col) if raw_col in r else r.get(id_col)
                    cf = float(r.get(cf_col) or 0.0)
                    is_alt = bool(r.get(rd_col, False) and sid and str(sid) != primary and cf >= 0.58)
                    if is_alt and (run_id is None or str(sid) == run_id):
                        run_id = str(sid)
                        run_idxs.append(idx)
                        run_cfs.append(cf)
                    else:
                        if run_id and len(run_idxs) >= 150 and float(np.mean(run_cfs)) >= 0.65:
                            for ri in run_idxs:
                                swap_override[ri] = run_id
                        run_id = str(sid) if is_alt else None
                        run_idxs = [idx] if is_alt else []
                        run_cfs = [cf] if is_alt else []
                if run_id and len(run_idxs) >= 150 and float(np.mean(run_cfs)) >= 0.65:
                    for ri in run_idxs:
                        swap_override[ri] = run_id

            for idx in live_idxs:
                r = rows[idx]
                target = swap_override.get(idx, primary)
                if target is not None and r.get(id_col) != target:
                    if r.get(id_col) is not None:
                        summ_flips_fixed += 1
                    r[id_col] = target
                if r.get(rd_col, False):
                    r[cd_col] = 0.0

    # Pass 4: Monotonic quest_done & Game-Wide Rune locking (Keystone + pre-quest Secondary Tree)
    locked_runes: dict[str, dict[str, str | None]] = {}
    keystones_locked = 0
    secondaries_locked = 0

    for p_idx in range(10):
        # 4A) Determine exact monotonic Role Quest completion frame (>= 15 sustained observed std frames)
        qd_col = f"p{p_idx}_quest_done"
        qd_raw = [bool(rows[i].get(qd_col, False)) for i in std_obs_idxs]
        q_start_pos: int | None = None
        streak = 0
        for pos, val in enumerate(qd_raw):
            if val:
                streak += 1
                if streak >= 15:
                    q_start_pos = pos - streak + 1
                    break
            else:
                streak = 0
        for pos, idx in enumerate(std_obs_idxs):
            rows[idx][qd_col] = (q_start_pos is not None and pos >= q_start_pos)

        # 4B) Lock Keystone across ALL observed standard frames (confidence-weighted mode)
        ks_col = f"p{p_idx}_rune_keystone"
        ks_cf_col = f"_p{p_idx}_rk_conf"
        ks_w: dict[str, float] = defaultdict(float)
        for idx in std_obs_idxs:
            kid = rows[idx].get(ks_col)
            if kid:
                ks_w[str(kid)] += max(0.1, float(rows[idx].get(ks_cf_col) or 0.5))
        locked_ks = max(ks_w.items(), key=lambda kv: kv[1])[0] if ks_w else None
        if locked_ks is not None:
            keystones_locked += 1

        # 4C) Lock Secondary Rune Tree strictly from pre-quest observed standard frames!
        rs_col = f"p{p_idx}_rune_secondary"
        rs_cf_col = f"_p{p_idx}_rs_conf"
        rs_w: dict[str, float] = defaultdict(float)
        pre_limit = q_start_pos if (q_start_pos is not None and q_start_pos >= 10) else max(10, int(len(std_obs_idxs) * 0.40))
        for pos, idx in enumerate(std_obs_idxs):
            if pos >= pre_limit:
                break
            if rows[idx].get(qd_col, False):
                continue
            rid = rows[idx].get(rs_col)
            if rid:
                rs_w[str(rid)] += max(0.1, float(rows[idx].get(rs_cf_col) or 0.5))
        if not rs_w:
            # Fallback: any non-quest observed standard frame across the game
            for idx in std_obs_idxs:
                if not rows[idx].get(qd_col, False):
                    rid = rows[idx].get(rs_col)
                    if rid:
                        rs_w[str(rid)] += max(0.1, float(rows[idx].get(rs_cf_col) or 0.5))
        locked_rs = max(rs_w.items(), key=lambda kv: kv[1])[0] if rs_w else None
        if locked_rs is not None:
            secondaries_locked += 1

        locked_runes[f"p{p_idx}"] = {"keystone": locked_ks, "secondary": locked_rs}
        for idx in live_idxs:
            rows[idx][ks_col] = locked_ks
            rows[idx][rs_col] = locked_rs

    # Pass 5: Smooth Trinket, 6 Items & Role Quest Item over observed Standard frames + carry forward into TF & occluded STD
    item_flickers_fixed = 0
    for p_idx in range(10):
        gear_cols = [f"p{p_idx}_trinket", f"p{p_idx}_quest_item"] + [f"p{p_idx}_item{k}" for k in range(6)]
        for col in gear_cols:
            vals = [rows[i].get(col) for i in std_obs_idxs]
            if col == f"p{p_idx}_quest_item":
                # Strictly null before quest completion
                for pos, idx in enumerate(std_obs_idxs):
                    if not rows[idx].get(f"p{p_idx}_quest_done", False):
                        vals[pos] = None
            item_flickers_fixed += _suppress_short_flickers(vals, max_len=15)
            item_flickers_fixed += _suppress_isolated_phantoms(vals, max_len=8)
            if col == f"p{p_idx}_quest_item":
                # Fill remaining post-quest None gaps (e.g. brief onset/CD frames) from nearest valid quest_item
                last_qi = None
                for pos, idx in enumerate(std_obs_idxs):
                    if not rows[idx].get(f"p{p_idx}_quest_done", False):
                        vals[pos] = None
                        last_qi = None
                    elif vals[pos] is not None:
                        last_qi = vals[pos]
                    elif last_qi is not None:
                        vals[pos] = last_qi
                # Also backfill leading post-quest None frames up to first confirmed quest_item
                first_qi = next((v for v in vals if v is not None), None)
                if first_qi is not None:
                    for pos, idx in enumerate(std_obs_idxs):
                        if rows[idx].get(f"p{p_idx}_quest_done", False):
                            if vals[pos] is None:
                                vals[pos] = first_qi
                            else:
                                break
            for pos, idx in enumerate(std_obs_idxs):
                rows[idx][col] = vals[pos]

        # Carry forward last confirmed observed Standard-mode gear across TF & occluded Standard overlays
        last_gear: dict[str, Any] = {col: None for col in gear_cols}
        last_qd: bool = False
        for idx in live_idxs:
            r = rows[idx]
            if r.get("hud_mode") == HUD_MODE_STANDARD and not r.get("z3_occluded", False):
                for col in gear_cols:
                    last_gear[col] = r.get(col)
                last_qd = bool(r.get(f"p{p_idx}_quest_done", False))
            else:
                for col in gear_cols:
                    r[col] = last_gear[col]
                r[f"p{p_idx}_quest_done"] = last_qd

    # Pass 6: Enforce monotonic non-decreasing player levels (1..20)
    level_fixes = 0
    for p_idx in range(10):
        level_fixes += _enforce_monotonic_levels(rows, live_idxs, p_idx)

    # Pass 7: Final z3_check_ok & QA summary
    ok_cnt = 0
    for idx in live_idxs:
        r = rows[idx]
        ok = True
        for p_idx in range(10):
            rt = r.get(f"p{p_idx}_res_type")
            mp = r.get(f"p{p_idx}_mana_pct")
            if rt is None:
                ok = False
            elif rt in ("mana", "energy", "rage", "flow", "none"):
                is_occ_std = (r.get("hud_mode") == HUD_MODE_STANDARD and bool(r.get("z3_occluded", False)))
                if not is_occ_std and (mp is None or not (0.0 <= float(mp) <= 1.0)):
                    ok = False
            lv = r.get(f"p{p_idx}_level")
            if lv is not None and not (1 <= int(lv) <= 20):
                ok = False
            if r.get(f"p{p_idx}_summ1_id") is None or r.get(f"p{p_idx}_summ2_id") is None:
                ok = False
        r["z3_check_ok"] = ok
        if ok:
            ok_cnt += 1

    return {
        "z3_check_ok_pct": round(100.0 * ok_cnt / len(live_idxs), 2),
        "live_frames": len(live_idxs),
        "standard_frames": len(std_idxs),
        "standard_observed_frames": len(std_obs_idxs),
        "occluded_std_frames": occ_std_count,
        "teamfight_frames": len(tf_idxs),
        "stage2_verified_frames": s2_verified,
        "stage2_resolved_frames": s2_resolved,
        "summoner_flips_fixed": summ_flips_fixed,
        "keystones_locked": keystones_locked,
        "secondaries_locked": secondaries_locked,
        "item_flickers_fixed": item_flickers_fixed,
        "level_monotonic_fixes": level_fixes,
        "locked_summoners": locked_summoners,
        "locked_runes": locked_runes,
    }
