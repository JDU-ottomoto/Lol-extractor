"""Stage-2 global reconciliation & verification for Zone 4 (Bottom-Right Minimap).

Runs immediately AFTER the parallel Zone 1-3 Stage-2 reconciliation pool so it can fuse:
  - Verified top-HUD blue_towers / red_towers (exact 22-tower attribution + Nexus respawn)
  - Monotonic turret plates (0..5 on T1/T2/T3)
  - 6 inhibitors (alive / destroyed + 300s respawn countdown + timeline events)
  - Zone 3 deaths/respawns, Kill Feed victims, Teleport CDs (+ quest_tp), Recall-to-fountain,
    global-ult whitelist, and Stage-1 occlusion-peeling hypotheses via bidirectional Viterbi DP
  - Persistent ward lifecycle tracker (stealth / control / farsight + fog-of-war + 3363 check)
  - Kinematic minion wave front/clash smoothing across Top / Mid / Bot
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .layout import (
    FOUNTAIN_COORDS,
    GLOBAL_MOBILITY_CHAMPS,
    HUD_MODE_REPLAY,
    HUD_MODE_STANDARD,
    HUD_MODE_TEAMFIGHT,
    INHIBITOR_COORDS,
    JUNGLE_CAMP_COORDS,
    LANE_PREREQ_ORDER,
    TOWER_COORDS,
)
from .zone_minimap import CANON_MAP_SZ, SR_UNITS, WARD_TYPE_NAMES

LIVE_MODES = (HUD_MODE_STANDARD, HUD_MODE_TEAMFIGHT)
SR_PER_PX = SR_UNITS / CANON_MAP_SZ  # ~55.56 SR units per pixel


def _clear_zone4_row(row: dict[str, Any]) -> None:
    """Strictly null out all Zone 4 telemetry columns on non-live / hidden-minimap rows."""
    for i in range(10):
        row[f"p{i}_map_x"] = None
        row[f"p{i}_map_y"] = None
        row[f"p{i}_sr_x"] = None
        row[f"p{i}_sr_y"] = None
        row[f"p{i}_map_vis"] = None
        row[f"p{i}_map_meas"] = None
        row[f"p{i}_map_conf"] = None
        row[f"p{i}_map_state"] = "hidden"
        row[f"p{i}_nearest_enemy_dist"] = None
        for j in range(i + 1, 10):
            row[f"dist_p{i}_p{j}"] = None
    for tid, (_s, _l, tier, _nx, _ny) in TOWER_COORDS.items():
        row[f"tower_{tid}_alive"] = None
        if tier in (1, 2, 3):
            row[f"plate_{tid}"] = None
    row["map_blue_towers_alive"] = None
    row["map_red_towers_alive"] = None
    row["map_blue_plates_total"] = None
    row["map_red_plates_total"] = None
    for iid in INHIBITOR_COORDS:
        row[f"inhib_{iid}_alive"] = None
        row[f"inhib_{iid}_respawn_sec"] = None
    row["map_blue_inhibs_alive"] = None
    row["map_red_inhibs_alive"] = None
    for cid in JUNGLE_CAMP_COORDS:
        row[f"camp_{cid}"] = None
    row["map_camps_up_count"] = None
    for side in ("blue", "red"):
        for wt in ("stealth", "control", "farsight", "total"):
            row[f"wards_{side}_{wt}"] = None
    row["active_ward_ids"] = None
    for lane in ("top", "mid", "bot"):
        for side in ("blue", "red"):
            row[f"wave_{lane}_{side}_front"] = None
            row[f"wave_{lane}_{side}_size"] = None
            row[f"minions_{lane}_{side}_count"] = None
            row[f"minions_{lane}_{side}_front"] = None
        row[f"wave_{lane}_clash_pos"] = None
        row[f"wave_{lane}_state"] = None


def _pretty_tower_name(tid: str) -> str:
    parts = tid.split("_")
    side = parts[0].capitalize()
    if parts[1] == "nexus":
        return f"{side} Nexus {parts[2].capitalize()}"
    return f"{side} {parts[1].capitalize()} {parts[2].upper()}"


# ---------------------------------------------------------------------------
# Pass 1: Infrastructure (22 Towers, T1-T3 Plates, 6 Inhibitors)
# ---------------------------------------------------------------------------

def _reconcile_towers(
    rows: list[dict[str, Any]],
    live_idxs: list[int],
    blue_team: str,
    red_team: str,
) -> tuple[list[dict[str, Any]], float, int]:
    """Cross-reconcile all 22 minimap turrets against verified top-HUD blue_towers/red_towers."""
    n = len(live_idxs)
    events: list[dict[str, Any]] = []
    nexus_respawns = 0

    # Pre-extract per-tower unoccluded alive_score series
    tw_scores: dict[str, np.ndarray] = {}
    tw_occ: dict[str, np.ndarray] = {}
    for tid in TOWER_COORDS:
        sc = np.full(n, np.nan, dtype=np.float32)
        oc = np.zeros(n, dtype=bool)
        for k, ri in enumerate(live_idxs):
            obs = (rows[ri].get("_mm_tw_obs") or {}).get(tid)
            if obs is not None:
                a_sc, is_o = obs
                sc[k] = float(a_sc)
                oc[k] = bool(is_o)
        tw_scores[tid] = sc
        tw_occ[tid] = oc

    def _window_median(tid: str, a: int, b: int) -> float:
        a = max(0, a)
        b = min(n, b)
        if b <= a:
            return 0.5
        s = tw_scores[tid][a:b]
        o = tw_occ[tid][a:b]
        valid = s[~o & np.isfinite(s)]
        if valid.size == 0:
            valid = s[np.isfinite(s)]
        return float(np.median(valid)) if valid.size else 0.5

    def _prereq_bonus(tid: str, alive_set: set[str]) -> float:
        side, lane, tier, _, _ = TOWER_COORDS[tid]
        if tier == 4:
            # Nexus turrets unlock after at least one T3 is down
            any_t3_down = any(f"{side}_{ln}_t3" not in alive_set for ln in ("top", "mid", "bot"))
            return 0.15 if any_t3_down else -0.50
        order = LANE_PREREQ_ORDER[side][lane]
        idx_o = order.index(tid)
        # Prefer the outermost still-alive tower in this lane!
        if all(prev not in alive_set for prev in order[:idx_o]):
            return 0.25
        return -0.45

    alive_timeline: dict[str, list[bool]] = {tid: [True] * n for tid in TOWER_COORDS}

    # Reconcile defending side against attacking side's verified top-HUD tower count
    for def_side, atk_side, hud_col, atk_team in (
        ("red", "blue", "blue_towers", blue_team),
        ("blue", "red", "red_towers", red_team),
    ):
        side_tids = [tid for tid, (s, _, _, _, _) in TOWER_COORDS.items() if s == def_side]
        alive_set = set(side_tids)
        destroyed_at_clk: dict[str, float] = {}
        last_hud_cnt = 0
        respawn_streaks: dict[str, int] = {tid: 0 for tid in side_tids if TOWER_COORDS[tid][2] == 4}

        for k, ri in enumerate(live_idxs):
            r = rows[ri]
            clk = float(r["game_clock_sec"]) if r.get("game_clock_sec") is not None else float(r["t_sec"])
            hv = r.get(hud_col)
            target_dest = int(hv) if hv is not None else last_hud_cnt

            # Check for Nexus turret respawn (180s) if visually observed alive again!
            for tid, stk in list(respawn_streaks.items()):
                if tid in alive_set:
                    respawn_streaks[tid] = 0
                    continue
                d_clk = destroyed_at_clk.get(tid)
                if d_clk is not None and (clk - d_clk) >= 170.0:
                    sc_v = tw_scores[tid][k]
                    if np.isfinite(sc_v) and not tw_occ[tid][k] and sc_v >= 0.55:
                        respawn_streaks[tid] = stk + 1
                        if respawn_streaks[tid] >= 25:
                            alive_set.add(tid)
                            destroyed_at_clk.pop(tid, None)
                            respawn_streaks[tid] = 0
                            nexus_respawns += 1
                    else:
                        respawn_streaks[tid] = 0

            # Note: top-HUD count is cumulative towers destroyed; allow Nexus respawn mismatch gracefully
            cur_dest = len(side_tids) - len(alive_set)
            if target_dest > last_hud_cnt:
                delta = target_dest - last_hud_cnt
                # Ensure we kill `delta` towers if enough remain alive
                for _step in range(delta):
                    if not alive_set:
                        break
                    best_tid = None
                    best_score = -1e9
                    for tid in sorted(alive_set):
                        pre = _window_median(tid, k - 35, k - 3)
                        post_short = _window_median(tid, k + 5, k + 80)
                        post_long = _window_median(tid, k + 80, min(n, k + 600))
                        post_min = min(post_short, post_long)
                        drop = pre - post_long
                        # Strongly penalize any tower that stays visibly alive 8-60s later!
                        alive_pen = -2.5 if post_long >= 0.42 else 0.0
                        score = (1.0 - post_min) * 1.4 + drop * 1.1 + _prereq_bonus(tid, alive_set) + alive_pen
                        if score > best_score:
                            best_score = score
                            best_tid = tid
                    if best_tid is not None:
                        alive_set.remove(best_tid)
                        destroyed_at_clk[best_tid] = clk
                        _, lane, tier, _, _ = TOWER_COORDS[best_tid]
                        events.append({
                            "t_sec": round(float(r["t_sec"]), 1),
                            "game_clock_sec": int(round(clk)),
                            "type": "tower",
                            "side": atk_side,
                            "team": atk_team,
                            "tower_id": best_tid,
                            "lane": lane,
                            "tier": tier,
                            "value": target_dest,
                            "label": f"{atk_team} {_pretty_tower_name(best_tid)}",
                        })
                last_hud_cnt = target_dest
            elif target_dest == cur_dest:
                last_hud_cnt = target_dest

            for tid in side_tids:
                alive_timeline[tid][k] = tid in alive_set

    # Write reconciled tower states & compute agreement % against top-HUD
    agree_frames = 0
    cmp_frames = 0
    for k, ri in enumerate(live_idxs):
        r = rows[ri]
        b_alive = 0
        r_alive = 0
        for tid, (side, _, _, _, _) in TOWER_COORDS.items():
            al = alive_timeline[tid][k]
            r[f"tower_{tid}_alive"] = al
            if al:
                if side == "blue":
                    b_alive += 1
                else:
                    r_alive += 1
        r["map_blue_towers_alive"] = b_alive
        r["map_red_towers_alive"] = r_alive
        bt_hud, rt_hud = r.get("blue_towers"), r.get("red_towers")
        if bt_hud is not None and rt_hud is not None:
            cmp_frames += 1
            if (11 - r_alive) == int(bt_hud) and (11 - b_alive) == int(rt_hud):
                agree_frames += 1

    agree_pct = round(100.0 * agree_frames / cmp_frames, 2) if cmp_frames else 100.0
    return events, agree_pct, nexus_respawns


def _enforce_monotonic_plates(rows: list[dict[str, Any]], live_idxs: list[int]) -> int:
    """Global 5-state non-increasing Viterbi DP (5 -> 4 -> 3 -> 2 -> 1) with champion-only enemy proximity prior."""
    violations = 0
    for tid, (side, lane, tier, nx, ny) in TOWER_COORDS.items():
        if tier not in (1, 2, 3):
            continue
        pcol = f"plate_{tid}"
        tcol = f"tower_{tid}_alive"
        # Prerequisite-tier turret invulnerability gating:
        # T2 plates cannot drop while lane T1 is alive; T3 plates cannot drop while lane T2 is alive!
        if tier == 1:
            unlock_k = 0
        else:
            prereq_col = f"tower_{side}_{lane}_t{tier - 1}_alive"
            unlock_k = len(live_idxs)
            for k, ri in enumerate(live_idxs):
                if rows[ri].get(prereq_col) is False:
                    unlock_k = k
                    break

        alive_pos = [k for k, ri in enumerate(live_idxs) if rows[ri].get(tcol, False)]
        for k in alive_pos:
            if k < unlock_k:
                rows[live_idxs[k]][pcol] = 5

        post_unlock_pos = [k for k in alive_pos if k >= unlock_k]
        if post_unlock_pos:
            m_len = len(post_unlock_pos)
            # Champion-only enemy proximity prior (strictly NO minions!)
            enemy_idxs = range(5, 10) if side == "blue" else range(0, 5)
            raw_near = [False] * m_len
            for m_i, k in enumerate(post_unlock_pos):
                r = rows[live_idxs[k]]
                for ej in enemy_idxs:
                    ex = r.get(f"p{ej}_map_x")
                    ey = r.get(f"p{ej}_map_y")
                    if ex is not None and ey is not None:
                        if math.hypot(float(ex) - nx, float(ey) - ny) <= 0.115:
                            raw_near[m_i] = True
                            break
            # Dilate over [m_i - 100, m_i + 20] (10s trailing + 2s lead at 10 Hz)
            # using prefix sums for O(N) runtime.
            pref = [0] * (m_len + 1)
            for m_i in range(m_len):
                pref[m_i + 1] = pref[m_i] + (1 if raw_near[m_i] else 0)
            enemy_near = [
                (pref[min(m_len, m_i + 21)] - pref[max(0, m_i - 100)]) > 0
                for m_i in range(m_len)
            ]

            # 5-state non-increasing Viterbi DP over state index s in {0..4} -> plate = s + 1
            dp = [-1e9, -1e9, -1e9, -1e9, 0.0]  # Must start at 5 plates
            back: list[list[int]] = []
            for m_i, k in enumerate(post_unlock_pos):
                po = (rows[live_idxs[k]].get("_mm_pl_obs") or {}).get(tid)
                emit = [0.0, 0.0, 0.0, 0.0, 0.0]
                if isinstance(po, (list, tuple)) and len(po) == 5:
                    mx = float(max(po))
                    conf_w = max(0.0, min(1.0, (mx - 0.56) / 0.28))
                    for si in range(5):
                        emit[si] = (float(po[si]) - mx) * 5.0 * conf_w
                elif isinstance(po, (list, tuple)) and len(po) == 2:
                    # Backward compatibility for legacy (val, conf) tuples
                    v_leg, cf_leg = int(po[0]), float(po[1])
                    if 1 <= v_leg <= 5 and cf_leg >= 0.48:
                        for si in range(5):
                            emit[si] = 0.0 if (si + 1) == v_leg else -2.5 * cf_leg

                drop1 = 18.0 if enemy_near[m_i] else 55.0
                new_dp = [-1e9] * 5
                bp_row = [4] * 5
                for cur_s in range(5):
                    best_val = -1e18
                    best_prev = cur_s
                    for prev_s in range(cur_s, 5):
                        step_d = prev_s - cur_s
                        trans = 0.0 if step_d == 0 else -(drop1 + 35.0 * (step_d - 1))
                        cand = dp[prev_s] + trans
                        if cand > best_val:
                            best_val = cand
                            best_prev = prev_s
                    new_dp[cur_s] = best_val + emit[cur_s]
                    bp_row[cur_s] = best_prev
                dp = new_dp
                back.append(bp_row)

            # Backtrack globally optimal non-increasing plate sequence
            cur_s = max(range(5), key=lambda s: dp[s])
            seq = [0] * m_len
            for m_i in range(m_len - 1, -1, -1):
                seq[m_i] = cur_s + 1
                cur_s = back[m_i][cur_s]
            for m_i, k in enumerate(post_unlock_pos):
                rows[live_idxs[k]][pcol] = int(seq[m_i])

        # Force 0 on all dead frames & verify strict monotonicity
        prev_p = None
        for k, ri in enumerate(live_idxs):
            if not rows[ri].get(tcol, False):
                rows[ri][pcol] = 0
            pv = rows[ri].get(pcol)
            if pv is None:
                rows[ri][pcol] = 0 if not rows[ri].get(tcol, False) else (prev_p if prev_p is not None else 5)
                pv = rows[ri][pcol]
            if prev_p is not None and int(pv) > int(prev_p):
                violations += 1
            prev_p = int(pv)

    # Recompute side plate totals
    for ri in live_idxs:
        r = rows[ri]
        bp = 0
        rp = 0
        for tid, (side, _, tier, _, _) in TOWER_COORDS.items():
            if tier in (1, 2, 3):
                v = int(r.get(f"plate_{tid}") or 0)
                if side == "blue":
                    bp += v
                else:
                    rp += v
        r["map_blue_plates_total"] = bp
        r["map_red_plates_total"] = rp
    return violations


def _reconcile_inhibitors(
    rows: list[dict[str, Any]],
    live_idxs: list[int],
    blue_team: str,
    red_team: str,
) -> tuple[list[dict[str, Any]], int]:
    """Reconcile all 6 inhibitors with T3-down prerequisite, hysteresis & 300s respawn countdown."""
    events: list[dict[str, Any]] = []
    destroyed_count = 0

    for iid, (side, lane, _nx, _ny) in INHIBITOR_COORDS.items():
        t3_col = f"tower_{side}_{lane}_t3_alive"
        atk_side = "red" if side == "blue" else "blue"
        atk_team = red_team if side == "blue" else blue_team
        def_team = blue_team if side == "blue" else red_team
        alive = True
        clk_down: float | None = None
        dead_streak = 0
        alive_streak = 0

        for ri in live_idxs:
            r = rows[ri]
            clk = float(r["game_clock_sec"]) if r.get("game_clock_sec") is not None else float(r["t_sec"])
            obs = (r.get("_mm_inh_obs") or {}).get(iid)
            t3_alive = bool(r.get(t3_col, True))

            if alive:
                if (not t3_alive) and obs is not None:
                    a_sc, d_sc, occ = obs
                    if (not occ) and d_sc >= 0.42 and d_sc > a_sc + 0.05:
                        dead_streak += 1
                        if dead_streak >= 15:
                            alive = False
                            clk_down = clk
                            dead_streak = 0
                            alive_streak = 0
                            destroyed_count += 1
                            events.append({
                                "t_sec": round(float(r["t_sec"]), 1),
                                "game_clock_sec": int(round(clk)),
                                "type": "inhibitor",
                                "side": atk_side,
                                "team": atk_team,
                                "inhib_id": iid,
                                "lane": lane,
                                "detail": "destroyed",
                                "label": f"{atk_team} {side.capitalize()} {lane.capitalize()} Inhib Down",
                            })
                    else:
                        dead_streak = 0
                else:
                    dead_streak = 0
                r[f"inhib_{iid}_alive"] = True
                r[f"inhib_{iid}_respawn_sec"] = None
            else:
                elapsed = clk - (clk_down if clk_down is not None else clk)
                rem = max(0, int(round(300.0 - elapsed)))
                obs_alive = obs is not None and (not obs[2]) and obs[0] >= 0.45 and obs[0] > obs[1] + 0.05
                if obs_alive:
                    alive_streak += 1
                else:
                    alive_streak = 0
                if (alive_streak >= 15 and elapsed >= 270.0) or elapsed >= 302.0:
                    alive = True
                    clk_down = None
                    alive_streak = 0
                    events.append({
                        "t_sec": round(float(r["t_sec"]), 1),
                        "game_clock_sec": int(round(clk)),
                        "type": "inhibitor",
                        "side": side,
                        "team": def_team,
                        "inhib_id": iid,
                        "lane": lane,
                        "detail": "respawned",
                        "label": f"{def_team} {lane.capitalize()} Inhib Respawned",
                    })
                    r[f"inhib_{iid}_alive"] = True
                    r[f"inhib_{iid}_respawn_sec"] = None
                else:
                    r[f"inhib_{iid}_alive"] = False
                    r[f"inhib_{iid}_respawn_sec"] = rem

    for ri in live_idxs:
        r = rows[ri]
        r["map_blue_inhibs_alive"] = sum(1 for iid, (s, _, _, _) in INHIBITOR_COORDS.items() if s == "blue" and r.get(f"inhib_{iid}_alive"))
        r["map_red_inhibs_alive"] = sum(1 for iid, (s, _, _, _) in INHIBITOR_COORDS.items() if s == "red" and r.get(f"inhib_{iid}_alive"))
    return events, destroyed_count


# ---------------------------------------------------------------------------
# Pass 2: Bidirectional Viterbi Champion Trajectory Solver
# ---------------------------------------------------------------------------

def _build_z3_banner_wipe_mask(rows: list[dict[str, Any]], live_idxs: list[int]) -> np.ndarray:
    """Detect Zone-3 promo-banner / graphic wipes where >=5 players falsely read 0% HP simultaneously."""
    n = len(live_idxs)
    raw = np.zeros(n, dtype=bool)
    for k, ri in enumerate(live_idxs):
        r = rows[ri]
        zero_hp = 0
        for i in range(10):
            hp = r.get(f"p{i}_hp_pct")
            if hp is not None and float(hp) <= 0.005:
                zero_hp += 1
        if zero_hp < 5:
            continue
        cands_all = r.get("_mm_champ_cands") or []
        mm_det = 0
        for i in range(min(10, len(cands_all))):
            if any(float(c[2]) >= 0.62 for c in (cands_all[i] or ())):
                mm_det += 1
        bk = r.get("blue_kills")
        rk = r.get("red_kills")
        tot_kills = (int(bk) if bk is not None else 99) + (int(rk) if rk is not None else 99)
        # Pigeonhole impossibility (only 10 champs exist!) OR more 0%-HP players than total kills in match
        if (zero_hp + mm_det) >= 12 or zero_hp > tot_kills:
            raw[k] = True
    # Dilate ±3 frames (0.3s) to cover banner fade edges
    wipe = np.zeros(n, dtype=bool)
    for k in range(n):
        if raw[k]:
            wipe[max(0, k - 3):min(n, k + 4)] = True
    return wipe


def _build_death_and_ability_windows(
    rows: list[dict[str, Any]],
    live_idxs: list[int],
    p_idx: int,
    champ_id: str,
    z3_banner_wipe: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect per-frame dead mask (guarded against Zone-3 banner wipes), Teleport CD windows, global-ult windows & quest_tp."""
    n = len(live_idxs)
    dead = np.zeros(n, dtype=bool)
    tp_win = np.zeros(n, dtype=bool)
    ult_win = np.zeros(n, dtype=bool)
    quest_tp_active = np.zeros(n, dtype=bool)

    opp_kills_col = "red_kills" if p_idx < 5 else "blue_kills"
    side = "blue" if p_idx < 5 else "red"
    fx, fy = FOUNTAIN_COORDS[side][0] * CANON_MAP_SZ, FOUNTAIN_COORDS[side][1] * CANON_MAP_SZ

    # Dead mask: sustained hp_pct <= 0.005 (>= 5 contiguous live frames) guarded by banner-wipe, kill/death counts & minimap sighting
    hp_zero = np.zeros(n, dtype=bool)
    for k, ri in enumerate(live_idxs):
        if z3_banner_wipe is not None and bool(z3_banner_wipe[k]):
            continue
        r = rows[ri]
        hp = r.get(f"p{p_idx}_hp_pct")
        if hp is None or float(hp) > 0.005:
            continue
        ok_v = r.get(opp_kills_col)
        if ok_v is not None and int(ok_v) <= 0:
            continue
        d_v = r.get(f"p{p_idx}_deaths")
        if d_v is not None and int(d_v) <= 0:
            continue
        cands_all = r.get("_mm_champ_cands")
        c_list = cands_all[p_idx] if (cands_all is not None and len(cands_all) > p_idx and cands_all[p_idx]) else ()
        if any(int(c[4]) == 0 and float(c[2]) >= 0.72 and math.hypot(float(c[0]) - fx, float(c[1]) - fy) > 25.0 for c in c_list):
            continue
        hp_zero[k] = True
    i = 0
    while i < n:
        if hp_zero[i]:
            j = i
            while j < n and hp_zero[j]:
                j += 1
            if (j - i) >= 5:
                dead[i:j] = True
            i = j
        else:
            i += 1

    # Teleport cooldown onset windows (summ1 / summ2 == "Teleport") + per-frame quest_tp
    prev_ready: dict[int, bool] = {}
    prev_ult_ready: bool | None = None
    is_global_champ = champ_id in GLOBAL_MOBILITY_CHAMPS
    for k, ri in enumerate(live_idxs):
        r = rows[ri]
        if r.get(f"p{p_idx}_quest_done") and str(r.get(f"p{p_idx}_quest_item") or "") == "quest_tp":
            quest_tp_active[k] = True
        for si in (1, 2):
            sid = str(r.get(f"p{p_idx}_summ{si}_id") or "")
            if sid == "Teleport":
                rd = bool(r.get(f"p{p_idx}_summ{si}_ready", True))
                if prev_ready.get(si) is True and not rd:
                    lo, hi = max(0, k - 60), min(n, k + 60)
                    tp_win[lo:hi] = True
                prev_ready[si] = rd
        if is_global_champ:
            ur = bool(r.get(f"p{p_idx}_ult_ready", False))
            if prev_ult_ready is True and not ur:
                lo, hi = max(0, k - 40), min(n, k + 60)
                ult_win[lo:hi] = True
            prev_ult_ready = ur

    return dead, tp_win, ult_win, quest_tp_active


def _viterbi_solve_champion(
    rows: list[dict[str, Any]],
    live_idxs: list[int],
    p_idx: int,
    champ_id: str,
    dead: np.ndarray,
    tp_win: np.ndarray,
    ult_win: np.ndarray,
    quest_tp_active: np.ndarray,
) -> tuple[int, int, int, int]:
    """Solve optimal trajectory over alive segments using bidirectional Viterbi DP."""
    side = "blue" if p_idx < 5 else "red"
    side_i = 0 if p_idx < 5 else 1
    fx, fy = FOUNTAIN_COORDS[side][0] * CANON_MAP_SZ, FOUNTAIN_COORDS[side][1] * CANON_MAP_SZ
    global_max_d = GLOBAL_MOBILITY_CHAMPS.get(champ_id, 0.0)
    n = len(live_idxs)

    # Mark dead frames immediately
    dead_cnt = 0
    for k, ri in enumerate(live_idxs):
        if dead[k]:
            dead_cnt += 1
            r = rows[ri]
            r[f"p{p_idx}_map_x"] = None
            r[f"p{p_idx}_map_y"] = None
            r[f"p{p_idx}_sr_x"] = None
            r[f"p{p_idx}_sr_y"] = None
            r[f"p{p_idx}_map_vis"] = False
            r[f"p{p_idx}_map_meas"] = False
            r[f"p{p_idx}_map_conf"] = 0.0
            r[f"p{p_idx}_map_state"] = "dead"

    # Extract alive segments; solve Viterbi independently on each alive segment
    meas_cnt = 0
    interp_cnt = 0
    tp_anoms = 0
    seg_s = 0
    while seg_s < n:
        if dead[seg_s]:
            seg_s += 1
            continue
        seg_e = seg_s
        while seg_e < n and not dead[seg_e]:
            seg_e += 1
        # Segment covers live_idxs[seg_s:seg_e]
        m = seg_e - seg_s
        just_respawned = (seg_s > 0 and bool(dead[seg_s - 1]))

        # States at step t: up to 4 candidates (cx, cy, score, vis_frac, kind) + 1 OCCLUDED state (None)
        # To keep DP super fast & exact, track compact state lists per frame
        states_per_t: list[list[tuple[int, int, float, float, int] | None]] = []
        ts_arr = np.empty(m, dtype=np.float64)
        for off in range(m):
            ri = live_idxs[seg_s + off]
            ts_arr[off] = float(rows[ri]["t_sec"])
            cands_all = rows[ri].get("_mm_champ_cands")
            c_list = list(cands_all[p_idx]) if (cands_all is not None and len(cands_all) > p_idx) else []
            states_per_t.append(c_list[:4] + [None])  # last index is OCCLUDED

        # Forward DP (storing last measured position AND timestamp for OCCLUDED state carry)
        dp_scores: list[list[float]] = []
        dp_prev: list[list[int]] = []
        dp_last_xy: list[list[tuple[float, float] | None]] = []
        dp_last_t: list[list[float | None]] = []

        # Initialization at off = 0
        s0 = states_per_t[0]
        sc0: list[float] = []
        xy0: list[tuple[float, float] | None] = []
        t0_l: list[float | None] = []
        for st in s0:
            if st is None:
                sc0.append(0.0)
                xy0.append((fx, fy) if just_respawned else None)
                t0_l.append(float(ts_arr[0]) if just_respawned else None)
            else:
                cx, cy, csc, _vf, kd = st
                em = (float(csc) - 0.56) * 5.0 + (0.25 if kd == 0 else (0.10 if kd == 1 else 0.0))
                if just_respawned:
                    df = math.hypot(cx - fx, cy - fy) * SR_PER_PX
                    em -= min(4.0, df * 0.0005)
                sc0.append(em)
                xy0.append((float(cx), float(cy)))
                t0_l.append(float(ts_arr[0]))
        dp_scores.append(sc0)
        dp_prev.append([-1] * len(s0))
        dp_last_xy.append(xy0)
        dp_last_t.append(t0_l)

        for off in range(1, m):
            k_abs = seg_s + off
            t_cur = float(ts_arr[off])
            cur_s = states_per_t[off]
            prev_sc = dp_scores[off - 1]
            prev_xy = dp_last_xy[off - 1]
            prev_ts = dp_last_t[off - 1]
            allow_ult = bool(ult_win[k_abs]) and global_max_d > 0

            cur_sc: list[float] = []
            cur_pr: list[int] = []
            cur_xy: list[tuple[float, float] | None] = []
            cur_lt: list[float | None] = []

            for st in cur_s:
                best_val = -1e18
                best_j = 0
                best_pos: tuple[float, float] | None = None
                best_lt: float | None = None
                if st is None:
                    # Occluded state: zero baseline emission so weak 0.50-0.55 hits never hijack the track!
                    em = 0.0
                    for j, ps in enumerate(prev_sc):
                        val = ps + em
                        if val > best_val:
                            best_val = val
                            best_j = j
                            best_pos = prev_xy[j]
                            best_lt = prev_ts[j]
                else:
                    cx, cy, csc, _vf, kd = st
                    em = (float(csc) - 0.56) * 5.0 + (0.25 if kd == 0 else (0.10 if kd == 1 else 0.0))
                    is_fountain = math.hypot(cx - fx, cy - fy) <= 22.0
                    for j, ps in enumerate(prev_sc):
                        pxy = prev_xy[j]
                        plt = prev_ts[j]
                        trans = 0.0
                        if pxy is not None and plt is not None:
                            dt = max(0.05, t_cur - plt)
                            d_sr = math.hypot(cx - pxy[0], cy - pxy[1]) * SR_PER_PX
                            norm_lim = 620.0 * dt + 450.0
                            dash_lim = 620.0 * dt + 1750.0
                            if d_sr <= norm_lim:
                                trans = -0.00045 * d_sr
                            elif d_sr <= dash_lim and dt <= 1.2:
                                trans = -0.55
                            elif is_fountain and d_sr > 1600.0:
                                # Recall to fountain!
                                trans = -0.90
                            elif bool(tp_win[k_abs]):
                                trans = -0.75
                            elif allow_ult and d_sr <= global_max_d:
                                trans = -0.80
                            elif bool(quest_tp_active[k_abs]) and d_sr > 2000.0 and csc >= 0.72:
                                # Post-quest Unleashed TP (strict penalty so only sustained high-conf arrivals win!)
                                trans = -35.0
                            else:
                                # Unexplained teleport penalty (strongly blocks false-positive snaps!)
                                trans = -180.0
                        val = ps + em + trans
                        if val > best_val:
                            best_val = val
                            best_j = j
                            best_pos = (float(cx), float(cy))
                            best_lt = t_cur
                cur_sc.append(best_val)
                cur_pr.append(best_j)
                cur_xy.append(best_pos)
                cur_lt.append(best_lt)

            dp_scores.append(cur_sc)
            dp_prev.append(cur_pr)
            dp_last_xy.append(cur_xy)
            dp_last_t.append(cur_lt)

        # Backtrack optimal path
        chosen_idx = [0] * m
        chosen_idx[m - 1] = int(np.argmax(dp_scores[m - 1]))
        for off in range(m - 2, -1, -1):
            chosen_idx[off] = dp_prev[off + 1][chosen_idx[off + 1]]
        chosen_states = [states_per_t[off][chosen_idx[off]] for off in range(m)]

        # Post-Viterbi round-trip excursion filter (2 cleanup passes): drop brief false-positive teleport excursions!
        for _clean_pass in range(2):
            off = 0
            while off < m:
                if chosen_states[off] is None:
                    off += 1
                    continue
                prev_valid = off - 1
                while prev_valid >= 0 and chosen_states[prev_valid] is None:
                    prev_valid -= 1
                if prev_valid >= 0:
                    ax, ay = chosen_states[prev_valid][0], chosen_states[prev_valid][1]  # type: ignore[index]
                    cx, cy = chosen_states[off][0], chosen_states[off][1]  # type: ignore[index]
                    dt_gap = max(0.05, ts_arr[off] - ts_arr[prev_valid])
                    d_sr = math.hypot(cx - ax, cy - ay) * SR_PER_PX
                    if d_sr > max(2500.0, 950.0 * dt_gap + 1200.0):
                        k_abs = seg_s + off
                        is_ft = math.hypot(cx - fx, cy - fy) <= 22.0
                        if not (is_ft or tp_win[k_abs] or ult_win[k_abs]):
                            # Check if track returns near (ax, ay) within <= 10.0s or jumped segment lasts < 2.5s
                            ex_end = off + 1
                            returned = False
                            seg_confs: list[float] = [float(chosen_states[off][2])]  # type: ignore[index]
                            while ex_end < m and (ts_arr[ex_end] - ts_arr[off]) <= 10.0:
                                if chosen_states[ex_end] is not None:
                                    rx, ry = chosen_states[ex_end][0], chosen_states[ex_end][1]  # type: ignore[index]
                                    seg_confs.append(float(chosen_states[ex_end][2]))  # type: ignore[index]
                                    if math.hypot(rx - ax, ry - ay) * SR_PER_PX <= 1800.0:
                                        returned = True
                                        break
                                ex_end += 1
                            seg_dur = ts_arr[min(m - 1, ex_end - 1)] - ts_arr[off]
                            mean_seg_cf = float(np.mean(seg_confs)) if seg_confs else 0.0
                            short_low = (seg_dur < 2.5) or (seg_dur < 3.5 and mean_seg_cf < 0.72)
                            if returned or short_low:
                                for gg in range(off, min(m, ex_end)):
                                    chosen_states[gg] = None
                                off = ex_end
                                continue
                off += 1

        # Write measured states and interpolate short (<= 6.0s) occluded spans
        off = 0
        while off < m:
            if chosen_states[off] is not None:
                cx, cy, csc, vf, kd = chosen_states[off]  # type: ignore[misc]
                ri = live_idxs[seg_s + off]
                r = rows[ri]
                nx, ny = round(cx / CANON_MAP_SZ, 4), round(cy / CANON_MAP_SZ, 4)
                r[f"p{p_idx}_map_x"] = nx
                r[f"p{p_idx}_map_y"] = ny
                r[f"p{p_idx}_sr_x"] = round(nx * SR_UNITS, 1)
                r[f"p{p_idx}_sr_y"] = round((1.0 - ny) * SR_UNITS, 1)
                r[f"p{p_idx}_map_vis"] = True
                r[f"p{p_idx}_map_meas"] = True
                r[f"p{p_idx}_map_conf"] = round(float(csc), 3)
                r[f"p{p_idx}_map_state"] = "visible" if (kd == 0 and vf >= 0.85) else "partial"
                meas_cnt += 1
                off += 1
            else:
                g_end = off
                while g_end < m and chosen_states[g_end] is None:
                    g_end += 1
                left_ok = off > 0 and chosen_states[off - 1] is not None
                right_ok = g_end < m and chosen_states[g_end] is not None
                gap_sec = (ts_arr[g_end] - ts_arr[off - 1]) if (left_ok and right_ok) else 999.0
                span_sr = (
                    math.hypot(chosen_states[g_end][0] - chosen_states[off - 1][0], chosen_states[g_end][1] - chosen_states[off - 1][1]) * SR_PER_PX  # type: ignore[index]
                    if (left_ok and right_ok)
                    else 99999.0
                )
                # Never linearly interpolate across a Recall/Teleport/long-distance gap!
                if left_ok and right_ok and gap_sec <= 5.0 and span_sr <= max(1600.0, 580.0 * gap_sec + 700.0):
                    lx, ly = chosen_states[off - 1][0], chosen_states[off - 1][1]  # type: ignore[index]
                    rx, ry = chosen_states[g_end][0], chosen_states[g_end][1]  # type: ignore[index]
                    span_d = max(1e-6, ts_arr[g_end] - ts_arr[off - 1])
                    for gg in range(off, g_end):
                        ri = live_idxs[seg_s + gg]
                        r = rows[ri]
                        alpha = (ts_arr[gg] - ts_arr[off - 1]) / span_d
                        ix = lx + alpha * (rx - lx)
                        iy = ly + alpha * (ry - ly)
                        # Pull gently toward nearest active same-side overlap cluster if close
                        cls_list = r.get("_mm_clusters") or []
                        for cs, ccx, ccy in cls_list:
                            if cs == side_i and math.hypot(ix - ccx, iy - ccy) <= 18.0:
                                ix = 0.70 * ix + 0.30 * ccx
                                iy = 0.70 * iy + 0.30 * ccy
                                break
                        nx, ny = round(ix / CANON_MAP_SZ, 4), round(iy / CANON_MAP_SZ, 4)
                        r[f"p{p_idx}_map_x"] = nx
                        r[f"p{p_idx}_map_y"] = ny
                        r[f"p{p_idx}_sr_x"] = round(nx * SR_UNITS, 1)
                        r[f"p{p_idx}_sr_y"] = round((1.0 - ny) * SR_UNITS, 1)
                        r[f"p{p_idx}_map_vis"] = False
                        r[f"p{p_idx}_map_meas"] = False
                        r[f"p{p_idx}_map_conf"] = 0.0
                        r[f"p{p_idx}_map_state"] = "occluded_interp"
                        interp_cnt += 1
                else:
                    for gg in range(off, g_end):
                        ri = live_idxs[seg_s + gg]
                        r = rows[ri]
                        r[f"p{p_idx}_map_x"] = None
                        r[f"p{p_idx}_map_y"] = None
                        r[f"p{p_idx}_sr_x"] = None
                        r[f"p{p_idx}_sr_y"] = None
                        r[f"p{p_idx}_map_vis"] = False
                        r[f"p{p_idx}_map_meas"] = False
                        r[f"p{p_idx}_map_conf"] = 0.0
                        r[f"p{p_idx}_map_state"] = "hidden"
                off = g_end

        # Count unexplained 1-frame teleport anomalies for QA
        for off in range(1, m):
            ri0, ri1 = live_idxs[seg_s + off - 1], live_idxs[seg_s + off]
            x0, y0 = rows[ri0].get(f"p{p_idx}_sr_x"), rows[ri0].get(f"p{p_idx}_sr_y")
            x1, y1 = rows[ri1].get(f"p{p_idx}_sr_x"), rows[ri1].get(f"p{p_idx}_sr_y")
            if x0 is None or x1 is None:
                continue
            dt = max(0.05, ts_arr[off] - ts_arr[off - 1])
            d_sr = math.hypot(x1 - x0, y1 - y0)
            if d_sr > 2600.0 and dt <= 0.25:
                k_abs = seg_s + off
                near_fountain = math.hypot(x1 - (fx * SR_PER_PX), y1 - ((CANON_MAP_SZ - fy) * SR_PER_PX)) <= 1500.0
                if not (near_fountain or tp_win[k_abs] or ult_win[k_abs]):
                    tp_anoms += 1

        seg_s = seg_e

    return meas_cnt, interp_cnt, dead_cnt, tp_anoms


def _recompute_pairwise_distances(rows: list[dict[str, Any]], live_idxs: list[int]) -> None:
    """Recompute all 45 pairwise distances & nearest enemy distance from reconciled SR coords."""
    for ri in live_idxs:
        r = rows[ri]
        xs = [r.get(f"p{i}_sr_x") for i in range(10)]
        ys = [r.get(f"p{i}_sr_y") for i in range(10)]
        nearest = [None] * 10
        for i in range(10):
            xi, yi = xs[i], ys[i]
            for j in range(i + 1, 10):
                xj, yj = xs[j], ys[j]
                if xi is not None and xj is not None and yi is not None and yj is not None:
                    d = round(math.hypot(xi - xj, yi - yj), 1)
                    r[f"dist_p{i}_p{j}"] = d
                    if (i < 5) != (j < 5):
                        if nearest[i] is None or d < nearest[i]:
                            nearest[i] = d
                        if nearest[j] is None or d < nearest[j]:
                            nearest[j] = d
                else:
                    r[f"dist_p{i}_p{j}"] = None
        for i in range(10):
            r[f"p{i}_nearest_enemy_dist"] = nearest[i]


# ---------------------------------------------------------------------------
# Pass 3: Persistent Ward Lifecycle Tracker
# ---------------------------------------------------------------------------

def _reconcile_wards(
    rows: list[dict[str, Any]],
    live_idxs: list[int],
) -> tuple[list[dict[str, Any]], dict[str, int], float]:
    """Associate Stage-1 ward detections across time into persistent ward lifecycles."""
    # Precompute team Farsight (3363) ownership per live frame for cross-checking farsight votes
    team_has_3363 = {0: np.zeros(len(live_idxs), dtype=bool), 1: np.zeros(len(live_idxs), dtype=bool)}
    for k, ri in enumerate(live_idxs):
        r = rows[ri]
        for i in range(10):
            if str(r.get(f"p{i}_trinket") or "") == "3363":
                team_has_3363[0 if i < 5 else 1][k] = True

    open_tracks: list[dict[str, Any]] = []
    closed_tracks: list[dict[str, Any]] = []

    for k, ri in enumerate(live_idxs):
        r = rows[ri]
        t_s = float(r["t_sec"])
        clk_s = int(round(float(r["game_clock_sec"]))) if r.get("game_clock_sec") is not None else None
        obs_list = r.get("_mm_ward_obs") or []
        used_track_ids: set[int] = set()

        for obs in obs_list:
            cx, cy, side_i, ti, sc, fl_mean, iso = obs
            best_t = None
            best_d = 6.5
            for tr in open_tracks:
                if id(tr) in used_track_ids or tr["side_i"] != side_i:
                    continue
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                if d < best_d:
                    best_d = d
                    best_t = tr
            if best_t is not None:
                used_track_ids.add(id(best_t))
                cnt = best_t["obs_frames"]
                best_t["cx"] = (best_t["cx"] * cnt + cx) / (cnt + 1)
                best_t["cy"] = (best_t["cy"] * cnt + cy) / (cnt + 1)
                best_t["obs_frames"] = cnt + 1
                best_t["last_k"] = k
                best_t["last_t"] = t_s
                best_t["last_clk"] = clk_s
                best_t["type_w"][ti] += sc
                best_t["confs"].append(sc)
                best_t["fog_lifts"].append(fl_mean)
                if iso:
                    best_t["iso_frames"] += 1
                    best_t["iso_fog_lifts"].append(fl_mean)
            else:
                tr = {
                    "side_i": side_i,
                    "cx": float(cx),
                    "cy": float(cy),
                    "start_k": k,
                    "last_k": k,
                    "start_t": t_s,
                    "last_t": t_s,
                    "start_clk": clk_s,
                    "last_clk": clk_s,
                    "obs_frames": 1,
                    "type_w": {0: 0.0, 1: 0.0, 2: 0.0, ti: float(sc)},
                    "confs": [float(sc)],
                    "fog_lifts": [float(fl_mean)],
                    "iso_frames": 1 if iso else 0,
                    "iso_fog_lifts": [float(fl_mean)] if iso else [],
                }
                open_tracks.append(tr)
                used_track_ids.add(id(tr))

        # Close expired tracks
        still_open: list[dict[str, Any]] = []
        for tr in open_tracks:
            gap = t_s - tr["last_t"]
            life = t_s - tr["start_t"]
            top_ti = max(tr["type_w"].items(), key=lambda kv: kv[1])[0]
            if gap > 16.0 or (top_ti == 0 and life > 185.0):
                closed_tracks.append(tr)
            else:
                still_open.append(tr)
        open_tracks = still_open

    closed_tracks.extend(open_tracks)

    # Filter transient noise & finalize ward records
    wards_list: list[dict[str, Any]] = []
    per_frame_ids: list[list[str]] = [[] for _ in range(len(live_idxs))]
    per_frame_cnt: list[dict[str, int]] = [
        {"bs": 0, "bc": 0, "bf": 0, "rs": 0, "rc": 0, "rf": 0} for _ in range(len(live_idxs))
    ]
    by_type: dict[str, int] = {"stealth": 0, "control": 0, "farsight": 0}
    fog_ver_cnt = 0

    closed_tracks.sort(key=lambda tr: (tr["start_t"], tr["cx"]))
    kept_tracks: list[dict[str, Any]] = []
    for tr in closed_tracks:
        dur = max(0.1, tr["last_t"] - tr["start_t"])
        max_fl = max(tr["fog_lifts"]) if tr["fog_lifts"] else 0.0
        mean_cf = float(np.mean(tr["confs"])) if tr["confs"] else 0.0
        fog_ver = bool(
            (len(tr["iso_fog_lifts"]) >= 3 and float(np.median(tr["iso_fog_lifts"])) >= 22.0)
            or max_fl >= 40.0
        )
        # Strict persistence filter: >= 25 obs & >= 3.0s OR strong fog-verified high-conf ward >= 15 obs
        if not ((tr["obs_frames"] >= 25 and dur >= 3.0) or (tr["obs_frames"] >= 15 and fog_ver and mean_cf >= 0.74)):
            continue
        side_i = tr["side_i"]
        tw = tr["type_w"]
        if not team_has_3363[side_i][tr["start_k"]]:
            tw_adj = {0: tw[0], 1: tw[1], 2: tw[2] * 0.15}
        else:
            tw_adj = tw
        top_ti = max(tw_adj.items(), key=lambda kv: kv[1])[0]
        tr["resolved_type"] = WARD_TYPE_NAMES[top_ti]
        tr["fog_verified"] = fog_ver
        tr["mean_conf"] = mean_cf
        tr["dur"] = dur
        tr["rank_score"] = mean_cf * math.log1p(tr["obs_frames"])
        kept_tracks.append(tr)

    # Enforce LoL game rule: at most 5 simultaneous Control Wards per team per frame
    # If >5 overlap, drop the weakest-scoring control ward track(s) at that frame
    dropped_idxs: set[int] = set()
    for side_i in (0, 1):
        ctrl_idxs = [idx for idx, tr in enumerate(kept_tracks) if tr["side_i"] == side_i and tr["resolved_type"] == "control"]
        if len(ctrl_idxs) <= 5:
            continue
        events_sw: list[tuple[int, int, int]] = []
        for idx in ctrl_idxs:
            events_sw.append((kept_tracks[idx]["start_k"], 1, idx))
            events_sw.append((kept_tracks[idx]["last_k"] + 1, 0, idx))
        events_sw.sort()
        active_set: set[int] = set()
        for _k, ev_t, idx in events_sw:
            if ev_t == 0:
                active_set.discard(idx)
            else:
                if idx in dropped_idxs:
                    continue
                active_set.add(idx)
                while len(active_set) > 5:
                    worst = min(active_set, key=lambda x: kept_tracks[x]["rank_score"])
                    active_set.remove(worst)
                    dropped_idxs.add(worst)

    for idx, tr in enumerate(kept_tracks):
        if idx in dropped_idxs:
            continue
        side_i = tr["side_i"]
        side = "blue" if side_i == 0 else "red"
        wtype = tr["resolved_type"]
        fog_ver = tr["fog_verified"]
        nx = round(tr["cx"] / CANON_MAP_SZ, 4)
        ny = round(tr["cy"] / CANON_MAP_SZ, 4)
        wid = f"W{len(wards_list) + 1}"
        if fog_ver:
            fog_ver_cnt += 1
        by_type[wtype] += 1
        rec = {
            "ward_id": wid,
            "side": side,
            "ward_type": wtype,
            "map_x": nx,
            "map_y": ny,
            "sr_x": round(nx * SR_UNITS, 1),
            "sr_y": round((1.0 - ny) * SR_UNITS, 1),
            "placed_t_sec": round(tr["start_t"], 1),
            "placed_clock_sec": tr["start_clk"],
            "ended_t_sec": round(tr["last_t"], 1),
            "ended_clock_sec": tr["last_clk"],
            "duration_sec": round(tr["dur"], 1),
            "obs_frames": tr["obs_frames"],
            "fog_verified": fog_ver,
            "conf": round(tr["mean_conf"], 3),
        }
        wards_list.append(rec)

        ck = ("b" if side == "blue" else "r") + wtype[0]
        for kk in range(tr["start_k"], tr["last_k"] + 1):
            per_frame_ids[kk].append(wid)
            per_frame_cnt[kk][ck] += 1

    # Write per-frame ward counts & active IDs
    for k, ri in enumerate(live_idxs):
        r = rows[ri]
        c = per_frame_cnt[k]
        r["wards_blue_stealth"] = c["bs"]
        r["wards_blue_control"] = c["bc"]
        r["wards_blue_farsight"] = c["bf"]
        r["wards_blue_total"] = c["bs"] + c["bc"] + c["bf"]
        r["wards_red_stealth"] = c["rs"]
        r["wards_red_control"] = c["rc"]
        r["wards_red_farsight"] = c["rf"]
        r["wards_red_total"] = c["rs"] + c["rc"] + c["rf"]
        r["active_ward_ids"] = ",".join(per_frame_ids[k]) if per_frame_ids[k] else ""

    fog_pct = round(100.0 * fog_ver_cnt / len(wards_list), 1) if wards_list else 0.0
    return wards_list, by_type, fog_pct


# ---------------------------------------------------------------------------
# Pass 4: Kinematic Minion Wave Front/Clash Smoothing
# ---------------------------------------------------------------------------

def _reconcile_minion_waves(rows: list[dict[str, Any]], live_idxs: list[int]) -> float:
    """Smooth 1D lane wave fronts (bridging brief occlusions & suppressing transient glitches)."""
    n = len(live_idxs)
    covered = 0
    total_slots = max(1, n * 3)

    for lane in ("top", "mid", "bot"):
        for side in ("blue", "red"):
            fcol = f"wave_{lane}_{side}_front"
            raw = [rows[ri].get(fcol) for ri in live_idxs]
            # 1) Suppress 1-4 frame isolated glitches jumping > 0.14 away from stable neighbor
            vals = list(raw)
            i = 1
            while i < n - 1:
                if vals[i] is not None and vals[i - 1] is not None and abs(vals[i] - vals[i - 1]) > 0.14:
                    j = i
                    while j < n and (j - i) < 5:
                        if vals[j] is not None and abs(vals[j] - vals[i - 1]) <= 0.12:
                            for kk in range(i, j):
                                vals[kk] = vals[i - 1]
                            i = j
                            break
                        j += 1
                i += 1
            # 2) Linearly bridge short None gaps (<= 15 frames = 1.5s)
            i = 0
            while i < n:
                if vals[i] is None:
                    j = i
                    while j < n and vals[j] is None:
                        j += 1
                    if i > 0 and j < n and (j - i) <= 15 and vals[i - 1] is not None and vals[j] is not None:
                        if abs(vals[j] - vals[i - 1]) <= 0.18:
                            for kk in range(i, j):
                                a = (kk - (i - 1)) / (j - (i - 1))
                                vals[kk] = round(vals[i - 1] + a * (vals[j] - vals[i - 1]), 4)
                    i = j
                else:
                    i += 1
            for k, ri in enumerate(live_idxs):
                rows[ri][fcol] = vals[k]
                rows[ri][f"minions_{lane}_{side}_front"] = vals[k]

        # Recompute clash_pos & categorical wave state
        for ri in live_idxs:
            r = rows[ri]
            bf = r.get(f"wave_{lane}_blue_front")
            rf = r.get(f"wave_{lane}_red_front")
            bs = int(r.get(f"wave_{lane}_blue_size") or 0)
            rs = int(r.get(f"wave_{lane}_red_size") or 0)
            if bf is not None or rf is not None:
                covered += 1
            if bf is not None and rf is not None and abs(bf - rf) <= 0.09:
                r[f"wave_{lane}_clash_pos"] = round((bf + rf) / 2.0, 4)
                if bs >= rs + 3:
                    st = "blue_pushing"
                elif rs >= bs + 3:
                    st = "red_pushing"
                else:
                    st = "even_clash"
            else:
                r[f"wave_{lane}_clash_pos"] = None
                if bf is not None and bf >= 0.78 and (rf is None or rf >= 0.80):
                    st = "blue_crashing"
                elif rf is not None and rf <= 0.22 and (bf is None or bf <= 0.20):
                    st = "red_crashing"
                elif bf is not None and rf is not None:
                    st = "blue_pushing" if bs > rs else ("red_pushing" if rs > bs else "even_clash")
                elif bf is not None:
                    st = "blue_pushing"
                elif rf is not None:
                    st = "red_pushing"
                else:
                    st = "empty"
            r[f"wave_{lane}_state"] = st

    return round(100.0 * covered / total_slots, 2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def reconcile_and_verify_minimap(
    rows: list[dict[str, Any]],
    dd_dir: Path,
    roster_champ_ids: list[str],
    kill_feed_events: list[dict[str, Any]] | None = None,
    blue_team: str = "BLUE",
    red_team: str = "RED",
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run full Stage-2 Zone 4 reconciliation and return (map_qa, wards_list, map_events)."""
    live_idxs: list[int] = []
    for idx, r in enumerate(rows):
        mode = r.get("hud_mode")
        mm_mode = r.get("minimap_mode")
        if mode == HUD_MODE_REPLAY or mm_mode == "hidden":
            _clear_zone4_row(r)
        else:
            live_idxs.append(idx)

    if not live_idxs:
        return (
            {
                "map_check_ok_pct": 100.0,
                "live_frames": 0,
                "tower_top_hud_agreement_pct": 100.0,
                "plate_monotonic_violations": 0,
                "inhibitors_destroyed": 0,
                "nexus_respawns": 0,
                "champ_measured_pct": 0.0,
                "champ_interp_pct": 0.0,
                "champ_dead_pct": 0.0,
                "champ_teleport_anomalies": 0,
                "wards_total": 0,
                "wards_by_type": {"stealth": 0, "control": 0, "farsight": 0},
                "wards_fog_verified_pct": 0.0,
                "wave_coverage_pct": 0.0,
            },
            [],
            [],
        )

    # Pass 1a: Reconcile 22 towers against verified top-HUD counts
    tw_events, tw_agree_pct, nex_respawns = _reconcile_towers(rows, live_idxs, blue_team, red_team)

    # Pass 2: Champion Viterbi trajectory solver + pairwise distances (runs BEFORE plates so plates can use enemy-champ proximity prior!)
    z3_banner_wipe = _build_z3_banner_wipe_mask(rows, live_idxs)
    tot_meas = 0
    tot_interp = 0
    tot_dead = 0
    tot_tp_anoms = 0
    for p_idx in range(10):
        cid = roster_champ_ids[p_idx] if p_idx < len(roster_champ_ids) else ""
        dead, tp_win, ult_win, qtp_act = _build_death_and_ability_windows(rows, live_idxs, p_idx, cid, z3_banner_wipe=z3_banner_wipe)
        m_c, i_c, d_c, tp_a = _viterbi_solve_champion(rows, live_idxs, p_idx, cid, dead, tp_win, ult_win, qtp_act)
        tot_meas += m_c
        tot_interp += i_c
        tot_dead += d_c
        tot_tp_anoms += tp_a
    _recompute_pairwise_distances(rows, live_idxs)

    # Pass 1b & 1c: Monotonic 5-state Viterbi plates (with champion-only enemy prior) + 6 inhibitors
    plate_viol = _enforce_monotonic_plates(rows, live_idxs)
    inh_events, inhibs_down = _reconcile_inhibitors(rows, live_idxs, blue_team, red_team)

    # Pass 3: Persistent ward lifecycles
    wards_list, wards_by_type, wards_fog_pct = _reconcile_wards(rows, live_idxs)

    # Pass 4: Minion wave smoothing
    wave_cov_pct = _reconcile_minion_waves(rows, live_idxs)

    # Pass 5: Aggregate QA metrics
    denom_all = max(1, len(live_idxs) * 10)
    denom_alive = max(1, denom_all - tot_dead)
    map_qa = {
        "map_check_ok_pct": round(float(min(tw_agree_pct, 100.0 - min(10.0, tot_tp_anoms * 0.1))), 2),
        "live_frames": len(live_idxs),
        "tower_top_hud_agreement_pct": tw_agree_pct,
        "plate_monotonic_violations": plate_viol,
        "inhibitors_destroyed": inhibs_down,
        "nexus_respawns": nex_respawns,
        "champ_measured_pct": round(100.0 * tot_meas / denom_alive, 2),
        "champ_interp_pct": round(100.0 * tot_interp / denom_alive, 2),
        "champ_dead_pct": round(100.0 * tot_dead / denom_all, 2),
        "champ_teleport_anomalies": tot_tp_anoms,
        "wards_total": len(wards_list),
        "wards_by_type": wards_by_type,
        "wards_fog_verified_pct": wards_fog_pct,
        "wave_coverage_pct": wave_cov_pct,
    }
    return map_qa, wards_list, tw_events + inh_events
